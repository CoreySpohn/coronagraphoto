---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
  execution_timeout: 600
---

# The water of an Earth, from the scene to the measured points

An image says that there is a planet. A spectrum says what is in its air. Water takes a band out of an
Earth's light around 940 nm, and it is the first thing that a search for planets like ours looks for.
This page follows that band through a telescope: an Earth at a Sun-like star 10 pc away, a coronagraph, a
spectrograph and a detector. At the end stand nine points with their errors, and a comparison of the water spectrum
with a flat reflectivity spectrum.

[Simulate a detector image](first_image.md) explains the sky, the coronagraph and the exposure one at a time.
Here they are used, and the spectrograph is new. It comes from
[coronachrome](https://coronachrome.readthedocs.io/en/latest/).

```{code-cell} ipython3
import math

import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces, measure_spectrum, viz
from hwoutils.constants import Mearth2kg, Msun2kg, d2s
from optixstuff import Band, FramePlan, Pointing
from optixstuff.spectral import Transmission
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import PrecomputedPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip
from yippy.table import TableOptics

from coronagraphoto import (
    COMPONENTS,
    Exposure,
    Instrument,
    Observatory,
    Telescope,
    expected,
    law,
    simulate,
    source_response,
)

jax.config.update("jax_enable_x64", True)
```

```{code-cell} ipython3
:tags: [hide-cell]

import logging

import matplotlib

hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
logging.getLogger("yippy").setLevel(logging.ERROR)
cmap = hwostyle.colormaps.Colormaps("light").readouts  # the color map for detector images
```

## The light of the planet

The planet has the radius of the Earth and air with a pressure of one bar at the ground. Of a thousand molecules of that air five are water,
and clouds cover half of the planet. skyscapes adds up the lines of the water in 100 layers of that air and follows the light
through them. That needs the list of lines, a download of 90 MB, so the result is stored beside this page, averaged over steps of
0.6 nm. The following optional step builds the atmosphere before averaging.
Skip it to use the stored spectrum below.

```python notest
from skyscapes.physical_model import LayeredPhysicalModel
from skyscapes.physical_model.atmosphere import (
    Atmosphere,
    Column,
    ConstantProfile,
    EvenCover,
    FlatSurface,
    GrayCloud,
    Opacities,
    PartialPressureProfile,
    PowerLawTPProfile,
)

air = Atmosphere(
    gases={
        "N2": PartialPressureProfile(np.log10(0.995)),  # bar at the ground
        "H2O": ConstantProfile(np.log10(0.005)),  # its part of the molecules
    },
    tp_profile=PowerLawTPProfile(288.0, 0.07),
    surface=FlatSurface(np.log10(0.15)),
    # A second kind of place, under a cloud, covers half of the planet.
    columns=(Column(clouds=GrayCloud(np.log10(0.7), 1.0)),),
    cover=EvenCover([0.5]),
    log_gravity_cgs=2.99,
)
opacities = Opacities.from_hitran(
    ("N2", "H2O"), low_nm=860.0, high_nm=1000.0, edges_bar=np.geomspace(1e-6, 1.01, 101)
)
model = LayeredPhysicalModel(air, opacities, "column", lights={"reflected"})
```

[Light through an atmosphere](https://skyscapes.readthedocs.io/en/latest/how-to/reflected_light.html) explains each line of it.

```{code-cell} ipython3
planet = PrecomputedPhysicalModel.load("earth_with_water.npz")

fig, ax = plt.subplots(figsize=(6.4, 3.0), layout="constrained")
ax.plot(1e7 / planet.nu_grid.values, planet.response.reflectivity[0])
ax.set(xlabel="Wavelength [nm]", ylabel="Share of the light sent back", ylim=(0, None))
plt.show()
```

Beside the band the planet sends back 0.39 of the light that falls on it, and in the middle 0.07.

## The sky and the coronagraph

The scene is that of the first tutorial, with this planet in it. The coronagraph is the same too, now for 878 to 992 nm. One
table of images serves a band up to 12.5 percent wide, and this one is 12.2 percent wide.

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
scene = Scene.from_classical(
    star,
    Planet([1.0], planet),
    star_mass_Msun=1.0,
    planet_mass_Msun=Mearth2kg / Msun2kg,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=np.radians(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    disk=AYOExozodi(3.0),
    local_zodi=AYOZodi(),
    ra_deg=100.0,
    dec_deg=-20.0,
)
sky = {"Sun twin": scene}
band = Band(878.0, 992.0)
coronagraph = TableOptics(open_yip(fetch_yip("eac1_aavc_2d")).prepare(), band=band)

day = 41.0
east, north = np.asarray(scene.positions(jnp.array([day])))[:, 0, 0]
away = np.hypot(east, north)
print(f"on day {day:g} the planet stands {away * 1000:.0f} mas from the star,")
print(f"which is {away / coronagraph.lod_arcsec(935.0):.1f} lambda/D at 935 nm")
```

## The spectrograph

An array of small lenses, the **lenslets**, stands where the image is. Each makes a spot of the light that falls on it, and a
prism draws the spot out into a short spectrum along the rows of the detector.
[From a frame to a spectrum](https://coronachrome.readthedocs.io/en/latest/tutorials/frame_to_spectrum.html) shows how that
works. A design follows from three questions.

**How wide is a lenslet?** Half of $\lambda/D$ at the short end of the band, or the array misses detail of the image.

**How long is a spectrum?** At a resolving power $R$ two wavelengths can be told apart if they differ by the share $1/R$. They
should then fall two pixels from each other. So a spectrum from $\lambda_1$ to $\lambda_2$ is $2R \ln(\lambda_2/\lambda_1)$
pixels long, and `2.0 * resolving_power` in `SpotPlaces.straight` below is this number of pixels per unit of $\ln\lambda$.

**How far apart are the spots of two lenslets?** The array is turned by $\arctan(1/2)$, and then the next spectrum on the same
row begins $\sqrt 5$ times that distance further on. That has to be more than the length of a spectrum.

```{code-cell} ipython3
resolving_power, spot_distance_px = 70, 10.0
length_px = 2 * resolving_power * math.log(band.high_nm / band.low_nm)
print(f"half of lambda/D at {band.low_nm:g} nm: {coronagraph.lod_arcsec(band.low_nm) / 2 * 1000:.1f} mas")
print(f"a spectrum is {length_px:.1f} pixels long, and the next one begins after {spot_distance_px * math.sqrt(5):.1f}")

middle_nm = math.sqrt(band.low_nm * band.high_nm)
camera = LensletSpectrograph(
    band,
    n_lenslets=20,
    pitch_arcsec=0.012,
    angle_rad=math.atan(1 / 2),
    places=SpotPlaces.straight(spot_distance_px, (0.0, 2.0 * resolving_power), middle_nm),
    spots=RoundSpots(0.85, middle_nm),
)
```

## Put it into the telescope

An instrument with a `camera=` spreads its light before the detector sees it. The size of a pixel on the sky and the wavelengths
at which light is drawn follow from the spectrograph. A detector that is too small for all spectra is refused.
`oversample=2` takes two samples along each side of a pixel. Behind a spectrograph the `Observatory` does not check whether
the samples are fine enough, as it does for an imager, so their number is yours to choose.

```{code-cell} ipython3
chip = DetectorHardware(
    pixel_scale_arcsec=camera.pixel_arcsec,
    shape=(420, 440),
    qe=0.85,
    dark_current_e_per_pixel_s=3e-5,
    read_noise_e_rms=0.3,
)
spectrograph = Instrument(
    optics=coronagraph,
    detector="spectra",
    rule=camera.rule(band),
    gain=Transmission([band.low_nm, band.high_nm], [0.3, 0.3]),
    camera=camera,
)
observatory = Observatory(
    Telescope(diameter_m=7.2),
    detectors={"spectra": IntegratingDetector(chip, oversample=2)},
    instruments={"spectrograph": spectrograph},
)
print(f"{len(spectrograph.rule.nodes_nm)} wavelengths are drawn")
```

## Two exposures of fifty hours

A planet as faint as this one needs days. The telescope looks for 50 hours, turns by 30 degrees, and looks for 50 hours more.
The planet moves on its orbit in that time, and the simulator follows it.

The exposures of one call need different identities, and two on one detector may not overlap: the next one starts after the
last read of the one before. Fifty hours of light and the reads take less than 2.1 days, so the second exposure starts 2.1 days
after the first. The first starts 2.1 days before day 41, so that day 41 is the middle of the visit.

```{code-cell} ipython3
visit = [
    Exposure(
        f"roll {roll_deg:g}",
        target="Sun twin",
        instrument="spectrograph",
        start_s=(day - 2.1 + start_d) * d2s,
        pointing=Pointing(roll_deg),
        plan=FramePlan(frame_time_s=1000.0, n_frames=180),
    )
    for roll_deg, start_d in ((0.0, 0.0), (30.0, 2.1))
]
frames = simulate(sky, observatory, visit, jax.random.key(1))
```

Whose light is in a frame? {func}`~coronagraphoto.expected` keeps the kinds apart:

```{code-cell} ipython3
record, collected = expected(sky, observatory, visit[0])
light = {name: np.asarray(image) for name, image in zip(COMPONENTS, collected.charge.data)}
for name in ("star", "planets", "disk", "local_sky"):
    print(f"{name:10s} {light[name].sum():9.0f} electrons in 50 hours")
```

The dust gives more than a hundred times as many electrons as the planet. Here are the planet's own light and the whole frame, at the
planet's place. Each streak is the spectrum of one lenslet, with short wavelengths on the left:

```{code-cell} ipython3
rows, columns = np.nonzero(light["planets"] > 0.3 * light["planets"].max())
window = (columns.min() - 45, columns.max() + 45), (rows.min() - 25, rows.max() + 25)

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), layout="constrained")
for ax, image, title in zip(axes, (light["planets"], np.asarray(frames[0].data)), ("The planet alone", "The frame")):
    viz.plot_traces(camera, image, ax=ax, imshow_kw={"cmap": cmap}, cbar_label="Electrons per pixel")
    ax.set(xlim=window[0], ylim=window[1], title=title, xlabel="Column [pixels]", ylabel="Row [pixels]")
plt.show()
```

The planet lies on about forty lenslets. Its streaks are fainter in the middle than at both ends: that is the band of water.

## Measure the planet

Three functions lead from the frames to a spectrum.

| Function | What it says |
|---|---|
| {func}`~coronagraphoto.law` | how probable every frame is, with the noise of each pixel |
| {func}`~coronagraphoto.source_response` | what one photon of the planet, at each wavelength, adds to each pixel |
| `coronachrome.measure_spectrum` | the spectrum that fits the frames best, with its errors |

`law` returns a {class}`~coronagraphoto.visit.FrameLaw`. Its `pixels` is the law of the data of all exposures, with the axes
(exposure, y, x): what it expects in each pixel, and how the pixels scatter. That is what `measure_spectrum` takes.
To hold the noise fixed, pass `noise_charge=previous.charge` to `law`. Each key is an
exposure identity and each value is that exposure's charge image in electrons.

One channel for each $1/R$ is as fine as this spectrograph can see. That makes nine:

```{code-cell} ipython3
n_channels = round(resolving_power * math.log(band.high_nm / band.low_nm))
edges_nm = np.geomspace(band.low_nm, band.high_nm, n_channels + 1)
edges_nm[[0, -1]] = band.low_nm, band.high_nm

spectrum = measure_spectrum(
    law(sky, observatory, visit).pixels,
    np.stack([frame.data for frame in frames]),
    np.stack([frame.status for frame in frames]),
    [source_response(sky, observatory, one, planet=0) for one in visit],
    name="earth",
    edges_nm=edges_nm,
)
(measured,) = spectrum.measurements
print("channels:", len(measured.channels), " measured beside them:", spectrum.levels)
```

How much dust and local zodiacal light there is was not told to the fit. It measured both along with the planet.

## Compare it with the truth

The light that arrives at the telescope is that of the star times the contrast of the planet:

```{code-cell} ipython3
@jax.jit
def arriving(nm):
    """Photons/s/m^2/nm of the planet, in the middle of the visit."""
    starlight = star.photon_flux_density(wavelength_nm=nm, time_d=0.0, dist_pc=10.0)
    return starlight * scene.contrasts(nm, jnp.array([day]))[0, 0]


fine_nm = np.linspace(band.low_nm, band.high_nm, 1201)
truth = np.array([arriving(nm) for nm in fine_nm])
arrays = spectrum.as_arrays(fine_nm)

flux = arrays["flux_photon_per_s_m2_nm"]
covariance = arrays["covariance"][:n_channels, :n_channels]
error = np.sqrt(np.diag(covariance))
expected_flux = (arrays["response"] @ truth)[:n_channels]
center_nm = arrays["channel_center_nm"]

fig, ax = plt.subplots(figsize=(6.8, 3.6), layout="constrained")
ax.plot(fine_nm, truth * 1e4, color="0.6", label="the light that arrives")
ax.stairs(expected_flux * 1e4, edges_nm, color="0.3", label="what the channels should hold")
ep.plot.interval_points(center_nm, flux * 1e4, (flux - error) * 1e4, (flux + error) * 1e4, ax=ax, label="measured")
ax.set(xlabel="Wavelength [nm]", ylabel="Photons / s / m$^2$ / nm  [$10^{-4}$]")
ax.legend(frameon=False)
plt.show()

for low, high, value, sigma in zip(edges_nm[:-1], edges_nm[1:], flux, error):
    print(f"{low:5.1f} to {high:5.1f} nm: ({value * 1e4:.2f} +- {sigma * 1e4:.2f}) 1e-4 photons/s/m^2/nm")
```

Are the points as far from the truth as their errors say? Two channels beside each other share pixels, so their errors go together,
and the whole covariance has to be used:

```{code-cell} ipython3
weight = np.linalg.inv(covariance)
off = flux - expected_flux
print(f"chi square {off @ weight @ off:.1f} for {n_channels} channels")
print(f"signal to noise ratio of all channels together: {np.sqrt(expected_flux @ weight @ expected_flux):.0f}")
```

## Which spectrum fits better?

Compare the water model with a planet that sends back the same share of light at every wavelength.
Fit the overall brightness of each template. A flat reflectivity is only one alternative to water.
These two fixed shapes have the same number of free parameters, so the difference in chi square
alone gives no calibrated detection significance.

```{code-cell} ipython3
def misfit(light_at_all_wavelengths):
    """Chi square of a spectrum whose brightness is free."""
    seen = (arrays["response"] @ light_at_all_wavelengths)[:n_channels]
    brightness = (seen @ weight @ flux) / (seen @ weight @ seen)
    rest = flux - brightness * seen
    return rest @ weight @ rest


starlight = np.array([star.photon_flux_density(wavelength_nm=nm, time_d=0.0, dist_pc=10.0) for nm in fine_nm])
with_water, flat = misfit(truth), misfit(starlight)
print(f"with water:    chi square {with_water:.1f} for {n_channels - 1} degrees of freedom")
print(f"flat reflectivity: chi square {flat:.1f}")
print(f"decrease in chi square with the water template: {flat - with_water:.1f}")
```

## What you can do now

You can put a computed planet into a scene, look at it through a coronagraph and a spectrograph, and say what the points are worth.

- The dust was known here in its shape, and the starlight in every speckle. How much worse it is when they are not is on the page
  about [the source and the cube](https://coronachrome.readthedocs.io/en/latest/explanation/measurement_covariance.html).
- To estimate the amount of water, hand `spectrum` to a fit. `spectrum.as_arrays` says how.
- Another day, roll or length is in [change the observation](../how-to/change_the_observation.md).
