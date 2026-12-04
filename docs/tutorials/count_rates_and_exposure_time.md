---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# From a count rate to an exposure time

A noisy image shows what one exposure looks like. A survey asks the reverse question: how
long must the telescope stare before this planet is detected at a signal-to-noise ratio of
7? Rendering an image for every candidate planet is far too slow, and it is also
unnecessary, because only the electrons inside one aperture around the planet matter.
This page works that question for the planet of the [previous tutorial](first_image.md): it
estimates the rate by hand, reads it from the simulator, turns it into a time with one
equation, and then checks the time against simulated noisy images.

The same system as before is rebuilt in the folded cell below: the Sun-like star and
Earth-like planet at 10 pc, the EAC1 coronagraph, a 64 by 64 detector with 10 mas pixels, a
525 to 575 nm band, and the planet observed on day 40.6.

```{code-cell} ipython3
:tags: [hide-input]

import logging

import equinox as eqx
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import optixstuff as ox
from hwoutils.constants import Mearth2kg, Msun2kg
from optixstuff import (
    ConstantThroughput,
    Detector,
    FramePlan,
    Instrument,
    Observatory,
    Telescope,
)
from optixstuff.apertures import Circular
from optixstuff.spectral import Band
from skyscapes import AYOZodi, Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip

import coronagraphoto as cp

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
logging.getLogger("yippy").setLevel(logging.ERROR)

star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
planet = Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3])))
scene = Scene.from_classical(
    star,
    planet,
    star_mass_Msun=1.0,
    planet_mass_Msun=jnp.array([Mearth2kg / Msun2kg]),
    dist_pc=10.0,
    a_AU=jnp.array([1.0]),
    e=jnp.array([0.0167]),
    i_rad=jnp.deg2rad(jnp.array([60.0])),
    W_rad=jnp.array([0.0]),
    w_rad=jnp.array([0.0]),
    M0_rad=jnp.array([0.0]),
    local_zodi=AYOZodi(),
    ra_deg=100.0,
    dec_deg=-20.0,
)
coronagraph = open_yip(fetch_yip("eac1_aavc_2d")).prepare()
detector = Detector(
    pixel_scale_arcsec=0.01,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
observatory = Observatory(
    Telescope(coronagraph.pupil),
    (
        Instrument(
            "imager",
            attenuating_elements=(ConstantThroughput(throughput=0.4),),
            coronagraph=coronagraph,
            detector=detector,
        ),
    ),
)
exposure = cp.build_exposure(
    (Band(525.0, 575.0),),
    epoch=scene.epoch,
    instrument="imager",
    time_d=40.6,
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)
sampling = cp.build_sampling(observatory, exposure, scene=scene)
```

## The planet's rate, estimated by hand

The planet's electron rate in the aperture is a product of factors, each of which can be
read from an object built earlier:

- the star's photon flux density at the observer, $F$, in photons/s/m$^2$/nm,
- the planet's contrast, $C$, its flux divided by the star's,
- the band width, $\Delta\lambda$, in nm,
- the collecting area $A$ and the optical throughput $T$ of the telescope and instrument,
- the quantum efficiency $\eta$ of the detector,
- the coronagraph's throughput $\tau$ at the planet's separation, the fraction of the
  planet's light that falls inside a circular aperture of radius 0.7 $\lambda/D$ around it.

Multiplying them treats the band as one wavelength, 550 nm. That is an estimate, not a
calculation, and it should land within a few tens of percent.

```{code-cell} ipython3
time_d = 40.6
east, north = (float(v) for v in scene.positions(jnp.array([time_d]))[:, 0, 0])
lod_arcsec = float(coronagraph.frame.lod_to_arcsec(550.0))
separation_lod = np.hypot(east, north) / lod_arcsec

flux = float(star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0))
contrast = float(scene.contrasts(550.0, jnp.array([time_d]))[0, 0])
area_m2, throughput, qe, width_nm = 33.6, 0.4, 0.9, 50.0
tau = float(coronagraph.curves().evaluate("throughput", separation_lod))

p_estimate = flux * contrast * width_nm * area_m2 * throughput * qe * tau
print(f"separation: {separation_lod:.2f} lambda/D, coronagraph throughput {tau:.3f}")
print(f"planet rate, by hand: {p_estimate:.4f} electrons/s")
```

The collecting area of 33.6 m$^2$ is the one printed with the pupil in the previous tutorial.
At this rate a thousand seconds collects a few tens of planet electrons.

## The same rate from the images

The image route is the definition. Render the electron image of each source and sum the
pixels that fall inside the aperture. A pixel on the edge of the aperture counts partly,
so the aperture is a set of weights $w$ between 0 and 1, and the rate is
$\sum_i w_i \, r_i$ over pixels $i$ with electron rate $r_i$. The
{class}`optixstuff.apertures.Circular` rule builds the weights.

```{code-cell} ipython3
from optixstuff.grids import Image, Measure, SkyOrientation

rule = Circular(0.7)
x_arcsec, y_arcsec = SkyOrientation(0.0).sky_to_detector(east, north)
on_lod_grid = Image(
    jnp.ones((64, 64)),
    detector.grid.to_lod(550.0, coronagraph.at_wavelength(550.0).source_grid.frame),
    (),
    Measure.integral(),
    "stellar_flux_fraction",
)
weights = np.asarray(
    rule.weights(on_lod_grid, (float(x_arcsec) / lod_arcsec, float(y_arcsec) / lod_arcsec))
)

images = cp.expected(scene, observatory, exposure, sampling=sampling)
by_image = {
    name: float((np.asarray(getattr(images, name))[0] * weights).sum())
    for name in ("planet", "star_leakage", "local_zodi")
}
print("aperture pixels (sum of weights):", round(float(weights.sum()), 2))
for name, value in by_image.items():
    print(f"{name:13s} {value:.5f} electrons/s")
print(f"hand estimate / image sum, planet: {p_estimate / by_image['planet']:.2f}")
```

The weights add up to a few pixels, and the hand estimate lands close to the image sum.
The remaining difference is the band, which the estimate treated as a single wavelength,
and the planet's light, which spreads over more than the aperture. The aperture itself
is drawn on a zoom of the planet's image below.

```{code-cell} ipython3
half = 64 * 0.01 / 2
fig, ax = plt.subplots(figsize=(4.0, 3.6), layout="constrained")
ep.plot.imshow_log(
    np.asarray(images.planet)[0],
    ax=ax,
    extent=(half, -half, -half, half),
    floor=1e-5,
    colorbar="figure",
    cbar_label="e$^-$/s/pixel",
)
ax.add_patch(plt.Circle((east, north), 0.7 * lod_arcsec, fill=False, color="k", lw=1.2))
ax.set_xlim(east + 0.08, east - 0.08)  # zoom on the planet, east to the left
ax.set_ylim(north - 0.08, north + 0.08)
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

## Tables instead of images

Summing images is correct but slow, because each target and each time needs a render.
Three steps replace it, and each runs at its own cadence.

1. {func}`coronagraphoto.aperture_response` runs once per instrument and band set. It puts
   point sources on rings around the star, images them through the coronagraph, and
   records the aperture throughput against separation. Nothing in it depends on a target.
2. {func}`coronagraphoto.aperture_record` runs once per target. It renders the star's
   leakage, a uniform sky and the disk once, and sums each inside the aperture at every
   position on a half-pixel lattice.
3. {func}`coronagraphoto.aperture_rates` runs once per planet and time. It reads the tables
   at the planet's position, a few array lookups.

The response here uses a coarse grid of rings, which is enough for a tutorial and takes a few
seconds.

```{code-cell} ipython3
response = cp.aperture_response(
    observatory.select("imager"),
    sampling.quadrature,
    n_separations=32,
    n_angles=12,
    max_separation_arcsec=0.4,
)
record = cp.aperture_record(scene, observatory, exposure, response, sampling=sampling)
sources = scene.sources(record.quadrature, record.resolution, time_d)
rates = cp.aperture_rates(
    record, east, north, planet=sources.planets[:, :, 0, 0], time_d=time_d
)
print("photon rates in the aperture, per node:", rates.planet.shape)
print("aperture pixels (sum of weights):", np.round(np.asarray(rates.n_pix), 2))
```

The read returns an {class}`optixstuff.Rates` in photons/s/nm at the wavelength nodes, with the
aperture's pixel count and a second record, `variance`, summed with the squared weights. The
detector's quantum efficiency enters afterwards, with `detector.electrons`, which also integrates
the band.

```{code-cell} ipython3
electrons = detector.electrons(rates)
by_table = {
    name: float(getattr(electrons, name)[0])
    for name in ("planet", "star_leakage", "local_zodi")
}
for name in by_table:
    print(f"{name:13s} table {by_table[name]:.5f}   image {by_image[name]:.5f}   ratio {by_table[name] / by_image[name]:.3f}")
```

The tables reproduce the image sums to a few percent. The planet differs from the image sum
because the table interpolates between rings and half-pixel positions, and the star's leakage
differs because the leakage is a speckle pattern that the half-pixel lattice reads bilinearly. A finer
response grid narrows the planet's difference. The [three routes page](../explanation/three_routes.md) measures these gaps
on a synthetic coronagraph where the exact answer is known.

## From rates to a signal-to-noise ratio

Collect for a time $t$. The planet adds $p\,t$ electrons, where $p$ is the planet's rate in
the aperture. The counts are noisy, with a variance that grows in proportion to time, $b\,t$,
where $b$ is the variance rate of everything in the aperture: the planet's own shot noise,
the star's leakage, the zodi, dark current and clock-induced charge. A subtraction that
removes the background leaves a residual that does not average down, which adds $f_2 t^2$.
Then

$$
\mathrm{S/N} = \frac{p\,t}{\sqrt{b\,t + f_2\,t^2}},
\qquad
t = \frac{\mathrm{S/N}^2\, b}{p^2 - \mathrm{S/N}^2 f_2}.
$$

The second form solves the first for $t$. With no residual it is the familiar
$t = \mathrm{S/N}^2 b / p^2$, and the signal-to-noise ratio grows as $\sqrt{t}$.

The assumptions of the subtraction are a {class}`optixstuff.PostProcessing`. It holds two
residual fractions, which set $f_2$ from the star's leakage and the exozodi, and the
background variance factor $m$, which multiplies the variance of every source except the
planet. Differential imaging subtracts a reference image with the same noise, so each
background is counted twice and $m = 2$. This is the convention of AYO and pyEDITH, and
optixstuff's [exposure-time page](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html)
derives each term and its detector statistics.

Now do the arithmetic by hand from the aperture rates. The variance record carries its own
pixel count, the sum of squared weights, and the detector's dark current and clock-induced
charge are paid once per pixel of it.

```{code-cell} ipython3
frame_time_s = 100.0
p = float(electrons.planet[0])
star_leak = float(electrons.star_leakage[0])
var = electrons.variance
n_var = float(var.n_pix[0])
dark_and_cic = n_var * (3e-5 + 1e-3 / frame_time_s)  # per second, per aperture
residual = 1 / 50  # speckle residual fraction

def time_by_hand(m, target=7.0):
    b = float(var.planet[0]) + m * (
        float(var.star_leakage[0]) + float(var.local_zodi[0]) + dark_and_cic
    )
    f2 = (residual * star_leak) ** 2
    return target**2 * b / (p**2 - target**2 * f2)

post_processing = ox.PostProcessing(residual, residual, background_variance_factor=2.0)
result = ox.exposure_time(
    electrons, detector, 7.0, frame_time_s=frame_time_s, post_processing=post_processing
)
print(f"by hand, m = 2:          {time_by_hand(2.0):.1f} s")
print(f"optixstuff.exposure_time: {float(result.time_s[0]):.1f} s, valid = {bool(result.valid[0])}")
```

The two agree to rounding, because the library implements this equation. What the
library adds is the detector's statistics for $b$ and the bookkeeping for many planets at once.
The time is continuous; a real exposure is a whole number of frames.

```{code-cell} ipython3
no_reference = ox.PostProcessing(residual, residual, background_variance_factor=1.0)
t_grid = np.geomspace(100.0, 20000.0, 60)
fig, ax = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
for m, pp, label in ((2.0, post_processing, "$m = 2$"), (1.0, no_reference, "$m = 1$")):
    snr_t = [float(ox.snr(electrons, detector, t, frame_time_s=frame_time_s, post_processing=pp)[0]) for t in t_grid]
    ax.loglog(t_grid, snr_t, label=label)
ax.axhline(7.0, color="0.5", linestyle=":")
ax.axvline(float(result.time_s[0]), color="0.5", linestyle=":")
ax.set_xlabel("Exposure time [s]")
ax.set_ylabel("Signal-to-noise ratio")
ax.legend(frameon=False)
plt.show()
```

Both curves rise as $\sqrt{t}$, the straight line of slope one half on a log-log plot. The
dotted lines mark the target and the time at $m = 2$. Counting each background twice moves the
curve down, by at most a factor of $\sqrt{m}$ because the planet's own shot noise is counted
once, so reaching the same signal-to-noise ratio costs more time.

```{code-cell} ipython3
frames = ox.frames_for_time(result.time_s[0], frame_time_s)
whole = float(frames.n_frames) * frame_time_s
snr_whole = float(ox.snr(electrons, detector, whole, frame_time_s=frame_time_s, post_processing=post_processing)[0])
print(f"{int(frames.n_frames)} frames of {frame_time_s:.0f} s reach S/N {snr_whole:.2f}")
```

## Checking the time against noisy images

The equation and the tables could share a mistake. A check that does not use them is to draw many
noisy images with `observe` for the whole-frame exposure, sum each one in the same aperture, and
measure the scatter. Without a subtraction ($m = 1$ and no residual) the planet's signal over
the scatter of the aperture sum is the signal-to-noise ratio. A thousand draws, mapped over random keys,
take a few seconds.

```{code-cell} ipython3
raw = ox.PostProcessing(0.0, 0.0, background_variance_factor=1.0)
t_raw = float(ox.exposure_time(electrons, detector, 7.0, frame_time_s=frame_time_s, post_processing=raw).time_s[0])
n_frames = int(np.ceil(t_raw / frame_time_s))
long_exposure = cp.build_exposure(
    (Band(525.0, 575.0),),
    epoch=scene.epoch,
    instrument="imager",
    time_d=time_d,
    plan=FramePlan(frame_time_s=frame_time_s, n_frames=n_frames),
)
long_sampling = cp.build_sampling(observatory, long_exposure, scene=scene)
draw = jax.jit(
    jax.vmap(
        lambda key: cp.observe(key, scene, observatory, long_exposure, sampling=long_sampling).image.data[0]
    )
)
draws = np.asarray(draw(jax.random.split(jax.random.PRNGKey(1), 1000)))
sums = (draws * weights).sum(axis=(1, 2))

seconds = n_frames * frame_time_s
planet_counts = by_image["planet"] * seconds
print(f"frames: {n_frames}, exposure {seconds:.0f} s")
print(f"measured S/N from 1000 draws: {planet_counts / sums.std():.2f} +- {planet_counts / sums.std() / np.sqrt(2 * 999):.2f}")
print(f"optixstuff.snr:               {float(ox.snr(electrons, detector, seconds, frame_time_s=frame_time_s, post_processing=raw)[0]):.2f}")
```

The measured signal-to-noise ratio and the library's agree within the uncertainty of a
thousand draws. The measurement used the image sums and the library used the tables, so
the agreement covers the table, the variance bookkeeping and the equation together.

## What you can do now

You can estimate a planet's electron rate from the flux, contrast, area, throughput and the
coronagraph's throughput, read it from the aperture tables, and turn it into a
signal-to-noise ratio and an exposure time with a stated subtraction. You also have a
way to test the answer: simulate noisy images and measure the scatter.

The next page, [per-source records](per_source_records.md), opens the electron rates
themselves: what each source field holds and how the fields are produced. To compute
times for every planet of a scene at every time of a season, see
[exposure times for a scene](../how-to/exposure_times_for_a_scene.md). The analytic
calculator [jaxedith](https://jaxedith.readthedocs.io/en/latest/) computes the same
rates from radial curves without an image; its
[conventions page](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html) lists
the terms and the settings of each community code, and the
[three routes page](../explanation/three_routes.md) compares all three on one instrument.
