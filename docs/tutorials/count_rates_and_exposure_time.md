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
525 to 575 nm band, and the planet observed on day 40.6. The [jaxedith tutorials](https://jaxedith.readthedocs.io/en/latest/tutorials/exposure_time.html) observe
the planet on day 0 instead, where it is farther from the star in lambda/D.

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
cmap = hwostyle.colormaps.Colormaps("light").readouts
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
color = {name: styles[name]["color"] for name in ("planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal")}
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
instrument = Instrument(
    "imager",
    attenuating_elements=(ConstantThroughput(throughput=0.4),),
    coronagraph=coronagraph,
    detector=detector,
)
observatory = Observatory(Telescope(coronagraph.pupil), (instrument,))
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

The planet's electron rate in the aperture, $p$, is a product of factors, each of which can be
read from an object built earlier. The symbols are the ones of
[jaxedith](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html) and
[optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html):

- $F$, the star's photon flux density at the observer, in photons/s/m$^2$/nm,
- the planet's contrast, its flux divided by the star's, so that the planet's photon flux density
  is $P = F \times \mathrm{contrast}$,
- $\Delta\lambda$, the band width in nm,
- $A$, the collecting area of the telescope in m$^2$, and $T$, the throughput of the optical
  elements on the way (not the coronagraph and not the detector),
- the quantum efficiency of the detector, which turns photons into electrons,
- $\tau(s)$, the coronagraph's throughput at the planet's separation $s$, the fraction of the
  planet's light that falls inside a circular aperture of radius 0.7 $\lambda/D$ around it.

Then $p \approx A\,T\,P\,\tau(s)\,\Delta\lambda \times \mathrm{QE}$. Evaluating every factor at
one wavelength, 550 nm, makes this an estimate, not a calculation. Each factor is read from the
object that owns it, and printed.

```{code-cell} ipython3
time_d = 40.6
east, north = (float(v) for v in scene.positions(jnp.array([time_d]))[:, 0, 0])
lod_arcsec = float(coronagraph.frame.lod_to_arcsec(550.0))
separation_lod = np.hypot(east, north) / lod_arcsec

flux = float(star.photon_flux_density(wavelength_nm=550.0, time_d=0.0, dist_pc=10.0))
contrast = float(scene.contrasts(550.0, jnp.array([time_d]))[0, 0])
band = exposure.bands[0]
width_nm = band.high_nm - band.low_nm
area_m2 = float(coronagraph.pupil.collecting_area_m2)
throughput = float(instrument.attenuating_elements[0].throughput)
qe = float(detector.quantum_efficiency(550.0))
tau = float(coronagraph.curves().evaluate("throughput", separation_lod))

p_estimate = flux * contrast * width_nm * area_m2 * throughput * qe * tau
print(f"F = {flux:.3e} photons/s/m^2/nm, contrast = {contrast:.3e}, P = {flux * contrast:.3e}")
print(f"band width {width_nm:.0f} nm, area {area_m2:.2f} m^2, T = {throughput}, QE = {qe}")
print(f"separation {separation_lod:.2f} lambda/D, tau = {tau:.3f}")
print(f"planet rate, by hand: {p_estimate:.4f} electrons/s")
```

The collecting area is the one printed with the pupil in the previous tutorial. At this rate a thousand
seconds collects a few tens of planet electrons. The left panel below multiplies the factors in
order, so each bar spans the change one more factor makes to the running product (the units change down the rows, as written), and the right panel shows where
$\tau$ was read from the coronagraph's throughput curve.

```{code-cell} ipython3
steps = [
    ("$P$ (photons/s/m$^2$/nm)", flux * contrast),
    (r"$\times\,\Delta\lambda$ (photons/s/m$^2$)", flux * contrast * width_nm),
    (r"$\times\,A$ (photons/s)", flux * contrast * width_nm * area_m2),
    (r"$\times\,T$ (photons/s)", flux * contrast * width_nm * area_m2 * throughput),
    (r"$\times\,\tau$ (photons/s)", flux * contrast * width_nm * area_m2 * throughput * tau),
    (r"$\times\,$QE (electrons/s)", p_estimate),
]
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), layout="constrained")
before = steps[0][1]
axes[0].plot(before, 0, "o", color="0.4")
for k, (label, value) in enumerate(steps[1:], start=1):
    axes[0].barh(k, abs(value - before), left=min(before, value), color=color["planet"] if k == len(steps) - 1 else "0.6")
    before = value
axes[0].set_yticks(range(len(steps)), [label for label, _ in steps], fontsize=8)
axes[0].invert_yaxis()
axes[0].set_xscale("log")
axes[0].set_xlim(1e-4, 3.0)
axes[0].set_xlabel("Running product, in the unit written on each row")
sep_grid = np.linspace(2.0, 25.0, 300)
axes[1].plot(sep_grid, coronagraph.curves().evaluate("throughput", sep_grid), color="0.4")
axes[1].plot(separation_lod, tau, "o", color=color["planet"], label=rf"planet, {separation_lod:.2f} $\lambda/D$")
axes[1].set_xlabel(r"Separation [$\lambda/D$]")
axes[1].set_ylabel(r"Coronagraph throughput $\tau$")
axes[1].legend(frameon=False, loc="lower right")
plt.show()
```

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

The weights add up to a few pixels, and the hand estimate lands within a few tens of percent of
the image sum, a little high. Two shortcuts could be responsible: the band was treated as one
wavelength, and $\tau$ was read from a curve measured with the YIP's own fine sampling, while the image
sums an aperture of only a few 10 mas pixels. The first can be tested by repeating the hand
estimate at each of the twelve wavelength nodes of the band with its weight.

```{code-cell} ipython3
nodes = np.asarray(sampling.quadrature.nodes_nm)[0]
node_weights = np.asarray(sampling.quadrature.weights_nm)[0]
by_nodes = 0.0
for wavelength, weight in zip(nodes, node_weights):
    lod = float(coronagraph.frame.lod_to_arcsec(wavelength))
    node_flux = float(star.photon_flux_density(wavelength_nm=wavelength, time_d=0.0, dist_pc=10.0))
    node_contrast = float(scene.contrasts(wavelength, jnp.array([time_d]))[0, 0])
    node_tau = float(coronagraph.curves().evaluate("throughput", np.hypot(east, north) / lod))
    by_nodes += node_flux * node_contrast * weight * area_m2 * throughput * qe * node_tau
print(f"hand estimate over the nodes: {by_nodes:.4f} electrons/s")
print(f"hand estimate at 550 nm:      {p_estimate:.4f} electrons/s")
```

The band is not the cause. The estimate over the nodes matches the single-wavelength estimate, because the
star's flux, the contrast and $\tau$ barely change across 50 nm. The second shortcut can be tested
by repeating the image sum on a finer detector, which samples the same aperture with more pixels
and leaves everything else alone.

```{code-cell} ipython3
def planet_aperture_sum(pixel_scale_arcsec, n_pixels):
    fine = Detector(
        pixel_scale_arcsec=pixel_scale_arcsec,
        shape=(n_pixels, n_pixels),
        qe=qe,
        dark_current_e_per_pixel_s=float(detector.dark_current_e_per_pixel_s),
        clock_induced_charge_e_per_pixel_frame=float(detector.clock_induced_charge_e_per_pixel_frame),
    )
    fine_observatory = Observatory(
        Telescope(coronagraph.pupil),
        (Instrument("imager", attenuating_elements=instrument.attenuating_elements, coronagraph=coronagraph, detector=fine),),
    )
    fine_sampling = cp.build_sampling(fine_observatory, exposure, scene=scene)
    fine_images = cp.expected(scene, fine_observatory, exposure, sampling=fine_sampling)
    grid = Image(
        jnp.ones((n_pixels, n_pixels)),
        fine.grid.to_lod(550.0, coronagraph.at_wavelength(550.0).source_grid.frame),
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )
    fine_weights = np.asarray(
        rule.weights(grid, (float(x_arcsec) / lod_arcsec, float(y_arcsec) / lod_arcsec))
    )
    return float((np.asarray(fine_images.planet)[0] * fine_weights).sum())

scales = (0.01, 0.005, 0.0025)
fine_sums = [planet_aperture_sum(scale, n) for scale, n in zip(scales, (64, 128, 128))]
for scale, value in zip(scales, fine_sums):
    print(f"pixel {scale * 1000:.1f} mas: image sum {value:.4f} electrons/s")

fig, ax = plt.subplots(figsize=(4.4, 3.0), layout="constrained")
ax.plot(np.array(scales) * 1000, fine_sums, "o-", color="0.15", label="image sum")
ax.axhline(p_estimate, color="0.5", linestyle="--", label="hand estimate")
ax.annotate(f"{fine_sums[0] / p_estimate - 1:+.0%}", (10.0, fine_sums[0]), textcoords="offset points", xytext=(-6, 8), ha="right", fontsize=8)
ax.set_ylim(0.0, 1.15 * p_estimate)
ax.set_xlabel("Pixel scale [mas]")
ax.set_ylabel("Planet rate [e$^-$/s]")
ax.legend(frameon=False, loc="lower left")
plt.show()
```

The image sum climbs toward the hand estimate as the pixels shrink, so most of the gap is
how coarsely a 10 mas grid samples a circle of radius 0.7 $\lambda/D$. The remainder is the
interpolation of the planet's image between positions. The detector keeps its 10 mas pixels for
the rest of the page, because the simulated observations and the tables both use them, and
the image sum at that scale is the answer they should reproduce. The zoom below shows the planet's image, the weights the aperture gives each pixel, and the weighted pixels whose sum is the rate.

```{code-cell} ipython3
half = 64 * 0.01 / 2
planet_electrons = np.asarray(images.planet)[0]
zoom = dict(extent=(half, -half, -half, half))
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), layout="constrained")
ep.plot.imshow_log(
    planet_electrons, ax=axes[0], floor=1e-5, cmap=cmap, colorbar=False, **zoom
)
axes[1].imshow(weights, extent=zoom["extent"], cmap="gray_r", vmin=0.0, vmax=1.0, origin="lower")
ep.plot.imshow_log(
    planet_electrons * weights, ax=axes[2], floor=1e-5, cmap=cmap, colorbar="figure", cbar_label="e$^-$/s/pixel", **zoom
)
axes[0].set_title("Planet image")
axes[1].set_title("Aperture weights $w$")
axes[2].set_title(r"$w_i\,r_i$")
for ax in axes:
    circle = plt.Circle((east, north), 0.7 * lod_arcsec, fill=False, color="0.2", lw=1.4)
    ax.add_patch(circle)
    ax.set_xlim(east + 0.035, east - 0.035)  # zoom on the planet, east to the left
    ax.set_ylim(north - 0.035, north + 0.035)
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
axes[0].legend(handles=[circle], labels=[r"radius $0.7\,\lambda/D$"], loc="upper right", fontsize=7)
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

The first table is the response. Its throughput, a mean over a ring of positions at each separation, has the
shape of the curve of the coronagraph read by hand above but lies below it, by the ratios the cell prints, because
10 mas pixels sample the aperture coarsely, and its spread around the ring says how much the ring mean hides.
Beyond about 20 $\lambda/D$ the rings leave the detector and the spread grows. The vertical line is the planet's
separation.

```{code-cell} ipython3
ring_arcsec = np.arange(response.throughput.shape[-1]) * float(response.separation_step_arcsec)
ring_lod = ring_arcsec / lod_arcsec
mid = response.throughput.shape[2] // 2
ring_mean = np.asarray(response.throughput)[0, 0, mid]
ring_std = np.asarray(response.throughput_ring_std)[0, mid]
supported = np.asarray(response.throughput_supported)[0, mid]
curve_lod = np.linspace(ring_lod[supported].min(), ring_lod[supported].max(), 200)
fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
ax.plot(curve_lod, coronagraph.curves().evaluate("throughput", curve_lod), color="0.6", label="curve of the coronagraph")
ax.errorbar(ring_lod[supported], ring_mean[supported], ring_std[supported], fmt="o", color="0.15", ms=3, label="response, ring mean and spread")
ax.axvline(separation_lod, color=color["planet"], linestyle="--", label="planet")
ax.set_xlabel(r"Separation [$\lambda/D$]")
ax.set_ylabel("Aperture throughput")
ax.legend(frameon=False, loc="lower right", fontsize=8)
plt.show()
inside = supported & (ring_lod > 8) & (ring_lod < 20)
ratio = ring_mean[inside] / coronagraph.curves().evaluate("throughput", ring_lod[inside])
print(f"response / curve from 8 to 20 lambda/D: {ratio.min():.2f} to {ratio.max():.2f}")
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
residual fractions, which set $f_2$ from the star's leakage and the exozodi (this scene has no
exozodi, so that fraction is zero here), and the background variance factor $m$, which multiplies the variance of every source except the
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
dark = float(detector.dark_current_e_per_pixel_s)
cic = float(detector.clock_induced_charge_e_per_pixel_frame)
dark_and_cic = n_var * (dark + cic / frame_time_s)  # per second, per aperture
residual = 1 / 30  # speckle residual fraction, the optixstuff and jaxedith value

def time_by_hand(m, target=7.0):
    b = float(var.planet[0]) + m * (
        float(var.star_leakage[0]) + float(var.local_zodi[0]) + dark_and_cic
    )
    f2 = (residual * star_leak) ** 2
    return target**2 * b / (p**2 - target**2 * f2)

post_processing = ox.PostProcessing(residual, 0.0, background_variance_factor=2.0)
result = ox.exposure_time(
    electrons, detector, 7.0, frame_time_s=frame_time_s, post_processing=post_processing
)
print(f"by hand, m = 2:          {time_by_hand(2.0):.1f} s")
print(f"optixstuff.exposure_time: {float(result.time_s[0]):.1f} s, valid = {bool(result.valid[0])}")
```

The variance rate $b$ is built from the terms in `time_by_hand`. The figure adds them one at a time, each
bar starting where the last one ended: the planet's own shot noise, then the star's leakage, the zodi
and the detector's dark current and clock-induced charge, each counted $m = 2$ times.

```{code-cell} ipython3
terms = [
    ("planet", float(var.planet[0]), color["planet"]),
    ("star leakage", 2.0 * float(var.star_leakage[0]), color["star leakage"]),
    ("local zodi", 2.0 * float(var.local_zodi[0]), color["local zodi"]),
    ("dark and CIC", 2.0 * dark_and_cic, color["detector"]),
]
fig, ax = plt.subplots(figsize=(5.4, 2.8), layout="constrained")
left = 0.0
for k, (label, value, c) in enumerate(terms):
    ax.barh(k, value, left=left, color=c)
    left += value
ax.barh(len(terms), left, color="0.4")
ax.set_yticks(range(len(terms) + 1), [label for label, _, _ in terms] + ["total, $b$"])
ax.invert_yaxis()
ax.set_xlabel(r"Variance rate in the aperture [e$^-$/s]")
plt.show()
```

The two agree to rounding, because the library implements this equation. What the
library adds is the detector's statistics for $b$ and the bookkeeping for many planets at once.
The time is continuous; a real exposure is a whole number of frames.

The frame time of 100 s is a choice. The photon-counting convention of AYO and pyEDITH picks the frame
time so that a pixel holds a fixed small number of electrons per frame, and
{func}`jaxedith.photon_counting_frame_time` implements it. The cell below reads that frame time from the same
rates and recomputes the exposure time.

```{code-cell} ipython3
import jaxedith

pc_frame_s = float(jaxedith.photon_counting_frame_time(rates, detector)[0])
pc_result = ox.exposure_time(
    electrons, detector, 7.0, frame_time_s=pc_frame_s, post_processing=post_processing
)
change = float(pc_result.time_s[0]) / float(result.time_s[0]) - 1
print(f"photon-counting frame time {pc_frame_s:.1f} s gives {float(pc_result.time_s[0]):.1f} s, {change:+.1%} against 100 s")
```

The frame time barely moves the answer here, because dark current and clock-induced charge are small beside the
sky and the leakage, so the 100 s frames used for the images are a fair choice for the time as well.

The [jaxedith tutorial](https://jaxedith.readthedocs.io/en/latest/tutorials/exposure_time.html) works the
same calculation for a system with an exozodi, a flat toy leakage curve, the planet at day 0 (a larger
separation than here) and the photon-counting frame time, and finds a much longer time. Most of the difference is the exozodi, which carries
most of the variance there and is absent here. The toy leakage, which is larger than this
coronagraph's, comes next. Counting the aperture with squared pixel weights in the variance (an ideal aperture
in jaxedith has variance equal to the mean) also shortens the time here, and the planet's rate, the zodi
and the frame time matter least.

```{code-cell} ipython3
no_reference = ox.PostProcessing(residual, 0.0, background_variance_factor=1.0)
t_grid = np.geomspace(100.0, 20000.0, 60)
fig, ax = plt.subplots(figsize=(4.8, 3.4), layout="constrained")
for m, pp, c, ls in ((2.0, post_processing, "0.15", "-"), (1.0, no_reference, "0.55", "--")):
    snr_t = [float(ox.snr(electrons, detector, t, frame_time_s=frame_time_s, post_processing=pp)[0]) for t in t_grid]
    ax.loglog(t_grid, snr_t, color=c, linestyle=ls, label=f"$m = {m:g}$")
ax.axhline(7.0, color=color["planet"], linewidth=1.0, label="target S/N = 7")
ax.plot(float(result.time_s[0]), 7.0, "o", color="0.15")
ax.annotate(f"{float(result.time_s[0]):.0f} s", (float(result.time_s[0]), 7.0), textcoords="offset points", xytext=(6, -12), fontsize=8)
ax.set_yticks([2, 3, 5, 7, 10, 20, 30])
ax.yaxis.set_major_formatter(plt.ScalarFormatter())
ax.minorticks_off()
ax.set_xlabel("Exposure time [s]")
ax.set_ylabel("Signal-to-noise ratio")
ax.legend(frameon=False, loc="lower right")
plt.show()
```

Both curves rise as $\sqrt{t}$, the straight line of slope one half on a log-log plot. The
horizontal line marks the target and the dot the time at $m = 2$. Counting each background twice moves the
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

The histogram below shows what was measured: the aperture sums of the thousand draws. The scatter of
that histogram is the noise, and the dotted line marks where the mean would sit without the planet, so the arrow is the signal.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
mean_sum = sums.mean()
ax.hist(sums, bins=30, color="0.6")
ax.axvline(mean_sum, color="0.3", linestyle="--", label="mean of the draws")
ax.axvline(mean_sum - planet_counts, color=color["planet"], linestyle=":", label="mean without the planet")
ax.set_xlim(mean_sum - planet_counts - 3 * sums.std(), mean_sum + 4 * sums.std())
ax.annotate("", (mean_sum - planet_counts, ax.get_ylim()[1] * 0.9), (mean_sum, ax.get_ylim()[1] * 0.9), arrowprops=dict(arrowstyle="<->", color=color["planet"]))
ax.text(mean_sum - planet_counts / 2, ax.get_ylim()[1] * 0.93, "planet counts", color=color["planet"], ha="center", fontsize=8)
ax.set_xlabel("Electrons in the aperture, one draw")
ax.set_ylabel("Draws")
ax.legend(frameon=False, loc="center left", fontsize=8)
plt.show()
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
