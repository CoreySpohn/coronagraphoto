---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Change the band, day, roll or exposure length

An {class}`optixstuff.Exposure` is a small immutable record that holds no scene and no
optics, so changing the observation means making a changed copy and reading the scene through
it again. This page shows which fields can be replaced on a copy and which change requires a new
{class}`optixstuff.SpectralSampling`.

The system is the one from the [first tutorial](../tutorials/first_image.md), rebuilt in the
folded cell.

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

## Observe on another day

`time_d` is days from `exposure.epoch`, the start of the collection. Replace it with
{func}`dataclasses.replace` and reuse the same sampling, because the wavelength nodes do not depend on
the day. The first figure shows where the planet is on each of the three days, and the second renders it
there.

```{code-cell} ipython3
from dataclasses import replace

days = (0.0, 40.6, 182.6)
half = 64 * 0.01 / 2
orbit = np.asarray(scene.positions(jnp.linspace(0.0, 365.25, 200)))[:, 0, :]
marks = np.asarray(scene.positions(jnp.array(days)))[:, 0, :]
fig, ax = plt.subplots(figsize=(3.4, 3.4), layout="constrained")
ax.plot(orbit[0], orbit[1], color="0.75", lw=1.5)
ax.plot(0.0, 0.0, "*", color=color["star leakage"], markersize=14, markeredgecolor="0.3")
ax.scatter(marks[0], marks[1], color=color["planet"], edgecolor="0.2", zorder=3)
for day, e, n in zip(days, marks[0], marks[1]):
    ax.annotate(f"day {day:g}", (e, n), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
ax.set_xlim(0.16, -0.16)
ax.set_ylim(-0.16, 0.16)
ax.set_aspect("equal")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
planets = [
    np.asarray(
        cp.expected(scene, observatory, replace(exposure, time_d=day), sampling=sampling).planet
    )[0]
    for day in days
]
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), layout="constrained")
ep.plot.compare_row(
    planets,
    [f"Day {day:g}" for day in days],
    axes=axes,
    extent=(half, -half, -half, half),
    floor=1e-5,
    cmap=cmap,
    cbar_label="e$^-$/s/pixel",
)
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
```

The planet moves along its orbit, and its brightness changes with its phase and its distance
from the star, so the three panels differ in position and in peak. The day also changes the
zodiacal light when the scene's zodi depends on the sightline; see
[local zodi from telescope geometry](local_zodi_from_telescope_orbit.md).

## Observe at another roll

The roll is the position angle of detector +y, measured north through east. It rotates the
sky on the detector without changing the sampling. The `roll_deg` argument of `build_exposure`
is shorthand for `pointing=ox.Pointing(roll_deg)`, so an existing exposure changes its roll by
replacing `pointing`.

```{code-cell} ipython3
rolls = (0.0, 90.0)
planets = [
    np.asarray(
        cp.expected(
            scene, observatory, replace(exposure, pointing=ox.Pointing(roll)), sampling=sampling
        ).planet
    )[0]
    for roll in rolls
]
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.1), layout="constrained")
ep.plot.compare_row(
    planets,
    [f"Roll {roll:g} deg" for roll in rolls],
    axes=axes,
    extent=(-half, half, -half, half),
    floor=1e-5,
    cmap=cmap,
    cbar_label="e$^-$/s/pixel",
)
for ax in axes:
    ax.set_xlabel("Detector x offset [arcsec]")
axes[0].set_ylabel("Detector y offset [arcsec]")
plt.show()
```

The axes of these panels are the detector's, with columns increasing to the right and rows
upward. At zero roll the planet sits left of the star, because east is to the left, and at 90
degrees north points to the right and east up, so the planet swings to the right. The
[orientation page](../explanation/image_orientation.md) states the rule and checks it.

## Observe in another band

A band changes the wavelength nodes and every spectral factor, so
a new exposure and a new sampling are built. The comparison below sums the pixels within
0.25 arcsec of the star, where the coronagraph's tables hold data at both wavelengths. The band must stay within the coronagraph
product's fractional width, so a wider band is split into tiles that are observed separately. The images below show the star's leakage in each band, on a scale that ends at the brightest pixel inside the dashed circle of 0.25 arcsec radius that the sums use. The corners of the blue band lie outside the region where the coronagraph's tables hold data at both wavelengths and saturate. The planet barely moves between the bands, which the first ratio printed below shows.

```{code-cell} ipython3
blue = cp.build_exposure(
    (Band(475.0, 525.0),),
    epoch=scene.epoch,
    instrument="imager",
    time_d=40.6,
    plan=exposure.plan,
)
blue_sampling = cp.build_sampling(observatory, blue, scene=scene)
green_rates = cp.expected(scene, observatory, exposure, sampling=sampling)
blue_rates = cp.expected(scene, observatory, blue, sampling=blue_sampling)
rows, columns = np.indices((64, 64))
inside = np.hypot(rows - 31.5, columns - 31.5) * 0.01 < 0.25  # within 0.25 arcsec of the star
for name in ("planet", "star_leakage", "local_zodi"):
    blue_sum = np.asarray(getattr(blue_rates, name))[0][inside].sum()
    green_sum = np.asarray(getattr(green_rates, name))[0][inside].sum()
    print(f"{name:13s} blue band / green band: {blue_sum / green_sum:.2f}")

leakage = [np.asarray(blue_rates.star_leakage)[0], np.asarray(green_rates.star_leakage)[0]]
inside_peak = max(float(image[inside].max()) for image in leakage)
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
ep.plot.compare_row(
    leakage,
    ["Star leakage, 475 to 525 nm", "Star leakage, 525 to 575 nm"],
    axes=axes,
    extent=(half, -half, -half, half),
    floor=1e-4,
    vmax=inside_peak,
    cmap=cmap,
    cbar_label="e$^-$/s/pixel",
)
for ax in axes:
    ax.add_patch(plt.Circle((0.0, 0.0), 0.25, fill=False, color="w", linestyle="--", lw=1.0))
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
```

Several bands in one exposure give one image per band along the leading axis, each with its own
nodes. A band wider than the product allows is refused with the tiles that fit; passing
`allow_wide_bands=True` to `build_sampling` accepts the product's blur at one scale.

## Observe for longer

The frame plan sets the number of frames and the length of each. It affects `observe`, which
draws one noisy image for the whole plan, and the noise terms that scale per frame, but not
the mean rates that `expected` returns. The two noisy images below are divided by their exposure times, so both are in electrons per second per pixel on one scale, and the longer exposure shows the same field with less scatter.

```{code-cell} ipython3
short = replace(exposure, plan=FramePlan(frame_time_s=100.0, n_frames=4))
long = replace(exposure, plan=FramePlan(frame_time_s=100.0, n_frames=100))
noisy = []
for label, ex in (("4 frames", short), ("100 frames", long)):
    data = cp.observe(jax.random.PRNGKey(0), scene, observatory, ex, sampling=sampling)
    seconds = ex.plan.n_frames * ex.plan.frame_time_s
    noisy.append(np.asarray(data.image.data)[0] / seconds)
    print(f"{label:10s} electrons in the image: {float(data.image.data.sum()):.0f}")

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
ep.plot.compare_row(
    noisy,
    ["4 frames (400 s)", "100 frames (10 000 s)"],
    axes=axes,
    extent=(half, -half, -half, half),
    floor=1e-3,
    cmap=cmap,
    cbar_label="e$^-$/s/pixel",
)
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
```

Electrons collected grow with the number of frames. The total of the 100 frames is
25 times that of the 4, as it should be for the same rate.

## Reuse what you can

| Changed | New `Exposure` | New `SpectralSampling` | Response and record |
|---|---|---|---|
| Day (`time_d`) | replace | keep | keep, read at the new time |
| Roll | replace `pointing` | keep | keep, pass `roll_deg` to `aperture_rates` |
| Frame plan | replace | keep | keep |
| Band | build | build | rebuild |
| Instrument or coronagraph | build | build | rebuild |
