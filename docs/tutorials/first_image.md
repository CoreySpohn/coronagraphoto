---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Simulate a detector image, one piece at a time

A coronagraph removes most of a star's light and leaves a faint planet next to a sea of
leaked starlight, zodiacal light and detector noise. Before anyone builds the instrument
they want to know what that picture looks like: is the planet visible, how bright is the
background beside it, and how does the answer change when the pixel scale, the throughput
or the day of the observation changes? This tutorial builds that picture for a Sun-like
star 10 pc away with an Earth-like planet at 1 AU, one object at a time, printing the main
objects as they are built.

An image needs three descriptions, and each has one owner:

- a scene, the sky around one star, from [skyscapes](https://skyscapes.readthedocs.io/en/latest/),
- an observatory, a telescope with named instrument configurations (a coronagraph and a
  detector each), from [optixstuff](https://optixstuff.readthedocs.io/en/latest/),
- an exposure, the commanded event (which bands, which day, which roll), also from optixstuff.

{mod}`coronagraphoto` holds none of them. It reads all three and returns the electrons
the detector would collect.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.constants import Mearth2kg, Msun2kg, rad2arcsec
from optixstuff import (
    ConstantThroughput,
    Detector,
    FramePlan,
    Instrument,
    Observatory,
    Telescope,
)
from optixstuff.spectral import Band
from skyscapes import AYOZodi, Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip

import coronagraphoto as cp

jax.config.update("jax_enable_x64", True)
hwostyle.use("light")
cmap = hwostyle.colormaps.Colormaps("light").readouts  # the colour map for detector images
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
color = {name: styles[name]["color"] for name in ("planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal")}
```

```{code-cell} ipython3
:tags: [hide-cell]

import logging

matplotlib = __import__("matplotlib")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
logging.getLogger("yippy").setLevel(logging.ERROR)
```

## The scene

A scene is built from a star, a planet and the orbit that connects them. Here is the
shared example system of this documentation, the same one the
[orbix](https://orbix.readthedocs.io/en/latest/) and
[skyscapes](https://skyscapes.readthedocs.io/en/latest/tutorials/first_scene.html) tutorials
use: a Sun-like star, an Earth-like planet with a Lambert albedo of 0.3 on a nearly circular
orbit at 1 AU tilted 60 degrees from face-on, and the zodiacal light of the solar system
as seen from an observer at that sky position. The skyscapes tutorial builds each piece
in turn, so here the construction is one cell.

```{code-cell} ipython3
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
print(scene)
```

The scene answers questions about the sky in days from its own epoch. `scene.positions(times_d)`
returns an array of shape `(2, planets, times)`: the first axis holds the east and north offsets
of each planet from its star, in arcseconds, the second picks the planet and the third the time. This
scene has one planet, so `[:, 0, :]` is a `(2, times)` table. The offsets at four times through the year:

```{code-cell} ipython3
times_d = jnp.array([0.0, 40.6, 91.3, 182.6])
positions = scene.positions(times_d)
print("shape:", positions.shape)
print("days: ", np.asarray(times_d))
print("east: ", np.round(positions[0, 0], 4))
print("north:", np.round(positions[1, 0], 4))
```

The offsets are easier to read as a path on the sky. The grey curve is the planet's year, the star
sits at the origin, and east is to the left as on the sky.

```{code-cell} ipython3
orbit = np.asarray(scene.positions(jnp.linspace(0.0, 365.25, 200)))[:, 0, :]
fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
ax.plot(orbit[0], orbit[1], color="0.75", lw=1.5, zorder=1)
ax.plot(0.0, 0.0, "*", color=color["star leakage"], markersize=14, markeredgecolor="0.3", label="star", zorder=2)
ax.scatter(np.asarray(positions[0, 0]), np.asarray(positions[1, 0]), color=color["planet"], edgecolor="0.2", zorder=3, label="planet")
for day, e, n in zip(np.asarray(times_d), np.asarray(positions[0, 0]), np.asarray(positions[1, 0])):
    ax.annotate(f"day {day:g}", (e, n), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
ax.set_xlim(0.16, -0.16)
ax.set_ylim(-0.16, 0.16)
ax.set_aspect("equal")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.show()
```

On day 0 the planet is due north of the star, about a tenth of an arcsecond away. The orbit
is tilted, so over a year the planet traces a thin ellipse north to south and its distance
from the star changes by roughly a factor of two. Which of these days can a coronagraph see?
That depends on the coronagraph.

## The coronagraph

A coronagraph is described by a Yield Input Package (YIP), a directory of images that
records how the instrument treats a point source at every position in the field. yippy
reads it, and `fetch_yip` downloads a small public one on first use: an actively corrected
vortex design for a 7.2 m telescope, labelled EAC1. `prepare()` turns the files into
the object that the simulator reads.

```{code-cell} ipython3
coronagraph = open_yip(fetch_yip("eac1_aavc_2d")).prepare()
print(coronagraph)
print(coronagraph.pupil)
```

Two curves summarise it. The throughput is the fraction of a planet's light that lands in a
circular aperture of radius 0.7 $\lambda/D$ centred on the planet, and the leakage is the
fraction of the star's light that lands in the same aperture at the same place. Both are
functions of the separation from the star in units of $\lambda/D$, the diffraction scale of
the telescope.

```{code-cell} ipython3
curves = coronagraph.curves()
separation = np.linspace(2.0, 25.0, 300)
throughput = curves.evaluate("throughput", separation)
leakage = curves.evaluate("leakage_fraction", separation, stellar_diameter_lod=0.0)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.8), layout="constrained")
axes[0].plot(separation, throughput, color=color["planet"])
axes[1].semilogy(separation, leakage, color=color["star leakage"])
for ax in axes:
    ax.axvline(curves.iwa_lod, color="0.5", linestyle=":", label="inner working angle")
    ax.set_xlabel(r"Separation [$\lambda/D$]")
axes[0].set_ylabel("Planet throughput")
axes[1].set_ylabel("Star leakage fraction")
axes[0].legend(frameon=False, loc="lower right")
plt.show()
print(f"inner working angle: {curves.iwa_lod:.2f} lambda/D")
print(f"throughput at the inner working angle: {float(curves.evaluate('throughput', curves.iwa_lod)):.3f}")
print(f"largest throughput in the plotted range: {throughput.max():.3f}")
```

The dotted line is the inner working angle (IWA). The YIP's curves define it as the first
separation where the throughput reaches half of its maximum, so it is a convention that marks where
the throughput has fallen to about half of its plateau, not an edge. The coronagraph passes planet
light on both sides of it, and the cell prints the throughput there beside the plateau. Inside the
IWA the throughput keeps falling and the star's leakage peaks just beyond it, so a survey would
not attempt a planet there. The simulator itself applies no cut: it renders a planet inside the IWA with the
throughput it has at that position.

The horizontal axis is in units of $\lambda/D$, the diffraction scale of the telescope: the
wavelength over the diameter, in arcseconds. The diameter comes from the pupil printed above.

```{code-cell} ipython3
diameter_m = float(coronagraph.pupil.circumscribed_diameter_m)
lod_arcsec = 550e-9 / diameter_m * rad2arcsec
print(f"lambda/D at 550 nm, by hand from a {diameter_m:.1f} m diameter: {lod_arcsec:.5f} arcsec")
print(f"lambda/D from the YIP frame: {float(coronagraph.frame.lod_to_arcsec(550.0)):.5f} arcsec")
```

Now the days can be sorted. Dividing each separation by $\lambda/D$ puts it on the same scale
as the working angle:

```{code-cell} ipython3
separation_arcsec = jnp.hypot(*positions[:, 0, :])
for day, separation_lod in zip(times_d, separation_arcsec / lod_arcsec):
    print(f"day {float(day):6.1f}: {float(separation_lod):5.2f} lambda/D")
print(f"inner working angle: {curves.iwa_lod:.2f} lambda/D")
```

The same path with the working angle drawn as a circle shows which days fall outside it. Filled markers
are outside the working angle and the open one is inside.

```{code-cell} ipython3
iwa_arcsec = curves.iwa_lod * lod_arcsec
outside = np.asarray(separation_arcsec) > iwa_arcsec
fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
ax.plot(orbit[0], orbit[1], color="0.75", lw=1.5, zorder=1)
ax.add_patch(plt.Circle((0.0, 0.0), iwa_arcsec, fill=False, color="0.4", linestyle=":", label="inner working angle"))
ax.plot(0.0, 0.0, "*", color=color["star leakage"], markersize=14, markeredgecolor="0.3", zorder=2)
for day, e, n, out in zip(np.asarray(times_d), np.asarray(positions[0, 0]), np.asarray(positions[1, 0]), outside):
    ax.scatter(e, n, s=60, facecolor=color["planet"] if out else "none", edgecolor="0.2", linewidth=1.5, zorder=3)
    ax.annotate(f"day {day:g}", (e, n), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
ax.set_xlim(0.16, -0.16)
ax.set_ylim(-0.16, 0.16)
ax.set_aspect("equal")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
ax.scatter([], [], s=60, facecolor=color["planet"], edgecolor="0.2", label="outside")
ax.scatter([], [], s=60, facecolor="none", edgecolor="0.2", linewidth=1.5, label="inside")
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.show()
```

Day 91.3 puts the planet inside the working angle, where a survey would not look. Days 0 and
182.6 are outside it, but the planet lies on the north-south axis, so an image cannot tell east
from west. Day 40.6 is outside the working angle and has the planet well to one side of the
axis, so east and north are both exercised. That is the day the rest of this page uses.

## The telescope, the instrument and the observatory

The YIP was computed for a particular pupil, and the telescope must match it, so the
telescope is built from the pupil the YIP carries. An {class}`optixstuff.Instrument` is one
named configuration of the optical path, with these inputs:

- `name`, the string an exposure uses to select it,
- `attenuating_elements`, the optical elements whose transmission multiplies every
  source, here a single constant throughput of 0.4, a round number standing in for the mirror coatings and the other optics,
- `coronagraph`, the object above,
- `detector`, which turns photons into electrons and owns every noise term.

The detector is a {class}`optixstuff.Detector`: a pixel scale, an image shape, a quantum
efficiency, a dark current, clock-induced charge per frame and a read noise. These values
describe an electron-multiplying CCD with negligible read noise.

A pixel scale of 10 mas (milliarcseconds) is a choice. Sampling the point-spread function at the Nyquist rate
needs a pixel no larger than half of $\lambda/D$, and the cell below prints that size at
550 nm. A 10 mas pixel is a little coarser, a common compromise between sampling and field
of view for a first look.

```{code-cell} ipython3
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
print(instrument)
print(f"Nyquist pixel at 550 nm: {lod_arcsec / 2 * 1000:.1f} mas")
print(f"field of view: {64 * 0.01:.2f} arcsec = {64 * 0.01 / lod_arcsec:.1f} lambda/D across")
```

The left panel below puts the detector on the sky of the previous figures: the square is its 0.64 arcsec field,
which holds the whole orbit, and the small filled square at its corner is one 10 mas pixel.
The right panel follows the fraction of a planet's photons that survive the optics and the detector. The
coronagraph's own throughput is a function of separation and joins in a later tutorial.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained", gridspec_kw={"width_ratios": [1, 1.2]})
fov = 64 * 0.01
axes[0].add_patch(plt.Rectangle((fov / 2, -fov / 2), -fov, fov, fill=False, color="0.2", lw=1.5))
axes[0].add_patch(plt.Circle((0.0, 0.0), iwa_arcsec, fill=False, color="0.4", linestyle=":"))
axes[0].plot(orbit[0], orbit[1], color="0.75", lw=1.5)
axes[0].plot(0.0, 0.0, "*", color=color["star leakage"], markersize=12, markeredgecolor="0.3")
axes[0].add_patch(plt.Rectangle((fov / 2, -fov / 2), -0.01, 0.01, color="0.2"))
axes[0].set_xlim(0.36, -0.36)
axes[0].set_ylim(-0.36, 0.36)
axes[0].set_aspect("equal")
axes[0].set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
stages = [("photons entering", 1.0), ("after the optics, $T$", 0.4), ("after the detector, QE", 0.4 * 0.9)]
for i, (label, value) in enumerate(stages):
    axes[1].barh(i, value, color=color["planet"] if i == len(stages) - 1 else "0.6")
    axes[1].text(value + 0.02, i, f"{value:.2f}", va="center", fontsize=9)
axes[1].set_yticks(range(len(stages)), [label for label, _ in stages])
axes[1].invert_yaxis()
axes[1].set_xlim(0.0, 1.15)
axes[1].set_xlabel("Fraction of the planet's photons remaining")
plt.show()
```

An {class}`optixstuff.Observatory` holds one telescope and its instruments, so that a second
configuration (a spectrograph, a second coronagraph) can share the telescope.

## The exposure and the wavelengths

An exposure says when and what to observe. It holds no scene and no optics, so the same
exposure serves any target. Its inputs are:

- the `bands`, a sequence of wavelength intervals in nm,
- the `epoch`, the date that `time_d` counts from (the scene's epoch here),
- the `instrument` name,
- `time_d`, the start of the collection in days from `epoch`,
- `roll_deg`, the position angle of detector +y, north through east (stored on the exposure as
  `pointing=optixstuff.Pointing(roll_deg)`),
- `plan`, a {class}`optixstuff.FramePlan` with the length of one frame and the number of frames.

The band is 525 to 575 nm because this YIP is a band-averaged product, 10 percent wide, and
the simulator refuses a band much wider than the product (its blur would be wrong). The
exposure is 36 frames of 100 s.

```{code-cell} ipython3
exposure = cp.build_exposure(
    (Band(525.0, 575.0),),
    epoch=scene.epoch,
    instrument="imager",
    time_d=40.6,
    roll_deg=0.0,
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)
print(exposure)
```

Photon rates depend on wavelength through the star's spectrum, the planet's albedo, the
detector's quantum efficiency and the zodi, so the simulator integrates over the band with a
few wavelength nodes and weights. {func}`coronagraphoto.build_sampling` chooses them from
what the observatory and the scene declare.

```{code-cell} ipython3
sampling = cp.build_sampling(observatory, exposure, scene=scene)
print(sampling.quadrature)
print("weights sum to the band width [nm]:", float(sampling.quadrature.weights_nm.sum()))
```

The weights are nanometre widths, so the sum of the weights is the width of the band, and a
rate per nanometre times the weights is a rate in the band. The nodes sit on the star's spectrum
(left) and carry the weights (right):

```{code-cell} ipython3
nodes_nm = np.asarray(sampling.quadrature.nodes_nm)[0]
weights_nm = np.asarray(sampling.quadrature.weights_nm)[0]
grid_nm = np.linspace(525.0, 575.0, 100)
flux_curve = np.asarray(star.photon_flux_density(wavelength_nm=jnp.asarray(grid_nm), time_d=0.0, dist_pc=10.0))
flux_nodes = np.asarray(star.photon_flux_density(wavelength_nm=jnp.asarray(nodes_nm), time_d=0.0, dist_pc=10.0))
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained")
axes[0].plot(grid_nm, flux_curve / 1e6, color=color["star leakage"], label="star")
axes[0].plot(nodes_nm, flux_nodes / 1e6, "o", color="0.2", label="nodes")
axes[0].set_ylabel("Star flux density\n"r"[$10^6$ photons/s/m$^2$/nm]")
axes[0].legend(frameon=False)
axes[1].vlines(nodes_nm, 0.0, weights_nm, color="0.2", lw=3)
axes[1].set_ylim(0.0, None)
axes[1].set_ylabel("Weight [nm]")
for ax in axes:
    ax.set_xlabel("Wavelength [nm]")
plt.show()
```

## A noiseless image

{func}`coronagraphoto.expected` renders the mean electron rate in every pixel: for each
node it renders each source through the coronagraph, applies the detector's quantum
efficiency, and adds the results with the node weights.

```{code-cell} ipython3
rates = cp.expected(scene, observatory, exposure, sampling=sampling)
print(rates)
```

The printout lists six image fields, one per source, each with a leading axis for the band and the
two detector axes, and some bookkeeping: `bands`, `carrier` (`electron` here, `photon` before the
detector), `quadrature` (empty because the band is already integrated) and the aperture fields
`n_pix` and `variance` (empty for images), and two flags that mark pixels the coronagraph data do
not cover. The planet, the leaked starlight and the local zodi
are nonzero here. The exozodi, the thermal emission of a warm telescope and the field
sources are zero because this scene and instrument have none. The three maps, each on its own
scale because they differ by orders of magnitude:

```{code-cell} ipython3
half = 64 * 0.01 / 2
extent = (half, -half, -half, half)  # east to the left, north up
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), layout="constrained")
for ax, name in zip(axes, ("planet", "star_leakage", "local_zodi")):
    ep.plot.imshow_log(
        np.asarray(getattr(rates, name))[0],
        ax=ax,
        extent=extent,
        floor=1e-6,
        cmap=cmap,
        cbar_label="e$^-$/s/pixel",
    )
    ax.set_title(name.replace("_", " "))
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
```

The planet is a single compact blob, the star's leakage is a pattern of speckles that fills
the field, and the local zodi is a nearly flat floor with a hole at the centre where the
coronagraph blocks the sky as well. The coronagraph's response multiplies all three.

The planet should be where the scene says it is. The scene's east and north offsets, the
pixel size and the orientation rule (east to the left and north up at zero roll) fix the
pixel by hand, and the brightest pixel of the planet image should be next to it.

```{code-cell} ipython3
east, north = scene.positions(jnp.array([40.6]))[:, 0, 0]
column = 31.5 - float(east) / 0.01  # columns increase to the west
row = 31.5 + float(north) / 0.01  # rows increase to the north
peak_row, peak_col = np.unravel_index(np.argmax(rates.planet[0]), (64, 64))
print(f"expected pixel (column, row): ({column:.1f}, {row:.1f})")
print(f"brightest planet pixel:        ({peak_col}, {peak_row})")
```

The same check as a picture: the cross is the pixel the scene and the orientation rule predict, and the
square is the brightest pixel of the planet image.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(3.8, 3.4), layout="constrained")
ep.plot.imshow_log(
    np.asarray(rates.planet)[0], ax=ax, extent=extent, floor=1e-5, cmap=cmap, colorbar="figure", cbar_label="e$^-$/s/pixel"
)
ax.plot(float(east), float(north), "+", color="w", markersize=14, mew=1.5)
ax.add_patch(plt.Rectangle((half - peak_col * 0.01, -half + peak_row * 0.01), -0.01, 0.01, fill=False, color="w", lw=1.2))
ax.set_xlim(float(east) + 0.08, float(east) - 0.08)
ax.set_ylim(float(north) - 0.08, float(north) + 0.08)
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

The centre of a 64-pixel image is at 31.5 in both directions, because the optical axis lies
between the middle pixels of an even grid.
At zero roll, rows increase to the north and columns to the west. The
[orientation page](../explanation/image_orientation.md) draws the convention, and how it
rotates with `roll_deg`.

## Add the sources

The total image is the sum of the sources, and {meth}`optixstuff.Rates.total` adds every field in one call:
a Poisson-limited detector's mean is the sum. The left panel is the total. The right panel shows what the sum
hides, the fraction of each pixel's light that comes from the planet, which is close to one only in the pixels
of the planet's core.

```{code-cell} ipython3
total = rates.total()
planet_share = np.asarray(rates.planet)[0] / np.asarray(total)[0]
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2), layout="constrained")
ep.plot.imshow_log(
    np.asarray(total)[0], ax=axes[0], extent=extent, floor=1e-6, cmap=cmap, colorbar="figure", cbar_label="e$^-$/s/pixel"
)
share = axes[1].imshow(planet_share, extent=extent, origin="lower", cmap=hwostyle.colormaps.Colormaps("light").intensity, vmin=0.0, vmax=1.0)
fig.colorbar(share, ax=axes[1], label="Planet share of the pixel")
axes[0].set_title("Total")
axes[1].set_title("Planet fraction")
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
print(f"brightest planet pixel / brightest leakage pixel: {float(rates.planet.max() / rates.star_leakage.max()):.1f}")
```

In the sum the planet is the brightest feature of the field, but the ratio printed above
is not large: the brightest speckle is within a factor of a few of the planet's peak. The
leakage is a fixed pattern that a data-reduction step can model and remove, and the noise
is not, so the next question is what noise does to the picture.

## A noisy observation

{func}`coronagraphoto.observe` does what `expected` does and then draws a random image
from the detector's noise model: Poisson shot noise on every source, dark current,
clock-induced charge and read noise, for every frame in the plan. It takes a
JAX random key, and the same key gives the same image.

```{code-cell} ipython3
data = cp.observe(jax.random.PRNGKey(0), scene, observatory, exposure, sampling=sampling)
print(data)
```

The result is an {class}`optixstuff.ExposureData`: the image of electrons collected over all
the frames, the exposure that produced it, and the build stamps that record how it was made.
Dividing by the total exposure time gives a rate that can be set beside the noiseless image.

```{code-cell} ipython3
seconds = 36 * 100.0
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
ep.plot.compare_row(
    [np.asarray(total)[0] * seconds, np.asarray(data.image.data)[0]],
    ["Expected electrons", "One noisy draw"],
    axes=axes,
    extent=extent,
    floor=0.1,
    cmap=cmap,
    cbar_label="e$^-$ per pixel",
)
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
print(f"expected electrons: {float(total.sum() * seconds):.0f}")
print(f"drawn electrons:    {int(data.image.data.sum())}")
```

The noisy frame scatters around the expected one, and the totals agree to within the scatter that
counting statistics allow. The planet is still visible beside the star, now sitting on a floor of
shot noise. Another key gives another draw, and the average of many draws approaches the expected image.
`expected` gives the mean, for gradients and likelihoods, and `observe` shows what the noise does.

## What you can do now

You can describe a scene, a coronagraph, an instrument and an exposure, render the
noiseless rate of every source with `expected`, and draw a noisy detector image with
`observe`. You also know why each input exists: the pixel scale is set by
$\lambda/D$, the band by the width of the coronagraph product, and the day by whether the
planet is clear of the inner working angle.

The next page, [count rates and an exposure time](count_rates_and_exposure_time.md), asks how many seconds are needed
before the planet is detected at a chosen signal-to-noise ratio, and answers with the same
objects.
