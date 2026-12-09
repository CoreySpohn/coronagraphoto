---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Where the light in each pixel comes from

A simulated image has one property that no real image has: the simulator knows, in every
pixel, how much of the light came from the planet, how much from the leaked star, how much
from the zodiacal light and how much from an exozodiacal disk. That answer key is what
lets a data-reduction pipeline be tested honestly, what lets noise be split into its
sources, and what lets a design trade say which source limits a detection. This page opens
the records that hold it, one source at a time, and then uses them to subtract
the background from a noisy frame exactly.

The system is the one from the [first tutorial](first_image.md), with one addition: a
parametric exozodiacal disk, so that every source is present. The folded cell builds the
system, and the cell after it adds the disk.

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

## One record, six fields

Everything {func}`coronagraphoto.expected` returns is an {class}`optixstuff.Rates`, a record
with one field per kind of source. Each field is an image of electrons per second in
every pixel of the detector, with a leading band axis.

- `planet`, the light of the scene's planets, placed by the orbit and spread by the coronagraph's
  point-spread function at each position,
- `star_leakage`, the star's light that the coronagraph fails to remove, plus the speckle
  field of the instrument if it has one,
- `local_zodi`, the zodiacal light of the solar system along the line of sight, passed
  through the coronagraph's response to a uniform sky,
- `exozodi`, the scene's disk, convolved with the coronagraph's field-dependent response,
- `thermal`, the uniform emission of a warm telescope, from `Instrument.warm_emission`,
- `field_sources`, the light of unbound point sources and resolved galaxies in the field.

In the visible band used here the thermal emission of a room-temperature telescope is
many orders of magnitude below a single electron, so the field stays at zero, and the
scene has no field sources. The next cell adds a disk, since the disk is the one source that
needs a different kind of coronagraph object. A disk has structure on every scale, so the
simulator must apply the coronagraph's response at every position of the sky, not only the
planet's. `with_scene_operator()` builds the object that does that from the same YIP.

```{code-cell} ipython3
from skyscapes.disk import from_augereau
from zodi import SurfaceBrightnessDust

disk = from_augereau(
    sma_AU=jnp.array(3.0),
    alpha_in=jnp.array(5.0),
    alpha_out=jnp.array(-3.0),
    ksi0_AU=jnp.array(0.1),
    gamma=jnp.array(2.0),
    beta=jnp.array(1.0),
    rmin_AU=jnp.array(1.5),
    rmax_AU=jnp.array(5.0),
    wavelengths_nm=jnp.array([400.0, 1000.0]),
    g_HG_grid=jnp.array([0.4, 0.4]),
    Ag_grid=jnp.array([0.3, 0.3]),
    amplitude=SurfaceBrightnessDust(level=3, reference_radius_au=3.0),
    taper_width_AU=0.1,
    reference_wavelength_nm=550.0,
    n_los_nodes=41,
)
disk_scene = Scene.from_classical(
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
    disk=disk,
    midplane_inc_deg=60.0,
    midplane_position_angle_deg=60.0,
)
scene_coronagraph = coronagraph.with_scene_operator()
disk_observatory = Observatory(
    Telescope(scene_coronagraph.pupil),
    (
        Instrument(
            "imager",
            attenuating_elements=(ConstantThroughput(throughput=0.4),),
            coronagraph=scene_coronagraph,
            detector=detector,
        ),
    ),
)
disk_sampling = cp.build_sampling(disk_observatory, exposure, scene=disk_scene)
rates = cp.expected(disk_scene, disk_observatory, exposure, sampling=disk_sampling)
print(rates)
```

The six fields are drawn below as one number each, the electrons per second summed over the whole detector, so
the fields that hold nothing show as such. A marker on the left edge means the field is zero.

```{code-cell} ipython3
fields = ("planet", "star_leakage", "local_zodi", "exozodi", "thermal", "field_sources")
field_colors = [color["planet"], color["star leakage"], color["local zodi"], color["exozodi"], color["thermal"], "0.4"]
fig, ax = plt.subplots(figsize=(5.2, 2.8), layout="constrained")
for k, (name, c) in enumerate(zip(fields, field_colors)):
    value = float(np.asarray(getattr(rates, name)).sum())
    if value > 0:
        ax.plot(value, k, "o", color=c, ms=8)
    else:
        ax.plot(0.0, k, "o", mfc="none", mec=c, ms=8, transform=ax.get_yaxis_transform(), clip_on=False)
ax.set_xscale("log")
ax.set_yticks(range(len(fields)), [name.replace("_", " ") for name in fields])
ax.invert_yaxis()
ax.set_xlabel("Electrons/s over the whole detector")
plt.show()
```

The exozodi field is now nonzero. The disk's own geometry, its calibration and its
orientation are described in the skyscapes
[disk how-to](https://skyscapes.readthedocs.io/en/latest/how-to/add_a_disk.html).

## Each source alone, on one scale

Four fields are nonzero. The comparison that matters is between them, so they share one
logarithmic scale and one colorbar. A source that is dark in a panel is not unimportant
everywhere: it is simply fainter than the others at that position.

```{code-cell} ipython3
half = 64 * 0.01 / 2
names = ("planet", "star_leakage", "local_zodi", "exozodi")
fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.9), layout="constrained")
ep.plot.compare_row(
    [np.asarray(getattr(rates, name))[0] for name in names],
    [name.replace("_", " ") for name in names],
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

The planet is a compact source, bright for a few pixels and absent elsewhere. The star's
leakage and the local zodi fill the whole field. The exozodi is an extended glow
centred on the star and elongated along the disk's position angle, with the coronagraph's
dark hole carved out of the middle. Each panel peaks at a different level, and the shared
scale makes the planet's peak comparable with the brightest parts of the diffuse sources.

## The sum, and who dominates where

The total is the sum of the fields, and {meth}`optixstuff.Rates.total` is that sum. The share
of each source in the aperture around the planet says which one limits a detection there.

```{code-cell} ipython3
total = rates.total()
by_hand = sum(np.asarray(getattr(rates, name)) for name in ("planet", "star_leakage", "local_zodi", "exozodi", "thermal", "field_sources"))
print("largest difference between total() and the sum of fields:", float(np.abs(np.asarray(total) - by_hand).max()))

east, north = (float(v) for v in disk_scene.positions(jnp.array([40.6]))[:, 0, 0])
column = round(31.5 - east / 0.01)
row = round(31.5 + north / 0.01)
box = (slice(row - 1, row + 2), slice(column - 1, column + 2))
print("electrons/s in the 3 by 3 pixels around the planet:")
for name in names:
    print(f"  {name:13s} {float(np.asarray(getattr(rates, name))[0][box].sum()):.5f}")
```

The box and the four sums are drawn below: the total image with the 3 by 3 box around the planet, and the
box sums as markers on a logarithmic axis, each source in its own colour.

```{code-cell} ipython3
fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), layout="constrained", gridspec_kw={"width_ratios": [1, 1.2]})
ep.plot.imshow_log(
    np.asarray(total)[0],
    ax=axes[0],
    extent=(half, -half, -half, half),
    floor=1e-5,
    cmap=cmap,
    colorbar="figure",
    cbar_label="e$^-$/s/pixel",
)
axes[0].add_patch(plt.Rectangle((east + 0.015, north - 0.015), -0.03, 0.03, fill=False, color="w", lw=1.2))
axes[0].set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
box_sums = [float(np.asarray(getattr(rates, name))[0][box].sum()) for name in names]
for k, (value, c) in enumerate(zip(box_sums, (color["planet"], color["star leakage"], color["local zodi"], color["exozodi"]))):
    axes[1].plot(value, k, "o", color=c, ms=8)
axes[1].set_yticks(range(len(names)), [name.replace("_", " ") for name in names])
axes[1].invert_yaxis()
axes[1].set_xscale("log")
axes[1].set_xlim(min(box_sums) / 2, max(box_sums) * 2)
axes[1].tick_params(which="minor", labelbottom=False)
axes[1].set_xlabel("Electrons/s in the 3 by 3 box")
plt.show()
```

Around the planet the planet's own light is the largest term, the zodi comes next, and the
star's leakage and the exozodi are smaller. The ordering belongs to this system, this disk and this day. These sums are over a 3 by 3 box of 9
pixels, so the planet's number is larger than the planet's aperture sum in the
[count rates tutorial](count_rates_and_exposure_time.md), whose circular aperture covers 3.8 pixels.

## Photon rates and electron rates

{func}`coronagraphoto.photon_rates` returns the same fields before the detector, as photons
per second per nanometre at every wavelength node, with shape `(W, Q, ny, nx)` for
`W` bands and `Q` nodes. {func}`coronagraphoto.expected` applies the detector's
quantum efficiency and survival fraction node by node and integrates over the band, holding
one node's images in memory at a time. For a small image the two routes must agree.

```{code-cell} ipython3
photons = cp.photon_rates(disk_scene, disk_observatory, exposure, sampling=disk_sampling)
electrons = disk_observatory.select("imager").detector.electrons(photons)
print("photon_rates planet field: ", photons.planet.shape)
print("electrons from photon_rates:", electrons.planet.shape)
for name in ("planet", "star_leakage", "local_zodi", "exozodi"):
    streamed = np.asarray(getattr(rates, name))
    retained = np.asarray(getattr(electrons, name))
    print(f"{name:13s} largest difference / peak: {np.abs(streamed - retained).max() / streamed.max():.1e}")
```

The node axis is the wavelength axis of each source, so the figure below plots the photon rate of each source in
the 3 by 3 box at the twelve nodes, before they are added into the band, relative to each source's mean over the nodes. The planet, the star's leakage and the exozodi all carry the Sun's spectrum, so their curves lie on top of each other (drawn solid, dashed and dotted so that all three show); the local zodi has its own, shallower slope.

```{code-cell} ipython3
nodes_nm = np.asarray(disk_sampling.quadrature.nodes_nm)[0]
fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
for name, key, ls in zip(names, ("planet", "star leakage", "local zodi", "exozodi"), ("-", "--", "-", ":")):
    per_node = np.asarray(getattr(photons, name))[0][:, box[0], box[1]].sum(axis=(1, 2))
    ax.plot(nodes_nm, per_node / per_node.mean(), ls, color=color[key], lw=2.2, label=name.replace("_", " "))
ax.set_xlabel("Wavelength [nm]")
ax.set_ylabel("Photon rate in the 3 by 3 box,\nrelative to the band mean")
ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.show()
```

The two differ at rounding. Use `photon_rates` when the per-node images are the point,
for example to see a source's spectrum node by node. Use `expected` for everything else,
because it never stores the node axis. [Photon rates, electron rates and observations](../explanation/rate_vs_readout.md)
states the contract in full, and [JAX and memory](../explanation/performance.md) says why
streaming matters for large images.

## Using the answer key

A noisy frame has the planet, the leakage, the zodi and the exozodi all mixed, and in a real
observation only the sum is known. In a simulation the mean of every non-planet source is
known, so it can be subtracted exactly. What is left is the planet plus noise.

```{code-cell} ipython3
data = cp.observe(jax.random.PRNGKey(3), disk_scene, disk_observatory, exposure, sampling=disk_sampling)
seconds = 36 * 100.0
frame = np.asarray(data.image.data)[0]
background = sum(np.asarray(getattr(rates, name))[0] for name in ("star_leakage", "local_zodi", "exozodi")) * seconds
truth = np.asarray(rates.planet)[0] * seconds

fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), layout="constrained")
extent = (half, -half, -half, half)
vlim = float(truth.max())
ep.plot.compare_row([frame], ["Noisy frame"], axes=axes[:1], extent=extent, floor=0.1, cmap=cmap, cbar_label="e$^-$ per pixel")
ep.plot.imshow_diverging(frame - background, ax=axes[1], extent=extent, vlim=vlim, colorbar=False)
ep.plot.imshow_diverging(truth, ax=axes[2], extent=extent, vlim=vlim, colorbar="figure", cbar_label="e$^-$ per pixel")
axes[1].set_title("Frame minus background")
axes[2].set_title("Planet truth")
for ax in axes:
    ax.set_xlabel("East offset [arcsec]")
axes[0].set_ylabel("North offset [arcsec]")
plt.show()
```

After the exact subtraction the planet is the only structure left, with shot noise scattered
around it, and the middle panel agrees with the planet's own record on the right to within that
noise. A real pipeline cannot subtract the truth. The residual it leaves, and how large that
residual is compared with the noise, is the quantity that decides a detection, and it can be
measured by putting the answer key beside a pipeline's output.

## What you can do now

You can read each source's contribution to an image from the fields of a `Rates` record, add
a disk by giving the coronagraph a scene operator, check the sum against `total()`, and use the
known background to isolate the planet in a noisy frame. For the contract each field
follows and the exact units, see [Photon rates, electron rates and observations](../explanation/rate_vs_readout.md).
To observe the same system at a different band, day or roll, see
[change the observation](../how-to/change_the_observation.md).
