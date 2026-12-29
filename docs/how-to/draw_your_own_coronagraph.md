---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
  execution_timeout: 600
---

# Draw a coronagraph of your own

The [first tutorial](../tutorials/first_image.md) reads its coronagraph from a package of
images that somebody else computed. Here you draw one yourself: a mirror of 19 segments, a
vortex mask and a stop. You read its contrast at one place and check that number with twenty
lines of NumPy. Then you put the drawing in the camera, in front of the planet of the first
tutorial, and write it to a package that others can read.

```{code-cell} ipython3
from dataclasses import replace

import eyepiece as ep
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import band, chip, cmap, imager, look, scene, sky
from optixstuff import SegmentedPupil
from optixstuff.grids import PixelGrid
from physicaloptix.design import Prescription, SamplingPlan, VortexMask, circular_outline
from physicaloptix.live import LiveOptics

from coronagraphoto import COMPONENTS, Observatory, Telescope, expected

jax.config.update("jax_enable_x64", True)
```

## The mirror

A {class}`~optixstuff.SegmentedPupil` is a set of hexagons in rings around the middle one. Two
rings make 1 + 6 + 12 = 19 segments. Each is 1.5 m wide from corner to corner, and the gaps
between them are 10 mm wide. Two diameters follow. The circle *around* the mirror is what
$\lambda/D$ is counted in, and the largest circle *inside* it is what a round stop may leave open.

```{code-cell} ipython3
mirror = SegmentedPupil(n_rings=2, segment_point_to_point_m=1.5, segment_gap_m=0.01)
diameter_m = mirror.circumscribed_diameter_m
print(f"{mirror.n_segments} segments with {float(mirror.collecting_area_m2):.1f} m^2 in all")
print(f"circle around the mirror {diameter_m:.2f} m, circle inside it {mirror.inscribed_diameter_m:.2f} m")
```

## The mask and the stop

A {class}`~physicaloptix.design.Prescription` lists what the light meets, in order. It starts with
the edge of the mirror, `mirror.outline`. Then come pairs of a name and a part. The vortex winds
the phase of the light around the star, here six times for one turn, which throws the starlight
of a round mirror out of the pupil. The stop behind it is a round opening. Its radius of 0.45
inner diameters leaves out the outer tenth, where the thrown light lies.

```{code-cell} ipython3
stop_radius_m = 0.45 * mirror.inscribed_diameter_m
parts = (("mask", VortexMask(charge=6)), ("stop", circular_outline(stop_radius_m)))
design = Prescription(mirror.outline, parts, wavelength_nm=550.0, diameter_m=diameter_m)
```

Up to here everything is in meters and nothing is a pixel. `draw` puts the parts on samples, here 128
across the mirror, and {class}`~physicaloptix.live.LiveOptics` makes an optic of the drawing: something that a
camera can ask for an image. The band says at which wavelengths it may be asked.

```{code-cell} ipython3
def optic_with(n_samples):
    """The design on this many samples across the mirror."""
    drawn = design.draw(SamplingPlan(n_samples))
    return LiveOptics(drawn.entrance, drawn.path, band, diameter_m)


optic = optic_with(128)
lod_arcsec = optic.lod_arcsec(550.0)
print(f"lambda/D at 550 nm: {1e3 * lod_arcsec:.2f} mas")
```

```{code-cell} ipython3
side_m = diameter_m / 2
fig, ax = plt.subplots(figsize=(3.8, 3.6), layout="constrained")
light = np.abs(np.asarray(optic.entrance.data))
ax.imshow(light, cmap="gray", origin="lower", extent=(-side_m, side_m, -side_m, side_m))
ax.add_patch(plt.Circle((0.0, 0.0), stop_radius_m, fill=False, color="C1", label="opening of the stop"))
ax.set_xlabel("x on the mirror [m]")
ax.set_ylabel("y on the mirror [m]")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0))
plt.show()
```

## The contrast at one place

`columns` gives the image of one source: its place, its diameter (None for a point), the wavelengths and
the grid on which to draw. `without_mask` is the same optic with the vortex taken out and the stop left
in. The **contrast** at a place is the starlight there, over the brightest starlight without the
mask. The grid has an odd number of samples, so that one of them lies on the star.

```{code-cell} ipython3
grid = PixelGrid.regular((121, 121), 0.2 * lod_arcsec, "arcsec")
on_axis, green = jnp.zeros(2), jnp.array([550.0])
star = np.asarray(optic.columns(on_axis, None, green, grid).data[0])
bare = np.asarray(optic.without_mask().columns(on_axis, None, green, grid).data[0])
contrast = star / bare[60, 60]

row, column = 60 + 1, 60 + 31  # 0.2 lambda/D up, 6.2 lambda/D to the right
print(f"contrast at (6.2, 0.2) lambda/D: {contrast[row, column]:.3e}")
```

```{code-cell} ipython3
half = 60.5 * 0.2
fig, ax = plt.subplots(figsize=(4.6, 3.8), layout="constrained")
ep.plot.imshow_log(contrast, ax=ax, extent=(-half, half, -half, half), vmin=1e-7, vmax=1e-3, cbar_label="Contrast")
ax.plot(6.2, 0.2, "o", mfc="none", color="w", ms=9)
ax.set_xlabel(r"x [$\lambda/D$]")
ax.set_ylabel(r"y [$\lambda/D$]")
plt.show()
```

Behind a round mirror the vortex leaves nothing. This mirror has a ragged rim and gaps, and their
light lands inside the stop. So 1e-4 to 1e-5 of the star is left, and an Earth has 1e-10.

## The same number by hand

An image far behind an opening is a Fourier integral of the light in the opening. With places on the
mirror in diameters and angles in $\lambda/D$ it has no other constants:

$$E(\mathbf{u}) = \int A(\mathbf{x})\, e^{-2\pi i\, \mathbf{u}\cdot\mathbf{x}}\, d^2x .$$

So there are four steps, each a sum over samples. (1) From the mirror to the mask. (2) Multiply by $e^{6 i\theta}$.
(3) Back to the pupil, with the other sign in the exponent, and multiply by the stop. (4) To the one place that we ask
for. The cell draws the hexagons itself, from the size of a segment and the gap, and uses nothing from above.

```{code-cell} ipython3
def share_inside(inside, n, fine=16):
    """The share of each sample that is open, from fine by fine points in it."""
    at = ((np.arange(n * fine) + 0.5) / (n * fine) - 0.5) * diameter_m
    return inside(*np.meshgrid(at, at)).reshape(n, fine, n, fine).mean(axis=(1, 3))


def hexagons(x, y, apothem=np.sqrt(3) / 2 * 0.75, gap=0.01):
    """Inside one of 19 hexagons whose flat sides are up and down."""
    pitch, open_ = 2 * apothem + gap, np.zeros(x.shape, bool)
    for q in range(-2, 3):
        for r in range(max(-2, -2 - q), min(2, 2 - q) + 1):
            dx, dy = abs(x - np.sqrt(3) / 2 * pitch * q), abs(y - pitch * (r + q / 2))
            open_ |= (dy <= apothem) & (np.sqrt(3) * dx + dy <= 2 * apothem)
    return open_


n = 128
opening = share_inside(hexagons, n)
stop = share_inside(lambda x, y: np.hypot(x, y) <= stop_radius_m, n)
x = (np.arange(n) + 0.5) / n - 0.5  # places on the mirror, in diameters
u = (np.arange(8 * n) + 0.5) / 8 - n / 2  # angles at the mask, eight for each lambda/D
wave = np.exp(-2j * np.pi * np.outer(u, x))

at_mask = wave @ opening @ wave.T / n**2
behind = at_mask * np.exp(6j * np.arctan2(u[:, None], u[None, :]))
pupil = stop * (wave.conj().T @ behind @ wave.conj()) / 8**2
to_place = np.exp(-2j * np.pi * 0.2 * x), np.exp(-2j * np.pi * 6.2 * x)
star_there = abs(to_place[0] @ pupil @ to_place[1] / n**2) ** 2
star_bare = (opening * stop).mean() ** 2
print(f"by hand {star_there / star_bare:.3e}, LiveOptics {contrast[row, column]:.3e}")
```

The two agree to about a percent. The small rest is the middle of the vortex, where the phase turns faster than
eight samples can follow. The library puts finer and finer samples there.

## Are the samples fine enough?

Samples have edges, and light that bends at them looks like starlight. Nothing in the image tells the two apart.
`grid_contrast` compares the drawing with a finer one of the same design:

```{code-cell} ipython3
print(f"starlight that comes from the samples alone: {float(optic.grid_contrast(optic_with(192))):.1e}")
```

Compare this number with the contrast that you care about. Here it is well below the starlight of the design. A design
for an Earth needs more samples, which the page on [live optics](https://physicaloptix.readthedocs.io/en/latest/explanation/live_optics.html)
shows.

## In the camera

An {class}`~coronagraphoto.Instrument` takes any optic. So the camera of the first tutorial becomes yours if you
change two things, the optic of the instrument and the diameter of the telescope. We look at the star and the planet
alone, without the dust. A scene without a disk or without local zodi is refused unless it has `dust_free=True`, which says
that this is meant. A drawn coronagraph finds the image of a point in one go. For light from all over the sky it starts again
for every pixel and every wavelength, and that is slow: this image takes seconds, and with the dust it takes minutes.

```{code-cell} ipython3
from chargedup.integration import IntegratingDetector


def observatory_with(optics):
    """The telescope and the camera of this page around a coronagraph."""
    return Observatory(
        Telescope(diameter_m=diameter_m),
        detectors={"visible": IntegratingDetector(chip)},
        instruments={"imager": replace(imager, optics=optics)},
    )


def electrons_of(sky, optics):
    """What each kind of light gives in the hour of the first tutorial."""
    _, collected = expected(sky, observatory_with(optics), look)
    light = dict(zip(COMPONENTS, np.asarray(collected.charge.data)))
    for name in ("star", "planets", "disk", "local_sky"):
        print(f"{name:10s} {light[name].sum():12.0f} electrons, {light[name].max():11.1f} in the brightest pixel")
    return light


no_dust = {"Sun twin": replace(scene, disk=None, local_zodi=None, dust_free=True)}
electrons = electrons_of(no_dust, optic)
```

```{code-cell} ipython3
side = 64 * 0.007 / 2
fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
for ax, name, floor in zip(axes, ("star", "planets"), (1.0, 0.05)):
    ep.plot.imshow_log(electrons[name], ax=ax, extent=(side, -side, -side, side), floor=floor, cmap=cmap, cbar_label="Electrons per pixel")
    ax.set_title(name)
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
```

The planet is there, under starlight that is many times brighter. A mirror with segments needs more than a vortex and a
round stop. [A gray mask](https://physicaloptix.readthedocs.io/en/latest/how-to/find_a_gray_mask.html) helps such a mirror, and
[tiptilt](https://tiptilt.readthedocs.io/en/latest/) takes starlight away with deformable mirrors.

## As a package for others

`yippy.write_optics` writes the design as a *yield input package*, the folder of images that the first tutorial reads.
It wants the band, how far out a planet may stand, and the largest star:

```{code-cell} ipython3
import tempfile
from pathlib import Path

from yippy import open_yip, write_optics
from yippy.table import TableOptics

coarse = optic_with(64)  # few samples, so that this page is built quickly
folder = Path(tempfile.mkdtemp()) / "nineteen_segments"
write_optics(folder, coarse, band, reach_lod=6.0, star_arcsec=1e-3, error=0.05)
print(*sorted(file.name for file in folder.iterdir()), sep="\n")

table = TableOptics(open_yip(folder).prepare())
```

Read back, it is an optic like the one that it was written from. A table holds one image for its whole band, so compare it
with the mean of the drawing over the band:

```{code-cell} ipython3
place = jnp.array([5.0, 1.0]) * lod_arcsec
nodes = jnp.linspace(526.0, 574.0, 9)
drawn_image = np.asarray(coarse.columns(place, None, nodes, grid).data).mean(axis=0)
table_image = np.asarray(table.columns(place, None, nodes, grid).data)
print(f"light of a planet that arrives: drawing {drawn_image.sum() * grid.pixel_area:.4f}, table {table_image.sum() * grid.pixel_area:.4f}")
print(f"largest difference: {abs(table_image - drawn_image).max() / drawn_image.max():.1%} of the peak")
```

`write_optics` keeps the error below `error`, a share of the peak of the brightest image. It is 2 percent if you do not say. It draws many images, one source
after the other, so a finer design with a wider reach takes minutes, without a word on the way.

The images of the dust are in the package too, so now the whole sky is quick:

```{code-cell} ipython3
full = electrons_of(sky, table)
```

A table serves its own band, or the one given with `band=` at the same places in $\lambda/D$, and it
knows no wavefront. A mirror that drifts or bends needs the drawing.
