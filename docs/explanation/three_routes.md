---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# One planet, three routes

A planet and a local zodi sit beside a star behind a coronagraph. How many
electrons land in a circle of radius 0.7 lambda/D on the planet in one exposure?
There are three ways to ask, and this page runs all three on one toy
coronagraph to show where they agree and where, by design, they do not.

- The **image route**, {func}`~coronagraphoto.observation.collect`, draws the
  mean charge of the exposure on the detector, and the circle sums its pixels.
- The **table route**, {func}`~coronagraphoto.aperture_counts.collect_background`
  and {func}`~coronagraphoto.aperture_counts.reduce_to_apertures`, images what is
  around the planet once, and keeps what the circle collects from a planet at a
  lattice of places.
- The **published route**, `jaxedith.counts`, takes the few numbers that a paper
  states about a coronagraph (`jaxedith.PublishedCoronagraph`): the share of the
  planet's light in a core, the area of the core, the starlight left there and
  the transmission of an even sky. No image of the coronagraph enters.

## The small world

The planet is 0.1 arcsec east of the star, on a 6.5 m mirror at 550 nm.

```{code-cell} ipython3
import math

import hwostyle
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes import light
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

import jaxedith
from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observation import COMPONENTS, collect, detector_places
from coronagraphoto.observatory import Instrument, Observatory, Telescope

hwostyle.use("light")

band = Band(525.0, 575.0)
drawn_m, radius_lod = 6.5, 0.7
lod = float(lambda_d_to_arcsec(1.0, 550.0, drawn_m))
frame = Frame(550.0, drawn_m, "circumscribed")
planet = Planet(
    [1.0],
    GridPhysicalModel(
        [500.0, 600.0], [0.0, 180.0], np.full((1, 2, 2), 2e-10), held="linear"
    ),
)
sky = {
    "star": Scene.from_classical(
        FlatStar(1e8, fixed_diameter_arcsec=2e-3),
        planet,
        dist_pc=10.0,
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        a_AU=1.0,
        e=0.0,
        i_rad=0.0,
        W_rad=np.pi / 2,  # east of the star
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
        local_zodi=PrecomputedZodi(
            [500.0, 600.0], np.full(2, 1e-3 / arcsec2rad**2), held="linear"
        ),
    )
}
chip = IntegratingDetector(
    Hardware(
        pixel_scale_arcsec=0.45 * lod,
        shape=(61, 61),
        qe=0.9,
        dark_current_e_per_pixel_s=3e-5,
        read_noise_e_rms=1.0,
    )
)


def observatory(optics, **mirror):
    """The same camera and filter behind any telescope and optics."""
    camera = Instrument(
        optics,
        "camera",
        BandRule.from_band(band),
        Transmission([525.0, 575.0], [0.3, 0.3]),
    )
    telescope = Telescope(diameter_m=drawn_m, **mirror)
    return Observatory(telescope, {"camera": chip}, {"cam": camera})


visit = Exposure(
    "one",
    target="star",
    instrument="cam",
    start_s=0.0,
    pointing=Pointing(180.0),
    plan=FramePlan(100.0, 36),
)
subtraction = Subtraction(
    star_residual=0.0,
    disk_residual=0.0,
    rolls=2,
    reference_share=0.0,
    basis="photon and read noise only",
)
toy = ToyCoronagraph(band, diameter_m=drawn_m, period_arcsec=0.6, order=64)
ready = prepare(sky, observatory(toy), visit)
```

## The image route

`collect` returns the mean charge of each part of the sky. The circle weighs a
pixel on its edge by the share of it that lies inside.

```{code-cell} ipython3
around = collect_background(ready, 0)
offset = around.offset_arcsec  # east and north of the planet
x, y = np.asarray(detector_places(ready, offset))[0]

grid = PixelGrid.regular(
    chip.charge_grid.shape, 0.45 * lod, "arcsec", frame=frame
)
column, row = grid.unit_to_pixel(x, y)
weights = Circular(radius_lod).weights_on(
    grid, jnp.stack((column, row)), wavelength_nm=550.0
).weights
charge = collect(ready).charge.data
in_circle = jnp.sum(weights * charge, axis=(-2, -1))
image = {
    name: float(in_circle[COMPONENTS.index(name)])
    for name in ("planets", "star", "local_sky")
}
```

## The table route

The lattice covers the planet's place. The background comes as one image, and
the table says what the circle collects from a planet of unit flux.

```{code-cell} ipython3
step = lod / 8
places = PixelGrid.regular(
    (4, 4),
    step,
    "arcsec",
    center=(1.5 - float(x) / step, 1.5 - float(y) / step),
    frame=frame,
)


def read_table(aperture):
    """What one aperture collects from the planet and around it."""
    held = reduce_to_apertures(ready, aperture, places)
    return around.counts(held, offset, subtraction)


def by_part(counts, flux):
    """Electrons of the planet, the star's leakage and the local zodi."""
    return {
        "planets": float(counts.response[0] @ flux),
        "star": float(counts.background[0, COMPONENTS.index("star")]),
        "local_sky": float(counts.background[0, COMPONENTS.index("local_sky")]),
    }


here = read_table(Circular(radius_lod))
table = by_part(here, around.flux)
```

## The published route

A paper states a coronagraph in a few numbers. Here they are read off the toy
under an ideal circle, one that no pixel blurs, at the planet's separation.

```{code-cell} ipython3
ideal = read_table(IdealCircle(radius_lod))
per_flux = around.per_flux  # electrons per unit flux with nothing lost
def fluxes(one):
    """Flux of the star and the planet at the wavelengths of an exposure."""
    return light.sources(one.scene, one.instrument.rule, one.start_s, one.stop_s).flux


star_flux = fluxes(ready)[0]
core_lod2 = math.pi * radius_lod**2
core_sr = core_lod2 * (lod * arcsec2rad) ** 2

throughput = jnp.sum(ideal.response[0]) / jnp.sum(per_flux)
leaked = ideal.background[0, COMPONENTS.index("star")] / (per_flux @ star_flux)
zodi = ideal.background[0, COMPONENTS.index("local_sky")]
transmission = zodi / (core_sr * (per_flux @ around.local_sky))

design = jaxedith.PublishedCoronagraph(
    separation_lod=[float(jnp.hypot(*offset)) / lod],
    core_throughput=[float(throughput)],
    core_area_lod2=core_lod2,
    core_contrast=[float(leaked / throughput)],
    sky_transmission=[float(transmission)],
    diameter_m=drawn_m,
    iwa_lod=0.0,
    owa_lod=20.0,
    basis="read off the toy coronagraph",
)
# The toy says which share of its mirror is open. Published numbers do not, so
# their telescope is told the collecting area.
area_m2 = math.pi / 4 * drawn_m**2 * toy.open_share
stated_ready = prepare(sky, observatory(design, area_m2=area_m2), visit)
stated = jaxedith.counts(stated_ready, offset, subtraction)
published = by_part(stated, fluxes(stated_ready)[1])
```

## How well they agree

```{code-cell} ipython3
names = {"planets": "planet", "star": "star leakage", "local_sky": "local zodi"}
print(f"{'':13s} {'image':>10s} {'table':>10s} {'published':>10s}  electrons")
for key, name in names.items():
    print(f"{name:13s} {image[key]:10.4g} {table[key]:10.4g} {published[key]:10.4g}")
for key in names:
    assert abs(table[key] / image[key] - 1) < (1e-2 if key == "planets" else 1e-5)
for key in ("star", "local_sky"):
    assert abs(published[key] / table[key] - 1) < 2e-2
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.4, 2.6), layout="constrained")
rows = np.arange(len(names))
for values, marker, shade, label in (
    (table, "o", "0.15", "table / image"),
    (published, "s", "0.55", "published / image"),
):
    difference = [abs(values[key] / image[key] - 1) for key in names]
    ax.plot(np.maximum(difference, 1e-9), rows, marker, color=shade, label=label)
ax.set_yticks(rows, list(names.values()))
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlim(5e-10, 1.0)
ax.set_xlabel("Absolute relative difference from the image route")
ax.legend(frameon=False, fontsize=8)
plt.show()
```

A marker at the left edge is a difference of zero to rounding. The star's leakage
and the zodi come from the same charge in the image and table routes. The planet
is drawn anew by the image route and read between the places of the lattice by
the table route.

## Where the routes differ by design

**The planet in pixels.** The published core is a circle on the light itself. A
circle on pixels collects a blurred image of the planet, so the two planet
numbers differ by what the pixels do, and more for larger pixels. For the same
reason counts from published numbers take no account of charge diffusion,
coupling between pixels or a flat field.

**One separation, one azimuth.** Published numbers are functions of separation.
They cannot follow a coronagraph whose leakage depends on position angle, and
they hold for every wavelength of the band. The image and table routes read the
planet's own place.

**The variance.** An ideal circle pays the noise of its whole area. On pixels the
sum of the squared weights is smaller than the sum of the weights, so the table
route's variance is the lower one.

```{code-cell} ipython3
ratio = float(here.background[1].sum() / stated.background[1].sum())
print(f"background variance, table / published: {ratio:.3f}")
assert ratio < 1.0
```
