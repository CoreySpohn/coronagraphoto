---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Image orientation and roll

A planet 0.05 arcsec east and 0.07 arcsec north of its star lands in some pixel of the detector,
and which pixel depends on how the telescope is rolled about its line of sight. Every
comparison between a simulated image and a sky model, a catalog or another instrument depends on
getting that mapping right, and a mirror error would place every planet on the wrong side of
the star without any warning. This page states the rule, draws it at four rolls, and checks it
against the images the simulator renders.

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

## The rule

The detector has two axes. Columns increase along detector $+x$ and rows along detector $+y$,
and the optical axis sits at the centre of the grid, which is a half-integer pixel for an even
shape. The roll, $\phi$, is the position angle of detector $+y$ on the sky, measured from north
through east. At zero roll detector $+y$ points north. The sky has east to the left of north, as
on a star chart, so a detector with north up has east to the left, and the map from sky to detector
reflects one axis. With east and north offsets in arcseconds, the detector offsets are

$$
x = -\,\mathrm{east}\cos\phi + \mathrm{north}\sin\phi,
\qquad
y = \mathrm{east}\sin\phi + \mathrm{north}\cos\phi .
$$

At $\phi = 0$ this is $x = -\mathrm{east}$ and $y = \mathrm{north}$: east to the left, north up. The
optixstuff {class}`optixstuff.Pointing` documents the convention with its offset, and the
[orbix conventions page](https://orbix.readthedocs.io/en/latest/explanation/conventions.html) defines the
east and north offsets themselves.

## The rule at four rolls

The same planet, at the offset it has on day 40.6, rendered at four rolls. In each panel the
arrows give the directions of north (N) and east (E) on the detector, taken from the rule above,
and the plus marks the star.

```{code-cell} ipython3
from dataclasses import replace

half = 64 * 0.01 / 2
east, north = (float(v) for v in scene.positions(jnp.array([40.6]))[:, 0, 0])
rolls = (0.0, 90.0, 180.0, 270.0)
fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), layout="constrained")
peaks = []
for ax, roll in zip(axes, rolls):
    rendered = replace(exposure, pointing=ox.Pointing(roll))
    planet_map = np.asarray(cp.expected(scene, observatory, rendered, sampling=sampling).planet)[0]
    peaks.append(np.unravel_index(planet_map.argmax(), planet_map.shape))
    ep.plot.imshow_log(planet_map, ax=ax, extent=(-half, half, -half, half), floor=1e-5, cmap=cmap, colorbar=False)
    phi = np.deg2rad(roll)
    for label, (dx, dy) in (("N", (np.sin(phi), np.cos(phi))), ("E", (-np.cos(phi), np.sin(phi)))):
        tip = (-0.17 + 0.08 * dx, 0.17 + 0.08 * dy)
        ax.annotate("", xy=tip, xytext=(-0.17, 0.17), arrowprops={"arrowstyle": "-|>", "color": "w", "lw": 1.6})
        ax.text(-0.17 + 0.13 * dx, 0.17 + 0.13 * dy, label, color="w", ha="center", va="center", fontsize=11, fontweight="bold")
    ax.plot(0.0, 0.0, "+", color="w", markersize=8, label="star")
    ax.set_title(f"Roll {roll:g} deg")
    ax.set_xlabel("Detector x offset [arcsec]")
axes[0].set_ylabel("Detector y offset [arcsec]")
axes[0].legend(loc="lower left", fontsize=8)
plt.show()
```

At roll 0 the planet is left of the star and above it, because it is east and north of it. Each quarter
turn of the roll moves the planet a quarter turn around the star on the detector, while the north arrow
turns with the roll: it points up at zero roll and to the right at 90 degrees. The east arrow is always a
quarter turn from north, on the side the rule puts it.

## Checking the rule against the images

The rule gives the planet's pixel by hand: the pixel at detector offset $(x, y)$ is at column
$31.5 + x/0.01$ and row $31.5 + y/0.01$, where 0.01 arcsec is the pixel scale and 31.5 is the centre of a
64-pixel axis. The brightest pixel of each rendered planet image should be the nearest pixel to it.

```{code-cell} ipython3
for roll, (row, column) in zip(rolls, peaks):
    phi = np.deg2rad(roll)
    x = -east * np.cos(phi) + north * np.sin(phi)
    y = east * np.sin(phi) + north * np.cos(phi)
    print(f"roll {roll:5.1f}: rule ({31.5 + x / 0.01:5.1f}, {31.5 + y / 0.01:5.1f})   brightest pixel ({column}, {row})")
```

The rule and the rendered peaks agree to within half a pixel at every roll. The disk and the
speckle field take part in the same convention. A disk is evaluated directly on the sky grid in the
same frame, with no further rotation. A speckle field is fixed in detector coordinates, so when the
pointing rolls the speckles stay put and the planet moves through them; that is why a roll is how
angular differential imaging separates the two.

## What the roll does and does not change

The roll of an observation is `data.exposure.pointing.roll_deg`, and the image grid does not carry
it. The planet and the disk rotate with it. The star's leakage and the local zodi do not, because the
coronagraph and the detector are fixed to each other. Reading an
aperture record at a different roll uses `aperture_rates(..., roll_deg=...)`: the leakage,
zodi and pixel counts stay where the detector put them, and the planet and the exozodi are read at the
requested roll. The pointing offset (`Pointing.offset_mas`) must be `None` for rendering, which places the
target on the optical axis.
