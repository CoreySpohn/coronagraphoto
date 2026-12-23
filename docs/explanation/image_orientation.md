---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Which way is up

A planet east of its star should appear on one definite side of the picture. Several
conventions meet in an image: directions on the sky, the rows and columns of an array, and
the angle by which the telescope is turned. A single sign that is wrong flips the planet to
the other side of the star, and the picture still looks right. This page states the rule and
then checks it on images.

## The rule

- **On the sky** an offset from the star has a part to the *east* and a part to the
  *north*, in arcseconds.
- **On the detector** columns grow along +x, to the right, and rows grow along +y, upward.
  `imshow` needs `origin="lower"` for that.
- **The roll** is the position angle of +y: the direction in which the detector's upward
  axis points on the sky, counted from north through east.

At roll zero +y points north. Seen from below, the sky has east on the *left* of north, so
+x points west. An offset of $e$ to the east and $n$ to the north lands at

$$
x = -e \cos r + n \sin r, \qquad y = e \sin r + n \cos r
$$

for a roll $r$. The star is at $x = y = 0$, in the middle of the array: for 64 pixels that
is the point between pixels 31 and 32.

{func}`~coronagraphoto.detector_places` is this rule for one exposure, with the pointing in
it, so nobody has to type the signs.

```{code-cell} ipython3
from dataclasses import replace

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import cmap, look, observatory, scene, side
from hwoutils.constants import d2s
from optixstuff import Pointing

from coronagraphoto import COMPONENTS, detector_places, expected, prepare
```

## A planet to the north, and one to the east

On day 0 the planet of the [first tutorial](../tutorials/first_image.md) is due north of its
star, and on day 91.3 almost due east. The arrows show where the formula puts north and
east for each roll. The planet has to lie along them.

```{code-cell} ipython3
def draw(ax, day, roll_deg):
    """The planet on one day at one roll, with north and east as the rule has them."""
    exposure = replace(look, start_s=day * d2s, pointing=Pointing(roll_deg))
    _, collected = expected({"Sun twin": scene}, observatory, exposure)
    planet = np.asarray(collected.charge.data[COMPONENTS.index("planets")])
    ax.imshow(np.log10(planet + 0.05), origin="lower", extent=(-side, side, -side, side), cmap=cmap)
    r = np.radians(roll_deg)
    for name, (e, n) in {"N": (0, 0.2), "E": (0.2, 0)}.items():
        tip = -e * np.cos(r) + n * np.sin(r), e * np.sin(r) + n * np.cos(r)
        ax.annotate("", tip, (0, 0), arrowprops=dict(arrowstyle="->", color="w", lw=1.2))
        ax.annotate(name, tip, color="w", ha="center", va="center", xytext=(1.18 * tip[0], 1.18 * tip[1]))
    ax.set_title(f"day {day:g}, roll {roll_deg:g} deg", fontsize=10)


fig, axes = plt.subplots(2, 3, figsize=(8.0, 5.4), layout="constrained", sharex=True, sharey=True)
for row, day in zip(axes, (0.0, 91.3)):
    for ax, roll in zip(row, (0.0, 30.0, 90.0)):
        draw(ax, day, roll)
fig.supxlabel("Detector x [arcsec]")
fig.supylabel("Detector y [arcsec]")
plt.show()
```

A roll of 30 degrees turns the detector's upward axis from north toward east, and so the
sky turns the other way on the detector, clockwise. The star's speckles are not in these
panels. They would stay in place, since they belong to the telescope.

## The brightest pixel, by hand

```{code-cell} ipython3
exposure = replace(look, pointing=Pointing(30.0))
ready = prepare({"Sun twin": scene}, observatory, exposure)
_, collected = expected({"Sun twin": scene}, observatory, exposure)
planet = np.asarray(collected.charge.data[COMPONENTS.index("planets")])

east, north = np.asarray(scene.positions(jnp.array([40.6 + 1800.0 / d2s])))[:, 0, 0]
r = np.radians(30.0)
x, y = -east * np.cos(r) + north * np.sin(r), east * np.sin(r) + north * np.cos(r)
print(f"formula:         x {x:+.4f}, y {y:+.4f} arcsec")
print("detector_places:", np.asarray(detector_places(ready, jnp.array([east, north])))[0].round(4))
print(f"as pixels: column {31.5 + x / 0.007:.1f}, row {31.5 + y / 0.007:.1f}")
row, column = np.unravel_index(planet.argmax(), planet.shape)
print(f"brightest pixel: column {column}, row {row}")
```

## Dust turns with the planets

A disk of dust has two angles, given to the scene: how far its plane is tilted from
face-on (`midplane_inc_deg`), and the position angle at which its plane cuts the sky
(`midplane_position_angle_deg`), again from north through east. It turns with the roll as a
planet does. A scene from an ExoVista file sets both, and stores its picture with rows to
the north and columns to the west, which is the detector at roll zero.

## Where the star lands

The star is in the middle of the mask unless the pointing says otherwise.
`Pointing(roll_deg, offset_mas=[x, y])` puts it off the middle, along the detector's axes
and not the sky's, and everything else in the sky moves with it.
`Telescope.pointing_error_mas` adds an error that nobody commanded.

`Instrument.pose` is another thing: it says where the *detector* sits behind the
coronagraph. It moves the whole picture and leaves the star on its mask.
