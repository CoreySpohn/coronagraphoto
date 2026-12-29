---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Change the day, the roll, the band or the length

An {class}`~coronagraphoto.Exposure` is a small record that cannot be changed. To observe in
another way, make a changed copy with `dataclasses.replace` and ask again. This page does so
for each entry in turn, and shows what follows from it.

The system is that of the [first tutorial](../tutorials/first_image.md).

```{code-cell} ipython3
from dataclasses import replace

import eyepiece as ep
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import (
    chip,
    cmap,
    color,
    coronagraph,
    extent,
    imager,
    look,
    observatory,
    package,
    scene,
    side,
    sky,
)
from hwoutils.constants import d2s
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from yippy.table import TableOptics

from coronagraphoto import COMPONENTS, Observatory, expected, simulate

print(look)


def images(exposure, observatory=observatory, **options):
    """The electrons of each kind of light in one exposure."""
    _, collected = expected(sky, observatory, exposure, **options)
    return dict(zip(COMPONENTS, np.asarray(collected.charge.data)))
```

## Another day

`start_s` is the start in seconds after the epoch of the scene.

```{code-cell} ipython3
days = (0.0, 40.6, 120.0)
planets = [images(replace(look, start_s=day * d2s))["planets"] for day in days]

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), layout="constrained")
ep.plot.compare_row(planets, [f"Day {day:g}" for day in days], axes=axes, extent=extent, floor=0.05, cmap=cmap, cbar_label="Electrons per pixel")
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
for day, planet in zip(days, planets):
    print(f"day {day:5.1f}: {planet.sum():6.1f} electrons from the planet")
```

The planet moves along its orbit. Its light changes too, for two reasons: we see more or
less of its lit side, and the coronagraph passes less of its light close to the star.

A scene with a real date (`epoch=` when it is made) also takes real dates. Then
`start="2041-03-01T06:00:00Z"` stands in place of `start_s`.

## Another roll

The roll is the angle by which the telescope is turned about the line to the star. It is
the position angle of the detector's +y axis, from north through east.

```{code-cell} ipython3
turned = [images(replace(look, pointing=Pointing(roll_deg=roll))) for roll in (0.0, 90.0)]
on_detector = (-side, side, -side, side)

fig, axes = plt.subplots(1, 4, figsize=(11.0, 3.0), layout="constrained")
for pair, name in ((axes[:2], "planets"), (axes[2:], "star")):
    ep.plot.compare_row([one[name] for one in turned], [f"{name}, roll 0", f"{name}, roll 90"], axes=pair, extent=on_detector, floor=0.05, cmap=cmap, cbar_label="Electrons per pixel")
for ax in axes:
    ax.set_xlabel("Detector x [arcsec]")
axes[0].set_ylabel("Detector y [arcsec]")
plt.show()
```

The axes here are those of the detector. The planet swings around the star, and the
speckles of the star do not move: they belong to the telescope. That is why two rolls can
tell a planet from a speckle.

A telescope that turns *during* the exposure has a roll at the start and one at the stop,
`Pointing(roll_deg=0.0, roll_stop_deg=20.0)`.

## Another pointing

`offset_mas` moves the star off the mask, in milliarcseconds along the detector's x and y. A
coronagraph is made for a star in the middle, so a small error costs a lot:

```{code-cell} ipython3
for offset in (0.0, 0.5, 1.0, 2.0):
    aimed = replace(look, pointing=Pointing(0.0, offset_mas=[offset, 0.0]))
    print(f"{offset:.1f} mas off: {images(aimed)['star'].sum():9.0f} electrons from the star")
```

## Where a moving point lands

Give the sky offset at the middle of the bin and its end minus start during
that bin, both in arcsec east and north. The two rows below are detector
(x, y) in optical arcsec, earlier first. Each gets half the light. Omit
`moved_arcsec` for a fixed point. A fixed roll then gives one row.

```{code-cell} ipython3
from coronagraphoto import detector_places, prepare

ready = prepare(sky, observatory, look)
positions = detector_places(
    ready, [0.05, -0.12], moved_arcsec=[0.003, 0.001], i=1, time_bins=2
)
print(positions)
```

## Longer

The frame plan holds the length of a frame and their number. The mean grows with the time,
and its scatter with the root of the time, so the picture gets clearer. `windows` are the
parts of an exposure in which the wavefront holds still, 8 if you do not say. This
telescope has no drift, so `windows=1` draws one image for each exposure:

```{code-cell} ipython3
plans = {"4 frames": FramePlan(100.0, 4), "400 frames": FramePlan(100.0, 400)}
shots = []
for name, plan in plans.items():
    (frame,) = simulate(sky, observatory, [replace(look, plan=plan)], jax.random.key(0), windows=1)
    shots.append(np.asarray(frame.data) / plan.n_frames)
    print(f"{name}: {float(frame.data.sum()):.0f} electrons")

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
ep.plot.compare_row(shots, list(plans), axes=axes, extent=extent, floor=0.03, cmap=cmap, cbar_label="Electrons per pixel and frame")
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
```

## Another band

An exposure does not hold a band. A band belongs to an instrument, with its filter and with
the wavelengths at which images are drawn. So another band is another instrument, and an
exposure names the one that it wants. Both can use one detector, one after the other.

```{code-cell} ipython3
red = Band(600.0, 650.0)
cameras = {
    "green": imager,
    "red": replace(
        imager,
        optics=TableOptics(package, band=red),
        rule=BandRule.from_band(red),
        gain=Transmission([600.0, 650.0], [0.4, 0.4]),
    ),
}
two_bands = Observatory(observatory.telescope, observatory.detectors, cameras)
colors = {name: images(replace(look, instrument=name), two_bands) for name in cameras}

fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
ep.plot.compare_row([colors[name]["star"] for name in cameras], ["Star, 525 to 575 nm", "Star, 600 to 650 nm"], axes=axes, extent=extent, floor=0.05, cmap=cmap, cbar_label="Electrons per pixel")
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
for name in ("star", "planets", "disk", "local_sky"):
    print(f"{name:10s} red over green: {colors['red'][name].sum() / colors['green'][name].sum():.2f}")
```

The speckles move outward in the red, because the pattern behind a coronagraph grows with
the wavelength. A planet does not move. That is the second way to tell the two apart.

A band on the blue side needs finer samples of the image, because $\lambda/D$ is smaller
there. The pixels may stay as they are. If they are wider than half of $\lambda/D$, the
`Observatory` refuses them when it is made, and says how many samples to take along each
side of a pixel, for example `IntegratingDetector(chip, oversample=2)`. In the same way it
refuses a band that the optics were not made for.

## Hardware that changed between two exposures

Some things about the hardware differ from one exposure to the next: a wheel moves, a gain
is switched. An observatory holds such a change as a named *setting*, and an exposure lists
the settings that hold for it. Here the detector is read with more noise in one mode:

```{code-cell} ipython3
def read_noise(o):
    """Where the number stands that the setting replaces."""
    return o.detectors["visible"].hardware.read_noise_e_rms


switched = observatory.with_setting("fast reads", read_noise, 3.0)
quiet, fast = (
    simulate(sky, switched, [replace(look, settings=settings)], jax.random.key(0), windows=1)[0]
    for settings in ((), ("fast reads",))
)
corner = (slice(0, 20), slice(0, 20))
print(f"scatter in a dark corner: {float(quiet.data[corner].std()):.1f} and {float(fast.data[corner].std()):.1f} electrons")
```

## What costs a new compilation

The first call with a new kind of observation takes some seconds, because JAX compiles the
program. A new day, roll, pointing, length of a frame, setting or star of the same kind is
only a new number, and runs at once. Another band, detector size or coronagraph is another
program. [JAX: compile once, map and differentiate](../explanation/performance.md) says more.
