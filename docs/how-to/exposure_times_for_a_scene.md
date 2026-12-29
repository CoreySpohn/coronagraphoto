---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Exposure times through a year, and for mirrors of any size

A survey asks for the time to see a planet not once but for many stars, dates and designs.
Two images are then enough for a whole year of one star: one of the light around the
planet, and a table of the planet's own light that serves every star observed with the
same instrument and settings. This page follows the planet of the
[first tutorial](../tutorials/first_image.md) through a year, and then changes the size of
the mirror.

[From a count of electrons to an exposure time](../tutorials/count_rates_and_exposure_time.md)
explains each step for one date.

```{code-cell} ipython3
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import color, coronagraph, look, observatory, scene
from hwoutils.constants import d2s
from hwoutils.epoch import Epoch
from optixstuff import Pointing
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from skyscapes import LeinertZodi
from skyscapes.light import background, sources

from coronagraphoto import (
    Subtraction,
    collect_background,
    detector_places,
    prepare,
    reduce_to_apertures,
)
```

## A sky with a date

Three things change within a year. The planet moves, we see more or less of its lit side,
and the dust of our own solar system is brighter or fainter, because we look through it at
another angle to the Sun. The last one needs a real date. So this page gives the scene an
epoch, which is the date that all times count from, and a model of the local sky that
follows the Sun:

```{code-cell} ipython3
dated = eqx.tree_at(
    lambda s: (s.local_zodi, s.dynamics.frame),
    scene,
    (LeinertZodi(), replace(scene.sky_frame, epoch=Epoch(2466154.5))),  # 1 January 2040
)
days = np.linspace(0.0, 365.25, 49)


def seen_on(day, roll_deg=0.0):
    """The exposure of the first tutorial on another day, as numbers."""
    exposure = replace(look, start_s=day * d2s, pointing=Pointing(roll_deg))
    return prepare({"Sun twin": dated}, observatory, exposure)
```

## Where the planet is, and how bright

`sources` gives both for one exposure. The passband says how much each wavelength counts,
and it is the same on every day:

```{code-cell} ipython3
first = seen_on(0.0)


@jax.jit
def planet_on(day):
    """Offset east and north in arcsec, and the flux at the wavelengths of the band."""
    start_s = day * d2s
    light = sources(dated, first.passband, start_s, start_s + 3600.0)
    return light.offset_arcsec[1], light.flux[1]


offsets, fluxes = jax.vmap(planet_on)(jnp.asarray(days))
separation_lod = np.hypot(*np.asarray(offsets).T) / coronagraph.lod_arcsec(550.0)
print(f"the planet is {separation_lod.min():.1f} to {separation_lod.max():.1f} lambda/D from the star")
```

## One table for the year

A table holds what the circle collects from a planet at a grid of places on the detector.
The planet's path covers a large patch of it. But the telescope may roll, and a roll turns
the sky on the detector. So choose the roll of each day such that the planet always lies on
the +x axis. Then a narrow strip of places along that axis holds the whole year.

At roll zero, +x points west. A planet at the position angle $\theta$, counted from north
through east, lies on +x for a roll of $\theta + 90$ degrees:

```{code-cell} ipython3
angle_deg = np.degrees(np.arctan2(*np.asarray(offsets).T))
rolls = angle_deg + 90.0
places = np.array([detector_places(seen_on(day, roll), at)[0] for day, roll, at in zip(days[:3], rolls, offsets)])
print("places on the detector on the first three days, x and y in arcsec:")
print(places.round(4) + 0.0)
```

```{code-cell} ipython3
lod_arcsec = coronagraph.lod_arcsec(550.0)
step = lod_arcsec / 8
nearest = separation_lod.min() * 8  # in steps
farthest = 7.5 * 8  # a little more than the year needs, for the last section
count = int(np.ceil(farthest - nearest)) + 4
strip = PixelGrid.regular(
    (4, count),
    step,
    "arcsec",
    center=(1.5 - nearest, 1.5),
    frame=Frame(550.0, 7.2, "circumscribed"),
)
table = reduce_to_apertures(first, Circular(0.7), strip, batch_size=4)
print(f"{strip.shape[0]} x {strip.shape[1]} places")
```

## One image for the year

`collect_background` draws the light around the planet once. `revisit` then gives it for
another roll and another brightness of the local sky, without a new image. It can do so
because the dust of this star is round and looks the same at every roll. For dust that is
not round it refuses, and each roll needs an image.

`alone` is the same scene without its planet, because an image that holds a planet holds it
at one place only.

```{code-cell} ipython3
alone = eqx.tree_at(lambda s: s.valid, dated, jnp.array([False]))
around = collect_background(prepare({"Sun twin": alone}, observatory, replace(look, start_s=0.0)))
subtraction = Subtraction(
    star_residual=0.1,
    disk_residual=0.0,
    rolls=2,
    reference_share=0.0,
    basis="a tenth of the starlight stays, for this example",
)


@jax.jit
def time_on(day, roll_deg, offset_arcsec, flux):
    """Hours to a signal to noise ratio of 7, and the brightness of the local sky."""
    local_sky = background(dated, first.passband, day * d2s)
    there = around.revisit(roll_deg, local_sky)
    counts = there.counts(table, offset_arcsec, subtraction)
    return counts.visit_time_s(flux, 7.0) / 3600.0, local_sky.mean()


hours, local_sky = jax.vmap(time_on)(jnp.asarray(days), jnp.asarray(rolls), offsets, fluxes)
hours, local_sky = np.asarray(hours), np.asarray(local_sky)
print(f"shortest: {hours.min():.2f} h on day {days[hours.argmin()]:.0f}")
print(f"days on which no time is enough: {np.isinf(hours).sum()} of {hours.size}")
```

The times stand below what drives them: the distance from the star, the light of the
planet, and the local sky.

```{code-cell} ipython3
fig, axes = plt.subplots(4, 1, figsize=(5.6, 7.4), sharex=True, layout="constrained")
axes[0].plot(days, separation_lod, color="0.15")
axes[0].set_ylabel("Distance\n" + r"[$\lambda/D$]")
axes[1].semilogy(days, np.asarray(fluxes).mean(axis=1), color=color["planet"])
axes[1].set_ylabel("Planet\n[photons/s/m$^2$/nm]")
axes[2].plot(days, local_sky / local_sky.min(), color=color["local zodi"])
axes[2].set_ylabel("Local sky,\nover its least")
can = np.isfinite(hours)
axes[3].semilogy(days[can], hours[can], "o", ms=4, color=color["planet"])
axes[3].plot(days[~can], np.full((~can).sum(), 0.95), "x", color="0.3", transform=axes[3].get_xaxis_transform(), label="no time is enough")
axes[3].set_ylabel("Time to\nS/N = 7 [h]")
axes[3].set_xlabel("Day of the year")
if not can.all():
    axes[3].legend(frameon=False, loc="lower right", fontsize=8)
plt.show()
```

The orbit is tilted, so the planet comes close to the star twice a year. Once it is behind
the star and nearly full, and once in front of it and nearly dark. The time follows the
planet's light above all. The local sky brightens when the star stands closer to the Sun,
which matters little here because the dust around the star itself gives more light.

A real telescope cannot roll freely, nor look at a star close to the Sun. Neither limit is
in these numbers.

## Many stars

`time_on` is a function of numbers, so `jax.vmap` maps it over planets, dates and stars of
the same kind, and one compiled program serves all of them. The table stays as long as the
instrument, its settings, drift, history and mirror command stay. Each star needs an image
of its own background.

## Mirrors of other sizes

`Telescope.diameter_m` is a number like any other: it can be mapped over and
differentiated. One coronagraph, detector, table and compiled program serve every size,
because **the design grows with the mirror, pixels included**. A mirror $s$ times as wide
as the one that the coronagraph is drawn for sees every angle on the sky $s$ times as large
in that drawing, and collects $s^2$ times the light. So a planet at a fixed place on the
sky moves outward in the table as the mirror grows.

```{code-cell} ipython3
day, roll, at, flux = days[5], rolls[5], offsets[5], fluxes[5]
print(f"day {day:.0f}: the planet is {separation_lod[5]:.1f} lambda/D from the star with a mirror of 7.2 m")


@jax.jit
def time_with(diameter_m):
    """Hours to a signal to noise ratio of 7 with a mirror of this diameter."""
    telescope = eqx.tree_at(lambda t: t.diameter_m, observatory.telescope, diameter_m)
    sized = eqx.tree_at(lambda o: o.telescope, observatory, telescope)
    exposure = replace(look, start_s=day * d2s, pointing=Pointing(roll))
    background_there = collect_background(prepare({"Sun twin": dated}, sized, exposure), 0)
    return background_there.counts(table, at, subtraction).visit_time_s(flux, 7.0) / 3600.0


sizes_m = np.linspace(5.0, 8.5, 8)
hours_with = np.array([time_with(jnp.asarray(size)) for size in sizes_m])
power = np.polyfit(np.log(sizes_m), np.log(hours_with), 1)[0]
print(f"over these sizes the time goes as the diameter to the power {power:.1f}")

fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
ax.semilogy(sizes_m, hours_with, "o-", ms=4, color="0.15")
ax.set_xlabel("Diameter of the mirror [m]")
ax.set_ylabel("Time to S/N = 7 [h]")
plt.show()
```

Far from the mask the time falls between the second and the fourth power of the diameter:
the planet gives $s^2$ times the photons, and the light of an even sky in the circle does
not change. This planet is close to the mask, where a wider mirror also moves it out to
where more of its light passes, so the time falls faster.

`jax.grad(time_with)` gives the slope at one size. It is the slope of the time itself, which
also goes up and down by a few percent as the planet's place moves across the pixels, so it
is not the trend of the figure.

A diameter changes what a mirror sees and collects, and nothing else. Pixels of a fixed
angle, a mask of a fixed size, or segments and gaps of a fixed size are another drawing.
