---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Exposure time from a circle of pixels

[From a count of electrons to an exposure time](../tutorials/count_rates_and_exposure_time.md)
finds the time for one planet, step by step. This page is about what stands behind the
three functions that it uses: what each holds, what it is made for, and what it leaves out.

| Function | Drawn once for | Holds |
|---|---|---|
| {func}`~coronagraphoto.collect_background` | a star and an exposure | the light around the planet, in every pixel |
| {func}`~coronagraphoto.reduce_to_apertures` | an instrument with one set of settings | what a circle collects from a planet, at a lattice of places |
| `counts` of the background | a place | the sums in the circle, and from them the S/N and the time |

## Why there are two tables

A planet's light in a circle depends on where the planet is, because a coronagraph changes
the shape and the brightness of an image near its mask. But it does not depend on the star.
The light around the planet depends on the star, its dust and the date, but it is one image
whatever the planet does. So a survey of a thousand stars with a hundred trial planets each
needs one table and a thousand images, not a hundred thousand images.

## The circle

The circle has a fixed radius in $\lambda/D$ at the reference wavelength of the lattice's
`Frame`, here 550 nm, the middle of the band. A pixel on its edge gets the share of its area
that lies inside as its weight. A mean adds up the weights $w$, and a variance their
squares, since $\mathrm{Var}(wN) = w^2\,\mathrm{Var}(N)$. For a circle that covers few
pixels the difference is not small:

```{code-cell} ipython3
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import coronagraph, look, observatory, sky
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid

from coronagraphoto import (
    Subtraction,
    collect_background,
    detector_places,
    prepare,
    reduce_to_apertures,
)

frame = Frame(550.0, 7.2, "circumscribed")
pixels = PixelGrid.regular((15, 15), 0.007, "arcsec", frame=frame)
for radius_lod in (0.35, 0.7, 1.4):
    w = Circular(radius_lod).weights_on(pixels, jnp.array([7.3, 7.1]), wavelength_nm=550.0).weights
    print(f"radius {radius_lod:4.2f} lambda/D: sum of w {float(w.sum()):6.2f} pixels, sum of w^2 {float((w**2).sum()):6.2f}")
```

## Which radius is best

A small circle loses light of the planet, and a large one collects more of the dust. The
time has a minimum in between:

```{code-cell} ipython3
ready = prepare(sky, observatory, look)
around = collect_background(ready, planet=0)
place = detector_places(ready, around.offset_arcsec)[0]
step = coronagraph.lod_arcsec(550.0) / 8
spots = PixelGrid.regular(
    (4, 4),
    step,
    "arcsec",
    center=(1.5 - float(place[0]) / step, 1.5 - float(place[1]) / step),
    frame=frame,
)
two_rolls = Subtraction(star_residual=0.0, disk_residual=0.0, rolls=2, reference_share=0.0, basis="photon noise only")

radii = (0.3, 0.45, 0.6, 0.7, 0.85, 1.0, 1.3)
hours = []
for radius_lod in radii:
    table = reduce_to_apertures(ready, Circular(radius_lod), spots, batch_size=4)
    counts = around.counts(table, around.offset_arcsec, two_rolls)
    hours.append(float(counts.visit_time_s(around.flux, 7.0)) / 3600.0)

print(f"best: {min(hours):.2f} h at {radii[int(np.argmin(hours))]} lambda/D, and {hours[radii.index(0.7)]:.2f} h at 0.7")

fig, ax = plt.subplots(figsize=(4.4, 3.0), layout="constrained")
ax.plot(radii, hours, "o-", color="0.15", ms=4)
ax.axvline(0.7, color="0.6", linestyle=":")
ax.set_ylim(0.0, None)
ax.set_xlabel(r"Radius of the circle [$\lambda/D$]")
ax.set_ylabel("Time to S/N = 7 [h]")
plt.show()
```

The curve is flat around its best radius, so the choice is not delicate. The usual
0.7 $\lambda/D$, the dotted line, takes a fifth more time here than the best, and it is less
exposed to neighbors and to dust that is not even.

## The time

One visit of length $t$ collects $s\,t$ electrons from the planet and has the variance
$v\,t + f^2 t^2$. The first term is noise that averages out. The second is what a
subtraction leaves behind, an error that grows as fast as the signal. So

$$
\mathrm{S/N} = \frac{s\,t}{\sqrt{v\,t + f^2 t^2}}, \qquad
t = \frac{(\mathrm{S/N})^2\, v}{s^2 - (\mathrm{S/N})^2 f^2}.
$$

If the denominator is not positive, no time is long enough, and `visit_time_s` returns
infinity. `reason` then says whether the planet is hidden by the mask or too faint wherever
it stands.

The {class}`~coronagraphoto.Subtraction` sets $v$ and $f$:

- **`rolls`** of the same star, $n$ of them. Each is the reference of the others, and all of
  the visit sees the planet. The variance of the background counts $n/(n-1)$ times: twice
  for two rolls, 1.5 times for three.
- **`reference_share`** of the visit on another star. The planet is seen only in the rest,
  and the reference is scaled up to it, noise included. That star shows no dust.
- **`star_residual`** and **`disk_residual`**, the shares of the starlight and of the dust
  that stay. Together with the light in the circle they make $f$.
- **`star_contrast`**, the starlight that stays as a contrast: the flux of a planet at this
  place that gives as many electrons, over the flux of the star. It takes the place of
  `star_residual`, or adds to it as another, independent error.

```{code-cell} ipython3
table = reduce_to_apertures(ready, Circular(0.7), spots, batch_size=4)


def hours_with(**changes):
    """Hours to S/N = 7 with another way of taking the background away."""
    how = {"star_residual": 0.0, "disk_residual": 0.0, "rolls": 1, "reference_share": 0.0}
    how = Subtraction(**{**how, **changes}, basis="an example")
    return float(around.counts(table, around.offset_arcsec, how).visit_time_s(around.flux, 7.0)) / 3600.0


print(f"background known exactly:           {hours_with():.2f} h")
print(f"two rolls:                          {hours_with(rolls=2):.2f} h")
print(f"three rolls:                        {hours_with(rolls=3):.2f} h")
print(f"half of the visit on a reference:   {hours_with(reference_share=0.5):.2f} h")
print(f"two rolls, 5 percent of dust stays: {hours_with(rolls=2, disk_residual=0.05):.2f} h")
```

### A share of the starlight, or a contrast

A share is a floor only if there is starlight to take it of. The mask of this example leaves 7
electrons in the circle, and the planet gives 140, so a tenth of the starlight is nothing and
the time does not change. With less than one electron the counts say so, by the mark
`FLOOR_LEFT_OUT`. The first optics that anyone builds are ideal, and there it is always so.

A contrast does not depend on what the model lets through. It is what a testbed or an
instrument team states: no planet fainter than this share of its star shows up in any time.
So the ratio of the planet's contrast to it is the highest S/N that a visit can reach. The two
values of `star_contrast` below are examples, the second twice the first, and each line ends
with that highest S/N:

```{code-cell} ipython3
def floor_of(**stays):
    """The counts after two rolls that leave some starlight behind."""
    left = Subtraction(disk_residual=0.0, rolls=2, reference_share=0.0, basis="an example", **stays)
    return around.counts(table, around.offset_arcsec, left)


here = floor_of(star_contrast=0.0)
planet_contrast = float(around.flux.sum() / around.star_flux.sum())
print(f"starlight in the circle: {float(here.background[0, 0]):.2g} electrons, a contrast of {float(here.background[0, 0] / here.star_as_planet):.1e}")
print(f"the planet:              {float(here.response[0] @ around.flux):.2g} electrons, a contrast of {planet_contrast:.1e}")
for name, value in (("star_residual", 0.1), ("star_contrast", 3.7e-11), ("star_contrast", 7.4e-11)):
    there = floor_of(**{name: value})
    hours = float(there.visit_time_s(around.flux, 7.0)) / 3600
    highest = float(there.snr(around.flux, 1e15))
    print(f"{name} = {value:.1e}: {hours:.2f} h to S/N = 7, highest S/N {highest:.0f}")
```

## Another date, another roll

The local sky is an even light, so its image is the same on every date up to a factor.
`revisit(roll_deg, local_sky)` applies the factor and the roll, and draws nothing. It
refuses where it would be wrong: for dust that is not round at another roll, and for an
image that holds other planets, which have moved.
[Exposure times through a year](../how-to/exposure_times_for_a_scene.md) uses it.

## What is refused, and what is marked

A table knows the optics, pixels, pose, drift, history of the telescope and mirror command
that it was made with, and a background of others is refused. A history enters as it is
over the time of the exposure, so with a history a table serves only exposures over which
the history is the same.
`collect_background` and `reduce_to_apertures` refuse an instrument with a spectrograph.
`collect_background` also refuses an exposure whose roll turns (`roll_stop_deg`), and one
that has a `noise` of its own. A circle that leaves the detector, a place beyond the table,
or a pixel of unknown value makes the answer NaN, and `status` of the counts says why. A
planet that moves by more than half of the circle's radius in the exposure is marked with
`BLUR_LEFT_OUT`.

## What is not in the answer

- Light of the planet that the subtraction itself removes.
- The time of slews, of reads between the frames, and of digging the dark hole again.
- The use of more than a circle. The [law of a visit](architecture.md) weighs every pixel
  by what it tells, and needs less time where it knows the background well.

An optimal use of the pixels, many visits, or unknown starlight are questions for the law
and not for a circle.
