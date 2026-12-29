---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# From a count of electrons to an exposure time

A frame shows what one exposure looks like. A survey asks the reverse question: how long
must the telescope look before this planet stands out from the noise by a factor of 7? That
factor is a choice that is often made for a detection, and `visit_time_s` takes any other.
Only the electrons in a small circle around the planet matter for that. This page counts
them by hand, then lets the library count them, turns the count into a time, and checks the
time against a thousand simulated frames.

The system is that of the [first tutorial](first_image.md): a Sun-like star and an
Earth-like planet at 10 pc behind the public coronagraph, seen on day 40.6. Its objects have
the same names here. They come from one file,
[`example_system.py`](https://github.com/CoreySpohn/coronagraphoto/blob/main/docs/example_system.py),
which says nothing that the first tutorial does not say.

```{code-cell} ipython3
import eyepiece as ep
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import (
    band,
    cmap,
    color,
    coronagraph,
    extent,
    look,
    observatory,
    scene,
    sky,
)
from hwoutils.constants import d2s
from optixstuff import FramePlan, Pointing
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from skyscapes.light import sources

from coronagraphoto import (
    BACKGROUND,
    COMPONENTS,
    Exposure,
    Subtraction,
    collect_background,
    detector_places,
    expected,
    prepare,
    reduce_to_apertures,
    simulate,
)
```

## The planet's electrons, by hand

Draw a circle around the planet with a radius of 0.7 $\lambda/D$, a common choice that
holds most of its core. The number of the planet's electrons in it is a product. Each
factor belongs to one of the objects above:

- $F$, photons per second, square meter and nanometer that arrive from the star,
- $C$, the contrast, the planet's light over the star's,
- $\Delta\lambda$, the width of the band in nm,
- $A$, the open area of the mirror,
- $T$, the share of the photons that mirrors and filter pass,
- $\eta$, the electrons per photon of the detector (its quantum efficiency),
- $\tau$, the share of the planet's light that the coronagraph puts into the circle,
- $t$, the time that the exposure collects light.

`prepare` looks up everything that an exposure names and turns it into numbers. From these
`sources` gives the light of the star and the planet and where the planet is. The first
factors can then be printed one by one:

```{code-cell} ipython3
ready = prepare(sky, observatory, look)
light = sources(scene, ready.passband, ready.start_s, ready.stop_s)
star_flux, planet_flux = np.asarray(light.flux)  # at each wavelength of the rule

share_open = coronagraph.open_share
area_m2 = share_open * np.pi / 4 * 7.2**2
factors = {
    "F, photons/s/m^2/nm": star_flux.mean(),
    "C": planet_flux.mean() / star_flux.mean(),
    "band width, nm": band.width_nm,
    "area, m^2": area_m2,
    "T": 0.4,
    "electrons per photon": 0.9,
    "time, s": 3600.0,
}
for name, value in factors.items():
    print(f"{name:22s} {value:.4g}")
```

The last factor, $\tau$, comes from the coronagraph. Draw the image of the planet alone on
fine pixels, for a planet that gives one photon, and add up the light in the circle:

```{code-cell} ipython3
offset_arcsec = light.offset_arcsec[1]  # east and north of the star
place = detector_places(ready, offset_arcsec)[0]  # right and up on the detector
lod_arcsec = coronagraph.lod_arcsec(550.0)
radius_arcsec = 0.7 * lod_arcsec

fine = PixelGrid.regular((400, 400), 0.05 * lod_arcsec, "arcsec")
image = coronagraph.columns(place, None, jnp.array([550.0]), fine).data
x, y = fine.coordinates()
inside = jnp.hypot(x - place[0], y - place[1]) < radius_arcsec
tau = float(jnp.sum(jnp.where(inside, image, 0.0)) * fine.pixel_area)
factors["tau"] = tau

by_hand = np.prod(list(factors.values()))
print(f"tau: {tau:.3f}")
print(f"the planet's electrons in the circle, by hand: {by_hand:.0f} in an hour")
```

A mirror of 34 square meters collects some hundred electrons per hour from an Earth 10 pc
away. The figure multiplies the factors one after the other:

```{code-cell} ipython3
steps = [
    (r"$F\,C$ [photons/s/m$^2$/nm]", ("F, photons/s/m^2/nm", "C")),
    (r"$\times\,\Delta\lambda$ [photons/s/m$^2$]", ("band width, nm",)),
    (r"$\times\,A$ [photons/s]", ("area, m^2",)),
    (r"$\times\,T$ [photons/s]", ("T",)),
    (r"$\times\,\tau$ [photons/s]", ("tau",)),
    (r"$\times\,\eta$ [electrons/s]", ("electrons per photon",)),
    (r"$\times\,t$ [electrons]", ("time, s",)),
]
fig, ax = plt.subplots(figsize=(5.6, 3.2), layout="constrained")
running = 1.0
for row, (label, names) in enumerate(steps):
    running *= np.prod([factors[name] for name in names])
    ax.plot(running, row, "o", color=color["planet"] if row == len(steps) - 1 else "0.4")
    ax.annotate(f"{running:.3g}", (running, row), textcoords="offset points", xytext=(8, 0), va="center", fontsize=8)
ax.set_yticks(range(len(steps)), [label for label, _ in steps])
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlim(1e-4, 5e3)
ax.set_xlabel("Running product, in the unit of its row")
plt.show()
```

## The same count from the image

The image of the [first tutorial](first_image.md) holds the same electrons. A pixel at the
edge of the circle counts with the share of it that lies inside, so the circle is a map of
weights between 0 and 1, and the count is the sum of weight times electrons. The radius is
in $\lambda/D$, so the pixels carry a `Frame` of `optixstuff.grids`: a reference wavelength
of 550 nm, and a diameter of 7.2 m measured across the circle around the mirror
(`"circumscribed"`). It is another class than the `Frame` of coronagraphoto, which holds a
record:

```{code-cell} ipython3
record, collected = expected(sky, observatory, look)
charge = {name: np.asarray(one) for name, one in zip(COMPONENTS, collected.charge.data)}

frame_of_optics = Frame(550.0, 7.2, "circumscribed")
pixels = PixelGrid.regular((64, 64), 0.007, "arcsec", frame=frame_of_optics)
center = jnp.stack(pixels.unit_to_pixel(*place))
weights = np.asarray(Circular(0.7).weights_on(pixels, center, wavelength_nm=550.0).weights)

in_circle = {name: float((weights * charge[name]).sum()) for name in COMPONENTS}
print(f"the circle covers {weights.sum():.2f} pixels")
for name in ("star", "planets", "disk", "local_sky"):
    print(f"{name:10s} {in_circle[name]:7.1f} electrons")
print(f"by hand over the image, for the planet: {by_hand / in_circle['planets']:.2f}")
```

The two counts of the planet agree to within some percent. The image has the smaller one,
because a pixel of 7 mas blurs the planet's core: some of its light moves across the edge
of the circle. The circle also holds more dust than planet, and that is what makes the
planet hard to see.

```{code-cell} ipython3
east, north = np.asarray(offset_arcsec)
fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.1), layout="constrained")
ep.plot.imshow_log(charge["planets"], ax=axes[0], extent=extent, floor=0.05, cmap=cmap, colorbar=False)
axes[1].imshow(weights, extent=extent, cmap="gray_r", vmin=0.0, vmax=1.0, origin="lower")
ep.plot.imshow_log(charge["planets"] * weights, ax=axes[2], extent=extent, floor=0.05, cmap=cmap, colorbar="figure", cbar_label="Electrons per pixel")
for ax, title in zip(axes, ("The planet", "Weights of the circle", "Their product")):
    ax.add_patch(plt.Circle((east, north), radius_arcsec, fill=False, color="0.4", lw=1.2))
    ax.set_xlim(east + 0.04, east - 0.04)
    ax.set_ylim(north - 0.04, north + 0.04)
    ax.set_title(title)
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
```

## The same count from a table

Drawing an image for every planet and every date of a survey is slow. But the light around
the planet and the light of the planet itself are two separate things, and each can be
worked out once:

- {func}`~coronagraphoto.collect_background` draws one image of all that is *not* the
  planet: star, dust, local sky, dark current. It belongs to one star and one exposure.
- {func}`~coronagraphoto.reduce_to_apertures` works out what the circle collects from a
  planet at a set of places. It belongs to one instrument with one set of settings, drift,
  history and mirror command, and serves every star observed that way.

The places are a small grid, `spots`, around the planet. Between them the table is
interpolated, and an eighth of $\lambda/D$ between two places is close enough here.
{meth}`~optixstuff.aperture_table.ApertureTable.at` says how fine a lattice has to be. `center` says
which sample of the grid lies on the star, counted from zero and with fractions. Written as below
it puts the planet at 1.5 in both directions, in the middle of the four.

```{code-cell} ipython3
around = collect_background(ready, planet=0)

step = lod_arcsec / 8
spots = PixelGrid.regular(
    (4, 4),
    step,
    "arcsec",
    center=(1.5 - float(place[0]) / step, 1.5 - float(place[1]) / step),
    frame=frame_of_optics,
)
table = reduce_to_apertures(ready, Circular(0.7), spots, batch_size=4)  # four places at a time
```

`counts` puts the two together at one place. It also wants to know how the light around the
planet is taken away, which the next section is about. For the count itself it does not
matter. `basis` says, for a person to read, where the numbers of the subtraction come from.
It does not enter any number, and an empty one is refused:

```{code-cell} ipython3
two_rolls = Subtraction(
    star_residual=0.0,
    disk_residual=0.0,
    rolls=2,
    reference_share=0.0,
    basis="photon noise only",
)
here = around.counts(table, offset_arcsec, two_rolls)
planet_electrons = float(here.response[0] @ around.flux)
print(f"planet: table {planet_electrons:.1f}, image {in_circle['planets']:.1f}")
beside = dict(zip(BACKGROUND, np.asarray(here.background).T))  # mean and variance of each kind
for name in ("star", "disk", "local_sky"):
    print(f"{name}: table {beside[name][0]:.1f}, image {in_circle[name]:.1f}")
```

## From a count to a time

In a visit of length $t$ the circle collects $p\,t$ electrons from the planet, where $p$ is
a rate. The background can be measured, for example at another roll of the telescope, and
taken away. Its noise stays. Electrons arrive at random, so a count of $N$ electrons scatters
by $\sqrt{N}$: the *variance*, the square of the scatter, is $N$ itself, and it grows with
time as the count does. Call the variance per second $v$. Then the signal over the noise is

$$
\mathrm{S/N} = \frac{p\,t}{\sqrt{v\,t}} = p\,\sqrt{\frac{t}{v}},
\qquad\text{so}\qquad
t = \frac{(\mathrm{S/N})^2\,v}{p^2}.
$$

What goes into $v$? The planet's own electrons, the electrons around it, the dark current
and the noise of the reads. With two rolls all but the planet counts **twice**: once under the
planet, and once more in the roll that shows how bright that place is without it.

There is one detail. The weights $w$ of the circle enter the variance squared, because the
variance of $w N$ is $w^2 N$. So `here.background` and `here.response` have two rows: the
first adds up $w$, for the count, and the second $w^2$, for its variance. Read noise makes no
electrons, only noise, so it stands by itself in `here.read`. It is zero for this chip, which
states no read noise. The electrons that each read of a frame adds are in the dark charge.

```{code-cell} ipython3
seconds = float(here.live_time_s)
p = planet_electrons / seconds
own = float(here.response[1] @ around.flux) / seconds
around_it = float(here.background[1].sum() + here.read[1]) / seconds
v = own + 2 * around_it

time_by_hand = 7.0**2 * v / p**2
time_s = float(here.visit_time_s(around.flux, 7.0))
print(f"planet {p:.4f} electrons/s, variance {v:.4f} per second")
print(f"time to S/N = 7: by hand {time_by_hand:.0f} s, visit_time_s {time_s:.0f} s")
```

The parts of $v$ show what limits this observation:

```{code-cell} ipython3
parts = [
    ("planet", own, color["planet"]),
    ("star", 2 * beside["star"][1] / seconds, color["star leakage"]),
    ("dust of the star", 2 * beside["disk"][1] / seconds, color["exozodi"]),
    ("local sky", 2 * beside["local_sky"][1] / seconds, color["local zodi"]),
    ("dark charge", 2 * beside["dark"][1] / seconds, color["detector"]),
]
fig, ax = plt.subplots(figsize=(5.4, 2.6), layout="constrained")
left = 0.0
for row, (label, value, shade) in enumerate(parts):
    ax.barh(row, value, left=left, color=shade)
    left += value
ax.barh(len(parts), left, color="0.4")
ax.set_yticks(range(len(parts) + 1), [label for label, _, _ in parts] + ["all, $v$"])
ax.invert_yaxis()
ax.set_xlabel("Variance in the circle [electrons per second]")
plt.show()
```

## What no exposure time can fix

A real subtraction is never exact. The speckles of the star change a little between the two
rolls, and a disk of dust that is not quite round looks different at each roll. Such an
error grows as fast as the planet's signal does, so waiting does not help. `star_residual`
and `disk_residual` state it as shares of the starlight and of the dust in the circle. They
have no default, because a default would promise that every planet can be seen in time. Where
the mask of the model lets next to no starlight through, give `star_contrast` in place of
`star_residual`, which is
[a floor whatever the model lets through](../explanation/exposure_time.md).

This circle holds little starlight and much dust, so here the dust is what matters:

```{code-cell} ipython3
def two_rolls_with(disk_residual):
    """Two rolls that leave a share of the dust behind."""
    return Subtraction(star_residual=0.0, disk_residual=disk_residual, rolls=2, reference_share=0.0, basis="an example")


times = np.geomspace(100.0, 1e7, 60)
fig, ax = plt.subplots(figsize=(4.8, 3.3), layout="constrained")
for residual, shade, style in ((0.0, "0.55", "--"), (0.05, "0.15", "-")):
    counts = around.counts(table, offset_arcsec, two_rolls_with(residual))
    ax.loglog(times, counts.snr(around.flux, times), style, color=shade, label=f"{residual:.0%} of the dust stays")
    print(f"{residual:.0%} stays: {float(counts.visit_time_s(around.flux, 7.0)):.0f} s to S/N = 7")
ceiling = planet_electrons / (0.05 * beside["disk"][0])
print(f"the planet over what stays of the dust: {ceiling:.1f}")
ax.axhline(ceiling, color="0.6", linestyle=":")
ax.axhline(7.0, color=color["planet"], lw=1.0)
ax.annotate("S/N = 7", (2e6, 7.0), textcoords="offset points", xytext=(0, -11), color=color["planet"], fontsize=8)
ax.set_xlabel("Time of the visit [s]")
ax.set_ylabel("Signal to noise ratio")
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.show()
```

Without a residual the ratio grows as the root of the time, for ever. With one it bends and
ends at the dotted line, the planet's electrons over what stays of the dust. A target above
that line cannot be reached in any time, and `visit_time_s` then returns infinity.

## Check the time against frames

Formulas can share a mistake. Frames do not know the formula, so draw a thousand of them.
One exposure of the length that was found, less the known mean of the background, is a
visit without a reference: `rolls=1`. For such visits the ratio should come out as 7.
`simulate` draws an exposure as the mean of its images in equal parts of the time, its
*windows*, in each of which the wavefront holds still. There are 8 if you do not say. This
telescope has no drift, so its wavefront is the same in all of them, and `windows=1` draws
one image in place of eight.

```{code-cell} ipython3
alone = Subtraction(star_residual=0.0, disk_residual=0.0, rolls=1, reference_share=0.0, basis="the background is known")
short_s = float(around.counts(table, offset_arcsec, alone).visit_time_s(around.flux, 7.0))
n_frames = int(np.ceil(short_s / 100.0))
check = Exposure(
    "check",
    target="Sun twin",
    instrument="imager",
    start_s=40.6 * d2s,
    pointing=Pointing(0.0),
    plan=FramePlan(frame_time_s=100.0, n_frames=n_frames),
)
mean, parts_of = expected(sky, observatory, check)


@jax.jit
def draw(key):
    """The electrons in the circle of one frame."""
    (frame,) = simulate(sky, observatory, [check], key, windows=1)
    return jnp.sum(weights * frame.data)


sums = np.asarray(jax.lax.map(draw, jax.random.split(jax.random.key(1), 1000), batch_size=50))
signal = float((weights * np.asarray(parts_of.charge.data[1])).sum())
predicted = float(around.counts(table, offset_arcsec, alone).snr(around.flux, 100.0 * n_frames))
measured = signal / sums.std()
print(f"{n_frames} frames of 100 s")
print(f"signal over scatter: {measured:.2f} +- {measured / np.sqrt(2000):.2f} in the frames, {predicted:.2f} predicted")
```

The histogram shows what was measured. The scatter of the thousand sums is the noise, and
the distance to the dotted line, where their mean would be without a planet, is the signal:

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")
ax.hist(sums, bins=30, color="0.65")
ax.axvline(sums.mean(), color="0.3", linestyle="--", label="mean of the frames")
ax.axvline(sums.mean() - signal, color=color["planet"], linestyle=":", label="mean without the planet")
ax.set_xlim(sums.mean() - signal - 3 * sums.std(), sums.mean() + 4 * sums.std())
ax.set_xlabel("Electrons in the circle, one visit")
ax.set_ylabel("Visits")
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8)
plt.show()
```

## What you can do now

You can work out a planet's electrons on paper, get the same count from an image and from a
table, turn it into the length of a visit, say what is left after a subtraction, and test
the answer with drawn frames.

[Exposure times through a year](../how-to/exposure_times_for_a_scene.md) does this for a
planet that moves, and for mirrors of other sizes.
[Exposure time from circles](../explanation/exposure_time.md) says what the table and the
subtraction assume. To start from the numbers that a paper states about a coronagraph,
without any image, see [jaxedith](https://jaxedith.readthedocs.io/en/latest/), and
[one planet, three routes](../explanation/three_routes.md) for how the answers compare.
