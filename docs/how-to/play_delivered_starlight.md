---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
  execution_timeout: 300
---

# Play back starlight that somebody else computed

A thermal model of a whole observatory, a data challenge or a testbed gives you starlight
that you cannot compute yourself. This page puts it into the camera, moves it in time, and
gets from it what a live optic gives: images, frames, and the law that a fit reads.

What people deliver comes in three forms, and usually the third beside one of the others:

1. the star's **field** behind the coronagraph, how it answers some **modes** of the
   wavefront, and a table of the modes against time,
2. the star's field, or its **image**, at each time, without any modes,
3. a **package** of images for planets, dust and sky.

Two objects hold all of it. {class}`~optixstuff.delivered_star.DeliveredStar` is an optic: its
star comes from the delivered field, and all other light from the package.
{class}`~optixstuff.history.WavefrontHistory` is what the wavefront did, and it belongs to the
telescope.

The files here are made up. The script `made_up_run.py` beside these pages computes them from
a small coronagraph that drifts for four hours.

```{code-cell} ipython3
from dataclasses import replace

import eyepiece as ep
import jax
import jax.numpy as jnp
import made_up_run
import matplotlib.pyplot as plt
import numpy as np
from made_up_run import band, lod_arcsec, modes, samples, star_arcsec, wavelengths_nm

jax.config.update("jax_enable_x64", True)
folder = made_up_run.write_series()
for file in sorted(folder.glob("*.npz")):
    with np.load(file) as arrays:
        print(file.name, {name: arrays[name].shape for name in arrays})
```

```{code-cell} ipython3
made_up_run.write_package(folder)
print(*sorted(file.name for file in (folder / "package").glob("*.fits")), sep="\n")
```

## The optic

The field has the shape (wavelength, copy, y, x), and the response one more axis in front, for
the modes. Copies are for light that does not interfere. Here they are seven points on a star
that is as wide as the Sun at 10 pc.

```{code-cell} ipython3
from optixstuff.delivered_star import DeliveredStar
from optixstuff.history import WavefrontHistory
from yippy import open_yip
from yippy.table import TableOptics

run = np.load(folder / "run.npz")
package = TableOptics(open_yip(folder / "package").prepare(), band=band)
star = DeliveredStar(
    package,                          # planets, dust and sky
    grid=samples,                     # where the field is sampled, in lambda/D
    wavelengths_nm=wavelengths_nm,
    names=modes,
    field=run["field"],
    response=run["response"],         # change of the field per nm of each mode
    reach_nm=0.2,                     # how far the makers trust the line
    diameter_arcsec=star_arcsec,      # the star that the field was computed for
)
```

Two of these numbers nobody can see in the arrays, so they have no default. `reach_nm` is how
large a mode may get before the field is no longer a straight line in it. `diameter_arcsec` is
the size of the star, 0 for a point. A star of another size gets the difference from the package,
and a mark that says so.

### Is it the right way up, and in the right unit?

Ask this before anything else. An array that is mirrored, or a field in roots of contrast
where a share of the light is meant, gives images that look fine. The package has starlight of
its own, and `compare` lays the two on top of each other in every orientation:

```{code-cell} ipython3
print(star.compare())
```

Now the same delivery with its columns in the wrong order, and its field three times too
large:

```{code-cell} ipython3
wrong = replace(star, field=3 * run["field"][..., ::-1], response=3 * run["response"][..., ::-1])
print(wrong.compare())
```

A delivery that has to be mirrored is mirrored with `[..., ::-1]`, in the field and in the
response. `compare` cannot say which of the two files is the wrong one, and it refuses
nothing: a field may hold errors that the package was made without, and then the two are not
alike in any orientation.

## The history

The table goes on the telescope. Its times are seconds from the epoch of the scene, as the
starts of the exposures are.

```{code-cell} ipython3
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from skyscapes import Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import FlatStar, Planet

from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import COMPONENTS, expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope

history = WavefrontHistory(modes, run["times_s"], run["modes_nm"], held="linear")

chip = DetectorHardware(shape=(27, 27), pixel_scale_arcsec=0.4 * lod_arcsec, qe=0.9, dark_current_e_per_pixel_s=1e-4)
camera = Instrument(star, "chip", BandRule.from_band(band), Transmission([525.0, 575.0], [0.3, 0.3]))
observatory = Observatory(
    Telescope(area_m2=25.0, history=history),
    {"chip": IntegratingDetector(chip)},
    {"camera": camera},
)
sky = {
    "star": Scene.from_classical(
        FlatStar(1e6, star_arcsec),
        Planet([6.0], LambertianPhysicalModel(Ag=[0.3])),  # radius in Earth radii
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=0.8,
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        disk=AYOExozodi(1.0),
        dust_free=True,               # no dust of our own system; without this the scene is refused
    )
}
print(observatory)
```

`held` says what a row of the table is. `"linear"` is for samples of the wavefront at an
instant. `"bins"` is for rows that hold from one time to the next, such as the steps of a
mirror or the frames of a video.

Everything else is as with any other optic:

```{code-cell} ipython3
def exposure(name, start_s, roll_deg=0.0):
    """Forty minutes on the star."""
    return Exposure(name, target="star", instrument="camera", start_s=start_s, pointing=Pointing(roll_deg), plan=FramePlan(240.0, 10))


visit = [exposure("first", 600.0), exposure("second", 6000.0), exposure("third", 11400.0, 60.0)]
light = [np.asarray(expected(sky, observatory, one)[1].charge.data) for one in visit]

side = 27 * 0.4 * lod_arcsec / 2
stars = [dict(zip(COMPONENTS, one))["star"] for one in light]
fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.2), layout="constrained")
ep.plot.compare_row(stars, [f"Starlight, {one.identity}" for one in visit], axes=axes, extent=(-side, side, -side, side), floor=0.02, cbar_label="Electrons per pixel")
for ax in axes:
    ax.set_xlabel("Detector x [arcsec]")
axes[0].set_ylabel("Detector y [arcsec]")
plt.show()
```

The speckles change from exposure to exposure as the run says they do. Inside an exposure they
move too, and the image holds the mean of their light.

The star comes from the field alone. The planet and the dust come from the package:

```{code-cell} ipython3
for name in ("star", "planets", "disk"):
    print(f"{name:8s}", *(f"{one[COMPONENTS.index(name)].sum():9.0f}" for one in light), "electrons")
```

## Frames, and a law that knows the history

`simulate` takes frames, and `law` gives the probability of all of them together. The history is
known, so it is no unknown of the law: it moves the light that the law expects. Here the
planet's light is what we ask for, in units of its true value:

```{code-cell} ipython3
from coronagraphoto.frames import simulate
from coronagraphoto.visit import Shared, law, settled

frames = simulate(sky, observatory, visit, jax.random.key(0))
planet = Shared("planet", lambda sky, _: sky["star"].planets[0].flux_scale, sd=100.0)


def measure(observatory, **options):
    """The planet's light and its error from the frames, and whether that error holds."""
    state = settled(sky, observatory, [planet])
    score, _ = law(sky, observatory, visit, state, **options).given(frames)
    belief = score.belief.select(["planet[0]"])
    print(f"{belief.mean[0]:.3f} +- {np.linalg.norm(belief.root[0]):.3f}: {score.reason}")


measure(observatory)
```

`score.reason` also names warnings from the frames and the model, even
when the fit itself looks good.

A law that leaves the history out takes the moving starlight for a planet. Its error says
nothing about that, because an error is what a law expects of its frames. The score compares
the frames with it:

```{code-cell} ipython3
without = replace(observatory, telescope=Telescope(area_m2=25.0))
measure(without)
```

**Read the reason before the error.** Its short form is the mark `MISFIT_LEFT_OUT` of
`hwoutils.status` in `score.status`.

### If the run is not exact

No model of an observatory is exact. What is not known about the wavefront goes where it always
does, into `Telescope.drift`, as a size and a memory for each mode. The drift is then what
is left *around* the history:

```{code-cell} ipython3
from priorities import Process

error = Process(modes, sigma=jnp.full(6, 0.002), tau_s=jnp.full(6, 5000.0))
careful = replace(observatory, telescope=Telescope(area_m2=25.0, history=history, drift=error))
measure(careful)
```

An error that never changes has `tau_s=jnp.inf`.

A law takes the light for a straight line in this drift, and light is quadratic in it. At 2 pm
that is good enough. A run that is known less well needs the squares of the drift too:

```{code-cell} ipython3
error = Process(modes, sigma=jnp.full(6, 0.02), tau_s=jnp.full(6, 5000.0))
poor = replace(observatory, telescope=Telescope(area_m2=25.0, history=history, drift=error))
measure(poor, squares=True)
```

With `squares=True` the quoted error holds for a drift of any size within `reach_nm`. For six
modes it takes 21 more images of every exposure. In 60 visits with a drift of 20 pm the real
error was 0.97 times the quoted one. Without the squares it was 11 times as large, and the score
of each of these visits said so.

The history moves inside an exposure too, and there it multiplies the drift. No law holds that
product. `score.moving` says how much scatter it can add, in quoted errors: here it is less than
0.2 for the planet. A bright star whose light passes a zero in the middle of an exposure can have
more than one, and then the score says that its errors do not hold.

A run may also be wrong as a whole. A history has three numbers for that, `scale`, `offset_nm`
and `shift_s`, and a fit can free them like any other value:

```python notest
from photomancy.infer import Fit, maximize
from photomancy.records import Images, World
from priorities import Normal

free = {"observers[here].telescope.history.scale": Normal(1.0, 0.2)}
images = Images("here", visit, frames)
best = maximize(Fit(World(sky, {"here": observatory}), free, (images,)))
```

## What it does not know

**Beyond its end** a history says nothing. An exposure that runs past it is refused, by name:

```{code-cell} ipython3
try:
    expected(sky, observatory, exposure("too late", 13000.0))
except ValueError as reason:
    print(reason)
```

**Beyond its range** the line is no longer the truth. Then the star's image is marked as unknown,
and with it every pixel, because starlight is in all of them:

```{code-cell} ipython3
from hwoutils.status import status_names

wild = replace(observatory, telescope=Telescope(area_m2=25.0, history=replace(history, scale=8.0)))
image, _ = expected(sky, wild, visit[0])
print(*status_names(int(np.bitwise_and.reduce(image.status, axis=None))), "in every pixel")
```

**Between two samples** nobody knows what happened. The camera puts the light on a line from one
to the next, which is right on average. To see whether the samples are close enough, play
every second one:

```{code-cell} ipython3
coarse = WavefrontHistory(modes, run["times_s"][::2], run["modes_nm"][::2], held="linear")
thinned = replace(observatory, telescope=Telescope(area_m2=25.0, history=coarse))
for one, true in zip(visit, light):
    seen = np.asarray(expected(sky, thinned, one)[1].charge.data)
    print(f"{one.identity:7s} {np.abs(seen - true)[0].max() / true[0].max():.1e} of the brightest pixel")
```

## A series without modes

A series of fields or images has no modes, but it is a mixture of a few patterns whose shares
change. {func}`~optixstuff.delivered_star.star_from_series` finds them, and gives the same two
objects as before:

```{code-cell} ipython3
from optixstuff.delivered_star import star_from_series

with np.load(folder / "fields.npz") as series:
    from_fields = star_from_series(
        package, grid=samples, wavelengths_nm=wavelengths_nm, times_s=series["times_s"],
        fields=series["fields"], held="linear", diameter_arcsec=star_arcsec,
    )
with np.load(folder / "video.npz") as series:
    from_images = star_from_series(
        package, grid=samples, wavelengths_nm=wavelengths_nm, times_s=series["edges_s"],
        images=series["images"], held="bins", diameter_arcsec=star_arcsec,
    )


def play(optics, history):
    """The starlight of the second exposure."""
    instruments = {"camera": replace(camera, optics=optics)}
    telescope = Telescope(area_m2=25.0, history=history)
    here = Observatory(telescope, observatory.detectors, instruments)
    return np.asarray(expected(sky, here, visit[1])[1].charge.data[0])


for name, pair in (("fields", from_fields), ("images", from_images)):
    off = np.abs(play(*pair) - stars[1]).max() / stars[1].max()
    print(f"from {name}: {len(pair[0].names)} patterns, {off:.1e} of the brightest pixel off")
```

**Images know less than fields.** They have lost the phase, so they do not say how the starlight
answers a mirror, or how it adds to other starlight. The optic refuses both:

```{code-cell} ipython3
from optixstuff.light import Wavefront

push = replace(visit[1], command=Wavefront(("sag",), [0.01]))
imager = replace(camera, optics=from_images[0])
video_only = Observatory(Telescope(area_m2=25.0, history=from_images[1]), observatory.detectors, {"camera": imager})
try:
    expected(sky, video_only, push)
except ValueError as reason:
    print(str(reason)[:95], "...")
```

## Other deliveries, and how to write them down

**A linear model of an observatory, for a data challenge.** Its makers send a field, a response per
nm of each segment, and the path errors of a run. That is the first example of this page. One
wavelength is enough where the drift gives most of the light, and has to be said:
`DeliveredStar(..., band=band)` with one entry in `wavelengths_nm`.

**What is left behind a loop that holds a dark hole.** The loop moves a mirror in steps, so its
residual is a table with one row for each step. The steps go along the first axis, and the modes
along the second. With `held="bins"` each row holds from one time of `steps_s` to the next:

```{code-cell} ipython3
steps_s = np.arange(0.0, 14401.0, 900.0)
residual_nm = 0.3 * made_up_run.modes_nm((steps_s[1:] + steps_s[:-1]) / 2)
loop = WavefrontHistory(modes, steps_s, residual_nm, held="bins")
print(f"{play(star, loop).sum() / stars[1].sum():.2f} of the starlight of the open run")
```

**A video of the total light of a dark hole**, such as a run of a thermal model without its fields.
That is `star_from_series(..., images=video, held="bins")` above.

**A linear model that holds the dark hole only.** Then say which samples of the grid are known,
and list those alone, row by row, in the last axis of the field and of the response:

```python notest
star = DeliveredStar(package, grid=samples, known=dark_hole, field=listed, response=listed_slopes, ...)
```

A pixel that would need a sample from outside of the hole is marked as unknown. It takes about two
samples and one pixel from the edge of the hole until the first pixel is known, and more where the
charge of a detector spreads, so ask for a wider region than the one that you look at. Where the
light around the hole is much brighter than in it, take two samples per pixel
(`IntegratingDetector(chip, oversample=2)`), or the outermost known pixels err. The files of `hwo_sim` have this form, with contrast
as their unit, and `tiptilt.hwo_sim_star` reads them.

## A telescope that moves in time, before any optic

A history is not only for deliveries. It drives a live optic in the same way, and it does not
have to come from a model: any table will do. That is how to play a drift whose size grows with
time, which no steady law can draw. Here the modes walk at random:

```{code-cell} ipython3
live = replace(camera, optics=made_up_run.optic(), rule=BandRule.from_band(band, order=2))
times_s = np.arange(0.0, 36001.0, 600.0)
kicks_nm = 0.01 * np.random.default_rng(1).normal(size=(len(times_s), 6))
walk = WavefrontHistory(modes, times_s, np.cumsum(kicks_nm, axis=0), held="linear")
walking = Observatory(Telescope(area_m2=25.0, history=walk), observatory.detectors, {"camera": live})
for hour in (0, 4, 8):
    seen = expected(sky, walking, exposure(f"hour {hour}", hour * 3600.0))[1]
    print(f"hour {hour}: {float(seen.charge.data[0].sum()):9.0f} electrons of starlight")
```

`tiptilt.random_walk_trajectory` and `tiptilt.creep_trajectory` give such tables for modes that wander
without end, tied to each other or not, and for modes that creep one way. For modes that forget,
`sample` of a `priorities.Process` does.
