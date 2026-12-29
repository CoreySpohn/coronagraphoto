---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Simulate a detector image, one piece at a time

A coronagraph removes most of a star's light and leaves a faint planet in a sea of leaked
starlight, dust and detector noise. Before anyone builds the instrument they want to know
what that picture looks like. Is the planet visible? How bright is the background beside
it? This tutorial builds the picture for a Sun-like star 10 pc away with an Earth-like
planet at 1 AU, one object at a time, and prints the objects as they are built.

An image needs three descriptions:

- a **sky**, the scene around each star, from [skyscapes](https://skyscapes.readthedocs.io/en/latest/),
- an **observatory**, a telescope with detectors and instruments,
- an **exposure**, one line in a log book: which star, which instrument, when, and for how long.

{mod}`coronagraphoto` holds the last two and turns all three into electrons.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, d2s, rad2arcsec
from optixstuff import Band, FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip
from yippy.table import TableOptics

from coronagraphoto import (
    COMPONENTS,
    Exposure,
    Instrument,
    Observatory,
    Telescope,
    expected,
    simulate,
)

jax.config.update("jax_enable_x64", True)
```

```{code-cell} ipython3
:tags: [hide-cell]

import logging

import matplotlib

hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
logging.getLogger("yippy").setLevel(logging.ERROR)
cmap = hwostyle.colormaps.Colormaps("light").readouts  # the color map for detector images
styles = ep.style.SourceStyles(["planet", "star leakage", "local zodi", "exozodi"])
color = {name: styles[name]["color"] for name in ("planet", "star leakage", "local zodi", "exozodi")}
```

## The sky

A scene is built from a star, a planet, the orbit that connects them, and dust. The star is
a black body with the temperature and the radius of the Sun. The planet has the radius of
the Earth and a geometric albedo of 0.3: seen from the side of the star it is 0.3 times as
bright as a flat white disk of its size. Its orbit is nearly round, with a semi-major axis
of 1 AU, and tilted by 60 degrees from face-on. There is dust twice: around
the star, three times as much as around the Sun (3 zodis, the *exozodiacal* light), and in
our own solar system, through which every telescope looks (the *local zodiacal* light).

```{code-cell} ipython3
star = BlackbodyStar(teff_K=5772.0, radius_m=6.957e8)
planet = Planet([1.0], LambertianPhysicalModel(Ag=[0.3]))  # radius in Earth radii
scene = Scene.from_classical(
    star,
    planet,
    star_mass_Msun=1.0,
    planet_mass_Msun=Mearth2kg / Msun2kg,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=np.radians(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    disk=AYOExozodi(3.0),
    local_zodi=AYOZodi(),
    ra_deg=100.0,
    dec_deg=-20.0,
)
sky = {"Sun twin": scene}
print(scene)
```

The sky is a dictionary, so that a visit can also look at other stars. Its keys are the
names that an exposure uses.

A scene can say where its planet is on any day. `scene.positions(times_d)` returns the
offset from the star toward the east and toward the north, in arcseconds:

```{code-cell} ipython3
days = np.array([0.0, 40.6, 91.3, 182.6])
east, north = np.asarray(scene.positions(jnp.asarray(days)))[:, 0]
for day, e, n in zip(days, east, north):
    print(f"day {day:5.1f}: {e:+.4f} arcsec east, {n:+.4f} arcsec north, {np.hypot(e, n):.4f} from the star")
```

As a path on the sky, with east to the left as the sky looks from below:

```{code-cell} ipython3
def draw_orbit(ax):
    """Draw a year of the planet, with the star in the middle."""
    path = np.asarray(scene.positions(jnp.linspace(0.0, 365.25, 200)))[:, 0]
    ax.plot(*path, color="0.75", lw=1.5, zorder=1)
    ax.plot(0.0, 0.0, "*", color=color["star leakage"], markersize=14, markeredgecolor="0.3", zorder=2)
    ax.set_xlim(0.16, -0.16)
    ax.set_ylim(-0.16, 0.16)
    ax.set_aspect("equal")
    ax.set_xlabel("East of the star [arcsec]")
    ax.set_ylabel("North of the star [arcsec]")


fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
draw_orbit(ax)
ax.scatter(east, north, color=color["planet"], edgecolor="0.2", zorder=3)
for day, e, n in zip(days, east, north):
    ax.annotate(f"day {day:g}", (e, n), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
plt.show()
```

The orbit is tilted, so the planet's distance from the star on the sky changes by a factor
of two within the year. On which of these days can a coronagraph see it? That depends on
the coronagraph.

## The coronagraph

A coronagraph is described here by a *yield input package*: a folder of images that says
where the light of a point source ends up, for sources at many places in the field.
`fetch_yip` downloads a small public one on first use, a vortex coronagraph designed for a
telescope 7.2 m wide, and `TableOptics` makes an optic of it.

```{code-cell} ipython3
band = Band(525.0, 575.0)
coronagraph = TableOptics(open_yip(fetch_yip("eac1_aavc_2d")).prepare(), band=band)
lod_arcsec = coronagraph.lod_arcsec(550.0)
print(f"wavelength over diameter at 550 nm: {lod_arcsec:.5f} arcsec")
print(f"the same by hand: {550e-9 / 7.2 * rad2arcsec:.5f} arcsec")
```

The wavelength over the diameter of the telescope, $\lambda/D$, is the size of the
smallest detail that the telescope can see, and everything about a coronagraph is stated in
it. This package was calculated for light near 1000 nm. `band=` uses it at 525 to 575 nm,
at the same places in $\lambda/D$. That is right for a mask whose size grows with the
wavelength.

What does the coronagraph do to a planet? Move a point source outward from the star and add
up all of its light that arrives. `columns` takes the place of the source, its diameter
(None for a point), the wavelengths and a grid. For each wavelength it gives the share of
the source's light per square arcsecond of the grid, so the sum times the area of a pixel
is the share that arrives:

```{code-cell} ipython3
patch = PixelGrid.regular((160, 160), 0.25 * lod_arcsec, "arcsec")


@jax.jit
def share_that_arrives(separation_lod):
    """Share of a point's light in its image, for a place to the right of the star."""
    place = jnp.array([separation_lod * lod_arcsec, 0.0])
    image = coronagraph.columns(place, None, jnp.array([550.0]), patch)
    return image.data.sum() * patch.pixel_area


separations = np.linspace(0.5, 14.0, 28)
share = np.array([share_that_arrives(s) for s in separations])
half_way = np.interp(share.max() / 2, share, separations)

fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
ax.plot(separations, share, color=color["planet"])
ax.axvline(half_way, color="0.5", linestyle=":", label=f"half of the best, {half_way:.1f} $\\lambda/D$")
ax.set_xlabel(r"Distance from the star [$\lambda/D$]")
ax.set_ylabel("Share of the light that arrives")
ax.legend(frameon=False, loc="lower right")
plt.show()
```

Close to the star the mask takes the planet's light as well. The dotted line marks where
half of the best share arrives, which is one way to state the *inner working angle*.
Nothing is cut off there. The simulator draws a planet inside it with the little light that
arrives.

Now the days can be sorted. The dashed circle has the radius of the dotted line:

```{code-cell} ipython3
outside = np.hypot(east, north) > half_way * lod_arcsec
fig, ax = plt.subplots(figsize=(3.6, 3.6), layout="constrained")
draw_orbit(ax)
ax.add_patch(plt.Circle((0.0, 0.0), half_way * lod_arcsec, fill=False, color="0.4", linestyle="--"))
for day, e, n, out in zip(days, east, north, outside):
    ax.scatter(e, n, s=50, facecolor=color["planet"] if out else "none", edgecolor="0.2", zorder=3)
    ax.annotate(f"day {day:g}", (e, n), textcoords="offset points", xytext=(-8, 0), ha="right", va="center", fontsize=8)
plt.show()
for day, e, n in zip(days, east, north):
    print(f"day {day:5.1f}: {np.hypot(e, n) / lod_arcsec:.2f} lambda/D from the star")
```

On day 91.3 the planet is closest to the circle. On days 0 and 182.6 it is far out, but due
north and due south, where a picture that is flipped from left to right looks the same. Day
40.6 shows both directions, so that is the day this page looks.

## The observatory

An {class}`~coronagraphoto.Observatory` has three parts.

The **telescope** is what all instruments share. Here that is the width of the mirror. The
package says which share of the disk is open, so the collecting area follows, and an
`area_m2` beside the width is refused. Only optics that do not say their open share, such as
published numbers, need `area_m2` too: the open area of the mirror as drawn.

The **detector** is described in two steps. `chargedup.DetectorHardware` is the data
sheet of the chip: the size and number of pixels, the share of photons that become
electrons (the quantum efficiency), the dark current, and the noise. The reader
`chargedup.integration.IntegratingDetector` gathers light over those pixels. A pixel has to
be narrower than half of $\lambda/D$ at the shortest wavelength of the band, or be read
with enough samples along each side (`oversample=`). Otherwise the `Observatory` refuses
to be made, and says how many samples to take:

```{code-cell} ipython3
print(f"half of lambda/D at 525 nm: {coronagraph.lod_arcsec(525.0) / 2 * 1000:.2f} mas")
```

So the pixels here are 7 milliarcseconds (mas) wide.

The **instrument** connects one coronagraph, one detector and one band. Its `gain` is the
share of photons that mirrors and filter pass. A constant 0.4 stands in for them.

```{code-cell} ipython3
chip = DetectorHardware(
    pixel_scale_arcsec=0.007,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
imager = Instrument(
    optics=coronagraph,
    detector="visible",
    rule=BandRule.from_band(band),
    gain=Transmission([525.0, 575.0], [0.4, 0.4]),
)
observatory = Observatory(
    Telescope(diameter_m=7.2),
    detectors={"visible": IntegratingDetector(chip)},
    instruments={"imager": imager},
)
print(observatory)
print(observatory.instruments["imager"].rule)
```

The last lines are the wavelengths at which images are drawn. The light of a band is an
integral over wavelength, and the rule replaces it by a sum over a few well-chosen
wavelengths (its nodes) with weights in nm. How many are needed follows from the filter and
from how far the pixels reach, so nobody has to choose. Another filter is another
instrument in the same dictionary.

## The exposure

An exposure names a target and an instrument. It starts at a time in seconds after the
epoch of the scene, points with a roll angle, and has a frame plan: 36 frames of 100 s. The
epoch is the instant at which the planet has the mean anomaly `M0_rad`. This scene was made
without `epoch=`, so its epoch is not a calendar date, and an exposure of it states
`start_s`, not a date.

```{code-cell} ipython3
look = Exposure(
    "first look",
    target="Sun twin",
    instrument="imager",
    start_s=40.6 * d2s,
    pointing=Pointing(roll_deg=0.0),
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)
print(look)
```

## A noiseless image

{func}`~coronagraphoto.expected` returns two things: the mean record of the exposure, which
is what the detector would report on average, and the charge that it was read from, taken
apart by source.

```{code-cell} ipython3
record, collected = expected(sky, observatory, look)
print("record:", record.data.shape, "in", record.measure, "electrons of the exposure")
print("charge:", collected.charge.data.shape, "in the order", COMPONENTS)
```

The charge has one image for each kind of light. The last two are empty here: `thermal` is
the glow of warm mirrors, and this telescope states none, and `field` is the light of stars
and galaxies that happen to stand behind the target. A scene that holds them needs an epoch,
and the telescope has to say where it is, for example
`Telescope(diameter_m=7.2, observer=GeocentricObserver())` with `GeocentricObserver` from
`orbix.observatory`. Otherwise the exposure is refused. The other four share one scale:

```{code-cell} ipython3
side = 64 * 0.007 / 2
extent = (side, -side, -side, side)  # east to the left, north up
light = {name: np.asarray(image) for name, image in zip(COMPONENTS, collected.charge.data)}

kinds = ("star", "planets", "disk", "local_sky")
fig, axes = plt.subplots(1, 4, figsize=(11.0, 2.9), layout="constrained")
ep.plot.compare_row(
    [light[name] for name in kinds],
    [name.replace("_", " ") for name in kinds],
    axes=axes,
    extent=extent,
    floor=1e-2,
    cmap=cmap,
    cbar_label="Electrons per pixel",
)
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
for name in COMPONENTS:
    print(f"{name:10s} {light[name].sum():9.1f} electrons in all, {light[name].max():6.2f} in the brightest pixel")
```

The star leaks a pattern of speckles that fills the field. The planet is one compact spot.
The disk is brightest near the star, with a hole where the mask is. The local sky is
almost even, with the same hole. The dust gives far more light than the planet, but it is
spread over all pixels.

Is the planet where the scene says it is? The middle of 64 pixels lies between pixels 31
and 32, at 31.5. At roll zero columns grow toward the west and rows toward the north:

```{code-cell} ipython3
column = 31.5 - east[1] / 0.007
row = 31.5 + north[1] / 0.007
found = np.unravel_index(light["planets"].argmax(), (64, 64))
print(f"by hand: column {column:.1f}, row {row:.1f}")
print(f"brightest pixel of the planet: column {found[1]}, row {found[0]}")
```

[Which way is up](../explanation/image_orientation.md) draws this rule, also for a telescope
that is rolled.

## What the image does not know

An image can be wrong without looking wrong. A planet may lie where no image was
delivered, for example. So each pixel of a record has a second number, a *status word*. It
is zero if there is nothing to say:

```{code-cell} ipython3
words = np.asarray(record.status)
print(f"{np.sum(words != 0)} of {words.size} pixels have something to say")
```

Here you can use every pixel. [From light to a record](../explanation/charge_and_record.md)
shows two images that do have something to say, and how to read it.

## A frame with noise

{func}`~coronagraphoto.simulate` draws what the detector would really give: photons that
arrive one by one, dark current, and the noise of the reads. It takes a list of exposures
and a random key, and returns one frame for each. The same key gives the same frames.

```{code-cell} ipython3
(frame,) = simulate(sky, observatory, [look], jax.random.key(0))

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
ep.plot.compare_row(
    [np.asarray(record.data), np.asarray(frame.data)],
    ["Mean", "One frame"],
    axes=axes,
    extent=extent,
    floor=1.0,
    cmap=cmap,
    cbar_label="Electrons per pixel",
)
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()
print(f"electrons in the mean: {float(record.data.sum()):.0f}")
print(f"electrons in the frame: {float(frame.data.sum()):.0f}")
```

The two totals differ by about the square root of their size, as counting has it. The
planet is hard to find in the frame by eye.

## Use the answer key

A simulation has one thing that no telescope has: it knows how many electrons of each pixel
came from where. So the mean of everything but the planet can be taken away exactly:

```{code-cell} ipython3
beside = np.asarray(record.data) - light["planets"]
left = np.asarray(frame.data) - beside

fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), layout="constrained")
limit = 3 * float(light["planets"].max())
ep.plot.imshow_diverging(left, ax=axes[0], extent=extent, vlim=limit, colorbar=False)
ep.plot.imshow_diverging(light["planets"], ax=axes[1], extent=extent, vlim=limit, colorbar="figure", cbar_label="Electrons per pixel")
axes[0].set_title("Frame less its background")
axes[1].set_title("The planet alone")
for ax in axes:
    ax.set_xlabel("East of the star [arcsec]")
axes[0].set_ylabel("North of the star [arcsec]")
plt.show()

near = (slice(found[0] - 2, found[0] + 3), slice(found[1] - 2, found[1] + 3))
print(f"in 5 by 5 pixels: {left[near].sum():.0f} electrons left, {light['planets'][near].sum():.0f} from the planet")
print(f"scatter of such a sum: {np.sqrt(np.asarray(record.data)[near].sum()):.0f}")
```

What is left is the planet and the noise of all the light that was there. The planet's
electrons are several times the scatter, so this hour is enough to see it if everything
else is known. No real pipeline can subtract the truth. How much worse it does than this is
what a simulation can measure.

## What you can do now

You can describe a sky, an observatory and an exposure, compute the mean image of each kind
of light, draw a noisy frame, and find a planet in it by hand.

One hour was a guess. The next page asks
[how long the telescope has to look](count_rates_and_exposure_time.md). To look on another
day, at another roll or in another band, see
[change the observation](../how-to/change_the_observation.md). To put masks and mirrors of your own in
place of the package, [draw a coronagraph](../how-to/draw_your_own_coronagraph.md).
