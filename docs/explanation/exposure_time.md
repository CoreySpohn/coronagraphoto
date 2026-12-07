---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Aperture rates, S/N and exposure time

The image readers answer "what does the detector see". A survey or scheduling
code asks a narrower question many millions of times: how long until this
planet reaches a signal-to-noise ratio. Rendering an image per question is far
too slow, so the answer is read from tables that the image path fills once.

## Response, record and read, each at its own cadence

| Step | Function | When | Cost here |
|---|---|---|---|
| Response | `aperture_response(selected, quadrature, rule=...)` | once per instrument and band set | seconds to minutes |
| Record | `aperture_record(scene, observatory, exposure, response, *, sampling)` | once per target, instrument and band set | one background render |
| Read | `aperture_rates(record, east_arcsec, north_arcsec, *, contrast=None, planet=None, time_d=...)` | once per planet and observation time | a few gathers |
| Scene read (the read, for every planet and time) | `scene_aperture_rates(record, scene, time_d, roll_deg=...)` | once per scene and set of times | a vmap of the read |

**Response.** Point sources are placed on rings around the star, imaged on
the detector pixels by the coronagraph, and summed in a circular aperture
centred on each source. The ring mean is the planet throughput at that
separation. The response also holds the aperture's pixel weights for a
centre at each half-pixel phase. Nothing in it depends on a target.

**Record.** The star leakage (with the instrument's speckle field), a uniform
sky of unit radiance and the scene's disk are rendered once, without planets,
by the same program as `photon_rates`. Each image is then summed in the
aperture at every position of a half-pixel lattice, by one convolution. The
planet table, `planet_response`, is the response throughput times the effective
collecting area, per unit planet photon flux density; `record.star` stores the
node-effective stellar photon flux density at build separately. The collecting area, optical throughput and the
instrument's `flux_scale` come from one product, `selected.effective_area_m2`
of the selected instrument (the telescope train included), so a record carries
the scale of the instrument it was built for. The scene's
own `flux_scale` leaves behave differently: the star's and the disk's are baked
into the tables, so changing one makes the record stale, while the local
zodi's is applied at each read and a planet's is carried by the photon flux
density passed to the read (the scene's `Sources.planets`). The record
refuses a response built for other hardware: another coronagraph, detector
pixel scale, pupil, precision, band layout or set of wavelength nodes raises
a `hwoutils.provenance.StampMismatchError` that names the fact, so a coronagraph
swapped with `equinox.tree_at` needs a new response. The refusal also fires
under `jax.jit`, where only the build stamps can be compared. A response whose
stamps cannot decide (one built by hand) is admitted, and the table values are
compared whenever the inputs are concrete. Under a trace the values are not
compared, so call `check_response(response, selected, quadrature)` on the host
first.

```python notest
selected = observatory.select("imager")
response = cp.aperture_response(selected, sampling.quadrature)
other = cp.aperture_response(observatory.select("spectrograph"), sampling.quadrature)
cp.aperture_record(scene, observatory, exposure, other, sampling=sampling)
# StampMismatchError: aperture response has incompatible build stamps: instrument
```

The record remembers what it was built from. `record.reads` lists
owner-qualified paths (`scene.star`, `observatory.instruments[imager].coronagraph`,
`exposure.time_d`, `sampling.quadrature.nodes_nm`), `record.built_at` holds the
build facts of the hardware and layout including the producer version,
`record.scene_digests` holds a digest of each frozen scene path, and
`record.build_time_d` counts days from `record.epoch`. A scene on another epoch
or with a changed frozen path is refused by `scene_aperture_rates` and
`check_record`; for a stack of records pass `check_record` one scene per record.

**Read.** A planet is an east and a north offset from the star and a photon flux
density, observed at a time. The planet response is read linearly between rings
and multiplied by that flux density. The backgrounds are read bilinearly at the detector position the
planet falls on, and the uniform-sky read is scaled by the local-zodi radiance
of that time.
Read a scene's node-effective planet photon flux density with `planet=`, in
photons/s/m^2/nm, so its light is independent of the record's stored star.
Alternatively, `contrast=` states a planet-to-star hypothesis relative to
`record.star` at build; exactly one of the two keywords is required.

```python notest
sources = scene.sources(record.quadrature, record.resolution, time_d)
by_flux = cp.aperture_rates(
    record, east_arcsec, north_arcsec, planet=sources.planets[:, :, 0, 0], time_d=time_d
)
by_contrast = cp.aperture_rates(
    record, east_arcsec, north_arcsec, contrast=1e-10, time_d=time_d
)
```

The read is a pure function of arrays, so it runs under `jax.jit`, `jax.vmap`
and `jax.grad`.

The read returns `optixstuff.Rates` in photons/s/nm at the exposure's
wavelength nodes, with the aperture's pixel count in `n_pix` and a second
record in `variance` summed with squared weights. The detector's quantum efficiency, survival fraction and
noise enter afterwards, so one record serves any detector setting, frame time
and post-processing assumption.

The system of the [first tutorial](../tutorials/first_image) is rebuilt in the folded cell, and the three tables
of the first two steps are built on it.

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
styles = ep.style.SourceStyles(
    ["planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal"]
)
color = {name: styles[name]["color"] for name in ("planet", "star leakage", "local zodi", "exozodi", "detector", "residual", "thermal")}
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

```{code-cell} ipython3
response = cp.aperture_response(
    observatory.select("imager"),
    sampling.quadrature,
    n_separations=32,
    n_angles=12,
    max_separation_arcsec=0.4,
)
record = cp.aperture_record(scene, observatory, exposure, response, sampling=sampling)
```

The response stores the aperture's pixel weights for a source centred on each half-pixel phase. The four
panels show those weights in one band for the four phases of the source in a pixel (y phase, x phase), so a source
that moves by half a pixel gets a different aperture.

```{code-cell} ipython3
kernels = np.asarray(response.kernels)[0, 0]
fig, axes = plt.subplots(2, 2, figsize=(4.4, 4.4), layout="constrained")
for (py, px), ax in zip(((0, 0), (0, 1), (1, 0), (1, 1)), axes.ravel()):
    image = ax.imshow(kernels[py, px], cmap="gray_r", vmin=0.0, vmax=1.0, origin="lower")
    ax.set_title(f"phase ({py}, {px}), sum {kernels[py, px].sum():.2f}", fontsize=9)
fig.supxlabel("Pixel column")
fig.supylabel("Pixel row")
fig.colorbar(image, ax=axes, label="Weight $w$", shrink=0.8)
plt.show()
```

The record holds the star's leakage summed in that aperture at every half-pixel position of the detector,
so the table has twice as many entries across as the detector has pixels. Reading it at the planet's position
is a bilinear lookup in this map (shown for the middle wavelength node).

```{code-cell} ipython3
mid = response.throughput.shape[2] // 2
half = 64 * 0.01 / 2
east, north = (float(v) for v in scene.positions(jnp.array([40.6]))[:, 0, 0])
crop = 3  # the outermost lattice rows hold no data
lattice = np.asarray(record.star_leakage)[0, 0, mid][crop:-crop, crop:-crop]
half_c = lattice.shape[0] * 0.005 / 2
fig, ax = plt.subplots(figsize=(4.4, 3.6), layout="constrained")
ep.plot.imshow_log(
    lattice,
    ax=ax,
    extent=(half_c, -half_c, -half_c, half_c),
    floor=1e-5,
    cmap=cmap,
    colorbar="figure",
    cbar_label="Photons/s/nm in the aperture",
)
ax.plot(east, north, "o", mfc="none", mec="w", ms=10)
ax.annotate("planet, day 40.6", (east, north), textcoords="offset points", xytext=(14, -22), fontsize=9,
            bbox=dict(boxstyle="round", fc="w", ec="0.4", alpha=0.9), arrowprops=dict(arrowstyle="-", color="w"))
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
plt.show()
```

## Local zodi and the observation time

The local zodi on the detector is the instrument's response to a uniform sky
times one number per wavelength: the sky's radiance along the line of sight.
The response belongs to the instrument. The radiance depends on where the
target sits relative to the Sun, which changes through the year: a target on
the ecliptic is several times brighter in zodi 45 degrees from the Sun than
opposite it.

The record therefore holds the two parts separately. It tabulates the response
per unit radiance (1 photon/s/m^2/nm/sr) and keeps what the radiance is
computed from: `scene.local_zodi` and the scene's sky frame (right ascension,
declination and epoch, `scene.sky_frame`), held as `record.local_zodi` and
`record.sky_frame` as they were at build time. A scene with no sky position is
allowed only with a local zodi that ignores the sightline, such as `AYOZodi`; a
pointing-dependent model raises a `ValueError` when it is read. Each read takes
`time_d`, days from that epoch, and

1. evaluates `record.local_zodi.photon_radiance(nodes_nm, sky_frame, time_d)` at
   the record's wavelength nodes; the model derives whatever it needs from the
   frame and the time (`LeinertZodi` finds the star's ecliptic latitude and its
   longitude from the Sun with `orbix.observatory.ecliptic_pointing`),
2. multiplies the uniform-sky read by it.

So one record per target, instrument and band set serves every observation
time; nothing is rebuilt as the year goes by. `time_d` is a required keyword
with no default: the time a record was built at says nothing about when it is
read, and a default would return the zodi of the wrong season without a sign.

The radiance costs a table lookup per wavelength node. Under `jax.vmap` a
`time_d` shared by a batch of planets (closed over, or `in_axes=None`) is
evaluated once for the batch; a `time_d` batched alongside the planets is
evaluated per read. Both stay inside the read budget below.

The local zodi and the scene's planet flux follow `time_d`. The stored star, the disk and any
speckle realization are those of the exposure the record was built from.

## Roll

Star leakage, local zodi and the pixel counts are fixed on the detector. The
exozodi is fixed on the sky. `aperture_rates(..., roll_deg=...)` reads the
first group where the planet falls at the requested roll and the exozodi where
it fell at `record.pointing.roll_deg`. The record stores the exposure's
`Pointing` at build time. `roll_deg` is the position angle of detector +y, as
in `build_exposure`; the [image orientation page](image_orientation) draws the convention.

## S/N and exposure time

The reduction belongs to optixstuff, which the jaxedith analytic path also
ends at (the [jaxedith docs](https://jaxedith.readthedocs.io/en/latest/) build its calculator on the same equations); [how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html) follows both roads. In short:

`snr(rates, detector, time_s, frame_time_s=..., post_processing=...)` and
`exposure_time(rates, detector, target_snr, frame_time_s=..., post_processing=...)`
take the read.
With planet electrons/s `p`, the variance rate `b` (the detector variance of one frame over its live seconds), and the squared residual rate `f2`:

- `S/N = p t / sqrt(b t + f2 t**2)`
- `t = snr**2 b / (p**2 - snr**2 f2)`

`b` comes from `detector.mean_and_variance`: source shot noise from the
squared-weight rates, dark current, clock-induced charge and read noise over
the aperture's pixels. `optixstuff.PostProcessing` sets the residual speckle and exozodi
fractions behind `f2` and a `background_variance_factor` that multiplies the
variance of every source but the planet. The factor is a required argument:
two for differential imaging, as in AYO and pyEDITH, one when no reference
image is subtracted. Both calculators require the `post_processing` argument:
there is no default, so no residual and a factor of one must be stated as
`PostProcessing(background_variance_factor=1.0)`.

The residual term is what makes the curve flatten. The figure reads the planet's rates from the record and
plots S/N against time for no residual and for a residual of 1/30 of the star's leakage, with the ceiling
$p / (\text{residual} \times \text{leakage})$ that the second curve approaches.

```{code-cell} ipython3
import optixstuff as ox

sources = scene.sources(record.quadrature, record.resolution, 40.6)
rates = cp.aperture_rates(record, east, north, planet=sources.planets[:, :, 0, 0], time_d=40.6)
electrons = detector.electrons(rates)
t_grid = np.geomspace(1e2, 1e8, 100)
fig, ax = plt.subplots(figsize=(4.6, 3.2), layout="constrained")
for residual, label, c, ls in ((0.0, "no residual", "0.55", "--"), (1 / 30, "residual 1/30", "0.15", "-")):
    pp = ox.PostProcessing(residual, 0.0, background_variance_factor=2.0)
    ax.loglog(t_grid, [float(ox.snr(electrons, detector, t, frame_time_s=100.0, post_processing=pp)[0]) for t in t_grid], color=c, linestyle=ls, label=label)
ceiling = float(electrons.planet[0]) / (float(electrons.star_leakage[0]) / 30)
ax.axhline(ceiling, color=color["residual"], linestyle=":", label="ceiling")
ax.set_xlabel("Exposure time [s]")
ax.set_ylabel("Signal-to-noise ratio")
ax.legend(frameon=False, loc="lower right", fontsize=8)
plt.show()
```

`optixstuff.exposure_time` returns `optixstuff.ExposureTime(time_s, valid)`. The time is continuous;
round it to whole frames with `optixstuff.frames_for_time`. A target that no
time can reach, because the planet is at or below the residual floor, has
`valid` False and a time of NaN, so it cannot be summed or scheduled as a
zero-cost target; mask on `valid` first.

```python notest
import jax
import optixstuff as ox
import coronagraphoto as cp

post_processing = ox.PostProcessing(1 / 30, 1 / 30, background_variance_factor=2.0)
exposure = cp.build_exposure(bands, epoch=scene.epoch, instrument="imager", time_d=0.0)
sampling = cp.build_sampling(observatory, exposure, scene=scene)
response = cp.aperture_response(observatory.select("imager"), sampling.quadrature)
record = cp.aperture_record(scene, observatory, exposure, response, sampling=sampling)


def time_to_snr(east_arcsec, north_arcsec, contrast, time_d):
    rates = cp.aperture_rates(
        record, east_arcsec, north_arcsec, contrast=contrast, time_d=time_d
    )
    return ox.exposure_time(
        rates,
        observatory.select("imager").detector,
        7.0,
        frame_time_s=100.0,
        post_processing=post_processing,
    )


# One observation time for the whole batch of planets, then a batch of times.
per_planet = jax.vmap(time_to_snr, in_axes=(0, 0, 0, None))
times = jax.jit(per_planet)(easts, norths, contrasts, 120.0)
by_time = jax.jit(jax.vmap(per_planet, in_axes=(None, None, None, 0)))
times = by_time(easts, norths, contrasts, observation_times_d)
```

`scene_aperture_rates(record, scene, time_d)` is that read mapped over every
planet of a scene and every time in `time_d`, with the positions and planet photon flux densities
taken from the scene at the record's wavelength nodes. Its `Rates` fields have
shape `(W, Q, K, T)` and its status word `(K, T)`, one per trial, as a `jax.vmap`
output. The detector and `optixstuff.exposure_time` read one trial, so map them
over the planet and time axes (the
[scene how-to](../how-to/exposure_times_for_a_scene.md) does this) for one time
per band, planet and time; a planet with `scene.valid` False reads zero and its
time is invalid.

## What the tables do not hold

- The aperture is a circle centred on the planet, fixed in angle within a
  band: its radius is `rule.radius_lod` at the band centre. Other aperture
  rules are not tabulated.
- The planet throughput is a ring mean. It hides the dependence on azimuth
  and on where the planet falls within a pixel;
  `ApertureResponse.throughput_ring_std` reports how much.
- Rates are zero with `Rates.supported` False where the aperture leaves the
  detector, where the separation leaves the planet table, and where the
  coronagraph has no response model. S/N and exposure time are then NaN and
  `valid` is False.
- The record holds one build time for its backgrounds and contrast reference: the star's flux, the
  disk and any speckle realization are those of `exposure.time_d`, held as
  `record.build_time_d` on the scene's epoch.
- The star's sky position is the one the scene held when the record was
  built; a scene edited afterwards needs a new record.
- Thermal is the record's per-pixel warm-telescope rate times `n_pix`, as in the
  image readers; the field-source term is zero.

## Agreement with the images

An aperture sum of `expected` images and a read of the record use the same
coronagraph products and the same pixel weights. On the validation scene (a
Gaussian YIP, a disk, a local zodi, two bands) the read reproduces the image
sums to rounding for the uniform leakage and zodi, to about 1e-4 for the
exozodi, and to 2e-3 for the planet on 0.2 lambda/D pixels, falling to 2e-4
on 0.1 lambda/D pixels. These numbers are for a smooth validation scene; on the
speckled scene of the [count rates tutorial](../tutorials/count_rates_and_exposure_time) the leakage
agrees to a couple of percent. A read at a time other than the build time reproduces
the aperture sum of local-zodi images rendered at that time to rounding
(4e-15 relative). A read with its S/N and exposure time costs about 0.25
microseconds per planet when batched on one CPU core, whether the time is
shared by the batch or differs on every read.

For the same quantities built up by hand on the shared example, see
[count rates and exposure time](../tutorials/count_rates_and_exposure_time) and
[exposure times for a scene](../how-to/exposure_times_for_a_scene).
