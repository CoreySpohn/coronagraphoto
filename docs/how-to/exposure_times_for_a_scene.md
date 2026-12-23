---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Exposure times for every planet and every day of a scene

A survey code needs the time to a signal-to-noise ratio for every planet of a system at
every candidate observation time. Building the aperture tables once and reading them for
all planets and all times at once is one call and is fast enough to repeat inside a
search. The system is the one from the [first tutorial](../tutorials/first_image.md), with
one planet, read at 49 days through a year.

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

## Build the tables once

The response belongs to the instrument and the band, and the record to the target. Both are built a
single time, with the arguments and the cost described in
[count rates and an exposure time](../tutorials/count_rates_and_exposure_time.md).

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

The response holds the throughput of the aperture against separation, the one part of the read that is the
same for every planet. The figure marks the separations the planet visits through the year.

```{code-cell} ipython3
step_arcsec = float(response.separation_step_arcsec)
ring_lod = np.arange(response.throughput.shape[-1]) * step_arcsec / float(coronagraph.frame.lod_to_arcsec(550.0))
mid = response.throughput.shape[2] // 2
supported = np.asarray(response.throughput_supported)[0, mid]
year_lod = np.hypot(*np.asarray(scene.positions(jnp.linspace(0.0, 365.25, 200)))[:, 0, :]) / float(coronagraph.frame.lod_to_arcsec(550.0))
fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
ax.plot(ring_lod[supported], np.asarray(response.throughput)[0, 0, mid][supported], "o-", ms=3, color="0.15")
ax.axvspan(year_lod.min(), year_lod.max(), color=color["planet"], alpha=0.25, label="separations in the year")
ax.set_xlabel(r"Separation [$\lambda/D$]")
ax.set_ylabel("Aperture throughput")
ax.legend(frameon=False, loc="lower right", fontsize=8)
plt.show()
```

## Read every planet at every time

{func}`coronagraphoto.scene_aperture_rates` reads the planets of a scene at an array of times,
taking each planet's position and flux from the scene. The fields of the result have shape `(W, Q, K, T)`:
bands, wavelength nodes, planets and times. Each planet at each time is one trial with its own
status word, so `Rates.status` has shape `(K, T)`. The detector and the calculator read one trial at
a time, so `per_trial` maps them over the last two axes with `jax.vmap`. The detector's quantum
efficiency and survival fraction turn photons into electrons and integrate the nodes, and
{func}`optixstuff.exposure_time` turns the electrons into one time per band, planet and day.

```{code-cell} ipython3
times_d = jnp.linspace(0.0, 365.25, 49)
post_processing = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)


def per_trial(consumer, rates):
    """Apply a one-trial consumer to every planet and time of a scene read."""
    batch = rates.batch_shape

    def axes(axis):
        return jax.tree.map(lambda x: axis if jnp.shape(x)[-2:] == batch else None, rates)

    over_times = jax.vmap(consumer, in_axes=(axes(-1),), out_axes=-1)
    return jax.vmap(over_times, in_axes=(axes(-2),), out_axes=-2)(rates)


def solve(trial):
    return ox.exposure_time(
        detector.electrons(trial),
        detector,
        7.0,
        frame_time_s=100.0,
        post_processing=post_processing,
    )


rates = cp.scene_aperture_rates(record, scene, times_d)
result = per_trial(solve, rates)
print("photon rates (W, Q, K, T):", rates.planet.shape)
print("exposure times (W, K, T): ", result.time_s.shape)
```

## Mask what cannot be reached

A planet that no exposure can reach has `valid` False and a time of NaN: its signal is at or
below the floor set by the residual speckle and exozodi fractions (here 1/30 and zero, as in the other pages), or it lies where the tables
hold no data. The NaN cannot be summed by accident, so mask on `valid` first. The figure
puts the time beside the two quantities that drive it, the separation and the contrast.

```{code-cell} ipython3
lod_arcsec = float(coronagraph.frame.lod_to_arcsec(550.0))
separation_lod = np.hypot(*np.asarray(scene.positions(times_d))[:, 0, :]) / lod_arcsec
contrast = np.asarray(scene.contrasts(550.0, times_d))[0]
hours = np.asarray(result.time_s)[0, 0] / 3600.0
valid = np.asarray(result.valid)[0, 0]

fig, axes = plt.subplots(3, 1, figsize=(5.6, 6.2), sharex=True, layout="constrained")
axes[0].plot(times_d, separation_lod, color="0.15")
axes[0].axhline(coronagraph.curves().iwa_lod, color="0.5", linestyle=":", label="inner working angle")
axes[0].legend(frameon=False, loc="upper center")
axes[0].set_ylabel(r"Separation [$\lambda/D$]")
axes[1].semilogy(times_d, contrast, color=color["planet"])
axes[1].set_ylabel("Contrast at 550 nm")
axes[2].semilogy(np.asarray(times_d)[valid], hours[valid], "o", color=color["planet"])
axes[2].plot(np.asarray(times_d)[~valid], np.full(int((~valid).sum()), 0.03), "x", color="0.2", transform=axes[2].get_xaxis_transform(), label="no valid time")
axes[2].legend(frameon=False, loc="upper center", fontsize=8)
axes[2].set_xlabel("Day of the year")
axes[2].set_ylabel("Time to S/N = 7 [hours]")
plt.show()
print(f"days with no valid time: {int((~valid).sum())} of {valid.size}")
print(f"shortest valid time: {np.nanmin(hours):.2f} hours")
```

The separation dips twice a year, because the tilted orbit carries the planet in front of and
behind the star. The contrast has one broad maximum and falls by more than an order of magnitude near the
second dip, where the planet is close to new phase. The time follows the contrast: it is
shortest while the planet is bright, climbs as the contrast falls, and the days marked with a cross are
the days when the planet is at the residual floor, so no time is long enough. A valid time
below the dotted line, the inner working angle, means that the tables hold data
there. The simulator applies no working-angle cut; whether to attempt a planet that close is a
choice a survey makes, and the tables only say what the exposure would cost.

The same times on the sky make the dependence on geometry visible. Each marker below is one of the 49 days, placed
where the planet is and coloured by its time to S/N = 7; the crosses are the days with no valid time.

```{code-cell} ipython3
track = np.asarray(scene.positions(times_d))[:, 0, :]
fig, ax = plt.subplots(figsize=(4.4, 3.8), layout="constrained")
ax.add_patch(plt.Circle((0.0, 0.0), coronagraph.curves().iwa_lod * lod_arcsec, fill=False, color="0.4", linestyle=":", label="inner working angle"))
ax.plot(0.0, 0.0, "*", color=color["star leakage"], markersize=14, markeredgecolor="0.3")
points = ax.scatter(track[0][valid], track[1][valid], c=hours[valid], norm=matplotlib.colors.LogNorm(), cmap=cmap, edgecolor="0.3", zorder=3)
ax.plot(track[0][~valid], track[1][~valid], "x", color="0.2", label="no valid time")
fig.colorbar(points, ax=ax, label="Time to S/N = 7 [hours]")
ax.set_xlim(0.16, -0.16)
ax.set_ylim(-0.16, 0.16)
ax.set_aspect("equal")
ax.set_xlabel("East offset [arcsec]")
ax.set_ylabel("North offset [arcsec]")
ax.legend(frameon=False, loc="upper left", fontsize=8)
plt.show()
```

## Add the day to a batch

The read is a pure array function, so it composes with `jax.jit` and `jax.vmap` over
anything it takes as an array, such as the observation time, the roll or a
planet's contrast. A function from a time to an exposure time, jitted:

```{code-cell} ipython3
@jax.jit
def time_to_snr(times_d):
    return per_trial(solve, cp.scene_aperture_rates(record, scene, times_d))

again = time_to_snr(times_d)
print("same as the eager read:", bool(np.allclose(np.asarray(again.time_s), np.asarray(result.time_s), equal_nan=True)))
```

For planets that are not in a scene (a population drawn from priors),
{func}`coronagraphoto.aperture_rates` takes an east and a north offset and either a planet
photon flux density or a contrast, and maps under `jax.vmap` the same way; see the
[aperture tables page](../explanation/exposure_time.md).

## A study of mirror sizes

`Telescope.diameter_m` makes the diameter of the mirror a number like any other: it can
be mapped over and differentiated, and one optic, detector, aperture table and compiled
program serve every size. **The design grows with the mirror, pixels included.** A mirror
s times as wide as the optics are drawn for (`AbstractOptics.diameter_m`) sees every angle
on the sky s times as large in that drawing and collects s squared times the light. Masks,
stops, wavefronts in nm, pixels and their noise stay as they are, the field of view is
fixed in lambda/D, and a pixel sees 1/s of its angle on the sky. Pixels of a fixed angle,
a mask of a fixed size, or segments and gaps of a fixed size are another optic.

The area is not typed: it is the `open_share` of the optics times the disk of the
diameter. This study uses the small toy coronagraph, drawn for 6.5 m, and an Earth twin
at 10 pc, 0.1 arcsec from its star.

```{code-cell} ipython3
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, PrecomputedZodi

from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observation import detector_places
from coronagraphoto.observatory import Instrument, Observatory, Telescope

band = Band(525.0, 575.0)
drawn_m = 6.5
lod = float(lambda_d_to_arcsec(1.0, 550.0, drawn_m))
twin = Planet(
    [1.0],
    GridPhysicalModel(
        [500.0, 600.0], [0.0, 180.0], np.full((1, 2, 2), 2e-10), held="linear"
    ),
)
sky = {
    "star": Scene.from_classical(
        FlatStar(1e8),
        twin,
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
camera = Instrument(
    ToyCoronagraph(band, diameter_m=drawn_m, period_arcsec=0.6, order=64),
    "camera",
    BandRule.from_band(band),
    Transmission([525.0, 575.0], [0.3, 0.3]),
)
chip = IntegratingDetector(
    Hardware(
        pixel_scale_arcsec=0.45 * lod,
        shape=(61, 61),
        qe=0.9,
        dark_current_e_per_pixel_s=3e-5,
        read_noise_e_rms=1.0,
    )
)
study = Observatory(Telescope(diameter_m=drawn_m), {"camera": chip}, {"cam": camera})
visit = Exposure(
    "one",
    target="star",
    instrument="cam",
    start_s=0.0,
    pointing=ox.Pointing(180.0),
    plan=FramePlan(100.0, 36),
)
subtraction = Subtraction(
    star_residual=0.0,
    disk_residual=0.0,
    rolls=2,
    reference_share=0.0,
    basis="photon and read noise only",
)
sizes_m = jnp.linspace(5.0, 11.0, 13)
```

The table is in the drawing of the optics, where a planet at a fixed place on the sky
moves outward as the mirror grows. So the lattice covers its places at all sizes, and the
table is made once.

```{code-cell} ipython3
ready = prepare(sky, study, visit)
offset = jnp.array([0.1, 0.0])  # east and north of the star, on the sky
x, y = np.asarray(detector_places(ready, offset))[0]
step = chip.cells().basis[0][0] / 4
first, last = (x * sizes_m[i] / drawn_m for i in (0, -1))
count = int(np.ceil(float(last - first) / step)) + 5
places = PixelGrid.regular(
    (9, count),
    step,
    "arcsec",
    center=(2 - float(first) / step, 4 - float(y) / step),
    frame=Frame(550.0, drawn_m, "circumscribed"),
)
table = reduce_to_apertures(ready, Circular(0.7), places)


def time_s(diameter_m):
    """Time to a signal to noise ratio of 7 for one diameter."""
    telescope = eqx.tree_at(lambda t: t.diameter_m, study.telescope, diameter_m)
    one = prepare(sky, eqx.tree_at(lambda o: o.telescope, study, telescope), visit)
    around = collect_background(one, 0)
    here = around.counts(table, around.offset_arcsec, subtraction)
    return here.visit_time_s(around.flux, 7.0)


times_s = jax.jit(jax.vmap(time_s))(sizes_m)
slope = jax.grad(time_s)(drawn_m)
print(f"at 6.5 m: {time_s(drawn_m) / 3600:.3g} h")
print(f"d ln(time) / d ln(diameter) at 6.5 m: {slope * drawn_m / time_s(drawn_m):.2f}")
```

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(4.6, 3.0), layout="constrained")
ax.loglog(sizes_m, times_s / 3600, "o-", ms=3, color="0.15")
ax.set_xlabel("Diameter [m]")
ax.set_ylabel("Time to S/N = 7 [hours]")
plt.show()
```

Far from a mask the time falls between the second and the fourth power of the diameter:
the planet gives s squared times the photons, and the light of the sky in the aperture does
not change. This planet is near the inner edge of the toy mask, where a wider mirror also
moves it out in lambda/D to where more of its light passes, so the time falls much faster.
A diameter changes what a mirror sees and collects
and nothing else: it says nothing about what such a mirror costs or whether its stability
is the same.
