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

## Read every planet at every time

{func}`coronagraphoto.scene_aperture_rates` reads the planets of a scene at an array of times,
taking each planet's position and flux from the scene. The fields of the result have shape `(W, Q, K, T)`:
bands, wavelength nodes, planets and times. The detector's quantum efficiency and survival fraction then turn photons into electrons and integrate the nodes, and
{func}`optixstuff.exposure_time` turns the electrons into one time per band, planet and day.

```{code-cell} ipython3
times_d = jnp.linspace(0.0, 365.25, 49)
post_processing = ox.PostProcessing(1 / 30, 0.0, background_variance_factor=2.0)

rates = cp.scene_aperture_rates(record, scene, times_d)
electrons = detector.electrons(rates)
result = ox.exposure_time(
    electrons, detector, 7.0, frame_time_s=100.0, post_processing=post_processing
)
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
axes[0].plot(times_d, separation_lod)
axes[0].axhline(coronagraph.curves().iwa_lod, color="0.5", linestyle=":", label="inner working angle")
axes[0].legend(frameon=False, loc="upper center")
axes[0].set_ylabel(r"Separation [$\lambda/D$]")
axes[1].semilogy(times_d, contrast)
axes[1].set_ylabel("Contrast at 550 nm")
axes[2].semilogy(np.asarray(times_d)[valid], hours[valid], "o")
axes[2].set_xlabel("Day of the year")
axes[2].set_ylabel("Time to S/N = 7 [hours]")
plt.show()
print(f"days with no valid time: {int((~valid).sum())} of {valid.size}")
print(f"shortest valid time: {np.nanmin(hours):.2f} hours")
```

The separation dips twice a year, because the tilted orbit carries the planet in front of and
behind the star. The contrast has one broad maximum and falls by more than an order of magnitude near the
second dip, where the planet is close to new phase. The time follows the contrast: it is
shortest while the planet is bright, climbs as the contrast falls, and the days with no marker are
the days when the planet is at the residual floor, so no time is long enough. A valid time
below the dotted line, the inner working angle, means that the tables hold data
there. The simulator applies no working-angle cut; whether to attempt a planet that close is a
choice a survey makes, and the tables only say what the exposure would cost.

## Add the day to a batch

The read is a pure array function, so it composes with `jax.jit` and `jax.vmap` over
anything it takes as an array, such as the observation time, the roll or a
planet's contrast. A function from a time to an exposure time, jitted:

```{code-cell} ipython3
@jax.jit
def time_to_snr(times_d):
    rates = cp.scene_aperture_rates(record, scene, times_d)
    return ox.exposure_time(
        detector.electrons(rates),
        detector,
        7.0,
        frame_time_s=100.0,
        post_processing=post_processing,
    )

again = time_to_snr(times_d)
print("same as the eager read:", bool(np.allclose(np.asarray(again.time_s), np.asarray(result.time_s), equal_nan=True)))
```

For planets that are not in a scene (a population drawn from priors),
{func}`coronagraphoto.aperture_rates` takes an east and a north offset and either a planet
photon flux density or a contrast, and maps under `jax.vmap` the same way; see the
[aperture tables page](../explanation/exposure_time.md).
