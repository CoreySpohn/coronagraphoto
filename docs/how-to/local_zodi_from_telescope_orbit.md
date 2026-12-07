---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Local zodi from telescope geometry

The zodiacal light in front of a target depends on where the target is relative to the Sun, and
that changes through the year. The simulator therefore does not store a zodi image. It stores the
coronagraph's response to a uniform sky and asks the scene's zodi model for the sky's radiance at each
observation time. This page swaps the constant AYO zodi of the shared example for the
Leinert model, which follows the sightline, and shows how the local-zodi rate changes with the
time of year.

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

## Give the scene a sightline-dependent zodi

{class}`skyscapes.LeinertZodi` derives the ecliptic latitude and the longitude relative to the Sun
from the scene's sky position (`ra_deg`, `dec_deg`, `epoch`) and the time, using
`orbix.observatory.ecliptic_pointing`. It returns photons/s/m$^2$/nm/sr. The reader multiplies
by the collecting area, the optical throughput, the detector's pixel solid angle and the
coronagraph's response to a uniform sky; the quantum efficiency belongs to the detector. A scene
needs a sky position for this model, and the shared example has one.

```{code-cell} ipython3
from skyscapes import LeinertZodi

scene_leinert = eqx.tree_at(
    lambda s: s.local_zodi, scene, LeinertZodi(), is_leaf=lambda x: x is None
)
print(scene_leinert.local_zodi)
```

## Read the zodi through a year

The aperture record holds the uniform-sky response once and reads the radiance at each time, so a
year of observations costs one record. The local-zodi rate in the aperture around the planet, at
49 times spread through one year. The detector reads one trial (one planet at one time), so
`per_trial` maps it over the read with `jax.vmap`:

```{code-cell} ipython3
response = cp.aperture_response(
    observatory.select("imager"),
    sampling.quadrature,
    n_separations=32,
    n_angles=12,
    max_separation_arcsec=0.4,
)
times_d = jnp.linspace(0.0, 365.25, 49)


def zodi_rate(the_scene):
    record = cp.aperture_record(the_scene, observatory, exposure, response, sampling=sampling)
    rates = cp.scene_aperture_rates(record, the_scene, times_d)
    return np.asarray(per_trial(detector.electrons, rates).local_zodi)[0, 0]


def per_trial(consumer, rates):
    """Apply a one-trial consumer to every planet and time of a scene read."""
    batch = rates.batch_shape

    def axes(axis):
        return jax.tree.map(lambda x: axis if jnp.shape(x)[-2:] == batch else None, rates)

    over_times = jax.vmap(consumer, in_axes=(axes(-1),), out_axes=-1)
    return jax.vmap(over_times, in_axes=(axes(-2),), out_axes=-2)(rates)


leinert = zodi_rate(scene_leinert)
ayo = zodi_rate(scene)

ratio = leinert / ayo
fig, ax = plt.subplots(figsize=(5.0, 3.0), layout="constrained")
ax.plot(times_d, ratio)
ax.set_xlabel("Day of the year")
ax.set_ylabel("Leinert / AYO local zodi")
plt.show()
print(f"AYO radiance is constant; its rate varies by a factor {ayo.max() / ayo.min():.2f} as the planet moves")
print(f"Leinert / AYO, largest / smallest over the year: {ratio.max() / ratio.min():.2f}")
```

The aperture follows the planet, and the coronagraph's response to a uniform sky depends on where
in the field the aperture sits, so even the constant AYO radiance gives a rate that changes
with the planet's position. Dividing the two rates cancels that shared position factor and leaves
the ratio of the two radiances. The AYO zodi is a single surface brightness that does not depend on the sightline, and for
this target the Leinert radiance is below it for most of the year, so the ratio sits under one
except near its peak. The Leinert model follows the target's angle from the Sun, so the ratio traces the sightline
through the year. It has a main maximum when the target is closest to the Sun on the sky and a
smaller second bump half a year later, near opposition, where the model brightens slightly again
(the counterglow). How large the swing is depends on the target's ecliptic latitude: a target on
the ecliptic is several times brighter close to the Sun than opposite it, and one near the
ecliptic pole barely changes.

## Notes

- `time_d` is days from `exposure.epoch`, which is the scene's epoch in these examples. Convert absolute dates
  explicitly on the host with `scene.epoch.days(...)`.
- The time of a read is a required keyword. A default would return the zodi of the wrong season
  without any sign.
- Sun keepout is an observing constraint, independent of the background calculation, and is not
  applied here.
- The aperture record needs no rebuild as the year passes. For images, build the exposure at each
  time and call `expected`, or call `observe` with a frame plan for a noisy frame.
