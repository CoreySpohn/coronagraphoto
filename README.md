<p align="center">
  <img width="500" src="https://raw.githubusercontent.com/coreyspohn/coronagraphoto/main/docs/_static/tmp_logo.png" alt="coronagraphoto logo" />
  <br><br>
</p>

<p align="center">
  <a href="https://pypi.org/project/coronagraphoto/"><img src="https://img.shields.io/pypi/v/coronagraphoto.svg?style=flat-square&logo=pypi" alt="PyPI"/></a>
  <a href="https://coronagraphoto.readthedocs.io"><img src="https://readthedocs.org/projects/coronagraphoto/badge/?version=latest&style=flat-square" alt="Documentation Status"/></a>
  <a href="https://github.com/CoreySpohn/coronagraphoto/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/CoreySpohn/coronagraphoto/ci.yml?branch=main&style=flat-square&logo=github&label=tests" alt="Tests"/></a>
  <a href="https://github.com/CoreySpohn/coronagraphoto/blob/main/LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square" alt="License"/></a>
  <a href="https://github.com/CoreySpohn/coronagraphoto/blob/main/pyproject.toml"><img src="https://img.shields.io/badge/python-3.12%2B-blue.svg?style=flat-square&logo=python" alt="Python 3.12+"/></a>
  <a href="https://doi.org/10.5281/zenodo.10950736"><img src="https://img.shields.io/badge/DOI-10.5281%2Fzenodo.10950736-blue?style=flat-square" alt="DOI"/></a>
</p>

---

# coronagraphoto

**coronagraphoto** simulates coronagraphic observations of exoplanetary systems. It turns a scene (a star, its planets, a disk and the local zodiacal light, from [skyscapes](https://github.com/CoreySpohn/skyscapes)) and an optical path (a telescope, a coronagraph and a detector, from [optixstuff](https://github.com/CoreySpohn/optixstuff) and a Yield Input Package loaded with [yippy](https://github.com/CoreySpohn/yippy)) into detector images and count rates. The images it produces give the library its name. It connects yield calculations to concrete images for missions such as the Habitable Worlds Observatory (HWO).

Built on JAX, the readers support JIT compilation and differentiation of scene predictions with fixed instrument geometry, on CPU or accelerators.

## Installation

```bash
pip install coronagraphoto
```

*(Note: You may need to install JAX separately to match your specific hardware acceleration requirements (CUDA/TPU/CPU).)*

## What it does

Three objects describe one observation: a `skyscapes.Scene`, an `optixstuff.Observatory` and an
`optixstuff.Exposure` built with `build_exposure`, plus the `build_sampling` quadrature that serves it.
Three readers turn them into numbers:

| Function | Output | Units |
|---|---|---|
| `photon_rates` | photon `Rates`, each field `(W, Q, ny, nx)` | photons/s/nm/pixel |
| `expected` | electron `Rates`, each field `(W, ny, nx)` | electrons/s/pixel |
| `observe` | `ExposureData`, `data.image` of shape `(W, ny, nx)` | electrons/pixel |

For exposure times without rendering an image, `aperture_response`, `aperture_record` and
`aperture_rates` read the same budget in an aperture, ready for `optixstuff.snr` and
`optixstuff.exposure_time`.

The documentation builds one example throughout: a Sun-like star at 10 pc with an Earth-like planet
at 1 AU, seen through the public EAC1 AAVC coronagraph. Start with the
[first image tutorial](https://coronagraphoto.readthedocs.io/en/latest/tutorials/first_image.html), then
[count rates and exposure time](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html).

## Quick start

This builds the example used throughout the documentation: a Sun-like star at 10 pc with an Earth-like planet at 1 AU, seen through a public coronagraph. The coronagraph downloads on first use.

```python notest
# Downloads a public YIP on first use, so the docs test does not run it.
import jax
import jax.numpy as jnp
from hwoutils.constants import Mearth2kg, Msun2kg
from optixstuff import (
    ConstantThroughput,
    Detector,
    FramePlan,
    Instrument,
    Observatory,
    Telescope,
)
from optixstuff.spectral import Band
from skyscapes import AYOZodi, Scene
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip

import coronagraphoto as cp

jax.config.update("jax_enable_x64", True)

scene = Scene.from_classical(
    BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
    Planet(jnp.ones(1), LambertianPhysicalModel(Ag=jnp.array([0.3]))),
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
    Telescope(coronagraph.pupil),  # the telescope the YIP was computed for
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
rates = cp.expected(scene, observatory, exposure, sampling=sampling)
data = cp.observe(
    jax.random.PRNGKey(0), scene, observatory, exposure, sampling=sampling
)
# imshow(data.image.data[0], origin="lower")
```

The orientation convention, disks, speckle fields, per-source records and JAX usage are covered in the
[documentation](https://coronagraphoto.readthedocs.io/en/latest/).
