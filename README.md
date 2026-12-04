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

**coronagraphoto** is a Python library designed to simulate coronagraphic observations of exoplanetary systems. The base "thing" it produces are images/photos, hence the name. It has been designed to bridge the gap between yield calculations and concrete image generation for missions like the Habitable Worlds Observatory (HWO).

The library integrates high-fidelity coronagraph models from the standard format used for yield calculations (dubbed a "Yield Input Package" and loaded via **[yippy](https://github.com/CoreySpohn/yippy)**) with detailed planetary system simulations (via **[ExoVista](https://github.com/alexrhowe/ExoVista)**) to produce realistic detector images.

Built on **JAX**, `coronagraphoto` supports JIT compilation and differentiation of scene predictions with fixed instrument geometry. JAX provides CPU and accelerator execution.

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

Enable float64 before loading orbital state vectors. This example downloads
a public scene and YIP on first use; the epoch must lie in the scene's recorded
time range.

```python notest
# Downloads a public scene and YIP on first use, so the docs test does not run it.
import jax

jax.config.update("jax_enable_x64", True)

from optixstuff import (
    ConstantThroughput,
    FramePlan,
    IdealDetector,
    Instrument,
    Observatory,
    Telescope,
)
from optixstuff.spectral import Band
from skyscapes import from_exovista
from skyscapes.datasets import fetch_scene
from yippy import fetch_yip, open_yip
from coronagraphoto import build_exposure, build_sampling, expected, observe

scene = from_exovista(fetch_scene(), load_disk=False)
coronagraph = open_yip(fetch_yip("eac1_aavc_2d")).prepare()
observatory = Observatory(
    Telescope(coronagraph.pupil),  # the telescope the YIP was computed for
    (
        Instrument(
            "imager",
            attenuating_elements=(ConstantThroughput(throughput=0.4),),
            coronagraph=coronagraph,
            detector=IdealDetector(pixel_scale_arcsec=0.01, shape=(128, 128)),
        ),
    ),
)
exposure = build_exposure(
    (Band(525.0, 575.0),),
    epoch=scene.epoch,
    instrument="imager",
    time_d=0.0,
    roll_deg=30.0,
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)
sampling = build_sampling(observatory, exposure, scene=scene)
rates = expected(scene, observatory, exposure, sampling=sampling)
data = observe(jax.random.PRNGKey(0), scene, observatory, exposure, sampling=sampling)
# imshow(data.image.data[0], origin="lower")
```

The orientation convention, disks, speckle fields, per-source records and JAX usage are covered in the
[documentation](https://coronagraphoto.readthedocs.io/en/latest/).
