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

**coronagraphoto** simulates coronagraphic observations of exoplanetary systems. A sky (stars with their planets and dust, from [skyscapes](https://github.com/CoreySpohn/skyscapes)), an observatory (a telescope with its instruments and detectors) and an exposure go in. A mean image, noisy frames, an exposure time or the probability of recorded frames come out, all made from the same electrons. What the coronagraph does to light comes from delivered images, a Yield Input Package read by [yippy](https://github.com/CoreySpohn/yippy), or from a model of its masks and mirrors in [physicaloptix](https://github.com/CoreySpohn/physicaloptix).

It is built on JAX: the mean image can be compiled, mapped over many cases and differentiated, on a CPU or an accelerator.

## Installation

```bash
pip install coronagraphoto yippy  # yippy supplies the quick start coronagraph
```

*(Note: You may need to install JAX separately to match your specific hardware acceleration requirements (CUDA/TPU/CPU).)*

## What it does

| You want | Use | You get |
|---|---|---|
| the picture without noise | `expected` | electrons per pixel, or counts of a counting detector, and the electrons by kind of light |
| pictures with noise | `simulate` | one frame per exposure |
| the time to see a planet | `collect_background`, `reduce_to_apertures` | the time to a signal to noise ratio |
| what frames say | `law` | the probability of the frames of a visit, for a fit |

## Quick start

A Sun-like star at 10 pc with an Earth-like planet and dust, seen for an hour through a public coronagraph, which downloads on first use.

```python notest
# Downloads a public package on first use, so the docs test does not run it.
import jax
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, d2s
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip
from yippy.table import TableOptics

from coronagraphoto import (
    Exposure,
    Instrument,
    Observatory,
    Telescope,
    expected,
    simulate,
)

jax.config.update("jax_enable_x64", True)

sky = {
    "Sun twin": Scene.from_classical(
        BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
        Planet([1.0], LambertianPhysicalModel(Ag=[0.3])),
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
}
band = Band(525.0, 575.0)
chip = DetectorHardware(pixel_scale_arcsec=0.007, shape=(64, 64), qe=0.9)
imager = Instrument(
    optics=TableOptics(open_yip(fetch_yip("eac1_aavc_2d")).prepare(), band=band),
    detector="visible",
    rule=BandRule.from_band(band),
    gain=Transmission([525.0, 575.0], [0.4, 0.4]),  # mirrors and filter
)
observatory = Observatory(
    Telescope(diameter_m=7.2),
    detectors={"visible": IntegratingDetector(chip)},
    instruments={"imager": imager},
)
exposure = Exposure(
    "first look",
    target="Sun twin",
    instrument="imager",
    start_s=40.6 * d2s,
    pointing=Pointing(roll_deg=0.0),
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)

image, light = expected(sky, observatory, exposure)
(frame,) = simulate(sky, observatory, [exposure], jax.random.key(0))
# imshow(frame.data, origin="lower")
```

The [first tutorial](https://coronagraphoto.readthedocs.io/en/latest/tutorials/first_image.html) builds this one piece at a time, and [the next one](https://coronagraphoto.readthedocs.io/en/latest/tutorials/count_rates_and_exposure_time.html) finds out how long the exposure has to be.
