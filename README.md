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

## Key Features

*   **End-to-End Simulation**: From astrophysical scenes to detector readouts.
*   **JAX & JIT Compatible**: High-performance simulations using functional programming patterns.
*   **Modular Design**: flexible optical paths, easily swappable coronagraphs and detectors.
*   **HWO Ready**: Specifically designed to support yield modeling for future direct imaging missions.

## Installation

```bash
pip install coronagraphoto
```

*(Note: You may need to install JAX separately to match your specific hardware acceleration requirements (CUDA/TPU/CPU).)*

## Photon budgets and detector images

Scenes come from `skyscapes`; hardware and detector statistics come from
`optixstuff`. Three objects describe one observation. An `Observatory` holds a
`Telescope` and its named `Instrument` configurations. An `Exposure`, built
with `build_exposure`, is the commanded event: the bands, the epoch, the
instrument name, the start time, the roll and the frame plan. It holds no
scene. A `SpectralSampling`, built with `build_sampling`, holds the wavelength
quadrature and the `Resolution` that serve the event. The image reader takes
`(scene, observatory, exposure, *, sampling)`:

| Function | Output | Units |
|---|---|---|
| `photon_rates` | photon `Rates`, each field `(W, Q, ny, nx)` | photons/s/nm/pixel |
| `expected` | electron `Rates`, each field `(W, ny, nx)` | electrons/s/pixel |
| `observe` | `ExposureData`, `data.image` of shape `(W, ny, nx)` | electrons/pixel |

The fields are `planet`, `star_leakage`, `local_zodi`, `exozodi`, `thermal`
and `field_sources`, the light of unbound sources in the scene's
`field_sources` and of its resolved `field_galaxies` (zero without them). `thermal` is the warm telescope's uniform emission from
`Instrument.warm_emission`, zero without it. Call `.total()`
to combine terms. Optical throughput excludes detector yield. Only
`detector.electrons` applies QE and survival, at the quadrature nodes.
`observe` calls `detector.draw` once on the combined electron budget.

`expected` scans nodes and accumulates band images, holding one node's
images at a time. `photon_rates` retains all nodes for inspection and small
problems. `build_sampling` builds the quadrature on the host from the selected
instrument and the scene's tabulated sources. Its Gauss-Legendre rule splits at
every declared break, including detector QE knots, and the sampling also holds
the `Resolution` that reduces each tabulated spectrum (star, planet, local
zodi) to the band's nodes, so a line-rich table integrates exactly with few
nodes. A band a table does not cover is refused. A table's knot grid is a
static `Knots` value, never a leaf; a scene that holds a NumPy leaf is refused
at entry. Reuse one exposure and one sampling across readers, and change other
fields of the exposure with `dataclasses.replace`. `exposure.time_d` counts days
from `exposure.epoch`, which need not be the scene's epoch.

## Exposure times

A yield or scheduling code needs the time to a signal-to-noise ratio for
millions of candidate planets, far more than can each be rendered. The image
path fills tables once and the answer is read from them:

| Function | When | Output |
|---|---|---|
| `aperture_response(observatory.select(name), quadrature)` | once per instrument and band set | planet throughput against separation, aperture pixel weights |
| `aperture_record(scene, observatory, exposure, response, *, sampling)` | once per target and exposure | star-leakage, uniform-sky and exozodi tables summed in the aperture on a half-pixel lattice, and `planet_response` plus build-time `star` |
| `aperture_rates(record, east_arcsec, north_arcsec, *, contrast=None, planet=None, time_d=...)` | once per planet and time | aperture `Rates`, photons/s/nm, with `n_pix` and squared-weight `variance` |
| `scene_aperture_rates(record, scene, time_d)` | once per scene and set of times | the same read for every planet at every time, `Rates` fields `(W, Q, K, T)`, ready for `optixstuff.exposure_time` |
| `optixstuff.snr(rates, detector, time_s, frame_time_s=..., post_processing=...)` | once per planet | S/N per band |
| `optixstuff.exposure_time(rates, detector, target_snr, frame_time_s=..., post_processing=...)` | once per planet | `ExposureTime(time_s, valid)` per band |

The last three are pure array functions for `jax.jit`, `jax.vmap` and
`jax.grad`. The local zodi is read from `scene.local_zodi` and the disk from the
scene, exactly as in the images. See
[aperture rates and exposure time](docs/explanation/exposure_time.md) and
[how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).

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
    (Band(500.0, 600.0),),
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

For disks, load the disk and give the coronagraph a scene renderer with
`coronagraph.with_scene_operator()`. The reader requests disk photon radiance on the detector sky grid and passes
its per-pixel flux through the coronagraph's field-dependent PSFs.

Rows increase along detector +y and columns along detector +x. Pixel `(j,i)`
is centred at `(x,y)=(i,j)`, including even grids. `roll_deg` is the position
angle of detector +y, north through east. At zero, east is left and north is
up; at 90 degrees, north is right. A roll changes this orientation for both
planets and disks. The roll of an observation is `data.exposure.pointing.roll_deg`;
the image grid does not carry it.

Speckle fields are supplied through `Instrument.speckle`. Their positive excess joins `star_leakage`; their existing
physics is retained. A speckle field is hardware with its own epoch, so the
reader states the exposure time on `speckle.epoch` and calls
`realize(wavelength_nm=..., elapsed_s=speckle.elapsed_s(time_d))`. Under x32 a
float32 time that must be shifted to the field's epoch, or a field with a
nonzero `epoch_d`, is refused, because the offset is already lost; enable x64,
build the exposure on the field's epoch, or anchor the field at zero. The speckle pattern remains fixed in detector coordinates as pointing
rolls.

Select record fields for per-source access. See
[rate and observation contracts](docs/explanation/rate_vs_readout.md) and
[JAX and memory](docs/explanation/performance.md) for details.

Upgrading from 7.x is covered in
[Moving from 7.x](https://coronagraphoto.readthedocs.io/en/latest/index.html#moving-from-7-x).
