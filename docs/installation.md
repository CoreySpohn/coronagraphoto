# Installation

## Basic install

```bash
pip install coronagraphoto
```

This pulls in coronagraphoto and its JAX-CPU dependencies. For most
analysis tasks (sensitivity studies, small-scale simulations) the CPU
build is fine.

## GPU install

GPU acceleration matters when generating mission-scale datasets or
running large vmaps over wavelength / time. JAX with CUDA 12:

```bash
pip install coronagraphoto "jax[cuda12]"
```

On a fresh Linux machine with a CUDA-capable GPU, that single command
gets you running. On a shared system you may need to point JAX at the
right CUDA runtime; see the
[JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html)
for details.

### Google Colab (RTD / Jupyter)

Colab images come with their own (often outdated) JAX. On every Colab
session, install a matched JAX before anything imports it. This needs a runtime with a GPU:

```python notest
%pip install --upgrade --quiet "jax[cuda12]"
```

If JAX was imported already, use **Runtime > Restart session**. Then ask what it runs on:

```python
import jax

print(jax.default_backend())  # 'gpu', or 'cpu' when JAX found none
```

## Working from source

For development:

```bash
git clone https://github.com/CoreySpohn/coronagraphoto
cd coronagraphoto
uv sync
```

## Sibling libraries

coronagraphoto depends on several libraries that hold parts of the
forward model:

| Package | Role |
|---|---|
| `skyscapes` | Stars, planets, dust, and the light that arrives from them |
| `optixstuff` | The records of light, bands, pixels and wavefronts, and the contract of an optic |
| `chargedup` | Detectors: how pixels gather light and how they are read |
| `orbix` | Orbits, and where the telescope is |
| `priorities` | How a wavefront drifts, and probabilities |
| `hwoutils` | Shared constants, unit conversions and JAX configuration |

`pip install coronagraphoto` installs all of these. The quick start and the tests read
Yield Input Packages through `yippy`, which is a separate install
(`pip install yippy`) and is not a runtime dependency.

To run the tutorials and how-to pages, install the packages they import beyond the runtime
dependencies:

```bash
pip install coronagraphoto yippy eyepiece hwostyle jaxedith matplotlib \
    "coronachrome[viz]" physicaloptix photomancy
```

`yippy` supplies the public coronagraph (`fetch_yip("eac1_aavc_2d")`), `eyepiece` and `hwostyle` the
figures, and `jaxedith` the published route of the three-routes page. The spectrum tutorial uses coronachrome, the mask design uses physicaloptix, and the starlight fit uses photomancy. Pages that import `example_system` or `made_up_run` need the checkout's `docs` directory on `PYTHONPATH`. Run the spectrum tutorial in `docs/tutorials` for its stored planet spectrum.

## Verifying the install

```python
from importlib.metadata import version

print(version("coronagraphoto"))
```
