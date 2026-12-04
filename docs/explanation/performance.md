---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# JAX and memory

How much memory does an image take? Count the arrays. In the [first tutorial](../tutorials/first_image) the
detector is 64 by 64 pixels and the band has 12 wavelength nodes. `photon_rates` keeps one image per
source term at every node, and `expected` keeps one node's images at a time:

```{code-cell} ipython3
import numpy as np

bands, nodes, ny, nx, terms, bytes_per_value = 1, 12, 64, 64, 6, 8
retained = terms * bands * nodes * ny * nx * bytes_per_value / 2**20
streamed = terms * bands * ny * nx * bytes_per_value / 2**20
print(f"photon_rates holds {retained:.2f} MiB, expected holds {streamed:.2f} MiB per node and band")

bands, nodes, ny, nx = 1, 100, 1024, 1024
print(f"a 1024 by 1024 image with 100 nodes: {terms * bands * nodes * ny * nx * bytes_per_value / 2**30:.1f} GiB retained")
```

Both are small for the tutorial and unaffordable for a large image with many nodes, which is why
`expected` and `observe` stream. The figure draws the same count for three image sizes: the retained
memory grows with the number of nodes, and the streamed memory does not. The marker is the case of the tutorial.

```{code-cell} ipython3
import eyepiece as ep
import hwostyle
import matplotlib
import matplotlib.pyplot as plt

hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]

node_counts = np.array([1, 3, 10, 30, 100, 300])
fig, ax = plt.subplots(figsize=(4.8, 3.2), layout="constrained")
for size, shade in ((64, "0.65"), (256, "0.4"), (1024, "0.1")):
    per_image = terms * size * size * bytes_per_value / 2**30
    ax.loglog(node_counts, per_image * node_counts, color=shade, label=f"{size} by {size}, retained")
    ax.loglog(node_counts, np.full(node_counts.shape, per_image), color=shade, linestyle="--", label=f"{size} by {size}, streamed")
tutorial = terms * 64 * 64 * bytes_per_value / 2**30
ax.plot([12], [tutorial * 12], "o", color=ep.style.SourceStyles(["planet"])["planet"]["color"], ms=8, label="tutorial: 64 by 64, 12 nodes")
ax.set_xlabel("Wavelength nodes")
ax.set_ylabel("Memory for the source terms [GiB]")
ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
plt.show()
```

The rest of this page says how.

`photon_rates` retains a `(W, Q, ny, nx)` image per source term. `expected` returns band-integrated output
from a `lax.scan` that carries only `(W, ny, nx)` electron arrays, renders one node, applies the
detector's quantum efficiency and survival fraction with a one-node `Quadrature`, and discards that
node's images. `observe` uses this streaming path. Reverse-mode differentiation can retain scan residuals.

## One program for any nodes and any roll

The wavelength nodes and weights of the `SpectralSampling`, and the start time
and the roll of the `Exposure`, are traced array leaves; the exposure's epoch, instrument
name and bands are static. The detector shape, grid axes, frame and
coronagraph band selection are static. Every node is rendered by one
`lax.scan` (or `lax.map` for `photon_rates`) whose body builds the resampling
operators at the observing band centre for a band-averaged product and at
the node wavelength for a single-wavelength response. The program does not grow
with the node count and compiles once. A different node value, weight or roll
reuses it; a different node count, band count, detector shape or
observatory structure is a new array shape or static configuration and compiles
once more. There is no reader cache to size or clear: JAX's own
compilation cache holds the programs.

For band-averaged children, `MultiBandCoronagraph` selects a model covering
both edges of each observing band. For single-wavelength children it selects
from the traced node wavelength, with a branch per model that the concrete
nodes fall in. Traced nodes include every model.

Time, sky-background coordinates, array-valued scene fluxes, detector
quantum-efficiency and noise parameters, PRNG keys, the roll and the quadrature are runtime
inputs, and `jax.grad` differentiates through all of them. Use arrays for
numerical scene parameters that you intend to vary; Equinox treats Python
scalar leaves as static. The roll of an observation is
`data.exposure.pointing.roll_deg`, a traced leaf under JIT.

The readers also compose with a caller's own JIT, vmap and grad. While tracing
they stage directly into that program. Pass the exposure, scene and observatory as
arguments, or close over them:

```python notest
# scene, observatory, bands, plan and key come from the caller.
from dataclasses import replace

import equinox as eqx
from coronagraphoto import build_exposure, build_sampling, observe
from optixstuff import Pointing

exposure = build_exposure(
    bands, epoch=scene.epoch, instrument="imager", time_d=0.0, plan=plan
)
sampling = build_sampling(observatory, exposure, scene=scene)


@eqx.filter_jit
def predict(scene, observatory, key, time_d, roll_deg):
    at = replace(exposure, time_d=time_d, pointing=Pointing(roll_deg))
    return observe(key, scene, observatory, at, sampling=sampling).image


image = predict(scene, observatory, key, time_d, 30.0)
image.data.block_until_ready()
```

`vmap` adds a frame axis to interpolation and FFT workspaces. Its memory per
frame is implementation-dependent, not an inherent requirement of rendering
an observation. Prefer `lax.map` when frames would exhaust memory:

```python notest
# predict, scene, observatory, keys and times_d come from the example above.
import jax

images = jax.lax.map(
    lambda kt: predict(scene, observatory, kt[0], kt[1], 30.0).data,
    (keys, times_d),
)
images.block_until_ready()
```

This retains the output stack while reusing one frame's workspace. Compilation
and table loading also consume memory beyond the executable's temporary
buffers. Scene contrast parameters and time support gradients through the
deterministic readers. Use float64 for faint-contrast calculations and enable
it before constructing the scene or tables.

## Reference: workspaces and caches

In a render with many planets, the largest workspaces are padded PSF FFTs over the
four nearest offsets for every planet. For eight planets and 256-square
PSFs, two complex128 buffers of shape `(8, 4, 1024, 513)` occupy about
256.5 MiB each. The complete offset table is not FFT-shifted for each query.
Streaming individual planets can change floating-point rounding, so the
reader retains batched planet interpolation. Dense resampling matrices and
node image accumulators are much smaller than those FFT workspaces.

Executables, staging graphs, constants and allocator pools contribute to
resident memory in addition to the buffers reported by `memory_analysis()`.
A JIT function can hold more than one executable when device, sharding or JAX
compilation context changes. To release compiled programs between independent
experiments, call
[`jax.clear_caches()`](https://docs.jax.dev/en/latest/_autosummary/jax.clear_caches.html)
and release any explicitly retained compiled objects too. Cache release does
not promise an immediate drop in RSS: live outputs and allocator pools can
remain resident. It never changes numerical results.
