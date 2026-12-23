---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# JAX: compile once, map and differentiate

Everything here is written in [JAX](https://docs.jax.dev). That brings three things: a
calculation is compiled once and then runs fast, it can be mapped over many cases, and it
has derivatives. This page shows each on the system of the
[first tutorial](../tutorials/first_image.md), and says what makes a program compile again.

```{code-cell} ipython3
import time
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from example_system import color, look, observatory, scene, sky
from hwoutils.constants import d2s
from optixstuff import Pointing

from coronagraphoto import COMPONENTS, collect, expected, prepare
```

## Two steps: look up, then calculate

An exposure names things: a target, an instrument, settings. Names are for people.
{func}`~coronagraphoto.prepare` looks them up and returns only numbers, and
{func}`~coronagraphoto.collect` calculates with these. `expected` does both. The names are
gone before the compiler sees anything, so another target or date is the same program with
other numbers:

```{code-cell} ipython3
def seconds(exposure):
    """How long an image takes."""
    start = time.perf_counter()
    jax.block_until_ready(expected(sky, observatory, exposure)[0].data)
    return time.perf_counter() - start


for name, exposure in {
    "the first image": look,
    "another day": replace(look, start_s=100 * d2s),
    "another roll": replace(look, pointing=Pointing(77.0)),
}.items():
    print(f"{name:16s} {seconds(exposure):6.2f} s")
```

The first call holds the time of the compiler.

**What compiles again:** anything that changes the shape or the kind of the parts. Another
band, number of pixels, number of planets, coronagraph, or a detector that counts. A survey
gives all its stars the same number of planet slots, and marks the empty ones with `valid`.

## Many exposures

A prepared exposure is a tree of arrays, so `jax.vmap` and `jax.lax.map` work on a function
of its numbers. `vmap` does all cases side by side and needs the memory for all of them.
`lax.map` does one after the other, or a few at a time with `batch_size`:

```{code-cell} ipython3
@jax.jit
def light_of_planet(day):
    """Electrons from the planet on one day."""
    ready = prepare(sky, observatory, replace(look, start_s=day * d2s))
    return collect(ready).charge.data[COMPONENTS.index("planets")].sum()


days = jnp.linspace(0.0, 365.25, 25)
electrons = jax.lax.map(light_of_planet, days)

fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
ax.plot(days, electrons, "o-", ms=3, color=color["planet"])
ax.set_xlabel("Day of the year")
ax.set_ylabel("Electrons from the planet")
plt.show()
```

`simulate` and `law` take a list of exposures and do the mapping themselves.

## Derivatives

Every number of the sky, the telescope, the instrument, the detector and the exposure can
be varied, and the image has a derivative in it. `eqx.tree_at` puts a new value into a copy
of a record. How does the planet's light change with the size of its orbit, and is the
derivative that of differences?

```{code-cell} ipython3
@jax.jit
def light_with(axis_AU):
    """Electrons from the planet, for another size of its orbit."""
    moved = eqx.tree_at(lambda s: s.dynamics.orbits.a_AU, scene, axis_AU[None])
    ready = prepare({"Sun twin": moved}, observatory, look)
    return collect(ready).charge.data[COMPONENTS.index("planets")].sum()


axis, step = jnp.asarray(1.0), 1e-4
print(f"jax.grad:    {float(jax.grad(light_with)(axis)):.3f} electrons per AU")
print(f"differences: {float((light_with(axis + step) - light_with(axis - step)) / (2 * step)):.3f}")
```

A wider orbit gives the planet fewer photons, by the inverse square of its size, but it
brings the planet farther from the mask. The number is the sum of both.

## Memory

The wavelengths of a band are drawn one after the other and added up, so an image needs the
same memory for any number of them. A derivative in reverse mode (`jax.grad`) draws each
wavelength again on the way back and does not store them, so it does not grow either. What
does take memory is `vmap` over many images, and
{func}`~coronagraphoto.reduce_to_apertures`, whose `batch_size` says how many places it
works out at a time.

## 64 bits

Starlight and a planet differ by a factor of $10^{10}$, and dates need microseconds within
decades. So the records take numbers of 64 bits and refuse others. Switch them on before
anything else:

```python notest
import jax

jax.config.update("jax_enable_x64", True)
```

Only the propagation of light through a live coronagraph may run in 32 bits, and its result
comes back in 64.
