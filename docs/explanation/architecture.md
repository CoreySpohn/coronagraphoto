---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Architecture

Take the planet's electron rate from the [count rates tutorial](../tutorials/count_rates_and_exposure_time).
It needed a star's flux and a planet's contrast, which a scene holds, a collecting area and a
throughput, which a telescope holds, the coronagraph's throughput at the planet's separation,
and the detector's quantum efficiency. Five different objects, from three libraries, each built
and printed on its own. coronagraphoto is the part that reads all of them and multiplies the factors
together in every pixel. It owns none of the physics, which is why it is small, and why a change to a
coronagraph or a scene needs no change here.

## Who owns what

An observation is described by five objects, each with one owner.

- The `Observatory` (optixstuff) holds one `Telescope`, the pupil and the throughput every
  configuration shares, and the named `Instrument` configurations behind it, each with its
  coronagraph, detector and optional speckle field and warm emission.
- The `Exposure` (optixstuff) is the commanded event: the bands, the epoch and the start time
  `time_d` counted from it, the instrument name, the pointing and the frame plan. It holds no
  scene and no wavelength rule.
- The `SpectralSampling` (optixstuff, built by `build_sampling`) holds the wavelength nodes and
  the operators that reduce the scene's tabulated spectra onto them. A node is one wavelength at
  which the sources are evaluated, and its weight is the width of band it stands for.
- The `Scene` (skyscapes) holds the sky.
- The `ExposureData` (optixstuff) that `observe` returns holds the electrons, the exposure and the
  build stamps.

| Quantity or operation | Owner |
|---|---|
| Star and planet photon flux densities; disk photon radiance | skyscapes |
| Local-zodi photon radiance, evaluated for the scene's sky frame and time | skyscapes |
| Orbits and sky offsets | orbix, via skyscapes.Scene |
| Bands, quadrature, frames, grids and resampling | optixstuff |
| Aperture rules and YIP PSFs | yippy |
| Observatory, telescope, collecting area, optical throughput, coronagraph, detector, commanded exposure, sampling and frame plan | optixstuff |
| Per-pixel assembly and node streaming | coronagraphoto |
| Aperture tables | coronagraphoto |
| S/N and exposure time from rates | optixstuff |

## What happens at one wavelength node

The symbols are those of [jaxedith](https://jaxedith.readthedocs.io/en/latest/explanation/conventions.html):
$A$ is the collecting area and $T$ the throughput of the optics, without the detector; $F$ and $P$ are
the star's and planet's photon flux densities; $L_\mathrm{zodi}$ and $L_\mathrm{disk}$ are the zodi and
disk photon radiances; $\Omega_\mathrm{pix}$ is the solid angle of one pixel (in jaxedith, $\Omega$ is the solid angle of the whole aperture). One node is, for each source:

- `planet`: $A\,T\,P \times$ the fraction of the planet's light that the coronagraph delivers to
  each pixel (its point-spread function at the planet's position), summed over the scene's planets.
- `star_leakage`: $A\,T\,F \times$ the fraction of the star's light that leaks into each pixel,
  plus the positive time-dependent speckle excess of an instrument that has a speckle field.
- `local_zodi`: $A\,T\,L_\mathrm{zodi}\,\Omega_\mathrm{pix} \times$ the coronagraph's response to a uniform sky in
  each pixel.
- `exozodi`: $A\,T \times$ the disk's radiance times $\Omega_\mathrm{pix}$, passed through the coronagraph's
  field-dependent response.

Each of these is a photon rate per nanometre. {func}`coronagraphoto.photon_rates` keeps them
node by node, and {func}`coronagraphoto.expected` passes each node through
`Detector.electrons` (the quantum efficiency and the survival fraction) and adds the nodes with their
weights, holding one node's images at a time. {func}`coronagraphoto.observe` calls `Detector.draw`
after all electron terms have been accumulated.

The system of the [first tutorial](../tutorials/first_image) is rebuilt in the folded cell, so the page can
run the accumulation it describes.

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

The left panel below is what each of the twelve nodes adds: the planet's photon rate at the node, summed over the
image, times the node's weight and the detector's quantum efficiency. The weights are why the middle nodes add
more than the outer ones. The right panel is the running total of those increments, which is what `expected` carries
in its scan. The last value is the planet's total from
`expected`.

```{code-cell} ipython3
photons = cp.photon_rates(scene, observatory, exposure, sampling=sampling)
nodes_nm = np.asarray(sampling.quadrature.nodes_nm)[0]
weights_nm = np.asarray(sampling.quadrature.weights_nm)[0]
per_node_photons = np.asarray(photons.planet)[0].sum(axis=(1, 2))
qe_nodes = np.array([float(detector.quantum_efficiency(w)) for w in nodes_nm])
running = np.cumsum(per_node_photons * weights_nm * qe_nodes * float(detector.survival_fraction))
expected_total = float(np.asarray(cp.expected(scene, observatory, exposure, sampling=sampling).planet).sum())
print(f"running total after the last node: {running[-1]:.5f} electrons/s")
print(f"expected, planet field:            {expected_total:.5f} electrons/s")

increments = per_node_photons * weights_nm * qe_nodes * float(detector.survival_fraction)
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
axes[0].bar(np.arange(1, 13), increments * 1e3, color=color["planet"])
axes[0].set_xticks(range(1, 13))
axes[0].set_xlabel("Node")
axes[0].set_ylabel("Electrons/s added by the node [$10^{-3}$]")
axes[1].step(np.arange(1, 13), running, where="mid", color="0.15")
axes[1].plot(np.arange(1, 13), running, "o", color="0.15", ms=3)
axes[1].axhline(expected_total, color=color["planet"], linestyle="--", label="expected")
axes[1].set_xticks(range(1, 13))
axes[1].set_xlabel("Nodes added")
axes[1].set_ylabel("Planet electrons/s, running total")
axes[1].legend(frameon=False, loc="lower right")
plt.show()
```

```mermaid
flowchart LR
    scene[Scene: star, planets, disk and local zodi] --> node[One-node photon images]
    optics[Observatory, Exposure, SpectralSampling and sky grid] --> node
    node --> photons[photon_rates: retain nodes]
    node --> electrons[Detector.electrons per node]
    electrons --> bands[expected: accumulate bands]
    bands --> draw[Detector.draw with FramePlan]
    draw --> image[observe: ExposureData with the electron Image]
```

## From images to aperture tables

The aperture tables are a reduction of the same node images. The background
terms of one render are summed in a photometric aperture at every half-pixel
position, and the planet term is replaced by a throughput curve calibrated
once per instrument. `optixstuff.snr` and `optixstuff.exposure_time` then read
`detector.mean_and_variance`, so the analytic exposure time and a drawn image
share one statistical model. See
[aperture rates and exposure time](exposure_time).

To see the objects built step by step, start with the [first image tutorial](../tutorials/first_image).
The exposure-time calculator that shares these records is [jaxedith](https://jaxedith.readthedocs.io/en/latest/),
and its equations are in
[optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).

## Reference: support, field sources and conventions

Each wavelength uses the source, stellar and uniform-sky grids of its selected
imaging band. A system with a disk requires a scene-capable band, such as a
prepared YIP with `with_scene_operator()`. An unsupported illuminated position
contributes zero to the corresponding planet or disk rate image. The
coronagraph reports it (`SourcePSFs.valid` per planet, `SceneRender.valid` for
the scene); the rate image does not carry that flag, so a caller that must not
miss such light checks it before rendering. Zero-flux planets and dark scene
pixels require no response.

Photon quantities come directly from the scene. Photon `Rates` retains those
four terms, a uniform thermal term from `Instrument.warm_emission` and the
field-source term, zero without field sources or field galaxies. Field
sources and galaxies move by parallax, so they are placed as seen from
`observatory.observer` (an `orbix.observatory.AbstractObserver`, for example
`L2HaloObserver.from_default()`); an observatory without one refuses a scene
that has either, and renders any other scene. A resolved
field galaxy takes the disk's path: its Sersic profile is point-sampled at the
centres of cells four times finer than the scene operator's source cells,
summed to source cells and applied through `render_scene`, and its light adds
to the field-source term, not to the exozodi. Each galaxy's sampled total is then
renormalized to the analytic flux inside the scene footprint, so the total does
not depend on where the centre falls within a source cell (within 1 percent for
effective radii of one source cell or more; the raw sample varies by up to a
factor of seven for an n = 4 galaxy four cells wide). The remaining error is the
core shape at small radius: against sampling sixteen times finer, the image
differs by 0.2 percent of the peak for n = 1 at one source cell and 0.1 percent
for n = 4 at two source cells. A galaxy whose effective radius is below about
half a source cell belongs in the scene's `field_sources` as a point source.
`half_light_radius_arcsec` is the major-axis Sersic effective radius; the
circularized radius is `R_e sqrt(q)`. The radius, index and axis ratio may be
traced, but they are unvalidated as fit parameters, so a fit should bound them
(radius above zero, `q` in (0, 1], `n` of at least 0.5); nothing refuses a
value, because each is a traced quantity.
`expected` sends each
photon record carrying that node's wavelength and integration weight to `detector.electrons`.
`observe` calls `detector.draw` after all electron terms have been accumulated.

The ExoVista loader (`skyscapes.from_exovista`) builds the scene and native
stored-disk geometry and adds an AYO photon background. Arrays use `(y,x)`, pixel centres
use `(x,y)`, and the exposure's `pointing.roll_deg` describes the observation roll, which `data.exposure.pointing.roll_deg` returns with the image.
