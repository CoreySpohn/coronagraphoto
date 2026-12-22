---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Photon rates, electron rates and observations

The [first tutorial](../tutorials/first_image) gets three different answers for one planet and one
exposure. Before the detector, the planet is a number of photons per second per nanometre at each
wavelength node. After the detector's quantum efficiency and survival fraction, and after integrating the band,
it is a number of electrons per second in each pixel. After a frame plan and the detector's noise,
it is a random draw of electrons. Each answer has its own reader, and they differ in what they keep
and what they discard.

| Reader | Returns | Units | Keeps |
|---|---|---|---|
| `photon_rates(scene, observatory, exposure, *, sampling)` | photon `Rates`, each field `(W, Q, ny, nx)` | photons/s/nm/pixel | every wavelength node |
| `expected(scene, observatory, exposure, *, sampling)` | electron `Rates`, each field `(W, ny, nx)` | electrons/s/pixel | the band-integrated mean |
| `observe(key, scene, observatory, exposure, *, sampling)` | `optixstuff.ExposureData` | electrons/pixel | one noisy draw over the frame plan |

Here `W` is the number of bands, `Q` the number of wavelength nodes and `(ny, nx)` the detector
shape. For a small image, `expected` equals
`observatory.select(name).detector.electrons(photon_rates(...))`; its streaming form never holds the
node axis, which is why it is the one to use for large images ([JAX and memory](performance)).

Use `photon_rates` when the node-by-node spectrum of a source is the point. Use `expected` for the
mean, for gradients and for likelihoods. Use `observe` for what the noise does: discrete noisy draws are not
differentiable physical forward models. Reusing a key reproduces the image.

The three answers for the tutorial system, rebuilt in the folded cell, are drawn side by side below.
The left panel is the planet's photon rate at each wavelength node (summed over the image), the
middle one the band-integrated electron rate per pixel of all sources, and the right one one noisy draw of the frame plan.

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

```{code-cell} ipython3
photons = cp.photon_rates(scene, observatory, exposure, sampling=sampling)
mean = cp.expected(scene, observatory, exposure, sampling=sampling)
draw = cp.observe(jax.random.PRNGKey(0), scene, observatory, exposure, sampling=sampling)
nodes_nm = np.asarray(sampling.quadrature.nodes_nm)[0]
half = 64 * 0.01 / 2
fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.1), layout="constrained")
per_node = np.asarray(photons.planet)[0].sum(axis=(1, 2))
axes[0].plot(nodes_nm, per_node, "o-", color=color["planet"], ms=3)
axes[0].set_ylim(0.99 * per_node.min(), 1.01 * per_node.max())
axes[0].set_xlabel("Wavelength of the node [nm]")
axes[0].set_ylabel("Planet photons/s/nm, whole image")
axes[0].set_title("photon_rates")
ep.plot.imshow_log(np.asarray(mean.total())[0], ax=axes[1], extent=(half, -half, -half, half), floor=1e-5, cmap=cmap, colorbar="figure", cbar_label="e$^-$/s/pixel, all sources")
axes[1].set_title("expected")
ep.plot.imshow_log(np.asarray(draw.image.data)[0], ax=axes[2], extent=(half, -half, -half, half), floor=0.1, cmap=cmap, colorbar="figure", cbar_label="e$^-$ per pixel, all sources")
axes[2].set_title("observe")
for ax in axes[1:]:
    ax.set_xlabel("East offset [arcsec]")
axes[1].set_ylabel("North offset [arcsec]")
plt.show()
```

The middle and right panels hold every source, so the right panel is the middle one with shot noise on it. The
left panel's vertical axis is zoomed to the few percent the planet's rate changes across the band; it is the only one of
the three that keeps the wavelength axis.

## Building the inputs

`build_exposure(bands, *, epoch, instrument, time_d, roll_deg=0.0, offset_mas=None, plan=None)` builds the
`Exposure`: the bands, the day zero `epoch` of `time_d`, the instrument configuration name, the start of
collection `time_d` in days from `epoch`, the pointing and the optional frame plan. `observe` requires
the plan. The exposure holds no scene and no wavelength rule.

`build_sampling(observatory, exposure, *, scene=None, order=4, field_lod=None, allow_wide_bands=False)`
builds the `SpectralSampling`: the wavelength nodes with their weights, and the `Resolution` that
reduces each tabulated spectrum of the scene to the nodes. The star, planet and local-zodi values are
not stored in it. The readers ask `scene.sources` for them at each node, given the scene's sky frame
and the exposure time stated on the scene's epoch. A band-averaged coronagraph product already
includes chromatic blur, so the build refuses a band much wider than the product (the
[first tutorial](../tutorials/first_image) uses a 525 to 575 nm band for a 10 percent product).

## What an observation returns

`observe` calls `detector.draw` on the electron rates and returns an `optixstuff.ExposureData` whose
`image` is `Image(data, detector_grid, ("band",), Measure.integral(), "electrons")`. The observation
holds the instantaneous scene at `exposure.time_d` throughout the `FramePlan`. The detector owns source noise,
dark current, clock-induced charge, excess noise and read noise, and calls it once per observation, so those
noise terms are not multiplied by the number of sources.

```python notest
# scene, observatory, exposure (with a plan) and sampling come from the caller.
from coronagraphoto import observe

data = observe(key, scene, observatory, exposure, sampling=sampling)
image = data.image
```

Read the electrons through `data.image.data` and the pointing and frame plan through `data.exposure`.
The roll is `data.exposure.pointing.roll_deg`; the image grid does not carry it, and the mapping from
sky to pixel is on the [image orientation](image_orientation) page. A simulated draw has no variance
(`data.variance` is None) and no flags. A pixel is valid only when the render covers it and the
trial status is admitted. If a lit planet lies outside the source table at any contributing node,
the rates carry `OUT_OF_CALIBRATION_DOMAIN` and the entire draw is NaN and invalid by default. Pass
`unverified="allow"` to draw the sources the table covers, without the light of that planet. The bands of `data.image` are the
commanded bands of the exposure. Use `data.sky_to_pixel(east, north, parity)`, with the detector parity of the instrument (-1 here), to locate a target-relative sky position.

Individual sources are the fields of the record, and `.total()` is their sum. A scene with
`local_zodi=None` has no local zodi. The speckle model is `Instrument.speckle`; construct an instrument
without that field to disable an attached model.

## Reference: sampling, support and precision

`field_lod` is the largest separation, in lambda/D at the band centre, at which the response is read. The
default, None, takes the field the selected instrument declares, its detector half-diagonal; the nodes of a
piece grow with the field. A caller that reads a smaller field passes it and renders fewer nodes. The image
routes render the real nodes of each band only, so a band with fewer nodes than the widest costs no padded
renders.

A single-wavelength coronagraph response scales with the node wavelength. A band-averaged product
already includes chromatic blur: its star, planet, sky and disk response uses the same angular scale at
every node of the observing band, set by that band's centre. Additional nodes sample source spectra,
instrument efficiency and the speckle field. If the observing band is wider than the product, the rendered
image contains only the product's blur. The build refuses fractional widths above 1.25 times the product's
fractional width and gives accepted tiles. Passing `allow_wide_bands=True` accepts the product's blur at one
scale, following the count-rate recipe of Stark and Krist (2019), "Standardized Coronagraph Parameters for
Input into Yield Calculations".

The speckle field is hardware with its own epoch. The render states the exposure time on the field's own epoch
and converts it with the field's `elapsed_s(time_d)`; under x32 a float32 time that must be moved between
epochs, or a field with a nonzero `epoch_d`, is refused, and the ways out are to enable x64, to build the
exposure on the field's epoch, or to anchor the field at zero.

### Spectral and spatial sampling

`build_sampling` builds the quadrature on the host from the selected instrument and the
scene's tabulated sources, which declare their spectral breaks (the instrument includes an
attached speckle field and its telescope). The tables resolve through the sampling's `Resolution`
rather than adding a node per knot, so a rough star adds no nodes. The rule splits each positive-width band at the declared breaks and
applies its Gauss-Legendre order within each interval. The photon record
carries the quadrature, whose nm weights enter once at integration.

Spectral breaks come from the selected instrument, the local zodi and the disk. A disk
has no reduction operator: its radiance is read at the nodes. A disk with a
tabulated spectrum, such as the contrast cube of an ExoVista disk, therefore
declares its wavelength knots as breaks, and each knot interval inside a band
gets its own nodes, so a narrow feature in the disk spectrum is integrated
rather than missed between nodes. This costs one set of nodes per knot
interval; a disk that declares no breaks (an analytic exozodi law) adds none.

`planet_source_support(scene, observatory, exposure, *, sampling)` returns a `(W, K, T)`
boolean: whether each planet at each time lies inside the source domain of the
coronagraph component the renderer selects for each band, read at the band
center. For single-wavelength products a planet's separation in lambda/D
changes across the band, and nodes on opposite sides of a component boundary
read different components. For band averages one child covers the entire
observing band and the planet keeps its band-centre separation.
`field_source_support(scene, observatory, exposure, *, sampling)` returns the same flag,
`(W, F, T)`, for the slots of the scene's field point sources (False for a padded slot). A
field source outside the source domain is rendered as zero light, which is normal for a
star far from the host; the flag says which sources that is.

At each node, native coronagraph products are converted with their `Frame`
and resampled with `optixstuff.grids.resample`, honouring each input Image's
reconstruction declaration. Disk radiance uses linear reconstruction and is
multiplied by pixel solid angle in sr once before extended-scene propagation.
Convolution with the band-limited PSF produces a band-limited image. Speckle
samples and noisy detector draws retain the default reconstruction. Cropping
and discretization must be included in an image's numerical error budget.

### Precision

For an AB magnitude 5 star and a planet at 0.05 arcsec on a 48 × 48 detector
at zero roll (1600 nodes over 500-600 nm), the float32 `expected` image agreed
with float64 to 1.46 × 10⁻⁶ of the float64 image peak at the worst pixel
and the detector-summed planet electron rate agreed to 5.11 × 10⁻⁷ of its
float64 value, so use float64 when you need finer agreement.
