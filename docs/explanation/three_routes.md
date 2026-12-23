---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# One rate, three routes

A planet, a star and a local zodi sit in front of a coronagraph. How many
electrons per second land in a circular aperture of radius 0.7 lambda/D
centred on the planet? coronagraphoto answers that question three ways, and
this page runs all three on one small synthetic instrument to show that they
agree and where, by design, they do not.

The three terms are the planet, the star's leakage and the local zodi. Two of the routes should agree
to rounding on the uniform terms and differ by a small interpolation error on the planet, and the third
reads less of the coronagraph. The printed numbers below say how much.

## The three routes

- The **image route**, `expected`, renders the electron image of each source
  on the detector. The aperture rate is the sum of the pixel values times the
  aperture's pixel weights.
- The **aperture route**, `aperture_record` and `aperture_rates`, renders the
  star and the sky once, sums them in the aperture at every half-pixel
  position, and reads the table at the planet's position.
- The **scalar route**, [`jaxedith.rates`](https://jaxedith.readthedocs.io/en/latest/autoapi/jaxedith/index.html#jaxedith.rates) on `coro.curves(rule)`, reads
  radial curves of the coronagraph. It never renders an image.

All three end in `Detector.electrons`, which applies the quantum efficiency
and the survival fraction once.

## The small world

The coronagraph is a synthetic Gaussian response: a flat stellar leakage of
1e-9 per pixel and a planet throughput of 0.3 that falls off as a Gaussian of
width 0.7 lambda/D. It is written through the public yippy writer, so the page
needs no data download. The planet has a contrast of 1e-9 and sits at 2.0
lambda/D and position angle 250 degrees, with a uniform local zodi, two 50 nm
bands and a 15 degree roll.

```{code-cell} ipython3
import tempfile
from pathlib import Path

import equinox as eqx
import eyepiece as ep
import hwostyle
import jax.numpy as jnp
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import yippy
from hwoutils.constants import Mearth2kg, Msun2kg
from hwoutils.epoch import Epoch
from optixstuff import (
    ConstantThroughput,
    Detector,
    Instrument,
    Observatory,
    SimplePupil,
    Telescope,
)
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, Image, Measure, PixelGrid, SkyOrientation
from optixstuff.spectral import Band
from skyscapes import PrecomputedZodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

import coronagraphoto as cp
import jaxedith

hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]

# The synthetic response: planet tables on a one lambda/D lattice of offsets.
step, sigma, reach = 0.5, 0.7, 8
n = round(2 * reach / step)
yy, xx = np.indices((n, n))
xx, yy = (xx - (n - 1) / 2) * step, (yy - (n - 1) / 2) * step
offsets = np.array([(x, y) for x in range(reach + 1) for y in range(reach + 1)], float)
psfs = np.array(
    [
        0.3
        * step**2
        / (2 * np.pi * sigma**2)
        * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma**2))
        for x, y in offsets
    ]
)
grid = PixelGrid.focal(n, step, Frame(550.0, 6.0, "circumscribed"))
headers = yip_header(
    grid,
    inscribed_diameter_m=4.7,
    obscured=0.2,
    low_nm=550.0,
    high_nm=550.0,
    n_wavelengths=1,
    n_pointings=3,
)
yip_dir = Path(tempfile.mkdtemp()) / "yip"
write_synthetic_yip(
    yip_dir,
    grid=grid,
    offsets_xy_lod=offsets,
    psfs=psfs,
    stellar=(np.array([0.0, 0.1, 0.2]), np.full((3, n, n), 1e-9 * step**2)),
    sky=np.full((n, n), 0.3),
    headers=headers,
)

# The instrument: a 40 m^2 collecting area and a 48 by 48 detector at 0.2 lambda/D.
rule = Circular(0.7)
coro = yippy.open_yip(str(yip_dir)).prepare(rules=(rule,)).with_scene_operator()
lod = float(coro.frame.lod_to_arcsec(550.0))
detector = Detector(
    shape=(48, 48),
    pixel_scale_arcsec=0.2 * lod,
    qe_curve=(jnp.array([500.0, 600.0]), jnp.array([0.9, 0.7])),
    survival_fraction=0.9,
)
observatory = Observatory(
    Telescope(SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=40.0)),
    (
        Instrument(
            "imager",
            attenuating_elements=(ConstantThroughput(0.4),),
            coronagraph=coro,
            detector=detector,
        ),
    ),
)

# The scene: a flat star, one planet at 2.0 lambda/D and 250 degrees, a uniform zodi.
contrast, separation_lod, pa_deg, roll_deg = 1e-9, 2.0, 250.0, 15.0
wave = jnp.array([500.0, 600.0])
planet = Planet(
    jnp.ones(1),
    GridPhysicalModel(
        wave, jnp.array([0.0, 90.0, 180.0]), jnp.full((1, 2, 3), contrast), held="linear"
    ),
)
scene = Scene.from_classical(
    FlatStar(flux_phot_per_nm_m2=1e6),
    (planet,),
    star_mass_Msun=1.0,
    planet_mass_Msun=Mearth2kg / Msun2kg,
    dist_pc=10.0,
    epoch=Epoch(2451545.0),
    ra_deg=100.0,
    dec_deg=-20.0,
    a_AU=jnp.atleast_1d(separation_lod * lod) * 10,
    e=jnp.zeros(1),
    W_rad=jnp.deg2rad(jnp.asarray(pa_deg)),
    i_rad=jnp.zeros(1),
    w_rad=jnp.zeros(1),
    M0_rad=jnp.zeros(1),
)
scene = eqx.tree_at(
    lambda s: s.local_zodi,
    scene,
    PrecomputedZodi(wave, jnp.full(2, 1e12), held="linear"),
    is_leaf=lambda x: x is None,
)
bands = (Band(500.0, 550.0), Band(550.0, 600.0))
exposure = cp.build_exposure(
    bands, epoch=scene.epoch, instrument="imager", time_d=0.0, roll_deg=roll_deg
)
sampling = cp.build_sampling(observatory, exposure, scene=scene)
quad = sampling.quadrature
```

## Running the three routes

The image route needs one call. The aperture route builds a response (the
aperture summed at every half-pixel position, once per instrument), then a
record for the scene, then reads the planet's position. The scalar route needs
only the curves of the coronagraph.

```{code-cell} ipython3
terms = ("planet", "star_leakage", "local_zodi")
a = np.deg2rad(pa_deg)
east, north = separation_lod * lod * np.sin(a), separation_lod * lod * np.cos(a)

# Image route: electron images summed with the aperture's pixel weights.
images = cp.expected(scene, observatory, exposure, sampling=sampling)
x, y = SkyOrientation(roll_deg).sky_to_detector(east, north)
ny, nx = detector.shape


def pixel_weights(band):
    frame = coro.at_wavelength(band.center_nm).source_grid.frame
    band_lod = float(frame.lod_to_arcsec(band.center_nm))
    ones = Image(
        jnp.ones((ny, nx)),
        detector.grid.to_lod(band.center_nm, frame),
        (),
        Measure.integral(),
        "stellar_flux_fraction",
    )
    return rule.weights(ones, (float(x) / band_lod, float(y) / band_lod))


weights = jnp.stack([pixel_weights(band) for band in bands]).astype(images.planet.dtype)
image = {t: np.asarray(jnp.sum(getattr(images, t) * weights, (-2, -1))) for t in terms}

# Aperture route: a response for the instrument, a record for the scene, one read.
response = cp.aperture_response(
    observatory.select("imager"),
    quad,
    rule=rule,
    n_separations=6,
    n_angles=16,
    max_separation_arcsec=3.5 * lod,
)
record = cp.aperture_record(scene, observatory, exposure, response, sampling=sampling)
position = record.prepare_position(east, north)
aperture = detector.electrons(
    cp.aperture_rates(record, position, contrast=contrast, time_d=0.0)
)

# Scalar route: radial curves of the coronagraph, no image.
scalar = detector.electrons(
    jaxedith.rates(
        scene.sources(quad, sampling.resolution, 0.0),
        coro.curves(rule),
        scene,
        observatory.select("imager"),
        quad,
        position.east_arcsec,
        position.north_arcsec,
        contrast=contrast,
    )
)
```

## How well they agree

```{code-cell} ipython3
for t in terms:
    ap, sc = np.asarray(getattr(aperture, t)), np.asarray(getattr(scalar, t))
    print(f"{t:13s} aperture / image - 1 = {ap / image[t] - 1}")
    print(f"{'':13s} scalar / aperture - 1 = {sc / ap - 1}")
    assert np.abs(ap / image[t] - 1).max() < (3e-3 if t == "planet" else 1e-5)
    assert np.abs(sc / ap - 1).max() < (2e-2 if t != "local_zodi" else 1e-5)
```

The figure shows the same differences on a logarithmic axis, one marker per band. The short vertical line on each
row is the tolerance the cell above asserts, and a marker at the left edge, $10^{-9}$, is a difference of zero to rounding.

```{code-cell} ipython3
fig, ax = plt.subplots(figsize=(5.6, 3.0), layout="constrained")
tolerance = {"aperture": {"planet": 3e-3, "star_leakage": 1e-5, "local_zodi": 1e-5},
             "scalar": {"planet": 2e-2, "star_leakage": 2e-2, "local_zodi": 1e-5}}
rows = []
for t in terms:
    ap, sc = np.asarray(getattr(aperture, t)), np.asarray(getattr(scalar, t))
    rows.append((t.replace("_", " "), "aperture / image", np.abs(ap / image[t] - 1), tolerance["aperture"][t]))
    rows.append((t.replace("_", " "), "scalar / aperture", np.abs(sc / ap - 1), tolerance["scalar"][t]))
for row, (term, pair, diffs, tol) in enumerate(rows):
    first = pair.startswith("aperture")
    ax.plot(np.maximum(diffs, 1e-9), np.full(diffs.shape, row), "o" if first else "s", color="0.15" if first else "0.55")
    ax.plot([tol, tol], [row - 0.3, row + 0.3], color="k", lw=1.5)
ax.plot([], [], "o", color="0.15", label="aperture / image")
ax.plot([], [], "s", color="0.55", label="scalar / aperture")
ax.plot([], [], "k-", lw=1.5, label="asserted tolerance")
ax.set_yticks(range(len(rows)), [f"{term}" for term, *_ in rows], fontsize=8)
ax.invert_yaxis()
ax.set_xscale("log")
ax.set_xlim(1e-9, 1e-1)
ax.set_xlabel("Absolute relative difference")
ax.legend(frameon=False, fontsize=7, loc="upper left")
plt.show()
```

The uniform terms agree to rounding where the routes share a table: the star's
leakage is the same flat map in the image and aperture routes, and the local
zodi is a flat sky in all three. The planet is different. The image route
renders the planet on the pixel grid and the aperture route interpolates a
table between half-pixel positions, so they differ by the interpolation error
of the table, the small planet entries of the first row above. The scalar route reads one
radial cut of the curves at the band centre, so it differs by a fraction of a percent for
the star's leakage and by close to a percent for the planet.

## Where the routes differ by design

Three limits are documented, and none of them is an error.

**One azimuth.** The curves carry no azimuthal structure. For a two-dimensional product, such as the one
here, `coro.curves(rule)` uses the default rule `aperture_ring_mean`, which averages the leakage over position angle
at each separation; a single cut along the +x axis of the coronagraph frame is available only by asking for
`leakage_rule="aperture_mean"`, and is the default only for a one-dimensional product. Either way the scalar route
cannot follow a coronagraph whose leakage depends on position angle. The
aperture and image routes read the planet's own position. The curves are also
read at the band-centre lambda/D for every wavelength node of the band.

**The variance.** The curves describe the ideal aperture, so their variance
equals their mean. On detector pixels the sum of squared weights is smaller
than the sum of weights, by about 0.4 divided by the aperture radius in
pixels. The aperture route carries that, so its variance is lower than the
scalar route's, and the scalar S/N is lower than the aperture S/N by half that
or less. Use `aperture_rates` when the pixel scale matters.

The aperture's pixel weights are drawn below on the planet's image in the first band, with the circle of radius
0.7 lambda/D that they approximate. Pixels on the edge carry a weight between 0 and 1, and the sum of the squared
weights is smaller than the sum of the weights by exactly those edge pixels.

```{code-cell} ipython3
half = 48 * 0.2 * lod / 2
band_lod = float(coro.at_wavelength(bands[0].center_nm).source_grid.frame.lod_to_arcsec(bands[0].center_nm))
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.1), layout="constrained")
axes[0].imshow(np.asarray(images.planet)[0], extent=(-half, half, -half, half), cmap=hwostyle.colormaps.Colormaps("light").readouts, origin="lower")
axes[1].imshow(np.asarray(weights)[0], extent=(-half, half, -half, half), cmap="gray_r", vmin=0.0, vmax=1.0, origin="lower")
axes[0].set_title("Planet, electrons/s")
axes[1].set_title("Aperture weights $w$")
for ax in axes:
    ax.add_patch(plt.Circle((float(x), float(y)), 0.7 * band_lod, fill=False, color="0.2", lw=1.4))
    ax.set_xlim(float(x) - 3.2 * lod, float(x) + 3.2 * lod)
    ax.set_ylim(float(y) - 3.2 * lod, float(y) + 3.2 * lod)
    ax.set_xlabel("Detector x offset [arcsec]")
axes[0].set_ylabel("Detector y offset [arcsec]")
plt.show()
```

```{code-cell} ipython3
radius_pixels = 0.7 / 0.2
predicted = np.asarray((weights**2).sum((-2, -1)) / weights.sum((-2, -1)))
ratio = np.asarray(aperture.variance.local_zodi / scalar.variance.local_zodi)
print("aperture / scalar variance :", ratio)
print("sum(w^2) / sum(w)          :", predicted)
print("0.4 / radius in pixels     :", 0.4 / radius_pixels)
assert np.all(ratio < 1.0)
assert np.allclose(ratio, predicted, atol=2e-2)
```

**Signed images.** The component images from `expected` and `photon_rates`
are signed. A band-limited source image has lobes below zero at the level of
its reconstruction, and the detector floors the total. Do not expect a component image to be
nonnegative pixel by pixel.
