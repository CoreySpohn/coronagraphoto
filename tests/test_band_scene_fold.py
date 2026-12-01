"""Expected images of a band-averaged product with a scene operator.

The problem is a 256 by 256 detector, a 10 percent band, a star, three planets,
local zodi and an exozodi disk, read through a band-averaged product whose
extended sources go through the scene operator. The stored images were made by
the per-node renderer, which applies the operator once per spectral node.

Regenerate one lane's images with
``JAX_ENABLE_X64=<0|1> python tests/test_band_scene_fold.py``.
"""

import sys
import tempfile
import warnings
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    GridPhysicalModel,
    Planet,
    make_path,
    make_system,
    with_instrument,
    with_zodi,
)
from optixstuff import MultiBandCoronagraph
from optixstuff.coronagraph import SceneRender
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from skyscapes import PrecomputedZodi
from skyscapes.disk import AYOExozodi
from yippy import SceneCoronagraph, open_yip
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

import coronagraphoto as cp
from coronagraphoto import simulation

STORED = Path(__file__).parent / "data" / "band_scene_expected.npz"
COMPONENTS = ("planet", "star_leakage", "local_zodi", "exozodi")
BAND = Band(522.5, 577.5)

# Fraction of a component's peak. Basis: the observed maximum difference of the
# folded render from the per-node render was 9.7e-16 (float64) and 4.5e-7
# (float32), round-off of a reordered sum of twelve nodes; the bound is ten
# times that.
TOLERANCE = {"float64": 1e-14, "float32": 5e-6}

# Native table: 128 pixels of 0.25 lambda/D; detector: 256 pixels of 0.125.
_STEP, _N, _REACH, _SIGMA = 0.25, 128, 3, 0.7


def write_band_yip(path, band=BAND):
    """Write a band-averaged Gaussian YIP of one band with 16 off-axis nodes."""
    yy, xx = np.indices((_N, _N))
    xx, yy = (xx - (_N - 1) / 2) * _STEP, (yy - (_N - 1) / 2) * _STEP
    offsets = np.array(
        [(x, y) for x in range(_REACH + 1) for y in range(_REACH + 1)], dtype=float
    )
    psfs = np.array(
        [
            0.3
            * _STEP**2
            / (2 * np.pi * _SIGMA**2)
            * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * _SIGMA**2))
            for x, y in offsets
        ]
    )
    grid = PixelGrid.focal(
        _N, _STEP, Frame(0.5 * (band.low_nm + band.high_nm), 6.0, "circumscribed")
    )
    diameters = np.array([0.0, 0.1, 0.2])
    metadata = dict(
        inscribed_diameter_m=4.7,
        obscured=0.2,
        low_nm=band.low_nm,
        high_nm=band.high_nm,
        n_wavelengths=1,
        n_pointings=3,
    )
    write_synthetic_yip(
        path,
        grid=grid,
        offsets_xy_lod=offsets,
        psfs=psfs,
        stellar=(diameters, np.full((3, _N, _N), 1e-9 * _STEP**2)),
        sky=np.full((_N, _N), 0.3),
        headers=yip_header(grid, **metadata),
    )
    return str(path)


def band_scene_coronagraph(directory, band=BAND):
    """The band-averaged synthetic product of one band with its scene operator."""
    yip = write_band_yip(Path(directory) / f"yip_{band.low_nm:g}", band)
    with warnings.catch_warnings():
        # One stored wavelength under a declared band is the point of the
        # synthetic table: it stands in for a band-averaged delivery.
        warnings.filterwarnings("ignore", message="N_LAM = 1 contradicts")
        return open_yip(yip).prepare().with_scene_operator()


def band_scene_problem(directory, coronagraph=None, *, bands=(BAND,)):
    """Return ``(scene, observatory, exposure, sampling)`` of the stored problem.

    ``coronagraph`` replaces the scene-operator product (it must share the
    synthetic table's grids). ``bands`` are the observed bands.
    """
    if coronagraph is None:
        coronagraph = band_scene_coronagraph(directory)
    path = with_instrument(
        make_path(
            n=_N,
            step=_STEP,
            detector_n=256,
            detector_step=_STEP / 2,
        ),
        coronagraph=coronagraph,
    )
    lod = float(coronagraph.frame.lod_to_arcsec(550.0))
    nodes = jnp.array([400.0, 500.0, 600.0, 700.0])
    contrast = jnp.broadcast_to(
        jnp.array([1e-10, 2e-10, 1.5e-10, 1e-10])[None, :, None], (3, 4, 3)
    )
    model = GridPhysicalModel(nodes, jnp.array([0.0, 90.0, 180.0]), contrast)
    scene = make_system(
        separation_arcsec=jnp.array([1.0, 1.8, 2.6]) * lod,
        disk=AYOExozodi(level_zodis=3.0),
        planet_groups=(Planet(jnp.array([1.0, 2.5, 11.0]), model),),
    )
    zodi = PrecomputedZodi(jnp.array([400.0, 700.0]), jnp.full(2, 1e12))
    scene = with_zodi(scene, zodi)
    exposure = cp.build_exposure(
        bands, epoch=scene.epoch, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(path, exposure, order=4, scene=scene)
    return scene, path, exposure, sampling


def _images(rates):
    arrays = {name: np.asarray(getattr(rates, name)) for name in COMPONENTS}
    return {k: v[0] if v.shape[0] == 1 else v for k, v in arrays.items()}


def expected_images(directory, coronagraph=None, **problem):
    """The component images of the problem, as host arrays.

    One observed band gives 2-D images; several give a leading band axis.
    """
    scene, path, exposure, sampling = band_scene_problem(
        directory, coronagraph, **problem
    )
    rates = cp.expected(scene, path, exposure, sampling=sampling)
    return _images(rates)


class TiltedSceneCoronagraph(SceneCoronagraph):
    """A scene operator whose response scales with the node wavelength."""

    def render_scene(self, scene, wavelength_nm, *, grid, shift_pix=None):
        """Render through the stored operators, scaled by wavelength over 550 nm."""
        rendered = super().render_scene(
            scene, wavelength_nm, grid=grid, shift_pix=shift_pix
        )
        image = rendered.image
        scaled = replace(image, data=image.data * (wavelength_nm / 550.0))
        return SceneRender(scaled, rendered.valid)


def _lane():
    return "float64" if jax.config.jax_enable_x64 else "float32"


@pytest.mark.medium(reason="one 256 by 256 render of twelve nodes")
def test_expected_images_match_stored(tmp_path, precision):
    """Fails if the band render drifts from the stored per-node render.

    Each component is compared with the image stored from the per-node
    renderer, as a fraction of that component's peak. Basis: the per-node and
    the folded render apply one linear operator to the same weighted sum, so
    only round-off of a reordered sum remains.
    """
    stored = np.load(STORED)
    lane = np.dtype(precision).name
    tolerance = TOLERANCE[lane]
    images = expected_images(tmp_path)
    for name in COMPONENTS:
        reference = stored[f"{lane}_{name}"]
        assert images[name].dtype == reference.dtype
        peak = np.max(np.abs(reference))
        error = np.max(np.abs(images[name] - reference))
        print(f"{lane} {name} max |difference| / peak = {error / peak:.3e}")
        assert error <= tolerance * peak, name


def _per_node_electrons(directory, coronagraph=None, **problem):
    """Electron images from the photon reader, which renders every node.

    ``photon_rates`` keeps the nodes apart, and the detector's own yield turns
    them into electrons, so this reference never takes the band fold.
    """
    scene, path, exposure, sampling = band_scene_problem(
        directory, coronagraph, **problem
    )
    photons = cp.photon_rates(scene, path, exposure, sampling=sampling)
    return _images(path.instruments[0].detector.electrons(photons))


@pytest.fixture
def operator_calls(monkeypatch):
    """Count the once-per-band operator applications of a render."""
    calls = []
    real = simulation._apply_scene_operator

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(simulation, "_apply_scene_operator", counted)
    return calls


@pytest.mark.medium(reason="two 256 by 256 renders of twelve nodes")
def test_wavelength_independent_operator_folds_the_band(
    tmp_path, precision, operator_calls
):
    """Fails if the band fold differs from rendering every node.

    The scene operator of a band-averaged product is one fixed linear map, so
    summing the weighted node fluxes before it equals summing the node
    renders; only round-off of the reordered sum remains. The fold is applied
    once for the band.
    """
    images = expected_images(tmp_path)
    assert len(operator_calls) == 1
    reference = _per_node_electrons(tmp_path)
    tolerance = TOLERANCE[np.dtype(precision).name]
    for name in COMPONENTS:
        peak = np.max(np.abs(reference[name]))
        error = np.max(np.abs(images[name] - reference[name]))
        print(f"{name} max |difference| / peak = {error / peak:.3e}")
        assert error <= tolerance * peak, name


@pytest.mark.medium(reason="three 256 by 256 renders of twelve nodes")
def test_wavelength_dependent_operator_renders_every_node(
    tmp_path, precision, operator_calls
):
    """Fails if an operator that reads the wavelength is folded over the band.

    The response is scaled by wavelength over 550 nm, about 5 percent across the
    band, so a fold at one wavelength would miss the per-node sum by a few
    percent of the disk. The render keeps the nodes and equals the photon
    reader's, to the same round-off as the fold.
    """
    base = band_scene_coronagraph(tmp_path)
    tilted = TiltedSceneCoronagraph(base, base.operators, base.scene_grid)
    images = expected_images(tmp_path, tilted)
    assert operator_calls == []
    reference = _per_node_electrons(tmp_path, tilted)
    tolerance = TOLERANCE[np.dtype(precision).name]
    peak = np.max(np.abs(reference["exozodi"]))
    error = np.max(np.abs(images["exozodi"] - reference["exozodi"]))
    print(f"tilted exozodi max |difference| / peak = {error / peak:.3e}")
    assert error <= tolerance * peak
    flat = expected_images(tmp_path)["exozodi"]
    assert np.max(np.abs(images["exozodi"] - flat)) > 1e-3 * peak


# Two disjoint bands inside the detector's 500 to 600 nm quantum-efficiency table.
BANDS = (Band(505.0, 545.0), Band(555.0, 595.0))


def _assert_matches_per_node(images, reference, tolerance, names=COMPONENTS):
    for name in names:
        peak = np.max(np.abs(reference[name]))
        assert peak > 0, name
        error = np.max(np.abs(images[name] - reference[name]))
        print(f"{name} max |difference| / peak = {error / peak:.3e}")
        assert error <= tolerance * peak, name


@pytest.mark.medium(reason="two 256 by 256 renders of two bands")
def test_multiband_product_folds_each_band_under_jit(
    tmp_path, precision, operator_calls
):
    """Fails if a multi-band product with a disk cannot fold each band.

    Two band-averaged children, one per observed band, both lit by the star,
    planets, zodi and the exozodi disk. The render is jitted, each band's
    operator is applied once, and both bands equal the per-node reference.
    """
    multiband = MultiBandCoronagraph(
        tuple(band_scene_coronagraph(tmp_path, band) for band in BANDS)
    )
    problem = dict(bands=BANDS)
    images = expected_images(tmp_path, multiband, **problem)
    assert operator_calls == [1, 1]
    reference = _per_node_electrons(tmp_path, multiband, **problem)
    for band in range(2):
        assert np.max(np.abs(reference["exozodi"][band])) > 0
    _assert_matches_per_node(images, reference, TOLERANCE[np.dtype(precision).name])


if __name__ == "__main__":
    lane = _lane()
    with tempfile.TemporaryDirectory() as directory:
        images = expected_images(directory)
    merged = dict(np.load(STORED)) if STORED.exists() else {}
    merged.update({f"{lane}_{name}": images[name] for name in COMPONENTS})
    STORED.parent.mkdir(exist_ok=True)
    np.savez_compressed(STORED, **merged)
    print(
        f"wrote {lane} lane to {STORED} ({STORED.stat().st_size} bytes)",
        file=sys.stderr,
    )
