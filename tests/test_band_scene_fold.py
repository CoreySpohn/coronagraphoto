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
from optixstuff.grids import Frame, PixelGrid
from optixstuff.spectral import Band
from skyscapes import PrecomputedZodi
from skyscapes.disk import AYOExozodi
from yippy import open_yip
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

import coronagraphoto as cp

STORED = Path(__file__).parent / "data" / "band_scene_expected.npz"
COMPONENTS = ("planet", "star_leakage", "local_zodi", "exozodi")
BAND = Band(522.5, 577.5)

# Native table: 128 pixels of 0.25 lambda/D; detector: 256 pixels of 0.125.
_STEP, _N, _REACH, _SIGMA = 0.25, 128, 3, 0.7


def write_band_yip(path):
    """Write a band-averaged Gaussian YIP with 16 off-axis nodes."""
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
    grid = PixelGrid.focal(_N, _STEP, Frame(550.0, 6.0, "circumscribed"))
    diameters = np.array([0.0, 0.1, 0.2])
    metadata = dict(
        inscribed_diameter_m=4.7,
        obscured=0.2,
        low_nm=BAND.low_nm,
        high_nm=BAND.high_nm,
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


def band_scene_problem(directory, coronagraph=None):
    """Return ``(scene, observatory, exposure, sampling)`` of the stored problem.

    ``coronagraph`` replaces the scene-operator product (it must share the
    synthetic table's grids).
    """
    if coronagraph is None:
        yip = write_band_yip(Path(directory) / "yip")
        with warnings.catch_warnings():
            # One stored wavelength under a declared band is the point of the
            # synthetic table: it stands in for a band-averaged delivery.
            warnings.filterwarnings("ignore", message="N_LAM = 1 contradicts")
            coronagraph = open_yip(yip).prepare().with_scene_operator()
    path = with_instrument(
        make_path(n=_N, step=_STEP, detector_n=256, detector_step=_STEP / 2),
        coronagraph=coronagraph,
    )
    lod = float(coronagraph.grid.frame.lod_to_arcsec(550.0))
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
        (BAND,), epoch=scene.epoch, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(path, exposure, order=4, scene=scene)
    return scene, path, exposure, sampling


def expected_images(directory, coronagraph=None):
    """The component images of the problem, as host arrays."""
    scene, path, exposure, sampling = band_scene_problem(directory, coronagraph)
    rates = cp.expected(scene, path, exposure, sampling=sampling)
    return {name: np.asarray(getattr(rates, name))[0] for name in COMPONENTS}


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
    tolerance = {"float64": 1e-10, "float32": 1e-4}[lane]
    images = expected_images(tmp_path)
    for name in COMPONENTS:
        reference = stored[f"{lane}_{name}"]
        assert images[name].dtype == reference.dtype
        peak = np.max(np.abs(reference))
        error = np.max(np.abs(images[name] - reference))
        print(f"{lane} {name} max |difference| / peak = {error / peak:.3e}")
        assert error <= tolerance * peak, name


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
