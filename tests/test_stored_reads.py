"""Stored outputs of the three render entry points on one small problem.

The problem is one planet and a local zodi at nonzero roll, read through
the toy plateau coronagraph at order 2 on an 8 by 8 detector. The stored arrays
hold ``photon_rates``, ``expected`` and one seeded ``observe`` as they were
before the entry points shared one read function.

Regenerate one lane's arrays by running ``test_render_entry_points_match_stored``
under that lane with ``CORONAGRAPHOTO_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import jax
import numpy as np
from conftest import make_path, make_system, with_zodi
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff import FramePlan
from optixstuff.spectral import Band
from skyscapes import LeinertZodi

import coronagraphoto as cp

STORED = Path(__file__).parent / "data" / "stored_reads.npz"
STORED_ULPS = 8
_TERMS = ("planet", "star_leakage", "local_zodi", "exozodi", "thermal")


def _problem():
    scene = with_zodi(
        make_system(
            smooth_planet=True,
            separation_arcsec=0.03,
            sky_pa_deg=20.0,
        ),
        LeinertZodi(),
    )
    path = make_path(n=8, step=0.5, detector_n=8)
    exposure = cp.build_exposure(
        (Band(540.0, 560.0),),
        epoch=scene.epoch,
        instrument="imager",
        time_d=0.0,
        roll_deg=17.0,
        plan=FramePlan(10.0, 2.0),
    )
    sampling = cp.build_sampling(path, exposure, order=2, field_lod=0.0, scene=scene)
    return scene, path, exposure, sampling


def test_render_entry_points_match_stored(precision):
    """Fails if a render entry point drifts from the stored arrays.

    Each array is compared with the stored value to ``STORED_ULPS`` rounding
    operations at its own peak (``hwoutils.testing.stored_reference``); the
    boolean flags compare exactly. Basis: the stored arrays come from the code
    before the entry points shared one read, which changes no arithmetic, so
    the macOS difference is zero in both lanes and the bound leaves room for
    the platform's own round-off in the stored arrays.
    """
    scene, path, exposure, sampling = _problem()
    photons = cp.photon_rates(scene, path, exposure, sampling=sampling)
    electrons = cp.expected(scene, path, exposure, sampling=sampling)
    data = cp.observe(jax.random.key(7), scene, path, exposure, sampling=sampling)
    values = {
        **{f"photons_{name}": np.asarray(getattr(photons, name)) for name in _TERMS},
        "photons_supported": np.asarray(photons.supported),
        "photons_static_supported": np.asarray(photons.static_supported),
        **{
            f"electrons_{name}": np.asarray(getattr(electrons, name)) for name in _TERMS
        },
        "electrons_supported": np.asarray(electrons.supported),
        "observe_image": np.asarray(data.image.data),
    }
    ratios = stored_reference(
        STORED, precision, values, PeakUlps(STORED_ULPS), "CORONAGRAPHOTO_REGEN_GOLDEN"
    )
    for name, ratio in ratios.items():
        print(f"{np.dtype(precision).name} {name} difference = {ratio:.3e} bounds")
