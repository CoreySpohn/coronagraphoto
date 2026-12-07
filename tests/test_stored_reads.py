"""Stored outputs of the three render entry points on two small problems.

The first problem is one planet and a local zodi at nonzero roll, read through
the toy plateau coronagraph at order 2 on an 8 by 8 detector. The stored arrays
hold ``photon_rates``, ``expected`` and one seeded ``observe`` as they were
before the entry points shared one read function.

The second ("rich") problem adds what the first leaves at zero: an exozodi
disk, a warm telescope, a field galaxy and a field point source (an observer
places them), and a speckle patch narrower than the detector, read by
``expected`` with ``static_beyond_speckle`` false and true. Its keys carry the
``rich_`` prefix and were stored from the code at 0f2eae8 (the commit that
introduced the shared read), so every term of the record holds a nonzero value.
Its seeded ``observe`` draw is not stored: see the test docstring.

Regenerate one lane's arrays by running ``test_render_entry_points_match_stored``
under that lane with ``CORONAGRAPHOTO_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
import pytest
from conftest import make_path, make_system, with_zodi
from hwoutils.epoch import Epoch
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff import AbstractSpeckleField, FramePlan, SpeckleRealization
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.spectral import Band
from orbix.observatory import GeocentricObserver
from skyscapes import LeinertZodi
from skyscapes.disk import AYOExozodi
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar

import coronagraphoto as cp

STORED = Path(__file__).parent / "data" / "stored_reads.npz"
# tol: algorithm, per lane: 4x the Linux maximum (9.44 and 1.86 ulps) peak ulps
STORED_ULPS = {"float64": 38, "float32": 8}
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


class _Patch(AbstractSpeckleField):
    """A smooth excess on a square grid narrower than the detector."""

    grid: PixelGrid = eqx.field(static=True)
    data: jax.Array
    epoch: Epoch = eqx.field(static=True, default=Epoch(2451545.0))
    epoch_d: float = eqx.field(static=True, converter=float, default=0.0)

    def spectral_breaks_nm(self):
        """The excess is achromatic."""
        return np.empty(0)

    def realize(self, *, wavelength_nm, elapsed_s=0.0):
        """The same cell integrals at every node and time."""
        image = Image(
            self.data,
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
            "linear",
        )
        return SpeckleRealization(image, 0)


def _rich_problem():
    field = dict(
        field_galaxies=FieldGalaxies.from_galaxies(
            east_arcsec=[0.02],
            north_arcsec=[-0.01],
            half_light_radius_arcsec=[0.02],
            sersic_index=[1.0],
            axis_ratio=[0.7],
            position_angle_deg=[30.0],
            parallax_mas=[100.0],
            spectra=[FlatStar(3e-3)],
        ),
        field_sources=FieldSources.from_sources(
            east_arcsec=[-0.02],
            north_arcsec=[-0.02],
            parallax_mas=[100.0],
            spectra=[FlatStar(5e-3)],
        ),
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
    )
    scene = with_zodi(
        make_system(
            smooth_planet=True,
            separation_arcsec=0.03,
            sky_pa_deg=20.0,
            disk=AYOExozodi(level_zodis=3.0),
            **field,
        ),
        LeinertZodi(),
    )
    path = make_path(
        n=8, step=0.5, detector_n=8, cube=True, observer=GeocentricObserver()
    )
    path = eqx.tree_at(
        lambda p: p.instruments[0].warm_emission,
        path,
        ox.WarmEmission(1000.0, 0.1),
        is_leaf=lambda x: x is None,
    )
    frame = Frame(550.0, 6.0, "circumscribed")
    grid = PixelGrid.focal(4, 0.5, frame)
    patch = _Patch(grid, jnp.full((4, 4), 1e-9))
    path = eqx.tree_at(
        lambda p: p.instruments[0].speckle, path, patch, is_leaf=lambda v: v is None
    )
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


def _record_values(prefix, rates, names, flags):
    values = {f"{prefix}{name}": np.asarray(getattr(rates, name)) for name in names}
    values.update(
        {f"{prefix}{flag}": np.asarray(getattr(rates, flag)) for flag in flags}
    )
    return values


@pytest.mark.medium(reason="three entry points on two problems, one compile each")
def test_render_entry_points_match_stored(precision):
    """Fails if a render entry point drifts from the stored arrays.

    Each array is compared with the stored value to ``STORED_ULPS`` rounding
    operations at its own peak (``hwoutils.testing.stored_reference``); the
    boolean flags compare exactly. Basis: the stored arrays were made on macOS,
    where the difference is zero in both lanes. The Linux runner (CI quick tier)
    differs by at most 9.44 peak ulps in float64 (key ``rich_default_planet``,
    0.286 of the earlier bound of 33) and by at most 1.86 peak ulps in float32
    (key ``rich_default_exozodi``, 0.466 of the earlier bound of 4). Each bound
    is four times its lane's Linux maximum, rounded up: 38 in float64 and 8 in
    float32, so the Linux maximum is 0.25 of the bound or less in both lanes.

    The seeded noisy image of the first problem is stored: its counts are
    below 4, where ``jax.random.poisson`` multiplies uniforms, and it matched
    on Linux. The noisy image of the rich problem is not stored. Its counts
    are near 70, where ``jax.random.poisson`` casts the rate to float32 in
    both lanes and runs a transformed rejection in float32 (a floor, a
    logarithm and a log-gamma that nearly cancel). The Linux run drew different
    integers than the Mac reference in both lanes, by up to 26 counts, although
    all 37 rate keys matched: a rejection test that lands within float32
    rounding of its threshold redraws that pixel from a fresh key, so a stored
    integer image protects the rate no better than the rate keys do and fails
    on a platform draw.

    The test instead checks the draw against the live expected rates of the
    same run (``cp.expected``, summed and multiplied by the live time; the
    stored rate keys guard the rates themselves). The image has 64 pixels
    (8 by 8, one band) and an expected total of about 4600 counts. The checks are whole
    nonnegative counts, a total within 5 standard deviations of the Poisson
    total, and the mean squared standardized residual within 0.3 to 1.7 (for
    this seed the total is 1.19 standard deviations from the mean and the
    residual is 0.777; its standard deviation over 64 pixels is 0.18, and one
    redrawn pixel moves it by at most 0.15). Measured on 20000 fresh Poisson
    draws of the same means, the false rejection rate is 5.5e-4 per draw.
    Measured detection power (4000 draws each): a rate or frame-time error of
    5 percent is caught 5 percent of the time, 10 percent about 97 percent, 20
    percent always; a frame count wrong by one moves the total by 50 percent
    and is always caught. A missing term below about 6 percent of the total is
    not caught here, and frame time enters only the draw, so a 5 percent
    frame-time error passes this problem; the stored first-problem
    ``observe_image`` is the other guard for it. The lower bound of 0.3 rejects
    a deterministic or rounded draw, and the upper bound rejects read noise or
    a doubled variance.

    The expected mean assumes the test detector has zero dark current, clock
    induced charge and read noise (the ``make_path`` defaults). Adding any of
    them to the fixture fails the total or residual check; compute the mean
    with ``detector.mean_and_variance`` in that case.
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
    scene, path, exposure, sampling = _rich_problem()
    live_time = float(exposure.plan.frame_time_s * exposure.plan.n_frames)
    for tag, keep in (("default", False), ("static", True)):
        rich = cp.expected(
            scene,
            path,
            exposure,
            static_beyond_speckle=keep,
            sampling=sampling,
        )
        if tag == "default":
            mean = np.asarray(rich.total()) * live_time
        values.update(
            _record_values(
                f"rich_{tag}_",
                rich,
                (*_TERMS, "field_sources"),
                ("supported", "static_supported"),
            )
        )
    rich = cp.photon_rates(scene, path, exposure, sampling=sampling)
    values.update(
        _record_values(
            "rich_photons_", rich, (*_TERMS, "field_sources"), ("supported",)
        )
    )
    rich = cp.observe(jax.random.key(7), scene, path, exposure, sampling=sampling)
    counts = np.asarray(rich.image.data)
    ratios = stored_reference(
        STORED,
        precision,
        values,
        PeakUlps(STORED_ULPS[np.dtype(precision).name]),
        "CORONAGRAPHOTO_REGEN_GOLDEN",
    )
    for name, ratio in ratios.items():
        print(f"{np.dtype(precision).name} {name} difference = {ratio:.3e} bounds")
    assert np.all(counts >= 0) and np.all(counts == np.round(counts))
    assert abs(counts.sum() - mean.sum()) < 5 * np.sqrt(mean.sum())
    assert 0.3 < np.mean((counts - mean) ** 2 / mean) < 1.7
