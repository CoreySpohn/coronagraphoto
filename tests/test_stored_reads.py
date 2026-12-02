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

Regenerate one lane's arrays by running ``test_render_entry_points_match_stored``
under that lane with ``CORONAGRAPHOTO_REGEN_GOLDEN=1``.
"""

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optixstuff as ox
from conftest import make_path, make_system, with_zodi
from hwoutils.epoch import Epoch
from hwoutils.testing import PeakUlps, stored_reference
from optixstuff import AbstractSpeckleField, FramePlan
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.spectral import Band
from orbix.observatory import GeocentricObserver
from skyscapes import LeinertZodi
from skyscapes.disk import AYOExozodi
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar

import coronagraphoto as cp

STORED = Path(__file__).parent / "data" / "stored_reads.npz"
# tol: algorithm, per lane: max(4x the Linux maximum, 4) peak ulps (see the test)
STORED_ULPS = {"float64": 33, "float32": 4}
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
        return Image(
            self.data,
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
            "linear",
        )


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


def test_render_entry_points_match_stored(precision):
    """Fails if a render entry point drifts from the stored arrays.

    Each array is compared with the stored value to ``STORED_ULPS`` rounding
    operations at its own peak (``hwoutils.testing.stored_reference``); the
    boolean flags compare exactly. Basis: the stored arrays were made on macOS,
    where the difference is zero in both lanes. The Linux runner (CI on the
    commit that introduced the shared read) differed by 8.08 peak ulps in
    float64, on ``photons_local_zodi`` (5.08e-20 against a bound of 8 ulps, 5.03e-20),
    and every other key of the first problem stayed within 8 ulps; in float32
    the largest difference was 3.1e-16 of an 8-ulp bound, that is zero. The
    float64 bound is therefore four times 8.08, rounded up to 33. The float32
    bound is the floor of 4, because four times the measured maximum is below
    one ulp. The ``rich_`` keys have no Linux measurement yet; they take the
    lane's bound, and the first CI run on them states their margin.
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
    for tag, keep in (("default", False), ("static", True)):
        rich = cp.expected(
            scene,
            path,
            exposure,
            static_beyond_speckle=keep,
            sampling=sampling,
        )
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
    values["rich_observe_image"] = np.asarray(rich.image.data)
    ratios = stored_reference(
        STORED,
        precision,
        values,
        PeakUlps(STORED_ULPS[np.dtype(precision).name]),
        "CORONAGRAPHOTO_REGEN_GOLDEN",
    )
    for name, ratio in ratios.items():
        print(f"{np.dtype(precision).name} {name} difference = {ratio:.3e} bounds")
