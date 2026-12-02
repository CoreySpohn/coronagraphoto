"""A record refuses a scene other than the one it froze, and names the path."""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import PlateauCoronagraph, make_path, make_system, with_zodi
from hwoutils.provenance import StampMismatchError
from optixstuff.spectral import Band
from skyscapes import LeinertZodi
from skyscapes.disk import AYOExozodi
from skyscapes.scene import FlatStar

import coronagraphoto as cp

_BANDS = (Band(500.0, 600.0),)
_TIMES = jnp.array([0.0, 30.0])
_PATHS = (
    "scene.disk",
    "scene.dynamics.frame",
    "scene.local_zodi",
    "scene.midplane_inc_deg",
    "scene.midplane_position_angle_deg",
    "scene.star",
)


def _scene(**options):
    """A target with a disk and a local zodi, so every frozen path is present."""
    options.setdefault("disk", AYOExozodi(level_zodis=3.0))
    return with_zodi(make_system(separation_arcsec=0.03, **options), LeinertZodi())


@pytest.fixture(scope="module")
def built():
    """Observatory, response and the record of one target."""
    path = make_path(detector_n=48, detector_step=0.3)
    observatory = eqx.tree_at(
        lambda p: p.instruments[0].coronagraph, path, PlateauCoronagraph(40, 0.25)
    )
    scene = _scene()
    exposure = cp.build_exposure(
        _BANDS, epoch=scene.epoch, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(observatory, exposure, scene=scene, field_lod=0.0)
    response = cp.aperture_response(
        observatory.select("imager"),
        sampling.quadrature,
        n_separations=5,
        n_angles=4,
        max_separation_arcsec=0.04,
    )
    record = cp.aperture_record(
        scene, observatory, exposure, response, sampling=sampling
    )
    return scene, record


def test_record_stamps_every_frozen_scene_path(built):
    """Fails if a frozen scene path has no stamp or the stamps leave the reads.

    Truth: the scene's reads in the record and the digest rows name the same
    six paths, each row is concrete (not zero), the leaf is a ``(6, 8)``
    ``uint32`` array, and no scene fact is left in the static stamps.
    """
    _, record = built
    digests = np.asarray(record.scene_digests)
    assert digests.shape == (6, 8) and digests.dtype == np.uint32
    assert digests.any(axis=-1).all()
    assert cp.aperture._SCENE_LABELS == _PATHS
    assert not [k for k, _ in record.built_at if k.startswith("scene.")]
    reads = {r for r in record.reads if r.startswith("scene.")}
    assert reads - {"scene.planets[0].physical_model"} == set(_PATHS)


def test_a_matching_scene_is_unchanged_and_verified(built):
    """Fails if a scene rebuilt from the same inputs is refused or reads differently.

    Truth: bitwise equal digests, so nothing is unverified, and the rates of the
    rebuilt scene equal the original's bit for bit.
    """
    scene, record = built
    twin = _scene()
    assert twin is not scene
    assert cp.check_record(record, twin) == ()
    first = cp.scene_aperture_rates(record, scene, _TIMES)
    again = cp.scene_aperture_rates(record, twin, _TIMES)
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(again), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    ("label", "edit"),
    [
        (
            "scene.star",
            lambda s: eqx.tree_at(
                lambda x: x.star, s, FlatStar(flux_phot_per_nm_m2=2e6)
            ),
        ),
        (
            "scene.dynamics.frame",
            lambda s: eqx.tree_at(
                lambda x: x.dynamics.frame.ra_deg, s, jnp.asarray(101.0)
            ),
        ),
        (
            "scene.local_zodi",
            lambda s: with_zodi(s, LeinertZodi(flux_scale=2.0)),
        ),
        (
            "scene.disk",
            lambda s: eqx.tree_at(lambda x: x.disk, s, AYOExozodi(level_zodis=4.0)),
        ),
        (
            "scene.midplane_inc_deg",
            lambda s: eqx.tree_at(
                lambda x: x.midplane_inc_deg, s, s.midplane_inc_deg + 1.0
            ),
        ),
    ],
)
def test_a_stale_scene_is_refused_naming_the_path(built, label, edit):
    """Fails if an edited frozen path is read silently or the message omits it.

    Truth: ``check_record`` and ``scene_aperture_rates`` raise
    ``StampMismatchError`` whose message names the changed path.
    """
    scene, record = built
    stale = edit(scene)
    pattern = rf"{label.replace('.', r'\.')} \("
    with pytest.raises(StampMismatchError, match=pattern):
        cp.check_record(record, stale)
    with pytest.raises(StampMismatchError, match=pattern):
        cp.scene_aperture_rates(record, stale, _TIMES)


def test_a_scene_that_loses_its_disk_or_zodi_is_stale(built):
    """Fails if removing a frozen component is not seen.

    Truth: a scene without the disk or local zodi the record froze differs on
    that path (and on the midplane angles for the disk).
    """
    scene, record = built
    no_disk = eqx.tree_at(lambda s: s.disk, scene, None, is_leaf=lambda x: x is None)
    with pytest.raises(StampMismatchError, match=r"scene\.disk \("):
        cp.check_record(record, no_disk)
    no_zodi = eqx.tree_at(
        lambda s: s.local_zodi, scene, None, is_leaf=lambda x: x is None
    )
    with pytest.raises(StampMismatchError, match=r"scene\.local_zodi \("):
        cp.check_record(record, no_zodi)


def test_the_epoch_is_checked_first(built):
    """Fails if a scene on another epoch gets a stamp error instead of the epoch's.

    Truth: the epoch comparison lives in ``check_record`` and raises ValueError.
    """
    scene, record = built
    other = dataclasses.replace(
        record, epoch=dataclasses.replace(record.epoch, jd1=1.0)
    )
    with pytest.raises(ValueError, match="epoch"):
        cp.check_record(other, scene)


def test_a_trace_reports_what_it_cannot_verify_and_does_not_raise(built):
    """Fails if a traced scene is refused, or an unverifiable label is not named.

    Truth: with the scene traced no digest exists, so all six labels come back
    unverified (even for a stale scene); a record without stamps is unverified
    on the host and is not refused.
    """
    scene, record = built
    stale = eqx.tree_at(lambda x: x.star, scene, FlatStar(flux_phot_per_nm_m2=2e6))
    seen = []

    @jax.jit
    def staged(s):
        seen.append(cp.check_record(record, s))
        return jnp.zeros(())

    staged(stale)
    assert seen == [_PATHS]
    bare = dataclasses.replace(record, scene_digests=jnp.zeros((6, 8), jnp.uint32))
    assert cp.check_record(bare, stale) == _PATHS


def test_a_batched_scene_is_refused_and_a_stack_needs_a_list(built):
    """Fails if a stacked scene is digested, or a stack is read against one scene.

    Truth: a digest covers leaf shapes, so a ``Scene`` with a batch axis raises
    ``ValueError`` asking for a list; a record stack given a bare scene, or a
    list of the wrong length, raises ``ValueError`` too.
    """
    scene, record = built
    batched = jax.tree.map(lambda *x: jnp.stack(x), scene, scene)
    assert batched.batch_shape == (2,)
    with pytest.raises(ValueError, match="list"):
        cp.check_record(record, batched)
    stacked = jax.tree.map(lambda *x: jnp.stack(x), record, record)
    with pytest.raises(ValueError, match="list"):
        cp.check_record(stacked, scene)
    with pytest.raises(ValueError, match="3 scenes"):
        cp.check_record(stacked, [scene, scene, scene])
    assert cp.check_record(stacked, [scene, _scene()]) == ()
