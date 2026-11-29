"""Aperture records store their scalar leaves as strong working-precision arrays."""

from .test_precision_closure import _aperture_problem


def test_aperture_record_scalars_are_strong_leaves():
    """Fails if a record keeps the weak scalars it was built from."""
    record = _aperture_problem()
    for leaf in (
        record.build_time_d,
        record.pixel_scale_arcsec,
        record.separation_step_arcsec,
    ):
        assert not leaf.weak_type
