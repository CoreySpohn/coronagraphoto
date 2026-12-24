"""The counts of an ideal aperture against those of an image of even light."""

import equinox as eqx
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import is_unknown
from optixstuff.aperture_table import IdealCircle

from coronagraphoto.aperture_counts import (
    _read_maps,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.ideal_aperture import ideal_counts
from tests.test_aperture_counts import (
    CHIPS,
    LOD,
    PERFECT,
    camera,
    lattice,
    moved,
    ready_for,
    scene,
    to_sky,
)


@pytest.mark.parametrize("kind", ["plain", "counting"])
def test_an_image_of_even_light_gives_the_same_counts(kind):
    """Fails if the ideal aperture has a noise law other than the image's.

    The maps of a background are replaced by those of an even field, on hardware
    without maps of its own, and an ideal circle reads them.
    """
    cam = camera(detector=CHIPS[kind]())
    ready = ready_for(cam, scene(diameter_lod=0.1))
    around = collect_background(ready)
    detector, plan = around.detector, around.plan
    electrons = jnp.array([4e-2, 0.0, 2e-2, 1e-2, 5e-3, 3e-3]) * plan.live_time_s / 100
    grid = detector.charge_grid.shape
    even = jnp.broadcast_to(electrons[:, None, None], (len(electrons), *grid))
    even = jnp.concatenate((even, detector.dark_charge(plan)[None]))
    maps = _read_maps(detector, plan, even, around.light_words)
    names = ("parts", "slopes", "terms", "reference", "words")
    around = eqx.tree_at(
        lambda b: tuple(getattr(b, name) for name in names),
        around,
        tuple(maps[name] for name in names),
    )
    circle = IdealCircle(0.7)
    table = reduce_to_apertures(ready, circle, lattice(count=4))
    # The planet's light is not what is tested: any good table will do.
    reads = moved(table, lattice(1.5, 0.5, count=4))
    got = around.counts(reads, to_sky(1.6 * LOD, 0.6 * LOD), PERFECT)
    pixel = detector.grid.pixel_area
    lod = table.offsets_arcsec.frame.lod_to_arcsec(
        table.offsets_arcsec.frame.reference_wavelength_nm
    )
    pixels = np.pi * (circle.radius_lod * lod) ** 2 / pixel
    response = got.response[0] / maps["slopes"][0, grid[0] // 2, grid[1] // 2]
    want = ideal_counts(
        detector,
        plan,
        electrons,
        pixels,
        response,
        around.star_flux,
        got.passed,
        PERFECT,
    )
    assert want.status == 0 and not is_unknown(got.status)
    for name in ("background", "read", "reference", "response", "star_as_planet"):
        np.testing.assert_allclose(
            getattr(got, name), getattr(want, name), rtol=1e-3, err_msg=name
        )
    np.testing.assert_allclose(got.live_time_s, plan.live_time_s)


@pytest.mark.parametrize("kind", ["plain", "counting"])
def test_an_ideal_aperture_takes_the_flat_of_its_pixel(kind):
    """Fails if the light of an ideal aperture misses the flat field.

    A flat of 0.5 everywhere is half the light, with the dark charge and the reads
    as they were.
    """
    detector = CHIPS[kind]()
    plan = ready_for(camera(detector=detector), scene(diameter_lod=0.1)).plan

    flat = jnp.full(detector.hardware.shape, 0.5)
    halved = eqx.tree_at(
        lambda d: d.hardware.flat, detector, flat, is_leaf=lambda x: x is None
    )
    electrons = jnp.array([4e-2, 0.0, 2e-2, 1e-2, 5e-3, 3e-3]) * plan.live_time_s / 100
    response = jnp.array([3.0, 2.0])
    rest = (jnp.array([100.0, 200.0]), 1.0, PERFECT)
    got = ideal_counts(halved, plan, electrons, 4.0, response, *rest)
    due = ideal_counts(detector, plan, electrons / 2, 4.0, response / 2, *rest)
    for name in ("background", "read", "reference", "response", "star_as_planet"):
        np.testing.assert_allclose(
            getattr(got, name), getattr(due, name), rtol=1e-12, err_msg=name
        )
