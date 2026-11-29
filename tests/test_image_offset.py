"""A hardware image offset moves the rendered planet on the detector."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from conftest import exposure_for, make_path, make_system, with_instrument
from optixstuff import ConstantThroughput, Detector
from optixstuff.spectral import Quadrature

import coronagraphoto as cp

N = 40
STEP_LOD = 0.25


def _setup(**fields):
    path = make_path(n=N, step=STEP_LOD)
    scene = make_system(smooth_planet=True, contrast=1e-10)
    exposure, sampling = exposure_for(scene, Quadrature.monochromatic(550.0))
    return scene, path, exposure, sampling, fields


def _pixel_mas(path):
    return 1e3 * path.instruments[0].detector.pixel_scale_arcsec


def _planet(scene, path, exposure, sampling):
    rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
    return rates.planet[0, 0]


def _with_element_offset(path, offset_mas):
    return with_instrument(
        path,
        attenuating_elements=(ConstantThroughput(0.4, image_offset_mas=offset_mas),),
    )


def test_element_offset_rolls_the_planet_by_whole_pixels():
    """Fails on a wrong sign, unit or axis in the offset, or lost planet flux.

    Truth: np.roll of the planet rendered without the offset. An element
    offset of (+3, -2) detector pixels (given in mas) puts the planet three
    columns toward +x and two rows toward -y. The piecewise-constant planet
    stamp collects whole cells at a whole-pixel shift, so the images agree to
    round-off, except where the static support mask (which does not move with
    the offset) zeroes a wing pixel of the unshifted image: those wings are
    below 1e-9 of the peak, so the bound is 1e-8 of the peak. The planet is 10
    pixels off axis, well inside the 40-pixel stamp, so no flux crosses the
    edge (the rows and columns np.roll wraps around are excluded).
    """
    scene, path, exposure, sampling, _ = _setup()
    base = np.asarray(_planet(scene, path, exposure, sampling))
    pixel_mas = _pixel_mas(path)
    moved_path = _with_element_offset(path, jnp.array([3.0, -2.0]) * pixel_mas)
    moved = np.asarray(_planet(scene, moved_path, exposure, sampling))
    atol = 1e-8 * base.max()
    rolled = np.roll(base, (-2, 3), axis=(0, 1))
    inner = (slice(0, -2), slice(3, None))  # the wrapped rows and columns excluded
    np.testing.assert_allclose(moved[inner], rolled[inner], rtol=0, atol=atol)


def test_detector_registration_adds_to_the_element_offset():
    """Fails if the detector owner is not summed with the element owner.

    Truth: an element offset of (+1, 0) pixels plus a registration of (+2, -2)
    pixels is the roll by (+3, -2), as above; same bound.
    """
    scene, path, exposure, sampling, _ = _setup()
    base = np.asarray(_planet(scene, path, exposure, sampling))
    pixel_mas = _pixel_mas(path)
    path = _with_element_offset(path, jnp.array([1.0, 0.0]) * pixel_mas)
    detector = eqx.tree_at(
        lambda d: d.registration_mas,
        path.instruments[0].detector,
        jnp.array([2.0, -2.0]) * pixel_mas,
        is_leaf=lambda x: x is None,
    )
    path = with_instrument(path, detector=detector)
    moved = np.asarray(_planet(scene, path, exposure, sampling))
    atol = 1e-8 * base.max()
    rolled = np.roll(base, (-2, 3), axis=(0, 1))
    inner = (slice(0, -2), slice(3, None))  # the wrapped rows and columns excluded
    np.testing.assert_allclose(moved[inner], rolled[inner], rtol=0, atol=atol)
    assert isinstance(detector, Detector)


def test_offset_compiles_once_and_is_differentiable(precision):
    """Fails if a new offset value retraces or the offset gradient is wrong.

    Truth: a trace counter (three offsets, one trace); in float64 a central
    difference of the weighted planet image, step 1e-3 pixel, exact between
    cell edges (the read is piecewise linear in the offset), tolerance 1e-8.
    """
    scene, path, exposure, sampling, _ = _setup()
    pixel_mas = _pixel_mas(path)
    path = _with_element_offset(path, jnp.zeros(2))
    weights = jnp.asarray(np.random.default_rng(7).normal(size=(N, N)))
    traces = []

    def planet(offset_mas):
        edited = eqx.tree_at(
            lambda p: p.instruments[0].attenuating_elements[0].image_offset_mas,
            path,
            offset_mas,
        )
        return _planet(scene, edited, exposure, sampling)

    @eqx.filter_jit
    def total(offset_mas):
        traces.append(1)
        return jnp.sum(weights * planet(offset_mas))

    for fraction in ((0.0, 0.0), (0.3, -0.2), (-1.4, 2.6)):
        total(jnp.asarray(fraction) * pixel_mas)
    assert len(traces) == 1
    if precision == np.float64:
        offset = jnp.array([0.3, 0.2]) * pixel_mas
        h = 1e-3 * pixel_mas
        gradient = jax.jit(jax.grad(total))(offset)
        for axis in range(2):
            step = jnp.zeros(2).at[axis].set(h)
            fd = (total(offset + step) - total(offset - step)) / (2 * h)
            np.testing.assert_allclose(gradient[axis], fd, rtol=1e-8)
