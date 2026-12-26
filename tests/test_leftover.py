"""Light that the optics do not predict: how large it is, what is shared, and learning.

The laws are small and made by hand where a number is compared, and from the camera
where the question is what a user gets.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import MISFIT_LEFT_OUT, REJECTED
from optixstuff import Pointing
from optixstuff.light import Pose
from priorities import Gaussian, Grain, GridNoise, Patterns, SetLaw
from scipy.ndimage import gaussian_filter

from coronagraphoto.exposure import Frame, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import (
    Follows,
    Leftover,
    LeftoverLight,
    Share,
    _most_together,
    learn_leftover,
    light_of,
)
from coronagraphoto.observation import collect
from coronagraphoto.visit import law
from tests.test_visit import SKY, system, telescope, visit

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")

SHARE = Share([0.05, 0.3], [0.1, 0.02])
NEAR = Grain(np.exp(-0.5 * np.hypot(*np.mgrid[-4:5, -4:5]) ** 2 / 1.2**2))
WIDE = Follows("pointing", width=50.0)
ANY = Follows("pointing", width=np.inf)
LOD_ARCSEC = 3305e-9 / 6.5 * 648000 / np.pi  # of the toy, on the sky
PLACES_MAS = [[0.0, 0.0], [8.0, 0.0], [0.0, 10.0], [-5.0, 4.0], [3.0, -9.0]]


def dithered(targets="aaaaa", seconds=1000.0):
    """Return five exposures of one roll whose star stands at five places."""
    each = zip(PLACES_MAS, targets, strict=True)
    names = {"a": "a", "r": "reference"}
    exposures = []
    for i, (place, target) in enumerate(each):
        one = visit(f"e{i}", 2.0 * seconds * i, 70, names[target], seconds)
        pointing = replace(one.pointing, offset_mas=jnp.array(place))
        exposures.append(replace(one, pointing=pointing))
    return tuple(exposures)


def image_of(leftover, exposures, observatory=None):
    """Return the patterns that a law makes of a leftover."""
    observatory = observatory or telescope(n=9)
    return law(SKY, observatory, exposures, image=leftover).pixels.image


@pytest.mark.medium(reason="a law of five exposures")
def test_the_size_and_the_table_are_those_by_hand():
    """Fails if a share, a correlation or a followed number goes to the wrong place.

    Two stars share a pattern to 0.6. What follows the pointing is at most 7 times the
    leftover for one lambda/D of the wider mirror, and what follows a warmth is half as
    large as the leftover itself for each degree. The
    detector sits beside the axis, so the star and the planet lie elsewhere on it, and
    the pixels near the planet hold its brightest one. The mirror is wider than its
    drawing, and all distances are angles on the sky.
    """
    exposures = dithered("aarra")
    names = [e.identity for e in exposures]
    warm = dict(zip(names, (1.0, 2.0, -1.0, 4.0, 6.0), strict=True))
    follows = "pointing", Follows(warm, width=0.5)
    shift, wider = np.array([-0.06, -0.04]), 1.25
    observatory = telescope(n=9)
    observatory = eqx.tree_at(
        lambda o: (o.instruments["band"].pose, o.telescope),
        replace(observatory, settings={}),
        (
            Pose(shift),
            replace(observatory.telescope, area_m2=None, diameter_m=wider * 6.5),
        ),
        is_leaf=lambda x: x is None,
    )
    light = Leftover(names, SHARE, 1e-9, NEAR, common=0.6, follows=follows)
    joint = law(SKY, observatory, exposures, image=light)
    seen, close = joint.pixels.image, joint.near(iter([(0.0, 0.22, 0.06)]))

    x, y = observatory.detectors["array"].grid.coordinates()
    x, y = (x - shift[0]) / wider, (y - shift[1]) / wider
    for i, exposure in enumerate(exposures):
        ready = prepare(SKY, observatory, exposure)
        light = collect(ready)
        star = np.asarray(light.charge.data[0])
        right, up = PLACES_MAS[i]
        far = np.hypot(x - 1e-3 * right, y - 1e-3 * up)
        share = np.interp(far, [0.05, 0.3], [0.1, 0.02])
        size = share * gaussian_filter(star, 2, mode="nearest")
        wanted = size + 1e-9 * light.starlight_e
        np.testing.assert_allclose(seen.size[i], wanted, rtol=1e-9)
        planet = np.asarray(light.charge.data[1])
        assert exposure.target != "a" or close[i].ravel()[planet.argmax()]

    np.testing.assert_array_equal(seen.grain.kernel, NEAR.kernel)
    star = np.array([0, 0, 1, 1, 0])
    both = seen.loads[:, :2] @ seen.loads[:, :2].T
    np.testing.assert_allclose(both, np.where(star[:, None] == star, 1, 0.6))
    degrees = np.array([1.0, 2, -1, 4, 6])
    mean = np.array([3.0, 1.5])[star]
    each = 0.5 * np.eye(2)[star] * (degrees - mean)[:, None]
    np.testing.assert_allclose(seen.loads[:, 2:], each, atol=1e-12)
    places = np.array(PLACES_MAS) * 1e-3
    middle = np.stack([places[star == k].mean(axis=0) for k in (0, 1)])[star]
    x, y = (places - middle).T
    square = np.stack((x * x, x * y, y * y), axis=1)
    of_star = np.stack([square[star == k].mean(axis=0) for k in (0, 1)])[star]
    number = np.column_stack((x, y, square - of_star))
    each = np.eye(2)[star][:, :, None] * number[:, None]
    weights = np.asarray(NEAR.kernel)
    most = weights.sum() / np.linalg.norm(weights)
    limit = 7 / (LOD_ARCSEC / wider)
    table = most * each * [limit, limit, limit**2, limit**2, limit**2]
    np.testing.assert_allclose(seen.ungrained, table.reshape(5, 10), atol=1e-12)
    assert seen.free is None
    free = image_of(Leftover(names, SHARE, common=0.6, follows=ANY), exposures).free
    np.testing.assert_allclose(free, each.reshape(5, 10), atol=1e-15)
    sized = Leftover(names[:1] + names[1:2] + names[4:], follows=WIDE, floor=1.0)
    three = image_of(sized, [exposures[i] for i in (0, 1, 4)])
    power = np.array([50.0, 50, 2500, 2500, 2500])
    np.testing.assert_allclose(three.loads[:, 1:], power * number[star == 0])

    # Exposures at one place have a rounded mean, which is no change of the pointing.
    three = [visit(f"e{i}", 2e3 * i, 70) for i in range(3)]
    for right in (3.0, -13.7, -15.4, 11.3):
        place = replace(three[0].pointing, offset_mas=jnp.array([right, 0.0]))
        at = [replace(e, pointing=place) for e in three]
        for follows in ("pointing", ANY):
            still = Leftover(names[:3], 0.1, follows=follows)
            assert image_of(still, at).is_one

    def whole(mas):
        place = replace(three[0].pointing, offset_mas=mas)
        one = replace(three[0], pointing=place)
        return image_of(Leftover(names[:1], SHARE), [one]).size.sum()

    # A distance of zero, from a star on the middle of a pixel, has a slope too.
    assert np.all(np.isfinite(jax.grad(whole)(jnp.zeros(2))))


def grained(grain, size):
    """Return a pattern on a square frame for each of its unknowns, as columns."""
    if grain is None:
        return np.eye(size * size)
    white = jnp.eye(size * size).reshape(-1, size, size)
    return np.asarray(grain.on((size, size)).spread(white)).reshape(size**2, -1).T


def written_out(joint, tables):
    """Return the covariance of all pixels of a law, for patterns by hand.

    ``tables`` has pairs of the exposures by patterns, and the grain that they have.
    """
    pixels = joint.pixels
    count, n, _ = pixels.mean.shape
    lines = np.zeros((*pixels.mean.shape, len(pixels.belief.names)))
    for e, reads in enumerate(pixels.reads):
        for k, name in enumerate(reads):
            lines[e, ..., name] += pixels.response[e, ..., k]
    root = lines.reshape(count * n * n, -1) @ np.asarray(pixels.belief.root)
    size = np.asarray(pixels.image.size)
    wide, margin = size.shape[1], (size.shape[1] - n) // 2
    size, spread = size.reshape(count, -1), np.eye(n * n)
    if pixels.noise.kernel is not None:
        y, x = np.divmod(np.arange(wide * wide), wide)
        rows, columns = np.divmod(np.arange(n * n), n)
        a, b = rows[:, None] + margin - y + 1, columns[:, None] + margin - x + 1
        near = (abs(a - 1) < 2) & (abs(b - 1) < 2)
        spread = np.where(near, np.asarray(pixels.noise.kernel)[a * near, b * near], 0)
    dense = np.diag(np.ravel(pixels.noise.after)) + root @ root.T
    for e in range(count):
        at = slice(e * n * n, (e + 1) * n * n)
        before = np.ravel(pixels.noise.before[e])
        dense[at, at] += (spread * before) @ spread.T
    for table, grain in tables:
        one = grained(grain, wide)
        for load in np.asarray(table).T:
            each = zip(size, load, strict=True)
            light = np.vstack([spread @ (at * s[:, None] * one) for s, at in each])
            dense += light @ light.T
    return dense


def by_hand(exposures):
    """Return the steps of the pointing and their products, from their means."""
    x, y = np.array([e.pointing.offset_mas for e in exposures]).T * 1e-3
    x, y = x - x.mean(), y - y.mean()
    products = np.stack((x * x, x * y, y * y), axis=1)
    return np.column_stack((x, y, products - products.mean(axis=0)))


def is_the_dense_law(joint, dense, kept=None):
    """Compare the score of a drawn record, and a solve, with a matrix written out."""
    pixels = joint.pixels
    kept = np.eye(len(dense)) if kept is None else kept
    inner = kept @ dense @ kept.T
    data = joint.sample(jax.random.key(0))[0]
    miss = np.ravel(jnp.stack([f.data for f in data]) - pixels.center)
    planet = np.random.default_rng(0).normal(size=(len(dense), 1))
    wanted = kept.T @ np.linalg.solve(inner, kept @ np.column_stack((miss, planet)))
    log_prob = -0.5 * miss @ wanted[:, 0]
    log_prob -= 0.5 * np.linalg.slogdet(2 * np.pi * inner)[1]
    scored = pixels.given(*joint.ordered(data))
    tol = 1e-9 if pixels.noise.kernel is None else 1e-5
    np.testing.assert_allclose(scored.log_prob, log_prob, rtol=tol)
    found = scored.solve(jnp.asarray(planet).reshape(*pixels.mean.shape, 1))
    scale = np.abs(wanted[:, 1]).max()
    np.testing.assert_allclose(np.ravel(found), wanted[:, 1], 0, 10 * tol * scale)


@pytest.mark.medium(reason="laws of two, three and five exposures")
@pytest.mark.parametrize("count", [2, 3, 5])
def test_a_dither_of_any_size_leaves_one_sum_of_the_exposures(count):
    """The law is then that of the one image that no pattern can change.

    The pointing has five patterns, as many as the exposures or more, so they make any
    difference between them. The dense law here is that of the sum over the exposures
    of each pixel, each by one over the size of its leftover. Fails if a pattern that
    others make already is counted, or the products of the steps are left out for five.
    """
    exposures, observatory = dithered()[:count], telescope(n=5)
    names = [e.identity for e in exposures]
    image = Leftover(names, SHARE, 1e-9, NEAR, follows=ANY)
    joint = law(SKY, observatory, exposures, image=image)
    dense = written_out(joint, [(np.ones((count, 1)), NEAR)])
    size = np.asarray(joint.pixels.image.size).reshape(count, -1)
    kept = (1 / size) / np.linalg.norm(1 / size, axis=0)
    kept = np.concatenate([np.diag(each) for each in kept], axis=1)
    is_the_dense_law(joint, dense, kept)


@pytest.mark.medium(reason="laws of three exposures, with and without coupled pixels")
@pytest.mark.parametrize("pixels", ["alone", "without a grain", "coupled"])
def test_a_dither_that_nobody_spoke_of_has_a_limit(pixels):
    """The law of a leftover that says nothing of the pointing is that written out.

    Light changes by up to 7 times itself for a step of one lambda/D, and by 49 times
    for its square. With a grain each pixel changes for itself, by the most that near
    ones can add up to. Coupled pixels are in one matrix with the grain anyway, and
    take the change with it. Fails if a dither is followed only on request, if a limit
    goes to the wrong product, or if coupled pixels refuse it.
    """
    exposures = dithered()[:3]
    names = [e.identity for e in exposures]
    grain = None if pixels == "without a grain" else NEAR
    observatory = telescope(n=5, coupled=pixels == "coupled")
    image = Leftover(names, SHARE, 1e-9, grain)
    joint = law(SKY, observatory, exposures, image=image)
    limit = 7 / LOD_ARCSEC
    changes = by_hand(exposures) * [limit, limit, limit**2, limit**2, limit**2]
    if pixels == "alone":
        weights = np.asarray(NEAR.kernel)
        changes, grain = changes * weights.sum() / np.linalg.norm(weights), None
    # Whoever asks how well frames fit has to know what is a limit and no light.
    assert (joint.pixels.image.ungrained is None) == (pixels == "coupled")
    tables = [(np.ones((3, 1)), image.grain), (changes, grain)]
    is_the_dense_law(joint, written_out(joint, tables))


@pytest.mark.medium(reason="two simulated visits of two exposures")
def test_a_simulated_dither_does_not_hold_the_limit():
    """Fails if frames get the most light that could follow the pointing."""
    exposures, observatory = dithered()[:2], telescope(n=9)
    names = [e.identity for e in exposures]
    told, still = (Leftover(names, SHARE, follows=x) for x in (None, ()))
    key = jax.random.key(1)
    drawn = [simulate(SKY, observatory, exposures, key, image=x) for x in (told, still)]
    for one, other in zip(*drawn, strict=True):
        np.testing.assert_array_equal(one.data, other.data)


@pytest.mark.medium(reason="two laws of three exposures, and scores of 40 draws")
def test_a_limit_is_not_expected_in_a_good_visit():
    """Fails if a good visit with a dither is expected to hold light up to the limit.

    The frames hold no light that follows the pointing. Their misfit scatters by one
    about zero, so the mean over 40 is within 0.5. Where the limit counts it is about
    -5 for these steps of 0.3 lambda/D, and a fault has to be that much larger to be
    told.
    """
    observatory, exposures = telescope(n=9), []
    for one in dithered()[:3]:
        far = replace(one.pointing, offset_mas=3 * one.pointing.offset_mas)
        exposures.append(replace(one, pointing=far))
    names = [e.identity for e in exposures]
    told, still = (Leftover(names, SHARE, follows=x) for x in (None, ()))
    joint, plain = (law(SKY, observatory, exposures, image=x) for x in (told, still))

    def misfit(key):
        return joint.given(plain.sample(key)[0])[0].misfit

    seen = jax.lax.map(misfit, jax.random.split(jax.random.key(0), 40))
    assert abs(float(seen.mean())) < 0.5 and 0.6 < float(seen.std()) < 1.5


@pytest.mark.medium(reason="laws of two exposures, and two that are compiled")
def test_a_step_of_next_to_nothing_takes_nothing_from_a_planet():
    """Two rolls 1e-3 mas apart know a planet as well as two at one place.

    A step of 1 mas costs some of it, and any size of the change nearly all. Fails if
    the default has no limit, or none that goes with the step. A roll about the star is
    no step, and in a compiled law, where no place is known, it changes no number.
    """
    rolled = [visit(f"e{i}", 6e6 * i, 40.0 * i, seconds=3e6) for i in range(2)]
    names, observatory = [e.identity for e in rolled], telescope(n=13)

    def moved(mas):
        steps = [jnp.array([mas * i, 0.0]) for i in range(2)]
        at = [
            replace(e, pointing=replace(e.pointing, offset_mas=step))
            for e, step in zip(rolled, steps, strict=True)
        ]
        return tuple(at)

    def error(exposures, follows="pointing"):
        image = Leftover(names, SHARE, 0, NEAR, follows=follows)
        joint = law(SKY, observatory, exposures, image=image)
        planet = [
            collect(prepare(SKY, observatory, e)).charge.data[1] for e in exposures
        ]
        planet = jnp.stack(planet)[..., None]
        back = joint.pixels.given(joint.pixels.center, 0).solve(planet)
        return jnp.sum(back * planet) ** -0.5

    none, tiny, some = (error(moved(mas)) for mas in (0.0, 1e-3, 1.0))
    np.testing.assert_allclose(error(rolled), none, rtol=1e-9)
    np.testing.assert_allclose(tiny, none, rtol=0.01)
    assert 2 * none < some < 0.5 * error(moved(1.0), ANY)
    assert error(moved(1e-3), ANY) > 10 * none
    np.testing.assert_allclose(eqx.filter_jit(error)(moved(0.0)), none, rtol=1e-9)
    assert error(moved(1.0), ()) < 1.1 * none


@pytest.mark.parametrize("dark_ring", [0.0, 0.12])
def test_light_without_the_grain_can_hold_all_that_has_it(dark_ring):
    """No sum over pixels varies more under a grain than in the limit without it.

    Fails if the limit is that of one pixel, which is a quarter of it here.
    """
    square = np.sum(np.mgrid[-5:6, -5:6] ** 2, axis=0)
    grain = Grain(np.exp(-0.5 * square / 1.5**2) * (1 - dark_ring * square))
    one = grained(grain, 17)
    most = np.linalg.eigvalsh(one @ one.T)[-1] ** 0.5
    assert 0.9 < most / _most_together(grain, (17, 17)) <= 1


@pytest.mark.medium(reason="laws of one and of two exposures")
def test_a_reference_that_shows_part_of_the_pattern_is_no_second_view():
    """Fails if a star that shares nothing takes the mark off one roll of the target."""
    exposures = dithered("arrrr")[:2]
    names = [e.identity for e in exposures]

    def turned(common, exposures=exposures):
        image = Leftover(names, SHARE, common=common)
        return law(SKY, telescope(n=5), exposures, image=image).turned

    assert turned(0.0) == turned(0.6) == 0.0
    assert turned(1.0) == np.inf
    rolled = replace(exposures[1], target="a", pointing=Pointing(130.0))
    np.testing.assert_allclose(turned(None, (exposures[0], rolled)), 1.0)


@pytest.mark.medium(reason="a law of two exposures")
def test_a_roll_without_data_is_no_second_view():
    """Fails if an exposure that was thrown away takes the mark off one roll."""
    exposures = dithered()[:2]
    exposures = exposures[0], replace(exposures[1], pointing=Pointing(130.0))
    joint = law(SKY, telescope(n=5), exposures, image=Leftover(["e0", "e1"], SHARE))
    frames, _ = joint.sample(jax.random.key(0))
    assert not joint.given(frames)[0].one_view
    lost = replace(frames[1], status=jnp.full((5, 5), REJECTED))
    score = joint.given((frames[0], lost))[0]
    assert score.one_view and score.status & MISFIT_LEFT_OUT


@pytest.mark.medium(reason="laws of two and of three exposures")
@pytest.mark.parametrize("width", [None, np.inf], ids=["limit", "unknown"])
def test_an_exposure_without_data_moves_nothing(width):
    """Fails if the place of the star in a rejected exposure counts in its mean place.

    Two exposures stand 0.08 lambda/D apart, and one of which every pixel is rejected 3
    lambda/D away. The score has to be that of the two alone: it was off by 1e2 to 1e6.
    Tolerance basis: floating point, a sum over 50 pixels.
    """
    first, second, third = dithered()[:3]
    away = replace(third.pointing, offset_mas=jnp.array([300.0, 0.0]))
    exposures = first, second, replace(third, pointing=away)

    def joint(some):
        names = [one.identity for one in some]
        follows = Follows("pointing", width=width)
        image = Leftover(names, SHARE, follows=follows)
        return law(SKY, telescope(n=5), some, image=image)

    two, three = joint(exposures[:2]), joint(exposures)
    frames, _ = two.sample(jax.random.key(0))
    due = two.given(frames)[0]
    lost = Frame("e2", jnp.zeros((5, 5)), REJECTED)
    for given in (lambda *x: three.given(x), eqx.filter_jit(lambda *x: three.given(x))):
        found = given(*frames, lost)[0]
        for each in ("log_prob", "chi_square", "misfit"):
            value = getattr(due, each)
            np.testing.assert_allclose(getattr(found, each), value, rtol=1e-9)


def followed(numbers, live_time_s, stars, width):
    """Return the loads on what follows a number of each exposure, pixels aside."""
    values = {f"e{i}": number for i, number in enumerate(numbers)}
    follows = Follows(values, width=width)
    image = Leftover(tuple(values), SHARE, common=0.0, follows=follows)
    u = jnp.ones((len(numbers), 1, 1))
    where, time_s = jnp.ones((len(numbers), 2)), jnp.array(live_time_s)
    light = LeftoverLight(
        image, u, u.ravel(), u, u, where, time_s, tuple(values), stars
    )
    return light.patterns().loads[:, -1]


def test_roundoff_is_local_to_the_star():
    """Fails if one large value erases the other star's measured variation."""
    loads = followed([1e6, 1e-11, 0.0], [9.0, 2.0, 2.0], (0, 1, 1), 1e12)
    np.testing.assert_allclose(loads, [0.0, 5.0, -5.0], rtol=1e-13)


def test_an_exposure_follows_a_number_as_its_parts_do():
    """Fails if one long exposure and the short ones that make it up differ.

    With a plain mean over the exposures the error of a planet beside a dither of 0.3
    lambda/D was 2.7 times larger if one of two exposures was written as eight.
    """
    whole = followed([1.0, 3.0], [30.0, 10.0], (0, 0), 1.0)
    parts = followed([1.0, 1.0, 1.0, 3.0], [5.0, 15.0, 10.0, 10.0], (0,) * 4, 1.0)
    np.testing.assert_allclose(whole, [-0.5, 1.5], rtol=1e-13)
    np.testing.assert_allclose(parts, [-0.5, -0.5, -0.5, 1.5], rtol=1e-13)


def made(share=0.1, count=4, n=24):
    """Return a law of bright exposures with a leftover, and planets to ask it about.

    Each exposure has its own faint noise. One value scales the starlight. The planets
    are spots as wide as the grain, which move with the pointing.
    """
    rows, columns = np.mgrid[:n, :n] - (n - 1) / 2
    far = np.hypot(rows, columns)
    star = np.broadcast_to(1e4 * np.exp(-far / 8), (count, n, n))
    pointing = np.random.default_rng(0).normal(size=(count, 2))
    pointing = pointing - pointing.mean(axis=0)
    names = tuple(f"e{i}" for i in range(count))
    noise = GridNoise(jnp.asarray(star), jnp.full(star.shape, 9.0))
    belief = Gaussian(("star",), jnp.zeros(1), jnp.eye(1) * 0.1)
    image = Patterns(share * star, None, pointing, NEAR)
    status = jnp.zeros(star.shape, jnp.int32)
    reads = ((0,),) * count
    pixels = SetLaw(star, status, noise, image, star[..., None], belief, reads)
    planets = [
        np.exp(-0.5 * ((rows - y - 0.1 * p[1]) ** 2 + (columns - x - 0.1 * p[0]) ** 2))
        for y, x in ((3, 0), (0, 5), (-4, -4), (7, 2))
        for p in pointing
    ]
    planets = np.reshape(planets, (4, count, n, n))
    return names, pixels, np.moveaxis(planets, 0, -1), pointing, far


@pytest.mark.medium(reason="scores of 1,000 draws under four laws")
def test_the_error_of_a_planet_holds_on_frames_of_the_law():
    """The flux of planets that are not there scatters as it is quoted, to 0.05.

    1,000 draws, four planets. Without the grain, without what follows the pointing, or
    with a pattern that is counted twice, the ratio is off by more than that.
    """
    _, pixels, planets, pointing, _ = made()
    image = pixels.image
    # What follows the pointing has no size in the law, so the draws get some.
    keys = jax.random.split(jax.random.key(0), 1000)
    more = replace(image, loads=np.column_stack([np.ones(4), 0.3 * pointing]))
    truth = replace(pixels, image=replace(more, free=None))
    drawn = jax.lax.map(truth.sample, keys, batch_size=100)

    def ratio(image):
        scored = replace(pixels, image=image).given(drawn[0], pixels.status)
        back = scored.solve(jnp.asarray(planets))
        information = jnp.sum(back * planets, axis=(0, 1, 2))
        flux = jnp.einsum("neyx,eyxp->np", drawn - pixels.center, back) / information
        return np.sqrt(np.mean(np.asarray(flux**2 * information)))

    ratios = {
        "as it is": ratio(image),
        "no grain": ratio(replace(image, grain=None)),
        "still": ratio(replace(image, free=None)),
        "twice": ratio(replace(image, loads=np.ones((4, 2)))),
    }
    print(ratios)
    assert abs(ratios.pop("as it is") - 1) < 0.05
    assert all(abs(each - 1) > 0.1 for each in ratios.values())


@pytest.mark.medium(reason="six turns of learning on five exposures")
def test_learning_finds_the_light_that_was_drawn():
    """Learning gives the size and the grain back, and knows where they are from.

    Learning starts from white noise of one share, 1,000 below the truth in log density,
    and has to end about as high as the truth. The stamp of the star shows some 10
    independent values of the light, so the shares and the correlations are known to a
    quarter. A share at 3 arcsec has no pixel, so it stays, and ends nothing. A planet
    that is far brighter than the star is left out by its place. Light changes with the
    pointing as real optics have it, a third of what a law allows for. Fails if a share
    or a scale stays where it started, as it does if that limit counts as a size, if
    pixels that are not known or are left out count, or if the learned numbers may judge
    a planet whose light is in them.
    """
    exposures = dithered(seconds=3e5)  # so that the light is above the noise all over
    observatory = telescope(n=33)
    names = [e.identity for e in exposures]
    fine = Grain(np.exp(-0.5 * np.hypot(*np.mgrid[-4:5, -4:5]) ** 2 / 0.8**2))
    moves = Follows("pointing", width=2.4 / LOD_ARCSEC)
    truth = Leftover(names, Share([0.1, 0.5], [0.1, 0.4]), 0, fine, None, moves)
    share = Share([0.1, 0.5, 1.5, 3.0], [0.05, 0.05, 0.05, 0.07])
    start = Leftover(names, share)

    def of(leftover):
        return law(SKY, observatory, exposures, image=leftover)

    real = of(truth)
    frames, _ = real.sample(jax.random.key(1))
    place = 0.0, 0.22, 0.12  # the planet of this star is 0.22 arcsec north
    places, near = [(0.3, 0.0, 0.05), place], real.near([place])
    bright = [
        replace(f, data=f.data + 10 * f.data.max() * at)
        for f, at in zip(frames, near, strict=True)
    ]
    told = learn_leftover(of(start), bright, places)
    ratio = told.share.values[:2] / truth.share.values
    found, wanted = (
        [one.on((33, 33)).alike(step)[16, 16] for step in ((0, 1), (2, 0))]
        for one in (told.grain, fine)
    )

    better, right = (
        of(replace(one, follows=ANY)).given(frames)[0].log_prob for one in (told, truth)
    )
    assert better > right - 25
    assert np.all((ratio > 0.5) & (ratio < 2)) and told.share.values[3] == 0.07
    np.testing.assert_allclose(found, wanted, atol=0.25)
    assert told.share.learned_from == tuple(names)
    assert told.share.left_out == tuple(places)
    # Without its place the light of this planet was in the numbers.
    with pytest.raises(ValueError, match=r"'e0'.*planet 0 of 'a'"):
        of(replace(told, share=replace(told.share, left_out=())))
    planet = collect(prepare(SKY, observatory, exposures[1])).charge.data[1]
    assert near[1].ravel()[jnp.argmax(planet)]
    np.testing.assert_allclose(near.sum(axis=(1, 2)), np.pi * 2.4**2, atol=5)


@pytest.mark.medium(reason="a few turns of learning on four exposures")
@pytest.mark.parametrize("coupled", [False, True])
def test_learning_hears_every_star(coupled):
    """Fails if the light of one star alone is learned, or coupled pixels break it.

    Two stars leave 0.02 and 0.08 of their light. One share for both is most likely
    near the root of the mean square, 0.058, wherever learning starts.
    """
    sky = {"a": system(3e8, 0.0), "b": system(3e8, 0.0)}
    exposures = [visit(f"{t}{i}", 4e3 * i, 40 * i, t) for i, t in enumerate("aabb")]
    names = [e.identity for e in exposures]
    observatory = telescope(n=13, sigma_nm=0.01, coupled=coupled)
    truth = Leftover(names[:2], share=0.02), Leftover(names[2:], share=0.08)
    key = jax.random.key(0)
    frames = simulate(sky, observatory, exposures, key, image=truth, windows=2)
    start = Leftover(names, share=0.02, common=0)
    told = learn_leftover(law(sky, observatory, exposures, image=start), frames)
    np.testing.assert_allclose(told.share.values, 0.058, rtol=0.2)


@pytest.mark.medium(reason="a law of two exposures beside the refusals")
def test_what_makes_no_sense_is_refused():
    """Fails if a leftover without a size, or without what it follows, gives numbers."""
    exposures = dithered("aarra")
    names = [e.identity for e in exposures]

    def refused(match, *sizes, **options):
        with pytest.raises(ValueError, match=match):
            image_of(Leftover(names, *sizes, **options), exposures)

    refused("say how large the leftover light is")
    refused("floor of a leftover is a standard deviation", 0.1, -1.0)
    refused("floor of a leftover is a standard deviation", 0.1, np.nan)
    refused("Say how far their patterns go together", 0.1)
    refused("common is a correlation of 2 patterns", 0.1, common=1.1)
    # Three patterns cannot all be opposite to each other.
    three = [replace(e, target=t) for e, t in zip(exposures, "abcab", strict=True)]
    with pytest.raises(ValueError, match=r"of 3 patterns, above -0\.5"):
        light_of(Leftover(names, 0.1, common=-0.6), three, None, None, None, None)
    refused("follows 'pointing' or numbers", 0.1, common=1, follows="warmth")
    refused(r"\['e1', 'e2'", 0.1, common=1, follows=Follows({"e0": 1.0}))
    with pytest.raises(ValueError, match="needs a width above 0"):
        Follows("pointing", width=0.0)
    with pytest.raises(ValueError, match="rising distances"):
        Share([0.3, 0.1], [0.1, 0.1])
    with pytest.raises(ValueError, match="no value below 0"):
        Share([0.1, 0.3], [0.1, np.nan])
    joint = law(SKY, telescope(n=5), exposures[:2], image=Leftover(names[:2], floor=1))
    with pytest.raises(ValueError, match="leftover with a share"):
        learn_leftover(joint, [])
    none = Leftover(names[:2], share=Share([0.1, 0.3], [0.1, 0.0]), common=1)
    joint = law(SKY, telescope(n=5), exposures[:2], image=none)
    with pytest.raises(ValueError, match="a share of 0 stays 0"):
        learn_leftover(joint, [])
