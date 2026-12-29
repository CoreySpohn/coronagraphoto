"""Light that the optics do not predict: how large it is, what is shared, and learning.

The laws are small and made by hand where a number is compared, and from the camera
where the question is what a user gets.
"""

from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import MISFIT_LEFT_OUT, REJECTED
from optixstuff import Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Transmission
from priorities import Gaussian, Grain, GridNoise, PatternPart, Patterns, SetLaw
from scipy.ndimage import gaussian_filter

from coronagraphoto import learn_hyperparameters
from coronagraphoto._leftover_light import LeftoverLight, _slope, light_of
from coronagraphoto.exposure import Frame, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import (
    PICTURE,
    EvenLight,
    Follows,
    Leftover,
    ModelErrors,
    PixelErrors,
    Share,
    Speckles,
)
from coronagraphoto.observation import collect
from coronagraphoto.visit import law
from tests.test_visit import BAND, SKY, system, telescope, visit

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")

SHARE = Share([0.05, 0.3], [0.1, 0.02])
NEAR = Grain.from_width(1.7)
# The whole sum of a grain, and of a wide one no more than all pixels of a frame of 81.
MOST = np.sum(np.exp(-0.5 * np.arange(-20, 21) ** 2 / 1.7**2)) ** 2
MOST_WIDE = np.sum(np.exp(-0.5 * np.arange(-30, 31) ** 2 / 3.1**2)) ** 2
SOME = Speckles(SHARE, NEAR), EvenLight(1e-9, NEAR)
NEVER = ModelErrors(SHARE)  # no two pixels go together
WIDE = Follows("pointing", width=50.0)
ANY = Follows("pointing", width=np.inf)
LOD_ARCSEC = 3305e-9 / 6.5 * 648000 / np.pi  # of the toy, on the sky
PLACES_MAS = [[0.0, 0.0], [8.0, 0.0], [0.0, 10.0], [-5.0, 4.0], [3.0, -9.0]]


def learned(joint, frames, without=()):
    """Return the leftover that was learned, and the errors of the numbers by part."""
    found = learn_hyperparameters(joint, frames, without)
    assert found.wavefront_error is None
    return found.leftover, tuple(found.errors.values())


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
    """Fails if a size, a correlation or a followed number goes to the wrong place.

    Each part has another grain here, so a part with the size or the grain of another
    one gives other links.

    One pattern stands beside the light of all exposures of a star together, and is in
    each as bright as the smoothed light there. The variances of the parts add up, and a
    pattern takes their mean over the exposures for how near pixels go together. Two
    stars share a pattern to 0.6. What follows the pointing is at most 7 times the
    leftover for one lambda/D of the wider mirror, and what follows a warmth is half as
    large as the leftover itself for each degree. The detector sits beside the axis, so
    the star and the planet lie elsewhere on it, and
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
    wide = Grain.from_width(3.1)
    parts = *SOME, ModelErrors(0.03, wide), PixelErrors(0.01, 0.02)
    leftover = Leftover(names, parts, common=0.6, follows=follows)
    joint = law(SKY, observatory, exposures, image=leftover)
    seen, close = joint.pixels.image, joint.near(iter([(0.0, 0.22, 0.06)]))

    x, y = observatory.detectors["array"].grid.coordinates()
    x, y = (x - shift[0]) / wider, (y - shift[1]) / wider
    lights = [collect(prepare(SKY, observatory, one)) for one in exposures]
    smooth = partial(gaussian_filter, sigma=2, mode="nearest")
    each = []
    for i, (exposure, light) in enumerate(zip(exposures, lights, strict=True)):
        whole = sum(
            np.asarray(one.charge.data[0])
            for one, other in zip(lights, exposures, strict=True)
            if other.target == exposure.target
        )
        star = whole * smooth(np.asarray(light.charge.data[0])) / smooth(whole)
        right, up = PLACES_MAS[i]
        far = np.hypot(x - 1e-3 * right, y - 1e-3 * up)
        share = np.exp(np.interp(far, [0.05, 0.3], np.log([0.1, 0.02])))
        around = smooth(star)
        steep = np.hypot(*(_slope(star[None], axis)[0] for axis in (1, 2)))
        even = np.full(star.shape, 1e-9 * light.starlight_e)
        own = np.hypot(0.01 * star, 0.02 * steep)
        beside, alone = share * np.sqrt(star * around), share**2 / 2 * around
        each.append([np.hypot(beside, alone), even, 0.03 * around, own])
        wanted = np.linalg.norm(each[i], axis=0)
        np.testing.assert_allclose(seen.size[i], wanted, rtol=1e-9)
        planet = np.asarray(light.charge.data[1])
        assert exposure.target != "a" or close[i].ravel()[planet.argmax()]

    size = np.linalg.norm(each, axis=0)
    of_all = np.linalg.norm(size, axis=0)
    shares = (size / of_all).reshape(4, -1)
    links = sum(
        share[:, None] * share * together(9, width)
        for share, width in zip(shares, (1.7, 1.7, 3.1, None), strict=True)
    )
    found = jax.vmap(seen.links().row)(jnp.arange(81)).reshape(81, 81)
    np.testing.assert_allclose(found, links, atol=1e-7)
    star = np.array([0, 0, 1, 1, 0])
    # The reference star comes first, but the columns still name the same stars.
    order = [2, 3, 0, 1, 4]
    other = image_of(leftover, [exposures[i] for i in order], observatory)
    np.testing.assert_allclose(other.loads, np.asarray(seen.loads)[order], atol=1e-12)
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
    limit = 7 / (LOD_ARCSEC / wider)
    table = (each * [limit, limit, limit**2, limit**2, limit**2]).reshape(5, 10)
    square = size**2
    most = np.sqrt(
        np.sum(square[:2], axis=0) * MOST + square[2] * MOST_WIDE + square[3]
    )
    wanted = table[:, :, None, None] * (seen.size * most / of_all)[:, None]
    np.testing.assert_allclose(seen.limits, wanted, atol=1e-7 * wanted.max())
    assert seen.free is None
    free = image_of(Leftover(names, NEVER, common=0.6, follows=ANY), exposures).free
    np.testing.assert_allclose(free, each.reshape(5, 10), atol=1e-15)
    some = names[:1] + names[1:2] + names[4:]
    sized = Leftover(some, EvenLight(1.0), follows=WIDE)
    three = image_of(sized, [exposures[i] for i in (0, 1, 4)])
    power = np.array([50.0, 50, 2500, 2500, 2500])
    np.testing.assert_allclose(three.loads[:, 1:], power * number[star == 0])

    # Exposures at one place have a rounded mean, which is no change of the pointing.
    three = [visit(f"e{i}", 2e3 * i, 70) for i in range(3)]
    for right in (3.0, -13.7, -15.4, 11.3):
        place = replace(three[0].pointing, offset_mas=jnp.array([right, 0.0]))
        at = [replace(e, pointing=place) for e in three]
        for follows in ("pointing", ANY):
            still = Leftover(names[:3], NEVER, follows=follows)
            assert image_of(still, at).is_one

    def whole(mas):
        place = replace(three[0].pointing, offset_mas=mas)
        one = replace(three[0], pointing=place)
        return image_of(Leftover(names[:1], Speckles(SHARE, NEAR)), [one]).size.sum()

    # A distance of zero, from a star on the middle of a pixel, has a slope too.
    assert np.all(np.isfinite(jax.grad(whole)(jnp.zeros(2))))


def together(size, width):
    """Return the correlation of the pixels of a square frame, None for no two."""
    y, x = np.divmod(np.arange(size**2), size)
    square = (y[:, None] - y) ** 2 + (x[:, None] - x) ** 2
    return 1.0 * (square == 0) if width is None else np.exp(-0.5 * square / width**2)


def links_of(joint, width):
    """Return the links of a pattern whose parts all have a grain of one width."""
    sizes = np.stack([np.ravel(part.size) for part in joint.pixels.image.parts])
    shares = sizes / np.linalg.norm(sizes, axis=0)
    return shares.T @ shares * together(joint.pixels.image.size.shape[1], width)


def written_out(joint, tables):
    """Return the covariance of all pixels of a law, for patterns by hand.

    ``tables`` has pairs of the exposures by patterns, and the links of their pixels.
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
    for table, links in tables:
        for load in np.asarray(table).T:
            each = zip(size, load, strict=True)
            light = np.vstack([spread * s * at for s, at in each])
            dense += light @ links @ light.T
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
    image = Leftover(names, SOME, follows=ANY)
    joint = law(SKY, observatory, exposures, image=image)
    dense = written_out(joint, [(np.ones((count, 1)), links_of(joint, 1.7))])
    size = np.asarray(joint.pixels.image.size).reshape(count, -1)
    kept = (1 / size) / np.linalg.norm(1 / size, axis=0)
    kept = np.concatenate([np.diag(each) for each in kept], axis=1)
    is_the_dense_law(joint, dense, kept)


@pytest.mark.medium(reason="laws of three exposures, with and without coupled pixels")
@pytest.mark.parametrize("pixels", ["linked", "alone", "coupled"])
def test_a_dither_that_nobody_spoke_of_has_a_limit(pixels):
    """The law of a leftover that says nothing of the pointing is that written out.

    Light changes by up to 7 times itself for a step of one lambda/D, and by 49 times
    for its square. Where near pixels go together each changes for itself, by the most
    that they can add up to. Coupled pixels are in one matrix with the links anyway, and
    take the change with it. Fails if a dither is followed only on request, if a limit
    goes to the wrong product, or if coupled pixels refuse it.
    """
    exposures = dithered()[:3]
    names = [e.identity for e in exposures]
    observatory = telescope(n=5, coupled=pixels == "coupled")
    image = Leftover(names, NEVER if pixels == "alone" else SOME)
    joint = law(SKY, observatory, exposures, image=image)
    limit = 7 / LOD_ARCSEC
    changes = by_hand(exposures) * [limit, limit, limit**2, limit**2, limit**2]
    wide = joint.pixels.image.size.shape[1]
    links = together(wide, None) if pixels == "alone" else links_of(joint, 1.7)
    own = min(MOST, wide**2) * together(wide, None) if pixels == "linked" else links
    # Whoever asks how well frames fit has to know what is a limit and no light.
    assert (joint.pixels.image.limits is None) == (pixels == "coupled")
    tables = [(np.ones((3, 1)), links), (changes, own)]
    is_the_dense_law(joint, written_out(joint, tables))


@pytest.mark.medium(reason="two simulated visits of two exposures")
def test_a_simulated_dither_does_not_hold_the_limit():
    """Fails if frames get the most light that could follow the pointing."""
    exposures, observatory = dithered()[:2], telescope(n=9)
    names = [e.identity for e in exposures]
    told, still = (Leftover(names, NEVER, follows=x) for x in (None, ()))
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
    told, still = (Leftover(names, NEVER, follows=x) for x in (None, ()))
    joint, plain = (law(SKY, observatory, exposures, image=x) for x in (told, still))

    def misfit(key):
        return joint.given(plain.sample(key)[0])[0].misfit

    seen = jax.lax.map(misfit, jax.random.split(jax.random.key(0), 40))
    assert abs(float(seen.mean())) < 0.5 and 0.6 < float(seen.std()) < 1.5


@pytest.mark.medium(reason="laws of two exposures, and two that are compiled")
def test_a_step_of_next_to_nothing_takes_nothing_from_a_planet():
    """Two rolls 1e-3 mas apart know a planet as well as two at one place.

    A step of 1 mas costs some of it, and any size of the change most of it. Fails if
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
        image = Leftover(names, Speckles(SHARE, NEAR), follows=follows)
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
    assert 1.3 * none < some < 0.5 * error(moved(1.0), ANY)
    assert error(moved(1e-3), ANY) > 3 * none
    np.testing.assert_allclose(eqx.filter_jit(error)(moved(0.0)), none, rtol=1e-9)
    assert error(moved(1.0), ()) < 1.1 * none


def test_the_slope_of_the_light_is_that_of_its_waves():
    """Fails if a frame that ends in the middle of the light rings, or an axis is wrong.

    Waves that a mirror at the edges continues have the slopes of their cosines.
    """
    y, x = np.indices((12, 17)) + 0.5
    a, b = np.pi * 3 / 12, np.pi * 5 / 17
    light = 2 + np.cos(a * y) * np.cos(b * x)
    wanted = -a * np.sin(a * y) * np.cos(b * x), -b * np.cos(a * y) * np.sin(b * x)
    for axis, slope in zip((1, 2), wanted, strict=True):
        np.testing.assert_allclose(_slope(light[None], axis)[0], slope, atol=1e-13)


@pytest.mark.medium(reason="laws of one and of two exposures")
def test_a_reference_that_shows_part_of_the_pattern_is_no_second_view():
    """Fails if a star that shares nothing takes the mark off one roll of the target."""
    exposures = dithered("arrrr", seconds=1e5)[:2]
    names = [e.identity for e in exposures]

    def turned(common, exposures=exposures):
        image = Leftover(names, NEVER, common=common)
        return law(SKY, telescope(n=5), exposures, image=image).turned

    assert turned(0.0) == turned(0.6) == 0.0
    assert turned(1.0) == np.inf
    rolled = replace(exposures[1], target="a", pointing=Pointing(130.0))
    np.testing.assert_allclose(turned(None, (exposures[0], rolled)), 1.0)


@pytest.mark.medium(reason="a law of two exposures")
def test_a_roll_without_data_is_no_second_view():
    """Fails if an exposure that was thrown away takes the mark off one roll."""
    exposures = dithered(seconds=1e5)[:2]
    exposures = exposures[0], replace(exposures[1], pointing=Pointing(130.0))
    joint = law(SKY, telescope(n=5), exposures, image=Leftover(["e0", "e1"], NEVER))
    frames, _ = joint.sample(jax.random.key(0))
    assert not joint.given(frames)[0].one_view
    lost = replace(frames[1], status=jnp.full((5, 5), REJECTED))
    score = joint.given((frames[0], lost))[0]
    assert score.one_view and score.status & MISFIT_LEFT_OUT


@pytest.mark.medium(reason="laws of six pairs of exposures, twice")
@pytest.mark.parametrize("second", ["a", "reference"])
def test_a_short_view_leaves_the_mark_of_one_roll(second):
    """Fails if a glance of another roll, or of a reference star, counts as a view.

    The leftover has no links, and the frames have it in speckles. The real error of the
    planet is that of the weights of this law under a law of such speckles, without a
    draw. A mark goes where it is more than 1.2 times the quoted one, and nowhere else.
    """
    observatory, dark = telescope(n=13), SKY | {"a": system(contrast=0.0)}
    marked, ratios = [], []
    for seconds in (4e5, 4e4, 1e4, 4e3, 1e3, 1e2):
        some = visit("e0", 0.0, 70, seconds=4e5), visit("e1", 5e5, 130, second, seconds)

        def of(sky, links, some=some):
            image = Leftover(["e0", "e1"], ModelErrors(0.05, links), common=1)
            return law(sky, observatory, some, image=image)

        lone, real = (of(dark, links) for links in (None, PICTURE))
        planet = np.asarray(of(SKY, None).pixels.mean - lone.pixels.mean)[..., None]
        shape = planet.shape[:-1]
        every = jnp.eye(planet.size).reshape(*shape, -1)
        frames = lone.pixels.mean, lone.pixels.status
        inverse = real.pixels.given(*frames).solve(every).reshape(planet.size, -1)
        weights = np.ravel(lone.pixels.given(*frames).solve(jnp.asarray(planet)))
        quoted = weights @ planet.ravel()
        ratios.append(np.sqrt(weights @ np.linalg.solve(inverse, weights) / quoted))
        marked.append(float(lone.turned_of(["e0"])) == 0)
        assert (lone.turned == 0) == (marked[-1] and second == "a")
    print(np.round(ratios, 2), marked)
    assert min(ratios) < 1.1 and max(ratios) > 2.5
    np.testing.assert_array_equal(marked, np.array(ratios) > 1.2)


MIXED = Speckles(SHARE), EvenLight(1e-9, NEAR), PixelErrors(0.05)


@pytest.mark.medium(reason="laws of two and of three exposures")
@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize(
    ("parts", "width"), [(NEVER, None), (NEVER, np.inf), (MIXED, None)]
)
def test_an_exposure_without_data_moves_nothing(parts, width, last):
    """The score of two exposures is the same with a third one that was thrown away.

    Two exposures stand 0.08 lambda/D apart. The third is before or after them, is nine
    times as long, and its star stands 3 lambda/D away. Fails if it counts in the mean
    place of the star (off by 1e2 to 1e6), in the mean sizes that say how much each part
    has in the links, or if it is the one that shows how near pixels go together.
    Tolerance basis: floating point, a sum over 50 pixels.
    """
    first, second, third = dithered()[:3]
    away = replace(third.pointing, offset_mas=jnp.array([300.0, 0.0]))
    start_s = 1e4 if last else -1e4
    lost = replace(visit("lost", start_s, 70, seconds=9000.0), pointing=away)
    exposures = (first, second, lost) if last else (lost, first, second)

    def joint(some):
        names = [one.identity for one in some]
        image = Leftover(names, parts, follows=Follows("pointing", width=width))
        return law(SKY, telescope(n=5), some, image=image)

    two, three = joint((first, second)), joint(exposures)
    frames, _ = two.sample(jax.random.key(0))
    due = two.given(frames)[0]
    lost = Frame("lost", jnp.zeros((5, 5)), REJECTED)
    for given in (lambda *x: three.given(x), eqx.filter_jit(lambda *x: three.given(x))):
        found = given(*frames, lost)[0]
        for each in ("log_prob", "chi_square", "misfit"):
            value = getattr(due, each)
            np.testing.assert_allclose(getattr(found, each), value, rtol=1e-9)


@pytest.mark.medium(reason="two laws of four exposures")
def test_a_pattern_of_any_size_takes_its_values_out_of_the_misfit():
    """Fails if the chi square of frames counts values that such a pattern fits.

    Four frames are what the law expects, so each value adds one to the chi square that
    noise would give. A pattern that follows a number of each exposure with any size
    fits one of the four values of a pixel, whatever it is.
    """
    exposures = dithered()[:4]
    names = [each.identity for each in exposures]
    warmth = Follows(dict(zip(names, (0.0, 1.0, 3.0, 2.0), strict=True)))
    for follows, left in (((), 4), (warmth, 3)):
        image = Leftover(names, NEVER, follows=follows)
        joint = law(SKY, telescope(n=5), exposures, image=image)
        frames = [
            Frame(name, mean, 0)
            for name, mean in zip(names, joint.pixels.center, strict=True)
        ]
        score, _ = joint.given(frames)
        # The light that the drift scatters changes the noise by a thousandth.
        np.testing.assert_allclose(score.chi_square_mean, left * 25, rtol=0.01)


def test_one_pattern_has_one_color():
    """Fails if two filters of one camera share a pattern, whatever their order.

    The camera has one name, so nothing but its light tells them apart. Another setting
    that leaves the light as it is, such as a known error of the pointing, is allowed.
    """
    observatory = telescope(n=5)
    band = observatory.instruments["band"]
    rising, falling = (
        Transmission([BAND.low_nm, BAND.high_nm], ends)
        for ends in ((0.2, 0.8), (0.8, 0.2))
    )
    band = replace(band, rule=BandRule.from_band(BAND, order=2), gain=rising)
    observatory = replace(observatory, instruments={"band": band}, settings={})
    where = lambda o: o.instruments["band"].gain.transmission  # noqa: E731
    observatory = observatory.with_setting("red", where, falling.transmission)
    where = lambda o: o.telescope.pointing_error_mas  # noqa: E731
    observatory = observatory.with_setting("placed", where, [3.0, 1.0])
    one, two, three = dithered()[:3]
    image = Leftover(["e0", "e1"], NEVER)
    law(SKY, observatory, [one, replace(two, settings=("placed",))], image=image)
    red = replace(two, settings=("red",))
    for pair in ((one, red), (red, one)):
        with pytest.raises(ValueError, match=r"in other colors .* in two leftovers"):
            law(SKY, observatory, pair, image=image)
    apart = Leftover(["e0"], NEVER), Leftover(["e1"], NEVER)
    law(SKY, observatory, [one, red], image=apart)
    where = lambda o: o.instruments["band"].optics.stop  # noqa: E731
    observatory = observatory.with_setting("stopped", where, 0.4)
    stopped = replace(three, identity="e1", settings=("stopped",))
    with pytest.raises(ValueError, match="by other optics"):
        law(SKY, observatory, [one, stopped], image=image)


def followed(numbers, live_time_s, stars, width):
    """Return the loads on what follows a number of each exposure, pixels aside."""
    values = {f"e{i}": number for i, number in enumerate(numbers)}
    follows = Follows(values, width=width)
    image = Leftover(tuple(values), NEVER, common=0.0, follows=follows)
    u = jnp.ones((len(numbers), 1, 1))
    where, time_s = jnp.ones((len(numbers), 2)), jnp.array(live_time_s)
    numbers = u, u.ravel(), u, u, where, time_s
    light = LeftoverLight(image, *numbers, (None,), tuple(values), stars)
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
    are spots as wide as a speckle, which move with the pointing.
    """
    rows, columns = np.mgrid[:n, :n] - (n - 1) / 2
    far = np.hypot(rows, columns)
    star = np.broadcast_to(1e4 * np.exp(-far / 8), (count, n, n))
    pointing = np.random.default_rng(0).normal(size=(count, 2))
    pointing = pointing - pointing.mean(axis=0)
    names = tuple(f"e{i}" for i in range(count))
    noise = GridNoise(jnp.asarray(star), jnp.full(star.shape, 9.0))
    belief = Gaussian(("star",), jnp.zeros(1), jnp.eye(1) * 0.1)
    image = Patterns(share * star, None, pointing, [PatternPart(1.0, NEAR)])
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

    1,000 draws, four planets. Without the links, without what follows the pointing, or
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
        "no links": ratio(replace(image, parts=())),
        "still": ratio(replace(image, free=None)),
        "twice": ratio(replace(image, loads=np.ones((4, 2)))),
    }
    print(ratios)
    assert abs(ratios.pop("as it is") - 1) < 0.05
    assert all(abs(each - 1) > 0.1 for each in ratios.values())


@pytest.mark.medium(reason="some turns of learning on five exposures")
def test_learning_finds_the_light_that_was_drawn():
    """Learning gives the numbers back within their errors, and knows their frames.

    It starts at shares that are off by up to five times, and at a part that is far
    brighter than the star and not in the frames, which falls out. A share at 3 arcsec
    has next to no pixel, so its error is infinite. A planet that is far
    brighter than the star is left out by its
    place. Light changes with the pointing as real optics have it, a third of what a law
    allows for. Fails if a number stays where it started, if a limit counts as a size,
    if pixels that are not known or are left out count, or if the learned numbers may
    judge a planet whose light is in them.
    """
    exposures = dithered(seconds=3e5)  # so that the light is above the noise all over
    observatory = telescope(n=33)
    names = [e.identity for e in exposures]
    fine, moves = Grain.from_width(1.1), Follows("pointing", width=2.4 / LOD_ARCSEC)
    at_arcsec, values = [0.1, 0.3], [0.1, 0.4]
    truth = Speckles(Share(at_arcsec, values), fine), PixelErrors(0.05, 0.02)
    share = Share([*at_arcsec, 3.0], [0.05, 0.08, 0.07])
    start = Speckles(share, fine), PixelErrors(0.01, 0.004), EvenLight(1e-6)

    def of(parts, follows=None, **told):
        leftover = Leftover(names, parts, follows=follows, **told)
        return law(SKY, observatory, exposures, image=leftover)

    real = of(truth, moves)
    frames, _ = real.sample(jax.random.key(1))
    place = 0.0, 0.22, 0.12  # the planet of this star is 0.22 arcsec north
    places, near = [(0.3, 0.0, 0.05), place], real.near([place])
    bright = [
        replace(f, data=f.data + 10 * f.data.max() * at)
        for f, at in zip(frames, near, strict=True)
    ]
    told, errors = learned(of(start), bright, places)
    speckles, pixels, even = told.parts
    print(speckles.relative_rms.values, pixels.gain, even.floor, errors)
    found = np.append(speckles.relative_rms.values[:2], pixels.gain)
    off = np.log(found / [*values, 0.05])
    known = np.append(errors[0][:2], errors[1])
    assert np.all(np.abs(off) < 3 * known) and np.all(known < 0.3)
    np.testing.assert_allclose(pixels.place_px / pixels.gain, 0.4)
    assert errors[0][2] == errors[2] == np.inf
    light = of(start).leftover[0]
    assert even.floor * light.starlight_e[0] < 0.1 * light.starlight.max()
    assert told.learned_from == tuple(names) and told.left_out[:2] == tuple(places)
    # The planet of the scene got any brightness, and so its place counts as left out.
    np.testing.assert_allclose(told.left_out[2][:2], place[:2], atol=3e-3)
    # Without its place the light of this planet was in the numbers.
    with pytest.raises(ValueError, match=r"'e0'.*planet 0 of 'a'"):
        of(told.parts, learned_from=names, left_out=places[:1])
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
    truth = [
        Leftover(names[at], ModelErrors(share))
        for at, share in ((slice(2), 0.02), (slice(2, 4), 0.08))
    ]
    key = jax.random.key(0)
    frames = simulate(sky, observatory, exposures, key, image=truth, windows=2)
    start = Leftover(names, ModelErrors(0.02), common=0)
    told, _ = learned(law(sky, observatory, exposures, image=start), frames)
    np.testing.assert_allclose(told.parts[0].relative_rms.values, 0.058, rtol=0.2)


@pytest.mark.medium(reason="learning from one exposure, from several starts")
def test_learning_ends_at_the_most_likely_numbers():
    """Learning ends in one place, wherever it starts, and says what is not told.

    One frame holds light of single pixels, as a share of the star, and an even light
    that is far below the noise. The best share is found here by a search over all
    sizes. Fails if a start that is far too small stays where it is, if a size that
    nobody needs has an error like others, if two parts that are one cause have errors
    as if each were known, or if the order of the parts counts.
    """
    exposures = [visit("e0", 0.0, 70, seconds=3e5)]
    observatory = telescope(n=13)

    def of(*parts):
        return law(SKY, observatory, exposures, image=Leftover(["e0"], parts))

    frames, _ = of(ModelErrors(0.05)).sample(jax.random.key(1))

    def log_prob(share, even=1e-13):
        joint = of(ModelErrors(share), EvenLight(even))
        return joint.pixels.given(*joint.ordered(frames)).log_prob

    shares = 0.05 * np.exp(np.linspace(-1, 1, 201))
    best = shares[np.argmax(jax.lax.map(log_prob, jnp.array(shares)))]
    print("best", best)
    for start in (1e-7, 0.05, 3.0):
        for turned in (1, -1):
            parts = [ModelErrors(start), EvenLight(1e-12)][::turned]
            told, errors = learned(of(*parts), frames)
            (share, even), (known, unknown) = told.parts[::turned], errors[::turned]
            print(start, turned, share.relative_rms.values, even.floor, known, unknown)
            np.testing.assert_allclose(share.relative_rms.values, best, rtol=0.03)
            assert 0.03 < known[0] < 0.2 and unknown[0] == np.inf
    told, errors = learned(of(ModelErrors(0.02), ModelErrors(0.03)), frames)
    both = np.hypot(*(np.asarray(x.relative_rms.values) for x in told.parts))
    np.testing.assert_allclose(both, best, rtol=0.03)
    assert np.all(np.isinf(errors))


@pytest.mark.medium(reason="learning from one exposure, twice")
def test_a_size_that_the_frame_hardly_asks_for_has_no_error():
    """Fails if a size has an error where none at all is nearly as likely.

    The light beyond the model is made fainter until the best share is ``e`` times as
    likely as none, and then ``exp(4)`` times. Two units are two standard deviations.
    Both best shares are tops with a finite curvature, and only the second is known.
    """
    exposures, observatory = [visit("e0", 0.0, 70, seconds=3e5)], telescope(n=13)

    def of(share):
        image = Leftover(["e0"], ModelErrors(share))
        return law(SKY, observatory, exposures, image=image)

    frames, _ = of(0.05).sample(jax.random.key(1))
    middle = of(0.05).pixels.mean[0]
    shares = jnp.append(0.05 * jnp.exp(jnp.linspace(-4, 0, 81)), 1e-9)

    @jax.jit
    def of_factor(factor):
        """Return the frame with this part of the light, and how likely each share."""
        data = middle + factor * (frames[0].data - middle)
        score = jax.lax.map(
            lambda x: of(x).pixels.given(data[None], 0).log_prob, shares
        )
        return data, score

    for wanted, known in ((1.0, False), (4.0, True)):
        low, high = 0.0, 1.0
        for _ in range(12):
            half = (low + high) / 2
            data, score = of_factor(half)
            gain = score[:-1].max() - score[-1]
            low, high = (low, half) if gain > wanted else (half, high)
        told, (error,) = learned(of(0.02), [Frame("e0", data, 0)])
        print(half, gain, told.parts[0].relative_rms.values, error)
        np.testing.assert_allclose(gain, wanted, atol=0.1)
        assert np.all(np.isfinite(error)) == known


@pytest.mark.medium(reason="learning from one exposure, with a dip on the way")
def test_learning_leaves_a_dip_in_the_log_density():
    """A size at which both a larger and a smaller one are more likely is no end.

    The leftover is as large as the noise in one half of the frame, and a tenth of it in
    the other. The first half holds none, and the second 7.21 times the noise in each
    pixel. For one pixel of each half the slope of the log density at a scale ``t`` is
    ``t^2 / (1 + t^2) (0 / (1 + t^2) - 1) + t^2 / (100 + t^2) (52 * 100 / (100 + t^2)
    - 1)``, which is zero at one and rises there. Fails if learning takes that for the
    best size, since the information in the mean is positive at a dip too.
    """
    exposures = [visit("e0", 0.0, 70, seconds=3e5)]
    observatory, small = telescope(n=12, sigma_nm=1e-6), np.arange(12) < 6

    def of(floor):
        image = Leftover(["e0"], EvenLight(floor))
        return law(SKY, observatory, exposures, image=image)

    plain = of(1.0).pixels
    noise = jnp.sqrt(plain.noise.variance[0])
    joint = of(noise / plain.image.size[0] * jnp.where(small, 0.1, 1.0))
    data = joint.pixels.center[0] + noise * jnp.where(small, (51.5 * 1.01) ** 0.5, 0)

    def log_prob(scale):
        image = replace(joint.pixels.image, size=scale * joint.pixels.image.size)
        return replace(joint.pixels, image=image).given(data[None], 0).log_prob

    before, here, after = map(log_prob, (0.9, 1.0, 1.1))
    print(before - here, after - here)
    assert before > here < after
    told, errors = learned(joint, [Frame("e0", data, 0)])
    ((start,), (end,)) = (x.parts for x in (joint.leftover[0].leftover, told))
    factor = float(end.floor[0, 0] / start.floor[0, 0])
    print("factor", factor, errors, float(log_prob(factor) - here))
    # The planet of the scene gets any brightness, which takes the word of a few pixels.
    np.testing.assert_allclose(factor, 49.49, rtol=0.03)


@pytest.mark.medium(reason="laws of two exposures beside the refusals")
def test_what_makes_no_sense_is_refused():
    """Fails if a leftover without a size, or without what it follows, gives numbers."""
    exposures = dithered("aarra")
    names = [e.identity for e in exposures]

    def refused(match, *parts, **options):
        with pytest.raises(ValueError, match=match):
            image_of(Leftover(names, *parts, **options), exposures)

    refused("say what the leftover light is made of", ())
    refused("say what the leftover light is made of", 0.1)
    refused("Say how far their patterns go together", NEVER)
    refused("common is a correlation of 2 patterns", NEVER, common=1.1)
    # Three patterns cannot all be opposite to each other.
    three = [replace(e, target=t) for e, t in zip(exposures, "abcab", strict=True)]
    with pytest.raises(ValueError, match=r"of 3 patterns, above -0\.5"):
        light_of(Leftover(names, NEVER, common=-0.6), three, None, None, None, None)
    refused("follows 'pointing' or numbers", NEVER, common=1, follows="warmth")
    refused(r"\['e1', 'e2'", NEVER, common=1, follows=Follows({"e0": 1.0}))
    for match, wrong in (
        ("needs a width above 0", lambda: Follows("pointing", width=0.0)),
        ("rising distances", lambda: Share([0.3, 0.1], [0.1, 0.1])),
        ("finite values above 0", lambda: Share([0.1, 0.3], [0.1, np.nan])),
        ("finite values above 0", lambda: Share([0.1, 0.3], [0.1, np.inf])),
        ("finite values above 0", lambda: Share([np.nan], [0.1])),
        ("finite values above 0", lambda: Speckles(0.0)),
        ("finite standard deviation, and not below 0", lambda: EvenLight(-1.0)),
        ("finite standard deviation, and not below 0", lambda: PixelErrors(np.nan)),
        ("finite standard deviation, and not below 0", lambda: PixelErrors(np.inf)),
        ("needs a size above 0", lambda: EvenLight(np.zeros((5, 5)))),
        ("as in the 'picture'", lambda: Speckles(0.1, "point source")),
    ):
        with pytest.raises(ValueError, match=match):
            wrong()
    joint = law(SKY, telescope(n=5), exposures[:2])
    with pytest.raises(ValueError, match="nothing to learn"):
        learned(joint, [])
    joint = law(SKY, telescope(n=5), exposures[:1], image=Leftover(["e0"], NEVER))
    for frame in (
        Frame("e0", jnp.zeros((5, 5)), REJECTED),
        Frame("e0", jnp.full((5, 5), jnp.nan), 0),
    ):
        with pytest.raises(ValueError, match="no pixel of these frames is good"):
            learned(joint, [frame])
