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
from optixstuff import Pointing
from optixstuff.light import Pose
from priorities import Gaussian, Grain, GridNoise, Patterns, SetLaw
from scipy.ndimage import gaussian_filter

from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import (
    Follows,
    Leftover,
    LeftoverLight,
    Share,
    learn_leftover,
    light_of,
)
from coronagraphoto.observation import collect
from coronagraphoto.visit import law
from tests.test_visit import SKY, system, telescope, visit

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")

SHARE = Share([0.05, 0.3], [0.1, 0.02])
NEAR = Grain(np.exp(-0.5 * np.hypot(*np.mgrid[-4:5, -4:5]) ** 2 / 1.2**2))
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

    Two stars share a pattern to 0.6. What follows the pointing is unknown in size, and
    what follows a warmth is half as large as the leftover itself for each degree. The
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
    free = np.eye(2)[star][:, :, None] * (places - middle)[:, None]
    np.testing.assert_allclose(seen.free, free.reshape(5, 4), atol=1e-12)

    # Exposures at one place have a rounded mean, which is no change of the pointing.
    three = [visit(f"e{i}", 2e3 * i, 70) for i in range(3)]
    for right in (3.0, -13.7, -15.4, 11.3):
        place = replace(three[0].pointing, offset_mas=jnp.array([right, 0.0]))
        at = [replace(e, pointing=place) for e in three]
        still = Leftover(names[:3], 0.1, follows="pointing")
        assert not np.any(image_of(still, at).free)

    def whole(mas):
        place = replace(three[0].pointing, offset_mas=mas)
        one = replace(three[0], pointing=place)
        return image_of(Leftover(names[:1], SHARE), [one]).size.sum()

    # A distance of zero, from a star on the middle of a pixel, has a slope too.
    assert np.all(np.isfinite(jax.grad(whole)(jnp.zeros(2))))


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


def test_roundoff_is_local_to_the_star():
    """Fails if one large value erases the other star's measured variation."""
    values = {"a": 1e6, "b": 1e-11, "c": 0.0}
    follows = Follows(values, width=1e12)
    image = Leftover(tuple(values), SHARE, common=0.0, follows=follows)
    u = jnp.ones((3, 1, 1))
    light = LeftoverLight(
        image, u, u.ravel(), u, u, jnp.ones((3, 2)), tuple(values), (0, 1, 1)
    )
    np.testing.assert_allclose(
        light.patterns().loads[:, -1], [0.0, 5.0, -5.0], rtol=1e-13
    )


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
    that is far brighter than the star is left out by its place. Fails if a share or a
    scale stays where it started, if pixels that are not known or are left out count, or
    if the learned numbers may judge a planet whose light is in them.
    """
    exposures = dithered(seconds=3e5)  # so that the light is above the noise all over
    observatory = telescope(n=33)
    names = [e.identity for e in exposures]
    fine = Grain(np.exp(-0.5 * np.hypot(*np.mgrid[-4:5, -4:5]) ** 2 / 0.8**2))
    truth = Leftover(names, Share([0.1, 0.5], [0.1, 0.4]), 0, fine, None, "pointing")
    share = Share([0.1, 0.5, 1.5, 3.0], [0.05, 0.05, 0.05, 0.07])
    start = replace(truth, share=share, grain=None)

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

    better, right = (one.given(frames)[0].log_prob for one in (of(told), real))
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
    joint = law(SKY, telescope(n=5), exposures[:2], image=Leftover(names[:2], floor=1))
    with pytest.raises(ValueError, match="leftover with a share"):
        learn_leftover(joint, [])
    none = Leftover(names[:2], share=Share([0.1, 0.3], [0.1, 0.0]), common=1)
    joint = law(SKY, telescope(n=5), exposures[:2], image=none)
    with pytest.raises(ValueError, match="a share of 0 stays 0"):
        learn_leftover(joint, [])
