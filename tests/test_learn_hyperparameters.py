"""How large the errors of a mirror are, learned from the frames that they are in."""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import MISFIT_LEFT_OUT, PIXEL_UNKNOWN
from optixstuff.wavefront_error import PowerLawWavefrontError, WavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap

from coronagraphoto import PixelErrors, Speckles, learn_hyperparameters
from coronagraphoto.exposure import Frame
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import Leftover
from coronagraphoto.visit import Shared, law, settled
from tests.test_near import ROLLS, D, hole

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-6 of the star")
RIPPLES = Shared("ripples", lambda _, o: o.telescope.wavefront_error.ripples, 1.0)
TRUTH = PowerLawWavefrontError.from_rms(
    30.0, 2.0, (0.3 / D, 4 / D), jnp.inf, amplitude_rms=0.03
)
STAR = 2e5  # some 1e4 electrons in a pixel
NAMES = [exposure.identity for exposure in ROLLS]


@pytest.fixture(autouse=True, scope="module")
def drop_programs():
    """Let go of what the tests have compiled."""
    yield
    jax.clear_caches()


def of(kind, sky=None, image=None, sd=1.0, path_only=None, free=True, **told):
    """Return the law of two rolls for mirrors of a kind, about one without errors."""
    sky, observatory = scene_of(kind, sky, path_only, **told)
    unknown = [replace(RIPPLES, sd=jnp.asarray(sd))] if free else []
    state = settled(sky, observatory, unknown)
    return law(sky, observatory, ROLLS, state, image=image, drift_slopes=False)


def scene_of(kind, sky=None, path_only=None, star=STAR, **told):
    """Return a sky and a telescope whose mirror is of a kind, without errors."""
    scene, observatory = hole(unknown=None, sigma_nm=1e-6, star=star)
    path_only = not np.any(kind.amplitude) if path_only is None else path_only
    errors = WavefrontErrorMap.zeros(kind, D, 4, path_only=path_only)
    mirror = replace(observatory.telescope, wavefront_error=replace(errors, **told))
    camera = observatory.instruments["band"]
    # A star without a size takes one image for each ripple, and not seven.
    camera = replace(camera, optics=replace(camera.optics, point_star_arcsec=0.01))
    observatory = replace(observatory, telescope=mirror, instruments={"band": camera})
    return scene if sky is None else sky, observatory


def unknown_frames():
    """Return frames without a good pixel."""
    return [Frame(name, jnp.zeros((13, 13)), PIXEL_UNKNOWN) for name in NAMES]


def log_prob(joint, frames):
    """Return how likely the frames are."""
    return float(joint.pixels.given(*joint.ordered(frames)).log_prob)


@pytest.mark.medium(
    reason="learning three numbers from two rolls, twice, and seven laws"
)
def test_the_kind_of_a_mirror_is_learned_from_its_frames():
    """The numbers are those that make the frames most likely, wherever it starts.

    The frames are drawn from a law with errors of 30 nm and 3 percent, and learning
    starts from a third and from twice as much with other slopes. A law that is made
    anew with the numbers that were learned has to have the highest density there. Fails
    if an unknown is scaled in the wrong place, if one number takes the slope of another
    or if the mirror does not go along.
    """
    frames, _ = of(TRUTH).sample(jax.random.key(1))
    ends = []
    for path, amplitude, slope in ((-1.1, -1.1, -1.0), (0.7, 0.7, 0.5)):
        start = TRUTH.moved(path=path, amplitude=amplitude, slope=slope)
        found = learn_hyperparameters(of(start), frames)
        assert found.leftover is None and list(found.errors) == [
            "wavefront_error.path",
            "wavefront_error.amplitude",
            "wavefront_error.slope",
        ]
        assert found.wavefront_error.learned_from == tuple(NAMES)
        ends.append((found.wavefront_error.statistic, found.errors))
    (one, errors), (other, _) = ends
    errors = {name.split(".")[1]: error for name, error in errors.items()}
    size = lambda kind: 0.5 * np.log([kind.path_nm2, kind.amplitude])  # noqa: E731
    known = np.array([errors["path"], errors["amplitude"]])
    print("learned", size(one) - size(TRUTH), one.slope, "+-", errors)
    assert np.all(np.abs(size(one) - size(TRUTH)) < 3 * known)
    assert abs(one.slope - TRUTH.slope) < 3 * errors["slope"]
    np.testing.assert_allclose(size(one), size(other), atol=0.2 * known.min())
    best = log_prob(of(one), frames)
    for name, error in errors.items():
        for side in (-0.5, 0.5):
            there = one.moved(**{name: side * float(error)})
            assert log_prob(of(there), frames) < best


@pytest.mark.medium(reason="learning one number, and four laws")
def test_the_error_of_a_number_is_where_the_frames_lose_half_a_unit():
    """Fails if an error is that of a power and not of an rms, or lacks the prior."""
    ends = [0.0, 4 / D, 4.01 / D]
    kind = WavefrontError([80.0, 80.0, 0.0], [0.0, 0.0, 0.0], jnp.inf, ends)
    frames, _ = of(kind).sample(jax.random.key(4))
    found = learn_hyperparameters(of(kind.moved(path=1.0)), frames)
    (error,), (moved,) = (list(x.values()) for x in (found.errors, found.moved))
    assert abs(moved + 1.0) < 3 * error < 0.5
    less, best, more = (
        log_prob(of(found.wavefront_error.statistic.moved(path=x)), frames)
        for x in (-float(error), 0.0, float(error))
    )
    np.testing.assert_allclose((2 * best - less - more) / 2, 0.5, atol=0.05)
    np.testing.assert_allclose(less, more, atol=0.3)


@pytest.mark.medium(reason="learning with and without a leftover")
def test_mirror_and_leftover_are_learned_together():
    """Fails if the numbers of one take the light, or the place, of the other."""
    kind = replace(TRUTH, amplitude=jnp.zeros(()))
    image = Leftover(NAMES, PixelErrors(0.05))
    frames, _ = of(kind, image=image).sample(jax.random.key(2))
    start = Leftover(NAMES, PixelErrors(0.01))
    found = learn_hyperparameters(of(kind.moved(path=-1.0), image=start), frames)
    print(found.moved, found.errors)
    wanted = {"leftover.parts[0]": np.log(5.0), "wavefront_error.path": 1.0}
    for name, value in wanted.items():
        error = np.ravel(found.errors[name])[0]
        assert error < 0.5
        np.testing.assert_allclose(found.moved[name], value, atol=3 * error)
    np.testing.assert_allclose(found.leftover.parts[0].gain, 0.05, rtol=0.5)
    alone = learn_hyperparameters(of(kind.moved(path=-1.0)), frames)
    # What nobody states goes into what is stated.
    path = "wavefront_error.path"
    assert alone.moved[path] > found.moved[path] + 0.1


def _turned(kind, parts, **told):
    """How far apart the least linked light of a law of two rolls is, in degrees."""
    return float(of(kind, image=Leftover(NAMES, parts), **told).turned)


@pytest.mark.medium(reason="six laws")
def test_a_law_that_has_the_speckles_as_unknowns_needs_no_second_roll():
    """Fails if errors of each pixel alone put a mark on a law that knows the mirror.

    Or if the mark goes where ripples are there and hold no speckle: with no width, with
    next to no size, or up to a part of the window alone, which is 2.7 lambda/D wide to
    each side here. A size that frames gave may be as small as it is. A statistic that
    ends inside the window is told when it is learned.
    """
    small = TRUTH.moved(path=-9.0, amplitude=-9.0)
    short = replace(TRUTH, cycles_per_m=(0.3 / D, 2 / D))
    pixels, whose = PixelErrors(0.01), dict(learned_from=("another night",))
    assert _turned(TRUTH, pixels) == _turned(small, pixels, **whose) == np.inf
    apart = _turned(TRUTH, pixels, free=False)
    assert 0 < apart < 2
    assert _turned(TRUTH, pixels, sd=0.0) == _turned(small, pixels) == apart
    joint = of(short, image=Leftover(NAMES, pixels), **whose)
    assert joint.turned == apart
    with pytest.warns(UserWarning, match="errors that end inside the window"):
        with pytest.raises(ValueError, match="no pixel of these frames is good"):
            learn_hyperparameters(joint, unknown_frames())


@pytest.mark.medium(reason="two laws")
def test_a_part_that_links_pixels_answers_for_errors_of_each_alone_if_it_is_as_large():
    """Fails if a part a ten thousandth as large takes the mark of one roll away."""
    pixels = PixelErrors(0.01)
    small, large = (
        _turned(TRUTH, (Speckles(share), pixels), free=False) for share in (1e-4, 0.1)
    )
    assert 0 < small < 2
    assert large == np.inf


@pytest.mark.medium(reason="frames of a mirror, and three laws")
def test_a_law_about_another_mirror_than_the_one_found_is_marked():
    """Fails if light that is no line in the ripples is left out without a word.

    The frames are those of a drawn mirror, by the camera. The light left out is that of
    a law about the mirror that was found, less the line of the first one there.
    """
    sky, observatory = scene_of(TRUTH, star=5e6)
    errors = observatory.telescope.wavefront_error.draw(jax.random.key(3))
    real = replace(observatory.telescope, wavefront_error=errors)
    real = replace(observatory, telescope=real)
    frames = simulate(sky, real, ROLLS, jax.random.key(4), windows=1)

    def about(ripples):
        """Return the law about a mirror, its score of the frames, and its ripples."""
        joint = of(TRUTH, star=5e6, ripples=ripples)
        score, _ = joint.given(frames)
        mean = score.belief.mean[: ripples.size]
        return joint.pixels, score, mean.reshape(ripples.shape)

    blank, score, found = about(jnp.zeros_like(errors.ripples))
    assert score.status == MISFIT_LEFT_OUT and "ripples[" in score.reason
    there, _, _ = about(found)
    line = blank.mean + blank.response @ found.ravel()
    left = there.mean + there.response @ found.ravel() - line
    np.testing.assert_allclose(score.left_out, left, atol=1e-6 * np.abs(left).max())
    found = errors.ripples  # a full step from no mirror does not come to rest
    for _ in range(4):
        _, score, found = about(found)
    print("at the end", max(map(abs, score.shift.values())), score.misfit)
    assert max(map(abs, score.shift.values())) < 0.01


@pytest.mark.medium(reason="learning from three visits")
def test_a_planet_of_the_scene_is_in_no_number_and_a_new_one_is_refused():
    """Fails if the light of a planet is taken for errors of the mirror.

    The planet of the scene is twice as bright in the frames as the model says, which is
    more than a hundred times its error. Where the scene lacks it, the numbers grow, and
    the law refuses to judge it with them.
    """
    kind = replace(TRUTH, amplitude=jnp.zeros(()))
    sky, other = (
        hole(unknown=None, planet=size, star=STAR)[0] for size in (1e-5, 2e-5)
    )
    joint = of(kind, sky)
    frames, _ = joint.sample(jax.random.key(3))
    more = np.asarray(of(kind, other).pixels.mean - joint.pixels.mean)
    bright = [
        replace(f, data=f.data + one) for f, one in zip(frames, more, strict=True)
    ]
    plain, same = (learn_hyperparameters(joint, x) for x in (frames, bright))
    for name, error in plain.errors.items():
        np.testing.assert_allclose(
            same.moved[name], plain.moved[name], atol=0.05 * error
        )
    scene = sky["a"]
    dark = {"a": eqx.tree_at(lambda s: s.valid, scene, jnp.array([False]))}
    without = learn_hyperparameters(of(kind, dark), bright).wavefront_error
    assert without.statistic.path_nm2 > 1.5 * plain.wavefront_error.statistic.path_nm2
    told = dict(learned_from=without.learned_from, left_out=without.left_out)
    of(without.statistic, dark, **told)
    with pytest.raises(ValueError, match="without a word of planet 0 of 'a'"):
        of(without.statistic, sky, **told)
    whose = plain.wavefront_error
    told = dict(learned_from=whose.learned_from, left_out=whose.left_out)
    # A place that only one of two lists leaves out is still in the other's numbers.
    more = dict(learned_from=NAMES, left_out=[(0.3, 0.0, 0.05), *whose.left_out])
    for image in (None, Leftover(NAMES, PixelErrors(0.05), **more)):
        joint = of(whose.statistic, sky, image, **told)
        assert joint.learned_without == whose.left_out


@pytest.mark.medium(reason="three laws of 256 ripples")
def test_a_law_with_a_backdrop_scores_errors_of_the_mirror_as_the_whole_law():
    """Fails if a backdrop misses the light of the ripples, or a word of the report.

    One roll, a mirror that has errors at the point of the law, errors of single pixels,
    and a planet that only the law beside the backdrop draws. The frame has twice the
    light of that planet and other errors, so that a misfit is there to compare.
    """
    dark, sky = (hole(None, planet=size, star=STAR)[0] for size in (0.0, 1e-5))
    _, observatory = scene_of(TRUTH)
    drawn = [
        observatory.telescope.wavefront_error.draw(jax.random.key(k)).ripples
        for k in (0, 1)
    ]

    def at(ripples):
        return eqx.tree_at(
            lambda o: o.telescope.wavefront_error.ripples, observatory, ripples
        )

    roll, there = ROLLS[:1], at(drawn[0])
    rules = dict(image=Leftover(NAMES[:1], PixelErrors(1.0)), drift_slopes=False)
    state = settled(sky, there, [RIPPLES])
    alone = law(dark, there, roll, state, **rules)
    whole = law(sky, there, roll, state, **rules)
    parts = law(sky, there, roll, state, backdrop=alone.backdrop(), **rules)
    other = law(sky, at(drawn[1]), roll, state, **rules)
    more = 2 * whole.pixels.mean - alone.pixels.mean
    more = more + other.pixels.mean - whole.pixels.mean
    frames = [Frame(roll[0].identity, more[0], 0)]

    def numbers(joint):
        found = replace(joint, camera=None), joint.given(frames)
        return jax.tree.leaves(eqx.filter(found, eqx.is_array))

    score = whole.given(frames)[0]
    assert score.one_view and np.any(score.left_out)
    for one, two in zip(numbers(whole), numbers(parts), strict=True):
        size = np.max(np.abs(one), initial=0, where=np.isfinite(one))
        np.testing.assert_allclose(two, one, atol=1e-9 * size, rtol=0)


@pytest.mark.medium(reason="three laws of up to 512 slopes")
def test_what_cannot_be_learned_is_refused():
    """Fails if ripples in other units go through, or a law without any errors.

    Also if an amplitude that starts from nothing would stay there without a word.
    """
    dark = replace(TRUTH, amplitude=jnp.zeros(()))
    with pytest.raises(ValueError, match="standard normal"):
        learn_hyperparameters(of(dark, sd=2.0), [])
    with pytest.raises(ValueError, match="no power to one of them"):
        learn_hyperparameters(of(dark, path_only=False), [])
    # An error without a ripple sends light into the window that no law holds.
    more = replace(dark, cycles_per_m=(0.3 / D, 4.2 / D))
    with pytest.warns(UserWarning, match="end at 4 waves.* Take waves=13"):
        with pytest.raises(ValueError, match="no pixel of these frames is good"):
            learn_hyperparameters(of(more), unknown_frames())
    sky, observatory = hole(unknown=None)
    with pytest.raises(ValueError, match="nothing to learn"):
        learn_hyperparameters(law(sky, observatory, ROLLS), [])
