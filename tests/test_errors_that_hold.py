"""Whether the quoted errors of a law hold, and whether its score says so if not.

Light is quadratic in the drift of a wavefront, and a law may take it for a line. The
truth here is the camera, whose drift ``simulate`` draws and squares by itself.
"""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import MISFIT_LEFT_OUT, PIXEL_UNKNOWN, SUSPECT
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from priorities import Gaussian, Process
from scipy.stats import chi2, norm

from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Observatory, Telescope
from coronagraphoto.visit import Shared, _judge, law, settled
from tests.test_visit import MODES, SKY, frames_of, system, telescope, visit

pytestmark = pytest.mark.float64_only(reason="starlight of thousands of electrons")
PLANET = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 100.0)
ROLLS = tuple(
    visit(f"{i}", 4000.0 * i, roll) for i, roll in enumerate((70, 110, 70, 110))
)


def law_of(observatory, exposures=ROLLS, **options):
    """Return a law with the light of the planet as its one shared value."""
    state = settled(SKY, observatory, [PLANET])
    return law(SKY, observatory, exposures, state, **options)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="two laws of four exposures, and one score")
def test_the_two_numbers_are_those_of_a_dense_law():
    """Fails if the misfit, the light left out or the shift of a value is another one.

    The chi square, its mean and its variance are compared with the dense covariance,
    and the number with the chance of such a chi square from SciPy. The light that is
    left out is that of a second law, expanded where the first one found the planet and
    the drift. Data without it move the values by the shift.
    """
    observatory = telescope(MODES, n=5, sigma_nm=10.0)
    joint = law_of(observatory)
    frames = simulate(SKY, observatory, ROLLS, jax.random.key(3), windows=4)
    score, state = joint.given(frames)
    pixels, data = joint.pixels, jnp.stack([frame.data for frame in frames])
    lines = _rows(pixels)
    root = lines @ np.asarray(pixels.belief.root)
    dense = root @ root.T + np.diag(np.ravel(pixels.noise.variance))
    rest = np.ravel(data - pixels.center)
    chi = rest @ np.linalg.solve(dense, rest)
    # One frame of a detector with a gain of one: a photon count has the variance and
    # the fourth cumulant of its mean, which is that of the light that was found.
    light, whole = np.ravel(pixels.noise.before), np.ravel(pixels.noise.variance)
    found = lines @ np.asarray(score.belief.mean - pixels.belief.mean)
    found = np.ravel(score.left_out) + found
    share = 1 + np.maximum(found, -light) / whole
    variance = np.sum(2 * share**2 + light / whole**2)
    np.testing.assert_allclose(score.chi_square, chi, atol=1e-5)
    np.testing.assert_allclose(score.chi_square_mean, share.sum(), rtol=1e-9)
    np.testing.assert_allclose(score.chi_square_variance, variance, rtol=1e-9)
    unit = variance / (2 * share.sum())
    chance = chi2.sf(chi / unit, share.sum() / unit)
    np.testing.assert_allclose(score.misfit, norm.isf(chance), atol=0.05)

    there = np.asarray(score.belief.mean)
    sky = eqx.tree_at(lambda sky: PLANET.where(sky, None), SKY, there[:1])
    state = settled(sky, observatory, [PLANET])
    again = law(sky, observatory, ROLLS, state, about=score.belief).pixels
    left = np.ravel(again.mean - pixels.mean) + (_rows(again) - lines) @ there
    peak = np.abs(left).max()
    assert peak > 100
    np.testing.assert_allclose(np.ravel(score.left_out), left, atol=1e-6 * peak)

    moved, _ = joint.given(frames_of(data - score.left_out, ROLLS))
    width = np.linalg.norm(score.belief.root, axis=1)
    shift = np.asarray(moved.belief.mean - score.belief.mean) / width
    assert tuple(score.shift) == state.belief.names == ("planet[0]", *MODES)
    np.testing.assert_allclose(list(score.shift.values()), shift[:3], atol=1e-6)


def _rows(pixels):
    """Return the response of a law as one row for each pixel."""
    lines = np.zeros((*pixels.mean.shape, len(pixels.belief.names)))
    for e, reads in enumerate(pixels.reads):
        for k, name in enumerate(reads):
            lines[e, ..., name] += pixels.response[e, ..., k]
    return lines.reshape(pixels.mean.size, -1)


@vv.case("joint-likelihood", "solution-verification")
@pytest.mark.slow(reason="four studies of 100 visits of four exposures")
def test_an_error_holds_where_no_mark_is():
    """Fails if a score is silent where its errors are wrong, or marks a good one.

    100 visits for each size of the drift. At 3 nm the light of the drift is lost in the
    noise. At 25 nm the errors of a planet are 2.4 times the quoted ones, and 0.94 in
    the 28 visits without a mark. With the squares of the drift in the law it is 1.08,
    and 24 visits are marked for the light beyond those.
    """

    def study(sigma_nm, squares):
        """Return the pull of the planet and whether there is a mark, in each visit."""
        observatory = telescope(MODES, n=9, sigma_nm=sigma_nm)
        joint = law_of(observatory, squares=squares)

        @eqx.filter_jit
        def one(joint, key):
            frames = simulate(SKY, observatory, ROLLS, key, windows=4)
            score, _ = joint.given(frames)
            belief = score.belief
            pull = (belief.mean[0] - 1) / jnp.linalg.norm(belief.root[0])
            return pull, score.status

        found = [one(joint, jax.random.key(seed)) for seed in range(100)]
        pulls, words = np.array(found).T
        assert set(words) <= {0, MISFIT_LEFT_OUT}
        print(sigma_nm, squares, pulls.std(), np.mean(words != 0))
        return pulls, words != 0

    calm, marked = study(3.0, False)
    assert marked.sum() <= 2 and abs(calm.std() - 1) < 0.25
    wild, marked = study(25.0, False)
    assert wild.std() > 1.7 and wild[~marked].std() < 1.35
    for sigma_nm, most in ((3.0, 2), (25.0, 40)):
        pulls, marked = study(sigma_nm, True)
        assert marked.sum() <= most and abs(pulls.std() - 1) < 0.25
        assert pulls[~marked].std() < 1.25


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="a law of two exposures and 4000 histories")
def test_the_products_of_a_drift_are_as_wide_as_histories_make_them():
    """Fails if a product has the memory of one mode, a wrong share, or no image.

    The two modes hold a slow piece in common, and one noise pushes both of their own.
    The covariance of the products is that of drawn histories, and the image of each one
    is a second difference of images of the camera.
    """
    plain = telescope(MODES, n=3)
    drift = Process(
        MODES,
        [4.0, 4.0],
        [900.0, 1500.0, 8000.0],
        mix=[[1.0, 0.0, 1.0], [0.0, 1.0, -0.8]],
        stir=[[1.0, 0.0], [1.0, 0.5], [0.0, 1.0]],
    )
    observatory = replace(plain, telescope=replace(plain.telescope, drift=drift))
    pair = visit("a", 0.0, 70), visit("b", 1500.0, 110)
    joint = law_of(observatory, pair, squares=True)
    places = (0, 0), (0, 1), (1, 1)
    products = [f"{MODES[i]}*{MODES[j]}" for i, j in places]
    assert joint.names[-6:] == tuple(f"{e}:{p}" for e in "ab" for p in products)

    ready = prepare(SKY, observatory, pair[1])

    def record(*nm):
        wavefront = Wavefront(MODES, jnp.asarray(nm))
        return np.asarray(read(ready, collect(ready, wavefront).total()).data)

    step = 4.0
    first, last, both = (
        record(*at) + record(*(-x for x in at)) - 2 * record(0.0, 0.0)
        for at in ((step, 0.0), (0.0, step), (step, step))
    )
    wanted = np.stack((first, both - first - last, last), -1) / (2 * step**2)
    peak = np.abs(wanted).max()
    seen = joint.pixels.response[1, ..., -3:]
    np.testing.assert_allclose(seen, wanted, rtol=0, atol=2e-3 * peak)

    path_of = observatory.telescope.drift.path
    edges_s = jnp.stack([jnp.linspace(e.start_s, e.start_s + 1000, 41) for e in pair])

    @eqx.filter_jit
    def draw(key):
        window = path_of(key).window
        nm = jax.vmap(jax.vmap(window))(edges_s[:, :-1], edges_s[:, 1:])
        each = [jnp.mean(nm[..., i] * nm[..., j], axis=1) for i, j in places]
        return jnp.stack(each, axis=1).ravel()

    drawn = np.asarray(jax.lax.map(draw, jax.random.split(jax.random.key(1), 4000)))
    root = np.asarray(joint.pixels.belief.root[-6:])
    wanted = root @ root.T
    size = np.sqrt(np.diag(wanted))
    # Squares of normal values have long tails: 4000 of them know a width to 0.04.
    np.testing.assert_allclose(drawn.std(axis=0) / size, 1, atol=0.12)
    alike = wanted / np.outer(size, size)
    np.testing.assert_allclose(np.corrcoef(drawn.T), alike, atol=0.12)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="a law of two exposures with squares, scored twice")
def test_light_beyond_the_squares_is_seen():
    """Fails if a law with squares is silent where the light has more than those.

    Frames of the camera at one drift, without noise. What the score says it leaves out
    is the light there less its Taylor sum to second order about no drift.
    """
    observatory = telescope(MODES, n=5, sigma_nm=120.0)
    pair = visit("a", 0.0, 70), visit("b", 1500.0, 110)
    joint = law_of(observatory, pair, squares=True)
    center = joint.pixels.center
    calm, _ = joint.given(frames_of(center, pair))
    assert calm.status == 0 and np.abs(calm.left_out).max() < 1e-6 * center.max()

    there = jnp.array([100.0, -140.0])
    readies = [prepare(SKY, observatory, e) for e in pair]

    def light(share):
        """Return the records at a share of that drift."""
        wavefront = Wavefront(MODES, share * there)
        return jnp.stack([read(r, collect(r, wavefront).total()).data for r in readies])

    slope = jax.jvp(light, (0.0,), (1.0,))[1]
    bend = jax.jvp(lambda q: jax.jvp(light, (q,), (1.0,))[1], (0.0,), (1.0,))[1]
    beyond = light(1.0) - (light(0.0) + slope + bend / 2)
    # The mean of the law holds what the drift adds beyond its squares on average.
    spread = Wavefront(MODES, jnp.zeros(2), jnp.eye(2) * 120.0)
    mean = jnp.stack([read(r, collect(r, spread).total()).data for r in readies])
    response = joint.pixels.response
    squares = response[..., -3] + response[..., -1]
    average = mean - (light(0.0) + 120.0**2 * squares)
    far, _ = joint.given(frames_of(light(1.0), pair))
    peak = np.abs(beyond - average).max()
    assert peak > 100
    # The drift that is found is not quite the true one: the law lacks this light.
    np.testing.assert_allclose(far.left_out, beyond - average, rtol=0, atol=0.1 * peak)
    assert far.status == MISFIT_LEFT_OUT and "beyond its squares" in far.reason


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="three laws of one to three exposures")
def test_a_star_image_that_one_roll_sees_is_marked():
    """Fails if one roll passes for two, or a reference star does not count.

    Of two images one that saw a single roll is enough.
    """
    observatory = telescope(MODES[1:], n=3, sigma_nm=1e-3)
    exposures = (
        visit("one", 0.0, 70),
        visit("again", 1100.0, 70 + 360),
        visit("turned", 2200.0, 110),
        visit("other", 3300.0, 70, "reference"),
        visit("last", 4400.0, 150),
    )
    for chosen, marked in (
        ([(0, 1), (2, 4)], True),
        ([(0, 2)], False),
        ([(0, 3)], False),
    ):
        some = [exposures[i] for i in sum(chosen, ())]
        image = [
            Leftover([exposures[i].identity for i in one], EvenLight(1e-9), common=1)
            for one in chosen
        ]
        joint = law_of(observatory, some, image=image)
        center = jnp.stack(joint.by_exposure(joint.pixels.center))
        score, _ = joint.given(frames_of(center, some))
        assert bool(score.status == MISFIT_LEFT_OUT) is marked
        assert ("one roll alone" in score.reason) is marked


@vv.case("joint-likelihood", "solution-verification")
@pytest.mark.medium(reason="100 visits of two exposures under two laws")
def test_an_error_of_two_shapes_is_a_drift_that_stays_and_no_star_image():
    """Fails if a drift that never changes is lost, or an image has no such limit.

    The error is drawn once for each visit, 10 nm in each of two modes. A star image of
    its true rms takes the pixels as independent, and they move together.
    """
    toy = telescope(MODES, n=9)
    stays = Process(MODES, jnp.full(2, 10.0), jnp.full(2, jnp.inf))
    truth, still = (
        Observatory(Telescope(25.4, drift), toy.detectors, toy.instruments)
        for drift in (stays, None)
    )
    pair = visit("a", 0.0, 70), visit("b", 1500.0, 110)
    ready = prepare(SKY, still, pair[0])

    @jax.jit
    def light(nm):
        return collect(ready, Wavefront(MODES, nm)).charge.data[0]

    errors_nm = 10.0 * jax.random.normal(jax.random.key(1), (200, 2))
    drawn = jax.lax.map(light, errors_nm) - light(jnp.zeros(2))
    rms = jnp.sqrt(jnp.mean(drawn**2, axis=0)) / collect(ready).starlight_e
    laws = (
        law_of(still, pair, image=Leftover(("a", "b"), EvenLight(rms), common=1)),
        law_of(truth, pair, squares=True),
    )

    @eqx.filter_jit
    def pulls(laws, key):
        frames = simulate(SKY, truth, pair, key, windows=1)
        beliefs = [joint.given(frames)[0].belief for joint in laws]
        return [(b.mean[0] - 1) / jnp.linalg.norm(b.root[0]) for b in beliefs]

    found = np.array([pulls(laws, jax.random.key(seed)) for seed in range(100)])
    image, drift = np.sqrt(np.mean(found**2, axis=0))
    print(image, drift)
    assert image > 1.6 and abs(drift - 1) < 0.25


@pytest.mark.medium(reason="a law of two exposures, scored three times")
def test_the_reason_says_what_to_do():
    """Fails if a mark comes without its cause, or a refused score with a remedy."""
    observatory = telescope(MODES, n=5, sigma_nm=2.0)
    pair = visit("a", 0.0, 70), visit("b", 1500.0, 110)
    joint = law_of(observatory, pair)
    center = joint.pixels.center
    good, _ = joint.given(frames_of(center, pair))
    assert good.status == 0 and good.reason.startswith("nothing says")
    warned = replace(good, status=good.status | SUSPECT)
    assert "SUSPECT" in warned.reason
    hot, _ = joint.given(frames_of(center.at[0, 2, 2].add(1e5), pair))
    assert hot.status == MISFIT_LEFT_OUT and "chi square" in hot.reason
    far = replace(good, shift={"planet[0]": jnp.asarray(np.float64(-3.2))})
    assert "'planet[0]' would move by -3.2" in far.reason
    frames = frames_of(center, pair)
    called_good = eqx.tree_at(
        lambda frame: frame.data, frames[0], center[0].at[2, 2].set(jnp.nan)
    )
    broken, _ = joint.given((called_good, frames[1]))
    assert broken.reason == "the score is refused: NONFINITE"
    # A camera without light in one exposure, at the drift that was found.
    data, words, there = joint._look_again(good._scored.belief)
    dark = data, words.at[1].set(PIXEL_UNKNOWN), there
    told = joint.pixels, good._scored, *joint.ordered(frames), dark, joint.camera.gain
    shift = _judge(*told)[1]
    assert np.all(np.isinf(shift))


@pytest.mark.medium(reason="laws that are refused, one of them compiled")
def test_squares_need_a_drift_that_has_settled():
    """Fails if a slew or an earlier score is lost from the squares without a word."""
    observatory = telescope(MODES, n=3, sigma_nm=2.0)
    pair = visit("a", 0.0, 70), visit("b", 1500.0, 110)
    first = law_of(observatory, pair[:1])
    score, state = first.given(frames_of(first.pixels.center, pair[:1]))
    # A score may tell the square of a mode, and leave its mean and width.
    seen = replace(settled(SKY, observatory), learned=jnp.array(True))
    for known in (state, seen):
        with pytest.raises(ValueError, match="has seen frames"):
            law(SKY, observatory, pair[1:], known, squares=True)
    traced = eqx.filter_jit(
        lambda known: law(SKY, observatory, pair[1:], known, squares=True).charge
    )
    with pytest.raises(RuntimeError, match="has seen frames"):
        traced(state)
    with pytest.raises(ValueError, match="leave out about"):
        law_of(observatory, pair[:1], about=score.belief, squares=True)
    kick = Gaussian(("defocus",), [1.0], [[0.5]])
    slewed = replace(pair[0], slew_kick_nm=kick)
    with pytest.raises(ValueError, match="after a slew"):
        law_of(observatory, (slewed,), squares=True)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="two laws, each with four scores")
@pytest.mark.parametrize("squares", [False, True])
def test_a_history_that_moves_with_a_drift_is_marked_in_a_forecast(squares):
    """Fails if a law that lacks their product quotes an error and says nothing.

    A known astigmatism steps from 6 to -6 nm in the middle of an exposure, through the
    wavefront at which the star is dark. Light of ``c`` electrons per square nm then
    holds ``2 c mean(h d)``, with the history ``h`` and a drift ``d`` of 0.3 nm. What
    that does to the planet is seen by adding ``2 c`` to the frame, and how large it is
    follows from the memory of the drift. A history that stands still has none of it.
    """
    size, sigma, tau_s, long_s = 6.0, 0.3, 200.0, 1000.0
    names, one = ("astigmatism",), visit("x", 0.0, 70.0, seconds=long_s)
    sky = {"a": system(star=6e7), "reference": SKY["reference"]}
    observatory = telescope()
    optic = replace(observatory.instruments["band"].optics, wavefront_nm=jnp.zeros(3))
    band = replace(observatory.instruments["band"], optics=optic)

    def look(edges_s, *rows):
        """Return a law, a frame that it draws, and the score of that frame."""
        past = WavefrontHistory(names, edges_s, [[x] for x in rows], held="bins")
        drift = Process(names, [sigma], [tau_s])
        scope = replace(observatory.telescope, history=past, drift=drift)
        there = Observatory(scope, observatory.detectors, {"band": band})
        joint = law(sky, there, [one], settled(sky, there, [PLANET]), squares=squares)
        frames, _ = joint.sample(jax.random.key(1))
        return joint, frames, joint.given(frames)[0]

    calm = look([0.0, long_s], size)[2]
    assert calm.status == 0 and calm.moving["planet[0]"] == 0

    joint, frames, score = look([0.0, long_s / 2, long_s], size, -size)
    steady = replace(observatory.telescope, history=None, drift=None)
    plain = Observatory(steady, observatory.detectors, {"band": band})
    ready = prepare(sky, plain, one)

    def light(nm):
        image = collect(ready, Wavefront(names, jnp.array([nm]))).total()
        return read(ready, image).data

    bend = (light(1.0) + light(-1.0) - 2 * light(0.0)) / 2
    pushed, _ = joint.given([replace(frames[0], data=frames[0].data + 2 * bend)])
    push = abs(pushed.belief.mean[0] - score.belief.mean[0])
    push /= jnp.linalg.norm(score.belief.root[0])  # quoted errors per square nm
    ages = np.abs(np.subtract.outer(*2 * [(np.arange(1000) + 0.5) * long_s / 1000]))
    alike = np.exp(-ages / tau_s)
    step = np.where(np.arange(1000) < 500, size, -size) / 1000
    true = push * sigma * np.sqrt(step @ alike @ step)
    most = push * sigma * size * np.sqrt(1 - alike.mean())
    np.testing.assert_allclose(score.moving["planet[0]"], most, rtol=1e-3)
    assert 1 < true < most
    assert score.status == MISFIT_LEFT_OUT
    assert "divide the exposures" in score.reason
