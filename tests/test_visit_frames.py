"""What a caller does with the law of a visit, and frames from the camera."""

from collections.abc import Callable
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup.counting import CountingDetector
from hwoutils.epoch import Epoch
from hwoutils.status import NONFINITE, REJECTED
from optixstuff import FramePlan, Pointing
from optixstuff.light import Wavefront
from priorities import GridNoise

import coronagraphoto.visit as visit_module
from coronagraphoto.exposure import Exposure, Frame, prepare
from coronagraphoto.observation import collect, read
from coronagraphoto.visit import Shared, StarImage, law, settled, simulate
from tests.test_visit import FOUR, MODES, SHARED, SKY, frames_of, telescope, visit

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")


@vv.case("joint-likelihood", "solution-verification")
@pytest.mark.medium(reason="four laws of three exposures and of one")
def test_a_drift_found_far_away_is_expanded_again():
    """Fails if a second expansion about what was found is no better, or adds data.

    Two modes stand at 10.6 nm, together three standard deviations of the drift, in
    frames without noise. The next frame is then predicted from what the first two have
    found. Its error, over the noise of the pixels, falls to a quarter.
    """
    observatory = telescope(MODES, n=9, sigma_nm=5.0, order=28)
    slow = eqx.tree_at(lambda o: o.telescope.drift.tau_s, observatory, jnp.full(2, 1e6))
    calm = [replace(FOUR[0], identity=str(i), start_s=2e3 * i) for i in range(3)]

    def camera(exposure):
        ready = prepare(SKY, slow, exposure)
        charge = collect(ready, Wavefront(MODES, [10.6, 10.6])).charge
        record = read(ready, charge.weigh("component", jnp.ones(4)))
        return Frame(exposure.identity, record.data, 0)

    frames = [camera(exposure) for exposure in calm]
    start = again = settled(SKY, slow)
    misses = []
    for _ in range(3):
        _, found = law(SKY, slow, calm[:2], again).given(frames[:2])
        ahead = law(SKY, slow, calm[2:], found).pixels
        miss = (frames[2].data - ahead.center[0]) / jnp.sqrt(ahead.noise.variance[0])
        misses.append(float(jnp.sqrt(jnp.sum(miss**2))))
        again = start.expanded_about(found)
        np.testing.assert_array_equal(again.belief.root, start.belief.root)
    assert misses[0] > 0.5 and misses[2] < 0.3 * misses[0]


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="seven laws of one or two exposures")
def test_a_refused_score_changes_nothing():
    """Fails if a state moves on data that were refused, or loses its clock.

    The second of three exposures holds a NaN that its record calls good. The third is
    then scored as if the second had never been taken.
    """
    observatory = telescope()
    calm = [replace(e, slew_kick_nm=None) for e in FOUR]
    start = settled(SKY, observatory, SHARED)
    frames, _ = law(SKY, observatory, calm, start).sample(jax.random.key(2))
    first = law(SKY, observatory, calm[:1], start)
    _, state = first.given(frames[:1])
    second = law(SKY, observatory, calm[1:2], state)
    broken = eqx.tree_at(
        lambda f: f.data, frames[1], frames[1].data.at[2, 2].set(jnp.nan)
    )
    broken = eqx.tree_at(lambda f: f.status, broken, jnp.zeros((5, 5), jnp.int32))
    scored, same = second.given([broken])
    assert np.isnan(scored.log_prob) and scored.status & NONFINITE
    jax.tree.map(np.testing.assert_array_equal, same, second.before)
    assert same.clock_s == state.clock_s
    later, _ = law(SKY, observatory, calm[2:3], same).given(frames[2:3])
    skipped = law(SKY, observatory, (calm[0], calm[2]), start)
    both, _ = skipped.given([frames[0], frames[2]])
    alone, _ = first.given(frames[:1])
    np.testing.assert_allclose(
        later.log_prob, both.log_prob - alone.log_prob, atol=1e-8
    )
    # A record that says so itself is not refused: time and the slew go on.
    empty = Frame("two", frames[1].data, REJECTED)
    scored, passed = law(SKY, observatory, FOUR[1:2], state).given([empty])
    assert scored.log_prob == 0 and passed.clock_s == 2100.0
    assert passed.belief.mean[4] > state.belief.mean[4]


class OwnNoise(Exposure):
    """An exposure whose ramps were cut in a way of their own."""

    noise: Callable | None = None

    def __init__(self, *names, noise=None, **parts):
        """Add a noise to an exposure."""
        super().__init__(*names, **parts)
        self.noise = noise


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="three laws, and 400 frames through the camera")
def test_an_exposure_can_have_its_own_noise():
    """Fails if two exposures of one detector get one noise, or an unheld one.

    The second exposure has twice the photon variance and a read noise of its own in
    each pixel. The noise is formed at the charge that is held.
    """
    observatory = telescope(n=3)
    last = 4.0 + jnp.arange(9.0).reshape(3, 3)

    def cut(detector, charge, plan):
        light = 2 * detector.charge_variance(charge, plan)
        return GridNoise(light[None], last[None])

    second = dict(target="a", instrument="band", start_s=1100.0, plan=FramePlan(1e3, 1))
    exposures = [
        FOUR[0],
        OwnNoise("own", pointing=Pointing(110.0), noise=cut, **second),
    ]
    charge = jnp.arange(18.0).reshape(2, 3, 3) * 100
    noise = law(SKY, observatory, exposures, noise_charge=charge).pixels.noise
    wanted = (charge + 10) * jnp.array([1, 2])[:, None, None]
    np.testing.assert_allclose(noise.before, wanted, rtol=1e-12)
    np.testing.assert_allclose(noise.after, jnp.stack((jnp.full((3, 3), 4.0), last)))
    free = law(SKY, observatory, exposures)
    plain = law(SKY, observatory, [exposures[0], visit("own", 1100.0, 110)])
    ratio = free.pixels.noise.before / plain.pixels.noise.before
    np.testing.assert_allclose(ratio[0], 1, rtol=1e-12)
    np.testing.assert_allclose(ratio[1], 2, rtol=1e-12)
    # Frames of the camera follow it as well.
    keys = jax.random.split(jax.random.key(0), 400)
    drawn = jax.lax.map(
        lambda key: simulate(SKY, observatory, exposures, key, windows=1)[1].data, keys
    )
    spread = drawn.var(axis=0) / free.pixels.variance[1]
    np.testing.assert_allclose(spread.mean(), 1, atol=4 * (2 / 400 / 9) ** 0.5)


def test_calls_that_make_no_sense_are_refused():
    """Fails if a wrong call gives a number."""
    observatory = telescope()
    start = settled(SKY, observatory, SHARED)

    def refused(match, exposures=FOUR, state=start, model=observatory, **options):
        with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match=match):
            law(SKY, model, exposures, state, **options)

    pointing = Shared("error", lambda _, o: o.telescope.pointing_error_mas, 1.0)
    refused("replaces", state=settled(SKY, observatory, [pointing]))
    twice = [SHARED[1], replace(SHARED[1], name="again")]
    refused("shared twice", state=settled(SKY, observatory, twice))
    width = Shared("width", lambda _, o: o.telescope.drift.sigma, 1.0)
    refused("free value", state=settled(SKY, observatory, [width]))
    refused("before the light", exposures=FOUR[::-1])
    refused("different identities", exposures=(FOUR[0], FOUR[0]))
    two = [StarImage(("one", "two"), 1e-9), StarImage(("three",), 1e-9)]
    refused("one star image", images=two)
    chip = observatory.detectors["array"].hardware
    chip = eqx.tree_at(lambda h: h.read_noise_e_rms, chip, jnp.array(60.0))
    counter = CountingDetector(chip, em_gain=1000.0, threshold_e=300.0)
    counting = replace(observatory, detectors={"array": counter}, settings={})
    refused("counts", FOUR[:1], None, counting)
    other = Epoch(2460000.5)
    refused("counts time from", FOUR[:1], replace(start, epoch=other))
    joint = law(SKY, observatory, FOUR[:2], start)
    with pytest.raises(ValueError, match="one frame of each"):
        joint.given(frames_of(joint.pixels.mean[:1], FOUR[:1]))


@pytest.mark.medium(reason="two programs, and the check of twelve calls")
def test_a_new_visit_compiles_nothing(monkeypatch):
    """Fails if a name, a time, a roll, a target or a value traces the camera again.

    Twelve visits of one exposure, each from the state that the one before has left. The
    reference star does not read the planet, so it has a program of its own.
    """
    traces = []

    expand = visit_module._expand

    def counted(*args):
        traces.append(1)
        return expand(*args)

    monkeypatch.setattr(visit_module, "_expand", counted)
    observatory = telescope(n=3)
    state = settled(SKY, observatory, SHARED[:2])
    counts = []
    for i in range(12):
        target = ("a", "reference")[i % 2]
        one = visit(f"visit {i}", 5000.0 * i, 7 * i, target, seconds=100.0 + i)
        joint = law(SKY, observatory, [one], state)
        _, state = joint.given([Frame(one.identity, joint.pixels.mean[0], 0)])
        counts.append(len(traces))
    assert counts == [1] + [2] * 11
    assert state.clock_s == 5000.0 * 11 + 111


@vv.case("joint-likelihood", "uncertainty-quantification")
@pytest.mark.slow(reason="1400 visits of three exposures through the camera")
def test_quoted_errors_are_the_scatter_of_real_frames():
    """Fails if the error of a planet's flux is not what frames of the camera show.

    Each visit has two rolls and a reference star, a drift of 5 nm in two modes and a
    star image, all drawn anew, and electrons that arrive one by one. The flux is read
    from one roll, from both, and from all three. A thousand visits give a scatter to
    2.2 percent, and three times that is allowed.

    By hand, for an image that nobody knows: one roll sees the planet ``p`` against the
    image ``s`` and the noise ``v``, so the information is ``sum(p**2 / (v + s**2))``.
    Two rolls see it in their difference, ``sum((p1 - p2)**2 / (v1 + v2))``. The prior
    of the image and the drift change that by less than a sixth. A reference star twice
    as bright adds more than a second roll does.

    At 20 nm the drift adds a third of the static starlight. What the straight line of
    the law misses is then larger than the noise of a dark detector, and the law fails.
    """
    exposures = (
        FOUR[0],
        replace(FOUR[1], slew_kick_nm=None),
        visit("three", 2300.0, 0, "reference"),
    )
    chosen = {"one": [0], "two": [0, 1], "three": [0, 1, 2]}

    def read_flux(observatory, chosen, sd):
        """The weights of the best estimate of the flux, its error and the law."""
        some = [exposures[i] for i in chosen]
        images = [StarImage([e.identity for e in some], sd)]

        def build(flux):
            one = eqx.tree_at(
                lambda s: s.planets[0].flux_scale, SKY["a"], flux * jnp.ones(1)
            )
            return law({**SKY, "a": one}, observatory, some, images=images)

        joint = build(1.0)
        _, planet = jax.jvp(lambda flux: build(flux).pixels.mean, (1.0,), (1.0,))
        scored, _ = joint.given(frames_of(joint.pixels.mean, some))
        back = scored.solve(planet[..., None])[..., 0]
        information = jnp.vdot(planet, back)
        weights = jnp.zeros((3, 11, 11)).at[jnp.array(chosen)].set(back / information)
        return weights, float(information**-0.5), joint.pixels, planet

    @eqx.filter_jit
    def misses(observatory, sd, weights, mean, keys):
        def one(key):
            images = [StarImage([e.identity for e in exposures], sd)]
            frames = simulate(
                SKY, observatory, exposures, key, images=images, windows=4
            )
            data = jnp.stack([frame.data for frame in frames])
            return jnp.einsum("ceyx,eyx->c", weights, data - mean)

        return jax.lax.map(one, keys, batch_size=50)

    keys = jax.random.split(jax.random.key(0), 1400)
    calm, sd = telescope(MODES, n=11, sigma_nm=5.0, order=28, dark_e_per_s=1.0), 4e-8
    found = {name: read_flux(calm, places, sd) for name, places in chosen.items()}
    weights = jnp.stack([one[0] for one in found.values()])
    quoted = np.array([one[1] for one in found.values()])
    mean = found["three"][2].mean
    drawn = np.asarray(misses(calm, jnp.array(sd), weights, mean, keys[:1000]))
    np.testing.assert_allclose(drawn.std(axis=0) / quoted, 1, atol=3 * 0.022)
    np.testing.assert_allclose(drawn.mean(axis=0) / quoted, 0, atol=4 / 1000**0.5)

    one, planet = found["one"][2:]
    by_hand = [jnp.sum(planet**2 / (one.noise.variance + one.image**2)) ** -0.5]
    two, planet = found["two"][2:]
    apart = planet[0] - planet[1]
    by_hand.append(jnp.sum(apart**2 / two.noise.variance.sum(axis=0)) ** -0.5)
    np.testing.assert_allclose(quoted[:2], by_hand, rtol=1 / 6)
    assert quoted[0] > 2 * quoted[1] > 2 * quoted[2]

    wild = telescope(MODES, n=11, sigma_nm=20.0, order=28)
    weights, error, pixels, _ = read_flux(wild, chosen["three"], 0.0)
    drawn = misses(wild, jnp.zeros(()), weights[None], pixels.mean, keys[1000:])
    assert drawn.std() > 1.5 * error
