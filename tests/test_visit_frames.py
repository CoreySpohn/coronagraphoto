"""What a caller does with the law of a visit, and frames from the camera."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.readout import RampReadout
from hwoutils.epoch import Epoch
from hwoutils.status import NONFINITE, PIXEL_UNKNOWN, REJECTED, is_unknown
from optixstuff import FramePlan, Pointing
from optixstuff.light import Wavefront
from priorities import Gaussian, GridNoise
from scipy.ndimage import gaussian_filter

import coronagraphoto.frames as frames_module
import coronagraphoto.visit as visit_module
from coronagraphoto.exposure import Frame, check_exposures, prepare
from coronagraphoto.frames import _collect_in_windows, simulate
from coronagraphoto.leftover import EvenLight, Leftover, ModelErrors
from coronagraphoto.observation import collect, read
from coronagraphoto.visit import Shared, law, settled
from tests.test_visit import (
    FOUR,
    MODES,
    SHARED,
    SKY,
    frames_of,
    system,
    telescope,
    visit,
)

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")


@vv.case("joint-likelihood", "solution-verification")
@pytest.mark.medium(reason="five laws of two exposures, and the peak of a posterior")
def test_a_drift_found_far_away_is_expanded_again():
    """Fails if the expansion about a found drift adds a slew twice, or lets it fade.

    Noiseless frames after a gap of 5000 s, with memories of 1500 and 3000 s. Together
    the two modes stand at three standard deviations of the drift, and a slew that is
    known to add 10 nm comes between the exposures. The law is expanded about what it
    found until that stays. This has to be the peak of the posterior with the camera
    itself in place of the line: the slope there, over the width of the posterior, falls
    from more than ten to less than one. The rest is light that the law averages over.
    """
    observatory = telescope(MODES, n=9, sigma_nm=5.0, order=28)
    slew = Gaussian(("astigmatism",), [10.0], [[0.5]])
    exposures = (
        visit("one", 5000.0, 70),
        visit("two", 6100.0, 110, slew_kick_nm=slew),
    )
    memory_s = np.array([1500.0, 3000.0])
    after_s = np.array([[0.0], [1100.0]]) + np.linspace(0, 1000, 1001)
    path = 10.6 * np.exp(-after_s[..., None] / memory_s)
    path[1, :, 1] += 10 * np.exp(-(after_s[1] - 1100) / 3000)

    def camera(exposure, nm):
        ready = prepare(SKY, observatory, exposure)
        return read(ready, collect(ready, Wavefront(MODES, nm)).charge).data

    frames = [
        Frame(e.identity, camera(e, nm), 0)
        for e, nm in zip(exposures, path.mean(axis=1), strict=True)
    ]
    start, about = settled(SKY, observatory, clock_s=0.0), None
    found, slopes = [], []
    for _ in range(5):
        joint = law(SKY, observatory, exposures, start, about=about)
        about = joint.given(frames)[0].belief
        prior = joint.belief.root[2:] @ joint.belief.root[2:].T
        noise = joint.pixels.noise.variance

        def misfit(nm, joint=joint, prior=prior, noise=noise):
            total = 0.0
            for i, exposure in enumerate(exposures):
                miss = frames[i].data - camera(exposure, nm[2 * i : 2 * i + 2])
                total += jnp.sum(miss**2 / noise[i])
            away = nm - joint.belief.mean[2:]
            return (total + away @ jnp.linalg.solve(prior, away)) / 2

        found.append(np.asarray(about.mean[2:]))
        slopes.append(jnp.linalg.norm(about.root[2:].T @ jax.grad(misfit)(found[-1])))
    np.testing.assert_allclose(
        joint.belief.mean[2:], [0, 0, 0, 30 * (1 - np.exp(-1 / 3))]
    )
    assert abs(found[4] - found[3]).max() < 1e-3
    assert slopes[0] > 10 and slopes[4] < 1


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

    # A trial with an impossible noise is refused too, and a fit can go on from there.
    def trial(dark):
        there = eqx.tree_at(
            lambda o: o.detectors["array"].hardware.dark_current_e_per_pixel_s,
            observatory,
            dark,
        )
        scored, state = law(SKY, there, calm[:1], start).given(frames[:1])
        return state.belief.mean.sum(), scored.log_prob

    slope, score = jax.grad(trial, has_aux=True)(jnp.array(-5.0))
    assert score == -jnp.inf and jnp.isfinite(slope)
    # A record that says so itself is not refused: time and the slew go on.
    empty = Frame("two", frames[1].data, REJECTED)
    scored, passed = law(SKY, observatory, FOUR[1:2], state).given([empty])
    assert scored.log_prob == 0 and passed.clock_s == 2100.0
    assert passed.belief.mean[4] > state.belief.mean[4]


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

    exposures = [FOUR[0], visit("own", 1100.0, 110, noise=cut)]
    charge = jnp.arange(18.0).reshape(2, 3, 3) * 100
    with pytest.raises(ValueError, match="noise_charge"):
        law(SKY, observatory, exposures, noise_charge=charge)
    named = {"own": charge[1], "one": charge[0]}
    with pytest.raises(ValueError, match="noise_charge"):
        law(
            SKY,
            observatory,
            exposures,
            noise_charge={"own": charge[1], "other": charge[0]},
        )
    noise = law(SKY, observatory, exposures, noise_charge=named).pixels.noise
    wanted = (charge + 10) * jnp.array([1, 2])[:, None, None]
    np.testing.assert_allclose(noise.before, wanted, rtol=1e-12)
    np.testing.assert_allclose(noise.after, jnp.stack((jnp.full((3, 3), 4.0), last)))
    free = law(SKY, observatory, exposures)
    plain = law(SKY, observatory, [exposures[0], visit("own", 1100.0, 110)])
    ratio = free.pixels.noise.before / plain.pixels.noise.before
    np.testing.assert_allclose(ratio[0], 1, rtol=1e-12)
    np.testing.assert_allclose(ratio[1], 2, rtol=1e-12)
    with pytest.raises(ValueError, match="set of one"):
        visit("own", 1100.0, 110, noise=GridNoise(last, last))
    # Frames of the camera follow it as well.
    keys = jax.random.split(jax.random.key(0), 400)
    drawn = jax.lax.map(
        lambda key: simulate(SKY, observatory, exposures, key, windows=1)[1].data, keys
    )
    spread = drawn.var(axis=0) / free.pixels.variance[1]
    np.testing.assert_allclose(spread.mean(), 1, atol=4 * (2 / 400 / 9) ** 0.5)


@vv.case("joint-likelihood", "code-verification")
def test_a_star_image_is_in_the_units_of_the_record():
    """Fails if an image adds more to a law than its charge adds to a record.

    Two ramps of four groups report three quarters of what they collect. The pixels are
    coupled, so those at the edge of the array lose charge. The image is that of the
    light before that, and the loss is none of its own.
    """
    ipc = InterpixelCapacitance([[0.0, 0.01, 0.0], [0.02, 0, 0.01], [0, 0.01, 0]])
    observatory = telescope(n=3, readout=RampReadout(4), ipc=ipc)
    chip = observatory.detectors["array"]
    exposures = (FOUR[0], visit("two", 1100.0, 110, seconds=300.0))
    joint = law(
        SKY,
        observatory,
        exposures,
        image=Leftover(("one", "two"), EvenLight(4e-8), common=1),
    )
    for i, exposure in enumerate(exposures):
        ready = prepare(SKY, observatory, exposure)
        light = collect(ready).starlight_e * 4e-8
        empty = jnp.zeros((3, 3))
        adds = chip.read_out(empty + light, ready.plan) - chip.read_out(
            empty, ready.plan
        )
        np.testing.assert_allclose(adds[1, 1], 0.75 * light, rtol=1e-9)
        np.testing.assert_allclose(joint.pixels.image.size[i], adds[1, 1], rtol=1e-9)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="three programs for an exposure that turns")
def test_a_turning_exposure_is_the_sum_of_its_windows(monkeypatch):
    """Fails if each wavefront sees the roll of the whole exposure.

    The exposure turns by 40 degrees while astigmatism grows, in two windows. Each has
    half of the frames. The star image counts for the light of both. What the camera
    does not know in the second one alone, the frame does not know.
    """
    observatory = telescope()
    sky = {"a": system(contrast=0.1)}
    nm, pattern = jnp.array([[0.0], [200.0]]), jnp.full((5, 5), 1e-3)

    def ready_for(start_s, seconds, first_deg, last_deg):
        exposure = visit("one", start_s, 0, seconds=seconds)
        turning = Pointing(first_deg, roll_stop_deg=last_deg)
        return prepare(sky, observatory, replace(exposure, pointing=turning))

    whole = ready_for(0.0, 1000.0, 70.0, 110.0)
    charge, _, star, starlight_e = _collect_in_windows((whole, nm), MODES[1:], 1)
    got = charge + starlight_e * pattern
    parts = [
        collect(ready, Wavefront(MODES[1:], one))
        for ready, one in (
            (ready_for(0.0, 500.0, 70.0, 90.0), nm[0]),
            (ready_for(500.0, 500.0, 90.0, 110.0), nm[1]),
        )
    ]
    assert all(one.missing_e[1] == 0 for one in parts)
    want = sum(one.total().data + one.starlight_e * pattern for one in parts)
    np.testing.assert_allclose(got, want, rtol=1e-9)
    np.testing.assert_allclose(star, sum(one.charge.data[0] for one in parts))

    def late(part, wavefront, **options):
        light = collect(part, wavefront, **options)
        word = jnp.where(part.start_s > 400.0, PIXEL_UNKNOWN, 0).astype(jnp.int32)
        return eqx.tree_at(lambda x: x.charge.status, light, light.charge.status | word)

    monkeypatch.setattr(frames_module, "collect", late)
    _, words, *_ = _collect_in_windows((whole, nm), MODES[1:], 1)
    assert np.all(is_unknown(words))


@vv.case("joint-likelihood", "code-verification")
def test_one_rule_says_when_exposures_overlap():
    """Fails if a law, a simulation and the check of a program disagree.

    Starts that were rounded to 1 s may overlap by half of that, and nobody has to say
    that the first exposure comes before the epoch.
    """
    observatory = telescope(n=3)
    first = visit("a", -100.0, 70, start_rounded_to_s=1.0)

    def accepted(second, call):
        try:
            call((first, second))
        except (ValueError, RuntimeError) as error:
            assert "'a'" in str(error)
            return False
        return True

    for start_s, fine in ((899.7, True), (899.3, False)):
        calls = (
            lambda pair: check_exposures(SKY, observatory, pair),
            lambda pair: law(SKY, observatory, pair, settled(SKY, observatory)),
            lambda pair: simulate(SKY, observatory, pair, jax.random.key(0), windows=1),
        )
        second = visit("b", start_s, 110)
        assert [accepted(second, call) for call in calls] == [fine] * 3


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
    flux = SHARED[0].where(SKY, observatory)
    alias = eqx.tree_at(lambda s: s["reference"].planets[0].flux_scale, SKY, flux)
    with pytest.raises(ValueError, match="two places"):
        law(alias, observatory, FOUR, start)
    star = Shared("star", lambda sky, _: sky["a"].star.flux_scale, 1.0)
    imaginary = eqx.tree_at(lambda s: s["a"].star.flux_scale, SKY, jnp.array(1j))
    with pytest.raises(TypeError, match="real numbers"):
        settled(imaginary, observatory, [star])
    none = eqx.tree_at(lambda s: s["a"].star.flux_scale, SKY, jnp.zeros(0))
    with pytest.raises(ValueError, match="without entries"):
        settled(none, observatory, [star])
    width = Shared("width", lambda _, o: o.telescope.drift.sigma, 1.0)
    refused("free value", state=settled(SKY, observatory, [width]))
    early = (FOUR[0], visit("two", 900.0, 110))
    refused("'two' starts before", exposures=early)

    def blurred(detector, charge, plan):
        """A noise that somebody states with another coupling than the detector's."""
        noise = detector.noise(charge, plan)
        turned = noise.kernel[:, ::-1]
        return GridNoise(noise.before[None], noise.after[None], turned)

    coupled = telescope(coupled=True)
    dark = jnp.zeros(coupled.detectors["array"].charge_grid.shape)
    pair = [
        prepare(SKY, coupled, one) for one in (FOUR[0], replace(FOUR[0], noise=blurred))
    ]
    with pytest.raises(eqx.EquinoxRuntimeError, match="one coupling between"):
        visit_module._join_noise(pair, [dark, dark])
    refused("different identities", exposures=(FOUR[0], FOUR[0]))
    other = Epoch(2460000.5)
    refused("counts time from", FOUR[:1], replace(start, epoch=other))
    joint = law(SKY, observatory, FOUR[:2], start)
    with pytest.raises(ValueError, match="one frame of each"):
        joint.given(frames_of(joint.pixels.center[:1], FOUR[:1]))


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="one law with known and one with traced numbers")
def test_a_state_belongs_to_the_drift_that_made_it():
    """Fails if a state made at 2 nm of drift serves a telescope that drifts by 20 nm.

    The law would expect 2 nm in the first window. It refuses at once, or when the
    program runs if the drift is traced, and takes the drift of the state in both.
    """
    observatory, one = telescope(n=3), FOUR[:1]
    state = settled(SKY, observatory)
    with pytest.raises(ValueError, match="another drift"):
        law(SKY, telescope(n=3, sigma_nm=20.0), one, state)

    @eqx.filter_jit
    def spread(sigma_nm):
        moved = eqx.tree_at(
            lambda o: o.telescope.drift.sigma, observatory, sigma_nm[None]
        )
        return law(SKY, moved, one, state).belief.root

    expected = law(SKY, observatory, one, state).belief.root
    np.testing.assert_allclose(spread(jnp.array(2.0)), expected, rtol=1e-12)
    with pytest.raises(eqx.EquinoxRuntimeError, match="another drift"):
        spread(jnp.array(20.0))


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
        _, state = joint.given([Frame(one.identity, joint.pixels.center[0], 0)])
        counts.append(len(traces))
    assert counts == [1] + [2] * 11
    assert state.clock_s == 5000.0 * 11 + 111


def counted(frame_s, frames):
    """Two rolls of a planet on a detector that counts photons, and the flux unknown."""
    observatory = telescope(MODES, n=9, sigma_nm=2.0)
    chip = observatory.detectors["array"].hardware
    chip = eqx.tree_at(
        lambda h: (h.read_noise_e_rms, h.clock_induced_charge_e_per_pixel_frame),
        chip,
        (jnp.array(60.0), jnp.array(0.002)),
    )
    counter = CountingDetector(chip, em_gain=1000.0, threshold_e=300.0)
    observatory = replace(observatory, detectors={"array": counter}, settings={})
    rolls = (visit("one", 0.0, 70), visit("two", 4e5, 110))
    plan = FramePlan(frame_s, frames)
    exposures = tuple(replace(one, plan=plan) for one in rolls)
    flux = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 100.0)
    return observatory, exposures, settled(SKY, observatory, [flux])


@vv.case("joint-likelihood", "code-verification")
def test_a_law_of_counted_frames_has_the_moments_of_the_detector():
    """Fails if a law of counts takes another variance than that of the counts.

    Leftover light adds what the detector counts of it in the light that a pixel holds,
    which is here a half less in the fullest pixel than in the emptiest.
    """
    observatory, exposures, state = counted(20.0, 100)
    names = [one.identity for one in exposures]
    leftover = Leftover(names, (ModelErrors(0.1), EvenLight(1e-9)))
    joint = law(SKY, observatory, exposures, state, image=leftover)
    chip, plan = observatory.detectors["array"], exposures[0].plan
    for noise, name in zip(joint.pixels.noise.after, names, strict=True):
        charge = joint.charge[name]
        np.testing.assert_allclose(noise, chip.variance(charge, plan), rtol=1e-12)
    np.testing.assert_array_equal(joint.pixels.noise.before, 0.0)
    assert np.all(joint.pixels.center < 100)
    for size, one in zip(joint.pixels.image.size, exposures, strict=True):
        charge = joint.charge[one.identity]
        star = collect(prepare(SKY, observatory, one))
        light = 0.1 * gaussian_filter(star.charge.data[0], 2, mode="nearest")
        light = np.hypot(light, 1e-9 * star.starlight_e)
        more, less = (chip.read_out(charge + x * light, plan) for x in (0.01, -0.01))
        np.testing.assert_allclose(size, (more - less) / 0.02, rtol=1e-3)
        assert size.min() < 0.8 * size.max()


@vv.case("joint-likelihood", "uncertainty-quantification")
@pytest.mark.medium(reason="one law, and 400 visits through the camera")
@pytest.mark.parametrize("electrons", [0.01, 0.1, 0.5])
def test_quoted_errors_of_counted_frames_are_their_scatter(electrons):
    """Fails if a normal law of counts quotes another error than the real one.

    ``electrons`` is what the planet puts into its brightest pixel in one
    frame.  Each case takes the same time, so only the filling of a frame
    differs between them.
    """
    # The planet puts 0.0544 electrons a second into that pixel.
    frame_s = electrons / 0.0544
    observatory, exposures, state = counted(frame_s, round(5000.0 / frame_s))
    joint = law(SKY, observatory, exposures, state)

    @eqx.filter_jit
    def fits(keys):
        def fit(key):
            frames = simulate(SKY, observatory, exposures, key, windows=2)
            belief = joint.given(frames)[0].belief
            at = belief.names.index("planet[0]")
            return belief.mean[at], jnp.linalg.norm(belief.root[at])

        return jax.lax.map(fit, keys)

    found, quoted = map(np.asarray, fits(jax.random.split(jax.random.key(3), 400)))
    off = (found - 1) / quoted
    # tol: statistical, 400 draws give a scatter to 3.5 percent and a mean to 0.05
    assert abs(off.mean()) < 0.2 and 0.88 < off.std() < 1.12, (off.mean(), off.std())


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
        names = [e.identity for e in some]
        image = Leftover(names, EvenLight(sd), common=1) if sd else None

        def build(flux):
            one = eqx.tree_at(
                lambda s: s.planets[0].flux_scale, SKY["a"], flux * jnp.ones(1)
            )
            return law({**SKY, "a": one}, observatory, some, image=image)

        joint = build(1.0)
        _, planet = jax.jvp(lambda flux: build(flux).pixels.center, (1.0,), (1.0,))
        scored, _ = joint.given(frames_of(joint.pixels.center, some))
        back = scored.solve(planet[..., None])[..., 0]
        information = jnp.vdot(planet, back)
        weights = jnp.zeros((3, 11, 11)).at[jnp.array(chosen)].set(back / information)
        return weights, float(information**-0.5), joint.pixels, planet

    @eqx.filter_jit
    def misses(observatory, sd, weights, mean, keys):
        def one(key):
            image = Leftover([e.identity for e in exposures], EvenLight(sd), common=1)
            frames = simulate(SKY, observatory, exposures, key, image=image, windows=4)
            data = jnp.stack([frame.data for frame in frames])
            return jnp.einsum("ceyx,eyx->c", weights, data - mean)

        return jax.lax.map(one, keys, batch_size=50)

    keys = jax.random.split(jax.random.key(0), 1400)
    calm, sd = telescope(MODES, n=11, sigma_nm=5.0, order=28, dark_e_per_s=1.0), 4e-8
    found = {name: read_flux(calm, places, sd) for name, places in chosen.items()}
    weights = jnp.stack([one[0] for one in found.values()])
    quoted = np.array([one[1] for one in found.values()])
    mean = found["three"][2].center
    drawn = np.asarray(misses(calm, jnp.array(sd), weights, mean, keys[:1000]))
    np.testing.assert_allclose(drawn.std(axis=0) / quoted, 1, atol=3 * 0.022)
    np.testing.assert_allclose(drawn.mean(axis=0) / quoted, 0, atol=4 / 1000**0.5)

    one, planet = found["one"][2:]
    by_hand = [jnp.sum(planet**2 / (one.noise.variance + one.image.size**2)) ** -0.5]
    two, planet = found["two"][2:]
    apart = planet[0] - planet[1]
    by_hand.append(jnp.sum(apart**2 / two.noise.variance.sum(axis=0)) ** -0.5)
    np.testing.assert_allclose(quoted[:2], by_hand, rtol=1 / 6)
    assert quoted[0] > 2 * quoted[1] > 2 * quoted[2]

    wild = telescope(MODES, n=11, sigma_nm=20.0, order=28)
    weights, error, pixels, _ = read_flux(wild, chosen["three"], 0.0)
    drawn = misses(wild, jnp.zeros(()), weights[None], pixels.center, keys[1000:])
    assert drawn.std() > 1.5 * error
