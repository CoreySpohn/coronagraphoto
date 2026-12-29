"""The law of a visit with two cameras at once and two stars in turn."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.status import REJECTED
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToySpectrograph
from priorities import Gaussian, GroupedLaw
from scipy.stats import multivariate_normal

import coronagraphoto.frames as frames_module
from coronagraphoto.exposure import Frame, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Instrument
from coronagraphoto.visit import law, settled
from tests.test_visit import (
    BAND,
    KICK,
    MODES,
    SHARED,
    SKY,
    telescope,
    visit,
)

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")


def two_cameras(n=4, red_n=3, red_pixel_arcsec=None, **parts):
    """The telescope of ``test_visit`` with a second camera behind the same mirror."""
    observatory = telescope(MODES, n=n, **parts)
    band = observatory.instruments["band"]
    chip = observatory.detectors["array"].hardware
    hardware = DetectorHardware(
        shape=(red_n, red_n),
        pixel_scale_arcsec=red_pixel_arcsec or chip.pixel_scale_arcsec,
        qe=0.6,
        dark_current_e_per_pixel_s=2 * chip.dark_current_e_per_pixel_s,
        read_noise_e_rms=3.0,
    )
    red = Instrument(
        band.optics,
        "far",
        BandRule.from_band(BAND, order=1),
        Transmission([3300, 3310], [0.3, 0.3]),
    )
    far = IntegratingDetector(hardware, offset_e=3.0)
    wider = replace(
        observatory,
        detectors={**observatory.detectors, "far": far},
        instruments={"band": band, "red": red},
        settings={},
    )
    return wider.with_setting(
        "placed", lambda o: o.telescope.pointing_error_mas, [3.0, 1.0]
    )


def red(*args, **parts):
    """One frame of the second camera."""
    return replace(visit(*args, **parts), instrument="red")


# The first camera looks at two stars in turn. The second one starts and stops while the
# first is exposing, and one slew comes before two exposures that start together.
EXPOSURES = (
    visit("a1", 0.0, 70),
    red("b1", 400.0, 70, seconds=1000.0),
    visit("r1", 1600.0, 0, "reference", slew_kick_nm=KICK),
    red("b2", 1600.0, 0, "reference", seconds=700.0),
    visit("a2", 2700.0, 110),
    red("b3", 3000.0, 110, seconds=900.0),
    visit("r2", 3800.0, 0, "reference"),
)
IMAGES = (
    Leftover(("a1", "a2"), EvenLight(3e-9), common=1),
    Leftover(("r1", "r2"), EvenLight(2e-9), common=1),
    Leftover(("b1", "b3"), EvenLight(4e-9), common=1),
)


def window(a, b, c, d, tau):
    """Covariance of the means of ``exp(-|t - s| / tau)`` over two windows."""

    def twice(x):  # its second derivative is that correlation
        return tau**2 * (np.exp(-abs(x) / tau) + abs(x) / tau)

    four = twice(b - c) - twice(a - c) - twice(b - d) + twice(a - d)
    return four / (b - a) / (d - c)


def drift_in_closed_form(process, exposures):
    """Mean, covariance and scatter of the window means and the end, mode by mode."""
    spans = [
        (float(e.start_s), float(e.start_s + e.plan.live_time_s)) for e in exposures
    ]
    end = max(stop for _, stop in spans)
    parts = []
    for name, sigma, tau in zip(
        process.names, np.asarray(process.sigma), np.asarray(process.tau_s), strict=True
    ):
        covariance = np.ones((len(spans) + 1,) * 2)
        for i, (a, b) in enumerate(spans, 1):
            left = np.exp(-(end - b) / tau) - np.exp(-(end - a) / tau)
            covariance[0, i] = covariance[i, 0] = tau * left / (b - a)
            for j, (c, d) in enumerate(spans, 1):
                covariance[i, j] = window(a, b, c, d, tau)
        covariance = sigma**2 * covariance
        mean = np.zeros(len(spans) + 1)
        square = np.full(len(spans) + 1, sigma**2)
        for e in exposures:
            kick = e.slew_kick_nm
            if kick is None or name not in kick.names:
                continue
            [value], [[sd]] = map(np.asarray, (kick.mean, kick.root))

            def average(a, b, tau, at=float(e.start_s)):
                first = max(a, at)
                if b <= first:
                    return 0.0
                fall = np.exp(-(first - at) / tau) - np.exp(-(b - at) / tau)
                return tau * fall / (b - a)

            passed = np.array(
                [np.exp(-(end - e.start_s) / tau)]
                + [average(a, b, tau) for a, b in spans]
            )
            twice = np.array(
                [passed[0] ** 2] + [average(a, b, tau / 2) for a, b in spans]
            )
            mean = mean + value * passed
            covariance = covariance + sd**2 * np.outer(passed, passed)
            square = square + (value**2 + sd**2) * twice
        parts.append((mean, covariance, square - mean**2))
    return parts


def dense(observatory, exposures, images):
    """The joint normal law of all pixels, state and data, from the public camera."""
    parts = drift_in_closed_form(observatory.telescope.drift, exposures)
    values = np.array([1.0, 25.4, 3.0, 1.0])
    count, modes = len(exposures), len(MODES)
    size = 4 + modes + modes * count
    unknown = np.zeros((size, size))
    unknown[:4, :4] = np.diag([0.3, 2.0, 2.0, 2.0]) ** 2
    for m, (_, covariance, _) in enumerate(parts):
        ends = [4 + m, *(4 + modes + modes * e + m for e in range(count))]
        unknown[np.ix_(ends, ends)] = covariance

    @eqx.filter_jit
    def moments(values, nm, spread, exposure):
        sky = dict(SKY)
        sky["a"] = eqx.tree_at(lambda s: s.planets[0].flux_scale, SKY["a"], values[:1])
        o = eqx.tree_at(
            lambda o: (
                o.telescope.area_m2,
                o.settings["placed"].telescope.pointing_error_mas,
            ),
            observatory,
            (values[1], values[2:]),
        )
        ready = prepare(sky, o, exposure)
        light = collect(ready, Wavefront(MODES, nm, spread))
        charge = light.charge.weigh("component", jnp.ones(6))
        return read(ready, charge).data, (charge.data, light.starlight_e)

    mean, rows, noise, light = [], [], [], []
    for e, exposure in enumerate(exposures):
        nm = jnp.array([part[0][1 + e] for part in parts])
        spread = jnp.diag(jnp.sqrt(jnp.array([part[2][1 + e] for part in parts])))
        value, (charge, star) = moments(jnp.array(values), nm, spread, exposure)
        by_value = jax.jacfwd(moments, has_aux=True)(values, nm, spread, exposure)[0]
        by_mode = jax.jacfwd(moments, 1, has_aux=True)(values, nm, None, exposure)[0]
        row = np.zeros((value.size, size))
        row[:, :4] = by_value.reshape(value.size, 4)
        at = 4 + modes + modes * e
        row[:, at : at + modes] = by_mode.reshape(value.size, modes)
        chip = observatory.detectors[
            observatory.instruments[exposure.instrument].detector
        ].hardware
        dark = chip.dark_current_e_per_pixel_s * exposure.plan.live_time_s
        noise.append(np.ravel(charge) + float(dark) + chip.read_noise_e_rms**2)
        mean.append(np.asarray(value))
        rows.append(row)
        light.append(float(star))
    sizes = [each.size for each in mean]
    starts = np.cumsum([0, *sizes])
    rows = np.vstack(rows)
    covariance = rows @ unknown @ rows.T + np.diag(np.concatenate(noise))
    for image in images:
        seen = [i for i, e in enumerate(exposures) if e.identity in image.exposures]
        column = np.zeros((starts[-1], sizes[seen[0]]))
        for i in seen:
            (even,) = image.parts
            size = light[i] * even.floor
            column[starts[i] : starts[i + 1]] = size * np.eye(sizes[i])
        covariance += column @ column.T
    state = np.array([*values, *(part[0][0] for part in parts)])
    kept = slice(0, 4 + modes)
    return (
        mean,
        covariance,
        state,
        unknown[kept, kept],
        rows @ unknown[:, kept],
    )


def arrays(frames):
    """The data of frames on one axis."""
    return np.concatenate([np.ravel(frame.data) for frame in frames])


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="two cameras, and the camera's derivatives twice for each")
def test_two_cameras_and_two_stars_are_one_dense_normal_law():
    """Fails if the drift of overlapping windows, a shared value or an image is wrong.

    Two detectors of different shapes, windows that overlap in part and in full, one
    slew, one planet that both see, and three star images, two of them alternating.
    One pixel of each camera is lost. Everything is compared with matrices written out
    from ``collect`` and the closed form of the drift.
    """
    observatory = two_cameras()
    state = settled(SKY, observatory, SHARED)
    mean, covariance, means, prior, cross = dense(observatory, EXPOSURES, IMAGES)
    joint = law(SKY, observatory, EXPOSURES, state, image=IMAGES)
    assert isinstance(joint.pixels, GroupedLaw)
    assert joint.groups == ((0, 4), (1, 3, 5), (2, 6))
    center = joint.by_exposure(joint.pixels.center)
    variance = joint.by_exposure(joint.pixels.variance)
    for i, wanted in enumerate(mean):
        np.testing.assert_allclose(center[i], wanted, rtol=1e-9)
    mean = np.concatenate([np.ravel(each) for each in mean])
    np.testing.assert_allclose(
        np.concatenate([np.ravel(each) for each in variance]),
        np.diag(covariance),
        rtol=1e-9,
    )

    rng = np.random.default_rng(0)
    data = mean + np.linalg.cholesky(covariance) @ rng.standard_normal(mean.size)
    frames, start = [], 0
    used = np.ones(mean.size, bool)
    for i, (exposure, each) in enumerate(zip(EXPOSURES, center, strict=True)):
        status = np.zeros(each.shape, np.int32)
        if i in (1, 4):
            status[1, 2] = REJECTED
        used[start : start + each.size] = status.ravel() == 0
        here = data[start : start + each.size].reshape(each.shape)
        frames.append(Frame(exposure.identity, here, status))
        start += each.size

    miss, inner = (data - mean)[used], covariance[np.ix_(used, used)]
    gain = np.linalg.solve(inner, cross[used]).T
    posterior = prior - gain @ cross[used]
    width = np.sqrt(np.diag(posterior))

    @eqx.filter_jit
    def score(frames):
        return law(SKY, observatory, EXPOSURES, state, image=IMAGES).given(frames)

    for scored, after in (joint.given(frames), score(frames)):
        wanted = multivariate_normal(cov=inner).logpdf(miss)
        np.testing.assert_allclose(scored.log_prob, wanted, atol=1e-8, rtol=0)
        found = (after.belief.mean - (means + gain @ miss)) / width
        np.testing.assert_allclose(found, 0, atol=1e-8)
        found = after.belief.root @ after.belief.root.T / np.outer(width, width)
        np.testing.assert_allclose(found, posterior / np.outer(width, width), atol=1e-8)
        assert after.clock_s == 4800.0
    off = [f.data - each for f, each in zip(frames, center, strict=True)]
    solved = scored.solve(joint.arrange([each[..., None] for each in off]))
    solved = np.concatenate([np.ravel(x) for x in joint.by_exposure(solved)])
    due = np.linalg.solve(inner, miss) * np.sqrt(np.diag(inner))
    np.testing.assert_allclose(solved[used] * np.sqrt(np.diag(inner)), due, atol=1e-7)
    assert not np.any(solved[~used])


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="four laws of two cameras")
def test_order_does_not_matter_and_parts_give_the_whole():
    """Fails if a law depends on the order of a call, or a state loses a camera.

    The exposures are scored in reverse, and then in two calls that are cut where no
    camera exposes. A cut while the second camera still runs is refused.
    """
    observatory = two_cameras()
    start = settled(SKY, observatory, SHARED)
    joint = law(SKY, observatory, EXPOSURES, start, image=IMAGES)
    frames, _ = joint.sample(jax.random.key(0))
    assert [f.exposure for f in frames] == [e.identity for e in EXPOSURES]
    assert [f.data.shape for f in frames] == [(4, 4), (3, 3)] * 3 + [(4, 4)]
    scored, after = joint.given(frames)
    back = law(SKY, observatory, EXPOSURES[::-1], start, image=IMAGES)
    again, turned = back.given(frames[::-1])
    np.testing.assert_allclose(again.log_prob, scored.log_prob, atol=1e-8, rtol=0)
    np.testing.assert_allclose(turned.belief.mean, after.belief.mean, rtol=1e-8)
    names = joint.belief.names
    np.testing.assert_allclose(
        back.belief.select(names).mean, joint.belief.mean, atol=1e-10
    )

    # The first camera alone needs no groups. Its image ends the first call.
    ahead = (
        *EXPOSURES[:2],
        *(replace(e, start_s=e.start_s + 3000) for e in EXPOSURES[:2]),
    )
    ahead = (
        ahead[0],
        ahead[1],
        replace(ahead[2], identity="a3"),
        replace(ahead[3], identity="b4"),
    )
    images = (
        Leftover(("a1",), EvenLight(3e-9), common=1),
        Leftover(("a3",), EvenLight(3e-9), common=1),
    )
    whole = law(SKY, observatory, ahead, start, image=images)
    frames, _ = whole.sample(jax.random.key(1))
    score, end = whole.given(frames)
    first, state = law(SKY, observatory, ahead[:2], start, image=images[0]).given(
        frames[:2]
    )
    second, state = law(SKY, observatory, ahead[2:], state, image=images[1]).given(
        frames[2:]
    )
    np.testing.assert_allclose(
        first.log_prob + second.log_prob, score.log_prob, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(state.belief.mean, end.belief.mean, rtol=1e-8)
    np.testing.assert_allclose(
        state.belief.root @ state.belief.root.T,
        end.belief.root @ end.belief.root.T,
        rtol=1e-8,
        atol=1e-10,
    )
    assert state.clock_s == end.clock_s

    _, state = law(SKY, observatory, EXPOSURES[:1], start).given(frames[:1])
    with pytest.raises(eqx.EquinoxRuntimeError, match="scored in one call"):
        law(SKY, observatory, EXPOSURES[1:2], state)


def pair(second, seconds=(10.0, 10.0), slews=(None, None)):
    """An exposure of the first camera at 0 s, and one of the second camera."""
    a = visit("a", 0.0, 70, seconds=seconds[0], slew_kick_nm=slews[0])
    return a, red("b", second, 70, seconds=seconds[1], slew_kick_nm=slews[1])


TWO_INSIDE = (*pair(100.0, (1000.0, 200.0)), red("c", 500.0, 70, seconds=200.0))


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="five programs for five orders of starts and stops")
@pytest.mark.parametrize(
    ("given", "meant"),
    [
        (pair(5.0, (10.0, 1.1)), pair(5.0, (10.0, 1.1))),
        (pair(0.0, (100.0, 100.8)), pair(0.0, (100.0, 100.8))),
        (pair(0.4, slews=(None, KICK)), pair(0.4, slews=(KICK, None))),
        (pair(0.4, slews=(KICK, KICK)), pair(0.4, slews=(KICK, None))),
        (pair(9.7, slews=(None, KICK)), pair(10.0, slews=(None, KICK))),
        (TWO_INSIDE, TWO_INSIDE),
    ],
    ids=["inside", "stops", "slew of the second", "slew of both", "after", "two"],
)
def test_rounded_starts_keep_every_window_and_one_slew(given, meant):
    """Fails if a rounding of 1 s changes a window, a slew or the clock.

    The second camera exposes inside the first one, stops 0.8 s after it, or starts
    0.4 s after it, which is together, so that one slew acts at the first start. Or it
    starts 0.3 s before the end of the first, and then follows it, after a slew, also
    in a call of its own. Or it exposes twice while the first one runs. The drift has
    the closed form of the exposures that are meant.
    """
    observatory = two_cameras()
    rounded = [replace(e, start_rounded_to_s=1.0) for e in given]
    joint = law(SKY, observatory, rounded)
    belief, process = joint.pixels.belief, observatory.telescope.drift
    parts = drift_in_closed_form(process, meant)
    for mode, (mean, covariance, _) in zip(process.names, parts, strict=True):
        own = belief.select([f"{i}:{mode}" for i in range(len(given))])
        np.testing.assert_allclose(own.mean, mean[1:], atol=1e-10)
        found = own.root @ own.root.T
        np.testing.assert_allclose(found, covariance[1:, 1:], atol=1e-8)
    assert joint.after.clock_s == max(e.start_s + e.plan.live_time_s for e in given)
    if meant[1].start_s == 10.0:
        first = law(SKY, observatory, rounded[:1])
        after = law(SKY, observatory, rounded[1:], first.after).after
        assert after.clock_s == joint.after.clock_s


@pytest.mark.medium(reason="the checks of eleven calls, each with its camera")
def test_calls_of_two_cameras_that_make_no_sense_are_refused():
    """Fails if an overlap, a slew or an image that cannot be gives a number."""
    observatory = two_cameras()

    def refused(match, exposures, **options):
        with pytest.raises((ValueError, eqx.EquinoxRuntimeError), match=match):
            law(SKY, observatory, exposures, **options)

    a, b, together = visit("a", 0.0, 70), red("b", 500.0, 70), red("c", 0.0, 70)
    refused("'d' starts before", (a, b, red("d", 1400.0, 70)))
    refused("no slew can come", (a, replace(b, slew_kick_nm=KICK)))
    other = Gaussian(("astigmatism",), [2.5], [[0.7]])
    differ = replace(a, slew_kick_nm=KICK), replace(together, slew_kick_nm=other)
    refused("two different kicks", differ)
    refused(
        "one pattern",
        (a, together),
        image=Leftover(("a", "c"), EvenLight(1e-9), common=1),
    )
    twice = (
        Leftover(("a",), EvenLight(1e-9), common=1),
        Leftover(("a",), EvenLight(2e-9), common=1),
    )
    refused("one leftover only", (a, together), image=twice)
    refused(
        "scored together",
        (a,),
        image=Leftover(("a", "gone"), EvenLight(1e-9), common=1),
    )
    refused("noise_charge", (a, together), noise_charge=(jnp.zeros((4, 4)),))
    refused("not longer than the rounding", (replace(a, start_rounded_to_s=1000.0),))
    with pytest.raises(ValueError, match="one pattern"):
        image = Leftover(("a", "c"), EvenLight(1e-9), common=1)
        simulate(SKY, observatory, (a, together), jax.random.key(0), image=image)

    @eqx.filter_jit
    def traced(kick, again):
        both = replace(a, slew_kick_nm=kick), replace(together, slew_kick_nm=again)
        return law(SKY, observatory, both).pixels.belief.mean

    assert np.all(np.isfinite(traced(KICK, KICK)))
    with pytest.raises(eqx.EquinoxRuntimeError, match="two different kicks"):
        traced(KICK, other)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="one law of two detectors, with a held charge")
def test_a_held_charge_of_each_shape():
    """Fails if the charge of one camera cannot go back into a law of two."""
    observatory = two_cameras()
    exposures = EXPOSURES[:2]
    joint = law(SKY, observatory, exposures)
    assert {n: c.shape for n, c in joint.charge.items()} == {"a1": (4, 4), "b1": (3, 3)}
    held = law(SKY, observatory, exposures[::-1], noise_charge=joint.charge)
    for one, other in zip(joint.pixels.groups, held.pixels.groups[::-1], strict=True):
        np.testing.assert_allclose(one.noise.before, other.noise.before)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="a simulation of two detectors, plain and compiled")
def test_one_drift_and_one_slew_reach_all_cameras(monkeypatch):
    """Fails if a simulation draws a drift or a slew for each camera.

    Two cameras whose exposures run in the same seconds are handed the same wavefront
    in every window, also with a slew that only one of them names.
    """
    observatory = two_cameras()
    exposures = visit("a", 0.0, 70, slew_kick_nm=KICK), red("b", 0.0, 70)
    calm = replace(exposures[0], slew_kick_nm=None), exposures[1]

    def draw(key, exposures=exposures):
        return simulate(SKY, observatory, exposures, key, windows=3)

    frames = draw(jax.random.key(0))
    assert [f.data.shape for f in frames] == [(4, 4), (3, 3)]
    compiled = eqx.filter_jit(draw)(jax.random.key(0))
    for one, other in zip(compiled, frames, strict=True):
        np.testing.assert_allclose(one.data, other.data, rtol=1e-12)

    handed = []
    on_each = frames_module._on_each_detector

    def watched(function, items, detectors, *args):
        handed.append([np.asarray(item[1]) for item in items])
        return on_each(function, items, detectors, *args)

    monkeypatch.setattr(frames_module, "_on_each_detector", watched)
    draw(jax.random.key(0))
    draw(jax.random.key(0), calm)
    np.testing.assert_array_equal(handed[0][0], handed[0][1])
    kicked = handed[0][1] - handed[1][1]
    assert np.all(abs(kicked[:, 1]) > 0.1) and not np.any(kicked[:, 0])
    np.testing.assert_allclose(
        kicked[1:, 1] / kicked[:-1, 1], np.exp(-1000 / 3 / 3000), rtol=1e-9
    )


@vv.case("joint-likelihood", "solution-verification")
@pytest.mark.medium(reason="400 frames of two images through the camera")
def test_each_star_image_is_drawn_once():
    """Fails if two images share a pattern, or one image changes between exposures."""
    observatory = telescope(n=3, sigma_nm=0.0)
    exposures = tuple(
        visit(name, 1100.0 * i, 70, target)
        for i, (name, target) in enumerate(
            (("a1", "a"), ("r1", "reference"), ("a2", "a"), ("r2", "reference"))
        )
    )
    images = (
        Leftover(("a1", "a2"), EvenLight(3e-6), common=1),
        Leftover(("r1", "r2"), EvenLight(3e-6), common=1),
    )

    def draw(key):
        frames = simulate(SKY, observatory, exposures, key, image=images, windows=1)
        return jnp.stack([f.data.sum() for f in frames])

    drawn = np.asarray(jax.lax.map(draw, jax.random.split(jax.random.key(0), 400)))
    found = np.corrcoef(drawn.T)
    assert found[0, 2] > 0.9 and found[1, 3] > 0.9
    assert abs(found[0, 1]) < 0.2 and abs(found[2, 3]) < 0.2


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="traces the camera and the spectrograph")
def test_a_spectrograph_is_a_camera_like_any_other():
    """Fails if a law needs its cameras to form images, or to share a shape.

    A spectrograph takes frames while the camera exposes. Without a drift the two share
    a planet and an area alone, so the score of both is that of the camera, plus that
    of the spectrograph once the camera's frames are known.
    """
    observatory = two_cameras(red_n=32, red_pixel_arcsec=0.02, sigma_nm=0.0)
    lenslets = ToySpectrograph(BAND, 5, 0.02, 1.6, 40.0, 0.03)
    red_camera = observatory.instruments["red"]
    spectrograph = replace(red_camera, rule=lenslets.rule(BAND), camera=lenslets)
    observatory = replace(
        observatory,
        instruments={**observatory.instruments, "red": spectrograph},
        settings={},
    )
    start = settled(SKY, observatory, SHARED[:2])
    exposures = EXPOSURES[:2]
    joint = law(SKY, observatory, exposures, start)
    frames, _ = joint.sample(jax.random.key(0))
    assert [f.data.shape for f in frames] == [(4, 4), (32, 32)]
    both, after = joint.given(frames)
    first, state = law(SKY, observatory, exposures[:1], start).given(frames[:1])
    state = replace(state, clock_s=None)
    second, state = law(SKY, observatory, exposures[1:], state).given(frames[1:])
    np.testing.assert_allclose(
        both.log_prob, first.log_prob + second.log_prob, atol=1e-7, rtol=0
    )
    np.testing.assert_allclose(after.belief.mean, state.belief.mean, rtol=1e-8)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="simulations of one, two and three exposures")
def test_noise_belongs_to_an_exposure_and_not_to_a_place_in_a_list():
    """Fails if a draw depends on which other exposures are in the call.

    Two cameras that start together after one slew are drawn one by one and in one
    call, without a drift and bit for bit. Then an exposure is inserted before a later
    one, with the drift on.
    """
    observatory = two_cameras(sigma_nm=0.0)
    pair = visit("a", 0.0, 70, slew_kick_nm=KICK), red("b", 0.0, 70, slew_kick_nm=KICK)
    images = (
        Leftover(("a",), EvenLight(3e-6), common=1),
        Leftover(("b",), EvenLight(3e-6), common=1),
    )
    key = jax.random.key(3)

    def draw(exposures, image, observatory=observatory):
        frames = simulate(SKY, observatory, exposures, key, image=image, windows=2)
        return {f.exposure: np.asarray(f.data) for f in frames}

    both = draw(pair, images)
    for one, image in zip(pair, images, strict=True):
        alone = draw((one,), image)
        np.testing.assert_array_equal(alone[one.identity], both[one.identity])
    # The order of the list and of the images is no part of a draw.
    turned = draw(pair[::-1], images[::-1])
    for name in both:
        np.testing.assert_array_equal(turned[name], both[name])
    # Nor is who names the slew. Far from the epoch it has its own second too.
    other = draw((replace(pair[0], slew_kick_nm=None), pair[1]), images)
    np.testing.assert_array_equal(other["b"], both["b"])
    late = [visit("e", s, 0, "reference", slew_kick_nm=KICK) for s in (2.2e9, 2.3e9)]
    one, two = (draw((exposure,), None)["e"] for exposure in late)
    assert np.any(one != two)

    drifting = two_cameras()
    later = visit("c", 9000.0, 70)
    between = red("d", 4000.0, 70)
    without = draw((pair[0], later), images[:1], drifting)
    with_it = draw((pair[0], between, later), images[:1], drifting)
    for name in without:
        np.testing.assert_allclose(with_it[name], without[name], rtol=1e-12)
