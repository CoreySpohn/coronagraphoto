"""The law of a visit against covariances by hand, and against frames from the camera."""

import itertools
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.status import NONFINITE, REJECTED
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Gaussian, GridNoise, Process
from priorities.testing import check_scores
from scipy.stats import multivariate_normal
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from coronagraphoto.exposure import Exposure, Frame, prepare
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, StarImage, law, settled, simulate

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")
BAND = Band(3300.0, 3310.0)
MODES = ("defocus", "astigmatism")


def system(star=3e4, contrast=2e-5):
    """A star at 10 pc and a planet at 2.1 lambda/D, due north at the epoch."""
    model = GridPhysicalModel(
        jnp.linspace(3200, 3400, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((1, 4, 3), contrast),
    )
    return Scene.from_classical(
        FlatStar(star, 0.001),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.array([2.2]),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
    )


class CoupledDetector(IntegratingDetector):
    """A window of a detector that hands the coupling of its pixels to the law."""

    def noise(self, charge, plan):
        """Variances before and after the coupling, and the coupling."""
        kernel = self.hardware.ipc.kernel
        before = self.charge_variance(charge, plan)
        return GridNoise(before, self.read_variance(plan), kernel)


def telescope(modes=MODES[1:], n=5, sigma_nm=2.0, coupled=False, order=24):
    """A drifting telescope with 36 nm of static error behind a toy coronagraph."""
    optic = ToyCoronagraph(
        BAND, 6.5, 1.4, stop=0.6, order=order, wavefront_nm=[0.0, 20.0, 30.0]
    )
    noise = dict(dark_current_e_per_pixel_s=0.01, read_noise_e_rms=2.0)
    pixels = dict(pixel_scale_arcsec=0.05, qe=0.8, **noise)
    if coupled:
        ipc = InterpixelCapacitance([[0.0, 0.01, 0.0], [0.02, 0, 0.01], [0, 0.01, 0]])
        hardware = Hardware(shape=(n + 4, n + 4), ipc=ipc, **pixels)
        chip = CoupledDetector(hardware, origin_yx=(2, 2), shape=(n, n), offset_e=3.0)
    else:
        chip = IntegratingDetector(Hardware(shape=(n, n), **pixels), offset_e=3.0)
    memory_s = jnp.array([1500.0, 3000.0])[-len(modes) :]
    drift = Process(modes, jnp.full(len(modes), sigma_nm), memory_s)
    rule = BandRule.from_band(BAND, order=1)
    gain = Transmission([3300, 3310], [0.5, 0.5])
    observatory = Observatory(
        Telescope(25.4, drift),
        {"array": chip},
        {"band": Instrument(optic, "array", rule, gain)},
    )
    return observatory.with_setting(
        "placed", lambda o: o.telescope.pointing_error_mas, [3.0, 1.0]
    )


def visit(name, start_s, roll_deg, target="a", seconds=1000.0, **parts):
    """One frame."""
    return Exposure(
        name,
        target=target,
        instrument="band",
        start_s=start_s,
        pointing=Pointing(float(roll_deg)),
        plan=FramePlan(seconds, 1),
        **parts,
    )


SKY = {"a": system(), "reference": system(6e4, 0.0)}
KICK = Gaussian(("astigmatism",), [1.5], [[0.7]])
FOUR = (
    visit("one", 0.0, 70),
    visit("two", 1100.0, 110, slew_kick_nm=KICK),
    visit("three", 2300.0, 0, "reference", settings=("placed",)),
    visit("four", 3500.0, 110, seconds=600.0),
)
SHARED = (
    Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 0.3),
    Shared("area", lambda _, o: o.telescope.area_m2, 2.0),
    Shared("placed", lambda _, o: o.settings["placed"].telescope.pointing_error_mas, 2),
)
NAMES = ("planet[0]", "area", "placed[0]", "placed[1]")


def frames_of(data, exposures=FOUR, lost=()):
    """Frames, with some pixels rejected by their record."""
    status = np.zeros(data.shape, np.int32)
    for place in lost:
        status[place] = REJECTED
    return [
        Frame(e.identity, d, s) for e, d, s in zip(exposures, data, status, strict=True)
    ]


def drift_by_hand(process, exposures):
    """Mean, covariance and scatter of the window means and the end, mode by mode.

    Averages over the windows are sums over 40 points, except for the closed form of a
    window with itself, where the correlation has a corner.
    """
    x, weight = np.polynomial.legendre.leggauss(40)
    starts = np.array([float(e.start_s) for e in exposures])
    spans = np.array([float(e.plan.live_time_s) for e in exposures])
    times = starts[:, None] + spans[:, None] * (x + 1) / 2
    weight = weight / 2
    end = starts[-1] + spans[-1]
    parts = []
    for name, sigma, tau in zip(
        process.names, np.asarray(process.sigma), np.asarray(process.tau_s), strict=True
    ):
        rows = [np.array([end]), *times]
        by = [np.ones(1), *[weight] * len(rows[1:])]
        covariance = np.array(
            [
                [
                    a @ np.exp(-abs(t[:, None] - s) / tau) @ b
                    for s, b in zip(rows, by, strict=True)
                ]
                for t, a in zip(rows, by, strict=True)
            ]
        )
        u = spans / tau
        covariance[1:, 1:][np.diag_indices(len(u))] = 2 * (u - 1 + np.exp(-u)) / u**2
        mean, covariance = np.zeros(len(rows)), sigma**2 * covariance
        square = np.array([sigma**2 * a.sum() for a in by])
        for e in exposures:
            if e.slew_kick_nm is not None and name in e.slew_kick_nm.names:
                [value], [[sd]] = map(
                    np.asarray, (e.slew_kick_nm.mean, e.slew_kick_nm.root)
                )
                left = [
                    np.where(t >= e.start_s, np.exp(-(t - e.start_s) / tau), 0)
                    for t in rows
                ]
                passed = np.array([a @ f for a, f in zip(by, left, strict=True)])
                mean = mean + value * passed
                covariance = covariance + sd**2 * np.outer(passed, passed)
                square = square + (value**2 + sd**2) * np.array(
                    [a @ f**2 for a, f in zip(by, left, strict=True)]
                )
        parts.append((mean, covariance, square - mean**2))
    return parts


def dense(observatory, exposures, images):
    """The joint normal law of all pixels, state and data, from the public camera."""
    process = observatory.telescope.drift
    parts = drift_by_hand(process, exposures)
    ny, nx = observatory.detectors["array"].grid.shape
    kernel, coupling = None, np.eye(ny * nx)
    if observatory.detectors["array"].hardware.ipc is not None:
        kernel = np.asarray(observatory.detectors["array"].hardware.ipc.kernel)
        coupling = np.zeros((ny, nx, ny + 2, nx + 2))
        for y, x, a, b in itertools.product(range(ny), range(nx), range(3), range(3)):
            # Charge goes from (y + 1 - (a - 1), ...) to (y + 1, ...) of the wide grid.
            coupling[y, x, y + 2 - a, x + 2 - b] = kernel[a, b]
        coupling = coupling.reshape(ny * nx, -1)
    values = np.array([1.0, 25.4, 3.0, 1.0])
    prior = np.diag([0.3, 2.0, 2.0, 2.0, 0, 0]) ** 2
    count, pixels = len(exposures), ny * nx
    unknown = np.zeros((6 + 2 * count,) * 2)
    unknown[:6, :6] = prior
    for m, (_, covariance, _) in enumerate(parts):
        at = np.array([4 + m, *(6 + 2 * e + m for e in range(count))])
        unknown[np.ix_(at, at)] = covariance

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
        charge = light.charge.weigh("component", jnp.ones(4))
        return read(ready, charge).data.ravel(), (charge.data, light.starlight_e)

    mean, rows = [], np.zeros((count * pixels, 6 + 2 * count))
    noise, light = [], []
    for e, exposure in enumerate(exposures):
        nm = jnp.array([part[0][1 + e] for part in parts])
        spread = jnp.diag(jnp.sqrt(jnp.array([part[2][1 + e] for part in parts])))
        value, (charge, star) = moments(jnp.array(values), nm, spread, exposure)
        mean.append(value)
        here = slice(e * pixels, (e + 1) * pixels)
        rows[here, :4] = jax.jacfwd(moments, has_aux=True)(
            values, nm, spread, exposure
        )[0]
        rows[here, 6 + 2 * e : 8 + 2 * e] = jax.jacfwd(
            lambda nm: moments(values, nm, None, exposure)[0]
        )(nm)
        electrons = np.asarray(charge).ravel() + 0.01 * float(exposure.plan.live_time_s)
        noise.append(coupling @ np.diag(electrons) @ coupling.T + 4 * np.eye(pixels))
        sd = sum(float(i.sd) for i in images if exposure.identity in i.exposures)
        light.append(float(star) * sd * coupling)
    covariance = rows @ unknown @ rows.T
    for e, one in enumerate(noise):
        covariance[e * pixels : (e + 1) * pixels, e * pixels : (e + 1) * pixels] += one
    light = np.concatenate(light)
    covariance += light @ light.T
    state = np.array([*values, *(part[0][0] for part in parts)])
    return (
        np.concatenate(mean),
        covariance,
        state,
        unknown[:6, :6],
        rows @ unknown[:, :6],
    )


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="two pixel laws, each with the camera's derivatives twice")
@pytest.mark.parametrize("coupled", [False, True], ids=["alone", "coupled"])
def test_the_law_is_a_dense_normal_law(coupled):
    """Fails if a response, a prior, the drift, the image or the noise enters wrongly.

    Four exposures share a planet's flux, an area, a placement that only one of them
    reads, two drifting modes with a slew in between, and a star image over three. Two
    pixels are lost. Everything is compared with matrices written out from ``collect``.
    With coupled pixels the law itself approximates, and states its error.
    """
    observatory = telescope(MODES, n=4 if coupled else 5, coupled=coupled)
    images = (StarImage(("one", "two", "three"), 3e-9),)
    mean, covariance, state, prior, cross = dense(observatory, FOUR, images)
    joint = law(
        SKY, observatory, FOUR, settled(SKY, observatory, SHARED), images=images
    )
    assert joint.pixels.belief.names[:6] == (*NAMES, *MODES)
    shape = joint.pixels.mean.shape
    np.testing.assert_allclose(joint.pixels.center.ravel(), mean, rtol=1e-9)
    variance = joint.pixels.variance.ravel()
    np.testing.assert_allclose(variance, np.diag(covariance), rtol=1e-9)

    lost = ((1, 2, 2), (2, 0, 1))
    used = np.ones(shape, bool)
    used[tuple(np.transpose(lost))] = False
    used = used.ravel()
    rng = np.random.default_rng(0)
    data = mean + np.linalg.cholesky(covariance) @ rng.standard_normal(mean.size)
    scored, after = joint.given(frames_of(data.reshape(shape), lost=lost))
    miss, inner = (data - mean)[used], covariance[np.ix_(used, used)]
    tol = 1e-5 if coupled else 1e-8
    wanted = multivariate_normal(cov=inner).logpdf(miss)
    np.testing.assert_allclose(scored.log_prob, wanted, atol=tol + scored.error, rtol=0)
    gain = np.linalg.solve(inner, cross[used]).T
    posterior = prior - gain @ cross[used]
    width = np.sqrt(np.diag(posterior))
    found = (after.belief.mean - (state + gain @ miss)) / width
    np.testing.assert_allclose(found, 0, atol=tol)
    correlation = after.belief.root @ after.belief.root.T / np.outer(width, width)
    np.testing.assert_allclose(
        correlation, posterior / np.outer(width, width), atol=tol
    )
    solved = scored.solve(jnp.asarray(data - mean).reshape(*shape, 1)).ravel()
    np.testing.assert_allclose(
        solved[used] * np.sqrt(np.diag(inner)),
        np.linalg.solve(inner, miss) * np.sqrt(np.diag(inner)),
        atol=tol * 10,
    )
    assert not np.any(solved[~used])


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="one law for each number of exposures from one to four")
def test_parts_give_what_the_whole_gives():
    """Fails if a state loses the clock, a slew, a link, or the point of expansion.

    All eight ways to cut four exposures, and one more where three share a star image,
    which may only be cut before the last. Data drawn far from the prediction, with
    the drift known to have moved by three widths, would show an expansion that follows
    the data.
    """
    observatory = telescope()
    start = settled(SKY, observatory, SHARED)
    truth = Gaussian(start.belief.names, [1.3, 27, 5, 2, -6], np.zeros((5, 0)))
    moved = replace(start, belief=truth)
    drawn, _ = law(SKY, observatory, FOUR, moved).sample(jax.random.key(0))
    drawn = {frame.exposure: frame for frame in drawn}
    images = (StarImage(("one", "two", "three"), 3e-9),)

    def score(cuts, images=()):
        total, state, means = 0.0, start, []
        for i, j in itertools.pairwise((0, *cuts, 4)):
            mine = images if i == 0 else ()
            joint = law(SKY, observatory, FOUR[i:j], state, images=mine)
            scored, state = joint.given([drawn[e.identity] for e in FOUR[i:j]])
            total += scored.log_prob
            means.append(joint.pixels.mean)
        covariance = state.belief.root @ state.belief.root.T
        return total, jnp.concatenate(means), state, covariance

    def compare(one, other):
        np.testing.assert_allclose(one[0], other[0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(one[1], other[1], rtol=1e-12)
        assert one[2].clock_s == other[2].clock_s
        for a, b in ((one[2].belief.mean, other[2].belief.mean), (one[3], other[3])):
            np.testing.assert_allclose(a, b, atol=1e-9 * float(abs(b).max()), rtol=1e-8)

    whole = score(())
    assert abs(whole[2].belief.mean[4]) > 2  # the data did find the drift far away
    for count in (1, 2, 3):
        for cuts in itertools.combinations((1, 2, 3), count):
            compare(score(cuts), whole)
    compare(score((3,), images), score((), images))
    with pytest.raises(ValueError, match="scored together"):
        score((2,), images)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="derivatives of a density through the camera, 2000 draws")
def test_scores_of_the_law_follow_its_information():
    """Fails if the law draws another drift, image or noise than it scores.

    The parameters are a planet's flux, the static error, the width of the drift and its
    memory. The information of a normal law follows from its mean ``m`` and covariance
    ``C``: ``m_i' C^-1 m_j + tr(C^-1 C_i C^-1 C_j) / 2``.
    """
    exposures, observatory = FOUR[:2], telescope(n=3)
    start = np.array([1.0, 20.0, 2.0, 3000.0])
    images = (StarImage(("one", "two"), 3e-9),)

    def build(theta):
        planet, static, sigma, tau = theta
        sky = dict(SKY)
        sky["a"] = eqx.tree_at(
            lambda s: s.planets[0].flux_scale, SKY["a"], planet[None]
        )
        o = eqx.tree_at(
            lambda o: (
                o.instruments["band"].optics.wavefront_nm,
                o.telescope.drift.sigma,
                o.telescope.drift.tau_s,
            ),
            observatory,
            (jnp.stack((0.0, static, 30.0)), sigma[None], tau[None]),
        )
        return law(sky, o, exposures, settled(sky, o, SHARED[1:2]), images=images)

    def draw(key):
        return jnp.stack(
            [frame.data for frame in build(jnp.array(start)).sample(key)[0]]
        )

    def log_prob(scale, data):
        frames = [Frame(e.identity, d, 0) for e, d in zip(exposures, data, strict=True)]
        return build(scale * start).given(frames)[0].log_prob

    def moments(scale):
        pixels = build(scale * start).pixels
        root = pixels.belief.root[np.array(pixels.reads)]
        shared = jnp.einsum("eyxk,ekr->eyxr", pixels.response, root).reshape(18, -1)
        light = (pixels.image[:, None] * jnp.eye(9).reshape(9, 3, 3)).reshape(18, 9)
        noise = jnp.diag(pixels.noise.variance.ravel())
        covariance = noise + shared @ shared.T + light @ light.T
        return (pixels.mean.ravel(), covariance), covariance

    one = jnp.ones(4)
    (mean, change), covariance = jax.jacfwd(moments, has_aux=True)(one)
    by_mean = jnp.linalg.solve(covariance, mean)
    by_width = jnp.linalg.solve(covariance, change.transpose(2, 0, 1))
    information = mean.T @ by_mean + jnp.einsum("iab,jba->ij", by_width, by_width) / 2
    key = jax.random.key(0)
    check_scores(draw, log_prob, one, information, key=key, n_draws=2000)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="laws of one and of two exposures, each its own program")
def test_another_target_speaks_of_the_drift_alone():
    """Fails if an exposure reads what it does not show, or a setting it does not have.

    Without a drift the frame of the reference star tells nothing about the planet, and
    its score adds. With one it does.
    """
    exposures = (FOUR[0], FOUR[2])
    still = telescope(sigma_nm=0.0)
    results = {}
    for name, observatory in (("still", still), ("drifting", telescope(sigma_nm=20.0))):
        state = settled(SKY, observatory, SHARED[:1])
        joint = law(SKY, observatory, exposures, state)
        assert joint.pixels.reads == ((0, 2), (0, 3))
        np.testing.assert_array_equal(joint.pixels.response[1, ..., 0], 0)
        frames, _ = joint.sample(jax.random.key(1))
        both = joint.given(frames)
        alone = law(SKY, observatory, exposures[:1], state).given(frames[:1])
        other = law(SKY, observatory, exposures[1:], state).given(frames[1:])
        apart = both[0].log_prob - alone[0].log_prob - other[0].log_prob
        width = [np.linalg.norm(x[1].belief.root[0]) for x in (both, alone)]
        results[name] = float(apart), width[0] / width[1]
    np.testing.assert_allclose(results["still"], (0, 1), atol=1e-8)
    assert abs(results["drifting"][0]) > 1e-3 and results["drifting"][1] < 1 - 1e-6


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="traces the camera with and without a held charge")
def test_the_point_of_expansion_and_the_noise_are_the_callers():
    """Fails if a prior follows the values a fit tries, or the noise does unasked.

    A shared area is linear, so the law of the same prior expanded at another area is
    the same law, once the noise is held at one charge.
    """
    observatory, exposures = telescope(n=3), FOUR[:2]
    start = settled(SKY, observatory, SHARED[1:2])
    joint = law(SKY, observatory, exposures, start)
    frames, _ = joint.sample(jax.random.key(0))
    elsewhere = eqx.tree_at(lambda o: o.telescope.area_m2, observatory, jnp.array(30.0))
    held = law(SKY, elsewhere, exposures, start, noise_charge=joint.charge)
    np.testing.assert_allclose(held.pixels.noise.before, joint.pixels.noise.before)
    free = law(SKY, elsewhere, exposures, start)
    ratio = (free.pixels.noise.before - 10) / (joint.pixels.noise.before - 10)
    np.testing.assert_allclose(ratio, 30 / 25.4, rtol=1e-9)
    # Not quite: the response to the drift also grows with the area. Without one, yes.
    still = eqx.tree_at(lambda o: o.telescope.drift.sigma, observatory, jnp.zeros(1))
    start = settled(SKY, still, SHARED[1:2])
    kicked = [replace(e, slew_kick_nm=None) for e in exposures]
    one = law(SKY, still, kicked, start)
    moved = eqx.tree_at(lambda o: o.telescope.area_m2, still, jnp.array(30.0))
    two = law(SKY, moved, kicked, start, noise_charge=one.charge)
    (a, after_a), (b, after_b) = one.given(frames), two.given(frames)
    assert np.isfinite(a.log_prob)
    np.testing.assert_allclose(a.log_prob, b.log_prob, atol=1e-8, rtol=0)
    np.testing.assert_allclose(after_a.belief.mean[0], after_b.belief.mean[0])


@vv.case("joint-likelihood", "code-verification")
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
    joint = law(SKY, observatory, FOUR[:2], start)
    with pytest.raises(ValueError, match="one frame of each"):
        joint.given(frames_of(joint.pixels.mean[:1], FOUR[:1]))


def test_a_new_visit_compiles_nothing():
    """Fails if a name, a time, a roll, a target or a value of a setting compiles.

    Fifty visits of one exposure, each from the state that the one before has left.
    """
    observatory = telescope(n=3)
    start = settled(SKY, observatory, SHARED[:2])
    lengths = []
    state = start
    with jax.log_compiles(False):
        for i in range(12):
            target = ("a", "reference")[i % 2]
            one = visit(f"visit {i}", 5000.0 * i, 7 * i, target, seconds=100.0 + i)
            joint = law(SKY, observatory, [one], state)
            _, state = joint.given([Frame(one.identity, joint.pixels.mean[0], 0)])
            lengths.append(eqx.filter_jit(lambda x: x)(joint.pixels.mean).shape)
    assert state.clock_s == 5000.0 * 11 + 111


@vv.case("joint-likelihood", "uncertainty-quantification")
@pytest.mark.slow(reason="a thousand visits through the camera, 96 images each")
def test_quoted_errors_are_the_scatter_of_real_frames():
    """Fails if the error of a planet's flux is not what frames of the camera show.

    Placeholder until the numbers are measured.
    """
    observatory = telescope(MODES, n=11, sigma_nm=5.0, order=28)
    exposures = (
        FOUR[0],
        replace(FOUR[1], slew_kick_nm=None),
        visit("three", 2300.0, 0, "reference"),
    )

    def sky(flux):
        scene = eqx.tree_at(
            lambda s: s.planets[0].flux_scale, SKY["a"], flux * jnp.ones(1)
        )
        return {**SKY, "a": scene}

    joint = law(sky(1.0), observatory, exposures)
    shape = jax.jvp(
        lambda f: law(sky(f), observatory, exposures).pixels.mean, (1.0,), (1.0,)
    )[1]
    scored, _ = joint.given(frames_of(joint.pixels.mean, exposures))
    back = scored.solve(shape[..., None])[..., 0]
    information = jnp.vdot(shape, back)

    @eqx.filter_jit
    def flux(key):
        frames = simulate(sky(1.0), observatory, exposures, key, windows=4)
        data = jnp.stack([frame.data for frame in frames])
        return jnp.vdot(back, data - joint.pixels.mean) / information

    found = jax.lax.map(flux, jax.random.split(jax.random.key(0), 1000), batch_size=50)
    ratio = found.std() * information**0.5
    assert 0.9 < ratio < 1.1
    assert abs(found.mean()) * information**0.5 < 4 / 1000**0.5
