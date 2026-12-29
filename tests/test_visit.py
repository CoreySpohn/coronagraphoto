"""The law of a visit against covariances by hand and frames from the camera."""

import itertools
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces
from hwoutils.status import REJECTED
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
from coronagraphoto.frames import _keys_of, simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, law, settled

pytestmark = pytest.mark.float64_only(reason="log densities of thousands of electrons")
BAND = Band(3300.0, 3310.0)
MODES = ("defocus", "astigmatism")


def system(star=3e4, contrast=2e-5):
    """A star at 10 pc and a planet at 2.1 lambda/D, due north at the epoch."""
    model = GridPhysicalModel(
        jnp.linspace(3200, 3400, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((1, 4, 3), contrast),
        held="linear",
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
        dust_free=True,
    )


class CoupledDetector(IntegratingDetector):
    """A window of a detector that hands the coupling of its pixels to the law."""

    def noise(self, charge, plan):
        """Variances before and after the coupling, and the coupling."""
        kernel = self.hardware.ipc.kernel
        before = self.charge_variance(charge, plan)
        return GridNoise(before, self.read_variance(plan), kernel)


class ReadApart(eqx.Module):
    """A noise that somebody states for the record alone, a variance for each pixel."""

    variance: jax.Array

    def __call__(self, detector, charge_e, plan):
        """Half of it stands for photons, as nobody has to say which part does."""
        half = self.variance[None] / 2
        return GridNoise(half, half)


def telescope(
    modes=MODES[1:],
    n=5,
    sigma_nm=2.0,
    coupled=False,
    order=24,
    dark_e_per_s=0.01,
    **pixels,
):
    """A drifting telescope with 36 nm of static error behind a toy coronagraph."""
    optic = ToyCoronagraph(
        BAND, 6.5, 1.4, stop=0.6, order=order, wavefront_nm=[0.0, 20.0, 30.0]
    )
    noise = dict(dark_current_e_per_pixel_s=dark_e_per_s, read_noise_e_rms=2.0)
    pixels = dict(pixel_scale_arcsec=0.05, qe=0.8, **noise, **pixels)
    if coupled:
        ipc = InterpixelCapacitance([[0.0, 0.01, 0.0], [0.02, 0, 0.01], [0, 0.01, 0]])
        hardware = DetectorHardware(shape=(n + 4, n + 4), ipc=ipc, **pixels)
        chip = CoupledDetector(hardware, origin_yx=(2, 2), shape=(n, n), offset_e=3.0)
    else:
        chip = IntegratingDetector(
            DetectorHardware(shape=(n, n), **pixels), offset_e=3.0
        )
    memory_s = jnp.array([1500.0, 3000.0])[-len(modes) :]
    sigma = jnp.full(len(modes), sigma_nm)
    drift = Process(modes, sigma, memory_s) if modes else None
    rule = BandRule.from_band(BAND, order=1)
    gain = Transmission([3300, 3303, 3306, 3310], [0.2, 0.9, 0.3, 0.6])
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
    end = np.max(starts + spans)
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


def dense(observatory, exposures, image):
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
        charge = light.charge.weigh("component", jnp.ones(6))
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
        rows[here, 6 + 2 * e : 8 + 2 * e] = jax.jacfwd(moments, 1, has_aux=True)(
            values, nm, None, exposure
        )[0]
        electrons = np.asarray(charge).ravel() + 0.01 * float(exposure.plan.live_time_s)
        if exposure.noise is None:
            noise.append(
                coupling @ np.diag(electrons) @ coupling.T + 4 * np.eye(pixels)
            )
        else:
            noise.append(np.diag(np.asarray(exposure.noise.variance).ravel()))
        (even,) = image.parts
        sd = float(even.floor) if exposure.identity in image.exposures else 0.0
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
@pytest.mark.parametrize("pixels", ["alone", "coupled", "coupled, read apart"])
def test_the_law_is_a_dense_normal_law(pixels):
    """Fails if a response, a prior, the drift, the image or the noise enters wrongly.

    Four exposures share a planet's flux, an area, a placement that only one of them
    reads, two drifting modes with a slew in between, and a star image over three. Two
    pixels are lost. Everything is compared with matrices written out from ``collect``.
    With coupled pixels the law itself approximates, and states its error. Exposures
    that state a noise of the record alone leave the star image coupled as it was.
    """
    coupled = pixels != "alone"
    observatory = telescope(MODES, n=4 if coupled else 5, coupled=coupled)
    image, four = Leftover(("one", "two", "three"), EvenLight(3e-9), common=1), FOUR
    if pixels == "coupled, read apart":
        own = ReadApart(30.0 + 5 * jnp.arange(16.0).reshape(4, 4))
        four = [replace(exposure, noise=own) for exposure in FOUR]
    mean, covariance, state, prior, cross = dense(observatory, four, image)
    joint = law(SKY, observatory, four, settled(SKY, observatory, SHARED), image=image)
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
@pytest.mark.medium(reason="two pixel laws and the light behind the planets")
@pytest.mark.parametrize("rule", ["slopes", "held", "squares", "still"])
def test_light_drawn_once_gives_the_law_of_the_whole_sky(rule):
    """Fails if a law beside a backdrop misses light, a slope, a status or the star.

    The backdrop comes from a sky whose planet is dark, and stands beside a planet that
    shines. A shared value is the brightness of that planet, and the others change the
    light of both parts. Star and planet together fill a pixel that neither fills alone.
    ``still`` has no drift, and ``squares`` no slews.
    """
    modes, four = () if rule == "still" else MODES, FOUR
    observatory = telescope(modes, n=4, full_well_e=1250.0)
    if rule in ("still", "squares"):
        four = [replace(exposure, slew_kick_nm=None) for exposure in FOUR]
    rules = dict(
        image=Leftover(("one", "two", "three"), EvenLight(3e-9), common=1),
        drift_slopes=rule != "held",
        squares=rule == "squares",
    )
    sky, dark = (SKY | {"a": system(contrast=c)} for c in (2e-3, 0.0))
    before = settled(sky, observatory, SHARED)
    alone = law(dark, observatory, four, before, **rules)
    whole = law(sky, observatory, four, before, **rules)
    parts = law(
        sky, observatory, four, before, backdrop=alone.backdrop()[::-1], **rules
    )
    full = whole.pixels.status[0] != alone.pixels.status[0]
    assert np.any(full) and np.max(whole.charge["one"] - alone.charge["one"]) < 1250

    def numbers(joint):
        return jax.tree.leaves(eqx.filter(replace(joint, camera=None), eqx.is_array))

    for one, other in zip(numbers(whole), numbers(parts), strict=True):
        size = np.max(np.abs(one), initial=0, where=np.isfinite(one))
        np.testing.assert_allclose(other, one, atol=1e-11 * size, rtol=0)


def test_a_backdrop_of_another_point_is_refused():
    """Fails if the light of another drift, or of another visit, is taken as this one's.

    The slopes of the backdrop hold near the point where it was drawn, and nowhere else.
    Its status words are those of the law.
    """
    observatory = telescope(n=2)
    behind = law(SKY, observatory, FOUR[3:]).backdrop()
    with pytest.raises(ValueError, match="one backdrop of each"):
        law(SKY, observatory, [replace(FOUR[3], identity="other")], backdrop=behind)
    words = behind[0].status.at[1, 0].set(REJECTED)
    marked = law(
        SKY, observatory, FOUR[3:], backdrop=[replace(behind[0], status=words)]
    )
    with pytest.raises(ValueError, match="one image"):
        marked.arrange([words, words])
    with pytest.raises(ValueError, match="one image"):
        marked.arrange([])
    np.testing.assert_array_equal(marked.pixels.status[0] != 0, [[0, 0], [1, 0]])
    with pytest.raises(ValueError, match="one backdrop of each"):
        law(SKY, observatory, FOUR[2:], backdrop=behind)
    with pytest.raises(ValueError, match="one backdrop of each"):
        law(SKY, observatory, FOUR[3:], backdrop=behind * 2)
    with pytest.raises(ValueError, match="for a law without squares"):
        law(SKY, observatory, FOUR[3:], backdrop=behind, squares=True)
    drift = observatory.telescope.drift
    wild = replace(drift, sigma=2 * drift.sigma)
    other = eqx.tree_at(lambda o: o.telescope.drift, observatory, wild)
    with pytest.raises(RuntimeError, match="about another drift"):
        law(SKY, other, FOUR[3:], backdrop=behind)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.medium(reason="one law for each number of exposures from one to four")
def test_parts_give_what_the_whole_gives():
    """Fails if a state loses the clock, a slew, a link, or the point of expansion.

    All eight ways to cut four exposures, and one more where three share a star image,
    which may only be cut before the last. Data drawn far from the prediction, with
    the drift known to have moved by three widths, would show an expansion that follows
    the data. An expansion about what one score found is the same in every part too.
    """
    observatory = telescope()
    start = settled(SKY, observatory, SHARED)
    truth = Gaussian(start.belief.names, [1.3, 27, 5, 2, -6], np.zeros((5, 0)))
    moved = replace(start, belief=truth)
    drawn, _ = law(SKY, observatory, FOUR, moved).sample(jax.random.key(0))
    drawn = {frame.exposure: frame for frame in drawn}
    image = Leftover(("one", "two", "three"), EvenLight(3e-9), common=1)

    def score(cuts, image=None, about=None):
        total, state, means = 0.0, start, []
        for i, j in itertools.pairwise((0, *cuts, 4)):
            mine = image if i == 0 else None
            joint = law(SKY, observatory, FOUR[i:j], state, image=mine, about=about)
            scored, state = joint.given([drawn[e.identity] for e in FOUR[i:j]])
            total += scored.log_prob
            means.append(joint.pixels.mean)
        covariance = state.belief.root @ state.belief.root.T
        return total, jnp.concatenate(means), state, covariance

    def compare(one, other):
        np.testing.assert_allclose(one[0], other[0], atol=1e-8, rtol=0)
        np.testing.assert_allclose(one[1], other[1], atol=1e-10, rtol=0)
        assert one[2].clock_s == other[2].clock_s
        for a, b in ((one[2].belief.mean, other[2].belief.mean), (one[3], other[3])):
            np.testing.assert_allclose(a, b, atol=1e-9 * float(abs(b).max()), rtol=1e-8)

    whole = score(())
    assert abs(whole[2].belief.mean[4]) > 2  # the data did find the drift far away
    for count in (1, 2, 3):
        for cuts in itertools.combinations((1, 2, 3), count):
            compare(score(cuts), whole)
    found, _ = law(SKY, observatory, FOUR, start).given(drawn.values())
    again = score((), about=found.belief)
    assert abs(again[1] - whole[1]).max() > 1
    for cuts in ((2,), (1, 3)):
        compare(score(cuts, about=found.belief), again)
    compare(score((3,), image), score((), image))
    with pytest.raises(ValueError, match="scored together"):
        score((2,), image)


@vv.case("joint-likelihood", "code-verification")
@pytest.mark.slow(reason="derivatives of a density through the camera, 2000 draws")
def test_scores_of_the_law_follow_its_information():
    """Fails if the law draws another drift, image or noise than it scores.

    The parameters are a planet's flux, the static error, the width of the drift and its
    memory. The information of a normal law follows from its mean ``m`` and covariance
    ``C``: ``m_i' C^-1 m_j + tr(C^-1 C_i C^-1 C_j) / 2``.
    """
    exposures, observatory = FOUR[:2], telescope(n=3)
    start = np.array([1.0, 20.0, 2.0, 3000.0])
    image = Leftover(("one", "two"), EvenLight(3e-9), common=1)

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
        return law(sky, o, exposures, settled(sky, o, SHARED[1:2]), image=image)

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
        light = (pixels.image.size[:, None] * jnp.eye(9).reshape(9, 3, 3)).reshape(
            18, 9
        )
        noise = jnp.diag(pixels.noise.variance.ravel())
        covariance = noise + shared @ shared.T + light @ light.T
        return (pixels.center.ravel(), covariance), covariance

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


@pytest.mark.medium(reason="one law of the pixels of four exposures")
def test_the_windows_of_a_smooth_drift_are_those_of_its_law():
    """Fails if the lead of a drive is lost or misplaced between two exposures.

    Without a slew, the means of a settled history over the windows have the
    covariance that the process states, gaps and all.
    """
    plain = telescope(MODES, n=3)
    drift = Process(MODES, [2.0, 3.0], [1500.0, 3000.0], [700.0, 90.0])
    observatory = replace(plain, telescope=replace(plain.telescope, drift=drift))
    exposures = tuple(replace(one, slew_kick_nm=None) for one in FOUR)
    belief = law(SKY, observatory, exposures).belief
    start = jnp.array([float(one.start_s) for one in exposures])
    stop = start + jnp.array([float(one.plan.live_time_s) for one in exposures])
    covariance = drift.covariance(start, stop)
    for m, mode in enumerate(MODES):
        means = belief.select(tuple(f"{one.identity}:{mode}" for one in exposures))
        np.testing.assert_allclose(
            means.root @ means.root.T, covariance[:, m, :, m], rtol=1e-9, atol=0
        )
        np.testing.assert_allclose(means.mean, 0, atol=0)


SETTLES_S = 2e4
"""Settling time and memory of the drift in the test of a predicted wavefront."""


def predicted_over_quoted(settle_s, truth_nm, visits=400, seed=0, star=2e12):
    """Predict the modes of a third exposure in drawn visits, and compare the miss.

    Two rolls of a bright star are scored. Truth is the history that ``simulate``
    drew, which settles. The law is a line in the drift, so it holds for a drift that
    is small against the static error.

    Returns:
        The scatter of the miss over the quoted error, mode by mode.
    """
    exposures = (
        FOUR[0],
        replace(FOUR[1], slew_kick_nm=None),
        visit("three", 2300.0, 0),
    )
    sky = {"a": system(star)}

    def observatory(settle):
        plain = telescope(MODES, n=11, sigma_nm=truth_nm, order=28, dark_e_per_s=0.01)
        drift = Process(
            MODES,
            jnp.full(2, truth_nm),
            jnp.full(2, SETTLES_S),
            None if settle is None else jnp.full(2, settle),
        )
        return replace(plain, telescope=replace(plain.telescope, drift=drift))

    truth = observatory(SETTLES_S)
    joint = law(sky, observatory(settle_s), exposures)
    start = joint.pixels.center[:2]

    def believed(data):
        whole = jnp.concatenate((data, joint.pixels.center[2:]))
        scored, _ = joint.given(frames_of(whole, exposures, lost=[np.s_[2]]))
        belief = scored.belief.select(tuple(f"three:{m}" for m in MODES))
        return belief.mean, jnp.linalg.norm(belief.root, axis=1)

    value, quoted = believed(start)
    slope = jax.jacrev(lambda data: believed(data)[0])(start)

    @eqx.filter_jit
    def miss(keys):
        def one(key):
            frames = simulate(sky, truth, exposures, key, windows=4)
            path = truth.telescope.drift.path(_keys_of(key)[0])
            true = path.window(jnp.array(2300.0), jnp.array(3300.0))
            data = jnp.stack([frame.data for frame in frames[:2]])
            return value + jnp.tensordot(slope, data - start, 3) - true

        return jax.lax.map(one, keys, batch_size=50)

    drawn = miss(jax.random.split(jax.random.key(seed), visits))
    return np.asarray(drawn.std(0) / quoted), np.asarray(quoted)


@pytest.mark.slow(reason="400 visits of three exposures through the camera, two laws")
def test_a_smooth_drift_is_predicted_as_well_as_quoted(monkeypatch):
    """Fails if the law and the camera give a settling drift different histories.

    Both settling time and memory are 2e4 s, the exposures 1000 s and the drift 0.1
    nm. The law of a drift with no settling time quotes about three times more than the
    miss. The limit on the other law is four errors of the ratio.
    """
    exact = jax.random.poisson

    def approximate(key, lam, *args, **options):
        # The default draws 1.3 times the scatter above 1e8 electrons.
        return exact(key, lam, *args, **{"method": "approximate", **options})

    monkeypatch.setattr(jax.random, "poisson", approximate)
    own, _ = predicted_over_quoted(SETTLES_S, 0.1)
    np.testing.assert_allclose(own, 1.0, atol=4 / 800**0.5)
    rough, _ = predicted_over_quoted(None, 0.1)
    assert np.all(rough < 0.5)


@pytest.mark.parametrize("sd", [-0.2, np.inf, np.nan])
def test_a_width_that_no_prior_has_is_refused(sd):
    """Fails if a negative width passes for a positive one, or no width for a prior."""
    with pytest.raises(ValueError, match="finite and not negative"):
        settled(SKY, telescope(), [replace(SHARED[1], sd=sd)])


@pytest.mark.medium(reason="a law and an image through a spectrograph")
def test_near_a_place_are_the_spectra_of_its_light():
    """Fails if a circle on the sky is laid on the pixels of a dispersed frame.

    The pixels near a planet hold the share of its light that the circle holds at the
    entrance of the spectrograph, which an instrument without one shows. The rim of the
    circle cuts lenslets of half its radius, for some percent of the light. The spectra
    begin 18 pixels beside the places of their lenslets, more than the circle is wide.
    """
    places = SpotPlaces.straight(8.0, (0.0, 3000.0), 3280.0)
    spots = RoundSpots(0.85, 3305.0)
    turn_rad = np.arctan(0.5)
    lenses = LensletSpectrograph(BAND, 16, 0.05, turn_rad, places, spots)
    cells, plain = lenses.cells(), telescope().instruments["band"]

    def share(instrument, pixel_arcsec, shape):
        """Return what the pixels near the planet hold of its light, and how many."""
        chip = DetectorHardware(shape=shape, pixel_scale_arcsec=pixel_arcsec)
        chip = IntegratingDetector(chip, oversample=2)
        there = Observatory(Telescope(25.4), {"array": chip}, {"band": instrument})
        one = visit("one", 0.0, 70.0)
        near = law(SKY, there, [one]).near([(0.0, 0.22, 0.1)])[0]
        light = collect(prepare(SKY, there, one), components=("planets",)).total().data
        return jnp.sum(jnp.where(near, light, 0.0)) / jnp.sum(light), jnp.sum(near)

    held, _ = share(plain, cells.step, cells.shape)
    spread = replace(plain, camera=lenses, rule=lenses.rule(BAND))
    seen, count = share(spread, lenses.pixel_arcsec, (240, 240))
    assert held > 0.3
    np.testing.assert_allclose(seen, held, atol=0.05)
    # A spectrum is 9 pixels long, and the circle holds 13 lenslets of 64 pixels each.
    assert 13 * 9 < count < 13 * 64
