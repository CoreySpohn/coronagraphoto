"""The law of the pixels around a planet, against whole frames and drawn errors."""

import dataclasses
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.status import PIXEL_UNKNOWN, is_unknown
from optixstuff import FramePlan
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose, Wavefront
from optixstuff.spectral import Band, Transmission
from optixstuff.starlight import Ripples, Starlight
from optixstuff.wavefront_error import WavefrontError
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis, MultiScaleVortex, SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from priorities import Gaussian, GridNoise, Process
from scipy.stats import multivariate_normal

from coronagraphoto.disturbed import (
    _count_windows,
    simulate_disturbed,
)
from coronagraphoto.exposure import Frame, prepare
from coronagraphoto.near import NearLaw, _couple, _fold, law_near
from coronagraphoto.night import star_field
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, law, settled
from tests.test_visit import system, visit

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-6 of the star")
BAND, D, N = Band(3300.0, 3310.0), 6.5, 24
LOD = float(lambda_d_to_arcsec(1.0, 3305.0, D))
PLANET = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 100.0)
PLACE = (0.0, 0.22)  # arcsec, 2.1 lambda/D north
TIMES = (("one", 0.0, 70), ("two", 9000.0, 110))
# A contrast of 3e-5 at 3305 nm, half of it path, and a tenth of that.
HOLE = {"stays": WavefrontError(80.0, 2.9e-4, jnp.inf)}
HOLE["changes"] = WavefrontError(8.0, 2.9e-5, 5000.0)


@pytest.fixture(autouse=True)
def drop_programs():
    """Let go of what a test has compiled, or the file holds a gigabyte of it."""
    yield
    jax.clear_caches()


def two_rolls(faster=1, frames=10):
    """Two exposures at two rolls, in frames of 50 s."""
    return tuple(
        dataclasses.replace(
            visit(name, at / faster, roll), plan=FramePlan(50.0, frames)
        )
        for name, at, roll in TIMES
    )


ROLLS = two_rolls()


def round_stop(radius):
    """Return a disk with a soft edge, by its radius over the diameter of the pupil."""
    r = np.hypot(*(np.asarray(axis) for axis in PixelGrid.pupil(N).coordinates()))
    return (r < 0.5) / (1 + np.exp(96 * (r - radius)))


def optic_with(stop, diameter_m=D):
    """A vortex behind a round pupil, and two modes that drift."""
    pupil = PixelGrid.pupil(N)
    x, y = (np.asarray(axis) for axis in pupil.coordinates())
    maps = jnp.stack([np.cos(2 * np.pi * (2 * x + y)), np.sin(2 * np.pi * (x - 2 * y))])
    stages = (
        Stage("mask", MultiScaleVortex.build(6, N, q=8, window_size=4)),
        Stage("stop", SampledOptic(jnp.asarray(stop), pupil, PlaneKind.PUPIL)),
    )
    return LiveOptics(
        Field(jnp.asarray(round_stop(0.47), complex), pupil, PlaneKind.PUPIL),
        OpticalPath(stages),
        BAND,
        diameter_m,
        ModeBasis(maps, jnp.zeros(2), names=("a", "b")),
        batch_size=8,
    )


def stop(observatory):
    """Return what the stop of the first camera passes."""
    return observatory.instruments["band"].optics.path.stages[1].op.transmission


def camera(n=13, **parts):
    """A detector with pixels of 0.45 lambda/D."""
    parts = {"pixel_scale_arcsec": 0.45 * LOD, "qe": 0.8, **parts}
    parts = {"read_noise_e_rms": 1.0, **parts}
    return IntegratingDetector(
        DetectorHardware(
            shape=(n, n),
            dark_current_e_per_pixel_s=1e-3,
            **parts,
        )
    )


def hole(unknown=HOLE, sigma_nm=0.3, star=2e3, planet=1e-4, **parts):
    """A telescope with a vortex, a stop and two modes that drift."""
    drift = Process(("a", "b"), jnp.full(2, sigma_nm), [4000.0, 20000.0])
    known = None if unknown is None else tuple(unknown)
    band = Instrument(
        optic_with(round_stop(0.38)),
        "array",
        BandRule.from_band(BAND, order=1),
        Transmission([3300, 3303, 3306, 3310], [0.2, 0.9, 0.3, 0.6]),
        unknown=known,
    )
    return {"a": system(star, planet)}, Observatory(
        Telescope(25.4, drift, unknown=unknown or {}),
        {"array": camera(**parts)},
        {"band": band},
    )


def near_planet(sky, observatory, exposures=ROLLS, reach_lod=1.2, **options):
    """Return the law around the planet with its light as the one shared value."""
    state = settled(sky, observatory, [PLANET])
    return law_near(
        sky, observatory, exposures, PLACE, state, reach_lod=reach_lod, **options
    )


def judge(near, sky, observatory, exposures, visits, seed=0):
    """Compare the scatter of a planet in drawn visits with the error quoted.

    Returns:
        Its ratio to the error quoted and the error of that ratio, which comes from the
        fourth moment of the estimates, and the mean error over the one quoted.
    """

    @eqx.filter_jit
    def draw(keys):
        def one(key):
            frames = simulate_disturbed(sky, observatory, exposures, key)
            return near.cut([frame.data for frame in frames])

        return jax.lax.map(one, keys)

    data = draw(jax.random.split(jax.random.key(seed), visits))
    belief = jax.lax.map(lambda y: near.score(y)[0], data)
    error = np.asarray(belief.mean[:, 0] - near.point[0])
    quoted = float(near.width("planet[0]"))
    fourth = np.mean((error / error.std()) ** 4)
    slack = np.sqrt((fourth - 1) / 4 / visits)
    ratio = error.std() / quoted
    print(f"real over quoted {ratio:.3f} +- {ratio * slack:.3f}")
    return ratio, slack, error.mean() / quoted


@pytest.mark.slow(reason="one law of whole frames and one near the planet, compiled")
@pytest.mark.parametrize("kind", ["as read", "a stated noise", "a drift of pieces"])
def test_a_small_drift_and_exact_optics_give_the_law_of_the_frames(kind):
    """Fails if a pixel, a coupling, a rate or a window differs between the two laws.

    The pupil and the pixels are both turned by 0.3 rad from the axes of the sky, and an
    optic takes no points for a field on other axes than those of its pupil. The star is
    a third of a lambda/D wide, and seven points on it do not interfere.

    With nothing unknown and a drift whose own light is 1e-5 of the rest, what is left
    is the line of the law of whole frames. Its covariance on the pixels is written out
    from the response and the belief about each window. There is no planet, because the
    law of whole frames also lets its image move with the drift. The pixels reach the
    border of the array, beyond which nothing collects charge. A noise that the
    exposures state for the record alone couples no pixels, and the starlight still is.
    Two modes that are mixed from three pieces, one of them in both, go together, and
    each piece forgets and settles in its own time.
    """
    ipc = InterpixelCapacitance([[0.0, 0.01, 0.0], [0.02, 0, 0.01], [0, 0.01, 0]])
    sky, observatory = hole(unknown={}, sigma_nm=1e-3, planet=0.0, ipc=ipc)
    sky["a"] = eqx.tree_at(
        lambda a: a.star.fixed_diameter_arcsec, sky["a"], jnp.asarray(LOD / 3)
    )
    band, chip = observatory.instruments["band"], observatory.detectors["array"]
    c, s = 0.45 * LOD * np.cos(0.3), 0.45 * LOD * np.sin(0.3)
    band = dataclasses.replace(
        band, optics=dataclasses.replace(band.optics, clock_rad=0.3)
    )
    chip = dataclasses.replace(chip, basis_arcsec=((c, -s), (s, c)))
    observatory = dataclasses.replace(
        observatory, instruments={"band": band}, detectors={"array": chip}
    )
    if kind == "a drift of pieces":
        times = [4e3, 2e4, 900.0], [500.0, 100.0, 3e3]
        mixed = Process(("a", "b"), [1e-3, 1e-3], *times, mix=[[1, 1, 0], [0, 1.0, 2]])
        telescope = dataclasses.replace(observatory.telescope, drift=mixed)
        observatory = dataclasses.replace(observatory, telescope=telescope)
    state, rolls = settled(sky, observatory), ROLLS
    if kind == "a stated noise":
        half = jnp.full((1, *chip.grid.shape), 4.5)
        apart = GridNoise(half, half)
        rolls = [dataclasses.replace(one, noise=apart) for one in ROLLS]
    near = law_near(sky, observatory, rolls, PLACE, state, reach_lod=1.2)
    pixels = law(sky, observatory, rolls, state).pixels
    ends = np.cumsum([0, *(len(rows) for rows, _ in near.pixels)])
    lines = np.zeros((ends[-1], len(pixels.belief.names)))
    for e, reads in enumerate(pixels.reads):
        slopes = np.asarray(pixels.response[e])[near.pixels[e]]
        for k, name in enumerate(reads):
            lines[ends[e] : ends[e + 1], name] += slopes[:, k]
    lines = lines @ np.asarray(pixels.belief.root)
    expected = lines @ lines.T
    np.testing.assert_allclose(near.starlight(), expected, atol=2e-3 * expected.max())
    total = np.diag(near.covariance())
    variance = near.cut(pixels.noise.variance)
    np.testing.assert_allclose(total, variance + np.diag(expected), rtol=1e-6)
    np.testing.assert_allclose(near.mean, near.cut(pixels.center), rtol=1e-9)


@pytest.mark.slow(reason="400 visits of two exposures through a live optic")
def test_visits_with_errors_on_the_pupil_scatter_as_quoted():
    """Fails if speckles are too bright, too narrow or too steady in the law.

    The errors are path and amplitude at each point of the pupil and are not
    linearized. The test allows four errors of the ratio, which is 0.04 here. With the
    stop alone in place of the mask the law quotes 1.3 times more, and without the
    changing light a third.
    """
    sky, observatory = hole()
    near = near_planet(sky, observatory, reach_lod=1.6)
    ratio, slack, offset = judge(near, sky, observatory, ROLLS, 400)
    assert abs(ratio - 1) < 4 * slack
    assert abs(offset) < 4 / 400**0.5


@pytest.mark.medium(reason="ten visits of forty windows through a live optic")
def test_a_drift_that_forgets_inside_an_exposure_keeps_its_light():
    """Fails if the drawn camera averages a fast drift away, or drops a slew.

    The drift forgets in 50 s and an exposure takes 500 s, so its mean over half of an
    exposure has 0.32 of its light. Twenty exposures know the light to 8 percent.
    """
    faint = {"slow": WavefrontError(1e-6, 1e-12, 1e6)}
    sky, observatory = hole(unknown=faint, star=2e6, planet=0.0)
    drift = Process(("a", "b"), jnp.full(2, 10.0), [50.0, 50.0])
    observatory = eqx.tree_at(lambda o: o.telescope.drift, observatory, drift)
    ready = prepare(sky, observatory, ROLLS[0])
    assert _count_windows([ready], drift) == 40  # four in a memory
    whole = collect(ready).charge.data.sum()
    calm = Wavefront(("a", "b"), jnp.zeros(2))
    still = collect(prepare(sky, observatory, ROLLS[0]), calm).charge.data.sum()

    @eqx.filter_jit
    def light(key):
        frames = simulate_disturbed(sky, observatory, ROLLS, key)
        return jnp.stack([frame.data.sum() for frame in frames])

    seen = np.array([light(key) for key in jax.random.split(jax.random.key(0), 10)])
    kept = (seen.mean() - still) / (whole - still)
    assert abs(kept - 1) < 0.3, kept
    kick = Gaussian(("a",), [6.0], [[0.0]])
    slewed = dataclasses.replace(ROLLS[1], slew_kick_nm=kick)
    with pytest.raises(ValueError, match="slew"):
        simulate_disturbed(sky, observatory, (ROLLS[0], slewed), jax.random.key(0))


def two_cameras():
    """The same telescope and band, a second camera with a stop of its own."""
    sky, observatory = hole()
    band = observatory.instruments["band"]
    x, y = (np.asarray(axis) for axis in PixelGrid.pupil(N).coordinates())
    holes = sum(round_hole(x, y, *at) for at in ((0.25, 0.1), (-0.2, 0.2), (0, -0.27)))
    other = dataclasses.replace(band, optics=optic_with(holes), detector="far")
    observatory = dataclasses.replace(
        observatory,
        detectors={**observatory.detectors, "far": camera(15)},
        instruments={"band": band, "other": other},
    )
    second = [
        dataclasses.replace(one, identity=f"{one.identity} too", instrument="other")
        for one in ROLLS
    ]
    return sky, observatory, (*ROLLS, *second)


def round_hole(x, y, at_x, at_y):
    """Return one hole of a stop with several."""
    return 1 / (1 + np.exp(96 * (np.hypot(x - at_x, y - at_y) - 0.13)))


@pytest.mark.slow(reason="400 visits of two cameras at once")
def test_two_cameras_share_the_errors_of_their_telescope():
    """Fails if two cameras see speckles of their own, or see one pattern differently.

    They look at the same time through different stops. With a pattern for each, the law
    quotes too little, because the second camera seems to average the speckles.
    """
    sky, observatory, exposures = two_cameras()
    near = near_planet(sky, observatory, exposures, reach_lod=1.6)
    assert near.view == (0, 0, 1, 1)
    covariance = np.asarray(near.covariance())
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-9 * covariance.max())
    ratio, slack, offset = judge(near, sky, observatory, exposures, 400)
    assert abs(ratio - 1) < 4 * slack
    assert abs(offset) < 4 / 400**0.5
    n = len(covariance) // 2
    apart = covariance.copy()
    apart[:n, n:] = apart[n:, :n] = 0
    slopes = np.asarray(near.response)[:, 0]
    quoted = (slopes @ np.linalg.solve(apart, slopes)) ** -0.5
    weights = np.linalg.solve(apart, slopes) * quoted**2
    assert np.sqrt(weights @ covariance @ weights) / quoted > 1.15


@pytest.mark.slow(reason="one law near a planet, solved at 45 durations")
def test_the_time_of_a_visit_gives_the_error_that_was_asked_for():
    """Fails if an error and a time come from two calculations, or a limit is missed.

    The star is faint here, so that photons and reads decide. Where speckles decide, a
    shorter visit can be the better one, because less of them has changed.
    """
    sky, observatory = hole(star=5.0)
    near = near_planet(sky, observatory)
    whole = float(near.stop_s[-1] - near.start_s[0])
    wanted = 2 * float(near.width("planet[0]"))
    time_s = float(near.visit_time_s("planet[0]", wanted))
    found = near.width("planet[0]", time_s / whole)
    np.testing.assert_allclose(found, wanted, rtol=1e-3)
    assert near.visit_time_s("planet[0]", wanted / 1e3) == jnp.inf
    # Ten frames in each exposure: a tenth of the visit is the shortest there is.
    shortest = float(near.visit_time_s("planet[0]", 1e3))
    np.testing.assert_allclose(shortest, whole / 10)
    with pytest.raises(Exception, match="shorter than one of its frames"):
        near.width("planet[0]", 0.05)
    alike = near_planet(sky, observatory, two_rolls(10, 1)).covariance()
    ten = near.covariance(0.1)
    np.testing.assert_allclose(np.diag(ten), np.diag(alike), rtol=1e-3)


@pytest.mark.slow(reason="derivatives of a law near a planet")
def test_an_error_can_be_differentiated_in_what_is_stated():
    """Fails if a program needs the numbers of a spectrum, a memory or a stop.

    Fails also if the law has no compiled form.
    """
    sky, observatory = hole()
    parts = {
        "spectrum": lambda o: o.telescope.unknown["changes"].path_nm2,
        "memory": lambda o: o.telescope.unknown["changes"].tau_s,
        "stop": stop,
    }
    rim = jnp.asarray(round_stop(0.38) * (1 - round_stop(0.3)))

    @jax.jit
    def quoted(sizes):
        changed = observatory
        for size, (name, where) in zip(sizes, parts.items(), strict=True):
            old = where(observatory)
            new = old * (1 + size * (rim if name == "stop" else 1.0))
            changed = eqx.tree_at(where, changed, new)
        return near_planet(sky, changed).width("planet[0]")

    slopes = jax.grad(quoted)(jnp.zeros(3))
    for one, slope in zip(jnp.eye(3) * 1e-3, slopes, strict=True):
        found = (quoted(one) - quoted(-one)) / 2e-3
        np.testing.assert_allclose(slope, found, rtol=1e-3)


@pytest.mark.medium(reason="one law near a planet")
def test_light_that_changes_averages_the_product_of_two_histories():
    """Fails if a window multiplies the averages of two fields, or settling is lost.

    Light is quadratic in the field. With one memory for all of them, the light of a
    window of length T has the variance of the mean of a history of half that memory.
    A history of memory t that settles in s has the correlation of two exponentials,
    with the weights t and -s over t - s, and its square that of three.
    """
    sky, observatory = hole()
    near = near_planet(sky, observatory)
    assert near.settle_s is None
    length_s, t, s = 10 * 50.0, 100.0, 40.0

    def light(memory_s, settle_s=None):
        times = jnp.full_like(near.memories_s, memory_s)
        settle = None if settle_s is None else jnp.full_like(times, settle_s)
        one = dataclasses.replace(near, memories_s=times, settle_s=settle)
        return np.diag(one.starlight())[: len(near.pixels[0][0])]

    def mean(rate):
        u = length_s * rate
        return 2 * (u - 1 + np.exp(-u)) / u**2

    three = t**2 * mean(2 / t) - 2 * s * t * mean(1 / t + 1 / s) + s**2 * mean(2 / s)
    for found, expected in (
        (light(t), mean(2 / t)),
        (light(t, 0.0), mean(2 / t)),
        (light(t, s), three / (t - s) ** 2),
    ):
        np.testing.assert_allclose(found / light(1e30), expected, rtol=1e-9)


@pytest.mark.medium(reason="one law near a planet")
def test_a_bad_pixel_and_frames_of_another_visit():
    """Fails if a pixel without a value spoils a slope or counts in the density.

    Or if a wrong frame is scored.
    """
    sky, observatory = hole(unknown={})
    near = near_planet(sky, observatory, reach_lod=0.7)
    data = near.mean.at[2].set(jnp.nan)
    status = jnp.zeros(data.shape, int).at[2].set(PIXEL_UNKNOWN)
    slopes = jax.grad(lambda y: near.score(y, status)[1])(data)
    assert jnp.all(jnp.isfinite(slopes))
    assert slopes[2] == 0
    known = np.arange(data.size) != 2
    planet = near.response @ near.belief.root
    whole = (near.covariance() + planet @ planet.T)[known][:, known]
    expected = multivariate_normal(cov=whole).logpdf(np.zeros(known.sum()))
    np.testing.assert_allclose(near.score(data, status)[1], expected, rtol=1e-9)
    images = [jnp.zeros((13, 13)), jnp.zeros((13, 13))]
    frames = [
        Frame(name, image, jnp.zeros((13, 13), int))
        for name, image in zip(near.exposures, images, strict=True)
    ]
    near.given(frames[::-1])
    stranger = dataclasses.replace(frames[0], exposure="three")
    for given in (frames[:1], [*frames, frames[0]], [*frames, stranger]):
        with pytest.raises(ValueError, match="one frame of each"):
            near.given(given)


@pytest.mark.medium(reason="four laws near a planet")
@pytest.mark.parametrize("coupled", [0, 1])
def test_a_full_pixel_costs_no_more_than_the_records_that_hold_it(coupled):
    """Fails if a pixel that fills up takes the noise of all the others with it.

    A pixel beside the planet holds next to nothing. It is lost, and so is a neighbor
    that holds some of its charge. The other records are those of a chip on which it is
    not full, with the same errors and the same chance.
    """
    ipc = InterpixelCapacitance([[0.02, 0, 0.01]]) if coupled else None
    whole = near_planet(*hole(unknown={}, ipc=ipc, full_well_e=1e9), reach_lod=0.7)
    rows, columns = (part[part.size // 2] for part in whole.pixels[0])
    wells = np.full((13, 13), 1e9)
    wells[rows, columns] = 1e-3
    full = near_planet(*hole(unknown={}, ipc=ipc, full_well_e=wells), reach_lod=0.7)
    lost = np.concatenate(
        [(y == rows) & (abs(x - columns) <= coupled) for y, x in whole.pixels]
    )
    np.testing.assert_array_equal(is_unknown(full.status), lost)
    rest = np.ix_(~lost, ~lost)
    np.testing.assert_allclose(full.covariance()[rest], whole.covariance()[rest])
    data = whole.mean + 3.0
    found, expected = (one.score(data, full.status)[1] for one in (full, whole))
    np.testing.assert_allclose(found, expected)
    (name,) = whole.belief.names
    assert whole.width(name) < full.width(name) < jnp.inf


@pytest.mark.medium(reason="two laws near a planet")
def test_a_window_that_ends_beside_the_planet_sees_what_the_array_sees():
    """Fails if charge from beside a window, or a flat, is taken from another place.

    The pixels are coupled, so those at the edge hold charge of pixels that the window
    leaves out. How far the points reach moves the starlight by 5e-3. The second
    exposure looks through a narrower stop, so it has a view of the star of its own.
    """
    coupled = InterpixelCapacitance([[0, 0.02, 0], [0.03, 0, 0.005], [0, 0, 0.01]])
    flat = np.random.default_rng(0).uniform(0.5, 1.5, (13, 13))
    sky, observatory = hole(unknown={}, ipc=coupled, flat=flat / flat.mean())
    chip = dataclasses.replace(
        observatory.detectors["array"], origin_yx=(2, 2), shape=(9, 9)
    )
    rolls = ROLLS[0], dataclasses.replace(ROLLS[1], settings=("narrow",))
    whole, window = (
        near_planet(sky, made.with_setting("narrow", stop, round_stop(0.3)), rolls)
        for made in (
            observatory,
            dataclasses.replace(observatory, detectors={"array": chip}),
        )
    )
    assert whole.view == window.view == (0, 1)
    # The first pixel of the window gets charge from all sides, that of the array not.
    for detector, share in ((chip, 1.0), (observatory.detectors["array"], 0.985)):
        *_, shares = _couple(coupled.kernel, *np.zeros((2, 1), int), detector)
        np.testing.assert_allclose(shares.sum(), share)
    records = {
        (k, int(row), int(column)): i
        for i, (k, row, column) in enumerate(
            (k, row, column)
            for k, (rows, columns) in enumerate(whole.pixels)
            for row, column in zip(rows, columns, strict=True)
        )
    }
    same = [
        records[k, int(row) + 2, int(column) + 2]
        for k, (rows, columns) in enumerate(window.pixels)
        for row, column in zip(rows, columns, strict=True)
    ]
    assert len(same) < len(records)
    np.testing.assert_allclose(window.mean, whole.mean[np.array(same)], rtol=1e-2)
    light = whole.starlight()[np.ix_(same, same)]
    np.testing.assert_allclose(window.starlight(), light, atol=1e-2 * light.max())


def by_hand(**parts):
    """A law of a few records without starlight that changes, and two shared values."""
    count = len(parts["n_frames"])
    given = dict(
        mean=jnp.zeros(len(parts["response"])),
        status=jnp.zeros(len(parts["response"]), int),
        point=jnp.zeros(2),
        belief=Gaussian(("x", "y"), jnp.zeros(2), jnp.eye(2)),
        memories_s=jnp.ones((1, 2)),
        settle_s=jnp.zeros((1, 2)),
        parts={},
        view=(0,) * count,
        start_s=jnp.zeros(count),
        stop_s=jnp.ones(count),
        live_s=jnp.ones(count),
        pixels=(),
        exposures=("one", "two")[:count],
    )
    return NearLaw(**(given | parts))


def test_a_law_does_not_win_by_predicting_less():
    """Fails if a recorded pixel without a prediction counts like one without a record.

    The second record lies 5.7 widths from what the law expects. A law that marks this
    pixel would win by 17.3 over the same law without the mark. Without the record the
    first pixel is left, a normal number whose variance is noise and prior, 1 + 1.
    """
    marked = jnp.array([0, PIXEL_UNKNOWN])
    parts = dict(response=jnp.eye(2), noise=(jnp.eye(2),), n_frames=jnp.ones(1))
    near, data = by_hand(status=marked, **parts), jnp.array([0.0, 8.0])
    belief, log_prob = near.score(data)
    assert log_prob == -jnp.inf
    np.testing.assert_allclose(belief.mean, [0.0, 0.0], atol=1e-15)
    one, both = (multivariate_normal(cov=2 * np.eye(n)) for n in (1, 2))
    np.testing.assert_allclose(near.score(data, marked)[1], one.logpdf(0.0))
    np.testing.assert_allclose(by_hand(**parts).score(data)[1], both.logpdf(data))


def test_a_visit_is_as_long_as_its_exposures_say():
    """Fails if an exposure gets less than a frame, or if a list sets the time.

    The later exposure is given first. A quarter of the visit of 1,000 s leaves one
    frame of the shorter one, and no less does.
    """
    near = by_hand(
        response=jnp.eye(2),
        noise=(jnp.eye(1), jnp.eye(1)),
        start_s=jnp.array([900.0, 0.0]),
        stop_s=jnp.array([1000.0, 100.0]),
        n_frames=jnp.array([10.0, 4.0]),
    )
    np.testing.assert_allclose(near.visit_time_s("x", 10.0), 250.0)
    with pytest.raises(Exception, match="shorter than one of its frames"):
        near.width("x", 0.2)


@pytest.mark.medium(reason="two laws near a planet")
def test_a_moved_detector_sees_the_planet_in_the_next_pixel():
    """Fails if the pixels or the star's field stay where they were without the pose.

    The points of the field lie otherwise about these pixels, which moves its light by
    2e-4.
    """
    sky, observatory = hole(unknown={})
    moved = eqx.tree_at(
        lambda o: o.instruments["band"].pose,
        observatory,
        Pose([0.45 * LOD, 0.0]),
        is_leaf=lambda x: x is None,
    )
    still, beside = (near_planet(sky, o, reach_lod=0.7) for o in (observatory, moved))
    for (rows, columns), (up, along) in zip(still.pixels, beside.pixels, strict=True):
        np.testing.assert_array_equal((rows, columns + 1), (up, along))
    np.testing.assert_allclose(beside.mean, still.mean, rtol=1e-3)
    light = still.starlight()
    np.testing.assert_allclose(beside.starlight(), light, atol=1e-2 * light.max())


def test_a_value_that_others_nearly_hide_keeps_its_error():
    """Fails if a small difference of two large responses is lost to roundoff.

    Two records of ``a (x + y)`` and one of ``x``, with noise and prior of one. The
    pair says nothing about ``x`` beyond the prior of ``y``: a (x + y) twice has the
    information ``2 a^2 / (1 + 2 a^2)`` about it, and the third record adds one.
    """
    size = 1e9
    near = by_hand(
        response=jnp.array([[size, size], [size, size], [1.0, 0.0]]),
        noise=(jnp.eye(3),),
        n_frames=jnp.ones(1),
    )
    np.testing.assert_allclose(near.width("x"), 0.5**0.5, rtol=1e-9)


@pytest.mark.medium(reason="three laws near a planet")
def test_a_flat_dims_the_starlight_and_a_charge_that_is_held_makes_the_noise():
    """Fails if speckles ignore the flat, or a fit cannot hold its noise."""
    sky, observatory = hole()
    near = near_planet(sky, observatory, reach_lod=0.7)
    flat = np.random.default_rng(0).uniform(0.5, 1.5, (13, 13))
    flat = flat / flat.mean()
    # Only the second exposure uses the new flat. Fails if both use the first.
    ones = np.ones_like(flat)
    _, changed = hole(flat=ones)
    changed = changed.with_setting(
        "new flat", lambda o: o.detectors["array"].hardware.flat, flat
    )
    rolls = ROLLS[0], dataclasses.replace(ROLLS[1], settings=("new flat",))
    dim = near_planet(sky, changed, rolls, reach_lod=0.7)
    share = np.asarray(near.cut([ones, flat]))
    expected = np.outer(share, share) * near.starlight()
    np.testing.assert_allclose(dim.starlight(), expected, rtol=1e-9)
    held = near_planet(
        sky,
        observatory,
        reach_lod=0.7,
        noise_charge={e.identity: jnp.zeros((13, 13)) for e in ROLLS},
    )
    np.testing.assert_allclose(held.starlight(), near.starlight(), rtol=1e-12)
    # Ten reads of one electron and the dark charge are what is left.
    dark_and_read = 10 + 500 * 1e-3
    np.testing.assert_allclose(np.diag(held.noise[0]), dark_and_read, rtol=1e-6)


def test_copies_of_a_star_that_are_left_out_are_dark():
    """Fails if the light of a resolved star is lost with its fainter copies.

    Three points on a star see one field, its slope and its curvature, with 1, 5e-3 and
    1e-10 of the light. The fields have no part in common.
    """
    fields = np.sqrt([[1.0], [5e-3], [1e-10]]) * np.fft.fft(np.eye(4))[:3]
    star = Starlight(
        fields,
        np.zeros((0, 3, 4)),
        Ripples.none(3, 4),
        *np.zeros((2, 0, 1, 1)),
        np.full(3, 3305.0),
        np.eye(4)[None],
        np.zeros(0),
    )
    seen = _fold(star, 1).known
    assert seen.shape == (2, 4)
    np.testing.assert_allclose(jnp.sum(jnp.abs(seen) ** 2, 0), 1.005, rtol=1e-6)


def test_what_is_not_known_has_to_be_said():
    """Fails if optics count as exact because nobody said anything."""
    sky, observatory = hole(unknown=None)
    with pytest.raises(ValueError, match="does not know"):
        law_near(sky, observatory, ROLLS, PLACE)
    part = observatory.instruments["band"]
    with pytest.raises(ValueError, match="names the errors"):
        dataclasses.replace(
            observatory, instruments={"band": dataclasses.replace(part, unknown=("x",))}
        )


def test_a_state_that_has_seen_frames_is_refused():
    """Fails if a drift that frames have narrowed is taken as settled."""
    sky, observatory = hole()
    state = settled(sky, observatory)
    moved = dataclasses.replace(
        state.belief, mean=state.belief.mean + 0.1, root=state.belief.root / 2
    )
    state = dataclasses.replace(state, belief=moved)
    with pytest.raises(ValueError, match="has seen frames"):
        law_near(sky, observatory, ROLLS, PLACE, state)
    traced = eqx.filter_jit(
        lambda state: law_near(sky, observatory, ROLLS, PLACE, state).starlight()
    )
    with pytest.raises(RuntimeError, match="has seen frames"):
        traced(state)


def test_modes_that_share_noise_are_refused():
    """Fails if two modes that are pushed together count as independent errors."""
    sky, observatory = hole()
    drift = Process.from_covariance(("a", "b"), [[1.0, 0.5], [0.5, 1.0]], [4e3, 2e4])
    telescope = dataclasses.replace(observatory.telescope, drift=drift)
    observatory = dataclasses.replace(observatory, telescope=telescope)
    with pytest.raises(ValueError, match="noise that they share"):
        law_near(sky, observatory, ROLLS, PLACE)


def test_a_detector_that_counts_is_refused():
    """Fails if starlight is added to a record that bends as if it did not."""
    sky, observatory = hole(read_noise_e_rms=60.0)
    chip = observatory.detectors["array"].hardware
    counter = CountingDetector(chip, em_gain=1000.0, threshold_e=300.0)
    observatory = dataclasses.replace(observatory, detectors={"array": counter})
    with pytest.raises(ValueError, match="not linear"):
        law_near(sky, observatory, ROLLS, PLACE)


def of_size(size_m, built):
    """The telescope with its errors at another size, built for it or magnified."""
    sky, observatory = hole()
    telescope, chip = observatory.telescope, observatory.detectors["array"]
    optic = observatory.instruments["band"].optics
    if built:
        optic = optic_with(round_stop(0.38), size_m)
        angle = chip.hardware.grid.basis[0][0] * D / size_m
        chip = camera(pixel_scale_arcsec=angle)
        area = optic.open_share * np.pi / 4 * size_m**2
        telescope = dataclasses.replace(telescope, area_m2=area)
    else:
        telescope = dataclasses.replace(telescope, area_m2=None, diameter_m=size_m)
    band = dataclasses.replace(observatory.instruments["band"], optics=optic)
    return sky, Observatory(telescope, {"array": chip}, {"band": band})


@pytest.mark.slow(reason="a law near the planet and drawn frames of two telescopes")
def test_another_size_of_mirror_is_a_telescope_built_for_it():
    """Fails if the errors on the pupil, the planet or the star ignore the diameter.

    The errors have their spectrum in cycles per meter, so a mirror of 8 m holds more
    ripples than its drawing of 6.5 m. The law, the drawn frames and the field of the
    star have to be those of a telescope built for 8 m. The frames are drawn in a
    compiled function, where their number has to stay a number.
    """
    size_m, out = 8.0, []
    for built in (True, False):
        sky, observatory = of_size(size_m, built)
        near = near_planet(sky, observatory)
        draw = jax.jit(partial(simulate_disturbed, sky, observatory, ROLLS))
        frames = draw(jax.random.key(1))
        ready = prepare(sky, observatory, ROLLS[0])
        field = star_field(ready, ("a",))(jnp.array([2.0]))
        out.append((near.mean, near.covariance(), frames[0].data, field))
    for name, want, got in zip(("mean", "law", "frames", "field"), *out, strict=True):
        atol = 1e-9 * np.abs(np.asarray(want)).max()
        np.testing.assert_allclose(got, want, rtol=0, atol=atol, err_msg=name)
