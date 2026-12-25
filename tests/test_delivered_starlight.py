"""Starlight that came from outside, played back in time, against the optic it is of."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.status import (
    BLUR_LEFT_OUT,
    NONFINITE,
    OUT_OF_LINEAR_RANGE,
    is_unknown,
)
from optixstuff.apertures import Circular
from optixstuff.delivered_star import DeliveredStar, star_from_series
from optixstuff.grids import PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.wavefront_error import WavefrontError
from priorities import Process

from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.disturbed import simulate_disturbed
from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.near import law_near
from coronagraphoto.night import star_field, take
from coronagraphoto.observation import collect, expected
from coronagraphoto.visit import Shared, law, settled
from tests.live_hole import (
    BAND,
    DRIFT,
    FOCAL,
    LOD,
    NAMES,
    D,
    dig,
    in_the_hole,
    observatory,
    optic,
    read_delivery,
    sky,
    star_at,
    turns,
    visit,
    write_delivery,
)

pytestmark = pytest.mark.float64_only(reason="starlight at 3e-10 of the star")
TIMES_S = np.arange(0.0, 14001.0, 200.0)
VISITS = (visit("one", 500.0), visit("two", 4500.0, 40.0), visit("three", 9000.0, 80.0))
PLANET = Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 1e3)
SKY, HOLE = sky(), in_the_hole()


@pytest.fixture(scope="module")
def live():
    """The optic that stands for the model of an observatory."""
    return dig()


@pytest.fixture(scope="module")
def delivery(live, tmp_path_factory):
    """Its star and 0.03 nm rms of drift in each of eight modes, by way of a file."""
    path = tmp_path_factory.mktemp("delivery") / "run.npz"
    write_delivery(path, live, TIMES_S, turns(0.03, TIMES_S))
    return read_delivery(path, optic())


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="three images of a live optic with a scatter in eight modes")
def test_an_image_is_that_of_the_live_optic(live, delivery):
    """Fails if the history is dropped, read at another time, or without its scatter.

    Three exposures of 3000 s, in units of the noise of each pixel.
    """
    star, history = delivery
    for exposure in VISITS:
        (true, _), (seen, _) = (
            expected(SKY, observatory(optics, history), exposure)
            for optics in (live, star)
        )
        assert not np.any(seen.status)
        off = np.asarray(seen.data - true.data)[HOLE] / np.sqrt(true.data)[HOLE]
        assert np.abs(off).max() < 0.1
        # The drift gives most of the starlight, so all of this rests on the history.
        still, _ = expected(SKY, observatory(star), exposure)
        shine, dark = (np.asarray(x.data)[HOLE].mean() for x in (seen, still))
        assert shine > 20 * dark


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="16 images of a live optic")
def test_an_image_is_the_mean_of_its_instants(live, delivery):
    """Fails if a mean over the exposure is anything but the mean of the light in it.

    The truth is the live optic at each sample of the run, without a history, and the
    light on a line from one sample to the next.
    """
    star, history = delivery
    exposure = visit("even", 600.0)
    instants = history.nm[(TIMES_S >= 600.0) & (TIMES_S <= 3600.0)]
    share = np.full(16, 1 / 15)
    share[[0, -1]] /= 2

    still = prepare(SKY, observatory(live), exposure)
    moving = prepare(SKY, observatory(star, history), exposure)

    def at(nm):
        return collect(still, Wavefront(DRIFT, nm)).total().data

    true = np.tensordot(share, np.asarray(jax.lax.map(at, instants)), 1)[HOLE]
    seen = np.asarray(collect(moving).total().data)[HOLE]
    assert (np.abs(seen - true) / np.sqrt(true)).max() < 0.1


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="the first image of a live optic, and of three kinds")
def test_the_leak_of_the_table_does_not_count_twice(live, delivery):
    """Fails if starlight of the table is added to that of the delivery.

    In a still hole, with a table whose own starlight is much brighter there. The mean
    is right to 1 percent, and each pixel to 5 percent of the mean.
    """
    flawed = optic(jnp.zeros(len(NAMES)).at[-1].set(0.3))
    true, seen, table = (
        np.asarray(expected(SKY, observatory(optics), VISITS[0])[1].charge.data[0])[
            HOLE
        ]
        for optics in (live, replace(delivery[0], rest=flawed), flawed)
    )
    assert table.mean() > 100 * true.mean()
    np.testing.assert_allclose(seen.mean(), true.mean(), rtol=0.01)
    np.testing.assert_allclose(seen, true, atol=0.05 * true.mean())


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="24 windows of a live optic")
def test_frames_are_those_of_the_live_optic(live, delivery):
    """Fails if a drift around the history acts otherwise than on the live optic.

    Both have one key, so one drift. The star is bright and the history fast.
    """
    star, _ = delivery
    bright = sky(star=2e7)
    history = WavefrontHistory(DRIFT, TIMES_S, turns(0.03, 4 * TIMES_S), "linear")
    drift = Process(DRIFT, jnp.full(len(DRIFT), 0.03), jnp.full(len(DRIFT), 1000.0))
    exposures, key = VISITS[:1], jax.random.key(1)
    (true,), (seen,) = (
        simulate(bright, observatory(optics, history, drift), exposures, key, windows=4)
        for optics in (live, star)
    )
    off = np.asarray(seen.data - true.data)[HOLE] / np.sqrt(true.data)[HOLE]
    assert np.abs(off).max() < 1
    alone, _ = take(
        bright, observatory(star, history, drift), exposures[0], key, windows=4
    )
    np.testing.assert_array_equal(alone.data, seen.data)


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="five frames in windows")
def test_a_frame_is_the_sum_of_its_quarters(delivery):
    """Fails if the history does not move from window to window of a frame.

    The history and a drift around it beat inside an exposure, which the mean of the
    history over the exposure loses. The drift is a function of the key and of time, so
    four short frames in one window each hold the light of a long one in four.
    """
    star, _ = delivery
    history = WavefrontHistory(DRIFT, TIMES_S, turns(0.03, 4 * TIMES_S), "linear")
    drift = Process(DRIFT, jnp.full(len(DRIFT), 0.03), jnp.full(len(DRIFT), 1000.0))
    here, key = observatory(star, history, drift), jax.random.key(1)

    def drawn(exposures, windows):
        frames = simulate(sky(star=2e7), here, exposures, key, windows=windows)
        return sum(np.asarray(frame.data) for frame in frames)[HOLE]

    quarters = [visit(f"q{i}", 500.0 + 750.0 * i, seconds=750.0) for i in range(4)]
    whole, parts = drawn(VISITS[:1], 4), drawn(quarters, 1)
    off = (whole - parts) / np.sqrt(whole + parts)
    assert np.abs(off).max() < 5, np.abs(off).max()
    assert 0.8 < np.sqrt(np.mean(off**2)) < 1.2, np.sqrt(np.mean(off**2))


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="two laws of three exposures, one with a live optic")
def test_a_law_reads_a_planet_beside_a_known_history(live, delivery):
    """Fails if the law leaves the history out, or takes it for something to learn."""
    star, history = delivery
    frames = simulate(SKY, observatory(live, history), VISITS, jax.random.key(1))

    def score(optics, history):
        here = observatory(optics, history)
        joint = law(SKY, here, VISITS, settled(SKY, here, [PLANET]))
        scored, _ = joint.given(frames)
        belief = scored.belief
        assert belief.names == ("planet[0]",)
        return (
            float(scored.log_prob),
            float(belief.mean[0]),
            abs(float(belief.root[0, 0])),
        )

    true, seen, without = (
        score(*pair) for pair in ((live, history), (star, history), (star, None))
    )
    assert abs(seen[1] - true[1]) < 0.1 * true[2]
    np.testing.assert_allclose(seen[2], true[2], rtol=0.02)
    assert abs(seen[1] - 1) < 3 * seen[2]
    assert abs(seen[0] - true[0]) < 10
    assert without[0] < seen[0] - 1e6


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="two laws near a planet, one with a live optic")
def test_the_law_near_a_planet_takes_the_star_that_was_delivered(live, delivery):
    """Fails if it reads the star of the table, or an optic has to hold a pupil for it.

    The hole drifts by 10 pm in each of eight modes. An unknown error without a name has
    no way into a delivery, and that is refused with a word on what would be needed.
    """
    star, _ = delivery
    drift = Process(DRIFT, jnp.full(len(DRIFT), 0.01), jnp.full(len(DRIFT), 5000.0))
    place = (0.0, 4.5 * LOD)

    def near(optics, unknown=None):
        here = observatory(optics, drift=drift)
        camera = replace(here.instruments["camera"], unknown=tuple(unknown or ()))
        telescope = replace(here.telescope, unknown=unknown or {})
        here = replace(here, telescope=telescope, instruments={"camera": camera})
        state = settled(SKY, here, [PLANET])
        return law_near(SKY, here, VISITS[:2], place, state, reach_lod=1.2)

    true, seen = near(live), near(star)
    peak = float(jnp.max(true.starlight()))
    np.testing.assert_allclose(seen.starlight(), true.starlight(), atol=0.02 * peak)
    widths = [float(one.width("planet[0]")) for one in (true, seen)]
    np.testing.assert_allclose(widths[1], widths[0], rtol=0.02)
    with pytest.raises(NotImplementedError, match=r"more modes.*Telescope\.drift"):
        near(star, {"figure": WavefrontError(1.0, 0.0, jnp.inf)})
    with pytest.raises(RuntimeError, match="another size"):
        near(replace(star, diameter_arcsec=0.5 * LOD))


@vv.case("delivered-starlight", "solution-verification")
@pytest.mark.medium(reason="100 visits of three exposures")
def test_a_history_that_errs_is_known_up_to_its_error(delivery):
    """Fails if an error of the history is not in the error of a planet.

    The run is wrong by 2 pm in each mode, which forgets in 5000 s, and the law is told
    so. Real errors of the planet over the quoted ones: 1.05 in 1900 visits, about which
    a hundred of them scatter by 0.07. These hundred give 1.21. A law that takes the
    history for exact quotes errors that are too small by a factor of several.
    """
    star, history = delivery
    cheap = replace(star, rest=ToyCoronagraph(BAND, D, 12 * LOD, order=36))
    error = Process(DRIFT, jnp.full(len(DRIFT), 0.002), jnp.full(len(DRIFT), 5000.0))
    truth = observatory(cheap, history, error)
    laws = [
        law(SKY, here, VISITS, settled(SKY, here, [PLANET]))
        for here in (truth, observatory(cheap, history))
    ]

    @eqx.filter_jit
    def miss(laws, key):
        """Return the error of the planet over the one that each law quotes."""
        frames = simulate(SKY, truth, VISITS, key, windows=4)
        beliefs = [one.given(frames)[0].belief.select(["planet[0]"]) for one in laws]
        return jnp.stack(
            [(b.mean[0] - 1) / jnp.sqrt(jnp.sum(b.root**2)) for b in beliefs]
        )

    pulls = np.array([miss(laws, jax.random.key(seed)) for seed in range(100)])
    told, not_told = np.sqrt(np.mean(pulls**2, axis=0))
    assert 0.75 < told < 1.3
    assert not_told > 3


@vv.case("delivered-starlight", "code-verification")
@pytest.mark.medium(reason="20 fields of a live optic at five wavelengths")
def test_a_series_of_images_gives_the_image_too(live):
    """Fails if a video of a hole, whose frames are means, is taken for instants."""
    edges_s = np.arange(0.0, 6001.0, 300.0)
    middles = turns(0.03, (edges_s[1:] + edges_s[:-1]) / 2)
    nms = np.linspace(525.0, 575.0, 5)
    video = np.stack(
        [
            np.sum(np.abs(jax.lax.map(star_at(live, DRIFT, nm), middles)) ** 2, axis=1)
            for nm in nms
        ],
        axis=1,
    )
    star, history = star_from_series(
        optic(),
        grid=FOCAL,
        wavelengths_nm=nms,
        times_s=edges_s,
        images=video,
        held="bins",
        diameter_arcsec=0.0,
    )
    steps = WavefrontHistory(DRIFT, edges_s, middles, "bins")
    exposure = visit("one", 450.0)
    true, seen = (
        np.asarray(expected(SKY, observatory(*pair), exposure)[0].data)[HOLE]
        for pair in ((live, steps), (star, history))
    )
    assert np.abs((seen - true) / np.sqrt(true)).max() < 0.2


def test_an_exposure_outside_of_the_history_gives_no_number(delivery):
    """Fails if a series goes on beyond its end, or a line beyond its range.

    A known exposure is refused by its name. One whose start is traced gets marks, and
    so does one with a mode beyond the range that was stated.
    """
    star, history = delivery
    late, here = visit("late", 12500.0), observatory(star, history)
    with pytest.raises(ValueError, match="'late' lasts from 12500 to 15500 s"):
        expected(SKY, here, late)

    @eqx.filter_jit
    def words(start_s):
        image, light = expected(SKY, here, replace(late, start_s=start_s))
        return image.status, light.charge.status[1]

    whole, planet = words(jnp.array(12500.0))
    assert np.all(np.asarray(whole) & NONFINITE) and not np.any(is_unknown(planet))
    assert not np.any(is_unknown(words(jnp.array(500.0))[0]))
    far = replace(history, scale=6.0)
    image, _ = expected(SKY, observatory(star, far), VISITS[0])
    assert np.all(np.asarray(image.status) & OUT_OF_LINEAR_RANGE)


@pytest.mark.medium(reason="four laws of one or two exposures")
def test_a_history_is_of_the_telescope(delivery):
    """Fails if a setting changes the past, or the memory of an error that lasts.

    A state also knows which past it learned on.

    Before any frame a state serves every history, because a fit moves it.
    """
    star, history = delivery
    here = observatory(star, history)
    other = here.with_setting("later", lambda o: o.telescope.history.shift_s, 100.0)
    with pytest.raises(ValueError, match=r"changes Telescope\.history"):
        law(SKY, other, [replace(VISITS[0], settings=("later",))])

    figure = WavefrontError(1.0, 0.0, 100.0)
    named = replace(here.telescope, unknown={"figure": figure})
    faster = replace(here, telescope=named).with_setting(
        "faster", lambda o: o.telescope.unknown["figure"].tau_s, 10.0
    )
    with pytest.raises(ValueError, match=r"changes Telescope\.unknown"):
        law(SKY, faster, [replace(VISITS[0], settings=("faster",))])

    moved = observatory(star, replace(history, scale=1.1))
    start = settled(SKY, here, [PLANET])
    first = law(SKY, moved, VISITS[:1], start)
    _, after = first.given(first.sample(jax.random.key(0))[0])
    law(SKY, moved, VISITS[1:], after)
    with pytest.raises(ValueError, match=r"learned from frames .* another history"):
        law(SKY, here, VISITS[1:], after)
    assert "a known history of 8 modes" in str(here)


@pytest.mark.medium(reason="a table of apertures of a live optic with a scatter")
def test_one_table_of_apertures_serves_all_exposures(live, delivery):
    """Fails if a planet's light is worked out again for every wavefront of the star.

    Behind a delivered star a planet does not follow the wavefront. Behind a live optic
    it does, and a table made for one exposure is refused for the next.
    """
    star, history = delivery
    step = 0.4 * LOD
    places = PixelGrid.regular(
        (4, 4), step, "arcsec", center=(1.5, 1.5 - 4.5 / 0.4), frame=FOCAL.frame
    )
    nothing = Subtraction(
        star_residual=0.0,
        disk_residual=0.0,
        rolls=1,
        reference_share=0.0,
        basis="the noise of the light alone",
    )

    def counts(optics, order):
        one, two = (
            prepare(SKY, observatory(optics, history, order=order), exposure)
            for exposure in (visit("one", 500.0), visit("two", 4500.0))
        )
        table = reduce_to_apertures(one, Circular(0.7), places)
        around = collect_background(two)
        return around.counts(table, jnp.array([0.0, 4.5 * LOD]), nothing)

    here = counts(star, 3)
    assert not is_unknown(here.status)
    with pytest.raises(ValueError, match="drift, history or command"):
        counts(live, 1)


def test_the_field_that_a_loop_reads_is_that_of_the_camera(delivery):
    """Fails if a loop on a delivered star sees another field than the camera squares.

    A mode that the loop asks for is a total, and the history has the others.
    """
    star, history = delivery
    ready = prepare(
        SKY, observatory(star, history), visit("short", 3000.0, seconds=1.0)
    )
    seen = star_field(ready, DRIFT[2:])(jnp.full(6, 0.02))
    light = np.sum(np.abs(np.asarray(seen)) ** 2, axis=0) * float(
        ready.plan.live_time_s
    )
    past = history.over(3000.0, 3001.0).mean_nm
    whole = Wavefront(DRIFT, jnp.concatenate((past[:2], jnp.full(6, 0.02))))
    plain = prepare(SKY, observatory(star), visit("short", 3000.0, seconds=1.0))
    charge = np.asarray(collect(plain, whole).charge.data[0])
    np.testing.assert_allclose(light, charge, atol=2e-3 * charge.max())


@pytest.mark.parametrize("charge", [2, 4])
def test_a_wider_star_leaks_as_the_design_does(charge):
    """Fails if the size of the star is left out, or its light counted twice.

    Behind a vortex, with errors of 0.3 nm. For a charge of 2 the size is most of the
    light, 94 percent of it.
    """
    flawed, design = (
        optic(own, charge) for own in (jnp.zeros(len(NAMES)).at[-1].set(0.3), None)
    )
    size, nodes = 0.1 * LOD, jnp.array([550.0])
    field = star_at(flawed, DRIFT, 550.0)(jnp.zeros(len(DRIFT)))
    star = DeliveredStar(
        design,
        grid=FOCAL,
        wavelengths_nm=nodes,
        names=(),
        field=field[None],
        response=jnp.zeros((0, 1, *field.shape)),
        reach_nm=1.0,
        diameter_arcsec=0.0,
    )
    grid = observatory(design).detectors["chip"].grid
    seen = star.columns(jnp.zeros(2), size, nodes, grid)
    true = np.asarray(flawed.columns(jnp.zeros(2), size, nodes, grid).data[0])[HOLE]
    point = np.asarray(star.columns(jnp.zeros(2), 0.0, nodes, grid).data[0])[HOLE]
    assert np.all(np.asarray(seen.status) == BLUR_LEFT_OUT)
    np.testing.assert_allclose(
        np.asarray(seen.data[0])[HOLE].mean(), true.mean(), rtol=1e-3
    )
    if charge == 2:
        assert point.mean() < 0.1 * true.mean()


def test_what_cannot_follow_a_history_refuses_it(delivery):
    """Fails if a law that needs one wavefront takes a mean in silence."""
    star, history = delivery
    here = observatory(star, history)
    imager = replace(here.instruments["camera"], unknown=())
    here = replace(here, instruments={"camera": imager})
    with pytest.raises(ValueError, match=r"history that moves inside it.*mean_nm"):
        law_near(SKY, here, VISITS[:1], (0.0, 4.5 * LOD))


def test_errors_without_a_name_come_on_top_of_a_history(live, delivery):
    """Fails if the camera that knows the unnamed errors forgets the known history."""
    _, history = delivery
    here = observatory(live, history, order=1)
    imager = replace(here.instruments["camera"], unknown=())
    here = replace(here, instruments={"camera": imager})
    key = jax.random.key(0)
    (one,) = simulate_disturbed(SKY, here, VISITS[:1], key, windows=2)
    true, _ = expected(SKY, here, VISITS[0])
    off = np.asarray(one.data - true.data)[HOLE] / np.sqrt(true.data)[HOLE]
    assert np.abs(off.mean()) < 0.3 and off.std() < 1.3
