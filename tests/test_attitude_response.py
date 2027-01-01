"""Rolls of a telescope whose wavefront follows them, against formulas by hand.

The star's field is that of a point at each place where the planet stands, times a small
number. Two modes at each place add the same field, one in phase and one a quarter of a
wave away. So what the roll adds looks like the planet, and an error has a closed form.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from optixstuff.attitude import AttitudeResponse
from optixstuff.delivered_star import DeliveredStar
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from priorities import Process

from coronagraphoto.exposure import prepare, prepare_all
from coronagraphoto.frames import _collect_in_windows, _keys_of, simulate
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, law, settled
from tests.live_hole import LOD, D, sky, visit

pytestmark = pytest.mark.float64_only(reason="contrasts of 1e-8")

BAND = Band(549.0, 551.0)
FIELD, SLOPE = 1e-4, 1e-4
"""Field of the star at a place, and what one nm adds, over that of a whole star."""
PLANET = 1e-8
UNIT_DEG = 90.0
FOCAL = PixelGrid.focal(96, 0.25, Frame(BAND.center_nm, D, "circumscribed"))


def clear_pupil():
    """A telescope without a mask, in which a planet looks the same everywhere."""
    pupil = PixelGrid.pupil(64)
    r = np.hypot(*map(np.asarray, pupil.coordinates()))
    opening = jax.nn.sigmoid(200 * (0.47 - r)) * (r < 0.5)
    stop = Stage("stop", SampledOptic(opening, pupil, PlaneKind.PUPIL))
    return LiveOptics(
        Field(opening, pupil, PlaneKind.PUPIL), OpticalPath((stop,)), BAND, D
    )


CLEAR = clear_pupil()


def optics_with(rolls_deg):
    """Return the optics whose modes lie on the places of the planet at these rolls."""
    middle, grid = BAND.center_nm, FOCAL.to_arcsec(BAND.center_nm)

    @jax.jit
    def point(at):
        return CLEAR.fields(at, None, jnp.array([middle]), grid)[0] * LOD

    places = [
        4.5 * LOD * jnp.array([np.sin(np.radians(r)), np.cos(np.radians(r))])
        for r in rolls_deg
    ]
    points = jnp.stack([point(at) for at in places])
    names = tuple(f"{i}{part}" for i in range(len(places)) for part in "ab")
    star = DeliveredStar(
        CLEAR,
        grid=FOCAL,
        wavelengths_nm=[middle],
        names=names,
        field=FIELD * points.sum(axis=0)[None],
        response=SLOPE * jnp.repeat(points, 2, 0)[:, None]
        * jnp.tile(jnp.array([1, 1j]), len(places))[:, None, None, None, None],
        reach_nm=1e9,
        diameter_arcsec=0.0,
        band=BAND,
    )  # fmt: skip
    return star


def observe(optics, sigma_nm=None, drift=None, **options):
    """Return an observatory with these optics, which may answer to the roll."""
    answer = None
    if sigma_nm is not None:
        answer = AttitudeResponse(optics.names, sigma_nm, unit_deg=UNIT_DEG, **options)
    chip = DetectorHardware(
        shape=(27, 27),
        pixel_scale_arcsec=0.45 * LOD,
        dark_current_e_per_pixel_s=1e-4,
        read_noise_e_rms=0.5,
    )
    gain = Transmission([BAND.low_nm, BAND.high_nm], [1.0, 1.0])
    rule = BandRule.from_band(BAND, order=1)
    return Observatory(
        Telescope(25.0, drift, attitude_response=answer),
        {"chip": IntegratingDetector(chip)},
        {"camera": Instrument(optics, "chip", rule, gain)},
    )


def planet_error(observatory, scene, rolls_deg, *, free=True, electrons=None, **rules):
    """Return the quoted error of the planet, as a contrast."""
    exposures = [
        visit(f"e{i}", 3600.0 * i, roll_deg=roll) for i, roll in enumerate(rolls_deg)
    ]
    shared = (Shared("planet", lambda s, _: s["a"].planets[0].flux_scale, 1e4),)
    image, noise = None, None
    if free:
        names = [one.identity for one in exposures]
        image = Leftover(names, EvenLight(1e-4), common=1, follows=())
    if electrons is not None:
        noise = {one.identity: jnp.full((27, 27), electrons) for one in exposures}
    joint = law(
        scene, observatory, exposures, settled(scene, observatory, shared),
        image=image, noise_charge=noise, **rules,
    )  # fmt: skip
    scored = joint.pixels.given(joint.pixels.center, joint.pixels.status)
    at = scored.belief.names.index("planet[0]")
    return PLANET * float(jnp.linalg.norm(scored.belief.root[at]))


@pytest.mark.medium(reason="one law for two and for six exposures, 10 s cold")
def test_repeated_pairs_do_not_average_an_odd_answer():
    """Fails if returns to a roll get another wavefront, or a width enters wrongly.

    The light of the star goes with the change as ``2 Re(E* d)``, with the variance
    ``2 C <|d|**2>`` at each of two places. So the error is ``sqrt(2 C) * change /
    sqrt(2)`` for the field change between the ends, in one pair and in three. Noise of
    a quarter of that hides how far the planet moves in its orbit, and is added.
    """
    ends = -UNIT_DEG, UNIT_DEG
    optics, scene = optics_with(ends), sky(PLANET, star=1e9)
    still, odd = observe(optics), observe(optics, [0.03, 0.0])
    change = 2 * 0.03 * SLOPE * np.sqrt(2)
    wanted = np.sqrt(2 * FIELD**2) * change / np.sqrt(2)
    for pairs in (1, 3):
        photons, found = (
            planet_error(each, scene, ends * pairs, electrons=5e7 * pairs)
            for each in (still, odd)
        )
        assert photons < 0.3 * wanted
        np.testing.assert_allclose(np.hypot(photons, wanted), found, rtol=0.01)


@pytest.mark.medium(reason="the law with and without products, 15 s cold")
def test_an_even_answer_costs_two_symmetric_rolls_nothing():
    """Fails if the sign of a roll is lost, or if products of an answer are lasting.

    The same noise is given to all, since the answer adds light to it.
    """
    ends = -UNIT_DEG, UNIT_DEG
    optics, scene = optics_with(ends), sky(PLANET, star=1e9)
    still = planet_error(observe(optics), scene, ends, electrons=1e5)
    for squares in (False, True):
        observatory = observe(optics, [0.0, 1.0])
        found = planet_error(observatory, scene, ends, electrons=1e5, squares=squares)
        np.testing.assert_allclose(found, still, rtol=1e-4)


@pytest.mark.medium(reason="laws of three and of four exposures, 20 s cold")
@pytest.mark.parametrize("count", [3, 4])
def test_each_pattern_in_time_costs_its_share_of_the_photons(count):
    """Fails if the linear law knows an answer too well, or takes too much for it.

    For ``n`` rolls with places of their own and ``p`` patterns in time without a known
    size the variance is ``n / (n - p)`` of that with a known background. The lasting
    image is one, and the odd and the even answer are one each.
    """
    rolls = np.linspace(-UNIT_DEG, UNIT_DEG, count)
    optics, scene = optics_with(rolls), sky(PLANET, star=1e9)

    def error(sigma_nm, **options):
        made = observe(optics, sigma_nm)
        return planet_error(made, scene, rolls, electrons=1e5, **options)

    known = error(None, free=False)
    cases = [(None, 1), ([1e3, 0.0], 2), ([1e5, 0.0], 2)]
    if count == 4:
        cases.append(([1e4, 1e4], 3))
    for sigma_nm, patterns in cases:
        ratio = (error(sigma_nm) / known) ** 2
        np.testing.assert_allclose(ratio, count / (count - patterns), rtol=0.03)


@pytest.mark.medium(reason="the law with products of six states, 15 s cold")
def test_the_law_holds_the_products_of_the_answer_and_the_drift():
    """Fails if a product of two states has another covariance than normal numbers do.

    Light is ``|E + sum_m x_m G_m|**2``. For normal ``x`` the covariance of two records
    follows from that of ``x`` (Isserlis 1918). One mode drifts and answers to the roll.
    The images are those of a telescope that holds still.
    """
    rolls = -30.0, 75.0
    optics, scene = optics_with(rolls[:1]), sky(0.0)
    drift = Process(("0a",), [1.5], [4000.0])
    observatory = observe(optics, [[1.0, 2.0], [0.5, 0.7]], drift)
    exposures = [visit(f"e{i}", 3600.0 * i, roll) for i, roll in enumerate(rolls)]
    joint = law(scene, observatory, exposures, squares=True)
    response, belief = joint.pixels.response, joint.pixels.belief
    roots = [
        np.einsum("yxk,kr->yxr", response[e], belief.root[np.array(reads)])
        for e, reads in enumerate(joint.pixels.reads)
    ]

    plain = prepare(scene, observe(optics), exposures[0])

    def image(nm):
        seen = collect(plain, Wavefront(optics.names, nm), components=("star",))
        return np.asarray(seen.total().data)

    calm, one, two = image([0, 0]), image([1, 0]), image([0, 1])
    bend = np.stack(
        [(one + image([-1, 0])) / 2 - calm, (two + image([0, -1])) / 2 - calm]
    )
    slope = np.stack([(one - image([-1, 0])) / 2, (two - image([0, -1])) / 2])
    cross = (image([1, 1]) - one - two + calm) / 2
    square = np.stack([[bend[0], cross], [cross, bend[1]]])
    u = np.array(rolls) / UNIT_DEG
    lasting = np.zeros((2, 2, 2, 2))  # mode, mode, exposure, exposure
    for m, (a, b) in enumerate([[1.0, 2.0], [0.5, 0.7]]):
        lasting[m, m] = a**2 * np.outer(u, u) + b**2 * np.outer(u**2, u**2)
    # The drift moves inside an exposure, so its squares are means over time.
    x, w = np.polynomial.legendre.leggauss(60)
    w = np.outer(w, w) / 4
    start = np.array([0.0, 3600.0])
    times = start[:, None] + 1500.0 * (x + 1)
    for e, f in ((0, 1), (1, 1)):
        now, then = np.meshgrid(times[e], times[f], indexing="ij")
        r = lasting[:, :, e, f][..., None, None] * np.ones(now.shape)
        r[0, 0] += 1.5**2 * np.exp(-abs(now - then) / 4000.0)
        mean_r = np.einsum("mnab,ab->mn", r, w)
        pairs = np.einsum("ikab,jlab,ab->ijkl", r, r, w)
        wanted = np.einsum("iyx,jvu,ij->yxvu", slope, slope, mean_r)
        wanted += 2 * np.einsum("ijyx,klvu,ijkl->yxvu", square, square, pairs)
        found = np.einsum("yxr,vur->yxvu", roots[e], roots[f])
        # A sum over 60 points is not exact where the drift meets itself.
        tol = 1e-8 if e != f else 1e-4
        np.testing.assert_allclose(found, wanted, atol=tol * abs(wanted).max(), rtol=0)


@pytest.mark.medium(reason="60 drawn visits and one law, 15 s cold")
def test_drawn_visits_have_one_answer_and_the_quoted_error():
    """Fails if a world gets a new answer at a return, or another size than the law has.

    The fluxes of 60 worlds scatter as the law says, within four of their own errors. An
    answer that is added leaves the drift of a key as it was.
    """
    ends = -UNIT_DEG, UNIT_DEG
    optics, scene = optics_with(ends), sky(PLANET, star=1e11)
    drift = Process(("0a",), [1e-3], [4000.0])
    observatory = observe(optics, [0.03, 0.01], drift)
    exposures = [visit(f"e{i}", 3600.0 * i, r) for i, r in enumerate(ends * 2)]
    image = Leftover([x.identity for x in exposures], EvenLight(1e-5), common=1)
    shared = (Shared("planet", lambda s, _: s["a"].planets[0].flux_scale, 1e4),)
    state = settled(scene, observatory, shared)
    joint, away = law(scene, observatory, exposures, state, image=image), []
    visits = 60
    for key in jax.random.split(jax.random.key(3), visits):
        frames = simulate(scene, observatory, exposures, key, windows=1)
        data, status = joint.ordered(frames)
        found = joint.pixels.given(data, status).belief
        at = found.names.index("planet[0]")
        away.append((found.mean[at] - 1) / jnp.linalg.norm(found.root[at]))
    assert abs(np.mean(np.square(away)) - 1) < 4 * np.sqrt(2 / visits)

    path, window = _keys_of(jax.random.key(7))[0], (100.0, 900.0)
    alone = drift.path(path).window(*window)
    both = observatory.telescope.process.path(path)
    np.testing.assert_array_equal(both.window(*window)[:1], alone)
    later = both.window(1e7, 2e7)
    np.testing.assert_array_equal(both.window(*window)[1:], later[1:])


@pytest.mark.medium(reason="an image and its windows at two rolls, 10 s cold")
def test_an_answer_that_lags_remembers_the_rolls_before():
    """Fails if a lag starts at the wrong roll or time, or parts do not make the whole.

    Three exposures with gaps. Two of them hold one roll, and the last one turns. The
    drawn light of an exposure is that of its windows, which is what the law has.
    """
    lag_s, rolls = 5000.0, (45.0, -45.0, -45.0)
    optics = optics_with(rolls[:1])
    observatory = observe(optics, 1.0, lag_s=lag_s)
    exposures = [
        visit("a", 0.0, rolls[0]),
        visit("b", 4000.0, rolls[1]),
        visit("c", 7500.0, rolls[2]),
    ]
    turning = replace(exposures[2].pointing, roll_stop_deg=90.0)
    exposures[2] = replace(exposures[2], pointing=turning)
    ready = prepare_all(sky(0.0), observatory, exposures[::-1])[::-1]
    # The telescope turns when the first exposure ends, at 3000 s.
    powers = np.array([[0.5, 0.25], *[[-0.5, 0.25]] * 2])
    for one, goal, time_s in zip(ready, powers, (0.0, 1000.0, 4500.0), strict=True):
        wanted = goal + (powers[0] - goal) * np.exp(-time_s / lag_s)
        np.testing.assert_allclose(one.powers, wanted, rtol=1e-12)

    states = observatory.telescope.process.names
    nm = jnp.array([1.0, -2.0, 0.5, 3.0])
    for one, rtol in ((ready[1], 1e-9), (ready[2], 2e-3)):
        whole = collect(one, Wavefront(states, nm)).total().data
        drawn = eqx.filter_jit(_collect_in_windows)
        parts = drawn((one, jnp.tile(nm, (4, 1))), states, 1)[0]
        np.testing.assert_allclose(parts, whole, rtol=rtol, atol=rtol * whole.max())

    _, state = law(sky(0.0), observatory, exposures[:1]).sample(jax.random.key(0))
    with pytest.raises(ValueError, match="in one call"):
        law(sky(0.0), observatory, exposures[1:], state)
