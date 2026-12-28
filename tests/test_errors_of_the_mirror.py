"""The errors of one mirror on the telescope, seen by all that draws with its optics."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.wavefront_error import PowerLawWavefrontError, WavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap

from coronagraphoto.disturbed import simulate_disturbed
from coronagraphoto.exposure import prepare
from coronagraphoto.near import law_near
from coronagraphoto.night import star_field
from coronagraphoto.observation import collect, place_responses, read
from coronagraphoto.visit import Shared, law, settled
from tests.test_near import LOD, PLACE, ROLLS, D, hole

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-6 of the star")
KIND = PowerLawWavefrontError.from_rms(
    20.0, 2.0, (0.5 / D, 10 / D), jnp.inf, amplitude_rms=0.03
)


@pytest.fixture(autouse=True, scope="module")
def drop_programs():
    """Let go of what the tests have compiled."""
    yield
    jax.clear_caches()


def with_errors(errors, diameter_m=None, **options):
    """Return a sky, and one observatory twice: with the errors, and without."""
    sky, plain = hole(**options)
    if diameter_m is not None:
        mirror = replace(plain.telescope, area_m2=None, diameter_m=diameter_m)
        plain = replace(plain, telescope=mirror)
    mirror = replace(plain.telescope, wavefront_error=errors)
    return sky, replace(plain, telescope=mirror), plain


def image_of(sky, observatory):
    """Return the charge of the star and of the planet."""
    return {"image": collect(prepare(sky, observatory, ROLLS[0])).charge.data[:2]}


def views(sky, observatory):
    """Return what each part that draws light makes of an observatory."""
    ready = prepare(sky, observatory, ROLLS[0])
    near = law_near(sky, observatory, ROLLS, PLACE, reach_lod=1.2)
    frames = simulate_disturbed(sky, observatory, ROLLS, jax.random.key(3), windows=2)
    return {
        **image_of(sky, observatory),
        "point": place_responses(ready, [[0.0, 2 * LOD]], jnp.ones(1))[0].data,
        "field": star_field(ready, ("a", "b"))(jnp.zeros(2)),
        "near": (near.mean, near.parts),
        "frames": [frame.data for frame in frames],
    }


@pytest.mark.medium(reason="five programs, for each of three observatories")
@pytest.mark.parametrize("diameter_m, look", [(None, views), (2 * D, image_of)])
def test_all_that_draws_light_sees_the_errors_of_the_mirror(diameter_m, look):
    """Errors on the telescope are those that somebody puts on the optics by hand.

    Fails if one of the five ways to the light of a star goes round them, or lays them
    on the drawing and not on the mirror that it is magnified to.
    """
    width = D if diameter_m is None else diameter_m
    errors = WavefrontErrorMap.zeros(KIND, width, 10).draw(jax.random.key(0))
    sky, mirror, plain = with_errors(errors, diameter_m)
    camera = plain.instruments["band"]
    axes = prepare(sky, plain, ROLLS[0]).pupil_axes_m()
    assert np.ptp(axes[0]) > 0.9 * width
    optics = camera.optics.with_errors(*errors.on(axes))
    by_hand = replace(plain, instruments={"band": replace(camera, optics=optics)})
    if diameter_m is not None:
        # The errors move light on the pupil, and its open area is that of the design.
        area = camera.collecting_area_m2(plain.telescope)
        assert mirror.instruments["band"].collecting_area_m2(mirror.telescope) == area
    seen, wanted, without = (look(sky, one) for one in (mirror, by_hand, plain))
    for name, one in seen.items():
        three = (jax.tree.leaves(x) for x in (one, wanted[name], without[name]))
        for a, b, c in zip(*three, strict=True):
            size = np.max(np.abs(b))
            np.testing.assert_allclose(a, b, atol=1e-9 * size, err_msg=name)
            assert np.max(np.abs(a - c)) > 1e-3 * size, name


@pytest.mark.medium(reason="four images of a star")
def test_path_and_amplitude_together_light_one_side_of_the_star():
    """A sine of path and a cosine of amplitude are one wave, which leans one way.

    Fails if one of the two has another sign, frequency or size than the other.
    """
    blank = WavefrontErrorMap.zeros(KIND, D, 10)
    (one,) = np.flatnonzero(np.all(np.isclose(blank.cycles_per_m * D, (0.25, 3.25)), 1))
    k = 2 * np.pi / 3305.0
    path, amplitude = np.asarray(blank.deviations)[:, one]
    sizes = np.zeros(blank.ripples.shape)
    sizes[0, 1, one], sizes[1, 0, one] = 0.03 / k / path, 0.03 / amplitude

    def sides(sizes):
        sky, mirror, plain = with_errors(replace(blank, ripples=sizes), n=25)
        light = [
            np.asarray(collect(prepare(sky, one, ROLLS[0])).charge.data[0])
            for one in (mirror, plain)
        ]
        change = light[0] - light[1]
        middle = len(change) // 2
        return change[middle + 3 :].sum(), change[: middle - 2].sum()

    up, down = sides(sizes)
    assert min(up, down) < 0.02 * max(up, down)
    mirrored = sides(sizes * np.array([[[1.0]], [[-1.0]]]))
    np.testing.assert_allclose(mirrored, (down, up), atol=0.02 * max(up, down))


@pytest.mark.medium(reason="584 slopes of an exposure")
def test_the_law_of_the_frames_knows_what_each_ripple_does():
    """A law with the ripples as unknowns has the slopes of the camera itself.

    Fails if some of 584 slopes are lost or change places, which are drawn 32 at a time,
    or the last few that are left over.
    """
    kind = PowerLawWavefrontError.from_rms(
        9.0, 1.0, (0.1, 1.5), np.inf, amplitude_rms=0
    )
    kind = replace(kind, amplitude=kind.path_nm2 * 3e-6)
    errors = WavefrontErrorMap.zeros(kind, D, 5).draw(jax.random.key(4))
    sky, mirror, _ = with_errors(errors)
    ripples = Shared("ripples", lambda _, o: o.telescope.wavefront_error.ripples, 1.0)
    state = settled(sky, mirror, [ripples])
    joint = law(sky, mirror, ROLLS[1:], state, drift_slopes=False)
    assert joint.pixels.response.shape[-1] == 584
    way = jax.random.normal(jax.random.key(5), errors.ripples.shape)

    def record(ripples):
        there = replace(errors, ripples=ripples)
        there = replace(mirror.telescope, wavefront_error=there)
        ready = prepare(sky, replace(mirror, telescope=there), ROLLS[1])
        return read(ready, collect(ready).total()).data

    ends = [record(errors.ripples + side * 1e-3 * way) for side in (1, -1)]
    wanted = (ends[0] - ends[1]) / 2e-3
    found = joint.pixels.response[0] @ way.ravel()
    np.testing.assert_allclose(found, wanted, atol=1e-5 * np.max(np.abs(wanted)))


@pytest.mark.medium(reason="400 images")
def test_drawn_mirrors_have_the_light_that_their_statistic_says():
    """The mean light of many mirrors is that of the law which sums over all of them.

    Fails if the ripples of a map hold another power than the spectrum they came from.
    400 of them give the mean over the pixels near a planet to 4 percent.
    """
    kind = WavefrontError(80.0, 2.9e-4, jnp.inf)
    blank = WavefrontErrorMap.zeros(kind, D, 10)
    sky, mirror, plain = with_errors(blank, unknown={"stays": kind}, sigma_nm=1e-6)
    camera = replace(plain.instruments["band"], unknown=())
    exact = replace(plain, instruments={"band": camera})
    some = [law_near(sky, x, ROLLS[:1], PLACE, reach_lod=1.2) for x in (plain, exact)]
    wanted = float(jnp.mean(some[0].mean - some[1].mean))
    rows, columns = some[0].pixels[0]

    @jax.jit
    def light(errors):
        there = replace(mirror.telescope, wavefront_error=errors)
        ready = prepare(sky, replace(mirror, telescope=there), ROLLS[0])
        return jnp.mean(collect(ready).charge.data[0][rows, columns])

    keys = jax.random.split(jax.random.key(0), 400)
    drawn = jax.lax.map(lambda key: light(blank.draw(key)), keys, batch_size=20)
    found = np.asarray(drawn - light(blank))
    error = found.std() / np.sqrt(len(found))
    assert error < 0.05 * wanted
    np.testing.assert_allclose(found.mean(), wanted, atol=3 * error)


def test_waves_that_the_pupil_cannot_show_are_refused():
    """A pupil of 24 samples draws 24.5 waves as half a wave.

    Fails if such errors go through, on the drawing or on a larger mirror, or if ripples
    without any power are counted.
    """
    _, plain = hole()
    even = WavefrontError(1.0, 0.0, jnp.inf)
    short = PowerLawWavefrontError.from_rms(
        1.0, 2.0, (1 / D, 9 / D), jnp.inf, amplitude_rms=0
    )

    def made(kind, waves, size=1.0):
        errors = WavefrontErrorMap.zeros(kind, size * D, waves)
        mirror = replace(
            plain.telescope,
            area_m2=None,
            diameter_m=size * D,
            wavefront_error=errors,
        )
        return replace(plain, telescope=mirror)

    for size in (1.0, 2.0):
        made(even, 12, size)
        with pytest.raises(ValueError, match=r"12.5 waves .* 24 samples .* with 26"):
            made(even, 13, size)
    made(short, 30)


def test_a_mirror_of_another_size_and_optics_without_a_pupil_are_refused():
    """Fails if errors are laid too coarsely, or are dropped without a word."""
    _, plain = hole()
    camera = plain.instruments["band"]
    toy = replace(camera, optics=ToyCoronagraph(camera.rule.band, D, 16 * LOD))
    for diameter_m, optics, why in (
        (0.9 * D, camera, "diameter_m=6.5"),
        (D, toy, "propagate the field"),
    ):
        errors = WavefrontErrorMap.zeros(KIND, diameter_m, 10)
        mirror = replace(plain.telescope, wavefront_error=errors)
        with pytest.raises(ValueError, match=why):
            replace(plain, telescope=mirror, instruments={"band": optics})
