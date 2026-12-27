"""Leftover light behind a stop with three holes, whose point source has side lights.

A speckle passes the same stop as a planet, so it has the same side lights at the same
angles. These tests ask whether the errors that a law quotes for a planet hold there.
"""

from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from optixstuff import FramePlan
from optixstuff.grids import PixelGrid
from optixstuff.wavefront_error import WavefrontError
from physicaloptix.core import Field, PlaneKind
from priorities import Grain

from coronagraphoto.exposure import prepare
from coronagraphoto.leftover import (
    EvenLight,
    Leftover,
    PixelErrors,
    Share,
    Speckles,
    learn_leftover,
)
from coronagraphoto.near import law_near
from coronagraphoto.observation import place_responses
from coronagraphoto.visit import law
from tests.test_near import LOD, N, hole, optic_with, round_hole, round_stop
from tests.test_visit import visit

pytestmark = pytest.mark.float64_only(reason="starlight at 1e-6 of the star")
SIZE = 25  # pixels of 0.45 lambda/D
ONE = (replace(visit("one", 0.0, 0), plan=FramePlan(100.0, 10)),)
NAMES = ("one",)
NM = 3305.0


@pytest.fixture(autouse=True, scope="module")
def drop_programs():
    """Let go of what these tests have compiled."""
    yield
    jax.clear_caches()


def setting(path_nm=0.0, amplitude=0.0, unknown=None):
    """Return a sky without a planet, and a telescope whose stop has three holes.

    Args:
        path_nm: Error of the path at each point of the pupil, which the model knows.
        amplitude: That of the logarithm of the amplitude.
        unknown: Power of errors that nobody knows, over a contrast of 3e-5, or None.
    """
    pupil = PixelGrid.pupil(N)
    x, y = (np.asarray(axis) for axis in pupil.coordinates())
    places = (0.25, 0.1), (-0.2, 0.2), (0, -0.27)
    optics = optic_with(sum(round_hole(x, y, *at) for at in places))
    field = round_stop(0.47) * np.exp(amplitude + 2j * np.pi * path_nm / NM)
    field = Field(jnp.asarray(field), pupil, PlaneKind.PUPIL)
    optics = eqx.tree_at(lambda o: o.entrance, optics, field)
    if unknown is not None:
        white = WavefrontError(80.0 * unknown, 2.9e-4 * unknown, jnp.inf)
        unknown = {"stays": white}
    sky, observatory = hole(unknown=unknown, star=2e6, planet=0.0, n=SIZE)
    camera = replace(observatory.instruments["band"], optics=optics)
    still = replace(observatory.telescope, drift=None)
    return sky, replace(observatory, instruments={"band": camera}, telescope=still)


def light_and_likeness(sky, observatory, place_arcsec):
    """Return the law near a place, its starlight, and what the picture says there."""
    near = law_near(sky, observatory, ONE, place_arcsec, reach_lod=1.6)
    joint = law(sky, observatory, ONE, image=Leftover(NAMES, Speckles(0.1)))
    table = np.asarray(joint.leftover[0].grains[0].alike)
    rows, columns = (np.asarray(part) for part in near.pixels[0])
    steps = rows[:, None] - rows, columns[:, None] - columns
    return near, np.asarray(near.starlight()), table[tuple(SIZE - 1 + s for s in steps)]


def points(observatory, sky, places):
    """Return the record of a point of one electron at some places, as columns."""
    ready = prepare(sky, observatory, ONE[0])
    even = jnp.ones(len(ready.instrument.rule.nodes_nm))
    images, _ = place_responses(ready, jnp.asarray(places), even)
    images = np.moveaxis(np.asarray(images.data), 0, -1)
    return images / images.sum(axis=(0, 1))


@pytest.mark.slow(reason="laws near a planet for 60 stars through a live optic")
def test_speckles_of_a_white_error_go_together_as_the_picture_says():
    """The law of the few pixels around a planet has the likeness of the picture.

    That law follows the field from each point of the pupil. Where the model has no
    starlight, the light of an error that is white on the pupil has the picture for its
    likeness, pixel by pixel. Beside a star with light of its own the signs of its
    speckles decide, and the picture is what is left in the mean over 60 stars: each
    pair of pixels within its chance. Fails if the picture is turned, mirrored, or taken
    without the second sum over a pixel.
    """
    place = 0.0, 4.0 * LOD
    _, light, picture = light_and_likeness(*setting(unknown=1.0), place)
    sizes = np.sqrt(light.diagonal())
    off = light / np.outer(sizes, sizes) - picture
    print("largest difference in the dark", np.abs(off).max())
    assert np.abs(off).max() < 0.03

    seen = []
    for seed in range(60):
        rng = np.random.default_rng(seed)
        path_nm, amplitude = rng.normal(size=(2, N, N)) * [[[60.0]], [[0.114]]]
        star = light_and_likeness(*setting(path_nm, amplitude, 1e-4), place)
        seen.append(star[1])
    mean, spread = np.mean(seen, axis=0), np.std(seen, axis=0) / len(seen) ** 0.5
    sizes = np.sqrt(mean.diagonal())
    off = mean - np.outer(sizes, sizes) * picture
    pairs = np.triu_indices(len(off), 1)
    far = np.sqrt(np.mean((off[pairs] / spread[pairs]) ** 2))
    print("beside starlight, rms over the chance of each pair", far)
    assert far < 1.5


def bright_star():
    """Return the sky and a telescope whose star has a speckled halo in every pixel."""
    rng, f = np.random.default_rng(0), np.fft.fftfreq(N)
    fall = np.exp(-(np.hypot(f[:, None], f) ** 2) / 0.25**2)
    path = np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * fall).real
    return setting(path * 60.0 / path.std())


TRUTH = np.array([0.05, 0.1, 3e-8, 0.01])
START = np.array([0.03, 0.03, 1e-8, 0.02])


def parts_of(numbers, alike="picture"):
    """Return speckles of two distances, an even floor and errors of single pixels."""
    near, far, floor, own = numbers
    share = Share([0.2, 0.5], [near, far])
    return Speckles(share, alike), EvenLight(floor, alike), PixelErrors(own, own)


def numbers_of(parts):
    """Undo :func:`parts_of`."""
    speckles, even, own = parts
    return np.array([*speckles.share.values, even.floor, own.gain])


def averaged(table):
    """Return the same likeness with the mean over all directions at each distance."""
    size = len(table) // 2
    ring = np.hypot(*np.mgrid[-size : size + 1, -size : size + 1])
    low = np.floor(ring).astype(int)
    up = ring - low
    sums = [
        np.bincount(low.ravel(), (x * (1 - up)).ravel(), low.max() + 2)
        + np.bincount(low.ravel() + 1, (x * up).ravel(), low.max() + 2)
        for x in (table, np.ones_like(table))
    ]
    mean = sums[0] / np.maximum(sums[1], 1e-9)
    return Grain(np.interp(ring, np.arange(len(mean)), mean))


def empty_places():
    """Return places 1.8 lambda/D apart, away from the mask and from the edge."""
    steps = np.arange(-8, 9, 4) * 0.45 * LOD
    places = np.array([(a, b) for a in steps for b in steps])
    return places[np.hypot(*places.T) > 1.7 * LOD]


@eqx.filter_jit
def ask(joint, data, images):
    """Return the flux of points at some places, its quoted error and its weights."""
    scored = joint.pixels.given(data, joint.pixels.status)
    back = scored.solve(images[None])
    known = jnp.sum(back * images, axis=(0, 1, 2))
    flux = jnp.einsum("eyx,eyxp->p", data - joint.pixels.center, back) / known
    return flux, known**-0.5, back[0] / known


def with_numbers(joint, told):
    """Return a law with a leftover that was learned from its frames."""
    light = replace(joint.leftover[0], leftover=told)
    pixels = replace(joint.pixels, image=light.patterns())
    return replace(joint, pixels=pixels, leftover=(light,))


@pytest.mark.slow(reason="learning from 40 frames, with two likenesses each")
def test_the_error_of_a_planet_holds_behind_a_stop_with_holes():
    """Numbers and errors come back from frames drawn with known numbers.

    Each of 40 frames teaches its own numbers and is asked at 24 empty places. The flux
    there has to scatter as it is quoted. With the likeness averaged over all directions
    the same frames have to fail, by what the covariance of the light says of the
    weights that this law gives the pixels: it does not know the side lights. The chance
    of each ratio is that of the frames, whose places are not independent.
    """
    sky, observatory = bright_star()

    def of(parts):
        return law(sky, observatory, ONE, image=Leftover(NAMES, parts))

    truth = of(parts_of(TRUTH))
    ring = averaged(np.asarray(truth.leftover[0].grains[0].alike))
    images = jnp.asarray(points(observatory, sky, empty_places()))
    unit = jnp.eye(SIZE**2).reshape(-1, 1, SIZE, SIZE, 1)
    covary = lambda one: truth.pixels.covary_image(one).ravel()  # noqa: E731
    real = jax.lax.map(covary, unit, batch_size=25)
    real = np.asarray(real + jnp.diag(truth.pixels.noise.variance.ravel()))
    drawn = [truth.sample(key)[0] for key in jax.random.split(jax.random.key(0), 40)]
    ratios = {}
    for name, alike in (("picture", "picture"), ("averaged", ring)):
        start, pulls, foretold, off = of(parts_of(START, alike)), [], [], []
        for frames in drawn:
            told, errors = learn_leftover(start, frames)
            joint = with_numbers(start, told)
            flux, error, weights = ask(joint, frames[0].data[None], images)
            weights = np.asarray(weights).reshape(SIZE**2, -1)
            pulls.append(np.asarray(flux / error))
            spread = np.einsum("pi,pq,qi->i", weights, real, weights)
            foretold.append(spread / np.asarray(error) ** 2)
            known = np.concatenate(errors)
            off.append(np.log(numbers_of(told.parts) / TRUTH) / known)
        each = np.mean(np.square(pulls), axis=1)
        ratio = each.mean() ** 0.5
        chance = each.std(ddof=1) / len(each) ** 0.5 / 2 / ratio
        ratios[name] = ratio, chance, np.mean(foretold) ** 0.5
        print(name, ratios[name], "numbers", np.mean(off, axis=0), np.std(off, axis=0))
        if name == "picture":
            assert np.all(np.sqrt(np.mean(np.square(off), axis=0)) < 1.5)
    ratio, chance, _ = ratios["picture"]
    assert abs(ratio - 1) < 2.5 * chance
    ratio, chance, foretold = ratios["averaged"]
    assert abs(ratio - foretold) < 2.5 * chance
    assert abs(ratio - 1) > 2.5 * chance


@pytest.mark.slow(reason="learning from ten frames, with and without a planet")
def test_a_bright_planet_that_is_left_out_moves_no_error():
    """A planet of 30 errors, whose place is left out, leaves the others as they were.

    Fails if its light is in the numbers: they would call it a speckle, and all errors
    would grow.
    """
    sky, observatory = bright_star()
    start, truth = (
        law(sky, observatory, ONE, image=Leftover(NAMES, parts_of(numbers)))
        for numbers in (START, TRUTH)
    )
    places, at = empty_places(), 3
    images = jnp.asarray(points(observatory, sky, places))
    # At roll zero the first axis of the detector points west.
    hidden = [(-places[at, 0], places[at, 1], 1.5 * LOD)]
    changes = []
    for key in jax.random.split(jax.random.key(1), 10):
        (frame,), _ = truth.sample(key)
        _, error, _ = ask(truth, frame.data[None], images)
        planet = 30.0 * error[at] * images[..., at]
        errors = []
        for data, without in ((frame.data, ()), (frame.data + planet, hidden)):
            told, _ = learn_leftover(start, [replace(frame, data=data)], without)
            errors.append(ask(with_numbers(start, told), data[None], images)[1])
        changes.append(np.delete(np.asarray(errors[1] / errors[0]) - 1, at))
    size = np.abs(changes)
    print("change of the errors: median", np.median(size), "largest", size.max())
    assert np.median(size) < 0.03 and size.max() < 0.1
