"""Leftover light behind a stop with three holes, whose point source has side lights.

A speckle passes the same stop as a planet, so it has the same side lights at the same
angles, with the signs of the star's own field. These tests ask whether the errors that
a law quotes for a planet hold there.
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
from physicaloptix.path import OpticalPath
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


def setting(path_nm=0.0, unknown=None, mask=True, size=None):
    """Return a sky without a planet, and a telescope whose stop has three holes.

    Args:
        path_nm: Error of the path at each point of the pupil, which the model knows.
        unknown: Power of errors that nobody knows, over a contrast of 3e-5, or None.
        mask: Whether a vortex stands in front of the stop.
        size: Pixels of the frame along each axis, or None for those of all tests.
    """
    pupil = PixelGrid.pupil(N)
    x, y = (np.asarray(axis) for axis in pupil.coordinates())
    places = (0.25, 0.1), (-0.2, 0.2), (0, -0.27)
    # An edge that lets a part of the light through is another stop for errors than for
    # a planet, so this one has none.
    optics = optic_with(1.0 * (sum(round_hole(x, y, *at) for at in places) > 0.5))
    if not mask:
        stop = OpticalPath(optics.path.stages[1:])
        optics = eqx.tree_at(lambda o: o.path, optics, stop)
    field = round_stop(0.47) * np.exp(2j * np.pi * path_nm / NM)
    field = Field(jnp.asarray(field), pupil, PlaneKind.PUPIL)
    optics = eqx.tree_at(lambda o: o.entrance, optics, field)
    if unknown is not None:
        white = WavefrontError(80.0 * unknown, 2.9e-4 * unknown, jnp.inf)
        unknown = {"stays": white}
    sky, observatory = hole(unknown=unknown, star=2e6, planet=0.0, n=size or SIZE)
    camera = replace(observatory.instruments["band"], optics=optics)
    still = replace(observatory.telescope, drift=None)
    return sky, replace(observatory, instruments={"band": camera}, telescope=still)


def light_and_likeness(sky, observatory, place_arcsec):
    """Return starlight near a place, and what its field and the picture say there."""
    near = law_near(sky, observatory, ONE, place_arcsec, reach_lod=1.6)
    joint = law(sky, observatory, ONE, image=Leftover(NAMES, Speckles(0.1)))
    field, table = (np.asarray(grain.alike) for grain in joint.leftover[0].grains)
    rows, columns = (np.asarray(part) for part in near.pixels[0])
    steps = rows[:, None] - rows, columns[:, None] - columns
    table = table[tuple(SIZE - 1 + s for s in steps)]
    at = rows * SIZE + columns
    return np.asarray(near.starlight()), field[np.ix_(at, at)], table


def points(observatory, sky, places):
    """Return the record of a point of one electron at some places, as columns."""
    ready = prepare(sky, observatory, ONE[0])
    even = jnp.ones(len(ready.instrument.rule.nodes_nm))
    images, _ = place_responses(ready, jnp.asarray(places), even)
    images = np.moveaxis(np.asarray(images.data), 0, -1)
    return images / images.sum(axis=(0, 1))


@pytest.mark.medium(reason="two laws through a live optic")
def test_speckles_of_a_white_error_go_together_as_the_picture_says():
    """The law of the few pixels around a planet has the likeness of the picture.

    That law follows the field from each point of the pupil. The light of errors that
    are white on the pupil, and much brighter than the star around them, has the picture
    for its likeness, pixel by pixel. Averaged over all directions the picture is off by
    0.23. Fails if the picture is turned, if the frame cuts off its side lights, or if
    it lacks the second sum over a pixel.
    """
    light, _, picture = light_and_likeness(
        *setting(unknown=1e8, mask=False), (0.0, 4.0 * LOD)
    )
    sizes = np.sqrt(light.diagonal())
    off = light / np.outer(sizes, sizes) - picture
    print("largest difference", np.abs(off).max(), "rms", np.sqrt(np.mean(off**2)))
    assert np.abs(off).max() < 0.03


@pytest.mark.medium(reason="two laws through a live optic")
def test_speckles_beside_a_star_have_the_signs_of_its_field():
    """The law near a planet has the likeness of the field, for one given star.

    Errors that nobody knows are weak here, so all of their light is beside that of the
    star. Fails if the field of the star is turned, or that of another place or
    wavelength, or if its conjugate is on the wrong side. The picture is the mean over
    all fields of a star, and is off by five times as much.
    """
    path_nm = 60.0 * np.random.default_rng(0).normal(size=(N, N))
    star = setting(path_nm, unknown=1e-4, mask=False)
    light, field, picture = light_and_likeness(*star, (0.0, 4.0 * LOD))
    sizes = np.sqrt(np.outer(light.diagonal(), light.diagonal())) / light.max()
    off = [np.abs(sizes * x - light / light.max()).max() for x in (field, picture)]
    print("largest difference over the largest entry", off)
    assert off[0] < 0.03 and off[1] > 0.1


@pytest.mark.medium(reason="three laws through a live optic")
def test_a_frame_beyond_the_image_of_a_point_asks_for_the_picture():
    """A sampled pupil repeats its images, so far from a point it shows a copy.

    This frame shows the star, but not all of the image of a point halfway to a corner.
    The optics mark the pixels that lack, and refuse to give a field there. Fails if the
    refusal does not say what to do, or if marked light is in the picture.
    """
    wide, near = setting(mask=False, size=41), setting(mask=False)
    with pytest.raises(ValueError, match="take Speckles"):
        law(*wide, ONE, image=Leftover(NAMES, Speckles(0.1)))
    image = Leftover(NAMES, Speckles(0.1, "picture"))
    wide, near = (
        np.asarray(law(*each, ONE, image=image).leftover[0].grains[0].alike)
        for each in (wide, near)
    )
    off = np.abs(wide[30:51, 30:51] - near[14:35, 14:35]).max()
    far = np.abs(wide[:, :12]).max()
    print("near steps, largest difference", off, "| steps beyond the image", far)
    assert off < 0.01 and far < 0.01


def bright_star():
    """Return the sky and a telescope whose star has a speckled halo in every pixel."""
    rng, f = np.random.default_rng(0), np.fft.fftfreq(N)
    fall = np.exp(-(np.hypot(f[:, None], f) ** 2) / 0.25**2)
    path = np.fft.ifft2(np.fft.fft2(rng.normal(size=(N, N))) * fall).real
    return setting(path * 60.0 / path.std())


TRUTH = np.array([0.05, 0.1, 3e-8, 0.01])
START = np.array([0.03, 0.03, 1e-8, 0.02])


def parts_of(numbers, alike=None):
    """Return speckles of two distances, an even floor and errors of single pixels.

    They go together as the optics have it, or all by one grain.
    """
    near, far, floor, own = numbers
    speckles = Speckles(Share([0.2, 0.5], [near, far]), alike or "optics")
    return speckles, EvenLight(floor, alike or "picture"), PixelErrors(own, own)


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
    there has to scatter as it is quoted. With the picture averaged over all directions
    the same frames have to fail, by what the covariance of the light says of the
    weights that this law gives the pixels: it does not know the side lights, nor the
    signs of the field of the star. The chance
    of each ratio is that of the frames, whose places are not independent.
    """
    sky, observatory = bright_star()

    def of(parts):
        return law(sky, observatory, ONE, image=Leftover(NAMES, parts))

    truth = of(parts_of(TRUTH))
    ring = averaged(np.asarray(truth.leftover[0].grains[1].alike))
    images = jnp.asarray(points(observatory, sky, empty_places()))
    unit = jnp.eye(SIZE**2).reshape(-1, 1, SIZE, SIZE, 1)
    covary = lambda one: truth.pixels.covary_image(one).ravel()  # noqa: E731
    real = jax.lax.map(covary, unit, batch_size=25)
    real = np.asarray(real + jnp.diag(truth.pixels.noise.variance.ravel()))
    drawn = [truth.sample(key)[0] for key in jax.random.split(jax.random.key(0), 40)]
    ratios = {}
    for name, alike in (("optics", None), ("averaged", ring)):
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
        if name == "optics":
            assert np.all(np.sqrt(np.mean(np.square(off), axis=0)) < 1.5)
    ratio, chance, _ = ratios["optics"]
    assert abs(ratio - 1) < 2.5 * chance
    ratio, chance, foretold = ratios["averaged"]
    assert abs(ratio - foretold) < 2.5 * chance
    assert abs(ratio - 1) > 2.5 * chance


@pytest.mark.slow(reason="learning from ten frames, with and without a planet")
def test_a_bright_planet_that_is_left_out_moves_no_error():
    """A planet of 30 errors, whose place is left out, leaves the others as they were.

    Fails if its light is in the numbers: they would call it a speckle, and all errors
    would grow. With only the pixels near it left out they grow by a half, since this
    stop gives the planet side lights elsewhere.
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
