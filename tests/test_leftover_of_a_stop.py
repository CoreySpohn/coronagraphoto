"""Leftover light behind a stop with three holes, whose point source has side lights.

A speckle passes the same stop as a planet, so it has the same side lights at the same
angles. These tests ask whether the errors that a law quotes for a planet hold there, on
frames that are drawn from the law.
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

from coronagraphoto import learn_hyperparameters
from coronagraphoto.exposure import prepare
from coronagraphoto.leftover import (
    EvenLight,
    Leftover,
    PixelErrors,
    Share,
    Speckles,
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


def learned(joint, frames, without=()):
    """Return the leftover that was learned, and the errors of the numbers by part."""
    found = learn_hyperparameters(joint, frames, without)
    assert found.wavefront_error is None
    return found.leftover, tuple(found.errors.values())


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


def points(observatory, sky, places):
    """Return the record of a point of one electron at some places, as columns."""
    ready = prepare(sky, observatory, ONE[0])
    even = jnp.ones(len(ready.instrument.rule.nodes_nm))
    images, _ = place_responses(ready, jnp.asarray(places), even)
    images = np.moveaxis(np.asarray(images.data), 0, -1)
    return images / images.sum(axis=(0, 1))


@pytest.mark.medium(reason="two laws through a live optic")
def test_speckles_of_a_white_error_go_together_as_the_picture_says():
    """The law of the few pixels around a planet has the correlation of the picture.

    That law follows the field from each point of the pupil. The light of errors that
    are white on the pupil, and much brighter than the star around them, goes together
    as the picture, pixel by pixel. Averaged over all directions the picture is off by
    0.23. Fails if the picture is turned, if the frame cuts off its side lights, or if
    it lacks the second sum over a pixel.
    """
    sky, observatory = setting(unknown=1e8, mask=False)
    near = law_near(sky, observatory, ONE, (0.0, 4.0 * LOD), reach_lod=1.6)
    joint = law(sky, observatory, ONE, image=Leftover(NAMES, Speckles(0.1)))
    rows, columns = (np.asarray(part) for part in near.pixels[0])
    steps = rows[:, None] - rows, columns[:, None] - columns
    table = np.asarray(joint.leftover[0].grains[0].correlation)
    picture = table[tuple(SIZE - 1 + s for s in steps)]
    light = np.asarray(near.starlight())
    sizes = np.sqrt(light.diagonal())
    off = light / np.outer(sizes, sizes) - picture
    print("largest difference", np.abs(off).max(), "rms", np.sqrt(np.mean(off**2)))
    assert np.abs(off).max() < 0.03


@pytest.mark.medium(reason="two laws through a live optic")
def test_the_picture_of_a_point_ends_where_the_optics_know_no_more():
    """A sampled pupil repeats its images, so far from a point it shows a copy.

    This frame does not show all of the image of a point halfway to a corner. The optics
    mark the pixels that lack. Fails if marked light is in the picture.
    """
    image = Leftover(NAMES, Speckles(0.1))
    wide, near = (
        np.asarray(law(*each, ONE, image=image).leftover[0].grains[0].correlation)
        for each in (setting(mask=False, size=41), setting(mask=False))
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


def parts_of(numbers, grain="picture"):
    """Return speckles of two distances, an even floor and errors of single pixels.

    They go together as the optics have it, or all by one grain.
    """
    near, far, floor, own = numbers
    speckles = Speckles(Share([0.2, 0.5], [near, far]), grain)
    return speckles, EvenLight(floor, grain), PixelErrors(own, own)


def numbers_of(parts):
    """Undo :func:`parts_of`."""
    speckles, even, own = parts
    return np.array([*speckles.relative_rms.values, even.floor, own.gain])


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
    return Grain(correlation=np.interp(ring, np.arange(len(mean)), mean))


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
    weights that this law gives the pixels: it does not know the side lights. The chance
    of each ratio is that of the frames, whose places are not independent. The numbers
    have to scatter by their errors, and neither by more nor by less.
    """
    sky, observatory = bright_star()

    def of(parts):
        return law(sky, observatory, ONE, image=Leftover(NAMES, parts))

    truth = of(parts_of(TRUTH))
    ring = averaged(np.asarray(truth.leftover[0].grains[0].correlation))
    images = jnp.asarray(points(observatory, sky, empty_places()))
    unit = jnp.eye(SIZE**2).reshape(-1, 1, SIZE, SIZE, 1)
    covary = lambda one: truth.pixels.covary_image(one).ravel()  # noqa: E731
    real = jax.lax.map(covary, unit, batch_size=25)
    real = np.asarray(real + jnp.diag(truth.pixels.noise.variance.ravel()))
    drawn = [truth.sample(key)[0] for key in jax.random.split(jax.random.key(0), 40)]
    ratios = {}
    for name, grain in (("picture", "picture"), ("averaged", ring)):
        start, pulls, foretold, off = of(parts_of(START, grain)), [], [], []
        for frames in drawn:
            told, errors = learned(start, frames)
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
            size = np.sqrt(np.mean(np.square(off), axis=0))
            assert np.all((0.6 < size) & (size < 1.4)), size
    ratio, chance, _ = ratios["picture"]
    assert abs(ratio - 1) < 2.5 * chance
    ratio, chance, foretold = ratios["averaged"]
    assert abs(ratio - foretold) < 2.5 * chance
    assert abs(ratio - 1) > 2.5 * chance


@pytest.mark.slow(reason="learning from ten frames, for each of five questions")
def test_a_planet_makes_errors_larger_unless_its_place_is_left_out():
    """A planet of 30 errors moves no error where its place is left out, and all else.

    Without a name its light is taken for a speckle, and all errors are more than half
    as large again. With a place that is off by half a lambda/D they are too large by
    less than that, and 10 errors at that place cost less than a tenth. Fails if
    learning does not hear the planet at all, or if its light is in the numbers though
    its place is named: with only the pixels near it left out the errors grow by a half,
    since this stop gives it side lights elsewhere. Each frame is compared with itself
    without the planet, and with the same place left out.
    """
    sky, observatory = bright_star()
    start, truth = (
        law(sky, observatory, ONE, image=Leftover(NAMES, parts_of(numbers)))
        for numbers in (START, TRUTH)
    )
    places, at = empty_places(), 3
    images = jnp.asarray(points(observatory, sky, places))
    # At roll zero the first axis of the detector points west.
    east, north = -places[at, 0], places[at, 1]
    exact = [(east, north, 1.5 * LOD)]
    near = [(east + 0.3 * LOD, north + 0.4 * LOD, 1.5 * LOD)]
    asked = {
        "exact": (30.0, exact),
        "no name": (30.0, ()),
        "off": (30.0, near),
        "off, faint": (10.0, near),
    }
    changes = {name: [] for name in asked}
    for key in jax.random.split(jax.random.key(1), 10):
        (frame,), _ = truth.sample(key)
        _, error, _ = ask(truth, frame.data[None], images)

        def errors(size, without, frame=frame, error=error):
            data = frame.data + size * error[at] * images[..., at]
            told, _ = learned(start, [replace(frame, data=data)], without)
            return np.asarray(ask(with_numbers(start, told), data[None], images)[1])

        for name, (size, without) in asked.items():
            change = errors(size, without) / errors(0.0, without) - 1
            changes[name].append(change)
    others = np.arange(len(places)) != at
    found = {}
    for name, each in changes.items():
        each = np.array(each)
        found[name] = each[:, at].mean(), each[:, others].mean(), np.abs(each).max()
        print(name, "its own error, those of others, the largest", found[name])
    assert found["exact"][2] < 0.02
    assert min(found["no name"][:2]) > 0.5
    assert 0.02 < found["off"][1] < 0.4
    assert found["off, faint"][1] < 0.1
