"""One frame at a time: the frames of `simulate`, and the field of the star."""

from dataclasses import replace

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.files import difference, load, save
from hwoutils.testbudget.compiles import cache_hit_count, compile_count
from optixstuff.grids import PixelGrid
from optixstuff.light import Pose, Wavefront
from optixstuff.star_field import StarField
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import ModeBasis
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath
from priorities import Gaussian, Process

from coronagraphoto.exposure import prepare
from coronagraphoto.frames import simulate
from coronagraphoto.night import read_keys, star_field, take
from coronagraphoto.observation import collect, expected, positive_light
from coronagraphoto.observatory import Observatory
from tests.test_visit import BAND, FOUR, SKY, telescope, visit

pytestmark = pytest.mark.float64_only(reason="frames are compared bit for bit")


@vv.case("night", "code-verification")
@pytest.mark.medium(reason="four exposures, once together and once one by one")
def test_frames_taken_one_by_one_are_those_of_simulate():
    """Fails if a night that a loop commands cannot be drawn from its exposures.

    The second exposure follows a slew. Up to it the frames agree bit for bit, and from
    it on to rounding, with and without the keys of the reads formed ahead. Fails also
    if an exposure in no window at all is a frame of NaN.
    """
    observatory = telescope()
    drift = observatory.telescope.drift
    key = jax.random.key(3)
    with pytest.raises(ValueError, match="windows"):
        simulate(SKY, observatory, FOUR, key, windows=0)
    whole = simulate(SKY, observatory, FOUR, key, windows=2)
    keys = read_keys(key, [e.identity for e in FOUR])
    left, stop_s = None, 0.0
    for i, (exposure, frame) in enumerate(zip(FOUR, whole, strict=True)):
        if left is not None:
            left = drift.coast(left, exposure.start_s - stop_s)[1]
        alone, after = take(SKY, observatory, exposure, key, slewed_nm=left, windows=2)
        ahead, _ = take(
            SKY,
            observatory,
            exposure,
            key,
            read_key=keys[i],
            slewed_nm=left,
            windows=2,
        )
        np.testing.assert_array_equal(ahead.data, alone.data)
        np.testing.assert_array_equal(alone.status, frame.status)
        if i == 0:
            np.testing.assert_array_equal(alone.data, frame.data)
        else:
            np.testing.assert_allclose(alone.data, frame.data, rtol=1e-12)
        left, stop_s = after, prepare(SKY, observatory, exposure).stop_s


@pytest.mark.medium(reason="one exposure behind a slew, drawn and expected")
def test_a_slew_that_moves_a_piece_reaches_the_frame():
    """Fails if a frame loses a slew of a drift of pieces, or refuses it.

    The slew moves the slow piece by so much that the mode moves by 18 nm. The drift
    itself stands still, so the frame is the one that the camera expects.
    """
    pieces = Process(("astigmatism",), [1e-3], tau_s=[6e2, 3.6e4], mix=[[1.0, 2.0]])
    observatory = telescope()
    observatory = replace(
        observatory,
        telescope=replace(observatory.telescope, drift=pieces),
        settings={},
    )
    slewed = visit("slewed", 0.0, 70, slew_kick_nm=Gaussian(("piece:1",), [2e4], [[0]]))
    (frame,) = simulate(SKY, observatory, [slewed], jax.random.key(0), windows=2)
    image, _ = expected(SKY, observatory, slewed)
    calm, _ = expected(SKY, observatory, replace(slewed, slew_kick_nm=None))
    light = float(image.data.sum())
    assert light - float(calm.data.sum()) > 20 * light**0.5
    assert abs(float(frame.data.sum()) - light) < 5 * light**0.5


def test_more_frames_need_no_new_program():
    """Fails if a study of many draws compiles the camera or the drift at every call.

    Each program stays in memory: with one for the drift of every exposure a study of a
    hundred visits held a gigabyte.
    """
    observatory = telescope()

    def draw(seed):
        key = jax.random.key(seed)
        simulate(SKY, observatory, FOUR[:2], key, windows=2)
        take(SKY, observatory, FOUR[1], key, windows=2)
        return compile_count() + cache_hit_count()

    assert 0 < draw(0) == draw(1)


def test_what_a_frame_alone_refuses():
    """Fails if two frames of a night can be given one noise."""
    observatory, key = telescope(), jax.random.key(3)
    with pytest.raises(ValueError, match="repeat"):
        read_keys(key, ["one", "two", "one"])

    @jax.jit
    def at(start_s):
        return take(SKY, observatory, visit("now", start_s, 70), key)[0].data

    with pytest.raises(ValueError, match="Give a read_key"):
        at(100.0)


@vv.case("night", "code-verification")
@pytest.mark.medium(reason="a live optic of two Lyot planes, four places in a pixel")
@pytest.mark.parametrize("basis", [None, ((0.0, -0.045), (0.05, 0.02))])
def test_the_square_of_the_stars_field_is_its_charge(basis, tmp_path):
    """Fails if the field that a loop believes in is not the light of the camera.

    On pixels that are square, and on some turned by a right angle with a shear, where
    the places in a pixel need the whole basis. The detector has been moved, and the
    exposure holds a command. Its mode that the field names counts once, as a part of
    the total, and the other one stays.
    """
    pupil = PixelGrid.pupil(24)
    x, y = pupil.coordinates()
    inside = jax.nn.sigmoid(96 * (0.47 - jnp.hypot(x, y)))
    entrance = Field(inside, pupil, PlaneKind.PUPIL)
    maps = jnp.stack([4 * x, 8 * x * y])
    modes = ModeBasis(maps, jnp.zeros(2), names=("tip", "astigmatism"))
    clock_rad = 0.0 if basis is None else np.pi / 2
    optic = LiveOptics(entrance, OpticalPath(()), BAND, 6.5, modes, clock_rad)
    toy = telescope(modes=("tip",), n=7)
    chip = replace(toy.detectors["array"], basis_arcsec=basis)
    pose = Pose([0.03, -0.01])
    instrument = replace(toy.instruments["band"], optics=optic, pose=pose)
    observatory = Observatory(toy.telescope, {"array": chip}, {"band": instrument})
    held = Wavefront(("astigmatism", "tip"), [60.0, 40.0])
    ready = prepare(
        {"a": SKY["reference"]}, observatory, visit("one", 0.0, 70, command=held)
    )

    field = star_field(ready, ("tip",))(jnp.array([45.0]))
    charge = collect(ready, Wavefront(("tip",), [5.0])).charge.data[0]

    light = ready.plan.live_time_s * jnp.sum(abs(field) ** 2, axis=0)
    np.testing.assert_allclose(light, charge, rtol=0, atol=2e-3 * charge.max())
    star = StarField.linearize(star_field(ready, ("tip",)), ("tip",), [45.0])
    save(tmp_path / "star.fit", star)
    assert difference(star, load(tmp_path / "star.fit")) is None


def test_a_star_that_is_one_line_has_no_field():
    """Fails if a root of negative light gives NaN, or a faint node stops a star.

    A filter that has moved can leave a node with a little less than no light. It counts
    as dark, and the root keeps a finite slope.
    """
    light = jnp.array([5.0, -1e-3, 3.0])
    np.testing.assert_allclose(positive_light(light), [5.0, 0.0, 3.0], atol=1e-11)
    slope = jax.grad(lambda x: jnp.sum(jnp.sqrt(positive_light(x))))(light)
    assert np.all(np.isfinite(slope))
    with pytest.raises(RuntimeError, match="its field has no root"):
        positive_light(jnp.array([1.4, -0.3, 0.2]))
