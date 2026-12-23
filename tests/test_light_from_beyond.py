"""Dust from beyond the points of the optics: what of it reaches a pixel, or is marked.

The optics take light point by point from a square of sky around the detector. The rest
of the sky shines into the same pixels through the wings of the images, and here every
pixel is compared with the whole sky.
"""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad
from hwoutils.status import SOURCE_LEFT_OUT
from optixstuff import Band
from optixstuff.grids import Frame, PixelGrid
from optixstuff.toy_optics import ToyCoronagraph
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import MultiScaleVortex, SampledOptic
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from skyscapes.disk import AbstractDisk, AYOExozodi
from yippy import open_yip
from yippy.table import TableOptics
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

from coronagraphoto.observation import FAR_ERROR, expected
from tests.test_observation import camera, system, visit

pytestmark = pytest.mark.float64_only(reason="small shares of the light of a sky")
BAND = Band(3300.0, 3310.0)
D = 6.5
LOD = np.degrees(BAND.high_nm * 1e-9 / D) * 3600
PIXEL_LOD = 0.4


class Dust(AbstractDisk):
    """Dust that falls as a power of the distance, seen at an inclination.

    A belt, if there is one, is a ring with a Gaussian profile, in lambda/D.
    """

    flux_scale: jax.Array
    power: float
    inclination_deg: float = 0.0
    belt: tuple | None = None

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        up = north_arcsec / np.cos(np.radians(self.inclination_deg))
        square = (east_arcsec**2 + up**2) / LOD**2
        value = 50 * (1 + square) ** (-self.power / 2)
        if self.belt is not None:
            radius, width, height = self.belt
            distance = jnp.sqrt(square + 1e-12) - radius
            value = value + 50 * height * jnp.exp(-(distance**2) / 2 / width**2)
        value = value / arcsec2rad**2
        return jnp.ones(jnp.shape(wavelength_nm) + (1,) * jnp.ndim(east_arcsec)) * value


EVEN = Dust(1.0, 0.0)
SMOOTH = {
    "1/r": Dust(1.0, 1.0),
    "inclined": Dust(1.0, 2.34, 60.0),
    "zodis": AYOExozodi(3.0, inner_radius_AU=0.1),
}


def toy(period_lod=8.0, stop=0.6, order=110):
    """A coronagraph with a closed form, whose order says how far it draws."""
    return ToyCoronagraph(BAND, D, period_lod * LOD, stop=stop, order=order)


def dust_on(optics, disk, width_lod=None, rim_lod=None, reach_lod=None):
    """Return the charge of dust and of an even sky a tenth as bright, and the marks.

    The detector is ``width_lod`` wide around the axis. Or it is a window in the corner
    of an array that ends at ``rim_lod``, and a strip from its middle to the rim.
    """
    scene = eqx.tree_at(lambda s: s.disk, system(dust=True), disk)
    side = round((width_lod or 2 * rim_lod) / PIXEL_LOD)
    windows = [None]
    if rim_lod is not None:
        windows = [((side - 7, side - 7), (7, 7)), ((side // 2,) * 2, (2, side // 2))]
    parts = []
    for window in windows:
        area = optics.open_area_m2() or 25.4
        obs = camera(optics, (side, side), PIXEL_LOD * LOD, area)
        if window is not None:
            chip = obs.detectors["array"].hardware
            chip = IntegratingDetector(chip, origin_yx=window[0], shape=window[1])
            obs = eqx.tree_at(lambda o: o.detectors["array"], obs, chip)
        if reach_lod is not None:
            band = replace(obs.instruments["band"], sky_reach_arcsec=reach_lod * LOD)
            obs = replace(obs, instruments={"band": band})
        light = expected({"a": scene}, obs, visit(20.0), nodes=1)[1].charge
        found = light.data[2], light.data[3], light.status[2]
        parts.append([np.asarray(one) for one in found])
    if len(parts) == 1:
        return parts[0]
    return [
        np.concatenate([np.ravel(a) for a in one]) for one in zip(*parts, strict=True)
    ]


def wrong_and_marked(got, true):
    """Return the error as a share of the light of a pixel, and where it is marked."""
    error = np.abs(got[0] / true[0] - 1)
    return error, (got[2] & SOURCE_LEFT_OUT) != 0


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="images from up to 25 thousand points, for five skies")
@pytest.mark.parametrize("width_lod", [3.2, 4.8, 6.4])
def test_a_small_detector_sees_the_whole_sky(width_lod):
    """Fails if a small detector loses the dust that lies far beyond it.

    Even dust has to be ten times an even sky a tenth as bright, which has a closed
    form. Other dust is compared with an image from points up to 22 lambda/D. A pixel
    is right to 1e-4 of its own light, and nothing is marked.
    """
    optics = toy(order=100)
    dust, sky, words = dust_on(optics, EVEN, width_lod)
    np.testing.assert_allclose(dust, 10 * sky, rtol=1e-12)
    np.testing.assert_array_equal(words, 0)
    for name in ("inclined", "zodis"):
        true = dust_on(optics, SMOOTH[name], width_lod, reach_lod=22.0)
        got = dust_on(optics, SMOOTH[name], width_lod)
        error, marked = wrong_and_marked(got, true)
        assert error.max() < 1e-4 and not marked.any(), name


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="points up to 26 lambda/D for two windows of a detector")
def test_the_rim_of_a_large_detector_sees_the_whole_sky():
    """Fails if pixels at the rim lose the dust just beyond it.

    A window in a corner of a detector of 20 lambda/D, and a strip from its middle to
    the rim: the sky beyond looks brighter from the rim.
    """
    optics = toy(order=112)
    true = dust_on(optics, SMOOTH["inclined"], rim_lod=10.0, reach_lod=26.0)
    got = dust_on(optics, SMOOTH["inclined"], rim_lod=10.0)
    error, marked = wrong_and_marked(got, true)
    assert error.max() < 5e-4 and not marked.any()


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="points up to 26 lambda/D")
def test_a_belt_beyond_the_points_is_marked_or_drawn():
    """Fails if a bright belt beyond a small detector is wrong in silence.

    Without a reach the light of the belt is wrong by more than ``FAR_ERROR`` of the
    light of the dust and every pixel says so. With one that holds the belt it is right,
    unmarked.
    """
    optics = toy(order=110)
    belt = Dust(1.0, 2.0, 0.0, (14.0, 1.0, 3.0))
    true = dust_on(optics, belt, 4.8, reach_lod=27.0)
    got = dust_on(optics, belt, 4.8)
    error, marked = wrong_and_marked(got, true)
    assert error.max() > FAR_ERROR and marked.all()
    error, marked = wrong_and_marked(dust_on(optics, belt, 4.8, reach_lod=18.0), true)
    assert error.max() < 1e-4 and not marked.any()


@vv.case("image-radiometry", "code-verification")
def test_optics_that_draw_no_farther_are_marked():
    """Fails if points that an optic cannot lay are missing in silence.

    The room of this optic ends 2.3 lambda/D from the axis, inside the detector. Even
    dust is right in every pixel, but one that looks past the end cannot know that.
    """
    _, _, words = dust_on(toy(order=28), SMOOTH["inclined"], 6.4)
    assert np.all(words & SOURCE_LEFT_OUT)
    _, _, words = dust_on(toy(order=28), EVEN, 6.4)
    assert np.all(words[[0, 0, -1, -1], [0, -1, 0, -1]] & SOURCE_LEFT_OUT)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="propagates every pixel of a detector backward, twice")
def test_a_live_optic_sees_the_whole_sky():
    """Fails if light from beyond the points of a live vortex is lost or drawn twice."""
    pupil = PixelGrid.pupil(96)
    r = np.hypot(*(np.asarray(axis) for axis in pupil.coordinates()))
    entrance = Field(jnp.asarray((r < 0.49) * 1.0), pupil, PlaneKind.PUPIL)
    stop = SampledOptic(jnp.asarray((r < 0.4) * 1.0), pupil, PlaneKind.PUPIL)
    mask = MultiScaleVortex.build(4, 96, q=8, window_size=4)
    path = OpticalPath((Stage("mask", mask), Stage("stop", stop)))
    optics = LiveOptics(entrance, path, BAND, D)
    dust, sky, words = dust_on(optics, EVEN, 3.2)
    np.testing.assert_allclose(dust, 10 * sky, rtol=1e-10)
    np.testing.assert_array_equal(words, 0)
    true = dust_on(optics, SMOOTH["inclined"], 3.2, reach_lod=20.0)
    got = dust_on(optics, SMOOTH["inclined"], 3.2)
    error, marked = wrong_and_marked(got, true)
    assert error.max() < 1e-3 and not marked.any()


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="writes a package and reads two detectors through it")
def test_a_table_sees_the_whole_sky_or_says_where_it_ends(tmp_path):
    """Fails if even dust is not the table's own even sky, or if its end is hidden.

    The package passes 0.3 of the light and has sources up to 16 lambda/D along x and
    y, as spots without wings. A detector of 3.2 lambda/D is well inside, and one of 20
    lambda/D is not.
    """
    frame = Frame(BAND.center_nm, D, "circumscribed")
    grid = PixelGrid.focal(160, 0.25, frame)
    x, y = grid.coordinates()
    places = np.array(
        [(i, j) for i in range(0, 17, 2) for j in range(0, 17, 2)], dtype=float
    )
    spots = [np.exp(-((x - i) ** 2 + (y - j) ** 2) / 0.98) for i, j in places]
    write_synthetic_yip(
        tmp_path / "package",
        grid=grid,
        offsets_xy_lod=places,
        psfs=np.array(spots) * 0.3 * 0.25**2 / (0.98 * np.pi),
        stellar=(np.array([0.0, 0.1]), np.full((2, 160, 160), 1e-12)),
        sky=np.full((160, 160), 0.3),
        headers=yip_header(
            grid,
            inscribed_diameter_m=D,
            obscured=0.0,
            low_nm=BAND.low_nm,
            high_nm=BAND.high_nm,
            n_wavelengths=2,
            n_pointings=1,
        ),
    )
    table = TableOptics(open_yip(str(tmp_path / "package")).prepare())
    dust, sky, words = dust_on(table, EVEN, 3.2)
    np.testing.assert_allclose(dust, 10 * sky, rtol=1e-12)
    np.testing.assert_array_equal(words, 0)
    _, _, words = dust_on(table, SMOOTH["inclined"], 20.0)
    ended = (words & SOURCE_LEFT_OUT) != 0
    middle = ended.shape[0] // 2
    assert ended[[0, 0, -1, -1], [0, -1, 0, -1]].all() and not ended[middle, middle]
