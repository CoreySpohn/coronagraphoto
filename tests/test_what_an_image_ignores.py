"""What an image must not depend on: how numbers are typed, and what is beside it."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hwoutils.constants import Rearth2m, c, d2s, h, k_B, pc2m
from optixstuff import Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import BlackbodyPhysicalModel
from skyscapes.scene import FlatStar, Star

from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Observatory
from tests import test_field as field
from tests.test_observation import RULE, Spot, camera, charges, system, visit

pytestmark = pytest.mark.float64_only(reason="light over six decades in one image")
WIDE = Band(3200.0, 3400.0)
LOD = np.degrees(3300e-9 / 6.5) * 3600
PIXEL = 0.45 * LOD


def leaky(order=34):
    """A coronagraph whose flawed wavefront lets some of the star through."""
    flaw = (0.0, 60.0, 30.0)
    return ToyCoronagraph(WIDE, 6.5, 8 * LOD, 0.6, order, wavefront_nm=flaw)


def behind(optic, size=16, nodes=2):
    """A camera with every loss even over the band."""
    obs = camera(optic, shape=(size, size), pitch=PIXEL)
    part = replace(
        obs.instruments["band"],
        rule=BandRule.from_band(WIDE, order=nodes),
        gain=Transmission([3200, 3400], [0.5, 0.5]),
    )
    return Observatory(obs.telescope, obs.detectors, {"band": part})


def sky_with(disk=None, axis_lod=2.3):
    """A star, one planet, dust and an even local sky."""
    scene = system(axes=(axis_lod * LOD * 10.0,), dust=True)
    return eqx.tree_at(lambda s: s.disk, scene, disk or Spot(jnp.array(1e3), 0.05))


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="compile the camera for two sizes of the detector")
def test_a_small_detector_sees_what_a_large_one_sees_there():
    """Fails if light from beyond the edge of a detector is lost.

    The planet stands beside the small detector and its wings reach in, and so do those
    of dust that falls as 1/r^2. Dust farther from the detector than the support of the
    optic, four lambda/D, is left out by design. That is 2e-5 of the peak here, and
    without any margin it would be 2e-3.
    """
    scene = {"a": sky_with(AYOExozodi(3.0, inner_radius_AU=0.1), axis_lod=4.5)}
    large = charges(scene, behind(leaky(44), 32), visit(30.0))[:4, 8:24, 8:24]
    small = charges(scene, behind(leaky(44), 16), visit(30.0))[:4]
    peak = large.max((1, 2), keepdims=True)
    assert np.all(peak > 0)
    np.testing.assert_allclose(small / peak, large / peak, rtol=0, atol=3e-4)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="compile the camera with six kinds of light twice")
def test_a_moved_detector_moves_every_kind_of_light_alike():
    """Fails if one kind of light stays behind, or moves with the roll.

    The detector sits three pixels aside in x and two in y. The sky holds a star, a
    planet, dust, stars and a galaxy behind them, and the mirrors glow.
    """
    glow = {"mirror": WarmSurface(2000.0, 0.1)}
    sky, still = {"a": field.scene(galaxy=2.0)}, field.camera()
    pitch = 0.45 * field.LOD

    def images(shift):
        part = replace(still.instruments["cam"], pose=Pose(shift))
        telescope = replace(still.telescope, warm_surfaces=glow)
        moved = Observatory(telescope, still.detectors, {"cam": part})
        return np.asarray(charges(sky, moved, field.visit(roll=37.0)))

    middle, aside = images((0.0, 0.0)), images((3 * pitch, -2 * pitch))
    peak = middle.max((1, 2), keepdims=True)
    assert np.all(peak > 0)
    np.testing.assert_allclose(
        (aside / peak)[:, :-2, 3:], (middle / peak)[:, 2:, :-3], rtol=0, atol=3e-4
    )


@vv.case("image-radiometry", "code-verification")
def test_a_planet_that_glows_does_not_follow_its_star():
    """Fails if its light is scaled with the star, or divided by a star that is dark.

    A black body of 1000 K and one Earth radius at 10 pc, on optics that spread each
    source evenly at 0.25 of its light per square arcsec. The last star doubles its
    light in ten days.
    """
    obs = camera()
    table = jnp.array([[1.0, 2.0], [1.0, 2.0]])
    variable = Star(
        wavelengths_nm=[3200.0, 3400.0],
        times_d=[0.0, 10.0],
        flux_density_jy=table,
        held="linear",
    )
    m = RULE.nodes_nm * 1e-9
    radiance = 2 * c / m**4 / np.expm1(h * c / (m * k_B * 1000.0)) * 1e-9
    flux = np.pi * (Rearth2m / (10 * pc2m)) ** 2 * RULE.weights_nm @ radiance
    electrons = flux * 25.4 * 0.5 * 0.8 * 20.0 * 0.25 * 0.063**2

    def light(star, start):
        scene = eqx.tree_at(
            lambda s: s.planets[0].physical_model,
            replace(system(), star=star),
            BlackbodyPhysicalModel([1000.0]),
        )
        return charges({"a": scene}, obs, visit(0.0, start))[:2, 1, 1]

    seen = [
        light(FlatStar(100.0, 0.001, flux_scale=0.0), 0.0),
        light(FlatStar(100.0, 0.001, flux_scale=2.0), 0.0),
        light(variable, 0.0),
        light(variable, 10 * d2s - 20.0),
    ]
    star, planet = np.array(seen).T
    np.testing.assert_allclose(planet, electrons, rtol=1e-12)
    assert star[0] == 0
    np.testing.assert_allclose(star[3] / star[2], 2.0, rtol=1e-4)


@vv.case("image-radiometry", "code-verification")
def test_whole_numbers_are_the_same_wavelengths():
    """Fails if a band or a node that is typed without a point is another one.

    The center of this band lies between two whole numbers.
    """
    whole, point = (
        BandRule.from_band(Band(*band), order=3)
        for band in ((520, 561), (520.0, 561.0))
    )
    assert whole.band.center_nm == 540.5
    np.testing.assert_array_equal(whole.nodes_nm, point.nodes_nm)
    np.testing.assert_array_equal(whole.weights_nm, point.weights_nm)
    given = BandRule([3302, 3307], [5, 5], Band(3300, 3310))
    assert given.nodes_nm.dtype == given.weights_nm.dtype == np.float64


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="compile the camera, and refuse another width of a number")
def test_numpy_arrays_in_a_scene_give_the_same_image():
    """Fails if an array of NumPy is taken as a constant, or 32 bits are accepted.

    ``eqx.tree_at`` puts a value into a scene as it is.
    """
    scene, obs = sky_with(), behind(leaky())

    def star(value):
        one = eqx.tree_at(lambda s: s.star.flux_phot_per_nm_m2, scene, value)
        return charges({"a": one}, obs, visit(20.0))[0]

    first = star(np.asarray(100.0))
    np.testing.assert_allclose(star(np.asarray(300.0)), 3 * first, rtol=1e-12)
    with pytest.raises(Exception, match="float64"):
        star(np.asarray(100.0, np.float32))


@pytest.mark.medium(reason="compile the reverse slope of an image with 4 and 12 nodes")
def test_the_memory_of_a_slope_does_not_grow_with_the_nodes():
    """Fails if a reverse slope keeps what every wavelength needed.

    The memory is that of the compiled program. Without the checkpoint of each node
    three times the nodes take over twice the memory.
    """
    scene = sky_with()

    def memory(nodes):
        obs = behind(leaky(), nodes=nodes)

        def total(axis_AU):
            moved = eqx.tree_at(lambda s: s.dynamics.orbits.a_AU, scene, axis_AU)
            ready = prepare({"a": moved}, obs, visit(Pointing(20.0)))
            return jnp.sum(collect(ready).charge.data[1] ** 2)

        slope = jax.jit(jax.grad(total))
        program = slope.lower(scene.dynamics.orbits.a_AU).compile()
        return program.memory_analysis().temp_size_in_bytes

    assert memory(12) < 1.3 * memory(4)
