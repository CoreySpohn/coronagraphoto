"""The phase at a slit and the slopes of a dispersed planet."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces
from hwoutils.constants import two_pi
from hwoutils.status import SOURCE_LEFT_OUT
from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import FocalField, Wavefront
from optixstuff.optics import Support
from optixstuff.toy_optics import ToyCoronagraph

from coronagraphoto.observation import expected
from tests.test_observation import BAND, Walled, camera, system, visit

pytestmark = pytest.mark.float64_only(reason="field and intensity quadrature")


class Slit(AbstractCamera):
    """One slit of unit width, sampled twice as far as its edges."""

    def cells(self):
        """Return midpoint samples across the aperture and its surroundings."""
        return PixelGrid.regular((1, 8192), 1 / 4096, "arcsec")

    def largest_gap_nm(self, nm):
        """The Fourier coordinates are scaled with wavelength on this bench."""
        return jnp.full_like(nm, BAND.width_nm)

    def check_detector(self, grid):
        """Any window of the diffraction pattern is allowed."""

    def disperse(self, field, nm, grid):
        """Add amplitudes across the slit before taking their power."""
        x, _ = field.grid.regular_axes()
        u, _ = grid.regular_axes()
        slit = jnp.abs(x) < 0.5
        kernel = jnp.exp(-1j * two_pi * u[:, None] * x) * slit * field.grid.step
        waves = field.data @ kernel.T
        data = jnp.broadcast_to(waves, (len(waves), *grid.shape))
        words = jnp.bitwise_or.reduce(jnp.where(slit, field.status[0], 0))
        return FocalField(data, field.weights, words, grid, 1.0).intensity()


def test_a_tilt_moves_the_pattern_of_a_single_slit():
    """Two tilts with identical brightness give different diffraction zeros."""
    slit = Slit()
    grid = PixelGrid.regular((1, 41), 0.1, "arcsec")
    x, _ = slit.cells().regular_axes()
    u, _ = grid.regular_axes()
    tilts = jnp.array([1.0, -1.0])
    waves = jnp.exp(1j * two_pi * tilts[:, None, None] * x)
    for weights in ([1.0, 0.0], [0.5, 0.5]):
        field = FocalField(waves, weights, 0, slit.cells(), 1.0)
        image = jax.jit(slit.disperse)(field, 3305.0, grid)
        exact = np.array(weights) @ np.sinc(u - tilts[:, None]) ** 2
        np.testing.assert_allclose(image.data[0], exact, rtol=0, atol=1e-6)
        # Treating points inside the slit as independent adds the individual
        # powers of Fourier phasors, constant in u, normalized to unit peak.
        brightness = field.intensity().data[0]
        incoherent = jnp.sum(brightness * (jnp.abs(x) < 0.5)) * field.grid.step
        assert abs(image.data[0, 20] - incoherent) > 0.9


@pytest.mark.medium(reason="a dispersed exposure with diffuse sources")
def test_a_slit_receives_every_source_as_a_wave():
    """On an achromatic plane-wave bench the four profiles are proportional.

    Disk and even sky fill the same finite square, at radiances in ratio ten.
    This exercises the incomplete last batch of a nine-point lattice.
    """
    obs = camera(Walled(Support(0.03, "test wings")), shape=(4, 12), pitch=0.1)
    part = replace(obs.instruments["band"], camera=Slit())
    obs = replace(obs, instruments={"band": part})
    _, light = expected({"a": system(dust=True)}, obs, visit())
    data = np.asarray(light.charge.data[:4])
    assert np.all(data.max((1, 2)) > 0)
    np.testing.assert_allclose(data[2], 10 * data[3], rtol=1e-11)
    profiles = data / data.max((1, 2), keepdims=True)
    np.testing.assert_allclose(
        profiles[1:], np.repeat(profiles[:1], 3, axis=0), atol=1e-11
    )
    assert np.any(light.charge.status[2:4] & SOURCE_LEFT_OUT)


@pytest.mark.medium(reason="forward and reverse through a lenslet array")
def test_wavefront_and_planet_position_through_lenslets():
    """A signed first moment sees both the location and the aberration."""
    optic = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=26)
    lens = LensletSpectrograph(
        BAND,
        4,
        0.04,
        0.38,
        SpotPlaces.straight(6.0, (0.0, 1500.0), 3305.0),
        RoundSpots(0.85, 3305.0),
    )
    grid = PixelGrid.regular((112, 128), lens.pixel_arcsec / 2, "arcsec")
    x, _ = grid.regular_axes()

    @jax.jit
    def moment(p):
        focus_nm, east_arcsec = p
        wave = Wavefront(("defocus",), focus_nm[None])
        field = optic.focal_field(
            jnp.array([-east_arcsec, 0.012]), None, 3304.0, lens.cells(), wave
        )
        frame = lens.disperse(field, 3304.0, grid)
        return jnp.sum(frame.data * x) * grid.pixel_area

    at = jnp.array([24.0, 0.055])
    steps = jnp.array([1.0e-2, 1.0e-6])
    slope = jax.jit(jax.grad(moment))(at)
    difference = jnp.array(
        [moment(at + d) - moment(at - d) for d in jnp.diag(steps)]
    ) / (2 * steps)
    assert jnp.all(jnp.abs(difference) > 0)
    np.testing.assert_allclose(slope, difference, rtol=1.0e-5, atol=0)


@pytest.mark.medium(reason="compare four components on a calibrated lenslet array")
def test_four_lenslet_frames_against_the_entrance_densities():
    """Compare every pixel to collecting then spreading the known densities.

    The bench passes 1e-4 of the star and 1/4 of a point per square arcsec.
    Dust and sky end at the same 0.2 arcsec square. The tolerance allows for
    reassociation of the quadrature, spot sums and pixel integration.
    """
    lens = LensletSpectrograph(
        BAND,
        4,
        0.04,
        0.38,
        SpotPlaces.straight(10.0, (0.0, 600.0), 3305.0),
        RoundSpots(1.6, 3305.0),
    )
    obs = camera(
        Walled(Support(0.03, "test wings")), shape=(72, 72), pitch=lens.pixel_arcsec
    )
    rule = lens.rule(BAND)
    part = replace(obs.instruments["band"], camera=lens, rule=rule)
    obs = replace(obs, instruments={"band": part})
    detector = obs.detectors["array"]
    _, light = expected({"a": system(dust=True)}, obs, visit())

    @jax.jit
    def unit_frame():
        shape = lens.cells().shape
        flux, words = lens.collect(jnp.ones(shape), jnp.zeros(shape, jnp.int32))

        def one(nm):
            return lens.spread(flux, words, nm, detector.cells())

        images = replace(jax.vmap(one)(jnp.asarray(rule.nodes_nm)), axes=("node",))
        return detector.gather(images.weigh("node", rule.weights_nm)).data

    scale = 25.4 * 20 * 0.5 * 0.8
    levels = 100 * 1e-4, 0.1 / 4, 50 * 0.2**2 / 4, 5 * 0.2**2 / 4
    unit = unit_frame()
    for got, level in zip(light.charge.data[:4], levels, strict=True):
        due = level * scale * unit
        assert due.max() > 0
        np.testing.assert_allclose(got, due, atol=1.0e-11 * due.max(), rtol=0)
