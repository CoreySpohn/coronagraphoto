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
from skyscapes.light import even_flux

from coronagraphoto.observation import expected
from tests.test_observation import BAND, Walled, camera, system, visit

pytestmark = pytest.mark.float64_only(reason="field and intensity quadrature")


def openings(x):
    """Return where the two openings are: half a unit wide, a unit apart."""
    return jnp.abs(jnp.abs(x) - 0.5) < 0.25


def pattern(u, tilt):
    """Return what a plane wave with a tilt puts behind the openings, 1 at most."""
    away = np.asarray(u) - tilt
    return (np.sinc(away / 2) * np.cos(np.pi * away)) ** 2


class Slit(AbstractCamera):
    """Two openings in one slit, and the far field of both on the detector."""

    def cells(self):
        """Return midpoint samples across the openings and beyond them."""
        return PixelGrid.regular((1, 8192), 1 / 4096, "arcsec")

    def largest_gap_nm(self, nm):
        """The Fourier coordinates are scaled with wavelength on this bench."""
        return jnp.full_like(nm, BAND.width_nm)

    def check_detector(self, grid):
        """Any window of the diffraction pattern is allowed."""

    def disperse(self, field, nm, grid):
        """Add amplitudes across both openings before taking their power."""
        x, _ = field.grid.regular_axes()
        u, _ = grid.regular_axes()
        slit = openings(x)
        kernel = jnp.exp(-1j * two_pi * u[:, None] * x) * slit * field.grid.step
        waves = field.data @ kernel.T
        data = jnp.broadcast_to(waves, (len(waves), *grid.shape))
        words = jnp.bitwise_or.reduce(jnp.where(slit, field.status[0], 0))
        # Points of the openings lie up to 1.5 arcsec apart.
        return FocalField(data, field.weights, words, grid, 1.5).intensity()


class Tilted(Walled):
    """The test optic, with a tilt of 10 cycles per arcsec per arcsec north."""

    def focal_field(
        self, offset_arcsec, diameter_arcsec, nm, grid, wavefront=None, pose=None
    ):
        """Tilt the plane wave of the test optic by the place of its source."""
        field = super().focal_field(
            offset_arcsec, diameter_arcsec, nm, grid, wavefront, pose
        )
        x, _ = grid.coordinates()
        turn = jnp.exp(1j * two_pi * 10.0 * offset_arcsec[1] * x)
        return replace(field, data=field.data * turn)


def test_a_tilt_moves_the_pattern_of_a_slit():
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
        exact = np.array(weights) @ pattern(u, np.asarray(tilts)[:, None])
        np.testing.assert_allclose(image.data[0], exact, rtol=0, atol=1e-6)
        # Points inside the openings taken as independent add the powers of Fourier
        # phasors, which are the same at every u. At u = 0.5 both waves are dark.
        brightness = field.intensity().data[0]
        incoherent = jnp.sum(brightness * openings(x)) * field.grid.step
        assert abs(image.data[0, 25] - incoherent) > 0.9


@pytest.mark.medium(reason="a dispersed exposure with diffuse sources")
def test_a_slit_receives_every_source_as_a_wave():
    """Each source reaches the slit as its own wave, tilted by its place.

    The star has no tilt and the planet, 0.1 arcsec north, one cycle per arcsec. The
    points of the lattice of disk and sky lie in rows with tilts -1, 0 and 1, and their
    powers add with the weights of the rows. Disk and sky fill the same square, at
    radiances in ratio ten. This exercises the incomplete last batch of nine points.
    """
    obs = camera(Tilted(Support(0.03, "test wings")), shape=(4, 24), pitch=0.1)
    part = replace(obs.instruments["band"], camera=Slit())
    obs = replace(obs, instruments={"band": part})
    _, light = expected({"a": system(dust=True)}, obs, visit())
    data = np.asarray(light.charge.data[:4, 0])
    np.testing.assert_allclose(data[2], 10 * data[3], rtol=1e-11)
    # Each pixel of 0.1 arcsec holds the mean of 200 points across it.
    x, _ = light.charge.grid.regular_axes()
    across = np.asarray(x)[:, None] + (np.arange(200) - 99.5) / 2000
    lattice = part.optics.lattice(None)
    rows = np.asarray(even_flux(lattice)).sum(axis=1)
    tilts = 10.0 * np.asarray(lattice.grid.regular_axes()[1])
    sky = sum(w * pattern(across, t) for w, t in zip(rows, tilts, strict=True))
    due = [p.mean(axis=1) for p in (pattern(across, 0.0), pattern(across, 1.0), sky)]
    for got, one in zip(data, [*due, due[2]], strict=True):
        np.testing.assert_allclose(got / got.max(), one / one.max(), atol=2e-2)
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
