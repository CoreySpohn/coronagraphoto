"""A planetary system and a coronagraph, both from files, through the camera."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import AU2m, G_si, Msun2kg, arcsec2rad, yr2s
from hwoutils.status import SOURCE_LEFT_OUT, is_unknown
from optixstuff import FramePlan, Pointing
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from skyscapes import from_exovista
from yippy import open_yip
from yippy.table import TableOptics
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect, expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope

pytestmark = pytest.mark.float64_only(reason="starlight and a planet in one image")
BAND = Band(549.5, 550.5)
FRAME = Frame(550.0, 6.0, "circumscribed")
LOD = float(FRAME.lod_to_arcsec(550.0))
PIXEL = 0.01
AREA_M2 = 0.8 * np.pi / 4 * 6.0**2  # the package says that 0.2 of its disk is obscured
SEEN = AREA_M2 * 0.4 * 0.5 * 1000.0  # mirrors, yield, and 1000 s in a band of 1 nm


def write_system(path, axes_AU):
    """An ExoVista file: planets west of the star, and dust in one pixel of a picture.

    The planets move on circles and the first state of each is due west. The dust lies
    12.5 mas west and 17.5 mas north of the star, and has 1e-9 of its light.
    """
    wave = np.array([0.5, 0.6, 0.7])
    first = fits.PrimaryHDU(wave)
    first.header["VERSION"], first.header["N_EXT"] = 2.6, 5 + len(axes_AU)
    dust = np.zeros((4, 24, 24))
    dust[:, 15, 14] = 1e-9  # rows to the north and columns to the west, 5 mas apart
    star = np.zeros((2, 19))
    star[:, 0], star[:, 16:] = [0.0, 0.001], 1.0
    about_star = {"MASS": 1.0, "DIST": 10.0, "RA": 100.0, "DEC": -20.0, "RSTAR": 1.0}
    about_star |= {"ANGDIAM": 0.9, "LSTAR": 1.0, "I": 60.0, "PA": 30.0, "TEFF": 5778.0}
    planets = []
    for axis in axes_AU:
        states = np.zeros_like(star)
        states[:, 0], states[:, 9], states[:, 16:] = star[:, 0], axis, 1e-9
        speed = np.sqrt(G_si * Msun2kg / (axis * AU2m))
        states[:, 13] = speed * yr2s / AU2m
        header = fits.Header({"R": 1.0, "M": 0.0, "A": axis, "E": 0.0})
        planets.append(fits.ImageHDU(states, header=header))
    fits.HDUList(
        [
            first,
            fits.ImageHDU(wave),
            fits.ImageHDU(dust, header=fits.Header({"PXSCLMAS": 5.0})),
            fits.ImageHDU(),
            fits.ImageHDU(np.zeros((2, 0, 4))),
            fits.ImageHDU(star, header=fits.Header({**about_star, "SPECUNIT": "Jy"})),
            *planets,
        ]
    ).writeto(path)
    return from_exovista(str(path))


def write_coronagraph(path):
    """A delivered package that spreads 0.3 of a source over a Gaussian spot.

    Sources lie up to 5 lambda/D along x and y, and images reach to 10. Starlight is
    1e-10 of the star in each square lambda/D. The header leaves out the name of the
    design, its jitter and its wavefront error, as a delivery may.
    """
    step, sigma, count = 0.25, 0.7, 80
    grid = PixelGrid.focal(count, step, FRAME)
    x, y = grid.coordinates()
    places = np.array([(i, j) for i in range(6) for j in range(6)], dtype=float)
    spots = [
        0.3
        * step**2
        / (2 * np.pi * sigma**2)
        * np.exp(-((x - i) ** 2 + (y - j) ** 2) / (2 * sigma**2))
        for i, j in places
    ]
    write_synthetic_yip(
        path,
        grid=grid,
        offsets_xy_lod=places,
        psfs=np.array(spots),
        stellar=(np.array([0.0, 0.1]), np.full((2, count, count), 1e-10 * step**2)),
        sky=np.full((count, count), 0.3),
        headers=yip_header(
            grid,
            inscribed_diameter_m=4.7,
            obscured=0.2,
            low_nm=549.5,
            high_nm=550.5,
            n_wavelengths=2,
            n_pointings=2,
        ),
    )
    return TableOptics(open_yip(str(path)).prepare())


@pytest.fixture(scope="module")
def telescope(tmp_path_factory):
    """The delivered coronagraph before a detector of 14 by 14 pixels."""
    optics = write_coronagraph(tmp_path_factory.mktemp("yip") / "package")
    chip = IntegratingDetector(
        Hardware(
            pixel_scale_arcsec=PIXEL, shape=(14, 14), qe=0.5, read_noise_e_rms=1.0
        ),
        2,
    )
    gain = Transmission([540.0, 560.0], [0.4, 0.4])
    camera = Instrument(optics, "chip", BandRule.from_band(BAND, order=1), gain)
    return Observatory(Telescope(AREA_M2), {"chip": chip}, {"camera": camera})


def visit(roll_deg=0.0):
    """One exposure of 1000 s."""
    plan, view = FramePlan(100.0, 10), Pointing(roll_deg)
    return Exposure(
        "one", target="a", instrument="camera", start_s=0.0, pointing=view, plan=plan
    )


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="read two files, and compile the camera and a frame")
def test_a_scene_from_a_file_through_a_delivered_table(tmp_path, telescope):
    """Fails on a unit, a flip or a loss between two files and the electrons.

    By hand: 0.3 of the light of planet and dust, 0.3 of an even sky in each pixel, and
    1e-10 of the star in each square lambda/D. West is to the right and north is up.
    """
    scene = write_system(tmp_path / "scene.fits", [0.2])
    star = float(scene.star.photon_flux_density(550.0, 0.0, dist_pc=scene.dist_pc))
    sky = float(scene.local_zodi.photon_radiance(550.0, scene.sky_frame, 0.0))
    image, collected = expected({"a": scene}, telescope, visit())
    light = np.asarray(collected.charge.data)
    assert not is_unknown(image.status).any()

    pixel_sr = (PIXEL * arcsec2rad) ** 2
    by_hand = {
        0: 1e-10 * star * 196 * (PIXEL / LOD) ** 2,
        1: 0.3 * 1e-9 * star,
        2: 0.3 * 1e-9 * star,
        3: 0.3 * sky * pixel_sr * 196,
    }
    for component, photons in by_hand.items():
        np.testing.assert_allclose(light[component].sum(), photons * SEEN, rtol=2e-3)
    y, x = (np.indices((14, 14)) - 6.5) * PIXEL
    for component, place in ((1, (0.02, 0.0)), (2, (0.0125, 0.0175))):
        part = light[component] / light[component].sum()
        np.testing.assert_allclose(
            ((x * part).sum(), (y * part).sum()), place, atol=2e-4
        )

    (frame,) = simulate(
        {"a": scene}, telescope, [visit()], jax.random.key(0), windows=1
    )
    noise = np.sqrt(np.asarray(image.data) + 10.0)  # ten reads of one electron
    pull = (np.asarray(frame.data) - np.asarray(image.data)) / noise
    assert abs(pull.mean()) < 5 / 14 and abs(pull.std() - 1) < 5 / np.sqrt(2 * 196)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="read a scene, and compile the camera with its slope")
def test_a_planet_beyond_the_table_harms_nothing(tmp_path, telescope):
    """Fails if it changes the inner planet, is lost unsaid, or spoils a slope.

    The outer planet is at 10.6 lambda/D and the table places sources up to 7.1.
    """
    both = write_system(tmp_path / "scene.fits", [0.2, 2.0])
    both = replace(both, disk=None, dust_free=True)
    alone = eqx.tree_at(lambda s: s.valid, both, jnp.array([True, False]))
    star = float(both.star.photon_flux_density(550.0, 0.0, dist_pc=both.dist_pc))
    seen, lone = (
        expected({"a": scene}, telescope, visit())[1] for scene in (both, alone)
    )
    np.testing.assert_allclose(seen.charge.data, lone.charge.data, rtol=1e-12)
    assert np.all(np.asarray(seen.charge.status[1]) & SOURCE_LEFT_OUT)
    assert not np.any(np.asarray(lone.charge.status[1]))
    np.testing.assert_allclose(seen.missing_e[1], 1e-9 * star * SEEN, rtol=1e-6)

    @jax.jit
    def brightest(axis_AU):
        scene = eqx.tree_at(lambda s: s.dynamics.orbits.a_AU, both, axis_AU)
        ready = prepare({"a": scene}, telescope, visit(20.0))
        return collect(ready).charge.data[1, 4:10, 9]

    at = both.dynamics.orbits.a_AU
    slope = np.asarray(jax.jacrev(brightest)(at))
    step = jnp.array([1e-5, 0.0])
    difference = (brightest(at + step) - brightest(at - step)) / 2e-5
    np.testing.assert_allclose(
        slope[:, 0], difference, atol=1e-5 * np.abs(difference).max()
    )
    np.testing.assert_array_equal(slope[:, 1], 0.0)
