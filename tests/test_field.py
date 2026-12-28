"""Stars and galaxies behind a target, in images, laws, frames, sums and spectra."""

import dataclasses
from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.epoch import Epoch
from hwoutils.status import BLUR_LEFT_OUT, SOURCE_LEFT_OUT, is_unknown
from hwoutils.testing import ulps
from optixstuff import FramePlan, Pointing
from optixstuff.apertures import Circular
from optixstuff.grids import Frame as DiameterFrame
from optixstuff.grids import PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.light import BandRule, Image, Wavefront
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph, ToySpectrograph
from optixstuff.warm_surface import WarmSurface
from orbix.observatory import PrecomputedObserver
from orbix.testing import FixedObserver
from physicaloptix.elements import ModeBasis
from physicaloptix.live import LiveOptics
from priorities import Process
from scipy.special import gammainc
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import (
    FieldGalaxies,
    FieldSources,
    FlatStar,
    Planet,
    PrecomputedZodi,
    Scene,
)

from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.frames import _collect_in_windows, simulate
from coronagraphoto.observation import COMPONENTS, collect, expected, source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import Shared, law, settled
from tests.test_aperture_counts import vortex

pytestmark = pytest.mark.float64_only(reason="light of a visit and dates in seconds")
BAND = Band(500.0, 520.0)
LOD = float(lambda_d_to_arcsec(1.0, 510.0, 6.0))
DAY_S = 86400.0
AREA_M2, GAIN, QE = 28.0, 0.5, 0.8
FIELD = COMPONENTS.index("field")
OBSERVER = FixedObserver(jnp.array([0.0, 0.5, 0.2]))


def places(day):
    """Where the two stars are, by hand, from the target east and north.

    The target is 10 pc away on the first point of Aries, so 1 AU along y or z is 0.1
    arcsec east or north, and flies by 0.073 and -0.036 arcsec a year. What is behind it
    is far away and still.
    """
    parallax = np.array([0.05, 0.02])
    moved = -np.array([0.073, -0.036]) * day / 365.25
    start = np.array([[-2.0, 1.5], [1.0, 2.5]]) * LOD - parallax
    return start + parallax + moved


def scene(stars=(4.0, 3.0), galaxy=0.0, contrast=2e-3, dust=True, epoch=2466154.5):
    """A star with a planet and dust, and what stands behind them."""
    model = GridPhysicalModel(
        jnp.array([450.0, 600.0]),
        jnp.array([0.0, 180.0]),
        jnp.full((1, 2, 2), contrast),
        held="linear",
    )
    zodi = PrecomputedZodi(
        [450.0, 600.0], jnp.full(2, 3.0 / arcsec2rad**2), held="linear"
    )
    start = places(0.0) - np.array([0.05, 0.02])
    behind = {}
    if stars:
        behind["field_sources"] = FieldSources.from_sources(
            east_arcsec=start[: len(stars), 0],
            north_arcsec=start[: len(stars), 1],
            spectra=[FlatStar(light) for light in stars],
        )
    if galaxy:
        behind["field_galaxies"] = FieldGalaxies.from_galaxies(
            east_arcsec=[1.5 * LOD - 0.05],
            north_arcsec=[-1.0 * LOD - 0.02],
            half_light_radius_arcsec=0.3 * LOD,
            sersic_index=1.0,
            axis_ratio=0.6,
            position_angle_deg=20.0,
            spectra=[FlatStar(galaxy)],
        )
    return Scene.from_classical(
        FlatStar(2e3, 0.1 * LOD),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=25.0 * LOD,
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=np.pi / 2,
        ra_deg=0.0,
        dec_deg=0.0,
        pm_east_mas_per_yr=73.0,
        pm_north_mas_per_yr=-36.0,
        disk=AYOExozodi(300.0, inner_radius_AU=0.1) if dust else None,
        local_zodi=zodi if dust else None,
        dust_free=not dust,
        epoch=Epoch(epoch),
        **behind,
    )


def camera(
    kind="plain", drift=False, observer=OBSERVER, optics=None, npix=16, order=None
):
    """The toy coronagraph with one of three detectors behind it."""
    if optics is None:
        optics = ToyCoronagraph(
            BAND, 6.0, 8.0 * LOD, stop=0.6, order=34, wavefront_nm=(0.0, 4.0, 6.0)
        )
    parts = {
        "pixel_scale_arcsec": 0.45 * LOD,
        "shape": (npix, npix),
        "qe": QE,
        "dark_current_e_per_pixel_s": 0.02,
        "read_noise_e_rms": 3.0,
    }
    rule, spectrograph = BandRule.from_band(BAND, order=order), None
    if kind == "spectrograph":
        spectrograph = ToySpectrograph(BAND, 15, 0.45 * LOD, 3.0, 3.0, 0.015)
        rule = spectrograph.rule(BAND)
        parts |= {"pixel_scale_arcsec": 0.01, "shape": (70, 70)}
    detector = IntegratingDetector(DetectorHardware(**parts))
    if kind == "counting":
        parts["read_noise_e_rms"] = 60.0
        detector = CountingDetector(
            DetectorHardware(**parts), em_gain=1e3, threshold_e=300.0
        )
    gain = Transmission([500.0, 520.0], [GAIN, GAIN])
    process = None
    if drift:
        process = Process(("tip", "defocus"), jnp.full(2, 2.0), jnp.full(2, 1500.0))
    telescope = Telescope(AREA_M2, process, observer=observer)
    instrument = Instrument(optics, "chip", rule, gain, camera=spectrograph)
    return Observatory(telescope, {"chip": detector}, {"cam": instrument})


def visit(name="one", day=0.0, roll=0.0, **parts):
    """Ten frames, by default without a roll at the first date."""
    parts = {"plan": FramePlan(100.0, 10), **parts}
    pointing = roll if isinstance(roll, Pointing) else Pointing(roll)
    return Exposure(
        name,
        target="a",
        instrument="cam",
        start_s=day * DAY_S,
        pointing=pointing,
        **parts,
    )


@eqx.filter_jit
def bare(optics, detector, nm, xy, light):
    """Charge of points on the detector's axes, each with a light per wavelength."""

    def one(place):
        image = optics.columns(place, None, nm, detector.cells())
        return image.weigh("node", jnp.ones(nm.size))

    kind = eqx.filter_eval_shape(one, xy[0])
    images = jax.lax.map(lambda at: one(at).data, xy, batch_size=16)
    total = jnp.tensordot(light, images, 1) * AREA_M2 * GAIN * QE * 1000.0
    words = jnp.zeros(total.shape, jnp.int32)
    whole = Image(total, words, kind.grid, (), "density", kind.cutoff)
    return detector.gather(whole).data


def drawn(obs, points, light, roll_deg):
    """Light at places (east, north) through the bare optic, as charge in the pixels.

    Twelve wavelengths stand for the band, which is 4 percent wide.
    """
    roll, (unit, weight) = np.radians(roll_deg), np.polynomial.legendre.leggauss(12)
    east, north = np.asarray(points).T
    x = -east * np.cos(roll) + north * np.sin(roll)
    y = east * np.sin(roll) + north * np.cos(roll)
    parts = obs.instruments["cam"].optics, obs.detectors["chip"]
    xy, nm = jnp.stack((x, y), axis=-1), 510.0 + 10.0 * unit
    total = 0.0
    for one_nm, share in zip(nm, 10.0 * weight, strict=True):
        total += bare(*parts, jnp.array([one_nm]), xy, jnp.asarray(light) * share)
    return np.asarray(total)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="images of six skies, and 600 of the bare optic")
def test_an_image_is_the_sum_of_what_is_in_the_sky():
    """Fails if something behind the target has the wrong place, date or light.

    Stars and a galaxy are drawn by hand through the bare optic, at places that are
    worked out on paper for two dates and a roll. The galaxy is a sum of points on
    ellipses that hold known shares of its light. Its bound is that of a galaxy on
    cells, 2e-4 of the peak. The rest of the sky keeps its image to rounding.
    """
    obs, peak = camera(), 0.0
    for day, roll in ((0.0, 0.0), (120.0, 25.0)):
        one = visit(day=day, roll=roll)
        both, stars, galaxy, none = (
            np.asarray(collect(prepare({"a": sky}, obs, one)).charge.data)
            for sky in (
                scene(galaxy=5.0),
                scene(),
                scene(stars=(), galaxy=5.0),
                scene(stars=()),
            )
        )
        middle = day + 500.0 / DAY_S
        due = drawn(obs, places(middle), [4.0, 3.0], roll)
        np.testing.assert_allclose(stars[FIELD], due, rtol=0, atol=1e-6 * due.max())

        shares, w = np.polynomial.legendre.leggauss(30)
        radii = np.geomspace(1e-9, 1e3, 40001)
        inside = gammainc(2.0, 1.6783469900166605 * radii)
        radii = 0.3 * LOD * np.interp((shares + 1) / 2, inside, radii)
        turn, angle = np.arange(20) * 2 * np.pi / 20, np.radians(20.0)
        along = np.outer(radii, np.cos(turn))
        across = 0.6 * np.outer(radii, np.sin(turn))
        center = places(middle)[0] + np.array([3.5, -2.5]) * LOD
        east = center[0] + along * np.sin(angle) - across * np.cos(angle)
        north = center[1] + along * np.cos(angle) + across * np.sin(angle)
        points = np.stack((east.ravel(), north.ravel()), axis=-1)
        due = drawn(obs, points, np.repeat(5.0 * w / 2 / 20, 20), roll)
        peak = max(peak, due.max())  # the second date brings it under the mask
        np.testing.assert_allclose(galaxy[FIELD], due, rtol=0, atol=2e-4 * peak)

        scale = both.sum(0).max()
        added = none.sum(0) + stars[FIELD] + galaxy[FIELD]
        np.testing.assert_allclose(both.sum(0), added, atol=float(ulps(64, scale)))
        assert not none[FIELD].any()
        np.testing.assert_allclose(
            both[:FIELD], none[:FIELD], atol=float(ulps(64, scale))
        )


MODES = ("tip", "focus")


def masked():
    """A live vortex with two modes at its entrance."""
    optics = vortex(BAND)
    x, y = optics.entrance.grid.coordinates()
    modes = ModeBasis(jnp.stack([x, x**2 + y**2]), jnp.zeros(2), names=MODES)
    return replace(optics, modes=modes)


def behind_the_mask(optics, history=None, roll=0.0):
    """Dust, a galaxy, the local sky and warm mirrors, seen by 7 x 7 pixels."""
    whole = Transmission([500.0, 520.0], [GAIN, GAIN])
    part = Instrument(optics, "chip", BandRule.from_band(BAND, order=1), whole)
    telescope = Telescope(
        optics.open_area_m2(),
        observer=OBSERVER,
        history=history,
        warm_surfaces={"mirrors": WarmSurface(900.0, 0.5)},
    )
    obs = Observatory(telescope, camera(npix=7).detectors, {"cam": part})
    return prepare({"a": scene(stars=(), galaxy=5.0)}, obs, visit(roll=roll))


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="an image behind a live mask, its slopes, and 2000 points")
def test_dust_sky_and_galaxies_share_a_pass_of_a_live_mask():
    """Fails if one part of the sky takes the light or the marks of another one.

    Behind a live vortex the dust, the galaxies, the local sky and the glow of warm
    mirrors are imaged in one pass. The reference sends the light of each point through
    the mask by itself, and each even sky alone. The slopes in what a fit can move, the
    wavefront, the place of the galaxy and the level of the dust, are those of central
    differences, whose error is below 1e-6.
    """

    class Apart(LiveOptics):
        """The same optic, which images one point and one even sky at a time."""

        apply = AbstractOptics.apply
        apply_together = AbstractOptics.apply_together

    def moved(one, z):
        """The same exposure with everything that a fit can move elsewhere."""
        galaxies, disk = one.scene.field_galaxies, one.scene.disk
        return eqx.tree_at(
            lambda x: (
                x.scene.field_galaxies.east_arcsec,
                x.scene.disk.level_zodis,
                x.instrument.optics.modes.coeffs,
            ),
            one,
            (
                galaxies.east_arcsec + z[0] * LOD,
                disk.level_zodis * (1 + z[1]),
                10 * z[2:],
            ),
        )

    def image(one, z):
        wave = Wavefront(MODES, [3.0, -20.0], [[4.0], [1.0]])
        return collect(moved(one, z), wave).charge

    optics, still = masked(), jnp.zeros(4)
    one, along = behind_the_mask(optics), jnp.array([0.3, 0.7, 0.5, -0.8])
    draw = eqx.filter_jit(image)
    got = draw(one, still)
    fields = {f.name: getattr(optics, f.name) for f in dataclasses.fields(optics)}
    due = draw(behind_the_mask(Apart(**fields)), still)
    np.testing.assert_array_equal(got.status, due.status)
    slope = eqx.filter_jit(
        lambda z, dz: jax.jvp(lambda z: image(one, z).data, (z,), (dz,))[1]
    )(still, along)
    after, before = (draw(one, sign * 1e-5 * along).data for sign in (1, -1))
    parts = got.data, due.data, slope, (after - before) / 2e-5
    for name, *part in zip(COMPONENTS, *parts, strict=True):
        light, alone, slope, difference = map(np.asarray, part)
        most = light.max()
        assert most > 1.0, name
        np.testing.assert_allclose(light, alone, rtol=0, atol=1e-13 * most)
        atol = 1e-6 * np.abs(difference).max() + 1e-9 * most
        np.testing.assert_allclose(slope, difference, rtol=0, atol=atol, err_msg=name)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="an exposure in windows, each of them, and its slopes")
def test_windows_of_an_exposure_share_the_light_that_does_not_move():
    """Fails if dust or a galaxy misses the slew, the history or the turn of a window.

    What a slew left decays by a third from one window to the next while the telescope
    goes through a known history and the roll turns. The reference images each window by
    itself. The slopes in the size of the slew and in the history are those of central
    differences, whose error is below 1e-6.
    """
    times_s = jnp.linspace(-1.0, 1001.0, 12)
    past = 20 * jax.random.normal(jax.random.key(0), (12, 2))
    history = WavefrontHistory(MODES, times_s, past, held="linear")
    one = behind_the_mask(masked(), history, Pointing(10.0, roll_stop_deg=22.0))
    left_nm = jnp.outer(jnp.array([1.0, 0.67, 0.45]), jnp.array([30.0, -40.0]))

    @eqx.filter_jit
    def exposure(z):
        """The charge for a larger slew, and for a history that went farther."""
        there = eqx.tree_at(lambda x: x.telescope.history.scale, one, 1 + z[1])
        return _collect_in_windows((there, left_nm * (1 + z[0])), MODES, 1)[:2]

    due = []
    for i, nm in enumerate(left_nm):
        start_s, stop_s = (one.start_s + 1000.0 * (i + part) / 3 for part in (0, 1))
        window = replace(
            one,
            start_s=start_s,
            stop_s=stop_s,
            pointing=Pointing(10.0 + 4 * i, roll_stop_deg=14.0 + 4 * i),
            telescope=replace(one.telescope, history=None),
        )
        wave = Wavefront(MODES, nm) + history.over(start_s, stop_s)
        due.append(collect(window, wave).total())
    still, along = jnp.zeros(2), jnp.array([0.6, -0.8])
    charge, words = exposure(still)
    most = float(charge.max())
    alone = sum(light.data for light in due) / 3
    np.testing.assert_allclose(charge, alone, rtol=0, atol=1e-13 * most)
    marks = due[0].status | due[1].status | due[2].status
    np.testing.assert_array_equal(words, marks)
    slope = eqx.filter_jit(jax.jacfwd(lambda z: exposure(z)[0]))(still) @ along
    after, before = (exposure(sign * 1e-5 * along)[0] for sign in (1, -1))
    difference = (after - before) / 2e-5
    atol = 1e-6 * float(jnp.abs(difference).max())
    np.testing.assert_allclose(slope, difference, rtol=0, atol=atol)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="images of 32 pixels squared at 40 wavelengths")
def test_the_wings_of_a_star_hold_across_the_detector():
    """Fails if a star at one corner has the wavelengths of the star in the middle.

    With those nodes the rings at the far corner are wrong by 1 percent of the light
    there. From a star outside of the frame the pixels say that their rings are not
    smeared, and stay usable.
    """
    band = Band(500.0, 600.0)
    optics = ToyCoronagraph(band, 6.0, 400.0 * LOD, stop=0.95, order=140)
    obs = camera(optics=optics, npix=32)
    whole = Transmission([500.0, 600.0], [GAIN, GAIN])
    part = Instrument(optics, "chip", BandRule.from_band(band), whole)
    obs = Observatory(obs.telescope, obs.detectors, {"cam": part})

    def image_of(place):
        """The field and its marks, for one star at a place in lambda/D."""
        behind = eqx.tree_at(
            lambda s: (s.field_sources.east_arcsec, s.field_sources.north_arcsec),
            scene(stars=(1e6,), dust=False),
            [jnp.atleast_1d(v) for v in np.array(place) * LOD - [0.05, 0.02]],
        )
        charge = collect(prepare({"a": behind}, obs, visit())).charge
        return np.asarray(charge.data[FIELD]), np.asarray(charge.status[FIELD])

    got, words = image_of((6.5, -6.5))
    detector = obs.detectors["chip"]
    nm = jnp.linspace(500.0, 600.0, 401)[1::2]
    moved = places(500.0 / DAY_S)[0] - places(0.0)[0]
    xy = jnp.asarray((np.array([6.5, -6.5]) * LOD + moved) * [-1, 1])

    due = 0.0
    for some in np.split(np.asarray(nm), 10):
        due += bare(optics, detector, jnp.asarray(some), xy[None], jnp.array([1e6]))
    due = np.asarray(due) * 0.5
    x, y = detector.charge_grid.coordinates()
    away = np.hypot(x - xy[0], y - xy[1]) / LOD
    for low, high in ((2, 8), (8, 14), (14, 20)):
        ring = (away > low) & (away < high)
        error = np.sqrt(np.mean((got - due)[ring] ** 2))
        assert error < 1e-3 * due[ring].mean(), (low, error / due[ring].mean())
    assert not words.any()
    _, words = image_of((25.0, 0.0))
    assert np.any(words & BLUR_LEFT_OUT) and not np.any(is_unknown(words))


KINDS = ("plain", "counting", "spectrograph", "turning")


@vv.case("image-readout", "code-verification")
@pytest.mark.medium(reason="an image and a law for each of four kinds of exposure")
@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_exposure_sees_the_field(kind):
    """Fails if a detector, a spectrograph or a turning roll loses what is behind.

    The mean of the law is the record of the image. The light of the field is that of
    its parts, and a spectrograph passes all of it on to the detector.
    """
    roll = Pointing(0.0, roll_stop_deg=20.0) if kind == "turning" else 10.0
    # A detector that counts needs short frames for this much light.
    plan = FramePlan(1.0, 1000)
    obs, one = camera(kind), visit(roll=roll, plan=plan)
    sky = {"a": scene(galaxy=5.0)}
    record, light = expected(sky, obs, one)
    center = law(sky, obs, [one]).pixels.center[0]
    known = ~np.asarray(is_unknown(record.status))
    assert known.mean() > 0.9
    np.testing.assert_allclose(
        np.asarray(center)[known], np.asarray(record.data)[known], rtol=1e-12
    )
    parts = (
        collect(prepare({"a": some}, obs, one)).charge.data[FIELD]
        for some in (scene(), scene(stars=(), galaxy=5.0))
    )
    field = np.asarray(light.charge.data[FIELD])
    np.testing.assert_allclose(field, sum(parts), atol=float(ulps(256, field.max())))
    assert field.sum() > 0.1 * light.charge.data[1].sum()


def test_sums_under_a_circle_hold_the_field():
    """Fails if the counts of a planet leave out what is behind it, or move it.

    By hand, the background is the image under the circle. Two rolls and a reference
    star do not show the field at the same place, so their noise has none of it. A
    background is not carried to another date while it holds a star.
    """
    obs, frame = camera(), DiameterFrame(510.0, 6.0, "circumscribed")
    ready = prepare({"a": scene(galaxy=5.0)}, obs, visit())
    around = collect_background(ready, 0)
    at = np.asarray(around.offset_arcsec) * [-1, 1]
    step = 0.06 * LOD
    table = reduce_to_apertures(
        ready,
        Circular(0.7),
        PixelGrid.regular(
            (5, 5), step, "arcsec", center=tuple(2 - at / step), frame=frame
        ),
    )
    alone = Subtraction(
        star_residual=0.0,
        disk_residual=0.0,
        rolls=1,
        reference_share=0,
        basis="a test",
    )
    here = around.counts(table, around.offset_arcsec, alone)
    charge = np.asarray(collect(ready).charge.data[FIELD])
    x, y = (np.asarray(v) for v in obs.detectors["chip"].charge_grid.coordinates())
    fine = ((np.arange(64) + 0.5) / 64 - 0.5) * 0.45 * LOD
    dx = x[..., None, None] + fine - at[0]
    dy = y[..., None, None] + fine[:, None] - at[1]
    share = (np.hypot(dx, dy) < 0.7 * LOD).mean((-1, -2))
    np.testing.assert_allclose(
        here.background[0, FIELD], np.sum(share * charge), rtol=3e-3
    )
    bare = collect_background(prepare({"a": scene(stars=())}, obs, visit()), 0)
    without = bare.counts(table, bare.offset_arcsec, alone)
    np.testing.assert_allclose(here.reference, without.reference, rtol=1e-9)
    with pytest.raises(RuntimeError, match="behind the target"):
        around.revisit(0.0, around.local_sky)
    bare = eqx.tree_at(lambda s: s.valid, scene(stars=()), jnp.array([False]))
    around = collect_background(prepare({"a": bare}, obs, visit()))
    around.revisit(0.0, around.local_sky)


@vv.case("exposure-layout", "code-verification")
def test_a_spectrum_is_not_measured_on_a_star_behind():
    """Fails if a place is free for a new source where a known star already shines."""
    sky, obs = {"a": scene()}, camera()
    taken, free_by = places(500.0 / DAY_S)[1], np.array([0.0, 1.5 * LOD])
    with pytest.raises(ValueError, match=r"field\[1\] of the scene is within"):
        source_response(sky, obs, visit(), offset_arcsec=taken)
    free = source_response(sky, obs, visit(), offset_arcsec=taken + free_by)
    planet = source_response(sky, obs, visit(), planet=0)
    np.testing.assert_allclose(planet.held, 4.0, rtol=1e-12)
    assert not np.any(free.held)


@vv.case("image-geometry", "code-verification")
def test_a_star_that_the_optics_cannot_place_is_said_to_be_missing():
    """Fails if a star out of reach of the optics is dark in silence.

    It is 30 lambda/D away, and the toy places sources up to 6. By hand its light is 4
    photons/s/m^2/nm in 20 nm on 28 m^2 for 1000 s, of which 0.4 are counted. The marks
    reach the law, and stop nothing.
    """
    sky = eqx.tree_at(
        lambda s: s.field_sources.east_arcsec, scene(stars=(4.0,)), jnp.array([0.53])
    )
    seen = collect(prepare({"a": sky}, camera(), visit()))
    np.testing.assert_allclose(seen.missing_e[FIELD], 4 * 20 * 28 * 1000 * 0.4)
    assert not np.any(seen.charge.data[FIELD])
    words = np.asarray(law({"a": sky}, camera(), [visit()]).pixels.status)
    assert np.all(words & SOURCE_LEFT_OUT) and not np.any(is_unknown(words))


def test_an_exposure_knows_the_track_of_a_star_behind_its_target():
    """Fails if the track has another date or telescope than the frame.

    By hand the target goes one way and what is behind it the other. The track holds
    the parallax of the date, so a place that was seen on it is a trial place plus the
    track. A telescope that is nowhere, or not on that date, has no track.
    """
    empty, obs = {"a": scene(stars=())}, camera()
    for day in (0.0, 120.0):
        ready = prepare(empty, obs, visit(day=day))
        trial = places(0.0) - np.array([0.05, 0.02])
        due = places(day + 500.0 / DAY_S)
        np.testing.assert_allclose(trial + ready.background_track(), due, atol=1e-12)
    moved = ready.background_track(pm_mas_per_yr=(10.0, 0.0), parallax_mas=0.0)
    still = np.asarray(ready.background_track())
    own = [0.01 * (120.0 + 500.0 / DAY_S) / 365.25, 0.0]
    np.testing.assert_allclose(moved - still, own, atol=1e-12)
    with pytest.raises(ValueError, match="GeocentricObserver"):
        prepare(empty, camera(observer=None), visit()).background_track()
    days, there = jnp.arange(5.0), jnp.ones((5, 3))
    short = PrecomputedObserver(days, there, epoch=Epoch(2466154.5))
    late = prepare(empty, camera(observer=short), visit(day=9.0))
    with pytest.raises(ValueError, match="outside the observer's trajectory"):
        late.background_track()
    dateless = prepare({"a": scene(stars=(), epoch=0.0)}, obs, visit())
    with pytest.raises(ValueError, match="no date"):
        dateless.background_track()


def test_a_field_needs_a_place_and_a_date():
    """Fails if a parallax is made up, or if a scene without a field is refused."""
    one, sky = visit(), {"a": scene()}
    with pytest.raises(ValueError, match="GeocentricObserver"):
        prepare(sky, camera(observer=None), one)
    prepare({"a": scene(stars=())}, camera(observer=None), one)
    with pytest.raises(ValueError, match="no date"):
        prepare({"a": scene(epoch=0.0)}, camera(), one)
    days = jnp.arange(5.0)
    short = PrecomputedObserver(days, jnp.ones((5, 3)), epoch=Epoch(2466154.5))
    prepare(sky, camera(observer=short), one)
    with pytest.raises(ValueError, match="outside the observer's trajectory"):
        prepare(sky, camera(observer=short), visit(day=9.0))
    with pytest.raises(TypeError, match="observer must be of type"):
        Telescope(1.0, observer="L2")


@vv.case("joint-likelihood", "uncertainty-quantification")
@pytest.mark.parametrize(
    "drift",
    [
        pytest.param(False, marks=pytest.mark.medium(reason="400 visits drawn")),
        pytest.param(True, marks=pytest.mark.slow(reason="400 visits in a drift")),
    ],
)
def test_a_visit_quotes_the_right_errors_for_a_star_behind_a_planet(drift):
    """Fails if the law misses how the frames answer to the place or light of a star.

    The camera draws 400 visits of two dates. The law at the truth reads the light of
    the planet, and the light and place of the star. Each error over the quoted one has
    a scatter of 1 +- 0.035, and the four together a chi square of 4 +- 0.14. The bounds
    are four times that.
    """
    # With a drift the toy adds up extended light point by point, so there is none.
    parts = dict(dust=False) if drift else dict(galaxy=0.2)
    sky = {"a": scene(stars=(0.1,), contrast=1e-4, **parts)}
    optics = ToyCoronagraph(
        BAND, 6.0, 8.0 * LOD, stop=0.6, order=28, wavefront_nm=(0.0, 4.0, 6.0)
    )
    obs = camera(drift=drift, optics=optics, npix=12, order=2)
    plan = FramePlan(100.0, 5)
    visits = [visit("first", plan=plan), visit("second", 40.0, 25.0, plan=plan)]

    def star(sky):
        return sky["a"].field_sources

    shared = [
        Shared("planet", lambda sky, _: sky["a"].planets[0].flux_scale, 1.0),
        Shared("light", lambda sky, _: star(sky).spectrum.flux_scale, 1.0),
        Shared("east", lambda sky, _: star(sky).east_arcsec, LOD),
        Shared("north", lambda sky, _: star(sky).north_arcsec, LOD),
    ]

    @eqx.filter_jit
    def scores(keys):
        joint = law(sky, obs, visits, settled(sky, obs, shared))

        def one(key):
            frames = simulate(sky, obs, visits, key, windows=2)
            belief = joint.given(frames)[0].belief
            return belief.mean[:4], belief.root[:4] @ belief.root[:4].T

        return *jax.lax.map(one, keys, batch_size=16), joint.belief.mean[:4]

    means, covariance, truth = scores(jax.random.split(jax.random.key(0), 400))
    covariance = np.asarray(covariance[0])
    away = np.asarray(means - truth)
    width = np.sqrt(np.diag(covariance))
    assert np.all(width[:2] < 0.2) and np.all(width[2:] < 0.2 * LOD)
    scatter = np.sqrt(np.mean((away / width) ** 2, axis=0))
    np.testing.assert_allclose(scatter, 1.0, atol=0.14)
    together = np.mean(np.sum(away * np.linalg.solve(covariance, away.T).T, axis=1))
    np.testing.assert_allclose(together, 4.0, atol=0.57)
