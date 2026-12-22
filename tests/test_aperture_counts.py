"""Sums under an aperture against images, drawn frames and calculations by hand."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad
from hwoutils.status import (
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
)
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import (
    Detector,
    FramePlan,
    Pointing,
    PostProcessing,
    Rates,
    exposure_time,
)
from optixstuff.aperture_table import IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Image, Wavefront
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.disk import AYOExozodi
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

from coronagraphoto.aperture_counts import (
    BACKGROUND,
    HIDDEN,
    TOO_FAINT,
    Counts,
    Subtraction,
    counts,
    counts_of,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from tests.test_observation import Spot as GaussianDust

pytestmark = pytest.mark.float64_only(reason="light over ten decades in one sum")
BAND = Band(500.0, 550.0)
RULE = BandRule.from_band(BAND, order=2)
FRAME = Frame(525.0, 6.5, "circumscribed")
LOD = float(FRAME.lod_to_arcsec(525.0))
PIXEL = LOD / 2
CIRCLE = Circular(0.7)
CELLS = PixelGrid.regular((25, 25), 0.4 * LOD, "arcsec")
DIAMETERS = np.array([0.0, 0.05, 0.1, 0.15]) * LOD
ROLL = 20.0
PLAN = FramePlan(100.0, 36)
PERFECT = Subtraction(star=0.0, basis="nothing is left, to test the photon noise")
FLUX = jnp.array([3e-3, 2e-3])


class Spot(AbstractOptics):
    """A Gaussian spot that grows with wavelength, behind a mask with a closed form.

    A point at a distance r keeps a share ``1 - exp(-(r / hole)**4)`` of ``top``. The
    star leaves a wide halo that grows with its area.
    """

    support: None = None
    top: float = 0.6
    hole_lod: float = 1.5
    sigma_lod: float = 0.4

    def cells(self, grid):
        """Cells of 0.4 lambda/D, which a read between them needs."""
        return CELLS

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """One spot for a point, and a halo for the star."""
        x, y = grid.coordinates()
        shift = jnp.zeros(2) if pose is None else pose.shift_arcsec
        x, y = (x - shift[0]) / LOD, (y - shift[1]) / LOD
        at = jnp.asarray(offset_arcsec) / LOD
        sigma = self.sigma_lod * jnp.asarray(nodes_nm)[:, None, None] / 525.0
        if diameter_arcsec is None:
            passed = -jnp.expm1(-((at @ at / self.hole_lod**2) ** 2))
        else:
            passed = 1e-10 + 1e-7 * (diameter_arcsec / LOD) ** 2
            sigma = 4 * sigma
        distance = (x - at[0]) ** 2 + (y - at[1]) ** 2
        data = jnp.exp(-distance / (2 * sigma**2)) / (2 * jnp.pi * sigma**2 * LOD**2)
        words = jnp.zeros(grid.shape, jnp.int32)
        return Image(
            self.top * passed * data, words, grid, ("node",), "density", 1.7 / LOD
        )


def scene(axes_AU=(0.36, 0.55), diameter_lod=0.13, valid=None, dust=3.0, star=3e6):
    """Planets on tilted circles about a star at 10 pc, dust and local sky."""
    count, span = len(axes_AU), [450.0, 600.0]
    model = GridPhysicalModel(
        jnp.linspace(*span, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((count, 4, 3), 2e-9),
    )
    return Scene.from_classical(
        FlatStar(star, diameter_lod * LOD),
        Planet(jnp.ones(count), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.asarray(axes_AU),
        e=0.0,
        i_rad=0.4,
        W_rad=0.3,
        w_rad=0.0,
        M0_rad=5.2,
        valid=valid,
        disk=AYOExozodi(dust, inner_radius_AU=0.1),
        local_zodi=PrecomputedZodi(span, jnp.full(2, 0.3 / arcsec2rad**2)),
    )


def chip(size=17, oversample=2, **parts):
    """An array with every kind of noise that a sum has to carry."""
    parts = {
        "qe": 0.8,
        "dark_current_e_per_pixel_s": 3e-3,
        "clock_induced_charge_e_per_pixel_frame": 1e-2,
        "read_noise_e_rms": 1.5,
        "excess_noise_factor_sq": 1.3,
        **parts,
    }
    hardware = Hardware(pixel_scale_arcsec=PIXEL, shape=(size, size), **parts)
    return IntegratingDetector(hardware, oversample, offset_e=3.0)


def camera(optics=None, detector=None, rule=RULE, **parts):
    """One instrument that passes half of the light."""
    gain = Transmission([500.0, 550.0], [0.4, 0.6])
    instrument = Instrument(
        Spot() if optics is None else optics, "chip", rule, gain, **parts
    )
    detector = chip() if detector is None else detector
    return Observatory(Telescope(30.0), {"chip": detector}, {"cam": instrument})


def visit(**parts):
    """One exposure of one hour."""
    parts = {"pointing": Pointing(ROLL), "plan": PLAN, **parts}
    return Exposure("one", target="a", instrument="cam", start_s=0.0, **parts)


def lattice(x_lod=1.6, y_lod=0.6, count=13, steps=8):
    """Places around one pixel, on a grid that has the axis on one of its points."""
    step = PIXEL / steps
    center = (-round(x_lod * LOD / step), -round(y_lod * LOD / step))
    return PixelGrid.regular((count, count), step, "arcsec", center=center, frame=FRAME)


def places(grid, count=10):
    """Random places that a lattice can read, east and north of the star."""
    at = np.random.default_rng(0).uniform(1.01, grid.shape[0] - 2.01, (count, 2))
    x, y = grid.pixel_to_unit(*at.T)
    return jnp.stack(SkyOrientation(ROLL, -1).detector_to_sky(x, y), axis=-1)


@pytest.fixture(scope="module")
def survey():
    """The spot reduced to sums around one pixel."""
    return reduce_to_apertures(camera(), "cam", CIRCLE, lattice(), DIAMETERS)


@pytest.fixture(scope="module")
def coupled():
    """A camera whose pixels leak into each other, and its sums.

    The recorded pixels are a window in the array, so neighbors outside feed them.
    """
    leak = InterpixelCapacitance([[0.02, 0.0, 0.03]])
    detector = IntegratingDetector(
        chip(21, ipc=leak).hardware, 2, origin_yx=(2, 2), shape=(17, 17), offset_e=3.0
    )
    cam = camera(detector=detector)
    return cam, reduce_to_apertures(cam, "cam", CIRCLE, lattice(), DIAMETERS)


def compare(table, cam, at, planet_atol):
    """Compare all sums of a table with those of the image, in light and in noise."""

    @eqx.filter_jit
    def read(observatory, sky, x, **options):
        return counts(sky, observatory, visit(), x, PERFECT, **options)

    for diameter_lod in (0.03, 0.13):
        sky = {"a": scene(diameter_lod=diameter_lod)}
        ours = [read(table, sky, x) for x in at]
        images = [read(cam, sky, x, aperture=CIRCLE, frame=FRAME) for x in at]
        ours, image = (
            jax.tree.map(lambda *x: jnp.stack(x), *y) for y in (ours, images)
        )
        np.testing.assert_array_equal(ours.status, 0)
        np.testing.assert_array_equal(image.status, 0)
        for i, name in enumerate(BACKGROUND):
            own, truth = ours.background[..., i], image.background[..., i]
            most = planet_atol if name == "planets" else 5e-3
            np.testing.assert_allclose(
                own, truth, rtol=0, atol=most * float(truth.max()), err_msg=name
            )
        np.testing.assert_allclose(ours.gain, image.gain, rtol=5e-3)
        np.testing.assert_allclose(ours.read, image.read, rtol=2e-2)


@vv.case("aperture-sums", "code-verification")
def test_a_table_gives_the_sums_of_the_image(survey):
    """Fails if a part of the light, a node, a row or a place is read wrongly.

    The image is the camera's, and the bounds are those of a lattice with 8 steps per
    pixel. The other planets are read between cells of 0.4 lambda/D, to 3 percent of
    their largest light.
    """
    compare(survey, camera(), places(lattice()), planet_atol=3e-2)


@vv.case("aperture-sums", "code-verification")
def test_a_table_is_exact_at_the_points_of_its_lattice(coupled):
    """Fails if a window around an aperture cuts off a weight, with coupled pixels.

    Nothing is interpolated in place, and the diameter is one of the table. Another
    planet still is, between cells. The cells hold no light below a millionth of the
    largest.
    """
    cam, table = coupled
    sky, points = {"a": scene(diameter_lod=0.1)}, lattice()
    for column, row in ((3, 8), (6, 6), (9, 2)):
        x, y = points.pixel_to_unit(column, row)
        at = jnp.stack(SkyOrientation(ROLL, -1).detector_to_sky(x, y))
        ours = counts(sky, table, visit(), at, PERFECT)
        image = counts(sky, cam, visit(), at, PERFECT, aperture=CIRCLE, frame=FRAME)
        for name in ("gain", "read"):
            np.testing.assert_allclose(
                getattr(ours, name), getattr(image, name), rtol=1e-9, err_msg=name
            )
        parts = np.array([BACKGROUND.index(n) for n in BACKGROUND if n != "planets"])
        np.testing.assert_allclose(
            ours.background[:, parts], image.background[:, parts], rtol=1e-6
        )


@vv.case("aperture-sums", "code-verification")
@pytest.mark.medium(reason="a coronagraph propagated for every cell of a disk")
@pytest.mark.parametrize("kind", ["toy", "vortex"])
def test_a_coronagraph_table_gives_the_sums_of_the_image(kind):
    """Fails if the transpose of a propagation is not that of the camera's image."""
    if kind == "toy":

        class Toy(ToyCoronagraph):
            def cells(self, grid):
                return CELLS

        optics = Toy(BAND, 6.5, 12 * LOD, stop=0.75, order=36)
    else:
        optics = vortex()
    cam = camera(optics, chip(13), BandRule.from_band(BAND, order=1))
    table = reduce_to_apertures(cam, "cam", CIRCLE, lattice(), DIAMETERS)
    compare(table, cam, places(lattice(), 4), planet_atol=3e-2)


def vortex():
    """A live vortex and its stop, on few pupil samples."""
    from physicaloptix.core import Field, PlaneKind
    from physicaloptix.elements import MultiScaleVortex, SampledOptic
    from physicaloptix.live import LiveOptics
    from physicaloptix.path import OpticalPath, Stage

    pupil = PixelGrid.pupil(32)
    radius = pupil.radius()

    def round_edge(edge):
        return jax.nn.sigmoid(96 * (edge - radius)) * (radius < 0.5)

    stop = SampledOptic(round_edge(0.38), pupil, PlaneKind.PUPIL)
    mask = MultiScaleVortex.build(6, 32, q=8, window_size=4)
    path = OpticalPath((Stage("mask", mask), Stage("stop", stop)))
    entrance = Field(round_edge(0.47), pupil, PlaneKind.PUPIL)
    return LiveOptics(entrance, path, BAND, 6.5)


@vv.case("aperture-sums", "code-verification")
@pytest.mark.medium(reason="20,000 coadds, drawn electron by electron in each pixel")
@pytest.mark.parametrize("kind", ["plain", "coupled"])
def test_the_variance_is_the_scatter_of_drawn_frames(kind, request):
    """Fails if a noise is missing, counted twice, or has the wrong power of time.

    10,000 visits. Each has a frame of a planet and all the rest, and half that time on
    a reference star. The starlight of a visit is off by 15 percent, one standard
    deviation. Poisson electrons are drawn in every pixel before its neighbors are
    coupled. The scatter of 10,000 draws is known to 1.4 percent of the variance, one
    standard deviation, and four are allowed.
    """
    if kind == "plain":
        cam, table = camera(), request.getfixturevalue("survey")
    else:
        cam, table = request.getfixturevalue("coupled")
    detector = cam.detectors["chip"]
    left = Subtraction(star=0.15, reference_share=1 / 3, basis="set by this test")
    lone = scene()
    others = eqx.tree_at(lambda s: s.valid, lone, jnp.array([False, True]))
    ready = prepare({"a": lone}, cam, visit())
    seen = sources(lone, RULE, ready.start_s, ready.stop_s)
    at, flux = seen.offset_arcsec[1], seen.flux[1]
    x, y = SkyOrientation(ROLL, -1).sky_to_detector(*at)
    assert 1.6 < x / LOD < 2.4 and 0.6 < y / LOD < 1.4

    light, plan = collect(ready).charge.data, ready.plan
    excess = detector.hardware.excess_noise_factor_sq
    dark = detector.dark_charge(plan)
    weights = CIRCLE.weights_on(
        replace(detector.grid, frame=FRAME),
        jnp.stack(detector.grid.unit_to_pixel(x, y)),
        wavelength_nm=525.0,
    ).weights

    def total(key, mean, frames):
        """Draw the weighted sum of one coadd whose pixels have a mean charge."""
        of_charge, of_read = jax.random.split(key)
        of_charge, of_gain = jax.random.split(of_charge)
        electrons = jax.random.poisson(of_charge, mean).astype(float)
        # The excess noise is that of a gain that differs from electron to electron.
        spread = jnp.sqrt((excess - 1) * electrons)
        charge = electrons + spread * jax.random.normal(of_gain, mean.shape)
        record = detector.read_out(charge - dark, plan)
        noise = 1.5 * jnp.sqrt(frames) * jax.random.normal(of_read, record.shape)
        return jnp.sum(weights * (record + noise))

    def draw(key):
        keys = jax.random.split(key, 3)
        star = light[0] * (1 + 0.15 * jax.random.normal(keys[0]))
        ours = total(keys[1], star + light[1:].sum(0) + dark, 36.0)
        reference = total(keys[2], (light[0] + light[3] + dark) / 2, 18.0)
        return ours, reference

    ours, reference = jax.lax.map(
        draw, jax.random.split(jax.random.key(0), 10_000), batch_size=500
    )
    for observatory, options in (
        (table, {}),
        (cam, {"aperture": CIRCLE, "frame": FRAME}),
    ):
        got = counts({"a": others}, observatory, visit(), at, left, **options)
        signal, variance = got.moments(flux, got.live_time_s)
        scatter = np.var(ours - 2 * reference, ddof=1)
        np.testing.assert_allclose(variance, scatter, rtol=4 * np.sqrt(2 / 1e4))
        # The parts matter only if each is a good share of the whole.
        lasting = (0.15 * got.background[0, 0]) ** 2
        assert 0.1 < lasting / variance < 0.9
        expected = signal + got.background[0].sum() + 3.0 * weights.sum()
        np.testing.assert_allclose(
            np.mean(ours),
            expected,
            rtol=5e-3 + 4 * float(jnp.std(ours) / expected) / 100,
        )


def by_hand(left=PERFECT, **changes):
    """Sums with round numbers: 100 electrons of planet per unit flux in 100 s."""
    parts = {
        "background": jnp.array([[50.0, 5.0, 200.0, 40.0, 5.0], [40.0, 4, 160, 32, 4]]),
        "gain": jnp.array([[60.0, 40.0], [48.0, 32.0]]),
        "read": jnp.array([3.0, 80.0]),
        "best_gain": jnp.array([[600.0, 400.0], [480.0, 320.0]]),
        "live_time_s": jnp.array(100.0),
        "status": jnp.array(0, jnp.int32),
    }
    return Counts(**{**parts, **changes}, subtraction=left)


@vv.case("exposure-time", "code-verification")
def test_the_time_agrees_with_the_older_calculator_and_solves_its_equation():
    """Fails if a term has another power of time than in ``optixstuff.exposure_time``.

    A reference of half the visit that shows the whole system doubles each background,
    as the factor of two there. A clean reference star adds no noise of a disk.
    """
    flux = jnp.array([0.3, 0.2])
    for star, disk, share in ((0.0, 0.0, 0.0), (0.02, 0.005, 0.5), (0.03, 0.0, 0.25)):
        left = Subtraction(
            star=star,
            disk=disk,
            reference_share=share,
            reference_system=1,
            basis="test",
        )
        got = by_hand(left, status=jnp.array(SOURCE_LEFT_OUT, jnp.int32))

        def rates(row, variance=None, got=got):
            star, planets, disk, sky, _ = got.background[row, :, None] / 100
            own = (got.gain[row] @ flux)[None] / 100
            return Rates(
                (BAND,),
                "electron",
                planet=own,
                star_leakage=star,
                local_zodi=sky,
                exozodi=disk,
                field_sources=planets,
                n_pix=jnp.array([[45.0, 40.0][row]]),
                variance=variance,
            )

        # 9 pixels hold 5 electrons of dark, and 8 squared weights the 4 of its noise.
        older = exposure_time(
            rates(0, rates(1)),
            Detector(
                pixel_scale_arcsec=1.0,
                shape=(5, 5),
                dark_current_e_per_pixel_s=1e-3,
                read_noise_e_rms=1.0,
            ),
            7.0,
            frame_time_s=50.0,
            post_processing=PostProcessing(
                star, disk, background_variance_factor=1 / share if share else 1.0
            ),
        )
        time = got.exposure_time_s(flux, 7.0)
        np.testing.assert_allclose(time, older.time_s[0], rtol=float(ulps(64, 1.0)))
        np.testing.assert_allclose(got.snr(flux, time), 7.0, rtol=float(ulps(64, 1.0)))
    clean = replace(got, subtraction=replace(left, reference_system=jnp.array(0.0)))
    _, less = clean.moments(flux, 100.0)
    _, more = got.moments(flux, 100.0)
    np.testing.assert_allclose(more - less, 3 * (160.0 + 4), rtol=1e-12)


@vv.case("exposure-time", "code-verification")
def test_a_planet_that_is_not_seen_says_why():
    """Fails if two reasons share an answer, or an unknown place looks like a faint one.

    Starlight that stays is 5 electrons in 100 s. The planet gives 30, so its ratio ends
    at 6. At the best place it gives 300.
    """
    left = Subtraction(star=0.1, basis="set by this test")
    got, flux = by_hand(left), jnp.array([0.3, 0.3])
    reach = float(got.exposure_time_s(flux, 5.0))
    unknown = by_hand(left, status=jnp.array(SOURCE_UNKNOWN, jnp.int32))
    for sums, faintness, snr, longest_s, time, word in (
        (got, 1.0, 5.0, np.inf, reach, 0),
        (got, 1.0, 5.0, 0.9 * reach, reach, HIDDEN),
        (got, 1.0, 6.0, np.inf, np.inf, HIDDEN),
        (got, 0.1, 6.0, np.inf, np.inf, TOO_FAINT),
        (got, 0.0, 6.0, np.inf, np.inf, TOO_FAINT),
        (unknown, 1.0, 5.0, np.inf, np.nan, SOURCE_UNKNOWN),
    ):
        answer = sums.exposure_time_s(flux * faintness, snr)
        np.testing.assert_allclose(answer, time, rtol=1e-12)
        assert sums.reason(flux * faintness, snr, longest_s) == word
    assert got.snr(flux, 0.0) == 0 and got.snr(flux, 1e12) < 6
    assert np.isnan(unknown.snr(flux, 10.0))
    assert np.isnan(got.exposure_time_s(flux * jnp.nan, 5.0))
    with pytest.raises(ValueError, match="mask is clear"):
        replace(got, best_gain=None).reason(flux, 5.0)
    with pytest.raises(ValueError, match="basis"):
        Subtraction(star=0.1, basis=" ")


@vv.case("aperture-sums", "code-verification")
def test_what_a_table_cannot_follow_is_marked_or_refused(survey):
    """Fails if a table answers for a place, a star or a mirror that it lacks."""
    sky, (here, *_) = {"a": scene()}, places(lattice())

    def words(sky=sky, at=here, observatory=survey, **parts):
        got = counts(sky, observatory, visit(**parts), at, PERFECT)
        slopes = jax.grad(lambda x: counts(sky, survey, visit(), x, PERFECT).gain.sum())
        assert np.isfinite(got.background).all() and np.isfinite(slopes(at)).all()
        return got.status

    assert words() == 0
    assert words(at=3 * here) & SOURCE_UNKNOWN
    assert words(at=here * jnp.nan) & SOURCE_UNKNOWN
    assert words({"a": scene(diameter_lod=0.16)}) == SOURCE_UNKNOWN
    # A pointing that takes the star off the axis of the table.
    assert words(pointing=Pointing(ROLL, [0.1, 0.0])) == SOURCE_UNKNOWN
    # A giant beyond the cells is left out, and an absent one is not there.
    wide = (0.36, 20.0)
    assert words({"a": scene(wide)}) == SOURCE_LEFT_OUT
    assert words({"a": scene(wide, valid=jnp.array([True, False]))}) == 0

    def refuse(match, observatory=survey, options=None, **parts):
        with pytest.raises(ValueError, match=match):
            counts(sky, observatory, visit(**parts), here, PERFECT, **(options or {}))

    refuse("roll changes", pointing=Pointing(ROLL, roll_stop_deg=30.0))
    refuse("command", command=Wavefront(("tip",), [1.0]))
    refuse("noise of its own", noise=lambda detector, charge_e, plan: None)
    refuse("own aperture", options={"aperture": CIRCLE})
    refuse("only a table", camera(), {"diameter_m": 6.5})
    refuse("Circular", camera(), {"aperture": IdealCircle(0.7), "frame": FRAME})
    mapped = chip(dark_current_e_per_pixel_s=np.full((17, 17), 1e-3))
    refuse("map", eqx.tree_at(lambda o: o.detectors["chip"], survey, mapped))
    bare = replace(survey.instruments["cam"].optics, disk=None, cells=None)
    refuse("no cells", eqx.tree_at(lambda o: o.instruments["cam"].optics, survey, bare))
    with pytest.raises(ValueError, match="sums already"):
        reduce_to_apertures(survey, "cam", CIRCLE, lattice(), DIAMETERS)


@vv.case("aperture-sums", "code-verification")
def test_a_circle_at_the_edge_of_the_array_is_unknown():
    """Fails if light beyond the last pixel is counted as dark."""
    # The array ends at 4.25 lambda/D.
    cam = camera()
    edge = lattice(3.4, 0.6, count=6, steps=4)
    table = reduce_to_apertures(cam, "cam", CIRCLE, edge, DIAMETERS)
    x = np.asarray(edge.coordinates()[0]) / LOD
    words = np.asarray(table.instruments["cam"].optics.status)
    np.testing.assert_array_equal(words, np.where(x + 0.7 > 4.25, PIXEL_UNKNOWN, 0))


@vv.case("aperture-sums", "code-verification")
def test_a_larger_telescope_and_a_narrower_band(survey):
    """Fails if an angle, an area or a weight does not follow the diameter or the edges.

    A telescope 1.25 times as wide has pixels, spot and halo smaller by that factor. It
    is built as such for the image, and the table only gets a number. The half of the
    band has a rule of its own for the image.
    """
    # The dust has a size of its own: one that falls as 1/r^2 looks the same enlarged.
    dust = GaussianDust(jnp.array(1.0), 0.06)
    system = eqx.tree_at(lambda s: s.disk, scene(diameter_lod=0.1), dust)
    wide, sky = 1.25, {"a": system}
    lod = LOD / wide

    class Smaller(Spot):
        def columns(self, offset, diameter, nodes, grid, wavefront=None, pose=None):
            unit = replace(
                grid, basis=tuple(tuple(b * wide for b in r) for r in grid.basis)
            )
            diameter = None if diameter is None else diameter * wide
            image = super().columns(offset * wide, diameter, nodes, unit)
            return Image(
                image.data * wide**2,
                image.status,
                grid,
                ("node",),
                "density",
                1.7 / lod,
            )

        def cells(self, grid):
            return PixelGrid.regular((25, 25), 0.4 * lod, "arcsec")

    hardware = Hardware(
        pixel_scale_arcsec=PIXEL / wide, shape=(17, 17), qe=0.8,
        dark_current_e_per_pixel_s=3e-3, clock_induced_charge_e_per_pixel_frame=1e-2,
        read_noise_e_rms=1.5, excess_noise_factor_sq=1.3,
    )  # fmt: skip
    detector = IntegratingDetector(hardware, 2, offset_e=3.0)
    larger = camera(Smaller(), detector)
    larger = eqx.tree_at(lambda o: o.telescope.area_m2, larger, jnp.array(30 * wide**2))
    here = places(lattice())[0] / wide
    frame = Frame(525.0, 6.5 * wide, "circumscribed")
    image = counts(sky, larger, visit(), here, PERFECT, aperture=CIRCLE, frame=frame)
    table = counts(sky, survey, visit(), here, PERFECT, diameter_m=6.5 * wide)
    np.testing.assert_allclose(table.gain, image.gain, rtol=5e-3)
    np.testing.assert_allclose(
        table.background[:, [0, 2, 3, 4]], image.background[:, [0, 2, 3, 4]], rtol=1e-2
    )

    here, half = places(lattice())[0], Band(500.0, 525.0)
    narrow = camera(rule=BandRule.from_band(half, order=2))
    image = counts(sky, narrow, visit(), here, PERFECT, aperture=CIRCLE, frame=FRAME)
    table = counts(sky, survey, visit(), here, PERFECT, band_nm=(500.0, 525.0))
    np.testing.assert_allclose(table.gain.sum(1), image.gain.sum(1), rtol=1e-2)
    np.testing.assert_allclose(
        table.background[0, :4], image.background[0, :4], rtol=2e-2
    )


@vv.case("exposure-time", "code-verification")
def test_the_time_has_a_derivative_in_everything_that_a_study_varies(survey):
    """Central differences in ten inputs, scaled to order one, through a whole time.

    Fails if an input is a fixed number of the program, or its slope is wrong.
    """
    left = Subtraction(star=0.01, reference_share=0.3, basis="set by this test")
    here, base = places(lattice())[0], scene()

    def log_time(p):
        sky = eqx.tree_at(
            lambda s: (s.disk.flux_scale, s.star.flux_scale), base, (p[4], p[5])
        )
        observatory = eqx.tree_at(
            lambda o: (
                o.instruments["cam"].gain.transmission,
                o.detectors["chip"].hardware.dark_current_e_per_pixel_s,
                o.detectors["chip"].hardware.read_noise_e_rms,
            ),
            survey,
            (p[2] * jnp.array([0.4, 0.6]), p[3] * 3e-3, p[6] * 1.5),
        )
        got = counts(
            {"a": sky},
            observatory,
            visit(),
            here * p[:2],
            left,
            diameter_m=6.5 * p[7],
            band_nm=(500.0 + 5 * p[8], 550.0 - 5 * p[9]),
        )
        return jnp.log(got.exposure_time_s(FLUX * p[10], 5.0))

    p = jnp.ones(11)
    assert jnp.all(jnp.abs(jax.jit(jax.grad(log_time))(p)) > 1e-6)
    check_grads(jax.jit(log_time), (p,), order=1, eps=1e-5, atol=1e-6, rtol=1e-6)


@vv.case("exposure-time", "code-verification")
def test_one_program_serves_a_survey(survey):
    """Fails if a star, a size, a band or a place compiles again, or maps wrongly.

    Twenty stars with five places each, of one telescope after the other.
    """
    stars = [scene(diameter_lod=0.05 + i / 200, dust=1.0 + i) for i in range(20)]
    ready = [prepare({"a": star}, survey, visit()) for star in stars]
    at = places(lattice(), 5)

    def times(ready, at, diameter_m, band_nm):
        def one(at):
            got = counts_of(ready, at, PERFECT, diameter_m=diameter_m, band_nm=band_nm)
            return got.exposure_time_s(FLUX, 7.0)

        return jax.vmap(one)(at)

    size, band = 6.5 + 0.01 * jnp.arange(20), jnp.linspace(500.0, 510.0, 20)
    edges = jnp.stack((band, band + 30), axis=1)
    once = eqx.filter_jit(eqx.debug.assert_max_traces(max_traces=1)(times))
    single = jnp.stack(
        [once(one, at, size[i], edges[i]) for i, one in enumerate(ready)]
    )
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *ready)
    mapped = eqx.filter_jit(eqx.filter_vmap(times, in_axes=(0, None, 0, 0)))(
        stacked, at, size, edges
    )
    np.testing.assert_allclose(mapped, single, rtol=1e-12)
    assert np.unique(single).size == single.size


@vv.case("aperture-sums", "code-verification")
def test_a_counting_detector_is_read_at_the_light_of_the_sum(survey):
    """Fails if frames that count twice are counted, or the threshold is left out.

    At 0.3 electrons per pixel and frame a fifth of the light is lost to pairs. The
    table reads one even light under the aperture, and the image every pixel by itself.
    The dust here is nearly even.
    """
    hardware = chip(excess_noise_factor_sq=1.0, read_noise_e_rms=60.0).hardware
    counter = CountingDetector(hardware, 2, em_gain=1000.0, threshold_e=300.0)
    alone = scene(diameter_lod=0.02, valid=jnp.zeros(2, bool), star=3e5)
    sky, plan = {"a": alone}, FramePlan(10.0, 360)
    table, image = (
        Observatory(o.telescope, {"chip": counter}, o.instruments)
        for o in (survey, camera())
    )
    at = places(lattice(), 5)
    ours = jax.vmap(lambda x: counts(sky, table, visit(plan=plan), x, PERFECT))(at)
    options = {"aperture": CIRCLE, "frame": FRAME}
    truth = jax.lax.map(
        lambda x: counts(sky, image, visit(plan=plan), x, PERFECT, **options), at
    )
    linear = jax.vmap(lambda x: counts(sky, survey, visit(plan=plan), x, PERFECT))(at)
    np.testing.assert_allclose(ours.gain[:, 0], truth.gain[:, 0], rtol=5e-3)
    np.testing.assert_allclose(
        ours.background.sum(-1) + ours.read,
        truth.background.sum(-1) + truth.read,
        rtol=0.02,
    )
    # The threshold alone keeps exp(-0.3) of the electrons, and pairs take the rest.
    kept = ours.gain[:, 0].sum(-1) / linear.gain[:, 0].sum(-1)
    assert np.all((kept > 0.57) & (kept < 0.62))


@vv.case("earth-twin", "solution-verification")
def test_an_earth_twin_by_hand():
    """Fails if a unit, an area or the reference is off by more than 2 percent.

    HIP 32439 at 500 nm as three calculators see it (Stark et al. 2025, Figs. 1 to 4,
    the AYO column), in electrons per second under a circle of 0.7 lambda/D without
    pixels. A second image doubles the background, and a floor of 2.72e-6 electrons/s
    stays. The disk is as bright everywhere as at the planet, as calculators take it.
    """
    lod, radius = 0.013105, 0.7 * 0.015867
    passed, core, leak = 9.54 / 16, 0.332, 3.77e-14 / lod**2
    sigma = radius / np.sqrt(-2 * np.log(1 - core / passed))

    class Published(AbstractOptics):
        support: None = None

        def cells(self, grid):
            return PixelGrid.regular((61, 61), 0.004, "arcsec")

        def columns(self, offset, diameter, nodes, grid, wavefront=None, pose=None):
            x, y = grid.coordinates()
            apart = (x - offset[0]) ** 2 + (y - offset[1]) ** 2
            spot = passed * jnp.exp(-apart / (2 * sigma**2)) / (2 * np.pi * sigma**2)
            data = spot if diameter is None else jnp.full(grid.shape, leak)
            words = jnp.zeros(grid.shape, jnp.int32)
            return Image(data, words, grid, (), "density", 4 / (2 * np.pi * sigma))

    band = Band(450.0, 550.0)
    hardware = Hardware(
        pixel_scale_arcsec=0.00655, shape=(41, 41), qe=0.9, survival_fraction=0.75,
        dark_current_e_per_pixel_s=3e-5, clock_induced_charge_e_per_pixel_frame=1.3e-3,
    )  # fmt: skip
    rule, gain = (
        BandRule.from_band(band, order=2),
        Transmission([450, 550], [0.532] * 2),
    )
    instrument = Instrument(Published(), "chip", rule, gain)
    detector = IntegratingDetector(hardware, 2)
    twin = Observatory(Telescope(42.7518), {"chip": detector}, {"cam": instrument})
    frame = Frame(500.0, 6.5, "inscribed")
    grid = PixelGrid.regular((5, 5), 0.002, "arcsec", center=(-35.0, 2.0), frame=frame)
    table = reduce_to_apertures(twin, "cam", IdealCircle(0.7), grid, [0.0, 1e-4, 1e-3])

    span = [440.0, 560.0]
    glow = PrecomputedZodi(span, jnp.full(2, (4.74e-6 + 5.28e-5) * 1e4 / arcsec2rad**2))
    star = scene((1.0,), 0.05, valid=jnp.zeros(1, bool), star=71.5e4)
    star = eqx.tree_at(lambda s: s.disk, star, None)
    sky = {"a": eqx.tree_at(lambda s: s.local_zodi, star, glow)}
    plan = FramePlan(3.79, 10_000)
    both = Subtraction(
        star=2.72e-6 / 9.39e-5, reference_share=0.5, reference_system=1.0,
        basis="noise floor of Stark et al. 2025, Table 2",
    )  # fmt: skip
    at = jnp.stack(SkyOrientation(ROLL, -1).detector_to_sky(0.0743, 0.0))
    got = counts(sky, table, visit(plan=plan), at, both)
    assert got.status == 0
    flux = jnp.full(2, 4.54e-5)
    signal, _ = got.moments(flux, 1.0)
    rates = got.background[0] / plan.live_time_s
    np.testing.assert_allclose(signal, 2.314e-2, rtol=0.02)
    np.testing.assert_allclose(rates[0], 9.35e-5, rtol=0.02)
    np.testing.assert_allclose(rates[3], 1.684e-2 + 1.876e-1, rtol=0.02)
    np.testing.assert_allclose(rates[4], 3.376e-3, rtol=0.02)
    np.testing.assert_allclose(got.exposure_time_s(flux, 7.0), 4.02e4, rtol=0.02)
