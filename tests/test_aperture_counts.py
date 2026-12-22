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
    HEAD_ACCURACY,
    HIDDEN,
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    TOO_FAINT,
    is_unknown,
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
from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Image, Pose
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.disk import AYOExozodi, ExovistaDisk
from skyscapes.light import background, sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import (
    FlatStar,
    LeinertZodi,
    Planet,
    PrecomputedZodi,
    Scene,
)

from coronagraphoto.aperture_counts import (
    Counts,
    Subtraction,
    collect_background,
    counts,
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
ROLL = 20.0
PLAN = FramePlan(100.0, 36)
PERFECT = Subtraction(star=0.0, basis="nothing is left, to test the photon noise")
FLUX = jnp.array([3e-3, 2e-3])


class Spot(AbstractOptics):
    """A Gaussian spot that grows with wavelength, behind a mask with a closed form.

    A point at a distance r keeps a share ``1 - exp(-(r / hole)**4)`` of ``top``. The
    star leaves a wide halo that grows with its area. A source beyond 20 lambda/D has no
    place, and nobody knows where its light goes.
    """

    support: None = None
    top: float = 0.6
    hole_lod: float = 1.5
    sigma_lod: float = 0.4

    def cells(self, grid):
        """Few cells, because each one is an image."""
        return PixelGrid.regular((21, 21), 0.8 * LOD, "arcsec")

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
        placed = at @ at < 20**2
        data = jnp.where(placed, self.top * passed * data, 0.0)
        words = self.mark_source(placed, offset_arcsec, diameter_arcsec, grid, pose)
        return Image(data, words, grid, ("node",), "density", 1.7 / LOD)


def scene(
    axes_AU=(0.36, 0.55), diameter_lod=0.13, valid=None, dust=3.0, star=3e6, **where
):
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
        **{
            "local_zodi": PrecomputedZodi(span, jnp.full(2, 0.3 / arcsec2rad**2)),
            **where,
        },
    )


def chip(size=17, kind=IntegratingDetector, window=None, **parts):
    """An array with every kind of noise that a sum has to carry."""
    own = {} if kind is CountingDetector else {"offset_e": 3.0}
    if kind is CountingDetector:
        own = {"em_gain": 1000.0, "threshold_e": 300.0}
        parts = {"excess_noise_factor_sq": 1.0, "read_noise_e_rms": 60.0, **parts}
    if window is not None:
        own |= {"origin_yx": window[:2], "shape": window[2:]}
    parts = {
        "qe": 0.8,
        "dark_current_e_per_pixel_s": 3e-3,
        "clock_induced_charge_e_per_pixel_frame": 1e-2,
        "read_noise_e_rms": 1.5,
        "excess_noise_factor_sq": 1.3,
        **parts,
    }
    hardware = Hardware(pixel_scale_arcsec=PIXEL, shape=(size, size), **parts)
    return kind(hardware, 2, **own)


def uneven(size, seed):
    """A map that scatters by a third about one, with a mean of one."""
    values = np.random.default_rng(seed).uniform(0.4, 1.6, (size, size))
    return values / values.mean()


LEAK = InterpixelCapacitance([[0.01, 0.02, 0.0], [0.02, 0.0, 0.03], [0.0, 0.01, 0.0]])
CHIPS = {
    "plain": chip,
    # The window ends one pixel from the edge of the array, whose pixels leak into it.
    "coupled": lambda: chip(19, window=(1, 1, 17, 17), ipc=LEAK),
    "maps": lambda: chip(
        dark_current_e_per_pixel_s=3e-3 * uneven(17, 1),
        clock_induced_charge_e_per_pixel_frame=1e-2 * uneven(17, 2),
        read_noise_e_rms=1.5 * uneven(17, 3),
        excess_noise_factor_sq=1 + 0.3 * uneven(17, 4),
        flat=uneven(17, 5),
        ipc=LEAK,
    ),
    "counting": lambda: chip(kind=CountingDetector),
}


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


def ready_for(cam=None, sky=None, **parts):
    """An exposure as numbers."""
    sky = {"a": scene() if sky is None else sky}
    return prepare(sky, camera() if cam is None else cam, visit(**parts))


def lattice(x_lod=1.6, y_lod=0.6, count=13, steps=8):
    """Places around one pixel, on a grid that has the axis on one of its points."""
    step = PIXEL / steps
    center = (-round(x_lod * LOD / step), -round(y_lod * LOD / step))
    return PixelGrid.regular((count, count), step, "arcsec", center=center, frame=FRAME)


def to_sky(x, y):
    """East and north of the star for a place on the detector."""
    return jnp.stack(SkyOrientation(ROLL, -1).detector_to_sky(x, y), axis=-1)


def places(grid, count=10):
    """Random places that a lattice can read, on the detector."""
    at = np.random.default_rng(0).uniform(1.01, grid.shape[0] - 2.01, (count, 2))
    return jnp.stack(grid.pixel_to_unit(*at.T), axis=-1)


@pytest.fixture(scope="module")
def table():
    """The light of a planet behind the spot, around one pixel."""
    return reduce_to_apertures(ready_for(), CIRCLE, lattice())


def moved(table, offsets):
    """The same light at the places of another lattice."""
    return ApertureTable(
        offsets, table.nodes_nm, table.source, table.status, table.aperture
    )


@eqx.filter_jit
def whole_image(ready, place):
    """Sum the camera's image, and that of a planet, under a circle on all pixels.

    The detector pulls the weights of the circle back by itself, at all of the charge.
    """
    instrument, detector, plan = ready.instrument, ready.detector, ready.plan
    center = place if instrument.pose is None else place + instrument.pose.shift_arcsec
    grid = replace(detector.grid, frame=FRAME)
    at = jnp.stack(grid.unit_to_pixel(*center))
    weights = CIRCLE.weights_on(grid, at, wavelength_nm=525.0).weights
    charge = collect(ready).charge.data
    _, on_charge, on_read = detector.pull_back(weights, charge.sum(0), plan)
    nodes = jnp.asarray(instrument.rule.nodes_nm)
    image = instrument.optics.columns(
        place, None, nodes, detector.cells(), None, instrument.pose
    )
    gain = jnp.einsum("ryx,qyx->rq", on_charge, detector.gather(image).data)
    electrons = instrument.response(ready.telescope, detector) * plan.live_time_s
    charge = jnp.concatenate((charge, detector.dark_charge(plan)[None]))
    terms = detector.read_terms(charge[:-1].sum(0), plan)
    return (
        jnp.einsum("ryx,cyx->rc", on_charge, charge),
        gain * electrons * instrument.rule.weights_nm,
        jnp.sum(on_read * terms, axis=(1, 2)),
        jnp.max(jnp.where(on_charge[0] != 0, charge[:-1].sum(0), 0)) / plan.n_frames,
    )


@vv.case("aperture-sums", "code-verification")
@pytest.mark.parametrize("kind", list(CHIPS))
def test_the_background_is_the_sum_of_the_image(kind):
    """Fails if a circle on a few pixels leaves out a weight, a leak, a map or a count.

    The reference weighs every pixel of the array. One place has another planet of the
    scene under its circle, one the edge of the mask where starlight is steep, and one
    the last pixels of the array. A rolled detector sits a little off the axis.
    """
    cam = camera(detector=CHIPS[kind](), pose=Pose([0.3 * PIXEL, -0.2 * PIXEL]))
    ready = ready_for(cam, scene(diameter_lod=0.1))
    around = collect_background(ready)
    table = reduce_to_apertures(ready, CIRCLE, lattice(count=4))
    for x_lod, y_lod in ((1.76, 0.83), (0.4, 0.2), (3.2, -3.1)):
        place = jnp.array([x_lod, y_lod]) * LOD
        # The table does not reach all of them, and its light is not what is tested.
        reads = moved(table, lattice(x_lod - 0.1, y_lod - 0.1, count=4))
        got = around.counts(reads, to_sky(*place), PERFECT)
        background, _, read, _ = whole_image(ready, place)
        assert got.status == 0
        np.testing.assert_allclose(got.background, background, rtol=1e-11)
        np.testing.assert_allclose(got.read, read, rtol=1e-11)


@vv.case("aperture-sums", "code-verification")
@pytest.mark.medium(reason="two coronagraphs, one of them propagated at every place")
@pytest.mark.parametrize("kind", ["spot", "toy", "vortex", "counting"])
def test_a_table_gives_the_light_of_a_planet(kind):
    """Fails if a node, a row or a place is read wrongly, or a count bends wrongly.

    Half a percent in light and two percent in noise are the bounds of a lattice with 8
    steps per pixel. The counting detector looks at the edge of the toy's mask, where a
    star of 0.1 lambda/D puts up to 0.17 electrons in a pixel and frame.
    """
    toy = ToyCoronagraph(BAND, 6.5, 12 * LOD, stop=0.75, order=36)
    optics = {"spot": Spot(), "vortex": vortex()}.get(kind, toy)
    alone = scene(diameter_lod=0.1, valid=jnp.zeros(2, bool))
    ready = ready_for(
        camera(optics, chip(13, CountingDetector) if kind == "counting" else chip(13)),
        eqx.tree_at(lambda s: s.disk, alone, None),
        plan=FramePlan(2.0, 1800),
    )
    table = reduce_to_apertures(ready, CIRCLE, lattice())
    around, fullest = collect_background(ready), []
    for place in places(lattice(), 5):
        got = around.counts(table, to_sky(*place), PERFECT)
        background, gain, read, most = whole_image(ready, place)
        fullest.append(most)
        assert got.status == 0
        np.testing.assert_allclose(got.gain[0], gain[0], rtol=5e-3)
        np.testing.assert_allclose(got.gain[1], gain[1], rtol=2e-2)
        exact = replace(got, background=background, gain=gain, read=read)
        np.testing.assert_allclose(
            got.exposure_time_s(FLUX, 7.0), exact.exposure_time_s(FLUX, 7.0), rtol=5e-3
        )
    if kind == "counting":
        assert 0.1 < max(fullest) < 0.2 and min(fullest) < 0.02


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
@pytest.mark.parametrize("kind", ["plain", "coupled", "counting"])
def test_the_variance_is_the_scatter_of_drawn_frames(kind):
    """Fails if a noise is missing, counted twice, or has the wrong power of time.

    10,000 visits. Each has a frame with the planet and all the rest, and half that time
    on a star without the system. The starlight of a visit is off by 15 percent, one
    standard deviation. The detector draws each frame. The scatter of 10,000 draws is
    known to 1.4 percent of the variance, one standard deviation, and four are allowed.
    """
    # A count bends with the light, so its frames are short and all light is faint.
    count = 3600 if kind == "counting" else 36
    plan, half = (FramePlan(3600 / count, n) for n in (count, count // 2))
    left = Subtraction(star=0.15, reference_share=1 / 3, basis="set by this test")
    cam = camera(detector=CHIPS[kind]())
    system = scene()
    if kind == "counting":
        system = scene(star=1e5, diameter_lod=0.5)
    ready = ready_for(cam, system, plan=plan)
    detector, table = ready.detector, reduce_to_apertures(ready, CIRCLE, lattice())
    got, flux = counts({"a": system}, cam, visit(plan=plan), 0, table, left)
    signal, variance = got.moments(flux, got.live_time_s)

    at = sources(system, RULE, ready.start_s, ready.stop_s).offset_arcsec[1]
    x, y = SkyOrientation(ROLL, -1).sky_to_detector(*at)
    grid = replace(detector.grid, frame=FRAME)
    weights = CIRCLE.weights_on(
        grid, jnp.stack(grid.unit_to_pixel(x, y)), wavelength_nm=525.0
    ).weights
    light = collect(ready).charge.data

    def draw(key):
        keys = jax.random.split(key, 3)
        star = light[0] * (1 + 0.15 * jax.random.normal(keys[0]))
        ours = detector.draw(keys[1], star + light[1:].sum(0), plan)
        reference = detector.draw(keys[2], (light[0] + light[3]) / 2, half)
        return jnp.sum(weights * ours), jnp.sum(weights * reference)

    ours, reference = jax.lax.map(
        draw, jax.random.split(jax.random.key(0), 10_000), batch_size=500
    )
    scatter = np.var(ours - 2 * reference, ddof=1)
    np.testing.assert_allclose(variance, scatter, rtol=4 * np.sqrt(2 / 1e4))
    lasting = (0.15 * got.background[0, 0]) ** 2
    assert 0.05 < lasting / variance < 0.9
    error = np.std(ours) / 100
    expected = signal + got.background[0].sum() + got.read[0]
    np.testing.assert_allclose(
        np.mean(ours), expected, rtol=0, atol=4 * error + 5e-3 * signal
    )


@vv.case("aperture-sums", "code-verification")
def test_the_planet_of_interest_is_no_background(table):
    """Fails if a planet is counted against itself, or another one is not.

    The first planet of the scene is under the aperture, the second beside it. Naming
    the first is the same as a scene without it, and a planet that is not in the scene
    sees both.
    """
    sky, others = scene(), scene(valid=jnp.array([False, True]))
    got, flux = counts({"a": sky}, camera(), visit(), 0, table, PERFECT)
    named = collect_background(ready_for(sky=sky), 0)
    at = named.offset_arcsec
    alone = collect_background(ready_for(sky=others)).counts(table, at, PERFECT)
    both = collect_background(ready_for(sky=sky)).counts(table, at, PERFECT)
    np.testing.assert_allclose(got.background, alone.background, rtol=1e-12)
    np.testing.assert_allclose(
        both.background[:, 1] - got.background[:, 1], got.gain @ flux, rtol=5e-3
    )
    seen = sources(sky, RULE, 0.0, 3600.0)
    # Read by two compiled programs, which may round their last digits differently.
    same = {"rtol": 16 * np.finfo(float).eps, "atol": 0}
    np.testing.assert_allclose(flux, seen.flux[1], **same)
    np.testing.assert_allclose(at, seen.offset_arcsec[1], **same)
    assert got.status == both.status == 0
    for wrong in (2, -1):
        with pytest.raises(ValueError, match="no planet"):
            collect_background(ready_for(sky=sky), wrong)


@vv.case("aperture-sums", "code-verification")
def test_a_place_that_cannot_be_counted_is_marked(table):
    """Fails if an unknown place has an answer, or its derivative is not finite."""
    around, here = collect_background(ready_for()), places(lattice())[0]

    def read(around, table, place):
        got = around.counts(table, to_sky(*place), PERFECT)
        gain = jax.grad(lambda x: around.counts(table, x, PERFECT).gain.sum())
        assert np.isfinite(got.background).all()
        assert np.isfinite(gain(to_sky(*place))).all()
        return got.status

    assert read(around, table, here) == 0
    assert read(around, table, 3 * here) & SOURCE_UNKNOWN
    assert read(around, table, here * jnp.nan) & SOURCE_UNKNOWN
    # The array ends at 4.25 lambda/D, so a circle around 3.55 just fits.
    edge = moved(table, lattice(3.2, 0.6))
    # A pixel beyond that feeds its neighbors is not recorded either.
    leaky = collect_background(ready_for(camera(detector=CHIPS["coupled"]())))
    for x_lod, word in ((3.54, 0), (3.56, PIXEL_UNKNOWN)):
        for one in (around, leaky):
            assert read(one, edge, jnp.array([x_lod, 0.9]) * LOD) == word
    # A pixel that the detector does not know, under the circle and beside it.
    for column, word in ((12, PIXEL_UNKNOWN), (15, 0)):
        bad = around.words.at[10, column].set(PIXEL_UNKNOWN)
        spoiled = eqx.tree_at(lambda a: a.words, around, bad)
        assert read(spoiled, table, here) == word
    counter = camera(detector=CHIPS["counting"]())
    flooded = collect_background(ready_for(counter, scene(star=3e10)))
    assert read(flooded, table, here) == HEAD_ACCURACY
    # A giant without a place spoils every sum but its own.
    wide = ready_for(sky=scene((0.36, 20.0)))
    assert read(collect_background(wide), table, here) & SOURCE_UNKNOWN
    assert read(collect_background(wide, 1), table, here) == 0


@vv.case("aperture-sums", "code-verification")
def test_what_has_no_sum_is_refused(table):
    """Fails if a visit whose planet or noise is another gets a number."""

    def refuse(match, **parts):
        with pytest.raises(ValueError, match=match):
            collect_background(ready_for(**parts))

    refuse("roll changes", pointing=Pointing(ROLL, roll_stop_deg=30.0))
    refuse("noise of its own", noise=lambda detector, charge_e, plan: None)
    other = collect_background(
        ready_for(camera(rule=BandRule.from_band(BAND, order=3)))
    )
    with pytest.raises(ValueError, match="other wavelengths"):
        other.counts(table, to_sky(*places(lattice())[0]), PERFECT)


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
    with pytest.raises(ValueError, match="basis"):
        Subtraction(star=0.1, basis=" ")


@vv.case("exposure-time", "code-verification")
def test_the_time_has_a_derivative_in_what_a_study_varies(table):
    """Central differences in ten inputs, scaled to order one, through a whole time.

    Fails if an input is a fixed number of the program, or its slope is wrong.
    """
    left = Subtraction(star=0.01, reference_share=0.3, basis="set by this test")
    here, base, cam = places(lattice())[0], scene(), camera()

    def log_time(p):
        sky = eqx.tree_at(
            lambda s: (s.disk.flux_scale, s.star.flux_scale), base, (p[4], p[5])
        )
        observatory = eqx.tree_at(
            lambda o: (
                o.instruments["cam"].gain.transmission,
                o.detectors["chip"].hardware.dark_current_e_per_pixel_s,
                o.detectors["chip"].hardware.read_noise_e_rms,
                o.telescope.area_m2,
            ),
            cam,
            (p[2] * jnp.array([0.4, 0.6]), p[3] * 3e-3, p[6] * 1.5, p[7] * 30.0),
        )
        around = collect_background(ready_for(observatory, sky))
        got = around.counts(table, to_sky(*(here * p[:2])), left)
        return jnp.log(got.exposure_time_s(FLUX * p[8], 5.0))

    p = jnp.ones(9)
    assert jnp.all(jnp.abs(jax.jit(jax.grad(log_time))(p)) > 1e-6)
    check_grads(jax.jit(log_time), (p,), order=1, eps=1e-5, atol=1e-6, rtol=1e-6)


@vv.case("exposure-time", "code-verification")
def test_one_program_serves_a_survey(table):
    """Fails if a star or a place compiles again, or maps wrongly.

    Twenty stars with five places each.
    """
    stars = [scene(diameter_lod=0.05 + i / 200, dust=1.0 + i) for i in range(20)]
    ready = [ready_for(sky=star) for star in stars]
    at = jax.vmap(lambda place: to_sky(*place))(places(lattice(), 5))

    def times(ready, at):
        around = collect_background(ready)

        def one(at):
            return around.counts(table, at, PERFECT).exposure_time_s(FLUX, 7.0)

        return jax.vmap(one)(at)

    once = eqx.filter_jit(eqx.debug.assert_max_traces(max_traces=1)(times))
    single = jnp.stack([once(one, at) for one in ready])
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *ready)
    mapped = eqx.filter_jit(jax.vmap(times, (0, None)))(stacked, at)
    np.testing.assert_allclose(mapped, single, rtol=1e-12)
    assert np.unique(single).size == single.size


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
    span = [440.0, 560.0]
    glow = PrecomputedZodi(span, jnp.full(2, 4.74e-6 * 1e4 / arcsec2rad**2))
    star = scene((1.0,), 0.05, valid=jnp.zeros(1, bool), star=71.5e4)
    dust = GaussianDust(jnp.array(5.28e-5 * 1e4), 1e3)
    star = eqx.tree_at(lambda s: (s.local_zodi, s.disk), star, (glow, dust))
    sky = {"a": star}
    plan = FramePlan(3.79, 10_000)
    both = Subtraction(
        star=2.72e-6 / 9.39e-5, reference_share=0.5, reference_system=1.0,
        basis="noise floor of Stark et al. 2025, Table 2",
    )  # fmt: skip
    ready = prepare(sky, twin, visit(plan=plan))
    table = reduce_to_apertures(ready, IdealCircle(0.7), grid)
    got = collect_background(ready).counts(table, to_sky(0.0743, 0.0), both)
    assert got.status == 0
    flux = jnp.full(2, 4.54e-5)
    signal, _ = got.moments(flux, 1.0)
    rates = got.background[0] / plan.live_time_s
    np.testing.assert_allclose(signal, 2.314e-2, rtol=0.02)
    np.testing.assert_allclose(rates[0], 9.35e-5, rtol=0.02)
    np.testing.assert_allclose(rates[2], 1.876e-1, rtol=0.02)
    np.testing.assert_allclose(rates[3], 1.684e-2, rtol=0.02)
    np.testing.assert_allclose(rates[4], 3.376e-3, rtol=0.02)
    np.testing.assert_allclose(got.exposure_time_s(flux, 7.0), 4.02e4, rtol=0.02)
    # Another star without dust, for as long: the exozodi counts once.
    clean = replace(got, subtraction=replace(both, reference_system=jnp.array(0.0)))
    np.testing.assert_allclose(clean.exposure_time_s(flux, 7.0), 2.30e4, rtol=0.02)


def seen_on(day, roll, sky, cam):
    """An exposure as numbers on another day, at another roll."""
    one = replace(visit(pointing=Pointing(roll)), start_s=day * 86400.0)
    return prepare({"a": sky}, cam, one)


@vv.case("aperture-sums", "code-verification")
@pytest.mark.medium(reason="six images of a coronagraph on three detectors")
@pytest.mark.parametrize("kind", ["plain", "coupled", "counting"])
def test_one_image_serves_other_dates_and_rolls(kind):
    """Fails if the sky keeps its old brightness, or a place or a count its old value.

    The reference is an image made at each roll and date. The toy's mask varies along
    one axis, so nothing behind it is round, and the local sky changes from one date to
    the other by more than a factor of two. Its color changes a little too, which one
    image cannot follow.
    """
    toy = ToyCoronagraph(BAND, 6.5, 12 * LOD, stop=0.75, order=36)
    cam = camera(toy, CHIPS[kind]())
    sky = scene(
        diameter_lod=0.1,
        valid=jnp.zeros(2, bool),
        local_zodi=LeinertZodi(),
        ra_deg=80.0,
        dec_deg=35.0,
    )
    around = collect_background(seen_on(0.0, ROLL, sky, cam))
    table = reduce_to_apertures(seen_on(0.0, ROLL, sky, cam), CIRCLE, lattice(count=4))
    # The same light at places all over the array: it is not what is tested.
    wide = PixelGrid.regular((4, 4), 8 * LOD, "arcsec", frame=FRAME)
    wide = moved(table, wide)
    turn = np.linspace(0.0, 2 * np.pi, 10, endpoint=False) + 0.3
    at = jnp.asarray(np.linspace(1.0, 2.8, 10) * [np.cos(turn), np.sin(turn)]).T * LOD

    @eqx.filter_jit
    def read(made, offsets):
        def one(x):
            here = made.counts(wide, x, PERFECT)
            return here, here.exposure_time_s(FLUX, 7.0)

        return jax.vmap(one)(offsets)

    factors = []
    for day in (0.0, 100.0):
        radiance = background(sky, RULE, day * 86400.0 + PLAN.live_time_s / 2)
        for roll in (ROLL, ROLL + 37.0, ROLL + 160.0):
            later = around.revisit(roll, radiance)
            there = collect_background(seen_on(day, roll, sky, cam))
            offsets = jax.vmap(
                lambda p, roll=roll: jnp.stack(
                    SkyOrientation(roll, -1).detector_to_sky(*p)
                )
            )(at)
            (got, time), (want, truth) = read(later, offsets), read(there, offsets)
            np.testing.assert_array_equal(got.status, want.status)
            assert not np.any(is_unknown(want.status))
            np.testing.assert_allclose(got.background, want.background, rtol=2e-3)
            np.testing.assert_allclose(got.read, want.read, rtol=1e-11)
            np.testing.assert_allclose(time, truth, rtol=1e-3)
        factors.append(float(later.local_sky[0] / around.local_sky[0]))
    assert abs(np.log(factors[1] / factors[0])) > np.log(2)


def test_a_survey_maps_the_dates_of_one_image():
    """Fails if a date needs a program of its own, or if mapping changes a number."""
    sky = scene(valid=jnp.zeros(2, bool))
    ready = ready_for(sky=sky)
    around = collect_background(ready)
    table = reduce_to_apertures(ready, CIRCLE, lattice())
    rolls = jnp.array([ROLL, 50.0, 200.0])
    skies = background(sky, RULE, 0.0) * jnp.array([1.0, 0.5, 3.0])[:, None]

    def one(roll, radiance):
        later = around.revisit(roll, radiance)
        here = later.counts(table, to_sky(1.6 * LOD, 0.6 * LOD), PERFECT)
        return here.exposure_time_s(FLUX, 7.0)

    mapped = jax.jit(jax.vmap(one))(rolls, skies)
    each = [one(r, s) for r, s in zip(rolls, skies, strict=True)]
    np.testing.assert_allclose(mapped, each, rtol=1e-12)
    first = around.counts(table, to_sky(1.6 * LOD, 0.6 * LOD), PERFECT)
    np.testing.assert_allclose(
        one(ROLL, skies[0]), first.exposure_time_s(FLUX, 7.0), rtol=1e-12
    )


def tilted_dust():
    """A sheet of dust that is brighter east of the star than north of it."""
    grid = PixelGrid.regular((9, 9), LOD, "arcsec", orientation=SkyOrientation(0.0, -1))
    x, y = grid.coordinates()
    cube = 1e-10 / (1 + (x / LOD) ** 2 / 9 + (y / LOD) ** 2)
    return ExovistaDisk(grid, [450.0, 600.0], jnp.stack((cube, cube)))


def test_what_one_image_cannot_serve_is_refused():
    """Fails if tilted dust is turned, or a planet is left where it no longer is."""
    alone = scene(valid=jnp.zeros(2, bool))
    none = background(alone, RULE, 0.0)
    tilted = eqx.tree_at(lambda s: s.disk, alone, tilted_dust())
    around = collect_background(ready_for(sky=tilted))
    assert around.revisit(ROLL, none).pointing.roll_deg == ROLL
    with pytest.raises(RuntimeError, match="image this roll"):
        around.revisit(ROLL + 1.0, none)

    with pytest.raises(RuntimeError, match="other planets"):
        collect_background(ready_for(), 0).revisit(ROLL, none)

    dark = collect_background(
        ready_for(sky=eqx.tree_at(lambda s: s.local_zodi, alone, None))
    )
    np.testing.assert_allclose(
        dark.revisit(ROLL, 0 * none).parts, dark.parts, rtol=1e-12
    )
    with pytest.raises(RuntimeError, match="no local sky"):
        dark.revisit(ROLL, none)
