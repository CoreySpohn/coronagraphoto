"""Sums under an aperture against images, drawn frames and calculations by hand."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad, c, h, k_B, nm2m
from hwoutils.epoch import Epoch
from hwoutils.status import (
    BLUR_LEFT_OUT,
    FLOOR_LEFT_OUT,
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
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Image, Lattice, Pose
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from optixstuff.wavefront_error import WavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap
from priorities import Gaussian, Process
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
    BACKGROUND,
    Counts,
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.frames import simulate
from coronagraphoto.observation import collect, expected, source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law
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
PYEDITH = 0.09927845
PERFECT = Subtraction(
    star_residual=0.0,
    disk_residual=0.0,
    rolls=1,
    reference_share=0.0,
    basis="nothing is left, to test the photon noise",
)
FLUX = jnp.array([3e-3, 2e-3])
EVEN_ZODI = 0.83
"""Photons/s/m^2/nm/arcsec^2 of one zodi at 0.7 AU, from a star of 3e6 at 10 pc."""


class Spot(AbstractOptics):
    """A Gaussian spot that grows with wavelength, behind a mask with a closed form.

    A point at a distance r keeps a share ``1 - exp(-(r / hole)**4)`` of ``top``. The
    star leaves a wide halo that grows with its area. A source beyond 20 lambda/D has no
    place, and nobody knows where its light goes.
    """

    support: Support = Support(1e9, "all of the plane")
    diameter_m: None = None
    top: float = 0.6
    hole_lod: float = 1.5
    sigma_lod: float = 0.4

    def lattice(self, grid):
        """Few points for extended light, because each one is an image.

        They end past the samples of the largest detector here by the core of an image.
        """
        points = PixelGrid.regular((25, 25), 0.8 * LOD, "arcsec")
        return Lattice(points, 0.5 / LOD, points=None)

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
    axes_AU=(0.36, 0.55),
    diameter_lod=0.13,
    valid=None,
    dust=3.0,
    star=3e6,
    falling=False,
    **where,
):
    """Planets on tilted circles about a star at 10 pc, dust and local sky.

    The dust is as bright everywhere as so many zodis are at 0.7 AU, because the points
    of the spot are too few for more. With ``falling`` it falls from the star outward.
    """
    count, span = len(axes_AU), [450.0, 600.0]
    model = GridPhysicalModel(
        jnp.linspace(*span, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((count, 4, 3), 2e-9),
        held="linear",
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
        disk=AYOExozodi(dust, inner_radius_AU=0.1)
        if falling
        else GaussianDust(EVEN_ZODI * jnp.asarray(dust), 1e3),
        dust_free=True,
        **{
            "local_zodi": PrecomputedZodi(
                span, jnp.full(2, 0.3 / arcsec2rad**2), held="linear"
            ),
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
    hardware = DetectorHardware(pixel_scale_arcsec=PIXEL, shape=(size, size), **parts)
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


def warmed(cam, temperature_K=1000.0):
    """The camera behind mirrors hot enough to shine into its green band."""
    mirrors = {"mirrors": WarmSurface(temperature_K, 0.5)}
    telescope = replace(cam.telescope, warm_surfaces=mirrors)
    return Observatory(telescope, cam.detectors, cam.instruments)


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
        offsets, table.nodes_nm, table.throughput, table.status, table.aperture
    )


@eqx.filter_jit
def whole_image(ready, place):
    """Sum the camera's image, and that of a planet, under a circle on all pixels.

    The detector pulls the weights of the circle back by itself, at all of the charge.
    A reference has its own charge: a roll of this star shows no planet, and a reference
    star no dust either.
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

    def variance(*seen):
        photo = sum(charge[i] for i in seen)
        _, rows, reads = detector.pull_back(weights, photo, plan)
        read = detector.read_terms(photo, plan)
        return jnp.sum(rows[1] * (photo + charge[-1])) + jnp.sum(reads[1] * read[1])

    return (
        jnp.einsum("ryx,cyx->rc", on_charge, charge),
        gain * electrons * instrument.rule.weights_nm,
        jnp.sum(on_read * terms, axis=(1, 2)),
        jnp.max(jnp.where(on_charge[0] != 0, charge[:-1].sum(0), 0)) / plan.n_frames,
        jnp.stack((variance(0, 2, 3, 4), variance(0, 3, 4))),
    )


@vv.case("aperture-sums", "code-verification")
@pytest.mark.parametrize("kind", list(CHIPS))
def test_the_background_is_the_sum_of_the_image(kind):
    """Fails if a circle on a few pixels leaves out a weight, a leak, a map or a count.

    The reference weighs every pixel of the array. One place has another planet of the
    scene under its circle, one the edge of the mask where starlight is steep, and one
    the last pixels of the array. A rolled detector sits a little off the axis, and the
    mirrors are warm, which a reference shows too.
    """
    pose = Pose([0.3 * PIXEL, -0.2 * PIXEL])
    # A counting detector takes few electrons a frame.
    cam = warmed(camera(detector=CHIPS[kind](), pose=pose), 800.0)
    ready = ready_for(cam, scene(diameter_lod=0.1))
    around = collect_background(ready)
    table = reduce_to_apertures(ready, CIRCLE, lattice(count=4))
    for x_lod, y_lod in ((1.76, 0.83), (0.4, 0.2), (3.2, -3.1)):
        place = jnp.array([x_lod, y_lod]) * LOD
        # The table does not reach all of them, and its light is not what is tested.
        reads = moved(table, lattice(x_lod - 0.1, y_lod - 0.1, count=4))
        got = around.counts(reads, to_sky(*place), PERFECT)
        background, _, read, _, reference = whole_image(ready, place)
        assert got.status == 0
        np.testing.assert_allclose(got.background, background, rtol=1e-11)
        np.testing.assert_allclose(got.read, read, rtol=1e-11)
        np.testing.assert_allclose(got.reference, reference, rtol=1e-11)


@vv.case("aperture-sums", "code-verification")
def test_a_circle_at_the_edge_of_a_coupled_array_loses_nothing():
    """Fails if the charge weights beyond the array dilute the planet's response.

    Even coupling moves no light in or out of a pixel's slope, so a full array with it
    answers as one without, for a circle that reaches its last pixels.
    """
    table = reduce_to_apertures(ready_for(), CIRCLE, lattice(3.3, 0.8, count=4))
    # One table for both detectors, which a background would refuse for the coupled one.
    table = eqx.tree_at(lambda t: t.made_of, table, None)
    place = to_sky(3.4 * LOD, 0.9 * LOD)
    got, want = (
        collect_background(ready_for(camera(detector=detector))).counts(
            table, place, PERFECT
        )
        for detector in (chip(ipc=LEAK), chip())
    )
    assert got.status == want.status == 0
    np.testing.assert_allclose(got.response, want.response, rtol=1e-12)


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
        background, gain, read, most, _ = whole_image(ready, place)
        fullest.append(most)
        assert got.status == 0
        np.testing.assert_allclose(got.response[0], gain[0], rtol=5e-3)
        np.testing.assert_allclose(got.response[1], gain[1], rtol=2e-2)
        exact = replace(got, background=background, response=gain, read=read)
        np.testing.assert_allclose(
            got.visit_time_s(FLUX, 7.0), exact.visit_time_s(FLUX, 7.0), rtol=5e-3
        )
    if kind == "counting":
        assert 0.1 < max(fullest) < 0.2 and min(fullest) < 0.02


def vortex(band=BAND):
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
    return LiveOptics(entrance, path, band, 6.5)


@vv.case("aperture-sums", "code-verification")
@pytest.mark.medium(reason="10,000 visits, drawn electron by electron in each pixel")
@pytest.mark.parametrize(
    "kind, rolls, share",
    [
        ("plain", 2, 0.0),
        ("plain", 3, 0.0),
        ("coupled", 1, 0.25),
        ("plain", 1, 0.75),
        ("counting", 2, 0.0),
        ("counting", 1, 0.25),
    ],
)
def test_the_variance_is_the_scatter_of_drawn_visits(kind, rolls, share):
    """Fails if a noise is missing, counted twice, or has the wrong power of time.

    With rolls, the planet is at one place in each roll, and each other roll is read at
    that place without it: the estimate sums each roll less the mean of the others.
    With a reference star, the planet's frames are less the scaled frames of a star
    without the system. The starlight of a visit is off by 15 percent, one standard
    deviation. The scatter of 10,000 draws is known to 1.4 percent of the variance, one
    standard deviation, and four are allowed.
    """
    # A count bends with the light, so its frames are short and all light is faint.
    total = 3600 if kind == "counting" else 36
    ours_n = total // rolls if rolls > 1 else round((1 - share) * total)
    other_n = ours_n if rolls > 1 else total - ours_n
    plan, ours_plan, other_plan = (
        FramePlan(3600 / total, n) for n in (total, ours_n, other_n)
    )
    left = Subtraction(
        star_residual=0.15,
        disk_residual=0.0,
        rolls=rolls,
        reference_share=share,
        basis="set by this test",
    )
    cam = camera(detector=CHIPS[kind]())
    system = scene()
    if kind == "counting":
        system = scene(star=1e5, diameter_lod=0.5)
    ready = ready_for(cam, system, plan=plan)
    detector, table = ready.detector, reduce_to_apertures(ready, CIRCLE, lattice())
    around = collect_background(ready, 0)
    got = around.counts(table, around.offset_arcsec, left)
    signal, variance = got.moments(around.flux, got.live_time_s)

    x, y = SkyOrientation(ROLL, -1).sky_to_detector(*around.offset_arcsec)
    grid = replace(detector.grid, frame=FRAME)
    weights = CIRCLE.weights_on(
        grid, jnp.stack(grid.unit_to_pixel(x, y)), wavelength_nm=525.0
    ).weights
    # Star, planets, dust, sky in the whole visit.
    light = collect(ready).charge.data
    seen = light[0] + light[3] + (light[2] if rolls > 1 else 0)

    def draw(key):
        keys = jax.random.split(key, 1 + rolls * max(rolls, 2))
        star = light[0] * (1 + 0.15 * jax.random.normal(keys[0]))
        every = (star + light[1:].sum(0)) * (ours_n / total)
        frames = iter(keys[1:])

        def read(charge, plan):
            return jnp.sum(weights * detector.draw(next(frames), charge, plan))

        ours, estimate = 0.0, 0.0
        for _ in range(rolls):
            here = read(every, ours_plan)
            others = [
                read(seen * (other_n / total), other_plan)
                for _ in range(max(rolls - 1, 1))
            ]
            scale = 1.0 if rolls > 1 else (1 - share) / share
            estimate += here - scale * sum(others) / len(others)
            ours += here
        return ours, estimate

    ours, estimate = jax.lax.map(
        draw, jax.random.split(jax.random.key(0), 10_000), batch_size=500
    )
    scatter = np.var(estimate, ddof=1)
    np.testing.assert_allclose(variance, scatter, rtol=4 * np.sqrt(2 / 1e4))
    lasting = (0.15 * (1 - share) * got.background[0, 0]) ** 2
    assert 0.03 < lasting / variance < 0.9
    error = np.std(ours) / 100
    # A counter's false counts grow with the frames. The offset of an integrating
    # array is in each drawn exposure once, so here once in each roll.
    once = (1 - share) if kind == "counting" else rolls
    expected = signal + (1 - share) * got.background[0].sum() + once * got.read[0]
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
    named = collect_background(ready_for(sky=sky), 0)
    at, flux = named.offset_arcsec, named.flux
    got = named.counts(table, at, PERFECT)
    alone = collect_background(ready_for(sky=others)).counts(table, at, PERFECT)
    both = collect_background(ready_for(sky=sky)).counts(table, at, PERFECT)
    np.testing.assert_allclose(got.background, alone.background, rtol=1e-12)
    np.testing.assert_allclose(
        both.background[:, 1] - got.background[:, 1], got.response @ flux, rtol=5e-3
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
        gain = jax.grad(lambda x: around.counts(table, x, PERFECT).response.sum())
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
    # So full that more light lowers the variance of the counts.
    full = collect_background(ready_for(counter, plan=FramePlan(1.0, 3600)))
    assert read(full, table, here) == 0
    packed = ready_for(counter, scene(star=3e6, dust=50.0), plan=FramePlan(2.0, 1800))
    around = collect_background(packed)
    got = around.counts(table, to_sky(*here), PERFECT)
    # The planet's own light would lower the variance, so it adds none.
    assert got.status == 0 and np.all(got.response[1] == 0)
    assert got.visit_time_s(1e3 * FLUX, 7.0) > 0


@vv.case("aperture-sums", "code-verification")
def test_a_planet_that_moves_is_marked():
    """Fails if a planet that crosses the circle is read as one that holds still.

    In 4e4 s it moves by less than a tenth of lambda/D, in 7e5 s by 1.3. A mirror that
    is twice as wide as its drawing sees each way twice as long against the circle.
    """
    sky = scene(axes_AU=(0.36,))
    for frames, word in ((400, 0), (7000, BLUR_LEFT_OUT)):
        ready = ready_for(sky=sky, plan=FramePlan(100.0, frames))
        around = collect_background(ready, 0)
        x, y = SkyOrientation(ROLL, -1).sky_to_detector(*around.offset_arcsec)
        near = lattice(float(x) / LOD - 0.375, float(y) / LOD - 0.375)
        table = reduce_to_apertures(ready, CIRCLE, near)
        got = around.counts(table, around.offset_arcsec, PERFECT)
        assert got.status == word and np.isfinite(got.visit_time_s(around.flux, 7.0))
    for radii, word in ((0.2, 0), (0.3, BLUR_LEFT_OUT)):
        moved = jnp.float64(radii * CIRCLE.radius_lod * LOD)
        wide = replace(around, magnification=jnp.float64(2.0), moved_arcsec=moved)
        assert wide.counts(table, around.offset_arcsec / 2, PERFECT).status == word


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
        "response": jnp.array([[60.0, 40.0], [48.0, 32.0]]),
        "star_as_planet": jnp.array(5e9),
        "read": jnp.array([3.0, 80.0]),
        # Without the planets, and for a reference star without the disk too.
        "reference": jnp.array([316.0, 156.0]),
        "passed": jnp.array(0.1),
        "live_time_s": jnp.array(100.0),
        "status": jnp.array(0, jnp.int32),
    }
    return Counts(**{**parts, **changes}, subtraction=left)


@vv.case("exposure-time", "code-verification")
def test_the_time_solves_the_equation_of_the_calculators():
    """Fails if a term has another power of time than in the equation of AYO.

    With ``p`` electrons/s of the planet, a variance of ``b`` per second and an error of
    ``f`` electrons/s that stays, ``t = snr^2 b / (p^2 - snr^2 f^2)``. ``n`` rolls
    multiply each background in ``b`` by ``n / (n - 1)``, which is the factor of 2 of
    Stark et al. (2014) for two. A reference star on a share ``r`` of the visit
    multiplies it by ``1 / r`` in the time on the star, which is the rest of the visit.
    Its disk is none, so here there is none.
    """
    flux = jnp.array([0.3, 0.2])
    for star, disk, rolls, share in (
        (0.0, 0.0, 1, 0.0),
        (0.02, 0.005, 2, 0.0),
        (0.02, 0.005, 3, 0.0),
        (0.03, 0.0, 1, 0.25),
        (0.02, 0.0, 1, 0.75),
    ):
        left = Subtraction(
            star_residual=star,
            disk_residual=disk,
            rolls=rolls,
            reference_share=share,
            basis="test",
        )
        dust = 0.0 if share else 1.0
        parts = jnp.array([[50.0, 0, 200, 40, 5], [40.0, 0, 160, 32, 4]])
        parts = parts.at[:, 2].multiply(dust)
        variance = jnp.sum(parts[1]) + 80.0
        got = by_hand(
            left,
            background=parts,
            reference=jnp.array([variance, variance]),
            status=jnp.array(SOURCE_LEFT_OUT, jnp.int32),
        )
        factor = rolls / (rolls - 1) if rolls > 1 else (1 / share if share else 1.0)

        # In one exposure of 100 s, worked out by hand from the numbers above.
        planet, shot = 60 * 0.3 + 40 * 0.2, 48 * 0.3 + 32 * 0.2
        b = (shot + factor * float(variance)) / 100
        lasting = np.hypot(star * 50, disk * 200 * dust) / 100
        expected = 49 * b / ((planet / 100) ** 2 - 49 * lasting**2)
        time = got.visit_time_s(flux, 7.0)
        np.testing.assert_allclose(
            time * (1 - share), expected, rtol=float(ulps(64, 1.0))
        )
        np.testing.assert_allclose(got.snr(flux, time), 7.0, rtol=float(ulps(64, 1.0)))


@vv.case("exposure-time", "code-verification")
def test_a_planet_that_is_not_seen_says_why():
    """Fails if two reasons share an answer, or an unknown place looks like a faint one.

    Starlight that stays is 5 electrons in 100 s. The planet gives 30, so its ratio ends
    at 6. Less than half of the best place's light passes, or all of it.
    """
    left = Subtraction(
        star_residual=0.1,
        disk_residual=0.0,
        rolls=1,
        reference_share=0,
        basis="set by this test",
    )
    got, flux = by_hand(left), jnp.array([0.3, 0.3])
    open_place = by_hand(left, passed=jnp.array(0.9))
    reach = float(got.visit_time_s(flux, 5.0))
    unknown = by_hand(left, status=jnp.array(SOURCE_UNKNOWN, jnp.int32))
    for sums, faintness, snr, longest_s, time, word in (
        (got, 1.0, 5.0, np.inf, reach, 0),
        (got, 1.0, 5.0, 0.9 * reach, reach, HIDDEN),
        (got, 1.0, 6.0, np.inf, np.inf, HIDDEN),
        (open_place, 1.0, 6.0, np.inf, np.inf, TOO_FAINT),
        (got, 0.0, 6.0, np.inf, np.inf, HIDDEN),
        (open_place, 0.0, 6.0, np.inf, np.inf, TOO_FAINT),
        (unknown, 1.0, 5.0, np.inf, np.nan, SOURCE_UNKNOWN),
    ):
        answer = sums.visit_time_s(flux * faintness, snr)
        np.testing.assert_allclose(answer, time, rtol=1e-12)
        assert sums.reason(flux * faintness, snr, longest_s) == word
    # The largest ratio takes for ever, whatever the last digits of the numbers are.
    brighter = jnp.linspace(1.0, 2.0, 50)
    for below, ends in ((0.0, False), (1e-12, True)):
        times = jax.vmap(
            lambda a, low=below: got.visit_time_s(a * flux, 6 * a * (1 - low))
        )(brighter)
        assert jnp.all(jnp.isfinite(times) == ends)
    assert got.snr(flux, 0.0) == 0 and got.snr(flux, 1e12) < 6
    assert np.isnan(unknown.snr(flux, 10.0))
    for flux_of, snr in ((flux * jnp.nan, 5.0), (flux, jnp.nan), (flux, -7), (flux, 0)):
        assert np.isnan(got.visit_time_s(flux_of, snr))
        assert is_unknown(got.reason(flux_of, snr))
    none = jnp.zeros((2, 5)), jnp.zeros(2)
    quiet = by_hand(
        background=none[0],
        read=none[1],
        response=jnp.array([[60.0, 40.0], [0, 0]]),
    )
    assert quiet.snr(flux, 100.0) == np.inf and quiet.snr(0 * flux, 100.0) == 0
    with pytest.raises(ValueError, match="basis"):
        Subtraction(
            star_residual=0.1, disk_residual=0.0, rolls=1, reference_share=0, basis=" "
        )
    with pytest.raises(ValueError, match="with rolls"):
        Subtraction(
            star_residual=0.1,
            disk_residual=0.0,
            rolls=2,
            reference_share=0.5,
            basis="two",
        )
    with pytest.raises(ValueError, match="whole number"):
        Subtraction(
            star_residual=0.1,
            disk_residual=0.0,
            rolls=0,
            reference_share=0,
            basis="none",
        )
    with pytest.raises(TypeError, match="reference_share"):
        Subtraction(
            star_residual=0.1, disk_residual=0.0, rolls=2, basis="which reference?"
        )
    with pytest.raises(TypeError, match="rolls"):
        Subtraction(
            star_residual=0.1,
            disk_residual=0.0,
            reference_share=0.5,
            basis="which rolls?",
        )


@vv.case("exposure-time", "code-verification")
@pytest.mark.parametrize("kind", ["plain", "counting"])
def test_no_time_shows_a_planet_below_the_contrast_that_stays(kind):
    """After an endless time the ratio is the planet's contrast over the one that stays.

    So it is behind any mask and for any reference, also behind one without starlight,
    where a share of the starlight is no floor at all and has to say so. Fails if the
    contrast counts from the starlight that passes and not from the star, or if the mask
    does not dim what stays as it dims a planet there.
    """
    cam = camera(detector=CHIPS[kind]())
    system = scene(star=1e5, diameter_lod=0.5, valid=jnp.zeros(2, bool))
    dark = scene(star=1e5, diameter_lod=1e-3, valid=jnp.zeros(2, bool))
    plan = FramePlan(1.0, 3600)  # short frames, whose counts hardly bend
    at, how = to_sky(2.0 * LOD, 1.0 * LOD), dict(disk_residual=0.0, basis="a test")
    table = reduce_to_apertures(ready_for(cam), CIRCLE, lattice())
    for sky, word in ((system, 0), (dark, FLOOR_LEFT_OUT)):
        ready = ready_for(cam, sky, plan=plan)
        star = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s).flux[0]
        around = collect_background(ready)
        for rolls, share in ((2, 0.0), (1, 0.25)):
            own = dict(how, rolls=rolls, reference_share=share)
            left = Subtraction(star_contrast=2e-9, **own)
            got = around.counts(table, at, left)
            assert got.status == 0
            np.testing.assert_allclose(got.snr(7e-9 * star, 1e25), 3.5, rtol=1e-6)
            assert np.isinf(got.visit_time_s(7e-9 * star, 4.0))
            # The same floor as a share of the starlight, if there is any.
            contrast = got.background[0, 0] / got.star_as_planet
            left = Subtraction(star_residual=2e-9 / contrast, **own)
            same = around.counts(table, at, left)
            assert same.status == word
            np.testing.assert_allclose(same.snr(7e-9 * star, 1e25), 3.5, rtol=1e-6)
        both = Subtraction(star_residual=0.2, star_contrast=2e-9, **own)
        lasting, got = np.hypot(0.2 * contrast, 2e-9), around.counts(table, at, both)
        assert got.status == 0
        np.testing.assert_allclose(got.snr(7e-9 * star, 1e25), 7e-9 / lasting)
    nothing = around.counts(table, at, Subtraction(star_residual=0.0, **own))
    assert nothing.status == 0 and nothing.background[0, 0] < 1
    with pytest.raises(TypeError, match="how much starlight stays"):
        Subtraction(**own)


@vv.case("exposure-time", "code-verification")
@pytest.mark.medium(reason="a wide table of an ideal circle behind a high-order mask")
def test_a_planet_behind_the_mask_is_hidden():
    """Fails if a bright star near the mask turns a hidden planet into a faint one."""
    sky = scene(valid=jnp.zeros(2, bool), diameter_lod=0.1, falling=True)
    optics = ToyCoronagraph(BAND, 6.5, 12 * LOD, stop=0.75, order=74)
    ready = ready_for(camera(optics), sky)
    wide = PixelGrid.regular((15, 15), 0.5 * LOD, "arcsec", frame=FRAME)
    table = reduce_to_apertures(ready, IdealCircle(0.7), wide)
    around = collect_background(ready)
    left = Subtraction(
        star_residual=0.02,
        disk_residual=0.0,
        rolls=1,
        reference_share=0,
        basis="set by this test",
    )
    for x, word in ((0.3, HIDDEN), (0.8, HIDDEN), (1.5, HIDDEN), (3.0, TOO_FAINT)):
        got = around.counts(table, to_sky(x * LOD, 0.0), left)
        assert got.reason(1e-4 * FLUX, 7.0, 1e4) == word
        assert (got.passed < 0.5) == (word == HIDDEN)


@vv.case("exposure-time", "code-verification")
def test_the_time_has_a_derivative_in_what_a_study_varies(table):
    """Central differences in ten inputs, scaled to order one, through a whole time.

    Fails if an input is a fixed number of the program, or its slope is wrong.
    """
    left = Subtraction(
        star_residual=0.01,
        disk_residual=0.0,
        rolls=1,
        reference_share=0.3,
        basis="set by this test",
    )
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
        return jnp.log(got.visit_time_s(FLUX * p[8], 5.0))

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
            return around.counts(table, at, PERFECT).visit_time_s(FLUX, 7.0)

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
    pixels. A second roll doubles the background, and a floor of 2.72e-6 electrons/s
    stays. The disk is as bright everywhere as at the planet, as calculators take it.
    """
    lod, radius = 0.013105, 0.7 * 0.015867
    passed, core, leak = 9.54 / 16, 0.332, 3.77e-14 / lod**2
    sigma = radius / np.sqrt(-2 * np.log(1 - core / passed))

    class Published(AbstractOptics):
        support: Support = Support(1e9, "all of the plane")
        diameter_m: None = None

        def lattice(self, grid):
            points = PixelGrid.regular((75, 75), 0.004, "arcsec")
            return Lattice(points, 100.0, points=None)

        def columns(self, offset, diameter, nodes, grid, wavefront=None, pose=None):
            x, y = grid.coordinates()
            apart = (x - offset[0]) ** 2 + (y - offset[1]) ** 2
            spot = passed * jnp.exp(-apart / (2 * sigma**2)) / (2 * np.pi * sigma**2)
            data = spot if diameter is None else jnp.full(grid.shape, leak)
            words = jnp.zeros(grid.shape, jnp.int32)
            return Image(data, words, grid, (), "density", 4 / (2 * np.pi * sigma))

    band = Band(450.0, 550.0)
    hardware = DetectorHardware(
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
    glow = PrecomputedZodi(
        span, jnp.full(2, 4.74e-6 * 1e4 / arcsec2rad**2), held="linear"
    )
    star = scene((1.0,), 0.05, valid=jnp.zeros(1, bool), star=71.5e4)
    dust = GaussianDust(jnp.array(5.28e-5 * 1e4), 1e3)
    star = eqx.tree_at(lambda s: (s.local_zodi, s.disk), star, (glow, dust))
    sky = {"a": star}
    plan = FramePlan(3.79, 10_000)
    both = Subtraction(
        star_residual=2.72e-6 / 9.39e-5, disk_residual=0.0, rolls=2, reference_share=0,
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
    dark = rates[BACKGROUND.index("dark")]
    np.testing.assert_allclose(dark, 3.376e-3, rtol=0.02)
    np.testing.assert_allclose(got.visit_time_s(flux, 7.0), 4.02e4, rtol=0.02)
    # A star without dust on half of the visit: 2.30e4 s on each of the two stars.
    clean = Subtraction(
        star_residual=both.star_residual,
        disk_residual=0.0,
        rolls=1,
        reference_share=0.5,
        basis=both.basis,
    )
    time = replace(got, subtraction=clean).visit_time_s(flux, 7.0)
    np.testing.assert_allclose(time, 4.60e4, rtol=0.02)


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
        falling=True,
        diameter_lod=0.1,
        valid=jnp.zeros(2, bool),
        local_zodi=LeinertZodi(),
        epoch=Epoch(2461140.5),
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
            return here, here.visit_time_s(FLUX, 7.0)

        return jax.vmap(one)(offsets)

    factors = []
    for day in (0.0, 100.0):
        middle = day * 86400.0 + PLAN.live_time_s / 2
        radiance = background(sky, seen_on(day, ROLL, sky, cam).passband, middle)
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
    sky = scene(valid=jnp.zeros(2, bool), falling=True)  # one image needs round dust
    ready = ready_for(sky=sky)
    around = collect_background(ready)
    table = reduce_to_apertures(ready, CIRCLE, lattice())
    rolls = jnp.array([ROLL, 50.0, 200.0])
    skies = background(sky, ready.passband, 0.0) * jnp.array([1.0, 0.5, 3.0])[:, None]

    def one(roll, radiance):
        later = around.revisit(roll, radiance)
        here = later.counts(table, to_sky(1.6 * LOD, 0.6 * LOD), PERFECT)
        return here.visit_time_s(FLUX, 7.0)

    mapped = jax.jit(jax.vmap(one))(rolls, skies)
    each = [one(r, s) for r, s in zip(rolls, skies, strict=True)]
    np.testing.assert_allclose(mapped, each, rtol=1e-12)
    first = around.counts(table, to_sky(1.6 * LOD, 0.6 * LOD), PERFECT)
    np.testing.assert_allclose(
        one(ROLL, skies[0]), first.visit_time_s(FLUX, 7.0), rtol=1e-12
    )


def test_a_roll_error_stays_with_the_image_at_another_roll():
    """Fails if a revisit takes the commanded roll for the true one."""
    cam = camera()
    off = replace(cam, telescope=replace(cam.telescope, roll_error_deg=0.2))
    sky = tilted_dust()
    alone = scene(valid=jnp.zeros(2, bool))
    none = background(alone, RULE, 0.0)
    tilted = eqx.tree_at(lambda s: s.disk, alone, sky)
    around = collect_background(ready_for(cam=off, sky=tilted))
    again = around.revisit(ROLL, none)
    assert again.pointing.roll_deg == ROLL + 0.2 == around.pointing.roll_deg


def tilted_dust():
    """A sheet of dust that is brighter east of the star than north of it."""
    grid = PixelGrid.regular((9, 9), LOD, "arcsec", orientation=SkyOrientation(0.0, -1))
    x, y = grid.coordinates()
    cube = 1e-10 / (1 + (x / LOD) ** 2 / 9 + (y / LOD) ** 2)
    return ExovistaDisk(grid, [450.0, 600.0], jnp.stack((cube, cube)))


def test_what_one_image_cannot_serve_is_refused():
    """Fails if tilted dust is turned, or a planet is left where it no longer is."""
    alone = scene(valid=jnp.zeros(2, bool))
    none = background(alone, ready_for(sky=alone).passband, 0.0)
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


def moving_optics(stop=0.4):
    """A live stop with tip and tilt, on few pupil samples."""
    from physicaloptix.core import Field, PlaneKind
    from physicaloptix.elements import ModeBasis, SampledOptic
    from physicaloptix.live import LiveOptics
    from physicaloptix.path import OpticalPath, Stage

    pupil = PixelGrid.pupil(32)
    x, y = pupil.coordinates()
    radius = pupil.radius()
    lit, open_ = ((radius < edge).astype(float) for edge in (0.47, stop))
    path = OpticalPath((Stage("stop", SampledOptic(open_, pupil, PlaneKind.PUPIL)),))
    modes = ModeBasis(jnp.stack([x, y]), jnp.zeros(2), names=("tip", "tilt"))
    return LiveOptics(
        Field(lit + 0j, pupil, PlaneKind.PUPIL), path, BAND, 6.5, modes=modes
    )


@pytest.mark.parametrize(
    "differs", ["stop", "drift", "lattice", "area", "flat", "mirror"]
)
def test_a_table_and_its_observatory_say_the_same(differs):
    """Fails if a fact that another part states differently is taken."""
    optics = moving_optics()
    area = optics.open_area_m2()
    detector = chip(13)

    def made(optics=optics, area=area, drift=None, detector=detector, errors=None):
        part = Instrument(
            optics, "chip", RULE, Transmission([500.0, 550.0], [0.4, 0.6])
        )
        telescope = Telescope(area, drift, wavefront_error=errors)
        return Observatory(telescope, {"chip": detector}, {"cam": part})

    if differs == "area":
        for wrong in (0.5, 2.0):
            with pytest.raises(ValueError, match="entrance pupil"):
                made(area=wrong * area)
        return
    if differs == "lattice":
        points = lattice()
        wrong = PixelGrid.regular(
            points.shape,
            points.step,
            "arcsec",
            frame=Frame(525.0, 9.0, "circumscribed"),
        )
        with pytest.raises(ValueError, match="lambda/D"):
            reduce_to_apertures(ready_for(made()), CIRCLE, wrong)
        return
    table = reduce_to_apertures(ready_for(made()), CIRCLE, lattice())
    mirror = WavefrontErrorMap.zeros(WavefrontError(1.0, 1e-4, jnp.inf), 6.5, 4)
    other = {
        "flat": lambda: made(detector=chip(13, flat=uneven(13, 0))),
        "mirror": lambda: made(errors=mirror.draw(jax.random.key(17))),
        "stop": lambda: made(optics=moving_optics(0.3)),
        "drift": lambda: made(drift=Process(("tip",), [5.0], [100.0])),
    }[differs]()
    around = collect_background(ready_for(other))
    with pytest.raises(ValueError, match="table was made with"):
        around.counts(table, to_sky(3.0 * LOD, 0.0), PERFECT)


class HeldMask(Spot):
    """The spot, with a large array that a delivered table or a live mask has."""

    mask: jax.Array | None = None


def test_a_background_tells_optics_apart_without_their_arrays():
    """Fails if a background carries the arrays of its optics, or takes others for them.

    Of a mask of 262 kB it keeps 4 kB. The mirror image of the mask, whose rows are the
    parts that are summed, its conjugate, its negative and one of 16,384 samples that is
    a tenth larger make other optics. The rounding of every sample does not.
    """
    mask = jax.random.normal(jax.random.key(0), (128, 128), complex)

    def ready(mask):
        return ready_for(camera(HeldMask(mask=mask)))

    table = reduce_to_apertures(ready(mask), CIRCLE, lattice())
    around = collect_background(ready(mask * (1 + 4 * np.finfo(float).eps)))
    made_of = eqx.filter(around.made_of, eqx.is_array)
    assert sum(x.nbytes for x in jax.tree.leaves(made_of)) < mask.nbytes / 50
    here = to_sky(2.0 * LOD, 1.0 * LOD)
    assert not is_unknown(around.counts(table, here, PERFECT).status)
    changed = mask.at[77, 3].multiply(1.1)
    for other in (mask[:, ::-1], mask[::-1], mask.conj(), -mask, changed):
        with pytest.raises(ValueError, match="table was made with"):
            collect_background(ready(other)).counts(table, here, PERFECT)


@pytest.mark.parametrize("moved_by", ["drift", "slew"])
def test_the_predicted_wavefront_reaches_the_counts(moved_by):
    """Fails if a drift or a slew moves a drawn frame and not its mean or its time."""
    optics = moving_optics()
    part = Instrument(optics, "chip", RULE, Transmission([500.0, 550.0], [0.4, 0.6]))
    drift = Process(("tip",), [100.0], [1e6])
    kick = Gaussian(("tip",), [100.0], [[1.0]]) if moved_by == "slew" else None

    def background_of(drift, kick):
        made = Observatory(
            Telescope(optics.open_area_m2(), drift), {"chip": chip(13)}, {"cam": part}
        )
        lone = eqx.tree_at(lambda s: (s.disk, s.local_zodi), scene(), (None, None))
        sky = {"a": lone}
        ready = prepare(sky, made, visit(slew_kick_nm=kick))
        return collect_background(ready).parts

    moved = background_of(drift, kick)
    still = background_of(None, None) if kick is None else background_of(drift, None)
    assert jnp.abs(moved - still).max() > 0.02 * still.max()


def star_only(**where):
    """A star without planets, with the same flux at every wavelength."""
    orbit = dict.fromkeys(("a_AU", "e", "i_rad", "W_rad", "w_rad", "M0_rad"), ())
    return Scene.from_classical(
        FlatStar(3e6),
        planets=(),
        star_mass_Msun=1.0,
        planet_mass_Msun=(),
        dist_pc=10.0,
        **orbit,
        dust_free=True,
        **where,
    )


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="a live optic makes its images of an even sky, three times")
@pytest.mark.parametrize("temperature_K, nm", [(270.0, 2000.0), (290.0, 1600.0)])
def test_warm_parts_are_a_black_body_into_the_etendue(temperature_K, nm):
    """Fails if warm light misses a loss or a solid angle, or the stop cuts it behind.

    The Planck photon radiance times the emissivity is integrated here over 10 nm. A
    pixel sees it with 30 m^2 times its solid angle, half of it passes the filter and
    0.8 of that becomes electrons, for an hour. From behind the stop that is what every
    pixel gets: the stop takes none of it, though it passes less than the pupil. Ahead
    of the coronagraph it is an even sky: mask and stop act on it as on the local sky.
    """
    ends = [nm - 5, nm + 5]
    wave = np.linspace(*ends, 4001)
    x = h * c / (wave * nm2m * k_B * temperature_K)
    planck = 2 * c / (wave * nm2m) ** 4 / np.expm1(x) * nm2m
    radiance = np.trapezoid(planck * np.interp(wave, ends, [0.04, 0.06]), wave)
    electrons = radiance * 30.0 * (PIXEL * arcsec2rad) ** 2 * 0.5 * 0.8 * 3600.0

    band = Band(*ends)
    optics = vortex(band)

    surface = WarmSurface(temperature_K, Transmission(ends, [0.04, 0.06]))
    flat_sky = PrecomputedZodi(ends, jnp.ones(2) / arcsec2rad**2, held="linear")
    sky = {"a": star_only(local_zodi=flat_sky)}
    rule = BandRule.from_band(band, order=4)

    def light(ahead, behind):
        instrument = Instrument(
            optics, "chip", rule, Transmission(ends, [0.5, 0.5]), warm_surfaces=behind
        )
        telescope = Telescope(30.0, warm_surfaces=ahead)
        cam = Observatory(telescope, {"chip": chip(9)}, {"cam": instrument})
        return expected(sky, cam, visit())[1].charge.data

    cold = light({}, {})
    np.testing.assert_array_equal(cold[4], 0.0)
    behind = light({}, {"filter": surface})
    np.testing.assert_allclose(behind[4], electrons, rtol=1e-6)
    np.testing.assert_array_equal(behind[:4], cold[:4])
    # The same black body ahead of the coronagraph is an even sky of that radiance.
    ahead = light({"primary": surface}, {})[4]
    assert cold[3].min() < 0.9 * cold[3].max()
    per_sr = background(sky["a"], rule, 0.0)
    per_sky = cold[3] / (rule.weights_nm @ per_sr)
    np.testing.assert_allclose(ahead, per_sky * radiance, rtol=1e-3)
    # Surfaces add, and the two places do.
    both = light({"primary": surface, "secondary": surface}, {"filter": surface})
    np.testing.assert_allclose(both[4], 2 * ahead + behind[4], rtol=1e-12)


@vv.case("image-radiometry", "cross-code-benchmark")
def test_a_pixel_gets_the_rate_of_pyedith():
    """Fails if a pixel gets another rate than in pyEDITH's thermal background.

    ``calculate_CRbth`` of pyEDITH (``exposure_time_calculator.py``, commit 6019fc5)
    gives ``PYEDITH`` electrons per second for mirrors of 290 K and emissivity 0.638,
    at 1.8 micron over 1 nm, 28.27433388 m^2 and a solid angle of (lambda / 6 m)^2,
    with every photon counted. The pixel here has that solid angle, and the surface
    sits behind the stop.
    """
    band = Band(1799.5, 1800.5)
    # Sixteen pixels, fine enough to sample the light, fill that solid angle.
    side_arcsec = 1.8e-6 / 6.0 / arcsec2rad
    detector = IntegratingDetector(
        DetectorHardware(pixel_scale_arcsec=side_arcsec / 4, shape=(4, 4), qe=1.0)
    )
    rule = BandRule.from_band(band, order=2)
    gain = Transmission([band.low_nm, band.high_nm], [1.0, 1.0])
    warm = {"filter": WarmSurface(290.0, 0.638)}
    instrument = Instrument(vortex(band), "chip", rule, gain, warm_surfaces=warm)
    telescope = Telescope(28.27433388)
    cam = Observatory(telescope, {"chip": detector}, {"cam": instrument})
    got = expected({"a": star_only()}, cam, visit())[1].charge.data[4].sum()
    # The pixel counts the whole nanometer, and pyEDITH the radiance at its middle.
    np.testing.assert_allclose(got / 3600.0, PYEDITH, rtol=2e-5)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="the law, the simulator, a table and a response compile")
def test_warm_parts_reach_the_law_the_frames_and_the_time():
    """Fails if a route leaves the warm light out, or takes it without its noise."""
    sky, cold, exposure = {"a": scene()}, camera(), visit()
    warm = warmed(cold)
    glow = expected(sky, warm, exposure)[1].charge.data[4]
    assert glow.min() > 1
    # The simulator and the law take optics made of arrays, which the spot is not.
    toy = camera(ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24))
    cams = (toy, warmed(toy))
    glow_toy = expected(sky, cams[1], exposure)[1].charge.data[4]
    drawn = [simulate(sky, c, [exposure], jax.random.key(1))[0].data for c in cams]
    np.testing.assert_allclose(jnp.sum(drawn[1] - drawn[0]), glow_toy.sum(), rtol=0.2)
    before, after = (law(sky, c, [exposure]) for c in cams)
    np.testing.assert_allclose(
        after.charge[exposure.identity] - before.charge[exposure.identity],
        glow_toy,
        rtol=1e-9,
    )

    table = reduce_to_apertures(ready_for(cold), CIRCLE, lattice(count=4))
    place = to_sky(1.7 * LOD, 0.7 * LOD)
    without, with_ = (
        collect_background(ready_for(cam)).counts(table, place, PERFECT)
        for cam in (cold, warm)
    )
    added = with_.background[:, 4]
    assert without.background[0, 4] == 0 and added[0] > 0 and added[1] > 0
    # Photon noise in each pixel, times the excess noise of this array.
    mean, variance = collect_background(ready_for(warm)).parts[:, 4]
    np.testing.assert_allclose(variance, 1.3 * mean, rtol=1e-12)
    np.testing.assert_array_equal(with_.background[:, :4], without.background[:, :4])
    assert with_.visit_time_s(FLUX, 7.0) > without.visit_time_s(FLUX, 7.0)

    found = source_response(sky, warm, exposure, planet=0)
    assert list(found.levels) == ["a.disk", "a.local_sky", "a.thermal"]
    np.testing.assert_allclose(found.levels["a.thermal"], glow, rtol=1e-9)

    # Behind the stop the optics are not asked: an optic that cannot take its mask
    # out gives an even glow too.
    behind = camera(warm_surfaces={"filter": WarmSurface(1000.0, 0.5)})
    even = expected(sky, behind, exposure)[1].charge.data[4]
    assert even.min() > 1
    np.testing.assert_allclose(even, even[0, 0], rtol=1e-12)
