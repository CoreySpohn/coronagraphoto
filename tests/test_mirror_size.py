"""The diameter of the mirror as a number, against telescopes built for each size.

A mirror s times as wide as the drawing of the optics sees every angle on the sky s
times as large in that drawing, and collects s^2 times the light. So a telescope built
for the size, with its mask, pixels and pose scaled by 1/s in angle and no
``diameter_m``, records the same as one drawing at that size.
"""

import dataclasses

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad, c, h, k_B, nm2m
from hwoutils.epoch import Epoch
from hwoutils.status import is_unknown
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid, SkyOrientation
from optixstuff.light import BandRule, Image, Lattice
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from orbix.testing import FixedObserver
from skyscapes.disk import AYOExozodi
from skyscapes.light import sources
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
from coronagraphoto.observation import COMPONENTS, collect, source_response
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint

D0 = 6.5
SIZES = (5.0, 8.0, 15.0)
BAND = Band(500.0, 520.0)
RULE = BandRule.from_band(BAND, order=3)
NM = BAND.center_nm
LOD = NM * nm2m / D0 / arcsec2rad
PIXEL = 0.4 * LOD
PERIOD = 12 * LOD
PLAN = FramePlan(100.0, 4)
ERROR_MAS = 0.4
QE, PASSED, SURVIVAL = 0.8, 0.5, 0.9


def chip(scale=1.0, shape=33, **parts):
    """A detector whose pixels are ``scale`` times those of the drawing."""
    hardware = Hardware(
        pixel_scale_arcsec=PIXEL * scale,
        shape=(shape, shape),
        qe=QE,
        survival_fraction=SURVIVAL,
        **parts,
    )
    return IntegratingDetector(hardware, 2)


def toy(size=D0, order=24):
    """The coronagraph drawn for a mirror of ``size``: its mask is fixed in lambda/D."""
    return ToyCoronagraph(BAND, size, PERIOD * D0 / size, order=order)


def observatory(optics, detector, telescope, **parts):
    """One instrument that passes half of the light."""
    gain = Transmission([495.0, 525.0], [PASSED, PASSED])
    instrument = Instrument(optics, "chip", RULE, gain, **parts)
    return Observatory(telescope, {"chip": detector}, {"cam": instrument})


def built(size, order=24, **mirrors):
    """A telescope built for one size, with its area typed and no diameter."""
    telescope = Telescope(
        np.pi / 4 * size**2, pointing_error_mas=(ERROR_MAS, ERROR_MAS), **mirrors
    )
    return observatory(toy(size, order), chip(D0 / size), telescope)


def magnified(size, order=24, **mirrors):
    """The drawing at ``D0``, behind a mirror of ``size``."""
    telescope = Telescope(
        diameter_m=size, pointing_error_mas=(ERROR_MAS, ERROR_MAS), **mirrors
    )
    return observatory(toy(order=order), chip(), telescope)


def scene(
    star=3e8, contrast=2e-6, diameter_arcsec=0.03 * LOD, dust=3.0, sky=0.3, **behind
):
    """A star with a width, one planet, dust and an even sky."""
    span = [450.0, 600.0]
    model = GridPhysicalModel(
        jnp.linspace(*span, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((1, 4, 3), contrast),
        held="linear",
    )
    zodi = PrecomputedZodi(span, jnp.full(2, sky / arcsec2rad**2), held="linear")
    return Scene.from_classical(
        FlatStar(star, diameter_arcsec),
        Planet(jnp.ones(1), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.asarray([0.2]),
        e=0.0,
        i_rad=0.4,
        W_rad=0.3,
        w_rad=0.0,
        M0_rad=5.2,
        disk=None if dust is None else AYOExozodi(dust, inner_radius_AU=0.1),
        dust_free=True,
        local_zodi=zodi,
        **behind,
    )


def ready(made, sky=None, offset_arcsec=(0.002, -0.001), **parts):
    """One exposure, long enough for the planet to move, with a pointing offset."""
    pointing = Pointing(20.0, jnp.asarray(offset_arcsec))
    visit = Exposure(
        "one",
        target="a",
        instrument="cam",
        start_s=0.0,
        pointing=pointing,
        plan=PLAN,
        **parts,
    )
    return prepare({"a": scene() if sky is None else sky}, made, visit)


@pytest.fixture(scope="module", params=SIZES)
def pair(request):
    """The charge of one size, built for it and magnified to it."""
    size = request.param
    mirrors = {"warm_surfaces": {"mirrors": WarmSurface(900.0, 0.5)}}
    mirrors["observer"] = FixedObserver(jnp.zeros(3))
    place = dict(east_arcsec=[-0.03], north_arcsec=[0.02], spectra=[FlatStar(500.0)])
    sky = scene(
        field_sources=FieldSources.from_sources(**place),
        field_galaxies=FieldGalaxies.from_galaxies(
            half_light_radius_arcsec=0.01, sersic_index=2.0, **place
        ),
        epoch=Epoch(2466154.5),
        ra_deg=0.0,
        dec_deg=0.0,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
    )
    return tuple(
        collect(ready(make(size, **mirrors), sky)) for make in (built, magnified)
    )


@pytest.mark.medium(reason="draws the toy coronagraph for two telescopes")
@pytest.mark.parametrize("part", COMPONENTS)
def test_a_magnified_sky_is_a_telescope_built_for_the_size(pair, part):
    """Fails if anything that the size changes is scaled wrong, or left unscaled.

    The planet moves and is read at two places, so it agrees to 1e-8 and the rest to
    roundoff.
    """
    want, got = (np.asarray(one.charge.data[COMPONENTS.index(part)]) for one in pair)
    assert want.any()
    np.testing.assert_allclose(
        got, want, rtol=0, atol=(1e-8 if part == "planet" else 1e-12) * want.max()
    )


@pytest.mark.medium(reason="draws the toy coronagraph for two telescopes")
def test_the_slope_with_the_diameter_runs_through_every_part():
    """Fails if the size reaches a part of the light only as a number, not a slope."""
    sky = scene()

    def total(size):
        charge = collect(ready(magnified(size), sky)).charge.data
        return charge.sum(axis=(1, 2))

    size, step = 8.0, 1e-3
    slope = jax.jacfwd(total)(size)
    by_hand = (total(size + step) - total(size - step)) / (2 * step)
    # The light of an even sky does not depend on the size: its difference is rounding.
    lit = np.abs(by_hand) > 1e-9 * total(size)
    assert lit.sum() >= 3
    np.testing.assert_allclose(slope[lit], by_hand[lit], rtol=3e-4)


@pytest.mark.medium(reason="draws the toy coronagraph for ten sizes")
def test_ten_sizes_compile_once():
    """Fails if a size is part of the compiled program."""
    traces = []
    made, sky = magnified(D0), scene()

    def charge(size):
        traces.append(None)
        other = eqx.tree_at(lambda o: o.telescope.diameter_m, made, size)
        return collect(ready(other, sky)).charge.data.sum()

    sizes = jnp.linspace(5.0, 15.0, 10)
    together = jax.jit(jax.vmap(charge))(sizes)
    assert len(traces) == 1
    np.testing.assert_allclose(together[7], charge(sizes[7]), rtol=1e-12)


@pytest.mark.slow(reason="makes a table and images for two telescopes, about 30 s")
def test_one_aperture_table_serves_every_size():
    """Fails if a table is read at the angle on the sky, or holds a size."""
    frame = Frame(NM, D0, "circumscribed")
    places = PixelGrid.regular(
        (9, 9), PIXEL / 2, "arcsec", center=(-10, 0), frame=frame
    )
    aperture = Circular(0.7)
    # An optic that places all samples, so that no sum is unknown.
    order = 48
    table = reduce_to_apertures(ready(magnified(D0, order)), aperture, places)
    none = Subtraction(
        star_residual=0.0,
        disk_residual=0.0,
        rolls=2,
        reference_share=0.0,
        basis="a test",
    )
    for size in SIZES:
        scale = D0 / size
        own = PixelGrid.regular(
            (9, 9), PIXEL * scale / 2, "arcsec", center=(-10, 0),
            frame=Frame(NM, size, "circumscribed"),
        )  # fmt: skip
        other = reduce_to_apertures(ready(built(size, order)), aperture, own)
        np.testing.assert_allclose(table.throughput, other.throughput, rtol=1e-12)
        here = jnp.stack(places.pixel_to_unit(*np.array([4.15, 3.85]))) * scale
        offset = jnp.stack(SkyOrientation(20.0, -1).detector_to_sky(*here))
        counts = [
            collect_background(ready(made), 0).counts(one, offset, none)
            for made, one in (
                (built(size, order), other),
                (magnified(size, order), table),
            )
        ]
        assert not is_unknown(counts[0].status) and (counts[0].response > 0).all()
        np.testing.assert_allclose(counts[1].response, counts[0].response, rtol=1e-12)
        np.testing.assert_allclose(
            counts[1].background, counts[0].background, rtol=1e-8, atol=1e-12
        )


class Even(AbstractOptics):
    """A spot that lets through the same share everywhere, and an even sky in full."""

    diameter_m: float = eqx.field(static=True, default=D0)
    support: Support = Support(1e9, "all of the plane")
    passed: float = 0.6

    @property
    def open_share(self):
        """A pupil with an obstruction."""
        return 0.8

    def lattice(self, grid):
        """Few points, a lambda/D apart."""
        points = PixelGrid.regular((21, 21), LOD, "arcsec")
        return Lattice(points, 1 / LOD, points=None)

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """One spot at the source."""
        x, y = grid.coordinates()
        square = (x - offset_arcsec[0]) ** 2 + (y - offset_arcsec[1]) ** 2
        width = 0.4 * LOD
        spot = jnp.exp(-square / (2 * width**2)) / (2 * np.pi * width**2)
        data = jnp.broadcast_to(self.passed * spot, (len(nodes_nm), *grid.shape))
        words = jnp.zeros(grid.shape, jnp.int32)
        return Image(data, words, grid, ("node",), "density", 1 / LOD)

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None):
        """An even sky of the same share."""
        density = self.passed * arcsec2rad**2 * jnp.sum(light)
        words = jnp.zeros(grid.shape, jnp.int32)
        data = jnp.full(grid.shape, density)
        return Image(data, words, grid, (), "density", 1 / LOD)


def even(size, shape=73, **mirrors):
    """The even optic behind a mirror of ``size``, on a large array."""
    telescope = Telescope(diameter_m=size, **mirrors)
    return observatory(Even(), chip(shape=shape), telescope)


@pytest.mark.medium(reason="images of a large array at four sizes")
def test_the_time_of_a_visit_is_the_one_worked_out_by_hand():
    """Fails if the area, the sky or the place of the planet takes a wrong power of s.

    A planet of P e-/s over a sky of B under the circle at 6.5 m, no star, dust, dark
    or reads, and the sky measured beside it. At s times the width the planet gives
    P s^2 and the sky stays B, so the time to a ratio n is
    n^2 (P s^2 + 2 B) / (P^2 s^4). The planet stands 13 pixels out in the drawing of
    6.5 m, which the sizes turn into 8, 13, 16 and 30 whole pixels.
    """
    frame = Frame(NM, D0, "circumscribed")
    places = PixelGrid.regular((37, 37), PIXEL, "arcsec", center=(-5, 18), frame=frame)
    sky = scene(star=0.0, dust=None, sky=30.0)
    table = reduce_to_apertures(ready(even(D0), sky, (0.0, 0.0)), IdealCircle(0.7),
                                places)  # fmt: skip
    none = Subtraction(
        star_residual=0.0,
        disk_residual=0.0,
        rolls=2,
        reference_share=0.0,
        basis="a test",
    )
    flux = jnp.full(RULE.nodes_nm.shape, 2e-3)
    here = jnp.stack(SkyOrientation(20.0, -1).detector_to_sky(13 * PIXEL, 0.0))

    def counts(size):
        around = collect_background(ready(even(size), sky, (0.0, 0.0)))
        return around.counts(table, here, none), around.live_time_s

    one, live = counts(D0)
    signal = one.response[0] @ flux / live
    background = one.background[0].sum() / live

    def by_hand(size, n=7.0):
        s = size / D0
        return n**2 * (signal * s**2 + 2 * background) / (signal**2 * s**4)

    def time(size):
        return counts(size)[0].visit_time_s(flux, 7.0)

    for size in (4.0, D0, 8.0, 15.0):
        np.testing.assert_allclose(time(size), by_hand(size), rtol=1e-10)
        np.testing.assert_allclose(
            jax.grad(time)(size), jax.grad(by_hand)(size), rtol=1e-10
        )


@pytest.mark.parametrize("behind", [False, True], ids=["ahead", "behind"])
def test_the_glow_of_a_warm_part_in_a_pixel_does_not_depend_on_the_size(behind):
    """Fails if the area and the sky angle of a pixel do not cancel.

    Area times solid angle of a pixel is fixed by the drawing, so the electrons that a
    warm black body puts in a pixel are those of 6.5 m at every size. They are worked
    out here from the law of Planck.
    """
    temperature, emissivity = 900.0, 0.5
    surfaces = {"warm": WarmSurface(temperature, emissivity)}
    nodes, weights = np.polynomial.legendre.leggauss(40)
    meters = (510.0 + 10.0 * nodes) * nm2m
    planck = 2 * c / meters**4 / np.expm1(h * c / (meters * k_B * temperature))
    radiance = emissivity * np.sum(10.0 * nm2m * weights * planck)
    area = 0.8 * np.pi / 4 * D0**2
    through = 1.0 if behind else 0.6
    rate = radiance * area * (PIXEL * arcsec2rad) ** 2 * PASSED * QE * SURVIVAL
    want = rate * through * PLAN.live_time_s
    gain = Transmission([495.0, 525.0], [PASSED, PASSED])
    rule = BandRule.from_band(BAND, order=8)
    for size in (D0, 15.0):
        mirrors = {} if behind else {"warm_surfaces": surfaces}
        parts = {"warm_surfaces": surfaces} if behind else {}
        instrument = Instrument(Even(), "chip", rule, gain, **parts)
        made = Observatory(
            Telescope(diameter_m=size, **mirrors),
            {"chip": chip(shape=9)},
            {"cam": instrument},
        )
        charge = collect(ready(made, scene(sky=0.0, dust=None))).charge.data
        got = charge[COMPONENTS.index("thermal")]
        np.testing.assert_allclose(got, want, rtol=1e-6)


def test_the_area_is_made_from_the_diameter_and_the_open_share():
    """Fails if the area is not the open share times the disk, or is typed as well."""
    made = even(8.0, shape=9)
    instrument = made.instruments["cam"]
    np.testing.assert_allclose(
        instrument.collecting_area_m2(made.telescope), 0.8 * np.pi / 4 * 64
    )
    with pytest.raises(ValueError, match="leave area_m2 out"):
        observatory(toy(), chip(shape=9), Telescope(30.0, diameter_m=8.0))
    with pytest.raises(ValueError, match="area_m2 or diameter_m"):
        Telescope()


class Silent(Even):
    """An optic that cannot say its open share."""

    @property
    def open_share(self):
        """Nobody knows it."""
        return None


class Undrawn(Even):
    """An optic that does not say what it was drawn for."""

    diameter_m: None = None


@pytest.mark.parametrize("optics", [Even, Silent, toy])
def test_a_diameter_that_is_typed_as_an_area_is_refused(optics):
    """Fails if ``Telescope(6.5)`` makes every image five times too faint in silence.

    One optic knows its open share, as a coronagraph package does, one does not, and a
    toy stands in for a mirror with gaps.
    """
    with pytest.raises(ValueError, match="diameter_m="):
        observatory(optics(), chip(shape=9), Telescope(D0))
    observatory(optics(), chip(shape=9), Telescope(0.78 * np.pi / 4 * D0**2))


def test_optics_without_a_share_take_the_area_of_the_mirror_as_drawn():
    """Fails if an area or a rate of the drawing is not scaled by the square of s."""
    with pytest.raises(ValueError, match="open share"):
        observatory(Silent(), chip(shape=9), Telescope(diameter_m=8.0))
    made = observatory(Silent(), chip(shape=9), Telescope(25.0, diameter_m=8.0))
    part, detector = made.instruments["cam"], made.detectors["chip"]
    np.testing.assert_allclose(
        part.collecting_area_m2(made.telescope), 25.0 * (8.0 / D0) ** 2
    )
    measured = ZeroPoint(1e8, Transmission([500.0, 520.0], [1.0, 1.0]), None)
    part = dataclasses.replace(part, gain=measured)
    drawn, wide = (part.response(t, detector) for t in (Telescope(25), made.telescope))
    np.testing.assert_allclose(wide, (8.0 / D0) ** 2 * drawn)


def test_optics_of_two_sizes_need_the_size_of_the_mirror():
    """Fails if drawings for two mirrors stand behind one without saying its size.

    Mirrors of 6.5 and 6.2 m are two, also if somebody meant one.
    """
    gain = Transmission([495.0, 525.0], [PASSED, PASSED])
    instruments = {
        "large": Instrument(toy(), "chip", RULE, gain),
        "small": Instrument(toy(6.2), "chip", RULE, gain),
    }
    chips = {"chip": chip(shape=9)}
    with pytest.raises(ValueError, match="different sizes"):
        Observatory(Telescope(33.0), chips, instruments)
    Observatory(Telescope(diameter_m=8.0), chips, instruments)
    with pytest.raises(ValueError, match="do not say what diameter"):
        observatory(Undrawn(), chip(shape=9), Telescope(diameter_m=8.0))


def test_a_planet_is_refused_within_reach_of_a_source_on_the_sky():
    """Fails if the reach of a law's light is measured in the drawing, not on the sky.

    One lambda/D of 6.5 m on the sky is half of it at 13 m.
    """
    sky = {"a": scene()}
    made = magnified(13.0)
    visit = Exposure(
        "one", target="a", instrument="cam", start_s=0.0, pointing=Pointing(20.0),
        plan=PLAN,
    )  # fmt: skip
    place = prepare(sky, made, visit).scene
    seen = sources(place, RULE, 0.0, 400.0).offset_arcsec[1]
    for apart, refused in ((0.3 * LOD, True), (0.7 * LOD, False)):
        offset = seen + jnp.asarray([apart, 0.0])
        if refused:
            with pytest.raises(ValueError, match="of this place"):
                source_response(sky, made, visit, offset_arcsec=offset)
        else:
            source_response(sky, made, visit, offset_arcsec=offset)
    # A planet that the scene marks as absent has the place of the star in its arrays,
    # and is in nobody's way.
    gone = eqx.tree_at(lambda s: s.valid, sky["a"], jnp.array([False]))
    source_response({"a": gone}, made, visit, offset_arcsec=[0.3 * LOD, 0.0])
