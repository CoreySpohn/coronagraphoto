"""Absolute electron counts, detector geometry and exposure derivatives."""

from dataclasses import replace

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import skyscapes.light
from chargedup import DetectorHardware, InterpixelCapacitance
from chargedup.counting import CountingDetector
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad, d2s
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.status import (
    BLUR_LEFT_OUT,
    HEAD_ACCURACY,
    SOURCE_LEFT_OUT,
    is_unknown,
)
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan, Pointing
from optixstuff.camera import AbstractCamera
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Lattice, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph, ToySpectrograph
from skyscapes.disk import AbstractDisk, AYOExozodi
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.leftover import EvenLight, Leftover
from coronagraphoto.observation import (
    COMPONENTS,
    collect,
    detector_places,
    expected,
    place_responses,
    read,
    source_response,
)
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from coronagraphoto.visit import law

pytestmark = pytest.mark.float64_only(reason="coadded light and window derivatives")
BAND = Band(3300.0, 3310.0)
RULE = BandRule.from_band(BAND, order=2)
PLAN = FramePlan(10.0, 2)


class Relay(AbstractOptics):
    """A uniform calibration patch with a small lattice and a finite field.

    An even sky lies on all nine points, 0.09 square arcsec. The dust of a scene is put
    on the square of 0.2 arcsec between the outer points, and what an even sky sends
    from around it stands for the rest.
    """

    support: Support | None
    inner_arcsec: float = eqx.field(static=True, default=0.0)
    cutoff: float = eqx.field(static=True, default=1.0)
    diameter_m: None = None

    def lattice(self, grid):
        """A square of 0.2 arcsec for extended light, centered on the mask."""
        points = PixelGrid.regular((3, 3), 0.1, "arcsec")
        return Lattice(points, 1.0, points=None)

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """One density across the detector, independent of wavelength."""
        return self.focal_field(
            offset_arcsec, diameter_arcsec, nodes_nm[0], grid, wavefront, pose
        ).intensity()

    def focal_field(
        self, offset_arcsec, diameter_arcsec, nm, grid, wavefront=None, pose=None
    ):
        """A plane wave with the calibrated amplitude."""
        amplitude = 0.5j if diameter_arcsec is None else 0.01j
        radius = jnp.linalg.norm(offset_arcsec)
        ok = radius < 0.15
        if diameter_arcsec is None:
            ok = ok & (radius >= self.inner_arcsec)
        status = self.mark_source(ok, offset_arcsec, diameter_arcsec, grid, pose)
        data = jnp.full((1, *grid.shape), jnp.where(ok, amplitude, 0))
        return FocalField(data, [1.0], status, grid, self.cutoff)


class Walled(Relay):
    """The same optic with nothing but the square of 0.2 arcsec in view."""

    def uniform(self, light, nodes_nm, grid, wavefront=None, pose=None):
        """An even sky that ends with the square."""
        whole = super().uniform(light, nodes_nm, grid, wavefront, pose)
        return replace(whole, data=whole.data * 0.2**2 / 0.3**2)


class GradientDisk(AbstractDisk):
    """An affine disk with known integral in every square."""

    flux_scale: jax.Array
    slope: jax.Array

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        value = 50 + self.slope * (east_arcsec + 2 * north_arcsec)
        return (
            jnp.ones(jnp.shape(wavelength_nm) + (1,) * east_arcsec.ndim)
            * value
            / arcsec2rad**2
        )


def system(axes=(1.0,), valid=None, dust=False):
    """Circular face-on orbits initially due north, constant spectral contrasts."""
    count = len(axes)
    model = GridPhysicalModel(
        jnp.linspace(3200, 3400, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((count, 4, 3), 0.001),
        held="linear",
    )
    return Scene.from_classical(
        FlatStar(100.0, 0.001),
        Planet(jnp.ones(count), model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=jnp.asarray(axes),
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        valid=valid,
        disk=GradientDisk(jnp.array(1.0), jnp.array(0.0)) if dust else None,
        dust_free=True,
        local_zodi=PrecomputedZodi(
            [3200, 3400], jnp.full(2, 5 / arcsec2rad**2), held="linear"
        )
        if dust
        else None,
    )


def camera(optic=None, shape=(3, 3), pitch=0.063, area=25.4, **parts):
    """Two integrations with detector backgrounds and an electronic offset."""
    if optic is None:
        optic = Relay(Support(0.03, "uniform exterior test density"))
    hardware = DetectorHardware(
        pixel_scale_arcsec=pitch,
        shape=shape,
        qe=0.8,
        dark_current_e_per_pixel_s=0.01,
        clock_induced_charge_e_per_pixel_frame=0.03,
        read_noise_e_rms=2.0,
        **parts,
    )
    detector = IntegratingDetector(hardware, offset_e=3.0)
    gain = Transmission([3300, 3310], [0.5, 0.5])
    instrument = Instrument(optic, "array", RULE, gain, Pose([0.0, 0.0]))
    return Observatory(Telescope(area), {"array": detector}, {"band": instrument})


def visit(roll=0.0, start=-10.0, plan=PLAN, **parts):
    """Center the short exposure on the orbit epoch."""
    return Exposure(
        "one",
        target="a",
        instrument="band",
        start_s=start,
        pointing=roll if isinstance(roll, Pointing) else Pointing(roll),
        plan=plan,
        **parts,
    )


def charges(*args, **options):
    """The charge of each component in the pixels."""
    return expected(*args, **options)[1].charge.data


@vv.case("image-radiometry", "code-verification")
def test_hand_count():
    """Known photon budget with a 256 ULP allowance for quadrature and FFT.

    The star gives 100 photons/s/m^2/nm on 25.4 m^2 for 20 s in 10 nm, of which 0.4 are
    counted. The dust is as even as the local sky and ten times as bright.
    """
    scene = system(dust=True)
    obs, exposure = camera(), visit()
    args = {"a": scene}, obs, exposure
    truth = np.array([0.08065008, 0.2016252, 9.073134, 0.9073134])
    rtol = float(ulps(256, 1.0))
    for nodes in (None, 1):
        record, light = expected(*args, nodes=nodes)
        assert light.charge.axes == ("component",) and record.measure == "total"
        wanted = np.broadcast_to(
            np.append(truth, [0, 0])[:, None, None], (6, 3, 3)
        )  # nothing warm, nothing behind
        np.testing.assert_allclose(light.charge.data, wanted, rtol=rtol)
        np.testing.assert_allclose(record.data, truth.sum() + 3.26, rtol=rtol)
        np.testing.assert_allclose(light.starlight_e, 203200.0, rtol=rtol)
        assert not np.any(is_unknown(light.charge.status))
        assert not np.any(is_unknown(record.status))
        np.testing.assert_array_equal(light.missing_e, 0)
    detector = obs.detectors["array"]
    variance = detector.variance(light.charge.data.sum(0), PLAN)
    np.testing.assert_allclose(variance, truth.sum() + 0.26 + 8, rtol=rtol)


@vv.case("image-radiometry", "code-verification")
def test_condense_after_spectral_losses():
    """A triangular line and a linear filter integrate exactly to roundoff.

    The line spans 4 nm at height 5, so the average is 1 over 10 nm.
    Its centroid sees 0.32 transmission. The band midpoint sees no line.
    """
    zodi = PrecomputedZodi(
        [3300, 3302, 3304, 3310], jnp.array([0, 5, 0, 0]) / arcsec2rad**2, held="linear"
    )
    sky = {"a": eqx.tree_at(lambda s: s.local_zodi, system(dust=True), zodi)}
    obs = eqx.tree_at(
        lambda o: o.instruments["band"].gain,
        camera(),
        Transmission([3300, 3310], [0.2, 0.8]),
    )
    for nodes in (None, 1):
        sky_e = charges(sky, obs, visit(), nodes=nodes)[3]
        np.testing.assert_allclose(
            sky_e, 0.9073134 / 5 * 0.32 / 0.5, rtol=float(ulps(1024, 1.0))
        )


@vv.case("image-geometry", "code-verification")
def test_roll_and_pointing():
    """The disk at the mask samples the inverse pointed sky, to FFT roundoff."""
    scene = eqx.tree_at(lambda s: s.disk.slope, system(dust=True), jnp.array(10.0))
    walled = Walled(Support(0.03, "uniform exterior test density"))
    obs = camera(walled).with_setting(
        "offset", lambda o: o.telescope.pointing_error_mas, [30, 10]
    )
    for roll, change in [(0.0, 0.03 - 2 * 0.01), (90.0, -0.01 - 2 * 0.03)]:
        disk = charges({"a": scene}, obs, visit(roll, settings=("offset",)))[2]
        np.testing.assert_allclose(
            disk, 4.032504 * (1 + change / 5), rtol=float(ulps(256, 1.0))
        )


@vv.case("image-geometry", "code-verification")
def test_missing_and_padded():
    """An absent outer planet changes neither the sum nor its local flags."""
    # Padding lands at the unplaceable origin of the point-source table.
    relay = Relay(Support(0.03, "uniform test wings"), inner_arcsec=0.05)
    obs = camera(relay, shape=(31, 31), pitch=0.02)
    present = system((1.0, 2.0, 4.0), jnp.ones(3, bool))

    def render(model, valid, exposure):
        scene = eqx.tree_at(lambda s: s.valid, present, valid)
        return expected({"a": scene}, model, exposure)[1]

    masks = jnp.array([[True, False, False], [True, True, True]])
    exposures = jax.tree.map(lambda *a: jnp.stack(a), visit(90.0), visit())
    mapped = eqx.filter_jit(
        eqx.debug.assert_max_traces(max_traces=1)(
            jax.vmap(render, in_axes=(None, 0, 0))
        )
    )
    batch = mapped(obs, masks, exposures)
    again = mapped(obs, masks[::-1], jax.tree.map(lambda x: x[::-1], exposures))
    words, missing = batch.charge.status, batch.missing_e
    np.testing.assert_array_equal(again.charge.status, words[::-1])
    np.testing.assert_array_equal(words[0], 0)
    np.testing.assert_array_equal(batch.charge.data[0], batch.charge.data[1])
    # Each planet has a thousandth of the light of the star.
    np.testing.assert_array_equal(missing[0], 0)
    np.testing.assert_allclose(
        missing[1], [0, 2 * 203.2, 0, 0, 0, 0], rtol=float(ulps(128, 1.0))
    )
    assert is_unknown(words[1, 1, 25, 15])
    rotated = mapped(obs, masks[::-1], exposures).charge.status
    assert is_unknown(rotated[0, 1, 15, 25])
    assert not is_unknown(rotated[0, 1, 25, 15])
    assert words[1, 1, 0, 0] == SOURCE_LEFT_OUT


class Ending(Relay):
    """An optic whose images of sources end within the field."""

    def columns(self, *args, **options):
        """Mark the samples far to the right, which no image reaches."""
        image = super().columns(*args, **options)
        x, _ = image.grid.coordinates()
        words = image.status | jnp.where(x > 0.4, SOURCE_LEFT_OUT, 0)
        return eqx.tree_at(lambda i: i.status, image, words)


@vv.case("image-geometry", "code-verification")
def test_light_beyond_the_reach_of_the_optics_is_marked():
    """Fails if a planet counts as lost because its image ends, or dust ends in silence.

    The field reaches 0.66 arcsec from the axis, the images of sources 0.4 to the right,
    and its dust square 0.1. The detector spreads a mark over the next pixel.
    """
    optic = Ending(Support(0.03, "uniform exterior test density"))
    scene = {"a": system(dust=True)}
    collected = expected(scene, camera(optic, shape=(21, 21)), visit())[1]
    np.testing.assert_array_equal(collected.missing_e, 0)
    planet, dust = np.asarray(collected.charge.status)[1:3]
    assert planet[10, 2] == 0 and planet[10, 20] == SOURCE_LEFT_OUT
    np.testing.assert_array_equal(dust[[0, 0, 20, 20], [0, 20, 0, 20]], SOURCE_LEFT_OUT)
    whole = camera(ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=62), (9, 9), 0.04)
    status = expected(scene, whole, visit(), nodes=1)[1].charge.status
    np.testing.assert_array_equal(status[2], 0)


@vv.case("image-readout", "code-verification")
def test_coupled_window():
    """All neighbors feed an interior window, in the mean and in the variance."""
    ipc = InterpixelCapacitance([[0.02, 0, 0.01]])
    obs = camera(shape=(7, 7), ipc=ipc)
    chip = IntegratingDetector(
        obs.detectors["array"].hardware, origin_yx=(2, 2), shape=(3, 3), offset_e=7.0
    )
    obs = eqx.tree_at(lambda o: o.detectors["array"], obs, chip)
    image, collected = expected({"a": system()}, obs, visit())
    charge = collected.charge
    assert charge.data.shape == (6, 5, 5) and image.data.shape == (3, 3)
    total = 0.08065008 + 0.2016252 + 0.26
    np.testing.assert_allclose(charge.data[1], 0.2016252, rtol=float(ulps(128, 1.0)))
    np.testing.assert_allclose(image.data, total + 7, rtol=float(ulps(128, 1.0)))
    variance = total * (0.02**2 + 0.97**2 + 0.01**2) + 8
    actual = chip.variance(charge.data.sum(0), PLAN)
    np.testing.assert_allclose(actual, variance, rtol=float(ulps(128, 1.0)))


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="finite differences through a masked pupil and detector")
def test_derivatives_and_command():
    """Central differences in four owners, scaled to order-one inputs."""
    scene = system()
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = camera(toy, pitch=0.022)
    command = Wavefront(toy.MODES, [6.0, 0.0, 0.0])
    exposure = visit(60.0, command=command)

    def signal(p):
        star, area, stop, yield_scale = p
        sky = {"a": eqx.tree_at(lambda s: s.star.flux_scale, scene, star)}
        model = eqx.tree_at(
            lambda o: (
                o.telescope.area_m2,
                o.instruments["band"].optics.stop,
                o.detectors["array"].hardware.survival_fraction,
            ),
            obs,
            (area * 25.4, stop * 0.6, yield_scale * 0.8),
        )
        return charges(sky, model, exposure)[1, 1, 2] * 100

    p = jnp.ones(4)
    assert jnp.all(jnp.abs(jax.grad(signal)(p)) > 0)
    check_grads(
        signal, (p,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-4, rtol=1e-4
    )
    drift = Wavefront(("defocus", "tip"), [3, 1])
    combined = Wavefront(toy.MODES, [7, 3, 0])
    left = charges({"a": scene}, obs, exposure, drift)
    right = charges({"a": scene}, obs, visit(60.0), combined)
    np.testing.assert_allclose(left, right, rtol=float(ulps(256, 1.0)))
    assert not jnp.array_equal(left, charges({"a": scene}, obs, exposure))


@vv.case("image-radiometry", "code-verification")
def test_a_command_adds_to_the_wavefront_of_the_optics():
    """Fails if a mirror that adds nothing erases what the optics have by themselves.

    A command of zero for one mode leaves the leak of a star behind 20 nm of defocus,
    which is not that of a perfect wavefront.
    """
    toy = ToyCoronagraph(
        BAND, 6.5, 1.4, stop=0.6, order=24, wavefront_nm=[0.0, 20.0, 0.0]
    )
    sky, obs = {"a": system()}, camera(toy, pitch=0.022)
    still = charges(sky, obs, visit())
    zero = Wavefront(("tip",), [0.0])
    for command in (zero, Wavefront(("astigmatism", "tip"), [0.0, 0.0])):
        same = charges(sky, obs, visit(command=command), zero)
        np.testing.assert_allclose(same, still, rtol=float(ulps(256, 1.0)))
    perfect = eqx.tree_at(lambda t: t.wavefront_nm, toy, jnp.zeros(3))
    clean = charges(sky, camera(perfect, pitch=0.022), visit())
    assert still[0].sum() > 1.01 * clean[0].sum()


@vv.case("image-radiometry", "code-verification")
def test_a_star_without_a_size_is_a_star():
    """Fails if a star of diameter zero is read from the data for planets.

    The test optic has one density for a star and 2500 times as much for a point.
    """
    scene = system()
    small = charges({"a": scene}, camera(), visit())[0]
    point = eqx.tree_at(lambda s: s.star.fixed_diameter_arcsec, scene, jnp.array(0.0))
    np.testing.assert_array_equal(charges({"a": point}, camera(), visit())[0], small)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("stop_deg", [None, 50.0])
def test_a_roll_error_turns_the_sky_as_a_roll_does(stop_deg):
    """Fails if the error of the roll is lost, or has no slope.

    A planet and dust, at a commanded roll of 30 degrees and an error of 0.2 degrees,
    are those of a roll of 30.2 degrees. The slope in the error is that of differences.
    """
    lod = np.degrees(3305e-9 / 6.5) * 3600
    toy = ToyCoronagraph(BAND, 6.5, 8 * lod, stop=0.6, order=34)
    obs = camera(toy, shape=(16, 16), pitch=0.45 * lod)
    sky = {"a": system(axes=(2.3 * lod * 10.0,), dust=True)}

    def error(o):
        return o.telescope.roll_error_deg

    stop = None if stop_deg is None else stop_deg + 0.2
    turned = Pointing(30.0, roll_stop_deg=stop_deg)
    off = eqx.tree_at(error, obs, jnp.array(0.2))
    np.testing.assert_allclose(
        charges(sky, off, visit(turned)),
        charges(sky, obs, visit(Pointing(30.2, roll_stop_deg=stop))),
        rtol=1e-12,
    )

    @jax.jit
    def record(value):
        trial = eqx.tree_at(error, obs, value)
        return expected(sky, trial, visit(turned))[0].data

    at, step = jnp.array(0.2), 1e-3
    slope = jax.jacfwd(record)(at)
    difference = (record(at + step) - record(at - step)) / (2 * step)
    assert jnp.abs(slope).max() > 0
    # tol: algorithm, central differences in steps of 1e-3 degrees
    np.testing.assert_allclose(
        slope, difference, rtol=0, atol=1e-6 * jnp.abs(slope).max()
    )


@vv.case("image-radiometry", "code-verification")
def test_a_spot_of_dust_lands_where_a_planet_of_its_light_does():
    """Fails if extended light is turned the other way from the light of planets.

    A planet due north, and a spot of dust a tenth of lambda/D wide at its place with
    its flux, behind a coronagraph at two rolls.
    """
    lod = np.degrees(3305e-9 / 6.5) * 3600
    toy = ToyCoronagraph(BAND, 6.5, 8 * lod, stop=0.6, order=34)
    obs = camera(toy, shape=(16, 16), pitch=0.45 * lod)
    scene = system(axes=(2.3 * lod * 10.0,), dust=True)
    place = sources(scene, RULE, 0.0, 1.0)
    east, north = np.asarray(place.offset_arcsec[1])
    flux = float(place.flux[1].mean())
    spot = Knot(jnp.ones(()), (float(east), float(north)), float(0.1 * lod), flux)
    scene = eqx.tree_at(lambda s: s.disk, scene, spot)
    y, x = np.indices((16, 16))
    for roll in (60.0, 105.0):
        light = charges({"a": scene}, obs, visit(roll))
        planet, dust = light[1], light[2]
        centers = [
            np.array([(x * image).sum(), (y * image).sum()]) / image.sum()
            for image in (planet, dust)
        ]
        # tol: physical, the lattice takes the spot, which widens a planet by 0.4%
        np.testing.assert_allclose(centers[1], centers[0], atol=0.1)
        np.testing.assert_allclose(dust.sum(), planet.sum(), rtol=0.02)


def counting(obs):
    """The same observatory with a detector that counts photons."""
    hardware = eqx.tree_at(
        lambda h: h.read_noise_e_rms, obs.detectors["array"].hardware, jnp.array(60.0)
    )
    counter = CountingDetector(hardware, em_gain=1000.0, threshold_e=300.0)
    return Observatory(obs.telescope, {"array": counter}, obs.instruments)


@vv.case("image-readout", "code-verification")
def test_a_counting_detector_counts_the_sum_of_the_light():
    """Fails if counts of the components are added, or the detector's marks are lost.

    At several electrons per frame nearly every frame counts once, whatever the number
    of components, and the detector cannot follow a pixel with hundreds. The count of
    a mean over time bins would be too high, by 21 percent in the brightest pixel of a
    planet that turns through 5 lambda/D.
    """
    obs = counting(camera())
    counter = obs.detectors["array"]
    image, collected = expected({"a": system(dust=True)}, obs, visit())
    charge = collected.charge.data
    own = counter.read_out(charge.sum(0), PLAN)
    np.testing.assert_array_equal(image.data, own)
    alone = jax.vmap(counter.read_out, (0, None))(charge, PLAN).sum(0)
    assert np.all(own < 2) and np.all(alone > 1.05 * own)
    with pytest.raises(ValueError, match="one exposure for each part"):
        expected({"a": system()}, obs, visit(), time_bins=2)
    bright = eqx.tree_at(lambda o: o.telescope.area_m2, obs, jnp.array(25400.0))
    lost, _ = expected({"a": system(dust=True)}, bright, visit())
    assert np.all(lost.status & HEAD_ACCURACY) and np.all(np.isnan(lost.data))


@vv.case("image-geometry", "code-verification")
def test_a_law_reads_the_charge_of_mapped_exposures():
    """Fails if the public path of a law differs from the prediction, or its slope.

    Four exposures differ in roll, start, length and drift. One mapped pass gives the
    mean, the variance and the derivative in a mode.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    sky, obs = {"a": system()}, camera(toy, pitch=0.022)
    visits = [visit(30.0 + 10 * i, i * d2s, FramePlan(5.0 + i, 2)) for i in range(4)]
    drift_nm = jnp.array([[0.0, 3.0], [2.0, 1.0], [-4.0, 5.0], [1.0, -6.0]])
    ready = [prepare(sky, obs, one) for one in visits]
    stacked = jax.tree.map(lambda *x: jnp.stack(x), *ready)

    def moments(ready, drift_nm):
        drift = Wavefront(("defocus", "tip"), drift_nm)
        total = collect(ready, drift).charge.weigh("component", jnp.ones(6))
        variance = ready.detector.variance(total.data, ready.plan)
        return jnp.stack((read(ready, total).data, variance))

    mapped = eqx.filter_jit(jax.vmap(moments))(stacked, drift_nm)
    slopes = eqx.filter_jit(jax.vmap(jax.jacfwd(moments, argnums=1)))(stacked, drift_nm)
    for i, one in enumerate(visits):
        drift = Wavefront(("defocus", "tip"), drift_nm[i])
        image = expected(sky, obs, one, drift)[0].data
        peak = float(image.max())
        np.testing.assert_allclose(mapped[i, 0], image, atol=ulps(64, peak), rtol=0)
        step = jnp.array([0.0, 1e-2])
        ends = [moments(ready[i], drift_nm[i] + sign * step) for sign in (1, -1)]
        difference = (ends[0] - ends[1]) / 2e-2
        np.testing.assert_allclose(
            slopes[i, ..., 1],
            difference,
            rtol=0,
            atol=1e-6 * float(abs(difference).max()),
        )


@vv.case("image-geometry", "code-verification")
def test_time_bins_split_the_exposure_evenly():
    """Fails if a bin has another part of the orbit, of the roll or of the light.

    Two frames of 5 days with 2 days of read between them span 12 days. Two bins equal
    two exposures of 6 days, each with 5 of 6 parts of its light.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = camera(toy, pitch=0.022, read_time_s=2 * d2s, overlaps_read=False)
    sky = {"a": system()}
    turning = Pointing(10.0, roll_stop_deg=58.0)
    whole = visit(turning, 0.0, FramePlan(5 * d2s, 2))
    image = charges(sky, obs, whole, time_bins=2)
    halves = [
        charges(sky, obs, visit(pointing, start_s, FramePlan(6 * d2s, 1)))
        for pointing, start_s in (
            (Pointing(10.0, roll_stop_deg=34.0), 0.0),
            (Pointing(34.0, roll_stop_deg=58.0), 6 * d2s),
        )
    ]
    np.testing.assert_allclose(image, 5 / 6 * sum(halves), rtol=float(ulps(1024, 1.0)))
    one = charges(sky, obs, whole)[1]
    assert jnp.max(abs(image[1] - one)) > 1e-3 * jnp.max(image[1])
    with pytest.raises(ValueError, match="time_bins"):
        expected(sky, obs, whole, time_bins=0)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="images at two time bins, and of a disk that turns")
def test_a_path_above_the_resolution_is_marked():
    """Fails if a long path has no mark, a short one has, or what holds still has one.

    A circular orbit of 0.1 arcsec moves by lambda/D (0.105 arcsec) in 64 days, and a
    turn back by 20 degrees moves a planet at 0.3 arcsec as far. In the disk each pixel
    has an arc of its own: the test optic resolves 1 arcsec, which a turn of two radians
    draws at 0.5 arcsec.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.55, order=24)
    obs = camera(toy, pitch=0.022)

    def words(axis_AU, days, turn_deg, **options):
        pointing = Pointing(60.0 - turn_deg / 2, roll_stop_deg=60.0 + turn_deg / 2)
        exposure = visit(pointing, -days / 2 * d2s, FramePlan(days * d2s, 1))
        sky = {"a": system((axis_AU,))}
        return expected(sky, obs, exposure, nodes=1, **options)[1].charge.status

    for axis_AU, short, long in (
        (1.0, (60, 0), (68, 0)),
        (3.0, (0.01, -19), (0.01, -21)),
    ):
        np.testing.assert_array_equal(words(axis_AU, *short), 0)
        marked = words(axis_AU, *long)
        np.testing.assert_array_equal(marked[1], BLUR_LEFT_OUT)
        np.testing.assert_array_equal(marked[0], 0)
        np.testing.assert_array_equal(words(axis_AU, *long, time_bins=2), 0)

    turning = visit(Pointing(0.0, roll_stop_deg=np.degrees(2.0)))
    sky, obs = {"a": system(dust=True)}, camera(shape=(17, 17))
    status = expected(sky, obs, turning)[1].charge.status
    assert status[2, 0, 0] & status[2, -1, -1] & BLUR_LEFT_OUT
    assert not status[2, 8, 8] & BLUR_LEFT_OUT
    np.testing.assert_array_equal(status[np.array([0, 1, 3])], 0)

    shifted = eqx.tree_at(
        lambda s: s.instruments["band"].pose.shift_arcsec, obs, jnp.array([0.126, 0.0])
    )
    disk = expected(sky, shifted, turning)[1].charge.status[2]
    # Shifting by two pixels shortens the right arc from 1.008 to 0.756 arcsec.
    assert disk[8, 0] & BLUR_LEFT_OUT
    assert not disk[8, 16] & BLUR_LEFT_OUT


class Knot(AbstractDisk):
    """Dust in one narrow spot, with the flux of a point source."""

    flux_scale: jax.Array
    place_arcsec: tuple = eqx.field(static=True)
    width_arcsec: float = eqx.field(static=True)
    flux: float = eqx.field(static=True)

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        east, north = self.place_arcsec
        r2 = (east_arcsec - east) ** 2 + (north_arcsec - north) ** 2
        area = 2 * np.pi * (self.width_arcsec * arcsec2rad) ** 2
        value = self.flux * jnp.exp(-r2 / self.width_arcsec**2 / 2) / area
        return jnp.ones(jnp.shape(wavelength_nm) + (1,) * value.ndim) * value


class Spot(AbstractDisk):
    """A Gaussian spot of dust, as narrow as the cells of an optic."""

    flux_scale: jax.Array
    width_arcsec: float = eqx.field(static=True)

    def _photon_radiance_at(
        self, wavelength_nm, time_d, east_arcsec, north_arcsec, **kwargs
    ):
        apart = jnp.hypot(east_arcsec - 0.13, north_arcsec - 0.06)
        value = jnp.exp(-((apart / self.width_arcsec) ** 2) / 2) / arcsec2rad**2
        return jnp.ones(jnp.shape(wavelength_nm) + (1,) * value.ndim) * value


@vv.case("image-geometry", "code-verification")
@pytest.mark.parametrize(
    ("axis_AU", "period_arcsec", "days", "turn_deg", "most"),
    [(1.0, 1.4, 20.0, 0.0, 5e-3), (3.0, 0.52, 0.01, 16.0, 1.5e-3)],
    ids=["orbit beside the dark line", "roll in the clear"],
)
def test_a_moving_source_keeps_the_mean_and_the_spread_of_its_path(
    axis_AU, period_arcsec, days, turn_deg, most
):
    """Fails if light that moves is drawn at one place, or at two that do not fit.

    An orbit, and then a roll, move a planet by 0.3 and by 0.8 lambda/D. At its mean
    place alone the peak would be off by 30 and by 5 percent. Two places at the right
    distance leave an error that falls as the fourth power of the number of time bins,
    and any other distance one that falls as the square. The first planet passes close
    to the null of the mask. A spot of dust turns with the roll.
    """
    toy = ToyCoronagraph(BAND, 6.5, period_arcsec, stop=0.55, order=24)
    scene = eqx.tree_at(
        lambda s: s.disk, system((axis_AU,), dust=True), Spot(jnp.array(1e3), 0.05)
    )
    sky, obs = {"a": scene}, camera(toy, shape=(25, 25), pitch=0.022)
    pointing = Pointing(20.0)
    if turn_deg:
        pointing = Pointing(60 - turn_deg / 2, roll_stop_deg=60 + turn_deg / 2)
    exposure = visit(pointing, -days / 2 * d2s, FramePlan(days * d2s, 1))
    one, two, many = (
        charges(sky, obs, exposure, nodes=1, time_bins=n)[1:3] for n in (1, 2, 12)
    )
    for at in (0, 1) if turn_deg else (0,):
        errors = [abs(image[at] - many[at]).max() for image in (one, two)]
        assert errors[0] < most * many[at].max()
        assert 12 < errors[0] / errors[1] < 20


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="a disk on four times the cells, through the optics twice")
@pytest.mark.parametrize(
    ("disk", "most"),
    [("belt", 1e-5), ("sharp edge", 1e-3)],
)
def test_detail_of_a_disk(monkeypatch, disk, most):
    """Fails if the detail of a disk is lost on the way to the lattice of the optics.

    A spot with an rms width of 0.2 lambda/D, read once in each cell, and dust that
    falls as 1/r^2 from a sharp inner edge at 1 lambda/D, integrated over each cell.
    The truth has cells of 0.045 lambda/D. One sample in each cell would leave 1e-2 at
    the edge.
    """
    lod = float(lambda_d_to_arcsec(1.0, BAND.low_nm, 6.5))
    disks = {
        "belt": Spot(jnp.array(1e3), 0.2 * lod),
        "sharp edge": AYOExozodi(1e3, inner_radius_AU=10 * lod),
    }
    scene = eqx.tree_at(lambda s: s.disk, system(dust=True), disks[disk])
    # Room for both: it ends 4.5 lambda/D from the axis.
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=36)
    chip = camera(toy, shape=(9, 9), pitch=0.04)

    def image():
        return charges({"a": scene}, chip, visit(), nodes=1)[2]

    as_built = image()
    monkeypatch.setattr(skyscapes.light, "_CELLS_PER_WAVE", 22)
    # The compiled program holds the number of cells: make it again.
    jax.clear_caches()
    truth = image()
    off = abs(as_built - truth).max() / truth.max()
    assert 0 < off < most


@vv.case("image-radiometry", "code-verification")
def test_a_star_never_goes_through_the_lattice(monkeypatch):
    """Fails if the light of a star is put on the points of the optics.

    An error of 1e-6 of a star is 10,000 times an Earth. With no dust nothing may reach
    ``apply``, and an optic that cannot give a lattice must still image the scene.
    """

    def refuse(*args, **kwargs):
        raise AssertionError("light went through the lattice")

    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    chip = camera(toy, shape=(9, 9), pitch=0.04)
    monkeypatch.setattr(ToyCoronagraph, "apply", refuse)
    monkeypatch.setattr(ToyCoronagraph, "lattice", refuse)
    light = charges({"a": system()}, chip, visit())
    assert light[0].max() > 0 and light[1].max() > 0 and not light[2:].any()


def test_one_program_serves_a_survey():
    """Fails if a name, a target, a roll, a time or a detector's name compiles again.

    A hundred exposures of a hundred targets, on two detectors with other names.
    """
    traces = []

    @eqx.filter_jit
    def total(ready):
        traces.append(ready)
        return collect(ready).charge.data.sum()

    sky = {f"star {i}": system((1 + i / 100,)) for i in range(100)}
    first = camera()
    other = Observatory(
        first.telescope,
        {"another": first.detectors["array"]},
        {
            "band": Instrument(
                first.instruments["band"].optics,
                "another",
                BandRule.from_band(BAND, order=2),
                first.instruments["band"].gain,
                Pose([0.0, 0.0]),
            )
        },
    )
    values = [
        total(
            prepare(
                sky,
                (first, other)[i % 2],
                Exposure(
                    f"visit {i}",
                    target=f"star {i}",
                    instrument="band",
                    start_s=1e4 * i,
                    pointing=Pointing(3.0 * i),
                    plan=FramePlan(10.0 + i, 2 + i),
                ),
            )
        )
        for i in range(100)
    ]
    assert len(traces) == 1 and len(set(map(float, values))) == 100


SPECTROGRAPH = ToySpectrograph(BAND, 5, 0.05, 1.6, 120.0, 0.03)
"""Five by five lenslets, whose spots move by 0.36 arcsec along the band."""
FINE = SPECTROGRAPH.rule(BAND)


class Plain(AbstractCamera):
    """Lenslets of which nobody says that they read the brightness alone."""

    inner: ToySpectrograph

    def cells(self):
        """Return the samples of the lenslets."""
        return self.inner.cells()

    def largest_gap_nm(self, nm):
        """Return the gap of the lenslets."""
        return self.inner.largest_gap_nm(nm)

    def check_detector(self, grid):
        """Refuse what the lenslets refuse."""
        self.inner.check_detector(grid)

    def disperse(self, field, nm, grid):
        """Return the spots of the lenslets."""
        return self.inner.disperse(field, nm, grid)


def dispersed(optic=None, **parts):
    """The camera with a spectrograph in it, and a detector that holds every spot."""
    obs = camera(optic, shape=(60, 80), pitch=0.02, **parts)
    band = obs.instruments["band"]
    band = Instrument(band.optics, "array", FINE, band.gain, camera=SPECTROGRAPH)
    return Observatory(obs.telescope, obs.detectors, {"band": band})


@vv.case("dispersed-radiometry", "code-verification")
def test_a_dispersed_frame_holds_the_light_of_its_image():
    """The four components of the hand count, now on 25 lenslets of 0.05 arcsec.

    Every image of the test optic is even, so the array takes the light of its area.
    Fails if a wavelength is lost or counts twice, or if the components mix, also where
    one of them is dark and does not go through the camera.

    The same lenslets, taken as a camera that may read the phase, get each source and
    each point of the sky as its own wave. Star and planet are the same then. Disk and
    sky come from the room of the lattice alone, 0.2 by 0.2 arcsec, and not from the
    0.3 by 0.3 arcsec of cells that ``uniform`` fills: 4/9 of the light.
    """
    record, light = expected({"a": system(dust=True)}, dispersed(), visit())
    per_pixel = np.array([0.08065008, 0.2016252, 9.073134, 0.9073134])
    due = np.append(per_pixel, [0, 0]) * 25 * 0.05**2 / 0.063**2
    found = light.charge.data.sum((1, 2))
    np.testing.assert_allclose(found, due, rtol=1e-5)
    np.testing.assert_allclose(record.data.sum(), due.sum() + 3.26 * 4800, rtol=1e-5)
    clean = expected({"a": system()}, dispersed(), visit())[1].charge
    dusty = jnp.array([COMPONENTS.index(name) for name in ("disk", "local_sky")])
    without = light.charge.data.at[dusty].set(0.0)
    # Far from a spectrum the camera leaves only rounding.
    atol = 1e-12 * float(without.max())
    np.testing.assert_allclose(clean.data, without, rtol=0, atol=atol)
    assert not np.any(clean.status[dusty])
    # The dust ends at the square of this optic, and the marks say no more than that.
    assert set(np.unique(record.status)) == {0, SOURCE_LEFT_OUT}
    # The light is where the wavelengths put it, not where the image was.
    x, _ = light.charge.grid.regular_axes()
    column = np.asarray(light.charge.data[1].sum(0))
    moves = 120 * np.log(FINE.nodes_nm / BAND.center_nm)
    share = FINE.weights_nm / BAND.width_nm
    np.testing.assert_allclose(column @ x / column.sum(), share @ moves, atol=1e-4)
    spread = column @ (np.asarray(x) - share @ moves) ** 2 / column.sum()
    # The lenslets, the wavelengths, the spot and the pixel.
    due = 2 * 0.08**2 + share @ (moves - share @ moves) ** 2 + 0.03**2 + 0.02**2 / 12
    np.testing.assert_allclose(spread, due, rtol=1e-3)
    obs = dispersed()
    plain = replace(obs.instruments["band"], camera=Plain(SPECTROGRAPH))
    obs = replace(obs, instruments={"band": plain})
    waves = expected({"a": system(dust=True)}, obs, visit())[1].charge.data
    room = np.array([1, 1, 4 / 9, 4 / 9, 1, 1])[:, None, None]
    atol = 1e-9 * float(light.charge.data.max())
    np.testing.assert_allclose(waves, room * light.charge.data, rtol=0, atol=atol)


class Partly(Relay):
    """An optic with fine detail that has no place for a planet in half of the band."""

    def focal_field(self, offset, diameter, nm, *args, **options):
        """Mark a planet as lost at the first node."""
        image = super().focal_field(offset, diameter, nm, *args, **options)
        lost = (nm < BAND.center_nm) & (diameter is None)
        words = image.status | jnp.where(lost, SOURCE_LEFT_OUT, 0).astype(jnp.int32)
        return replace(image, status=words, cutoff=8.0)


@vv.case("image-geometry", "code-verification")
def test_marks_go_through_a_spectrograph():
    """A planet without a place spoils the spectra of its own lenslets.

    Fails if the marks stay behind, if they cover the detector, or if a path is compared
    with the width of a spot and not with the resolution of the optics: a planet that
    moves by 0.1 arcsec behind optics that resolve 1 arcsec is no blur.
    """
    relay = Relay(Support(0.03, "uniform test wings"), inner_arcsec=0.12)
    light = expected({"a": system()}, dispersed(relay), visit())[1]
    np.testing.assert_allclose(light.missing_e[1], 203.2, rtol=1e-12)
    # The planet would be at y = 0.1 arcsec, and its lenslet's spectrum is at 0.16.
    planet = light.charge.status[1]
    assert is_unknown(planet[37, 40]) and planet[0, 0] == 0
    assert planet[21, 40] == SOURCE_LEFT_OUT
    np.testing.assert_array_equal(light.charge.status[0], 0)
    long = visit(start=-30 * d2s, plan=FramePlan(60 * d2s, 1))
    status = expected({"a": system()}, dispersed(), long)[1].charge.status
    np.testing.assert_array_equal(status, 0)
    # A turn by two radians is a blur where the planet has a place, whatever is lost
    # at another wavelength, and the same behind a spectrograph as without one.
    partly = Partly(Support(0.03, "uniform exterior test density"))
    turning = visit(Pointing(0.0, roll_stop_deg=np.degrees(2.0)))
    for obs in (camera(partly, pitch=0.022), dispersed(partly)):
        status = expected({"a": system()}, obs, turning)[1].charge.status
        assert np.any(status[1] & BLUR_LEFT_OUT) and np.any(status[1] & SOURCE_LEFT_OUT)
        np.testing.assert_array_equal(status[0], 0)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("through", [False, True], ids=["image", "spectrograph"])
@pytest.mark.parametrize("moves", [False, True], ids=["still", "moving"])
def test_the_response_to_a_source_is_the_planet_in_the_frame(through, moves):
    """Fails if a weight, a loss, the coupling, a mark or one of two places is missing.

    The moving planet goes 24 degrees along its orbit while the roll turns by 40. Drawn
    at its middle, it would be off by 6 percent of the peak. An offset of a million
    electrons would leave four digits of the faintest pixel in a difference of two
    records.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    ipc = InterpixelCapacitance([[0.02, 0, 0.01]])
    obs = dispersed(toy, ipc=ipc) if through else camera(toy, (9, 9), 0.022, ipc=ipc)
    obs = eqx.tree_at(lambda o: o.detectors["array"].offset_e, obs, jnp.array(1e6))
    exposure = visit(35.0)
    if moves:
        turning = Pointing(20.0, offset_mas=[8.0, -5.0], roll_stop_deg=60.0)
        exposure = visit(turning, -12 * d2s, FramePlan(24 * d2s, 1))
    ready = prepare({"a": system()}, obs, exposure)
    seen = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    found = source_response({"a": system()}, obs, exposure, planet=0)
    np.testing.assert_array_equal(found.held, seen.flux[1])
    np.testing.assert_array_equal(found.star, seen.flux[0])
    response = found.image
    planet = response.weigh("node", seen.flux[1])
    charge = collect(ready).charge
    due = ready.detector.hardware.ipc.couple(charge.data[1])
    assert response.axes == ("node",) and planet.grid == ready.detector.grid
    np.testing.assert_allclose(planet.data, due, atol=1e-12 * jnp.max(due))
    np.testing.assert_array_equal(planet.status, charge.status[1])
    # The dust and the sky come as levels, each with the record of all of it.
    dusty = {"a": system(dust=True)}
    levels = source_response(dusty, obs, exposure, planet=0).levels
    assert list(levels) == ["a.disk", "a.local_sky"] and found.levels == {}
    charge = collect(prepare(dusty, obs, exposure)).charge
    for level, one in zip(levels.values(), charge.data[2:4], strict=True):
        due = ready.detector.hardware.ipc.couple(one)
        assert jnp.max(due) > 0
        np.testing.assert_allclose(level, due, atol=1e-12 * jnp.max(due))


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("through", [False, True], ids=["image", "spectrograph"])
def test_a_counting_detector_responds_as_it_does_among_all_the_light(through):
    """The slope of the counts in the light of a planet and of the dust, by differences.

    Fails if the slope is that of a dark detector: with half an electron per frame in a
    pixel it is a third too large. Also if no planet can be named in a compiled call.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = dispersed(toy) if through else camera(toy, (9, 9), 0.022)
    area = 25.4 * (6.0 if through else 1.0)
    obs = eqx.tree_at(lambda o: o.telescope.area_m2, counting(obs), jnp.array(area))
    scene, exposure = system(dust=True), visit(35.0)

    def counts(planet, dust):
        there = eqx.tree_at(
            lambda s: (s.planets[0].flux_scale, s.disk.flux_scale),
            scene,
            (jnp.array([planet]), jnp.array(dust)),
        )
        return expected({"a": there}, obs, exposure)[0].data

    found = eqx.filter_jit(source_response)({"a": scene}, obs, exposure, planet=0)
    step = 1e-3
    for value, ends in (
        (found.image.weigh("node", found.held).data, [(1 + step, 1), (1 - step, 1)]),
        (found.levels["a.disk"], [(1, 1 + step), (1, 1 - step)]),
    ):
        high, low = (counts(*map(float, end)) for end in ends)
        due = (high - low) / (2 * step)
        np.testing.assert_allclose(value, due, atol=1e-6 * jnp.max(due))
    light = expected({"a": scene}, obs, exposure)[1].charge.data.sum(0) / PLAN.n_frames
    assert 0.3 < jnp.max(light) < 3


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("turns", [False, True], ids=["held", "turning"])
def test_places_on_the_detector_are_the_places_of_the_response(turns):
    """Fails if a table of places is turned, mirrored or shifted against the sky."""
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs, sky = camera(toy, (9, 9), 0.022), {"a": system()}
    pointing = Pointing(35.0, offset_mas=[8.0, -5.0])
    exposure = visit(pointing)
    if turns:
        turning = Pointing(20.0, offset_mas=[8.0, -5.0], roll_stop_deg=60.0)
        exposure = visit(turning, -12 * d2s, FramePlan(24 * d2s, 1))
    ready = prepare(sky, obs, exposure)
    spectrum = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s).flux[1]
    offsets = np.array([[0.05, -0.12], [-0.09, 0.03]])
    places = detector_places(ready, offsets)
    assert places.shape == (2 if turns else 1, 2, 2)
    motion = offsets[::-1].copy()
    moving = detector_places(ready, offsets, moved_arcsec=motion, i=1, time_bins=2)
    for k, side in enumerate((-1, 1)):
        fraction = 0.5 + side / np.sqrt(12)
        view = ready.pointing.at((1 + fraction) / 2)
        xy = offsets + (fraction - 0.5) * motion
        expected = view.detector_offsets_arcsec(*xy.T, parity=-1)
        np.testing.assert_allclose(
            moving[k], ready.magnified(jnp.stack(expected, axis=-1))
        )
    with pytest.raises(ValueError, match="bin"):
        detector_places(ready, offsets, i=1)
    block = detector_places(ready, np.stack([offsets, 2 * offsets, 3 * offsets]))
    np.testing.assert_array_equal(block[:, 0], places)
    drawn, cutoff = place_responses(ready, places.reshape(-1, 2), spectrum)
    drawn = drawn.data.reshape(*places.shape[:2], *ready.detector.grid.shape)
    assert drawn.shape[1] == 2 and cutoff > 0
    for i, offset in enumerate(offsets):
        found = source_response(sky, obs, exposure, offset_arcsec=offset)
        due = found.image.weigh("node", spectrum).data
        np.testing.assert_allclose(
            drawn[:, i].mean(axis=0), due, rtol=0, atol=1e-12 * jnp.max(due)
        )


def test_a_spectrograph_is_refused_where_it_would_mislead():
    """Fails if few nodes, gaps or a known planet go through."""
    obs, sky = dispersed(), {"a": system()}
    with pytest.raises(ValueError, match="all nodes"):
        expected(sky, obs, visit(), nodes=1)
    band = obs.instruments["band"]
    one = BandRule.from_band(BAND, order=1)
    with pytest.raises(ValueError, match="string of beads"):
        Instrument(band.optics, "array", one, band.gain, camera=SPECTROGRAPH)
    with pytest.raises(TypeError, match="camera"):
        Instrument(band.optics, "array", RULE, band.gain, camera=band.optics)
    # A law of the sky holds the light of its planet, so only its change is left there.
    ready = prepare(sky, obs, visit())
    seen = sources(ready.scene, ready.passband, ready.start_s, ready.stop_s)
    # An image with a cutoff of 8 per arcsec tells sources 0.125 arcsec apart, which
    # is more than a pixel.
    optic = Relay(Support(0.03, "uniform exterior test density"), cutoff=8.0)
    obs = dispersed(optic)
    for away in (1e-3, 0.08):
        with pytest.raises(ValueError, match=r"planet\[0\] of the scene is within"):
            source_response(
                sky, obs, visit(), offset_arcsec=seen.offset_arcsec[1] + away
            )
    found = source_response(sky, obs, visit(), offset_arcsec=-seen.offset_arcsec[1])
    assert not found.held.any() and found.image.data.any()
    assert "through ToySpectrograph" in str(obs)


def test_a_detector_has_to_hold_the_spectra():
    """Fails if spectra end beyond the array unseen, also after a setting moved them.

    A window may cut them. The spots reach 0.49 arcsec from the middle along x, and 40
    columns of 0.02 arcsec end at 0.4.
    """
    obs = dispersed()
    small = camera(shape=(60, 40), pitch=0.02).detectors
    with pytest.raises(ValueError, match="20 of 25 entrances end beyond"):
        Observatory(obs.telescope, small, obs.instruments)
    whole = obs.detectors["array"].hardware
    window = IntegratingDetector(whole, origin_yx=(20, 20), shape=(20, 40))
    Observatory(obs.telescope, {"array": window}, obs.instruments)

    def way(obs):
        return obs.instruments["band"].camera.dispersion_arcsec

    band = obs.instruments["band"]
    rule = replace(SPECTROGRAPH, dispersion_arcsec=400.0).rule(BAND)
    fine = Instrument(band.optics, "array", rule, band.gain, camera=SPECTROGRAPH)
    obs = Observatory(obs.telescope, obs.detectors, {"band": fine})
    obs.with_setting("longer", way, 150.0)
    with pytest.raises(ValueError, match=r"the setting 'too long', .* entrances end"):
        obs.with_setting("too long", way, 400.0)


@pytest.mark.medium(reason="two laws of one exposure with coupled pixels")
@pytest.mark.parametrize("cropped", [False, True])
def test_leftover_light_is_coupled_once_and_falls_on_pixels_only(cropped):
    """Fails if an edge takes its share twice, or light comes from beyond the array.

    A pixel gives 0.4 of its charge to each side and keeps 0.2. The star has 203200
    electrons. The one pixel that is read is the whole array, or the corner of one that
    has a neighbor on its right alone.
    """
    ipc = InterpixelCapacitance([[0, 0, 0], [0.4, 0, 0.4], [0, 0, 0]])
    obs = camera(shape=(3, 3) if cropped else (1, 1), ipc=ipc)
    if cropped:
        chip = replace(obs.detectors["array"], shape=(1, 1))
        obs = replace(obs, detectors={"array": chip})
    image = Leftover(("one",), EvenLight(1e-3))
    pixels = law({"a": system()}, obs, [visit()], image=image).pixels
    power = 0.2**2 + (0.4**2 if cropped else 0.0)
    extra = pixels.variance - pixels.noise.variance
    np.testing.assert_allclose(extra, power * 203.2**2)
