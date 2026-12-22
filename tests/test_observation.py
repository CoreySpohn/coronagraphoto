"""Absolute electron counts, detector geometry and exposure derivatives."""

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
from hwoutils.constants import arcsec2rad, d2s
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.status import (
    BLUR_LEFT_OUT,
    DISK_LEFT_OUT,
    HEAD_ACCURACY,
    SOURCE_LEFT_OUT,
    is_unknown,
)
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.disk import AbstractDisk
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observation import collect, expected
from coronagraphoto.observatory import Instrument, Observatory, Telescope

pytestmark = pytest.mark.float64_only(reason="coadded light and window derivatives")
BAND = Band(3300.0, 3310.0)
RULE = BandRule.from_band(BAND, order=2)
PLAN = FramePlan(10.0, 2)


class Relay(AbstractOptics):
    """A uniform calibration patch with one sky cell and a finite field."""

    support: Support | None
    inner_arcsec: float = eqx.field(static=True, default=0.0)

    def cells(self, grid):
        """One square, centered on the mask."""
        return PixelGrid.regular((1, 1), 0.2, "arcsec")

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """One density across the detector, independent of wavelength."""
        density = 0.25 if diameter_arcsec is None else 0.0001
        radius = jnp.linalg.norm(offset_arcsec)
        ok = radius < 0.15
        if diameter_arcsec is None:
            ok = ok & (radius >= self.inner_arcsec)
        status = self.mark_source(ok, offset_arcsec, diameter_arcsec, grid, pose)
        data = jnp.full(grid.shape, jnp.where(ok, density, 0))
        return Image(data, status, grid, (), "density", 1.0)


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
        local_zodi=PrecomputedZodi([3200, 3400], jnp.full(2, 5 / arcsec2rad**2))
        if dust
        else None,
    )


def camera(optic=None, shape=(3, 3), pitch=0.063, **parts):
    """Two integrations with detector backgrounds and an electronic offset."""
    if optic is None:
        optic = Relay(Support(0.03, 0.01, "uniform exterior test density"))
    hardware = Hardware(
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
    return Observatory(Telescope(25.4), {"array": detector}, {"band": instrument})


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
    return expected(*args, **options).collected.charge.data


@vv.case("image-radiometry", "code-verification")
def test_hand_count():
    """Known photon budget with a 256 ULP allowance for quadrature and FFT.

    The star gives 100 photons/s/m^2/nm on 25.4 m^2 for 20 s in 10 nm, of which 0.4 are
    counted. The ring around the one cell holds 8 times its 4064 electrons, whose wings
    have a density of 0.01 per square arcsec.
    """
    scene = system(dust=True)
    obs, exposure = camera(), visit()
    args = {"a": scene}, obs, exposure
    truth = np.array([0.08065008, 0.2016252, 4.032504, 0.4032504])
    rtol = float(ulps(256, 1.0))
    for nodes in (None, 1):
        result = expected(*args, nodes=nodes)
        record, light = result.image, result.collected
        assert light.charge.axes == ("component",) and record.measure == "total"
        wanted = np.broadcast_to(truth[:, None, None], (4, 3, 3))
        np.testing.assert_allclose(light.charge.data, wanted, rtol=rtol)
        np.testing.assert_allclose(record.data, truth.sum() + 3.26, rtol=rtol)
        np.testing.assert_allclose(light.starlight_e, 203200.0, rtol=rtol)
        np.testing.assert_array_equal(light.charge.status[2], DISK_LEFT_OUT)
        np.testing.assert_array_equal(light.charge.status[np.array([0, 1, 3])], 0)
        np.testing.assert_array_equal(record.status, DISK_LEFT_OUT)
        missing = 8 * 4064 * 0.01 * 0.063**2
        np.testing.assert_allclose(light.missing_e[2], missing, rtol=rtol)
        np.testing.assert_array_equal(light.missing_e[np.array([0, 1, 3])], 0)
        assert np.max(light.error_e) < 1e-9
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
        [3300, 3302, 3304, 3310], jnp.array([0, 5, 0, 0]) / arcsec2rad**2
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
            sky_e, 0.4032504 / 5 * 0.32 / 0.5, rtol=float(ulps(1024, 1.0))
        )


@vv.case("image-geometry", "code-verification")
def test_roll_and_pointing():
    """The disk at the mask samples the inverse pointed sky, to FFT roundoff."""
    scene = eqx.tree_at(lambda s: s.disk.slope, system(dust=True), jnp.array(10.0))
    obs = camera().with_setting(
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
    relay = Relay(Support(0.03, 0.01, "uniform test wings"), inner_arcsec=0.05)
    obs = camera(relay, shape=(31, 31), pitch=0.02)
    present = system((1.0, 2.0, 4.0), jnp.ones(3, bool))

    def render(model, valid, exposure):
        scene = eqx.tree_at(lambda s: s.valid, present, valid)
        return expected({"a": scene}, model, exposure).collected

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
    np.testing.assert_array_equal(missing[0], 0)
    assert is_unknown(words[1, 1, 25, 15])
    rotated = mapped(obs, masks[::-1], exposures).charge.status
    assert is_unknown(rotated[0, 1, 15, 25])
    assert not is_unknown(rotated[0, 1, 25, 15])
    assert jnp.isinf(missing[1, 1, 25, 15])
    assert words[1, 1, 0, 0] == SOURCE_LEFT_OUT
    np.testing.assert_allclose(
        missing[1, 1, 0, 0], 2 * 203.2 * 0.01 * 0.02**2, rtol=float(ulps(128, 1.0))
    )


@vv.case("image-readout", "code-verification")
def test_coupled_window():
    """All neighbors feed an interior window, in the mean and in the variance."""
    ipc = InterpixelCapacitance([[0.02, 0, 0.01]])
    obs = camera(shape=(7, 7), ipc=ipc)
    chip = IntegratingDetector(
        obs.detectors["array"].hardware, origin_yx=(2, 2), shape=(3, 3), offset_e=7.0
    )
    obs = eqx.tree_at(lambda o: o.detectors["array"], obs, chip)
    result = expected({"a": system()}, obs, visit())
    charge = result.collected.charge
    assert charge.data.shape == (4, 5, 5) and result.image.data.shape == (3, 3)
    total = 0.08065008 + 0.2016252 + 0.26
    np.testing.assert_allclose(charge.data[1], 0.2016252, rtol=float(ulps(128, 1.0)))
    np.testing.assert_allclose(result.image.data, total + 7, rtol=float(ulps(128, 1.0)))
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


@vv.case("image-readout", "code-verification")
def test_a_counting_detector_counts_the_sum_of_the_light():
    """Fails if counts of the components are added, or the detector's marks are lost.

    At several electrons per frame nearly every frame counts once, whatever the number
    of components, and the detector cannot follow a pixel with hundreds.
    """
    obs = camera()
    hardware = eqx.tree_at(
        lambda h: h.read_noise_e_rms, obs.detectors["array"].hardware, jnp.array(60.0)
    )
    counter = CountingDetector(hardware, em_gain=1000.0, threshold_e=300.0)
    obs = Observatory(obs.telescope, {"array": counter}, obs.instruments)
    result = expected({"a": system(dust=True)}, obs, visit())
    charge = result.collected.charge.data
    own = counter.read_out(charge.sum(0), PLAN)
    np.testing.assert_array_equal(result.image.data, own)
    alone = jax.vmap(counter.read_out, (0, None))(charge, PLAN).sum(0)
    assert np.all(own < 2) and np.all(alone > 1.05 * own)
    bright = eqx.tree_at(lambda o: o.telescope.area_m2, obs, jnp.array(25400.0))
    lost = expected({"a": system(dust=True)}, bright, visit()).image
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
        total = collect(ready, drift).charge.data.sum(0)
        return jnp.stack(
            (
                ready.detector.read_out(total, ready.plan),
                ready.detector.variance(total, ready.plan),
            )
        )

    mapped = eqx.filter_jit(jax.vmap(moments))(stacked, drift_nm)
    slopes = eqx.filter_jit(jax.vmap(jax.jacfwd(moments, argnums=1)))(stacked, drift_nm)
    for i, one in enumerate(visits):
        drift = Wavefront(("defocus", "tip"), drift_nm[i])
        image = expected(sky, obs, one, drift).image.data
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
def test_motion_and_roll():
    """Each gate has its own orbital centroid and midpoint roll."""
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = camera(toy, pitch=0.022, read_time_s=2 * d2s, overlaps_read=False)
    sky = {"a": system()}
    plan = FramePlan(5 * d2s, 2)
    whole = visit(Pointing(10.0, roll_stop_deg=58.0), 0.0, plan)
    image = charges(sky, obs, whole, time_bins=2)
    first = charges(sky, obs, visit(20.0, 0.0, FramePlan(5 * d2s, 1)))
    last = charges(sky, obs, visit(48.0, 7 * d2s, FramePlan(5 * d2s, 1)))
    np.testing.assert_allclose(image, first + last, rtol=float(ulps(1024, 1.0)))
    one = charges(sky, obs, visit(34.0, 0.0, plan))[1]
    assert jnp.max(abs(image[1] - one)) > 0.01 * jnp.max(image[1])
    with pytest.raises(ValueError, match="time_bins"):
        expected(sky, obs, whole, time_bins=0)


@vv.case("image-geometry", "code-verification")
@pytest.mark.parametrize(
    ("axis_AU", "period_arcsec", "days", "turn_deg", "size"),
    [(1.0, 1.4, 20.0, 0.0, 0.3), (3.0, 0.52, 0.01, 16.0, 0.05)],
    ids=["orbit beside the dark line", "roll in the clear"],
)
def test_motion_says_how_large_its_error_is(
    axis_AU, period_arcsec, days, turn_deg, size
):
    """Fails if a blurred planet has no mark, or an error of another size.

    An orbit, and then a roll, move a planet by 0.3 and by 0.8 lambda/D in one time bin.
    The error is about 30 and 5 percent of the peak, and the stated size has to follow
    it within a third. It falls as the square of the number of bins, which also gives
    the truth from 12 and 24 of them. The first planet passes close to the null of the
    mask, where the blur of its image alone would explain half a percent.
    """
    toy = ToyCoronagraph(BAND, 6.5, period_arcsec, stop=0.55, order=24)
    sky, obs = {"a": system((axis_AU,))}, camera(toy, shape=(25, 25), pitch=0.022)
    plan = FramePlan(days * d2s, 1)
    pointing = Pointing(20.0)
    if turn_deg:
        pointing = Pointing(60 - turn_deg / 2, roll_stop_deg=60 + turn_deg / 2)
    exposure = visit(pointing, -days / 2 * d2s, plan)
    few, many = (charges(sky, obs, exposure, time_bins=n)[1] for n in (12, 24))
    truth = many + (many - few) / 3
    errors = []
    for bins, marked in ((1, True), (12, False)):
        light = expected(sky, obs, exposure, time_bins=bins).collected
        error = abs(light.charge.data[1] - truth).max() / truth.max()
        said = light.error_e[1].max() / truth.max()
        np.testing.assert_allclose(said, error, rtol=0.34)
        assert np.all((light.charge.status[1] == BLUR_LEFT_OUT) == marked)
        np.testing.assert_array_equal(light.charge.status[0], 0)
        np.testing.assert_array_equal(light.error_e[0], 0)
        errors.append(error)
    assert 0.5 * size < errors[0] < 1.5 * size
    assert 130 < errors[0] / errors[1] < 160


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


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(reason="a disk on several thousand cells, one propagation each")
def test_detail_of_a_disk():
    """Fails if light in a cell counts as a point, or the cells cannot be divided.

    A spot with an rms width of 1.05 cells, against cells a fifth as wide. Without the
    second difference the error is about 3 percent of the peak. The stated error has to
    lie above the true one, and the light far from the spot must not mark the image.
    """
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=40)
    cell = 0.8 * float(lambda_d_to_arcsec(1.0, BAND.low_nm, 6.5))
    scene = eqx.tree_at(
        lambda s: s.disk, system(dust=True), Spot(jnp.array(1e3), 1.05 * cell)
    )
    chip = camera(toy, shape=(9, 9), pitch=0.04)
    exposure = visit()

    def disk(n):
        light = expected({"a": scene}, chip, exposure, nodes=1, cell_divisions=n)
        assert np.all(light.collected.charge.status[2] == 0)
        return light.collected.charge.data[2], light.collected.error_e[2].max()

    truth, _ = disk(5)
    peak = truth.max()
    for divisions, most, least_said in ((1, 1e-2, 1e-2), (3, 1.5e-4, 1e-3)):
        values, said = disk(divisions)
        error = abs(values - truth).max() / peak
        assert error < most and least_said < said / peak < 0.05
        assert error < said / peak
    with pytest.raises(ValueError, match="cell_divisions"):
        disk(0)


@vv.case("image-geometry", "code-verification")
def test_missing_light_falls_with_distance():
    """Fails if a far giant looks as bright as a near one, or dust hides it.

    An optic that reaches 0.35 arcsec cannot place a giant at 3.5 arcsec, 33 lambda/D
    away. One that does shows what its light really adds. The estimate has to lie above
    that, by less than 30 times. A density that does not fall is 500 times larger still.
    """
    scene = system((1.0, 35.0), dust=True)
    near, far = (
        camera(ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=order), pitch=0.022)
        for order in (24, 140)
    )
    lone = eqx.tree_at(lambda s: s.valid, scene, jnp.array([False, True]))
    light = expected({"a": lone}, near, visit(30.0)).collected
    adds = charges({"a": lone}, far, visit(30.0))[1]
    assert np.all(light.charge.status[1] == SOURCE_LEFT_OUT)
    assert adds.max() > 0
    ratio = light.missing_e[1] / adds.max()
    assert np.all((ratio > 1) & (ratio < 30))
    support = near.instruments["band"].optics.support
    assert support.leak_estimate_per_arcsec2 > 500 * support.density(3.5)
    # Dust has a mark of its own, so the word of the record tells the two apart.
    alone = eqx.tree_at(lambda s: s.valid, scene, jnp.array([True, False]))
    words = [expected({"a": s}, near, visit()).image.status for s in (scene, alone)]
    assert np.all(words[0] & SOURCE_LEFT_OUT) and not np.any(words[1] & SOURCE_LEFT_OUT)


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
