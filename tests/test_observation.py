"""Absolute electron counts, detector geometry and exposure derivatives."""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from hwoutils.constants import arcsec2rad, d2s
from hwoutils.status import is_unknown
from hwoutils.testing import ulps
from jax.test_util import check_grads
from optixstuff import FramePlan, Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import SOURCE_LEFT_OUT, BandRule, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.disk import AbstractDisk
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

from coronagraphoto.exposure import Exposure
from coronagraphoto.observation import expected, missing_light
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
        pointing=Pointing(roll),
        plan=plan,
        **parts,
    )


@vv.case("image-radiometry", "code-verification")
def test_hand_count():
    """Known photon budget with a 256 ULP allowance for quadrature and FFT."""
    scene = system(dust=True)
    obs, exposure = camera(), visit()
    args = {"a": scene}, obs, exposure
    report = missing_light(*args)
    truth = np.array([0.08065008, 0.2016252, 4.032504, 0.4032504, 3.26])
    for image in (report.image, expected(*args, nodes=1)):
        assert image.axes == ("component",) and image.measure == "total"
        np.testing.assert_allclose(
            image.data,
            np.broadcast_to(truth[:, None, None], (5, 3, 3)),
            rtol=float(ulps(256, 1.0)),
        )
        np.testing.assert_array_equal(image.status[2], SOURCE_LEFT_OUT)
        np.testing.assert_array_equal(image.status[[0, 1, 3, 4], :, :], 0)
    np.testing.assert_allclose(report.disk_rim_e, 8 * 4064, rtol=float(ulps(256, 1.0)))
    np.testing.assert_allclose(
        report.noise_e**2, 7.97802968 - 3 + 8, rtol=float(ulps(256, 1.0))
    )
    np.testing.assert_array_equal(report.source_e, 0)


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
        image = expected(sky, obs, visit(), nodes=nodes)
        np.testing.assert_allclose(
            image.data[3], 0.4032504 / 5 * 0.32 / 0.5, rtol=float(ulps(1024, 1.0))
        )


@vv.case("image-geometry", "code-verification")
def test_roll_and_pointing():
    """The disk at the mask samples the inverse pointed sky, to FFT roundoff."""
    scene = eqx.tree_at(lambda s: s.disk.slope, system(dust=True), jnp.array(10.0))
    obs = camera().with_setting(
        "offset", lambda o: o.telescope.pointing_error_mas, [30, 10]
    )
    for roll, change in [(0.0, 0.03 - 2 * 0.01), (90.0, -0.01 - 2 * 0.03)]:
        image = expected({"a": scene}, obs, visit(roll, settings=("offset",)))
        np.testing.assert_allclose(
            image.data[2], 4.032504 * (1 + change / 5), rtol=float(ulps(256, 1.0))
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
        return missing_light({"a": scene}, model, exposure)

    masks = jnp.array([[True, False, False], [True, True, True]])
    exposures = jax.tree.map(lambda *a: jnp.stack(a), visit(90.0), visit())
    mapped = eqx.filter_jit(
        eqx.debug.assert_max_traces(max_traces=1)(
            jax.vmap(render, in_axes=(None, 0, 0))
        )
    )
    batch = mapped(obs, masks, exposures)
    again = mapped(obs, masks[::-1], jax.tree.map(lambda x: x[::-1], exposures))
    np.testing.assert_array_equal(again.image.status, batch.image.status[::-1])
    np.testing.assert_array_equal(batch.image.status[0], 0)
    np.testing.assert_array_equal(batch.image.data[0], batch.image.data[1])
    np.testing.assert_array_equal(batch.source_sigma[0], 0)
    assert is_unknown(batch.image.status[1, 1, 25, 15])
    rotated = mapped(obs, masks[::-1], exposures)
    assert is_unknown(rotated.image.status[0, 1, 15, 25])
    assert not is_unknown(rotated.image.status[0, 1, 25, 15])
    assert jnp.isinf(batch.source_e[1, 25, 15])
    assert batch.image.status[1, 1, 0, 0] == SOURCE_LEFT_OUT
    np.testing.assert_allclose(
        batch.source_e[1, 0, 0], 2 * 203.2 * 0.01 * 0.02**2, rtol=float(ulps(128, 1.0))
    )
    np.testing.assert_allclose(
        batch.source_sigma[1, 0, 0] * batch.noise_e[1, 0, 0],
        batch.source_e[1, 0, 0],
        rtol=float(ulps(4, 1.0)),
    )


@vv.case("image-readout", "code-verification")
def test_coupled_window():
    """All neighbors feed an interior window, even for a huge bias."""
    ipc = InterpixelCapacitance([[0.02, 0, 0.01]])
    obs = camera(shape=(7, 7), ipc=ipc)
    chip = IntegratingDetector(
        obs.detectors["array"].hardware, origin_yx=(2, 2), shape=(3, 3), offset_e=1e16
    )
    obs = eqx.tree_at(lambda o: o.detectors["array"], obs, chip)
    report = missing_light({"a": system()}, obs, visit())
    np.testing.assert_allclose(
        report.image.data[1], 0.2016252, rtol=float(ulps(128, 1.0))
    )
    variance = (0.08065008 + 0.2016252 + 0.26) * (0.02**2 + 0.97**2 + 0.01**2) + 8
    np.testing.assert_allclose(report.noise_e**2, variance, rtol=float(ulps(128, 1.0)))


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
        return expected(sky, model, exposure).data[1, 1, 2] * 100

    p = jnp.ones(4)
    assert jnp.all(jnp.abs(jax.grad(signal)(p)) > 0)
    check_grads(
        signal, (p,), order=2, modes=("fwd", "rev"), eps=1e-4, atol=1e-4, rtol=1e-4
    )
    drift = Wavefront(("defocus", "tip", "astigmatism"), [3, 1, 0])
    combined = Wavefront(toy.MODES, [7, 3, 0])
    left = expected({"a": scene}, obs, exposure, drift)
    right = expected({"a": scene}, obs, visit(60.0), combined)
    np.testing.assert_allclose(left.data, right.data, rtol=float(ulps(256, 1.0)))
    assert not jnp.array_equal(left.data, expected({"a": scene}, obs, exposure).data)


@vv.case("image-geometry", "code-verification")
def test_motion_and_roll():
    """Each gate has its own orbital centroid and midpoint roll."""
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = camera(toy, pitch=0.022, read_time_s=2 * d2s, overlaps_read=False)
    sky = {"a": system()}
    plan = FramePlan(5 * d2s, 2)
    whole = visit(10.0, 0.0, plan)
    image = expected(sky, obs, whole, time_bins=2, roll_stop_deg=58.0)
    first = expected(sky, obs, visit(20.0, 0.0, FramePlan(5 * d2s, 1)))
    last = expected(sky, obs, visit(48.0, 7 * d2s, FramePlan(5 * d2s, 1)))
    reference = first.data[:4] + last.data[:4]
    np.testing.assert_allclose(image.data[:4], reference, rtol=float(ulps(1024, 1.0)))
    assert jnp.max(
        abs(image.data[1] - expected(sky, obs, visit(34.0, 0.0, plan)).data[1])
    ) > 0.01 * jnp.max(image.data[1])
    with pytest.raises(ValueError, match="time_bins"):
        expected(sky, obs, whole, roll_stop_deg=50)
