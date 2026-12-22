"""The records of a telescope, its instruments and its exposures."""

import io
import pickle
import runpy
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from astropy.time import Time
from chargedup import IntegratingDetector as Hardware
from chargedup import InterpixelCapacitance
from chargedup.integration import IntegratingDetector
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.epoch import Epoch
from hwoutils.status import NONFINITE, is_unknown
from optixstuff import FramePlan
from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.grids import Frame as DiffractionFrame
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from priorities import Gaussian, Process

from coronagraphoto.exposure import (
    REJECTED,
    Exposure,
    Frame,
    check_exposures,
    read_date,
    seconds_since,
    stack,
)
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint

EXAMPLES = Path(__file__).parents[1] / "docs" / "observations"
BAND = Band(500.0, 520.0)
RULE = BandRule.from_band(BAND)
PLAN = FramePlan(frame_time_s=10.0, n_frames=3)
SHIFT = "pose.shift_arcsec"


class Spot(AbstractOptics):
    """A Gaussian spot that holds a fixed share of the light."""

    passed: jax.Array
    support: Support | None = None

    def cells(self, grid):
        """Return the samples themselves."""
        return grid

    def columns(
        self, offset_arcsec, diameter_arcsec, nodes_nm, grid, wavefront=None, pose=None
    ):
        """Return the spot at the source, moved by the pose."""
        center = jnp.asarray(offset_arcsec) + (0 if pose is None else pose.shift_arcsec)
        x, y = grid.coordinates()
        square = (x - center[0]) ** 2 + (y - center[1]) ** 2
        width = 0.12
        data = self.passed * jnp.exp(-square / (2 * width**2)) / (2 * np.pi * width**2)
        # A Gaussian has no edge in frequency; at this one it is down by 1e-15.
        return Image(data, 0, grid, (), "density", 8.3 / (2 * np.pi * width))


def camera(**changes):
    """Return a small instrument; every number in it is different."""
    hardware = Hardware(
        pixel_scale_arcsec=0.04,
        shape=(48, 48),
        qe=0.8,
        survival_fraction=0.9,
        read_noise_e_rms=3.0,
    )
    parts = {
        "optics": Spot(jnp.asarray(0.6)),
        "detector": IntegratingDetector(hardware),
        "rule": RULE,
        "gain": Transmission([500.0, 520.0], [0.5, 0.5]),
        "pose": Pose([0.0, 0.0]),
    }
    return Instrument(**{**parts, **changes})


@pytest.fixture(scope="module")
def observatory():
    """Return two instruments behind one telescope, with three settings."""
    drift = Process(("tip", "focus"), [2.0, 5.0], [3e4, 2e5])
    return (
        Observatory(Telescope(20.0, drift), {"blue": camera(), "red": camera()})
        .with_setting(
            "moved", lambda o: o.instruments["blue"].pose.shift_arcsec, [1, 2]
        )
        .with_setting(
            "wheel",
            lambda o: (
                o.instruments["blue"].pose.shift_arcsec,
                o.instruments["blue"].gain.transmission,
            ),
            ([3.0, 4.0], 0.25),
        )
        .with_setting("small", lambda o: o.telescope.area_m2, 10.0)
    )


class Target(eqx.Module):
    """What the check of a schedule reads from a scene."""

    epoch: Epoch = eqx.field(static=True, default=Epoch())


SKY = {"star": Target(), "reference": Target()}


def exposure(identity="a", **changes):
    """Return a valid exposure with some values changed."""
    parts = {
        "target": "star",
        "instrument": "blue",
        "start_s": 100.0,
        "roll_deg": 5.0,
        "plan": PLAN,
    }
    return Exposure(identity, **{**parts, **changes})


@pytest.mark.medium(reason="each script imports the sky and compiles its own scenes")
@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("nircam_two_rolls", "24300 to 26700 s, roll 81 deg, 20 frames of 120 s"),
        ("hwo_drifting_dark_hole", "command in defocus, astigmatism"),
        ("roman_reference_sequence", "hardware.excess_noise_factor_sq"),
        ("survey_of_300_stars", "300 stars, 1.2e+13 to 2.5e+13 e"),
    ],
)
def test_example_runs_and_prints_its_records(name, line, monkeypatch, capsys):
    """Fails if a constructor changes and an example of its use does not follow."""
    monkeypatch.syspath_prepend(str(EXAMPLES))
    runpy.run_path(str(EXAMPLES / f"{name}.py"))
    assert line in capsys.readouterr().out


def test_light_is_lost_once_in_each_place(observatory):
    """Fails if a loss of the budget is applied twice, or not at all.

    By hand, for a source of 1e3 photons/s/m^2/nm: 20 m^2, 20 nm, half through mirrors
    and filter, 0.6 through the stop, 0.9 survive the window, 0.8 become electrons, for
    three frames of 10 s. The rule and the pixels add up to a part in 1e10.
    """
    by_hand = 1e3 * 20.0 * 20.0 * 0.5 * 0.6 * (0.9 * 0.8) * (3 * 10.0)
    telescope, instrument = observatory.configured(exposure())
    detector = instrument.detector
    image = instrument.optics.columns(
        [0.05, -0.11], None, RULE.nodes_nm, detector.cells(), pose=instrument.pose
    )
    electrons = 1e3 * jnp.sum(instrument.response(telescope)) * PLAN.live_time_s
    charge = detector.gather(image)
    np.testing.assert_allclose(electrons * charge.data.sum(), by_hand, rtol=1e-10)


def test_a_zero_point_replaces_what_it_measured():
    """Fails if a measured rate is combined again with area, yield or the stop's loss.

    The rate is computed by hand for the same hardware, for a source of 1 Jy whose
    photons per nm fall as one over the wavelength, so their integral is a logarithm.
    """
    photons = jy_to_photons_per_nm_per_m2(1.0, 1.0) * np.log(520.0 / 500.0)
    rate = photons * 20.0 * 0.5 * (0.9 * 0.8) * 0.6
    measured = ZeroPoint(rate, Transmission([500.0, 520.0], [7.0, 7.0]), 0.6)
    telescope = Telescope(20.0)
    expected = camera().response(telescope)
    np.testing.assert_allclose(
        camera(gain=measured).response(telescope), expected, rtol=1e-11
    )
    # The area is inside the measurement, so another area changes nothing.
    np.testing.assert_allclose(
        camera(gain=measured).response(Telescope(1.0)), expected, rtol=1e-11
    )


def test_a_setting_equals_writing_the_leaf_by_hand(observatory):
    """Fails if a setting misses a leaf, moves another one, or cuts a derivative."""
    read = observatory.configured(exposure(settings=["wheel", "small"]))
    by_hand = eqx.tree_at(
        lambda o: (
            o.instruments["blue"].pose.shift_arcsec,
            o.instruments["blue"].gain.transmission,
            o.telescope.area_m2,
        ),
        observatory,
        (jnp.array([3.0, 4.0]), jnp.array([0.25, 0.25]), jnp.array(10.0)),
    )
    assert eqx.tree_equal(read, by_hand.configured(exposure()))
    # So exposures with different settings can be stacked once they are configured.
    plain = observatory.configured(exposure())
    assert jax.tree.structure(read) == jax.tree.structure(plain)

    @eqx.filter_jit
    @eqx.filter_grad
    def slope(hardware, settings):
        part = hardware.configured(exposure(settings=settings))
        image = part.instrument.optics.columns(
            [0.0, 0.0],
            None,
            RULE.nodes_nm,
            part.instrument.detector.cells(),
            pose=part.instrument.pose,
        )
        total = jnp.sum(part.instrument.response(part.telescope))
        return total * image.data[20, 27]

    near = eqx.tree_at(
        lambda o: (
            o.settings["wheel"].instruments["blue"].pose.shift_arcsec,
            by_name(o),
        ),
        observatory,
        (jnp.array([0.03, -0.02]), jnp.array([0.03, -0.02])),
    )
    near = eqx.tree_at(
        lambda o: o.instruments["blue"].gain.transmission, near, jnp.array([0.25, 0.25])
    )
    through = slope(near, ("wheel",))
    direct = slope(near, ())
    filled = through.settings["wheel"].instruments["blue"]
    assert np.all(np.abs(by_name(direct)) > 1.0)
    np.testing.assert_allclose(filled.pose.shift_arcsec, by_name(direct), rtol=1e-13)
    np.testing.assert_allclose(
        filled.gain.transmission,
        direct.instruments["blue"].gain.transmission,
        rtol=1e-13,
    )
    np.testing.assert_array_equal(by_name(through), 0.0)


def by_name(observatory):
    """Return the baseline position of the blue detector."""
    return observatory.instruments["blue"].pose.shift_arcsec


def test_an_exposure_refuses_settings_that_clash_or_do_nothing(observatory):
    """Fails if one of two values for a leaf, or a setting without effect, is taken."""
    for settings, instrument, words in (
        (("moved", "wheel"), "blue", ["'a'", "'moved'", "'wheel'", SHIFT]),
        (("moved", "moved"), "blue", ["'moved' and 'moved'"]),
        (("moved",), "red", ["'moved'", "changes nothing", "'red'"]),
        (("missing",), "blue", ["'missing'", "only"]),
        ((), "green", ["'green'", "only"]),
    ):
        with pytest.raises(ValueError) as refusal:
            observatory.configured(exposure(settings=settings, instrument=instrument))
        assert all(word in str(refusal.value) for word in words), refusal.value


def test_a_setting_changes_values_and_not_hardware(observatory):
    """Fails if a setting that has no effect, or needs other hardware, is written."""
    bare = Observatory(observatory.telescope, {"blue": camera(pose=None)})
    for where, value, words in (
        (lambda o: o.telescope.area_m2, 20.0, "'new' changes nothing"),
        (lambda o: o.instruments["blue"].pose, Pose([0, 1]), "another instrument"),
        (lambda o: o.instruments["blue"].rule.band, BAND, "another instrument"),
        (lambda o: o.telescope.area_m2, [1.0, 2.0], "shape"),
        (lambda o: (o.telescope.area_m2,), 3.0, "tuple of 1"),
    ):
        with pytest.raises(ValueError, match=words):
            bare.with_setting("new", where, value)
    with pytest.raises(ValueError, match="already a setting 'small'"):
        observatory.with_setting("small", lambda o: o.telescope.area_m2, 3.0)
    with pytest.raises(ValueError, match="'moved' was written for other hardware"):
        replace(observatory, instruments={"blue": camera(pose=None), "red": camera()})


def test_an_instrument_refuses_parts_that_do_not_fit():
    """Fails if a gain in percent or off the band, or a wrong part, passes silently."""
    for changes, error, words in (
        ({"gain": Transmission([500.0, 520.0], [50, 50])}, ValueError, "throughput"),
        ({"gain": Transmission([0.5, 0.52], [0.5, 0.5])}, ValueError, "every node"),
        ({"starlight": np.zeros((3, 3))}, ValueError, "pixels"),
        ({"detector": camera().detector.hardware}, TypeError, "AbstractDetector"),
    ):
        with pytest.raises(error, match=words):
            camera(**changes)
    # A window with coupled pixels also collects the charge that leaks into it.
    taps = InterpixelCapacitance(np.full((3, 3), 0.005))
    coupled = Hardware(pixel_scale_arcsec=0.04, shape=(48, 48), ipc=taps)
    window = IntegratingDetector(coupled, origin_yx=(8, 8), shape=(20, 20))
    camera(detector=window, starlight=np.zeros((22, 22)))
    with pytest.raises(ValueError, match=r"collects charge in \(22, 22\) pixels"):
        camera(detector=window, starlight=np.zeros((20, 20)))
    with pytest.raises(ValueError, match="area_m2"):
        Telescope(0.0)
    with pytest.raises(ValueError, match="passed_by_optics"):
        ZeroPoint(1.0, Transmission([500.0, 520.0], [1.0, 1.0]), 0.0)


def test_an_aperture_table_replaces_the_optics_and_says_so():
    """Fails if a table is taken with a pose or nodes that it cannot follow."""
    frame = DiffractionFrame(510.0, 6.0, "circumscribed")
    lattice = replace(PixelGrid.regular((4, 4), 0.02, "arcsec"), frame=frame)
    ones = jnp.ones((2, 4, 4))
    table = ApertureTable(
        lattice,
        [0.001],
        RULE.nodes_nm,
        source=ones,
        star=ones[:, None],
        sky=ones,
        charge=ones,
        read=ones,
        status=0,
        aperture=IdealCircle(0.7),
    )
    assert camera().makes_images
    assert not camera(optics=table, pose=None).makes_images
    with pytest.raises(ValueError, match="cannot apply pose"):
        camera(optics=table)
    with pytest.raises(ValueError, match="other nodes"):
        camera(optics=table, pose=None, rule=RULE.coarse(2))


def test_an_exposure_refuses_impossible_times():
    """Fails if an exposure may run backwards or hold more frames than fit."""
    assert exposure().stop_s == 130.0
    for changes, words in (
        ({"stop_s": 90.0}, "'a' ends at 90.0 s, before it starts at 100.0 s"),
        ({"stop_s": 120.0}, "'a' lasts 20.0 s, and its frames need 30.0 s"),
        ({"start_s": np.nan, "stop_s": 1.0}, "start_s of the exposure 'a'"),
        ({"start_s": [1.0, 2.0], "stop_s": 99.0}, "one number"),
        ({"command": Wavefront(["tip"], [1.0], [[1.0]])}, "no spread"),
    ):
        with pytest.raises(ValueError, match=words):
            exposure(**changes)
    with pytest.raises(TypeError, match="list of names"):
        exposure(settings="wheel")
    with pytest.raises(TypeError, match="plan"):
        exposure(plan=30.0)


def test_a_schedule_refuses_what_the_observatory_cannot_do(observatory):
    """Fails if a bad list of exposures is accepted, or named wrongly."""
    late = exposure("late", start_s=130.0)
    long = exposure("long", start_s=0.0, stop_s=1000.0)
    elsewhere = exposure("red one", instrument="red")
    slewed = exposure("s", slew=Gaussian(("tip",), [0.0], [[1.0]]))
    # Out of order, back to back, and at the same time on the other instrument.
    check_exposures([late, elsewhere, slewed], observatory, SKY)
    short = exposure("short", start_s=10.0)
    for exposures, words in (
        ([exposure(), exposure("b", start_s=129.0)], "'a' and 'b' overlap on 'blue'"),
        ([late, short, long], "'long' and 'short' overlap"),
        ([exposure(), exposure(start_s=500.0)], "identity 'a'"),
        ([exposure(target="nobody")], "'a' names the target 'nobody'"),
        ([exposure(instrument="green")], "'a' names the instrument 'green'"),
        ([exposure(settings=["missing"])], "'a' names the setting 'missing'"),
        ([exposure(settings=["moved", "wheel"])], "both set"),
        ([exposure(slew=Gaussian(("coma",), [0.0], [[1.0]]))], "'a' moves .'coma'"),
        ([exposure().unnamed()], "names are dropped"),
    ):
        with pytest.raises(ValueError, match=words):
            check_exposures(exposures, observatory, SKY)
    other = {**SKY, "reference": Target(Epoch(2460000.5))}
    with pytest.raises(ValueError, match="different epochs"):
        check_exposures(
            [late, exposure("r", target="reference", instrument="red")],
            observatory,
            other,
        )


def test_every_kind_of_date_gives_the_same_seconds():
    """Fails if a date loses a day, a fraction of a second or its time scale."""
    epoch = read_date("2023-11-04")
    assert epoch == Epoch(2460252.5, scale="utc")
    for date in (
        "2023-11-04T03:12:00.125",
        "2023-11-04T03:12:00.125Z",
        "2023-11-04T05:12:00.125+02:00",
        read_date("2023-11-04T03:12:00.125"),
        Time("2023-11-04T03:12:00.125", scale="utc"),
    ):
        np.testing.assert_allclose(seconds_since(epoch, date), 11520.125, atol=1e-9)
    # A 64-bit MJD of today has steps of 0.6 microseconds.
    mjd = 60252 + 11520.125 / 86400
    np.testing.assert_allclose(seconds_since(epoch, mjd=mjd), 11520.125, atol=1e-6)
    dynamical = Epoch(2460252.5, scale="tdb")
    with pytest.raises(ValueError, match="is UTC"):
        seconds_since(dynamical, "2023-11-04T03:12:00Z")
    with pytest.raises(ValueError, match="scale"):
        seconds_since(dynamical, Time("2023-11-04", scale="utc"))
    with pytest.raises(TypeError, match="ambiguous"):
        seconds_since(epoch, 60252.0)


def test_a_file_and_a_simulation_give_one_kind_of_frame():
    """Fails if a lost pixel of a file is dropped, or its flags are read as status."""
    image = np.arange(12.0).reshape(3, 4)
    simulated = Frame("a", image, 0)
    image[1, 2], image[0, 3] = np.nan, np.inf
    flags = np.zeros((3, 4), np.uint32)
    flags[2, 0], flags[2, 1] = 1, 1 << 20
    store = io.BytesIO()
    planes = [
        fits.PrimaryHDU(),
        fits.ImageHDU(image.astype(np.float32), name="SCI"),
        fits.ImageHDU(flags, name="DQ"),
    ]
    fits.HDUList(planes).writeto(store)
    store.seek(0)
    with fits.open(store) as file:
        data, quality = file["SCI"].data, file["DQ"].data
        recorded = Frame("a", data, np.where(quality & 1, REJECTED, 0))
        with pytest.raises(TypeError, match="translate"):
            Frame("a", data, quality)
    assert jax.tree.structure(recorded) == jax.tree.structure(simulated)
    mapped = jax.vmap(lambda values: Frame(None, values, 0))(jnp.stack([image, image]))
    assert mapped.status.shape == (2, 3, 4) and mapped.status[1, 1, 2] == NONFINITE
    assert recorded.data.dtype == simulated.data.dtype
    expected = np.zeros((3, 4), int)
    expected[1, 2] = expected[0, 3] = NONFINITE
    expected[2, 0] = REJECTED
    np.testing.assert_array_equal(recorded.status, expected)
    assert np.isnan(recorded.data[1, 2]) and is_unknown(recorded.status).sum() == 3
    assert str(recorded) == (
        "'a': 4 x 3 pixels, 3 unknown (2 not finite), 0 with something left out"
    )
    with pytest.raises(TypeError, match="mask"):
        Frame("a", image, np.isnan(image))
    with pytest.raises(ValueError, match="32 bits"):
        Frame("a", image, 1 << 40)


def test_a_saved_record_comes_back_the_same(observatory):
    """Fails if a name, a setting, a missing part or a bit is lost on the way."""
    records = (
        observatory,
        exposure(settings=["moved"], command=Wavefront(["tip"], [0.1])),
        Frame("a", np.array([[np.nan, 1 / 3]]), REJECTED),
    )
    back = pickle.loads(pickle.dumps(records))
    assert jax.tree.structure(back) == jax.tree.structure(records)
    for old, new in zip(jax.tree.leaves(records), jax.tree.leaves(back), strict=True):
        assert old.dtype == new.dtype
        np.testing.assert_array_equal(old, new)

    # Into a record of the same kind, with values that are all different.
    store = io.BytesIO()
    eqx.tree_serialise_leaves(store, records)
    store.seek(0)
    blank = jax.tree.map(jnp.zeros_like, records)
    again = eqx.tree_deserialise_leaves(store, blank)
    assert jax.tree.structure(again) == jax.tree.structure(records)
    for old, new in zip(jax.tree.leaves(records), jax.tree.leaves(again), strict=True):
        np.testing.assert_array_equal(old, new)


def test_new_values_do_not_compile_again(observatory):
    """Fails if a time, a roll, a plan or a value of the hardware is static."""
    traces = []

    @eqx.filter_jit
    def rate(hardware, one):
        traces.append(one.identity)
        telescope, instrument = hardware.configured(one)
        window = one.stop_s - one.start_s + one.plan.live_time_s + one.roll_deg
        return window * jnp.sum(instrument.response(telescope))

    visits = [
        exposure(f"visit {i}", start_s=1e8 * i, stop_s=1e8 * i + 50 + i, roll_deg=i)
        for i in range(3)
    ]
    visits[2] = replace(visits[2], plan=FramePlan(frame_time_s=2.0, n_frames=7))
    single = [rate(observatory, visit.unnamed()) for visit in visits]
    larger = eqx.tree_at(
        lambda o: o.telescope.area_m2, observatory, 2 * observatory.telescope.area_m2
    )
    np.testing.assert_allclose(rate(larger, visits[0].unnamed()), 2 * single[0])
    assert traces == [None]

    mapped = jax.vmap(rate, in_axes=(None, 0))
    np.testing.assert_allclose(mapped(observatory, stack(visits)), single, rtol=1e-14)
    mapped(larger, stack(visits[::-1]))
    assert traces == [None]
    # A name is static, so each new one costs a program.
    rate(observatory, visits[0])
    rate(observatory, visits[1])
    assert traces[1:] == ["visit 0", "visit 1"]


def test_stack_refuses_exposures_of_different_kinds():
    """Fails if a setting or an instrument is lost when exposures are joined."""
    for other, words in (
        (exposure("b", instrument="red"), "different instrument"),
        (exposure("b", settings=["wheel"]), "different settings"),
        (exposure("b", command=Wavefront(["tip"], [0.1])), "differ in kind"),
    ):
        with pytest.raises(ValueError, match=words):
            stack([exposure(), other])
