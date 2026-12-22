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
from chargedup.integration import IntegratingDetector
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.epoch import Epoch
from hwoutils.status import NONFINITE, is_unknown
from optixstuff import FramePlan, Pointing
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
    for_each_exposure,
    prepare,
    read_date,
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


def sensor(**changes):
    """Return a small detector; every number in it is different."""
    parts = {
        "pixel_scale_arcsec": 0.04,
        "shape": (48, 48),
        "qe": 0.8,
        "survival_fraction": 0.9,
        "read_noise_e_rms": 3.0,
        "read_time_s": 2.0,
    }
    return IntegratingDetector(Hardware(**{**parts, **changes}))


def camera(**changes):
    """Return a small instrument on the detector called chip."""
    parts = {
        "optics": Spot(jnp.asarray(0.6)),
        "detector": "chip",
        "rule": RULE,
        "gain": Transmission([500.0, 520.0], [0.5, 0.5]),
        "pose": Pose([0.0, 0.0]),
    }
    return Instrument(**{**parts, **changes})


@pytest.fixture(scope="module")
def observatory():
    """Return two instruments on one detector and one on another, with settings."""
    drift = Process(("tip", "focus"), [2.0, 5.0], [3e4, 2e5])
    return (
        Observatory(
            Telescope(20.0, drift),
            detectors={"chip": sensor(), "other": sensor(qe=0.7)},
            instruments={
                "blue": camera(),
                "red": camera(),
                "side": camera(detector="other"),
            },
        )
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
    """What the records read from a scene, and a flux."""

    flux: jax.Array = eqx.field(converter=jnp.asarray, default=1e3)
    epoch: Epoch = eqx.field(static=True, default=Epoch())


SKY = {"star": Target(), "reference": Target(2e3)}


def exposure(identity="a", **changes):
    """Return a valid exposure with some values changed."""
    parts = {
        "target": "star",
        "instrument": "blue",
        "pointing": Pointing(5.0),
        "plan": PLAN,
    }
    if "start" not in changes:
        parts["start_s"] = 100.0
    return Exposure(identity, **{**parts, **changes})


@pytest.mark.medium(reason="each script imports the sky and compiles its own scenes")
@pytest.mark.parametrize(
    ("name", "line"),
    [
        ("nircam_two_rolls", "from 2023-11-04T07:30:00.000 UTC, 20 frames of 120 s"),
        ("hwo_drifting_dark_hole", "mirror adds defocus, astigmatism"),
        ("roman_reference_sequence", "hardware.excess_noise_factor_sq"),
        ("hwo_spectrum_three_visits", "from 7776000 s, 360 frames of 100 s"),
        ("survey_of_300_stars", "visit to star 299: 1.16e+13 electrons"),
    ],
)
def test_example_runs_and_prints_its_records(name, line, monkeypatch, capsys):
    """Fails if a constructor changes and an example of its use does not follow.

    The optics have to know every sample that the detector asks for, with their wings.
    """
    monkeypatch.syspath_prepend(str(EXAMPLES))
    made = runpy.run_path(str(EXAMPLES / f"{name}.py"))["observatory"]
    assert line in capsys.readouterr().out
    for part in made.instruments.values():
        light = made.detectors[part.detector].cells()
        edge, wings = np.abs(light.corners()).max(), part.optics.support.radius_arcsec
        assert edge <= part.optics.reach_arcsec
        assert edge + wings <= np.abs(part.optics.cells(light).corners()).max()


def test_light_is_lost_once_in_each_place(observatory):
    """Fails if a loss of the budget is applied twice, or not at all.

    By hand, for a source of 1e3 photons/s/m^2/nm: 20 m^2, 20 nm, half through mirrors
    and filter, 0.6 through the stop, 0.9 survive the window, 0.8 become electrons, for
    three frames of 10 s. The rule and the pixels add up to a part in 1e10.
    """
    by_hand = 1e3 * 20.0 * 20.0 * 0.5 * 0.6 * (0.9 * 0.8) * (3 * 10.0)
    telescope, detector, instrument = observatory.configured(exposure())
    image = instrument.optics.columns(
        [0.05, -0.11], None, RULE.nodes_nm, detector.cells(), pose=instrument.pose
    )
    per_second = 1e3 * RULE.weights_nm @ instrument.response(telescope, detector)
    charge = detector.gather(image).data.sum()
    np.testing.assert_allclose(per_second * PLAN.live_time_s * charge, by_hand, 1e-10)


def test_a_zero_point_replaces_what_it_measured():
    """Fails if a measured rate meets the area, the yield or the stop's loss again.

    The rate is computed by hand for the same hardware, for a source of 1 Jy whose
    photons per nm fall as one over the wavelength, so their integral is a logarithm.
    """
    photons = jy_to_photons_per_nm_per_m2(1.0, 1.0) * np.log(520.0 / 500.0)
    open_pupil = photons * 20.0 * 0.5 * (0.9 * 0.8)
    flat = Transmission([500.0, 520.0], [7.0, 7.0])
    expected = camera().response(Telescope(20.0), sensor())
    for measured in (
        ZeroPoint.through_stop(0.6 * open_pupil, flat, fraction_passed=0.6),
        ZeroPoint.corrected_for_stop(open_pupil, flat),
    ):
        # The area and the yield are inside the measurement, so others change nothing.
        for telescope, chip in (
            (Telescope(20.0), sensor()),
            (Telescope(1.0), sensor(survival_fraction=0.1)),
        ):
            response = camera(gain=measured).response(telescope, chip)
            np.testing.assert_allclose(response, expected, rtol=1e-11)
    with pytest.raises(ValueError, match="fraction of light that a stop passes"):
        ZeroPoint.through_stop(1.0, flat, fraction_passed=1.0)


def test_a_rule_reproduces_the_calibrated_rate():
    """Fails if a bend of the response or a part of the band is lost in silence.

    The part from 500 to 510 nm of a flat response holds log(510/500) / log(520/500)
    of the photons of a source that is flat in frequency.
    """
    bent = Transmission([500.0, 507.0, 520.0], [0.0, 1.0, 0.0])
    measured = ZeroPoint.corrected_for_stop(3.0, bent)
    with pytest.raises(ValueError, match="of the calibrated rate"):
        camera(gain=measured)
    fine = camera(gain=measured, rule=BandRule.from_band(BAND, bent))
    reference = jy_to_photons_per_nm_per_m2(1.0, fine.rule.nodes_nm)
    photons = fine.rule.weights_nm * reference
    rate = fine.response(Telescope(1.0), sensor()) @ photons
    np.testing.assert_allclose(rate, 3.0, rtol=1e-7)

    part = Band(500.0, 510.0)
    rule = BandRule.from_band(part)
    flat = Transmission([500.0, 520.0], [1.0, 1.0])
    whole = ZeroPoint.corrected_for_stop(3.0, flat)
    with pytest.raises(ValueError, match="for_part_of_band"):
        camera(gain=whole, rule=rule)
    half = camera(gain=whole.for_part_of_band(part), rule=rule)
    reference = jy_to_photons_per_nm_per_m2(1.0, rule.nodes_nm)
    rate = half.response(Telescope(1.0), sensor()) @ (rule.weights_nm * reference)
    share = np.log(510.0 / 500.0) / np.log(520.0 / 500.0)
    np.testing.assert_allclose(rate, 3.0 * share, rtol=1e-9)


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
            part.detector.cells(),
            pose=part.instrument.pose,
        )
        total = jnp.sum(part.instrument.response(part.telescope, part.detector))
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
        (("moved",), "red", ["'moved'", "changes nothing", "'chip'"]),
        (("missing",), "blue", ["'missing'", "only"]),
        ((), "green", ["'green'", "only"]),
    ):
        with pytest.raises(ValueError) as refusal:
            observatory.configured(exposure(settings=settings, instrument=instrument))
        assert all(word in str(refusal.value) for word in words), refusal.value


def test_a_setting_passes_the_checks_of_what_it_changes(observatory):
    """Fails if a setting brings hardware in that its owner's constructor refuses.

    Such a setting predicted negative electrons.
    """
    for where, value, field in (
        (lambda o: o.telescope.area_m2, -5.0, "telescope.area_m2"),
        (
            lambda o: o.instruments["blue"].gain.transmission,
            50.0,
            "instruments['blue'].gain.response.values",
        ),
        (
            lambda o: o.detectors["chip"].hardware.read_noise_e_rms,
            -1.0,
            "detectors['chip'].hardware.read_noise_e_rms",
        ),
    ):
        changed = observatory.with_setting("bad", where, value)
        with pytest.raises(ValueError) as refusal:
            changed.configured(exposure(settings=["bad"]))
        message = str(refusal.value)
        assert all(word in message for word in ("'a'", "'bad'", field)), message
    # A traced trial is not checked, so a fit can take the derivative of one.
    small = observatory.with_setting("start", lambda o: o.telescope.area_m2, 20.0)

    @jax.grad
    def slope(area_m2):
        trial = eqx.tree_at(
            lambda o: o.settings["start"].telescope.area_m2, small, area_m2
        )
        telescope, detector, part = trial.configured(exposure(settings=["start"]))
        return RULE.weights_nm @ part.response(telescope, detector)

    np.testing.assert_allclose(slope(20.0), 20.0 * 0.5 * 0.72, rtol=1e-12)


def test_a_setting_inside_a_zero_point_is_refused():
    """Fails if an exposure states an area or a yield that its calibration replaces."""
    flat = Transmission([500.0, 520.0], [1.0, 1.0])
    measured = Observatory(
        Telescope(20.0),
        {"chip": sensor()},
        {"blue": camera(gain=ZeroPoint.corrected_for_stop(3.0, flat))},
    )
    inside = {
        "area": lambda o: o.telescope.area_m2,
        "window": lambda o: o.detectors["chip"].hardware.survival_fraction,
    }
    for name, where in inside.items():
        idle = measured.with_setting(name, where, 0.5)
        with pytest.raises(ValueError, match=f"'{name}'.*already contains"):
            idle.configured(exposure(settings=[name]))
    noisy = measured.with_setting(
        "mode",
        lambda o: (
            o.detectors["chip"].hardware.survival_fraction,
            o.detectors["chip"].hardware.read_noise_e_rms,
        ),
        (0.5, 9.0),
    )

    def read_noise():
        detector = noisy.configured(exposure(settings=["mode"])).detector
        return detector.hardware.read_noise_e_rms

    # Compiled as well, where a check of concrete values must not be staged.
    assert read_noise() == eqx.filter_jit(read_noise)() == 9.0


def test_a_setting_changes_values_and_not_hardware(observatory):
    """Fails if a setting is empty, ambiguous, or needs other hardware."""
    parts = (observatory.telescope, observatory.detectors)
    bare = Observatory(*parts, {"blue": camera(pose=None)})
    area = lambda o: o.telescope.area_m2  # noqa: E731
    for where, value, words in (
        (lambda o: (), (), "picks nothing"),
        (lambda o: (area(o), area(o)), (1.0, 2.0), "telescope.area_m2 twice"),
        (lambda o: o.instruments["blue"].pose, [0, 1], "missing value"),
        (lambda o: o.instruments["blue"].pose.shift_arcsec, [0, 1], "does not have"),
        (lambda o: o.instruments["none"].pose, [0, 1], "does not have"),
        (lambda o: o.instruments["blue"].rule.band, BAND, "another instrument"),
        (lambda o: o.instruments["blue"].rule.weights_nm, 0.0, "static property"),
        (area, [1.0, 2.0], "'new', telescope.area_m2: got a value of shape"),
        (lambda o: (area(o),), 3.0, "tuple of 1"),
    ):
        with pytest.raises(ValueError, match=words):
            bare.with_setting("new", where, value)
    with pytest.raises(ValueError, match="already a setting 'small'"):
        observatory.with_setting("small", area, 3.0)
    # The part that the setting changes is gone, so its value would bring it back.
    others = {**observatory.instruments, "blue": camera(pose=None)}
    with pytest.raises(ValueError, match="'moved' was written for other hardware"):
        replace(observatory, instruments=others)


def test_parts_that_do_not_fit_are_refused():
    """Fails if a gain in percent or off the band, or a wrong part, passes silently."""
    for changes, error, words in (
        ({"gain": Transmission([500.0, 520.0], [50, 50])}, ValueError, "throughput"),
        ({"gain": Transmission([0.5, 0.52], [0.5, 0.5])}, ValueError, "every node"),
        ({"detector": sensor()}, TypeError, "name of a detector"),
    ):
        with pytest.raises(error, match=words):
            camera(**changes)
    with pytest.raises(ValueError, match="area_m2"):
        Telescope(0.0)
    chip = sensor()
    for detectors, error, words in (
        ({"other": chip}, ValueError, "'blue' names the detector 'chip'"),
        ({"chip": chip, "copy": chip}, ValueError, "one detector has two names"),
        ({"chip": chip.hardware}, TypeError, "AbstractDetector"),
    ):
        with pytest.raises(error, match=words):
            Observatory(Telescope(20.0), detectors, {"blue": camera()})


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
    with pytest.raises(ValueError, match="cannot apply a pose"):
        camera(optics=table)
    with pytest.raises(ValueError, match="other nodes"):
        camera(optics=table, pose=None, rule=RULE.coarse(2))


def test_an_exposure_says_when_where_and_how_long():
    """Fails if an exposure without a start, a scale, a roll or a frame is accepted."""
    for changes, words in (
        ({"start_s": None}, "'a' needs either a start or start_s"),
        ({"start": "2023-11-04T03:12:00Z", "start_s": 1.0}, "either"),
        ({"start": "2023-11-04T03:12:00"}, "which time scale"),
        ({"start_s": np.nan}, "start_s of the exposure 'a'"),
        ({"start_s": [1.0, 2.0]}, "one number"),
        ({"pointing": Pointing(np.inf)}, "pointing of the exposure 'a'"),
        ({"pointing": Pointing(1.0, roll_stop_deg=np.nan)}, "pointing of the"),
        ({"pointing": Pointing(1.0, roll_stop_deg=[1.0, 2.0])}, "a roll of the"),
        ({"plan": FramePlan(10.0, 0)}, "'a' takes no frames"),
        ({"command": Wavefront(["tip"], [1.0], [[1.0]])}, "no spread"),
    ):
        with pytest.raises(ValueError, match=words):
            exposure(**changes)
    for changes, words in (
        ({"settings": "wheel"}, "list of names"),
        ({"plan": 30.0}, "plan of the exposure 'a'"),
        ({"pointing": 5.0}, "pointing of the exposure 'a'"),
        ({"target": None}, "target of the exposure 'a'"),
    ):
        with pytest.raises(TypeError, match=words):
            exposure(**changes)


def test_a_schedule_follows_the_reads_of_the_detector(observatory):
    """Fails if a detector is free before its last read, or busy for the other one.

    Three frames of 10 s from 100 s, with 2 s of read after each, collect until 134 s
    and occupy the detector until 136 s.
    """
    first = exposure()
    ready = prepare(SKY, observatory, first)
    assert (ready.start_s, ready.stop_s) == (100.0, 134.0)

    def check(*others):
        check_exposures(SKY, observatory, [*others, first])

    check(exposure("next", start_s=136.0), exposure("side", instrument="side"))
    for other in (
        exposure("b", start_s=135.9995),
        exposure("b", start_s=100.0, instrument="red"),
        exposure("b", start_s=0.0, plan=FramePlan(1000.0, 1)),
    ):
        with pytest.raises(ValueError, match="on the detector 'chip'"):
            check(other)
    # Two starts from a header in steps of 1 ms can be wrong by half a step each.
    rounded = {"start_rounded_to_s": 0.001}
    first = exposure(**rounded)
    check(exposure("b", start_s=135.9991, **rounded))
    with pytest.raises(ValueError, match="overlap"):
        check(exposure("b", start_s=135.998, **rounded))


def test_a_schedule_refuses_what_the_observatory_cannot_do(observatory):
    """Fails if an exposure that leads nowhere is accepted, or named wrongly."""
    kick = Gaussian(("coma",), [0.0], [[1.0]])
    for exposures, words in (
        ([exposure(), exposure(start_s=500.0)], "identity 'a'"),
        ([exposure(target="nobody")], "'a' names the target 'nobody'"),
        ([exposure(instrument="green")], "'a' names the instrument 'green'"),
        ([exposure(settings=["missing"])], "'a' names the setting 'missing'"),
        ([exposure(settings=["moved", "wheel"])], "both set"),
        ([exposure(slew_kick_nm=kick)], "'a' kicks .'coma'"),
    ):
        with pytest.raises(ValueError, match=words):
            check_exposures(SKY, observatory, exposures)
    other = {**SKY, "reference": Target(epoch=Epoch(2460000.5))}
    pair = [exposure(), exposure("r", target="reference", instrument="side")]
    check_exposures(SKY, observatory, pair)
    with pytest.raises(ValueError, match="different epochs"):
        check_exposures(other, observatory, pair)


def test_dates_count_real_seconds_from_the_epoch_of_the_target(observatory):
    """Fails if a leap second, a time scale or a day is lost.

    UTC had a leap second at the end of 2016. On 2023-11-04 TDB was ahead of UTC by
    37 s (leap seconds) + 32.184 s (TT) - 1.4 ms (the annual term).
    """

    def seconds(epoch, start):
        sky = {"star": Target(epoch=epoch)}
        return float(prepare(sky, observatory, exposure(start=start)).start_s)

    midnight = read_date("2017-01-01T00:00:00Z")
    for clock, elapsed in (("59", -2.0), ("60", -1.0), ("60.5", -0.5)):
        start = f"2016-12-31T23:59:{clock}Z"
        np.testing.assert_allclose(seconds(midnight, start), elapsed, atol=1e-9)

    day = Epoch(2460252.5, scale="tdb")
    ahead = 37 + 32.184 - 0.00146
    for start in (
        "2023-11-04T03:12:00.125Z",
        read_date("2023-11-04T03:12:00.125", scale="utc"),
        Time("2023-11-04T03:12:00.125", scale="utc"),
        # A 64-bit MJD of today has steps of 0.6 microseconds.
        read_date(mjd=60252 + 11520.125 / 86400, scale="utc"),
        read_date("2023-11-04T03:12:37.125", scale="tai"),
    ):
        np.testing.assert_allclose(seconds(day, start), 11520.125 + ahead, atol=1e-5)
    dynamical = read_date("2023-11-04T03:12:00", scale="tdb")
    np.testing.assert_allclose(seconds(day, dynamical), 11520.0, atol=1e-9)

    for date, scale, words in (
        ("2023-11-04T03:12:00Z", "tdb", "is utc"),
        ("2023-11-04T03:12:00+02:00", "utc", "cannot read"),
        ("2045-01-01T00:00:00Z", None, "leap seconds that nobody knows"),
        ("2023-11-04T03:12:00", None, "which time scale"),
    ):
        with pytest.raises(ValueError, match=words):
            read_date(date, scale=scale)
    with pytest.raises(ValueError, match="which time scale"):
        read_date(mjd=60252.0)
    far = read_date("2045-01-01", scale="tdb")
    assert seconds(day, far) == (far.jd1 + far.jd2 - 2460252.5) * 86400


def test_the_star_lands_where_pointing_and_its_error_put_it(observatory):
    """Fails if the pointing or its error is lost, or is taken for the pose."""
    aimed = exposure(pointing=Pointing(5.0, [20.0, -3.0]), settings=["placed"])
    placed = observatory.with_setting(
        "placed", lambda o: o.telescope.pointing_error_mas, [0.0, 0.0]
    )

    def star(error_mas):
        trial = eqx.tree_at(
            lambda o: o.settings["placed"].telescope.pointing_error_mas,
            placed,
            error_mas,
        )
        ready = prepare(SKY, trial, aimed)
        np.testing.assert_array_equal(ready.instrument.pose.shift_arcsec, 0.0)
        return ready.pointing.offset_xy_arcsec

    where, slope = star(jnp.array([1.5, 0.5])), jax.jacobian(star)(jnp.zeros(2))
    np.testing.assert_allclose(where, [0.0215, -0.0025], rtol=1e-12)
    np.testing.assert_allclose(slope, 1e-3 * np.eye(2), rtol=1e-12)


def test_what_was_commanded_survives_and_names_do_not(observatory):
    """Fails if a roll that turns is lost on the way to the camera, or a name is not."""
    turning = exposure(pointing=Pointing(10.0, [1.0, 2.0], roll_stop_deg=58.0))
    assert "roll 10 to 58 deg" in str(turning)
    ready = prepare(SKY, observatory, turning)
    assert (ready.pointing.roll_deg, ready.pointing.roll_stop_deg) == (10.0, 58.0)
    side = prepare(SKY, observatory, exposure(instrument="side"))
    blue = prepare(SKY, observatory, exposure())
    assert jax.tree.structure(side) == jax.tree.structure(blue)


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
    narrow = eqx.filter_jit(lambda words: Frame(None, jnp.ones((3, 4)), words).status)
    assert narrow(jnp.asarray(REJECTED))[0, 0] == REJECTED
    with pytest.raises(Exception, match="32 bits"):
        narrow(jnp.asarray(1 << 40))


def test_a_saved_record_comes_back_the_same(observatory):
    """Fails if a name, a setting, a missing part or a bit is lost on the way."""
    records = (
        observatory,
        exposure(start="2023-11-04T03:12:00Z", command=Wavefront(["tip"], [0.1])),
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


def test_new_names_and_values_do_not_compile_again(observatory):
    """Fails if a name, a time, a roll, a plan or a value of the hardware is static."""
    traces = []

    @eqx.filter_jit
    def rate(ready):
        traces.append(ready)
        window = ready.stop_s - ready.start_s + ready.pointing.roll_deg
        response = ready.instrument.response(ready.telescope, ready.detector)
        image = jnp.full((2, 2), ready.scene.flux * window * jnp.sum(response))
        return Frame(None, image, 0)

    both = observatory.with_setting(
        "low", lambda o: o.instruments["blue"].gain.transmission, 0.25
    )
    exposures = [
        exposure("first"),
        exposure("second", start_s=1e8, pointing=Pointing(7.0, [1.0, 2.0])),
        exposure("third", target="reference", plan=FramePlan(2.0, 7)),
        exposure("fourth", settings=["low"]),
        exposure("fifth", start="2023-11-04T03:12:00Z", settings=["small"]),
    ]
    frames = for_each_exposure(rate, SKY, both, exposures)
    assert len(traces) == 1
    assert [frame.exposure for frame in frames.values()] == list(frames)
    # Collection in s plus the roll in deg, the flux and the half of a setting, against
    # the first: 34 + 5 at 1e3.
    size = {name: float(frame.data[0, 0]) for name, frame in frames.items()}
    by_hand = {
        "first": 1.0,
        "second": (34 + 7) / 39,
        "third": 2 * (7 * 2 + 6 * 2 + 5) / 39,
        "fourth": 0.5,
        "fifth": 0.5,
    }
    for name, factor in by_hand.items():
        np.testing.assert_allclose(size[name] / size["first"], factor, rtol=1e-12)

    ready = [prepare(SKY, both, one) for one in exposures]
    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *ready)
    mapped = jax.vmap(rate)(stacked)
    np.testing.assert_allclose(mapped.data[:, 0, 0], list(size.values()), rtol=1e-14)
    assert len(traces) == 1
    with pytest.raises(ValueError, match="identity 'first'"):
        for_each_exposure(rate, SKY, both, [exposures[0], exposures[0]])
