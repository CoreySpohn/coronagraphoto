"""The records of a telescope, its instruments and its exposures."""

import io
import pickle
import runpy
from dataclasses import replace
from pathlib import Path
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from astropy.io import fits
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from coronachrome import LensletSpectrograph, RoundSpots, SpotPlaces
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.epoch import Epoch
from hwoutils.status import NONFINITE, PIXEL_UNKNOWN, REJECTED, is_unknown
from optixstuff import FramePlan, Pointing
from optixstuff.light import BandRule, Image, Lattice, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from optixstuff.spectral import Band, Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from priorities import Gaussian, Process
from skyscapes.light import sources
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from coronagraphoto.exposure import (
    Exposure,
    Frame,
    check_exposures,
    for_each,
    prepare,
)
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint
from tests.test_field_camera import Slit

EXAMPLES = Path(__file__).parents[1] / "docs" / "observations"
BAND = Band(500.0, 520.0)
RULE = BandRule.from_band(BAND)
BAND_NM, FLAT = [400.0, 600.0], np.full((1, 2, 2), 1e-9)
PLAN = FramePlan(frame_time_s=10.0, n_frames=3)
SHIFT = "pose.shift_arcsec"


class Spot(AbstractOptics):
    """A Gaussian spot that holds a fixed share of the light."""

    passed: jax.Array
    support: Support | None = None
    diameter_m: None = None

    def lattice(self, grid):
        """Take extended light on the samples themselves."""
        return Lattice(grid, 0.45 / grid.step, points=None)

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


class Stepped(Spot):
    """A spot with one field for how it is computed, and one for what it is."""

    options: ClassVar[tuple[str, ...]] = ("batch",)
    batch: int = eqx.field(static=True, default=1)
    side: str = eqx.field(static=True, default="left")


class Wrapped(Spot):
    """An optic that asks another one."""

    rest: Spot = None


class Sized(Spot):
    """A spot of a telescope of 6 m, whose lambda/D therefore is known."""

    diameter_m: float = eqx.field(static=True, default=6.0)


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
    return IntegratingDetector(DetectorHardware(**{**parts, **changes}))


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
    disk: None = None
    local_zodi: None = None
    dust_free: bool = eqx.field(static=True, default=True)
    requires_observer: bool = eqx.field(static=True, default=False)


DATED = Epoch(2460000.5, scale="tdb")
SKY = {"star": Target(epoch=DATED), "reference": Target(2e3, epoch=DATED)}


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
        ("warm_telescope_at_1800nm", "warm:"),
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
        assert edge + wings <= part.optics.lattice(light).room_arcsec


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
        ZeroPoint(0.6 * open_pupil, flat, stop_at_calibration=0.6),
        ZeroPoint(open_pupil, flat, stop_at_calibration=None),
    ):
        # The area and the yield are inside the measurement, so others change nothing.
        for telescope, chip in (
            (Telescope(20.0), sensor()),
            (Telescope(1.0), sensor(survival_fraction=0.1)),
        ):
            response = camera(gain=measured).response(telescope, chip)
            np.testing.assert_allclose(response, expected, rtol=1e-11)
    with pytest.raises(ValueError, match="fraction of light that a stop passes"):
        ZeroPoint(1.0, flat, stop_at_calibration=1.0)


def test_any_rule_counts_the_calibrated_rate():
    """Fails if a rule that misses a bend of the response loses a part of the rate.

    Two nodes and a rule with a break at the bend count the same electrons for the
    reference, a source of 1 Jy at every wavelength. A rule for half of the band is
    refused, because the rate of a part was not measured.
    """
    bent = Transmission([500.0, 507.0, 520.0], [0.0, 1.0, 0.0])
    measured = ZeroPoint(3.0, bent, None)
    for rule in (RULE.coarse(2), BandRule.from_band(BAND, bent)):
        response = camera(gain=measured, rule=rule).response(Telescope(1.0), sensor())
        reference = jy_to_photons_per_nm_per_m2(1.0, rule.nodes_nm)
        rate = response @ (rule.weights_nm * reference)
        np.testing.assert_allclose(rate, 3.0, rtol=1e-14)
    with pytest.raises(ValueError, match="calibrated rate is that of the whole band"):
        camera(gain=measured, rule=BandRule.from_band(Band(500.0, 510.0)))

    def reference(nm):
        return jy_to_photons_per_nm_per_m2(1.0, nm)

    def tilted(nm):
        return (nm - 500.0) * reference(nm)

    # A node has the light about it, and not the value of a rippled curve there.
    held = (RIPPLES_NM >= 500.0) & (RIPPLES_NM <= 520.0)
    ripples = Transmission(RIPPLES_NM[held], RIPPLES[held])
    part = one(gain=ZeroPoint(3.0, ripples, None)).instruments["blue"]
    weights = part.rule.weights_nm * part.response(Telescope(1.0), sensor())
    whole = [
        through(RIPPLES_NM, RIPPLES, f, qe=1 + 0 * QE) for f in (tilted, reference)
    ]
    due = 3.0 * whole[0] / whole[1]
    np.testing.assert_allclose(weights @ tilted(part.rule.nodes_nm), due, rtol=1e-6)


QE_NM, QE = np.array([480.0, 505.0, 512.0, 540.0]), np.array([0.9, 0.4, 0.7, 0.2])
RIPPLES_NM = np.linspace(498.0, 522.0, 49)
RIPPLES = np.where(abs(RIPPLES_NM - 509) < 7, 0.5 + 0.3 * np.sin(4 * RIPPLES_NM), 0.0)


def one(**changes):
    """One instrument behind a filter with ripples, on a chip whose yield bends."""
    parts = {"gain": Transmission(RIPPLES_NM, RIPPLES), "pose": None}
    chip = sensor(qe=None, qe_curve=(QE_NM, QE))
    made = camera(**{**parts, **changes})
    return Observatory(Telescope(20.0), {"chip": chip}, {"blue": made})


def through(gain_nm, gain, spectrum=lambda nm: 1.0, qe=None):
    """Electrons of a flux by an integral on the cells between all bends, NumPy only."""
    edges = np.unique([500.0, 520.0, *gain_nm, *QE_NM])
    edges = edges[(edges >= 500.0) & (edges <= 520.0)]
    unit, weight = np.polynomial.legendre.leggauss(8)
    half = np.diff(edges)[:, None] / 2
    nm = edges[:-1, None] + half * (unit + 1)
    qe = QE if qe is None else qe
    passed = np.interp(nm, gain_nm, gain) * np.interp(nm, QE_NM, qe) * 0.9
    return np.sum(half * weight * passed * spectrum(nm)) * 20.0


def test_the_whole_of_filter_and_detector_is_in_the_response():
    """Fails if a curve is read at the nodes, or if nodes follow a curve in a fit.

    The nodes go where light passes and stay there while a program moves the filter,
    and the light is that of the moved one. A new filter moves them, another scale of
    the same one does not.
    """
    here = one()
    part = here.instruments["blue"]
    nodes = part.rule.nodes_nm
    assert np.all(np.interp(nodes, RIPPLES_NM, RIPPLES) > 0)
    assert np.any(np.interp(RULE.nodes_nm, RIPPLES_NM, RIPPLES) == 0)

    @jax.jit
    def electrons(gain):
        moved = eqx.tree_at(lambda i: i.gain.transmission, part, gain)
        again = Observatory(here.telescope, here.detectors, {"blue": moved})
        moved = again.instruments["blue"]
        np.testing.assert_array_equal(moved.rule.nodes_nm, nodes)
        response = moved.response(here.telescope, here.detectors["chip"])
        return moved.rule.weights_nm @ response

    for gain in (RIPPLES, np.roll(RIPPLES, 3), 0.5 * RIPPLES):
        due = through(RIPPLES_NM, gain)
        np.testing.assert_allclose(electrons(gain), due, rtol=1e-12)
    # One node holds the light too, where filter and yield both change within a step.
    alone = one(rule=BandRule.from_band(BAND, order=1)).instruments["blue"]
    light = alone.rule.weights_nm @ alone.response(
        here.telescope, here.detectors["chip"]
    )
    np.testing.assert_allclose(light, through(RIPPLES_NM, RIPPLES), rtol=1e-12)
    other = np.where(RIPPLES_NM > 512, 0.5, 0.0) * (RIPPLES_NM < 519)
    for gain, same in ((0.5 * RIPPLES, True), (other, False)):
        rule = one(gain=Transmission(RIPPLES_NM, gain)).instruments["blue"].rule
        assert (rule == part.rule) == same
        again = replace(part, gain=Transmission(RIPPLES_NM, gain), detector="chip")
        again = Observatory(here.telescope, here.detectors, {"blue": again})
        np.testing.assert_allclose(
            again.instruments["blue"].rule.nodes_nm, rule.nodes_nm
        )


@pytest.mark.parametrize("kind", ["ripples", "flat", "traced", "spectrograph"])
def test_a_sky_is_read_with_the_passband_and_not_the_rule(kind):
    """Fails if the rule of an instrument passes for an ideal filter, moved or not."""
    band, parts = RULE, {}
    if kind == "flat":
        parts = {"gain": Transmission([500.0, 520.0], [0.5, 0.5])}
    if kind == "spectrograph":
        places = SpotPlaces.straight(60 / 13, (0.0, 40 / 13), 510.0)
        spots = RoundSpots(10 / 13, 510.0)
        lenses = LensletSpectrograph(BAND, 3, 0.02, 0.5, places, spots)
        band, parts = lenses.rule(BAND), {"camera": lenses}
    star = Scene.from_classical(
        FlatStar(1e3),
        Planet([1.0], GridPhysicalModel(BAND_NM, [0.0, 180.0], FLAT, held="linear")),
        dist_pc=10.0,
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        a_AU=1.0,
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
    )

    def read(gain):
        part = camera(**{"gain": Transmission(RIPPLES_NM, gain), "rule": band, **parts})
        if kind != "spectrograph":
            chip = {"chip": sensor(qe=None, qe_curve=(QE_NM, QE))}
            part = Observatory(Telescope(20.0), chip, {"blue": part})
            part = part.instruments["blue"]
        with pytest.raises(ValueError, match=r"ready\.passband"):
            sources(star, part.rule, 0.0, 1.0)
        assert part.rule.of_instrument and not band.of_instrument
        return sources(star, part.passband(sensor()), 0.0, 1.0).flux[0]

    read = jax.jit(read) if kind == "traced" else read
    np.testing.assert_allclose(read(RIPPLES), 1e3, rtol=1e-12)


def test_bare_nodes_are_refused_where_a_curve_is_too_rough():
    """Fails if nodes given by hand lose light without a word, or are moved."""
    nodes, weights = RULE.nodes_nm, RULE.weights_nm
    bare = BandRule(nodes, weights, BAND)
    with pytest.raises(ValueError, match="bare nodes of 'blue' count"):
        one(rule=bare)
    smooth = Transmission(QE_NM, np.array([0.5, 0.5, 0.5, 0.5]))
    chip = {"chip": sensor()}
    kept = Observatory(Telescope(20.0), chip, {"blue": camera(rule=bare, gain=smooth)})
    np.testing.assert_array_equal(kept.instruments["blue"].rule.nodes_nm, nodes)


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
        telescope, detector, part = hardware.configured(exposure(settings=settings))
        image = part.optics.columns(
            [0.0, 0.0], None, RULE.nodes_nm, detector.cells(), pose=part.pose
        )
        total = jnp.sum(part.response(telescope, detector))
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
        with pytest.raises(ValueError) as refusal:
            observatory.with_setting("bad", where, value)
        message = str(refusal.value)
        assert all(word in message for word in ("'bad'", field)), message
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
    # A mask may shift the phase, so its value is complex.
    mask = Observatory(
        observatory.telescope,
        observatory.detectors,
        {"blue": camera(optics=Spot(jnp.asarray(0.6 + 0j)))},
    ).with_setting("phase", lambda o: o.instruments["blue"].optics.passed, 0.6j)
    assert mask.configured(exposure(settings=["phase"]))[2].optics.passed == 0.6j


def test_a_setting_changes_values_and_not_hardware(observatory):
    """Fails if a setting is empty, ambiguous, or needs other hardware."""
    parts = (observatory.telescope, observatory.detectors)
    bare = Observatory(*parts, {"blue": camera(pose=None)})
    area = lambda o: o.telescope.area_m2  # noqa: E731
    for where, value, words in (
        (lambda o: (), (), "picks nothing"),
        (lambda o: (area(o), area(o)), (1.0, 2.0), "telescope.area_m2 twice"),
        (lambda o: o.instruments["blue"].pose, [0, 1], "missing value"),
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
    # A part that is put in place without a constructor shifts the values behind it.
    blue = lambda o: o.instruments["blue"].pose  # noqa: E731
    small = bare.with_setting("small", area, 3.0)
    moved = eqx.tree_at(
        blue, small, observatory.instruments["blue"].pose, is_leaf=lambda x: x is None
    )
    with pytest.raises(ValueError, match="'small' was written for other hardware"):
        moved.configured(exposure(settings=["small"]))


def test_a_setting_outlives_how_an_optic_is_computed():
    """Fails if a batch size cannot change under a setting, or another optic can.

    Also for an optic inside another one, as behind the delivered light of a star.
    """
    plain, seen = Stepped(jnp.asarray(0.6)), lambda o: o.instruments["blue"].optics
    around = lambda o: Wrapped(jnp.ones(()), rest=o)  # noqa: E731
    for wrap, core in ((lambda o: o, lambda o: o), (around, lambda o: o.rest)):
        parts = (
            Telescope(20.0),
            {"chip": sensor()},
            {"blue": camera(optics=wrap(plain))},
        )
        made = Observatory(*parts)
        made = made.with_setting("dim", lambda o, c=core: c(seen(o)).passed, 0.3)
        for swap in (
            lambda new, m=made: eqx.tree_at(seen, m, new),
            lambda new, m=made: replace(m, instruments={"blue": camera(optics=new)}),
        ):
            after = swap(wrap(replace(plain, batch=4)))
            after = core(after.configured(exposure(settings=["dim"]))[2].optics)
            assert after.batch == 4 and after.passed == 0.3
            with pytest.raises(ValueError, match="'dim' was written for other"):
                other = swap(wrap(replace(plain, side="right")))
                other.configured(exposure(settings=["dim"]))


def test_parts_that_do_not_fit_are_refused():
    """Fails if a gain in percent, or a wrong part, passes silently.

    A camera that reads the phase is refused an optic of brightness alone, and glow
    behind the stop.
    """
    glow = {"warm_surfaces": {"relay": WarmSurface(300.0, 0.1)}}
    toy = {"camera": Slit(), "optics": ToyCoronagraph(BAND, 6.0, 0.3)}
    for changes, error, words in (
        ({"gain": Transmission([500.0, 520.0], [50, 50])}, ValueError, "throughput"),
        ({"cosmic_ray_survival": 90.0}, ValueError, "cosmic_ray_survival"),
        ({"detector": 3}, TypeError, "detector must be of type str"),
        ({"camera": Slit()}, ValueError, "Spot gives brightness and no field"),
        (toy | glow, ValueError, "warm surfaces behind the stop"),
    ):
        with pytest.raises(error, match=words):
            camera(**changes)
    with pytest.raises(ValueError, match="area_m2"):
        Telescope(0.0)
    chip = sensor()
    for detectors, error, words in (
        ({"other": chip}, ValueError, "'blue' names the detector 'chip'"),
        ({"chip": chip.hardware}, TypeError, "data sheet of a chip"),
        (chip, TypeError, "by name"),
    ):
        with pytest.raises(error, match=words):
            Observatory(Telescope(20.0), detectors, {"blue": camera()})


def test_a_band_that_the_optics_do_not_hold_is_refused_at_once():
    """Fails if it is said only when an image is made, or without a way out."""
    held = ToyCoronagraph(Band(500.0, 550.0), 6.0, 0.2, stop=0.6)
    chip = {"chip": sensor(pixel_scale_arcsec=0.005)}

    def observatory(low, high):
        gain = Transmission([500.0, 600.0], [0.5, 0.5])
        rule = BandRule.from_band(Band(low, high))
        parts = {"v": camera(optics=held, rule=rule, gain=gain)}
        return Observatory(Telescope(20.0), chip, parts)

    observatory(510.0, 540.0)
    said = r"'v' hold 500 to 550 nm.*asks for 520 to 570 nm.*band=Band\(520, 570\)"
    with pytest.raises(ValueError, match=said):
        observatory(520.0, 570.0)


@pytest.mark.parametrize("pixel_mas, needed", [(8.0, 1), (9.0, 2), (30.0, 4)])
def test_pixels_that_are_too_wide_are_refused_at_once(pixel_mas, needed):
    """Fails if the message comes late, or if following it does not help.

    A wave of 500 nm on 6 m is 17.19 mas, so samples have to be closer than 8.59 mas.
    """
    toy = ToyCoronagraph(BAND, 6.0, 0.2, stop=0.6)
    chip = DetectorHardware(pixel_scale_arcsec=pixel_mas / 1e3, shape=(4, 4), qe=0.8)

    def observatory(samples):
        detector = {"chip": IntegratingDetector(chip, oversample=samples)}
        return Observatory(Telescope(20.0), detector, {"v": camera(optics=toy)})

    if needed > 1:
        said = rf"every {pixel_mas:g} mas.*IntegratingDetector.*oversample={needed}\)"
        with pytest.raises(ValueError, match=said):
            observatory(1)
        with pytest.raises(ValueError, match="oversample"):
            observatory(needed - 1)
    observatory(needed)
    chip = DetectorHardware(pixel_scale_arcsec=pixel_mas, shape=(4, 4), qe=0.8)
    with pytest.raises(ValueError, match="in arcsec, not in mas"):
        observatory(1)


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
        ({"plan": 30.0}, "plan of the exposure 'a'"),
        ({"pointing": 5.0}, "pointing of the exposure 'a'"),
        ({"target": None}, "target of the exposure 'a'"),
        ({"settings": "wheel"}, r"a list of names: \['wheel'\]"),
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
    for exposures, words in (
        ([exposure(), exposure(start_s=500.0)], "identity 'a'"),
        ([exposure(target="nobody")], "'a' names the target 'nobody'"),
        ([exposure(instrument="green")], "'a' names the instrument 'green'"),
        ([exposure(settings=["missing"])], "'a' names the setting 'missing'"),
        ([exposure(settings=["moved", "wheel"])], "both set"),
    ):
        with pytest.raises(ValueError, match=words):
            check_exposures(SKY, observatory, exposures)
    other = {**SKY, "reference": Target(epoch=Epoch(2460001.5, scale="tdb"))}
    pair = [exposure(), exposure("r", target="reference", instrument="side")]
    check_exposures(SKY, observatory, pair)
    with pytest.raises(ValueError, match="different epochs"):
        check_exposures(other, observatory, pair)


def test_what_stands_in_the_wrong_place_is_said_by_name(observatory):
    """Fails if a common slip ends in words about Python and not about the call."""
    for call, words in (
        (lambda: prepare(SKY["star"], observatory, exposure()), "dictionary of scenes"),
        (lambda: prepare(SKY, observatory, [exposure()]), "of type Exposure"),
        (lambda: check_exposures(SKY, observatory, exposure()), r"\[exposure\]"),
        (lambda: collect(exposure()), r"prepare\(sky, observatory, exposure\)"),
    ):
        with pytest.raises(TypeError, match=words):
            call()


def test_a_date_counts_from_the_epoch_of_the_target(observatory):
    """Fails if a start as a date loses a leap second or the scale of the scene.

    UTC had a leap second at the end of 2016. On 2023-11-04 TDB was ahead of UTC by
    37 s (leap seconds) + 32.184 s (TT) - 1.4 ms (the annual term).
    """
    for epoch, start, elapsed_s in (
        (Epoch(2457754.5, scale="utc"), "2016-12-31T23:59:59Z", -2.0),
        (Epoch(2460252.5), "2023-11-04T03:12:00Z", 11520 + 37 + 32.184 - 0.00146),
    ):
        sky = {"star": Target(epoch=epoch)}
        ready = prepare(sky, observatory, exposure(start=start))
        np.testing.assert_allclose(ready.start_s, elapsed_s, atol=1e-5)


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


class Ramps(eqx.Module):
    """Stands for the noise of an exposure that was not read like the others."""

    groups: jax.Array

    def __call__(self, detector, charge_e, plan):
        """Return a noise."""


def test_what_was_commanded_survives_and_names_do_not(observatory):
    """Fails if a roll that turns is lost on the way to the camera, or a name is not."""
    ramps, kick = Ramps(jnp.ones(3)), Gaussian(("tip",), [0.0], [[1.0]])
    turning = exposure(
        pointing=Pointing(10.0, [1.0, 2.0], roll_stop_deg=58.0),
        slew_kick_nm=kick,
        noise=ramps,
    )
    assert "roll 10 to 58 deg" in str(turning)
    ready = prepare(SKY, observatory, turning)
    assert (ready.pointing.roll_deg, ready.pointing.roll_stop_deg) == (10.0, 58.0)
    assert ready.slew_kick_nm is kick and ready.noise is ramps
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
    mapped = jax.vmap(lambda values: Frame("a", values, 0))(jnp.stack([image, image]))
    assert mapped.status.shape == (2, 3, 4) and mapped.status[1, 1, 2] == NONFINITE
    assert recorded.data.dtype == simulated.data.dtype
    expected = np.zeros((3, 4), int)
    expected[1, 2] = expected[0, 3] = NONFINITE
    expected[2, 0] = REJECTED
    np.testing.assert_array_equal(recorded.status, expected)
    assert np.isnan(recorded.data[1, 2]) and is_unknown(recorded.status).sum() == 3
    with pytest.raises(TypeError, match="mask"):
        Frame("a", image, np.isnan(image))
    with pytest.raises(ValueError, match="32 bits"):
        Frame("a", image, 1 << 40)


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


def test_items_of_two_kinds_come_back_in_their_places():
    """Fails if a loop over exposures of two shapes mixes up their results."""
    sizes = 2, 3, 3, 2
    items = [jnp.full(size, i + 1.0) for i, size in enumerate(sizes)]
    for call in (for_each, eqx.filter_jit(for_each)):
        np.testing.assert_array_equal(call(jnp.sum, items), [2.0, 6.0, 9.0, 8.0])


def test_modes_that_drift_together_are_predicted_together(observatory):
    """Fails if an exposure without a slew loses how two modes go with each other."""
    push = [[4.0, 1.0], [1.0, 1.0]]
    drift = Process.from_covariance(("tip", "focus"), push, [900.0, 5e3])
    telescope = replace(observatory.telescope, drift=drift)
    ready = prepare(SKY, replace(observatory, telescope=telescope), exposure())
    root = ready.predicted_wavefront().spread_nm
    now = drift.covariance([0.0])[0, :, 0]
    assert abs(now[0, 1]) > 0.5
    np.testing.assert_allclose(root @ root.T, now, rtol=1e-12)


def test_new_names_and_values_do_not_compile_again(observatory):
    """Fails if a name, a time, a roll, a plan or a value of the hardware is static."""
    traces = []

    @eqx.filter_jit
    def rate(ready):
        traces.append(ready)
        window = ready.stop_s - ready.start_s + ready.pointing.roll_deg
        response = ready.instrument.response(ready.telescope, ready.detector)
        return ready.scene.flux * window * jnp.sum(response)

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
    ready = {one.identity: prepare(SKY, both, one) for one in exposures}
    size = {name: float(rate(one)) for name, one in ready.items()}
    assert len(traces) == 1
    # Collection in s plus the roll in deg, the flux and the half of a setting, against
    # the first: 34 + 5 at 1e3.
    by_hand = {
        "first": 1.0,
        "second": (34 + 7) / 39,
        "third": 2 * (7 * 2 + 6 * 2 + 5) / 39,
        "fourth": 0.5,
        "fifth": 0.5,
    }
    for name, factor in by_hand.items():
        np.testing.assert_allclose(size[name] / size["first"], factor, rtol=1e-12)

    stacked = jax.tree.map(lambda *leaves: jnp.stack(leaves), *ready.values())
    mapped = jax.vmap(rate)(stacked)
    np.testing.assert_allclose(mapped, list(size.values()), rtol=1e-14)
    assert len(traces) == 1


@pytest.mark.parametrize(
    ("scene", "changes", "why"),
    [
        (Target(dust_free=False), {}, "has no disk and no local zodi"),
        (Target(), {"start": "2024-01-01T00:00:00Z"}, "has none to count from"),
        (Target(), {"slew_kick_nm": Gaussian(["tip"], [1.0], [[1.0]])}, "no drift"),
    ],
)
def test_what_was_left_out_is_refused(observatory, scene, changes, why):
    """Fails if missing dust, a missing date or a missing drift gives an answer."""
    still = Observatory(Telescope(20.0), observatory.detectors, {"blue": camera()})
    with pytest.raises(ValueError, match=why):
        prepare({"star": scene}, still, exposure(**changes))


def test_two_statements_of_one_fact_have_to_agree():
    """Fails if a filter or an area that another part contradicts is taken."""
    wide = Transmission([490.0, 500.0, 520.0, 530.0], [0.0, 0.5, 0.5, 0.0])
    with pytest.raises(ValueError, match="of the filter in gain is outside"):
        camera(gain=wide)
    camera(gain=wide, rule=BandRule.from_band(Band(490.0, 530.0)))
    # Half of the light is in a line of 0.02 nm, in a curve over 1000 nm.
    knots = [1.0, 9.99, 10.0, 10.01, 500.0, 510.0, 520.0, 1001.0]
    line = Transmission(knots, [0.0, 0.0, 1.0, 0.0, 0.0, 1e-3, 0.0, 0.0])
    with pytest.raises(ValueError, match="50% of the filter in gain is outside"):
        camera(gain=line)


def test_cosmic_rays_are_lost_beside_a_measured_rate_too():
    """Fails if a zero point drops the loss to cosmic rays, or it is applied twice."""
    flat = Transmission([500.0, 520.0], [7.0, 7.0])
    for gain in (camera().gain, ZeroPoint(1e8, flat, None)):
        whole = camera(gain=gain).response(Telescope(20.0), sensor())
        kept = camera(gain=gain, cosmic_ray_survival=0.75)
        np.testing.assert_allclose(
            kept.response(Telescope(20.0), sensor()), 0.75 * whole, rtol=1e-12
        )


@pytest.mark.parametrize(("order", "marked"), [(None, False), (2, True)])
def test_the_rule_reaches_the_pixels_or_they_are_marked(order, marked):
    """Fails if pixels beyond what the nodes hold carry no mark, or get no nodes.

    The detector has been moved, so its far corner lies farther from the star.
    """
    wide, shift = Band(480.0, 620.0), (0.5, -0.2)
    rule = BandRule.from_band(wide, order=order)
    gain = Transmission([480.0, 620.0], [0.5, 0.5])
    spot = Sized(jnp.asarray(0.6))
    part = camera(optics=spot, rule=rule, gain=gain, pose=Pose(shift))
    made = Observatory(Telescope(20.0), {"chip": sensor()}, {"blue": part})
    rule = made.instruments["blue"].rule
    model = GridPhysicalModel(
        [480.0, 620.0], [0.0, 180.0], np.full((1, 2, 2), 1e-3), held="linear"
    )
    scene = Scene.from_classical(
        FlatStar(100.0),
        Planet([1.0], model),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=1e-6,  # the planet is on the star, so one place says what is far
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,
    )
    ready = prepare({"star": scene}, made, exposure(start_s=0.0))
    x, y = ready.detector.charge_grid.coordinates()
    lod = made.instruments["blue"].optics.lod_arcsec(wide.center_nm)
    far = np.hypot(x - shift[0], y - shift[1]) > rule.held_lod() * lod
    words = np.asarray(collect(ready).charge.status)
    unknown = np.any((words & PIXEL_UNKNOWN) != 0, axis=0)
    np.testing.assert_array_equal(unknown, far)
    assert far.any() == marked
    assert (rule.nodes_nm.size > 4) != marked
