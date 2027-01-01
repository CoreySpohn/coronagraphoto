"""The hardware of an observation: telescope, detectors, instruments and settings.

These are the values a scientist writes down. Nothing here computes an image. A
parameter is stored once, on the object it describes: the area and the drift on the
telescope, noise and offset on the detector, the optics and the calibration on the
instrument, and what was commanded on the :class:`~coronagraphoto.exposure.Exposure`.

Every number that a fit may move is an array. Names, grids and bands are static.
"""

import math
from collections.abc import Callable
from dataclasses import fields, replace
from functools import partial
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import AbstractDetector
from hwoutils.conversions import arcsec_to_mas, jy_to_photons_per_nm_per_m2
from hwoutils.leaves import (
    as_complex_leaf,
    as_float_leaf,
    as_leaf,
    holds_tracer,
    is_concrete,
    is_none,
    is_param,
    optional,
    require_range,
)
from hwoutils.precision import require_float64
from jax.scipy.linalg import block_diag
from jaxtyping import Array
from optixstuff.attitude import AttitudeResponse
from optixstuff.camera import AbstractCamera, IndependentSpots
from optixstuff.history import WavefrontHistory
from optixstuff.light import BandRule, Passband, Pose
from optixstuff.optics import AbstractOptics
from optixstuff.placement import Placement
from optixstuff.spectral import Band, Transmission, within_band
from optixstuff.warm_surface import WarmSurface
from optixstuff.wavefront_error import AbstractWavefrontError
from optixstuff.wavefront_error_map import WavefrontErrorMap
from orbix.observatory import AbstractObserver
from priorities import Process

__all__ = ["Instrument", "Observatory", "Telescope", "ZeroPoint"]


_AREA_ROOM = 0.1  # tol: physical, spiders, gaps and a soft edge between two areas
# Open area of a mirror over a disk of the width that its lambda/D is counted in: a hole
# of 0.7 of that width, and segments around a disk that an inscribed width leaves out.
_LEAST_OPEN, _MOST_OPEN = 0.5, 1.5  # tol: physical
_SIZE_ROOM = 0.01  # tol: physical, one diameter written with two or three digits
_OUTSIDE_BAND = 0.01  # tol: physical, share of a filter that a rule may leave out
_BARE_ERROR = 1e-3  # tol: physical, light of a flat star that bare nodes may miss
_MANY_SAMPLES = 20  # a pixel ten lambda/D wide holds no image: more likely a wrong unit


def _require_type(name, value, kinds) -> None:
    """Refuse a part of another kind, in the words of the field that holds it."""
    if not isinstance(value, kinds):
        kinds = kinds if isinstance(kinds, tuple) else (kinds,)
        wanted = " or ".join(k.__name__ for k in kinds if k is not type(None))
        got = f"{type(value).__module__}.{type(value).__name__}"
        raise TypeError(f"{name} must be of type {wanted}, got {got}")


def _by_name(parts) -> dict:
    """Return the parts of an observatory by name, and refuse one without a name."""
    if isinstance(parts, eqx.Module):
        raise TypeError(
            "an observatory holds its detectors and instruments by name, as in "
            f"{{'visible': detector}}, got one {type(parts).__name__}"
        )
    return dict(parts)


class Telescope(eqx.Module):
    """What all instruments share.

    Attributes:
        area_m2: Open area of the entrance pupil, in m^2, or None with a
            ``diameter_m``. The optics count a photon that arrives on this area as one.
            An observatory refuses optics whose entrance pupil has an open area that
            differs by over 10 percent. For optics that do not know their open area it
            refuses less than half, or more than one and a half, of a full disk of their
            ``diameter_m``.
        drift: How the wavefront moves by itself, as named modes in nm, or None for a
            telescope that holds still. With a settling time a mode follows what drives
            it, such as heat, with a delay, and moves smoothly over short times.
        history: What the wavefront is known to have done, as somebody worked it out: a
            thermal run, a loop, a walk that was drawn before. None is for a telescope
            of which nothing is known. The command of an exposure and the drift add to
            it, mode by mode, and ``drift`` is what is not known about it, such as the
            error of the run. The optics of every instrument have to answer its modes.
        attitude_response: How the wavefront answers to the roll, as named modes whose
            size is unknown, or None for a telescope that does not care. It comes back
            at each return to a roll, in every exposure and visit, so it does not
            average as a drift does. ``process`` holds it together with the drift.
        pointing_error_mas: Where the star lands before the mask, minus where the
            pointing of the exposure puts it: (x, y) on the detector's axes, shape (2,).
            It is one value for as long as the star is not placed again, so each
            placement is a setting, and a fit frees the value of that setting.
        roll_error_deg: Position angle of detector +y, minus the roll that the pointing
            of the exposure states, in degrees east of north. It turns the sky on the
            detector about the star. Like ``pointing_error_mas`` it is one value for as
            long as the telescope is not turned again, so each roll is a setting, and a
            fit frees the value of that setting. **One error for all rolls cannot be
            told from the position angles of everything in the sky**: frames show it
            only where the orbit of a planet or the shape of a disk is known.
        unknown: Errors of the wavefront that no mode names, by name, as spectra on the
            entrance pupil. Instruments that name one of them see the same errors, in
            every filter and at every command of a mirror, which is known.
        wavefront_error: The errors of this one mirror, or None. Every image of every
            instrument is drawn with them, so a truth takes a draw of them, and a fit
            frees their ``ripples`` and finds them from the light of the star. The other
            fields that hold errors say how large they may be, and these say what they
            are. Their ``diameter_m`` is the width of the mirror.
        warm_surfaces: What is warm ahead of the coronagraph, by name: the mirrors, and
            anything else that shines into the beam. Its light passes mask and stops as
            an even sky does, and then all losses of an instrument, so its emissivity is
            counted ahead of those losses.
        diameter_m: Diameter of the mirror in m, or None for the one that the optics of
            each instrument are drawn for (``AbstractOptics.diameter_m``). It is a
            number that can be varied and differentiated: **the design grows with the
            mirror, pixels included.** A mirror s times as wide as a drawing sees
            every angle on the sky s times as large in that drawing, and collects s^2
            times the light, so one optic, table and compiled program serve every
            size. Masks, stops, wavefronts and drifts in nm, pixels and their noise do
            not change, the field of view is fixed in lambda/D and so shrinks on the
            sky, and a pixel of a mirror s times as wide sees 1/s of the drawn angle.
            Pixels of a fixed angle, a mask of a fixed size in um at another focal
            ratio, and segments and gaps of a fixed size are another drawing: another
            optic. Errors in ``unknown`` and in ``wavefront_error`` keep their spectrum
            in cycles per meter, so a wider mirror has more ripples across it.

            The area is then made: the ``open_share`` of the optics times pi/4 D^2,
            and ``area_m2`` is None. Only for optics that do not say their open share
            does ``area_m2`` have to be given, and it is the area of the mirror **as
            drawn**, which is scaled by s^2. A measured :class:`ZeroPoint` is that of
            the mirror as drawn too, and is scaled by s^2.
        observer: Where the telescope is in the solar system at any date, as a
            trajectory of ``orbix.observatory``: ``GeocentricObserver()``,
            ``L2HaloObserver.from_default()`` or a ``PrecomputedObserver`` of a mission.
            None is for a telescope that does not say. Then a scene with stars or
            galaxies behind its target is refused, because they shift against it with
            the parallax of the date. **The local zodiacal light does not read it:** its
            table was measured from the Earth, and the Sun is seen from there.
    """

    area_m2: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    drift: Process | None = None
    diameter_m: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )
    pointing_error_mas: Array = eqx.field(
        default=(0.0, 0.0), converter=as_float_leaf, kw_only=True
    )
    unknown: dict[str, AbstractWavefrontError] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )
    wavefront_error: WavefrontErrorMap | None = eqx.field(default=None, kw_only=True)
    warm_surfaces: dict[str, WarmSurface] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )
    roll_error_deg: Array = eqx.field(
        default=0.0, converter=as_float_leaf, kw_only=True
    )
    observer: AbstractObserver | None = eqx.field(default=None, kw_only=True)
    history: WavefrontHistory | None = eqx.field(default=None, kw_only=True)
    attitude_response: AttitudeResponse | None = eqx.field(default=None, kw_only=True)

    def __check_init__(self):
        """Refuse a mirror that collects nothing, and parts of another kind."""
        _require_type("drift", self.drift, (Process, type(None)))
        _require_type("observer", self.observer, (AbstractObserver, type(None)))
        _require_type("history", self.history, (WavefrontHistory, type(None)))
        answer = self.attitude_response
        _require_type("attitude_response", answer, (AttitudeResponse, type(None)))
        for name, one in self.unknown.items():
            _require_type(f"unknown[{name!r}]", one, AbstractWavefrontError)
        errors = self.wavefront_error
        _require_type("wavefront_error", errors, (WavefrontErrorMap, type(None)))
        for name, one in self.warm_surfaces.items():
            _require_type(f"warm_surfaces[{name!r}]", one, WarmSurface)
        if self.area_m2 is None and self.diameter_m is None:
            raise ValueError("a telescope needs area_m2 or diameter_m")
        for name in ("area_m2", "diameter_m"):
            if (value := getattr(self, name)) is not None:
                if value.shape != ():
                    raise ValueError(f"{name} must be one number")
                require_range(name, value, 0.0, open_low=True)
        if self.pointing_error_mas.shape != (2,):
            raise ValueError("pointing_error_mas must have shape (2,): (x, y)")
        require_range("pointing_error_mas", self.pointing_error_mas)
        if self.roll_error_deg.shape != ():
            raise ValueError("roll_error_deg must be one number")
        require_range("roll_error_deg", self.roll_error_deg)
        require_float64(
            "a telescope",
            self.area_m2,
            self.diameter_m,
            self.pointing_error_mas,
            self.roll_error_deg,
            self.warm_surfaces,
            self.observer,
            self.history,
            self.wavefront_error,
            self.attitude_response,
        )

    @property
    def process(self) -> Process | None:
        """All that is unknown of the named modes and goes on between exposures.

        It is the drift, and then the numbers of ``attitude_response`` as modes that
        never forget, named by its ``states``. An optic does not know these names:
        ``PreparedExposure.modes`` turns them into its modes at the roll of an exposure.
        None for a telescope without either.
        """
        drift, answer = self.drift, self.attitude_response
        if answer is None:
            return drift
        sigma_nm = answer.sigma_nm.ravel()
        endless = jnp.full(sigma_nm.size, jnp.inf)
        if drift is None:
            return Process(answer.states, sigma_nm, endless)
        own = jnp.eye(sigma_nm.size)
        settle_s, mix, stir = drift.settle_s, drift.mix, drift.stir
        return Process(
            (*drift.names, *answer.states),
            jnp.concatenate((drift.sigma, sigma_nm)),
            jnp.concatenate((drift.tau_s, endless)),
            # What never moves settles in any time.
            None if settle_s is None else jnp.append(settle_s, jnp.ones_like(sigma_nm)),
            None if mix is None else block_diag(mix, own),
            None if stir is None else block_diag(stir, own),
        )


def _as_stop(value):
    """Store a share, or a placement of its own that no fit of the optics moves."""
    if isinstance(value, Placement):
        return jax.tree.map(jnp.copy, value)
    return as_float_leaf(value)


class ZeroPoint(eqx.Module):
    """A measured count rate, in place of an area, a throughput and a detector yield.

    The reference is a source of 1 Jy at every wavelength, away from the focal mask. Its
    rate holds everything between the sky and the counted electrons. The optics count
    the loss at the pupil stop as well, so say what the rate was measured through.

    Attributes:
        electrons_per_s_per_jy: Electrons per second from the reference, summed over all
            pixels and over the whole of ``relative_response``.
        relative_response: Relative number of electrons per photon against wavelength:
            mirrors, filter and detector together. Its scale does not matter.
        stop_at_calibration: What the stop did to the reference when the rate was
            measured. A ``Placement`` says where the stop of the optics stood then, and
            the optics work out the share of the light that it passed. **The reference
            saw the same mirror as every star**, so that share follows a mirror that a
            fit makes uneven, and the fit cannot trade it for the flux of the star. It
            does not follow the stop, which stands elsewhere in every visit. A number
            between 0 and 1 is that share for optics that cannot work it out, and it
            stays. None is for a rate that was corrected for the stop.
    """

    electrons_per_s_per_jy: Array = eqx.field(converter=as_float_leaf)
    relative_response: Transmission
    stop_at_calibration: Array | Placement | None = eqx.field(
        converter=optional(_as_stop)
    )

    def __check_init__(self):
        """Refuse a rate, a share or a response that cannot calibrate anything."""
        _require_type("relative_response", self.relative_response, Transmission)
        rate, stop = self.electrons_per_s_per_jy, self.stop_at_calibration
        fraction = None if isinstance(stop, Placement) else stop
        if rate.shape != () or (fraction is not None and fraction.shape != ()):
            raise ValueError("the rate and the fraction of a zero point are one number")
        require_range("electrons_per_s_per_jy", rate, 0.0, open_low=True)
        if fraction is not None:
            require_range(
                "the fraction of light that a stop passes",
                fraction,
                0.0,
                1.0,
                open_low=True,
                open_high=True,
            )
        response = self.relative_response.transmission
        if is_concrete(response) and not np.any(np.asarray(response)):
            raise ValueError("relative_response is zero at every wavelength")
        require_float64("a zero point", self)

    def electrons_per_photon_m2(
        self, rule: BandRule, optics: AbstractOptics | None = None
    ) -> Array:
        """Return electrons per photon/m^2 at the pupil, before the optics' own loss.

        The light of the reference source is integrated over the whole of
        ``relative_response``, and counts the calibrated rate with any nodes.

        Args:
            rule: Wavelength rule that spans the whole of ``relative_response``.
            optics: The optics that the rate was measured through, as they are now. Only
                a ``stop_at_calibration`` that is a ``Placement`` needs them.

        Returns:
            Area times throughput times detector yield at each node, in m^2.
        """
        rate, curve = self.electrons_per_s_per_jy, self.relative_response
        if isinstance(self.stop_at_calibration, Placement):
            if optics is None:
                raise ValueError(
                    "this rate was measured behind the stop of some optics: give them"
                )
            rate = rate / optics.passed_share(self.stop_at_calibration)
        elif self.stop_at_calibration is not None:
            rate = rate / self.stop_at_calibration
        passband = Passband(rule, curve, curve.wavelength_nm.nm)
        relative = passband.response
        reference = passband.moments(partial(jy_to_photons_per_nm_per_m2, 1.0))
        return rate / (rule.weights_nm @ (reference * relative)) * relative


class _Counted(eqx.Module):
    """Electrons per photon against wavelength: a filter times the yield behind it."""

    gain: Transmission
    quantum_yield: Transmission | Array

    def __call__(self, wavelength_nm):
        counted = self.quantum_yield
        if isinstance(counted, Transmission):
            counted = counted(wavelength_nm)
        return self.gain(wavelength_nm) * counted


def _own(rule):
    """Mark a rule as that of an instrument, and leave another thing to the checks."""
    return rule.owned() if isinstance(rule, BandRule) else rule


class Instrument(eqx.Module):
    """One band of one instrument. Another filter is another instrument.

    Each loss of light has one home:

    ============================ ====================================================
    Loss                         Where it is counted
    ============================ ====================================================
    Collecting area              ``Telescope``: ``area_m2`` or ``diameter_m``
    Focal mask and pupil stops   ``optics``: 1 is a photon on the entrance pupil
    Mirrors, filter and prism    ``gain``, as a ``Transmission``
    Light beside the lenslets    ``camera``
    Window of the detector       ``quantum_yield`` of the detector (its survival)
    Electrons per photon         ``quantum_yield`` of the detector
    Pixel to pixel differences   ``gather`` of the detector
    Data lost to cosmic rays      ``cosmic_ray_survival``
    ============================ ====================================================

    A :class:`ZeroPoint` is a measurement of the area, the mirrors, the filter and the
    yield together. With one, neither ``area_m2`` nor ``quantum_yield`` is applied.
    It was measured with the mirror as drawn: ``Telescope.diameter_m`` scales it.
    Cosmic rays are not in such a rate, so ``cosmic_ray_survival`` is applied either
    way. :meth:`response` is the product.

    Attributes:
        optics: What makes an image of the sky. With a spectrograph that reads the
            phase, one that is no ``IndependentSpots``, this must supply the complex
            amplitudes of ``focal_field``. A table of intensities alone cannot
            specify them.
        detector: Name of the detector that the light falls on. Instruments that name
            one detector take turns.
        rule: Wavelength nodes and weights of the band. A rule that says nothing about
            their number (``BandRule.from_band`` without ``order``) gets the nodes
            that its pixels need from the observatory, and is fixed from then on. It
            has to cover a filter in ``gain`` whose curve ends at zero. The
            observatory places the nodes where filter and detector pass light, and a
            fit that moves these curves leaves them there. A spectrograph keeps its
            own. The rule only says where images are drawn: read a sky with
            :meth:`passband`. A rule of bare nodes is taken as it is, and refused if it
            misses over 0.1 percent of the light of a star without color.
        gain: Fraction of the photons that mirrors and filter pass, against wavelength,
            or a measured zero point.
        pose: Where the detector sits behind the optics, or None. It is a calibration
            of the instrument. Where the telescope points belongs to the exposure.
            With a camera it moves the image on the entrance of the camera.
        camera: A spectrograph between the optics and the detector, or None if the
            optics put their light on the detector. Its ``rule(band)`` has nodes that
            are close enough for a smooth spectrum, and a wider rule is refused. The
            observatory refuses a detector whose pixels have another size than the
            spectrograph wants, or that ends before the spectra do.
        unknown: Names of the errors in ``Telescope.unknown`` that reach this
            instrument. An error behind the telescope, such as that of a filter, has a
            name of its own there that only this instrument lists, or its setting. An
            empty tuple says that the optics are exact. None says nothing, and then what
            depends on it refuses.
        cosmic_ray_survival: Share of the light that is left when the data that cosmic
            rays have hit are thrown away, between 0 and 1.
        warm_surfaces: What is warm behind the stop and ahead of the camera, by name:
            relay mirrors, filters, windows. No mask or stop acts on its light, which
            is even over the detector and comes with the area of the whole pupil. It
            passes all losses in the table above, so its emissivity is counted ahead of
            those losses. This takes the parts to fill the beam of the whole pupil and
            no more: behind a cold stop that leaves 0.8 of that area in view, give 0.8
            of the emissivity. A spectrograph that reads the phase refuses them, since
            an even density says nothing of its waves.
        sky_reach_arcsec: How far from the axis dust and galaxies are drawn point by
            point, in the drawing of the optics. None is the detector and 8 lambda/D
            around it. What lies beyond is taken as smooth, and pixels for which that
            is not good enough carry ``SOURCE_LEFT_OUT``. For a belt or a clump that is
            brighter than what is on the detector, give a reach that holds it. The time
            of an image grows with its square. An optic draws no farther than it can.
    """

    optics: AbstractOptics
    detector: str = eqx.field(static=True)
    rule: BandRule = eqx.field(converter=_own)
    gain: Transmission | ZeroPoint
    pose: Pose | None = None
    camera: AbstractCamera | None = None
    unknown: tuple[str, ...] | None = eqx.field(
        default=None, static=True, converter=optional(tuple), kw_only=True
    )
    cosmic_ray_survival: Array = eqx.field(
        default=1.0, converter=as_float_leaf, kw_only=True
    )
    warm_surfaces: dict[str, WarmSurface] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )
    sky_reach_arcsec: float | None = eqx.field(
        default=None, static=True, converter=optional(float), kw_only=True
    )

    def __check_init__(self):
        """Refuse parts of another kind, and parts that do not fit each other."""
        _require_type("optics", self.optics, AbstractOptics)
        _require_type("detector", self.detector, str)
        _require_type("rule", self.rule, BandRule)
        _require_type("gain", self.gain, (Transmission, ZeroPoint))
        _require_type("pose", self.pose, (Pose, type(None)))
        _require_type("camera", self.camera, (AbstractCamera, type(None)))
        for name, one in self.warm_surfaces.items():
            _require_type(f"warm_surfaces[{name!r}]", one, WarmSurface)
        require_float64("an instrument", self.warm_surfaces)
        if self.camera is not None:
            if not isinstance(self.camera, IndependentSpots):
                if type(self.optics).focal_field is AbstractOptics.focal_field:
                    raise ValueError(
                        f"{type(self.optics).__name__} gives brightness and no field, "
                        f"and {type(self.camera).__name__} reads the phase: take "
                        "optics with focal_field, or a camera of independent spots"
                    )
                if self.warm_surfaces:
                    raise ValueError(
                        "warm surfaces behind the stop need a model of their "
                        "coherence at the spectrograph entrance"
                    )
            if is_concrete(self.camera):
                self.camera.check_rule(self.rule)
        if isinstance(self.gain, ZeroPoint):
            band, whole = self.rule.band, self.gain.relative_response
            if band.low_nm > whole.low_nm or band.high_nm < whole.high_nm:
                raise ValueError(
                    f"the rule covers {band}, and the calibrated rate is that of the "
                    f"whole band, {whole.low_nm} to {whole.high_nm} nm"
                )
        else:
            require_range("the throughput in gain", self.gain.transmission, 0.0, 1.0)
            _require_covered(self.rule.band, self.gain)
        if self.cosmic_ray_survival.shape != ():
            raise ValueError("cosmic_ray_survival must be one number")
        require_range("cosmic_ray_survival", self.cosmic_ray_survival, 0.0, 1.0)

    def response(self, telescope: Telescope, detector: AbstractDetector) -> Array:
        """Return the electrons that a photon on each m^2 of the pupil gives.

        Times a flux in photons/s/m^2/nm, summed over the nodes with the weights of the
        rule, it is the rate that all pixels together count if the optics pass
        everything. The optics' own loss and the detector's flat are not in it. The
        whole curves of filter and detector are in it, and not only their values at the
        nodes.

        Args:
            telescope: The telescope that feeds this instrument.
            detector: The detector that this instrument names.

        Returns:
            Electrons per photon/m^2 at each node of the rule, shape (Q,).
        """
        kept = self.cosmic_ray_survival
        if isinstance(self.gain, ZeroPoint):
            if telescope.diameter_m is not None:
                kept = kept * (telescope.diameter_m / self.optics.diameter_m) ** 2
            return kept * self.gain.electrons_per_photon_m2(self.rule, self.optics)
        measured = self.passband(detector).response
        return kept * self.collecting_area_m2(telescope) * measured

    def passband(self, detector: AbstractDetector) -> Passband:
        """Return what filter and detector make of light against wavelength.

        A sky is read with it, ``sources(scene, ready.passband, start_s, stop_s)``, so
        that every spectrum is multiplied by the whole curve before it comes to the
        nodes. Its unit does not matter there. It is a view: make it anew where it is
        needed, and a fit that moves the filter moves it too.

        Args:
            detector: The detector that this instrument names.
        """
        if isinstance(self.gain, ZeroPoint):
            curve = self.gain.relative_response
            return Passband(self.rule, curve, curve.wavelength_nm.nm)
        knots, degree = np.asarray(detector.spectral_breaks_nm()), 1
        if knots.size:
            counted, degree = Transmission(knots, detector.quantum_yield(knots)), 2
        else:
            counted = detector.quantum_yield(jnp.asarray(self.rule.band.center_nm))
        breaks = np.union1d(self.gain.wavelength_nm.nm, knots)
        return Passband(self.rule, _Counted(self.gain, counted), breaks, degree)

    def collecting_area_m2(self, telescope: Telescope) -> Array:
        """Return the open area in m^2 that collects light for this instrument.

        Args:
            telescope: The telescope that feeds this instrument. Without a
                ``diameter_m`` its ``area_m2`` is the answer.

        Returns:
            With a ``diameter_m``, the open share of the optics times the disk of that
            diameter, or ``area_m2`` of the mirror as drawn times the square of the
            diameter over the drawn one, for optics that do not say their share.
        """
        diameter = telescope.diameter_m
        if diameter is None:
            return telescope.area_m2
        share = self.optics.open_share
        if share is None:
            return telescope.area_m2 * (diameter / self.optics.diameter_m) ** 2
        return share * math.pi / 4 * diameter**2


def _require_covered(band, gain: Transmission) -> None:
    """Refuse a band that cuts off part of a filter.

    A curve that ends at zero on both sides says where the filter is. One that does not,
    such as that of a mirror, holds wherever it is read.
    """
    if not is_concrete(gain):
        return
    nm, passed = (np.asarray(x) for x in (gain.wavelength_nm, gain.transmission))
    if passed[0] != 0 or passed[-1] != 0:
        return
    fine = np.union1d(nm, [band.low_nm, band.high_nm])
    value = np.interp(fine, nm, passed)
    middle = (fine[1:] + fine[:-1]) / 2
    area = np.diff(fine) * (value[1:] + value[:-1]) / 2
    outside = area[(middle < band.low_nm) | (middle > band.high_nm)].sum()
    if outside > _OUTSIDE_BAND * area.sum():
        raise ValueError(
            f"the rule covers {band.low_nm:g} to {band.high_nm:g} nm, and "
            f"{outside / area.sum():.0%} of the filter in gain is outside it"
        )


def _reach(instrument, detector):
    """Give the rule of an instrument the nodes that the pixels of a detector need."""
    if not isinstance(instrument, Instrument) or detector is None:
        return instrument
    optics, rule = instrument.optics, instrument.rule
    if not isinstance(rule, BandRule) or not rule.open:
        return instrument
    lod_arcsec = None
    if instrument.camera is None and optics.varies_with_wavelength:
        lod_arcsec = optics.lod_arcsec(rule.band.center_nm)
    if lod_arcsec is None:
        return instrument
    shift = 0.0, 0.0
    if instrument.pose is not None:
        shift = instrument.pose.shift_arcsec
    with jax.ensure_compile_time_eval():
        x, y = detector.cells().coordinates()
        far = jnp.max(jnp.hypot(x - shift[0], y - shift[1]))
    # Inside a program that moves the pixels, the far ones are marked and no more.
    if not is_concrete(far):
        return instrument
    return replace(instrument, rule=rule.reaching(float(far) / lod_arcsec))


def _follow(instrument, detector):
    """Place the nodes of an instrument where its filter and detector pass light."""
    if not isinstance(instrument, Instrument) or detector is None:
        return instrument
    rule = instrument.rule
    # A spectrograph needs nodes that are close everywhere.
    if instrument.camera is not None or not isinstance(rule, BandRule):
        return instrument
    if rule.pieces is None or not isinstance(detector, AbstractDetector):
        return instrument
    with jax.ensure_compile_time_eval():
        passband = instrument.passband(detector)
        passed = passband.curve(jnp.asarray(passband.breaks_nm.values))
    # Inside a program that moves the curve, the nodes stay where they are.
    if not is_concrete(passed):
        return instrument
    return replace(instrument, rule=rule.following(passband.breaks_nm.values, passed))


def _require_bare(name, instrument, detector) -> None:
    """Refuse bare nodes that a curve is too rough for, because nothing shows it."""
    rule = instrument.rule
    if rule.pieces is not None:
        return
    with jax.ensure_compile_time_eval():
        given = instrument.passband(detector)
        whole = replace(given, rule=BandRule.from_band(rule.band))
        light, true = (x.weights_nm @ x.response for x in (given, whole))
    if not is_concrete((light, true)):
        return
    light, true = float(light), float(true)
    if abs(light - true) > _BARE_ERROR * true:
        raise ValueError(
            f"the bare nodes of {name!r} count {light / true - 1:+.2%} of the light of "
            "a star without color, because they read filter and detector at "
            f"{rule.nodes_nm.size} wavelengths: take the rule from BandRule.from_band"
        )


def _require_band(name, instrument) -> None:
    """Refuse a rule with nodes for which the optics have no image."""
    held, asked = getattr(instrument.optics, "band", None), instrument.rule.band
    if not isinstance(held, Band):
        return
    if np.all(within_band(instrument.rule.nodes_nm, held.low_nm, held.high_nm)):
        return
    raise ValueError(
        f"the optics of {name!r} hold {held.low_nm:g} to {held.high_nm:g} nm, and its "
        f"rule asks for {asked.low_nm:g} to {asked.high_nm:g} nm, so a wavelength lies "
        "outside the optic's band. Take a rule inside that band, or optics for the "
        f"other one: for a table TableOptics(package, band=Band({asked.low_nm:g}, "
        f"{asked.high_nm:g})), which says what that assumes"
    )


def _require_samples(name, instrument, detector) -> None:
    """Refuse pixels too wide for the image, with the samples that would do."""
    if instrument.camera is not None:
        return
    cells = detector.cells()
    if holds_tracer(cells.basis):
        return
    try:
        cutoff = instrument.optics.lattice(cells).cutoff
    except (NotImplementedError, ValueError):
        # Published numbers make no image, and a coarse table speaks for itself.
        return
    apart = float(np.hypot(*np.asarray(cells.basis)).max())
    if apart * cutoff < 0.5:
        return
    taken = getattr(detector, "oversample", 1)
    needed = math.floor(2 * apart * taken * cutoff) + 1
    unit = "" if needed < _MANY_SAMPLES else ". A pixel scale is in arcsec, not in mas"
    raise ValueError(
        f"the detector of {name!r} samples the image every "
        f"{arcsec_to_mas(apart):.4g} mas, and lambda/D is "
        f"{arcsec_to_mas(1 / cutoff):.4g} mas at the shortest wavelength: the samples "
        "have to be closer than half of that. Its pixels may stay as they are. Take "
        f"{needed} samples along each side of a pixel: "
        f"{type(detector).__name__}(hardware, oversample={needed}){unit}"
    )


def _require_area(name, telescope, instrument) -> None:
    """Refuse an area of the telescope that is not that of the pupil of the optics."""
    area_m2, optics = telescope.area_m2, instrument.optics
    if area_m2 is None or isinstance(instrument.gain, ZeroPoint):
        return
    if not is_concrete(area_m2):
        return
    area, open_m2, drawn_m = float(area_m2), optics.open_area_m2(), optics.diameter_m
    if open_m2 is not None:
        low, high = (1 - _AREA_ROOM) * open_m2, (1 + _AREA_ROOM) * open_m2
        pupil = f"is open over {open_m2:.3g} m2"
    elif drawn_m is not None:
        disk_m2 = np.pi / 4 * drawn_m**2
        low, high = _LEAST_OPEN * disk_m2, _MOST_OPEN * disk_m2
        pupil = f"is {drawn_m:g} m wide, a disk of {disk_m2:.3g} m2"
    else:
        return
    if not low <= area <= high:
        raise ValueError(
            f"the telescope has an area of {area:g} m2, and the entrance pupil of the "
            f"optics of {name!r} {pupil}. Give the diameter of a mirror as "
            "Telescope(diameter_m=...)"
        )


def _require_sizes(telescope, instruments) -> None:
    """Refuse optics, and an area, that do not fit the way the mirror's size is said."""
    drawn = {name: part.optics.diameter_m for name, part in instruments.items()}
    if telescope.diameter_m is None:
        known = [size for size in drawn.values() if size is not None]
        if known and max(known) > (1 + _SIZE_ROOM) * min(known):
            raise ValueError(
                f"the optics are drawn for mirrors of different sizes, {drawn} m, and "
                "there is one mirror: say its size in Telescope.diameter_m, and each "
                "drawing is magnified to it"
            )
        return
    silent = [name for name, size in drawn.items() if size is None]
    if silent:
        raise ValueError(
            f"the optics of {silent} do not say what diameter they are drawn for, so "
            "Telescope.diameter_m cannot magnify them"
        )
    need = [
        name
        for name, part in instruments.items()
        if not isinstance(part.gain, ZeroPoint) and part.optics.open_share is None
    ]
    if telescope.area_m2 is None:
        if need:
            raise ValueError(
                f"the optics of {need} do not say their open share: give area_m2 too, "
                "the open area of the mirror as they are drawn"
            )
    elif not need:
        raise ValueError(
            "area_m2 stands beside diameter_m, which makes the area: leave area_m2 out"
        )
    elif len({drawn[name] for name in need}) > 1:
        raise ValueError(
            f"area_m2 is that of the mirror as drawn, and the optics of {need} are "
            "drawn for different sizes"
        )


def _require_pupils(telescope, instruments) -> None:
    """Refuse errors of the mirror that optics cannot draw, or of a smaller mirror."""
    errors = telescope.wavefront_error
    if errors is None:
        return
    for name, part in instruments.items():
        if type(part.optics).with_errors is AbstractOptics.with_errors:
            raise ValueError(
                f"Telescope.wavefront_error holds errors of the mirror, and the optics "
                f"of the instrument {name!r} ({type(part.optics).__name__}) have no "
                "pupil to put them on. Take optics that propagate the field, or give "
                "their errors as modes with names, in Telescope.drift"
            )
        width = telescope.diameter_m
        width = part.optics.diameter_m if width is None else width
        if width is None or not is_concrete(width):
            continue
        if float(width) > (1 + _SIZE_ROOM) * errors.diameter_m:
            raise ValueError(
                f"the errors in Telescope.wavefront_error are laid for a mirror of "
                f"{errors.diameter_m:g} m, and the instrument {name!r} has one of "
                f"{float(width):g} m: make them with diameter_m={float(width):g}"
            )
        _require_samples_of(errors, name, part.optics, float(width))


def _require_samples_of(errors, name, optics, width_m) -> None:
    """Refuse waves that a pupil draws as others, since it has too few samples."""
    with jax.ensure_compile_time_eval():
        axes_m = [np.asarray(axis) for axis in optics.pupil_axes_m()]
        sizes = errors.deviations
    if not is_concrete(sizes):
        return
    drawn = np.max(np.asarray(sizes), axis=0) > 0
    size = width_m / float(optics.diameter_m)
    for axis, waves in zip(axes_m, errors.cycles_per_m.T, strict=True):
        step_m, most = size * np.ptp(axis) / (len(axis) - 1), np.max(abs(waves[drawn]))
        if most * step_m >= 0.5:
            need = int(2 * most * width_m) + 1
            raise ValueError(
                f"the errors in Telescope.wavefront_error have ripples of "
                f"{most * width_m:g} waves over the mirror, and the pupil of the "
                f"instrument {name!r} has {width_m / step_m:.0f} samples over it, "
                f"which show less than {width_m / step_m / 2:g} and take any other for "
                f"one of these. Draw the pupil with {need} samples or more, or make "
                "the errors with fewer waves"
            )


class _Slot:
    """Stands for one array of an observatory while a setting picks what it changes."""

    def __init__(self, index: int):
        self.index = index


class Observatory(eqx.Module):
    """A telescope, its detectors, its instruments, and what differs between exposures.

    What differs is a named **setting**: an observatory in which only the changed values
    are filled in, and every other array is None. Exposures that name one setting share
    its values, so a fit that moves such a value moves it for all of them. Add one with
    :meth:`with_setting`, and read an exposure's hardware with :meth:`configured`.

    A setting changes values. It cannot add, remove or resize a part: that makes another
    instrument. How an optic computes its light, its ``options``, may change afterwards.
    Where the telescope points is not a setting, it is on the exposure.

    Attributes:
        telescope: What all instruments share.
        detectors: The detectors by name. Each one exists once, whatever the number of
            instruments that use it.
        instruments: The instruments by name.
        settings: The settings by name.
    """

    telescope: Telescope
    detectors: dict[str, AbstractDetector] = eqx.field(converter=dict)
    instruments: dict[str, Instrument] = eqx.field(converter=dict)
    settings: dict[str, "Observatory"] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )

    def __post_init__(self):
        """Choose where images are drawn, and how many where a rule leaves it open."""
        detectors = _by_name(self.detectors)
        self.instruments = {
            name: _follow(_reach(part, detector), detector)
            for name, part in _by_name(self.instruments).items()
            for detector in [detectors.get(getattr(part, "detector", None))]
        }

    def __check_init__(self):
        """Refuse parts of another kind, and names or settings that lead nowhere."""
        _require_type("telescope", self.telescope, Telescope)
        for name, detector in self.detectors.items():
            if isinstance(detector, DetectorHardware):
                raise TypeError(
                    f"detectors[{name!r}] is the data sheet of a chip. Put it into its "
                    "reader, chargedup.integration.IntegratingDetector(hardware)"
                )
            _require_type(f"detectors[{name!r}]", detector, AbstractDetector)
        for name, instrument in self.instruments.items():
            _require_type(f"instruments[{name!r}]", instrument, Instrument)
            if instrument.detector not in self.detectors:
                raise ValueError(
                    f"the instrument {name!r} names the detector "
                    f"{instrument.detector!r}, and there are only "
                    f"{list(self.detectors)}"
                )
            detector = self.detectors[instrument.detector]
            _require_band(name, instrument)
            _require_samples(name, instrument, detector)
            _require_bare(name, instrument, detector)
            missing = set(instrument.unknown or ()) - set(self.telescope.unknown)
            if missing:
                raise ValueError(
                    f"the instrument {name!r} names the errors {sorted(missing)}, and "
                    f"the telescope has {list(self.telescope.unknown)}"
                )
            if instrument.camera is not None and is_concrete(instrument.camera):
                # A window may cut spectra. It is the array that has to hold them.
                with jax.ensure_compile_time_eval():
                    instrument.camera.check_detector(detector.array_grid)
        _require_sizes(self.telescope, self.instruments)
        _require_pupils(self.telescope, self.instruments)
        for name, instrument in self.instruments.items():
            _require_area(name, self.telescope, instrument)
        for name, changed in self.settings.items():
            self._check_setting(name, changed)

    def _parts(self):
        """Return everything but the settings."""
        return self.telescope, self.detectors, self.instruments

    def _check_setting(self, name, changed) -> None:
        """Refuse a setting written for hardware that is no longer here."""
        instruments = {
            name: _computed_as(part, changed.instruments.get(name))
            for name, part in self.instruments.items()
        }
        parts = self.telescope, self.detectors, instruments
        olds, structure = jax.tree.flatten(parts, is_leaf=is_none)
        news, other = jax.tree.flatten(changed._parts(), is_leaf=is_none)
        fits = structure == other and all(
            new is None
            or (old is not None and (old.shape, old.dtype) == (new.shape, new.dtype))
            for old, new in zip(olds, news, strict=True)
        )
        if not fits:
            raise ValueError(
                f"the setting {name!r} was written for other hardware; add it again "
                "after replacing a part"
            )

    def with_setting(
        self, name: str, where: Callable[["Observatory"], Any], value: Any
    ) -> "Observatory":
        """Return this observatory with one more setting.

        The arguments follow ``equinox.tree_at``::

            observatory.with_setting(
                "wheel at 3",
                lambda o: o.instruments["F335M"].pose.shift_arcsec,
                [0.004, -0.002],
            )

        The value may equal the present one, for a fit that starts there. The parts that
        it changes pass their own checks with it, here and not again: a fit has to keep
        its trials physical by itself.

        Args:
            name: Name by which exposures ask for it.
            where: Picks an array of this observatory, or a tuple of arrays.
            value: The value in this setting, or a tuple of values. It must broadcast
                to the shape of the array it replaces.

        Returns:
            The new observatory. The baseline is unchanged.

        Raises:
            ValueError: If the setting picks no array or one twice, or if a value has
                another shape or is refused by the part that holds it.
        """
        what = f"the setting {name!r}"
        if name in self.settings:
            raise ValueError(f"there is already a setting {name!r}")
        bare = Observatory(*self._parts())
        pairs, structure = jax.tree.flatten_with_path(bare, is_leaf=is_none)
        slots = [None if old is None else _Slot(i) for i, (_, old) in enumerate(pairs)]
        picked = where(jax.tree.unflatten(structure, slots))
        values = value if isinstance(picked, tuple) else (value,)
        picked = picked if isinstance(picked, tuple) else (picked,)
        if not picked:
            raise ValueError(f"{what} picks nothing")
        if not isinstance(values, tuple) or len(values) != len(picked):
            raise ValueError(f"{what} needs a tuple of {len(picked)} values")
        news, fields = [None] * len(pairs), {}
        for slot, new in zip(picked, values, strict=True):
            if not isinstance(slot, _Slot):
                raise ValueError(
                    f"{what} must pick arrays, got {type(slot).__name__}. A part, a "
                    "static property or a missing value cannot be set: other hardware "
                    "is another instrument"
                )
            path, old = pairs[slot.index]
            field = jax.tree_util.keystr(path)[1:]
            if news[slot.index] is not None:
                raise ValueError(f"{what} picks {field} twice")
            news[slot.index] = _fit(f"{what}, {field}", old, new)
            fields[field] = path
        changed = jax.tree.unflatten(structure, news)
        filled = eqx.combine(changed, bare)
        for field, path in fields.items():
            try:
                _check_owners(filled, path)
            except (TypeError, ValueError) as error:
                raise type(error)(f"{what}, {field}: {error}") from error
        return Observatory(*self._parts(), settings={**self.settings, name: changed})

    def configured(self, exposure) -> tuple[Telescope, AbstractDetector, Instrument]:
        """Return the hardware of an exposure, with its settings applied.

        It reads names and the structure of the observatory, so it works in compiled
        code. Derivatives reach the setting's value, and not the one it replaces.

        Args:
            exposure: An :class:`~coronagraphoto.exposure.Exposure`.

        Returns:
            The telescope, the detector and the instrument.

        Raises:
            ValueError: If the exposure names an unknown instrument or setting, if two
                of its settings fill one value, if a setting changes nothing that this
                exposure reads, or if it was written for other hardware.
        """
        what = f"the exposure {exposure.identity!r}"
        name = exposure.instrument
        if name not in self.instruments:
            raise ValueError(
                f"{what} names the instrument {name!r}, and there are only "
                f"{list(self.instruments)}"
            )
        leaves, structure, fields = self._read(name)
        filled_by = {}
        for setting in exposure.settings:
            if setting not in self.settings:
                raise ValueError(
                    f"{what} names the setting {setting!r}, and there are only "
                    f"{list(self.settings)}"
                )
            # A part that was replaced in place has passed no constructor.
            self._check_setting(setting, self.settings[setting])
            for i, new in enumerate(self.settings[setting]._read(name)[0]):
                if new is None:
                    continue
                if i in filled_by:
                    raise ValueError(
                        f"{what} names the settings {filled_by[i]!r} and {setting!r}, "
                        f"which both set {fields[i]}"
                    )
                filled_by[i] = setting
                leaves[i] = new
            if setting not in filled_by.values():
                raise ValueError(
                    f"{what} names the setting {setting!r}, which changes nothing on "
                    f"the telescope, the detector {self.instruments[name].detector!r} "
                    f"or the instrument {name!r}"
                )
        return jax.tree.unflatten(structure, leaves)

    def _read(self, instrument: str):
        """Return what an exposure with one instrument reads: leaves, structure, names.

        The leaves include None where a value is absent.
        """
        part = self.instruments[instrument]
        parts = (self.telescope, self.detectors[part.detector], part)
        pairs, structure = jax.tree.flatten_with_path(parts, is_leaf=is_none)
        owners = (
            "telescope",
            f"detectors[{part.detector!r}]",
            f"instruments[{instrument!r}]",
        )
        fields = [
            owners[path[0].idx] + jax.tree_util.keystr(path[1:]) for path, _ in pairs
        ]
        return [leaf for _, leaf in pairs], structure, fields

    def __str__(self) -> str:
        """Describe the parts in one line each."""
        drift, area = self.telescope.drift, self.telescope.area_m2
        diameter = self.telescope.diameter_m
        if diameter is not None:
            size = is_concrete(diameter)
            area = f"{float(diameter):g} m wide" if size else "traced diameter"
        else:
            area = f"{float(area):g} m2" if is_concrete(area) else "traced area"
        moves = f"drift in {', '.join(drift.names)}" if drift else "no drift"
        if (history := self.telescope.history) is not None:
            moves += f", a known history of {len(history.names)} modes"
        if (answer := self.telescope.attitude_response) is not None:
            moves += f", an answer to the roll in {', '.join(answer.names)}"
        if (errors := self.telescope.wavefront_error) is not None:
            moves += f", errors of the mirror in {errors.ripples.size} ripples"
        lines = [f"telescope: {area}, {moves}{_warm(self.telescope)}"]
        for name, detector in self.detectors.items():
            ny, nx = detector.grid.shape
            lines.append(f"detector {name!r}: {nx} x {ny} pixels")
        for name, part in self.instruments.items():
            band = part.rule.band
            optics = type(part.optics).__name__
            if part.camera is not None:
                optics += f" through {type(part.camera).__name__}"
            lines.append(
                f"instrument {name!r}: {band.low_nm:g} to {band.high_nm:g} nm on "
                f"{part.detector!r}, images from {optics}, "
                f"gain from {type(part.gain).__name__}{_warm(part)}"
            )
        for name, changed in self.settings.items():
            fields = [
                jax.tree_util.keystr(path)[1:]
                for path, _ in jax.tree.leaves_with_path(changed)
            ]
            lines.append(f"setting {name!r}: {', '.join(fields)}")
        return "\n".join(lines)


def _warm(part) -> str:
    """Name what is warm on a telescope or an instrument, for a description."""
    names = ", ".join(part.warm_surfaces)
    return f", warm {names}" if names else ""


def _computed_as(mine, its):
    """Return a part with the options of another one's optic, also of one inside it."""
    if type(mine) is not type(its):
        return mine
    options = {
        name: getattr(its, name)
        for name in getattr(mine, "options", ())
        if getattr(mine, name) != getattr(its, name)
    }
    mine = replace(mine, **options) if options else mine
    for name in (field.name for field in fields(mine)):
        inside = getattr(mine, name)
        if isinstance(inside, AbstractOptics):
            same = _computed_as(inside, getattr(its, name))
            if same is not inside:
                mine = eqx.tree_at(lambda p, n=name: getattr(p, n), mine, same)
    return mine


def _check_owners(parts, path) -> None:
    """Run the constructor checks of every module that holds a changed leaf.

    Replacing a leaf does not construct anything, so nothing else runs them. The
    innermost owner comes first, because its message is the closest to the value. The
    observatory comes last: it compares a spectrograph with the detector behind it.
    """
    owners, node = [parts], parts
    for key in path:
        if isinstance(key, jax.tree_util.GetAttrKey):
            node = getattr(node, key.name)
        else:
            node = node[key.idx if hasattr(key, "idx") else key.key]
        if isinstance(node, eqx.Module):
            owners.append(node)
    for owner in reversed(owners):
        if is_concrete(owner):
            for kind in type(owner).__mro__:
                if "__check_init__" in vars(kind):
                    vars(kind)["__check_init__"](owner)


def _fit(what, old, value) -> Array:
    """Return a value of a setting in the kind and shape of the array it replaces."""
    convert = as_leaf
    if is_param(old):
        convert = as_complex_leaf if old.dtype.kind == "c" else as_float_leaf
    new = convert(value)
    if new.dtype.kind != old.dtype.kind:
        raise TypeError(f"{what}: got {new.dtype} values for an array of {old.dtype}")
    try:
        return jnp.broadcast_to(new, old.shape).astype(old.dtype)
    except ValueError as error:
        raise ValueError(
            f"{what}: got a value of shape {new.shape} for an array of shape "
            f"{old.shape}"
        ) from error
