"""What was commanded and what was recorded: ``Exposure`` and ``Frame``.

An :class:`Exposure` is a page of a log book: names, a start, a pointing, a frame plan.
:func:`check_exposures` compares the pages with the sky and the observatory, and
:func:`prepare` turns one into numbers, without names, for a compiled function.

Times are those of a clock at the observatory. They are not corrected for the light's
way to the barycenter of the solar system, which takes up to about 8.6 minutes.
"""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import KW_ONLY, replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup.integration import AbstractDetector
from hwoutils.constants import MJD_ZERO_JD, d2s
from hwoutils.epoch import Epoch, as_time, read_date, seconds_between
from hwoutils.leaves import (
    as_float_leaf,
    as_leaf,
    is_concrete,
    optional,
    refuse_if,
    require_range,
)
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import as_status, nonfinite_status
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan, Pointing
from optixstuff.light import Passband, Wavefront
from optixstuff.optics import AbstractOptics
from priorities import Gaussian, GridNoise, Process

from coronagraphoto.observatory import (
    Instrument,
    Observatory,
    Telescope,
    _require_type,
)

__all__ = [
    "Exposure",
    "Frame",
    "PreparedExposure",
    "check_exposures",
    "for_each",
    "prepare",
    "prepare_all",
    "require_prepared",
]


class _KnownNoise(eqx.Module):
    """A noise that is known, as a function of the light that it does not follow."""

    law: GridNoise

    def __call__(self, detector, charge_e, plan) -> GridNoise:
        """Return the same noise for any light."""
        return self.law


def _as_noise(noise):
    """Let a noise that is known stand for the function that returns it."""
    if not isinstance(noise, GridNoise):
        return noise
    shape = noise.after.shape
    if len(shape) != 3 or shape[0] != 1 or noise.before.shape[:1] != (1,):
        raise ValueError(
            "the noise of an exposure is that of a set of one, with variances of shape "
            f"(1, ny, nx), got {noise.before.shape} and {shape}"
        )
    return _KnownNoise(noise)


def _as_names(names) -> tuple[str, ...]:
    """Return the names, and refuse one text, whose letters would each be a name."""
    if isinstance(names, str):
        raise TypeError(f"settings is a list of names: [{names!r}], not {names!r}")
    return tuple(names)


class Exposure(eqx.Module):
    """One coadd on one target with one instrument, as it was commanded.

    How long it takes follows from ``plan`` and the read time of the detector. All
    fields but the first are given by name.

    Attributes:
        identity: Name of this exposure.
        target: Name of the target in the sky.
        instrument: Name of the instrument.
        start: Start of the first frame as a date that states its scale: a string that
            ends in Z, or what ``hwoutils.epoch.read_date`` returns. None if ``start_s``
            is given.
        start_s: Start in seconds from the epoch of the target's scene, or None.
        start_rounded_to_s: Step to which the start was rounded when it was written
            down, such as 0.001 for a file header with milliseconds. The exposure has
            to be longer than that.
        pointing: Roll, at the start and the stop if it changes, and where the
            telescope puts the target relative to the mask. It moves the star on the
            mask. An instrument's pose moves the image only.
        plan: Frames taken, one after the other. A ramp is one frame. What changes
            meanwhile, such as the wavefront, the roll or the place of a planet, enters
            as its mean from the start of the first frame to the end of the last, so the
            reads between them count as much as the light, though nothing is collected
            then.
        settings: Names of the settings of the observatory that hold.
        command: Known wavefront that a mirror adds during this exposure, by mode, or
            None. It is the whole of it: it does not add to that of earlier exposures.
            It adds to the optics' own wavefront and to a drift, mode by mode.
        slew_kick_nm: What a slew just before this exposure did to the drifting states
            (``Process.states``: the modes, the leads of their drives, or both), as a
            belief, or None without a slew. Exposures that start together, on
            different detectors, share one kick, which acts at the first of their
            starts. Give it to any of them, or to each the same. No slew happens while
            a detector exposes. Starts that agree within their rounding are together.
        noise: How this exposure was read, where that differs from its detector, or
            None. Give a ``priorities.GridNoise`` of one exposure where the noise is
            known, such as the errors that came with a reduced frame. They then hold
            for any light in the model, and ``noise.law`` returns them. Otherwise give a
            function ``(detector, charge_e, plan)`` that returns one, an
            ``equinox.Module`` if it holds arrays. It takes the place of
            ``detector.noise`` in a law; the camera does not call it.
    """

    identity: str = eqx.field(static=True)
    _: KW_ONLY
    target: str = eqx.field(static=True)
    instrument: str = eqx.field(static=True)
    start: Epoch | None = eqx.field(
        default=None, static=True, converter=optional(read_date)
    )
    start_s: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    start_rounded_to_s: float = eqx.field(default=0.0, static=True, converter=float)
    pointing: Pointing
    plan: FramePlan
    settings: tuple[str, ...] = eqx.field(default=(), static=True, converter=_as_names)
    command: Wavefront | None = None
    slew_kick_nm: Gaussian | None = None
    noise: Callable | None = eqx.field(default=None, converter=optional(_as_noise))

    def __check_init__(self):
        """Refuse an exposure that does not say when, where or how long."""
        what = f"the exposure {self.identity!r}"
        for name in ("identity", "target", "instrument"):
            _require_type(f"{name} of {what}", getattr(self, name), str)
        _require_type(f"pointing of {what}", self.pointing, Pointing)
        _require_type(f"plan of {what}", self.plan, FramePlan)
        if (self.start is None) == (self.start_s is None):
            raise ValueError(f"{what} needs either a start or start_s")
        if self.start_s is not None:
            if self.start_s.shape != ():
                raise ValueError(f"start_s of {what} must be one number")
            require_range(f"start_s of {what}", self.start_s)
            require_float64(what, self.start_s)
        require_range(f"start_rounded_to_s of {what}", self.start_rounded_to_s, 0.0)
        for roll in (self.pointing.roll_deg, self.pointing.roll_stop_deg):
            if roll is not None and roll.shape != ():
                raise ValueError(f"a roll of {what} must be one number")
        for value in jax.tree.leaves(self.pointing):
            require_range(f"pointing of {what}", value)
        if is_concrete(self.plan) and not np.all(np.asarray(self.plan.n_frames) > 0):
            raise ValueError(f"{what} takes no frames")
        if self.command is not None and self.command.spread_nm is not None:
            raise ValueError(f"the command of {what} is known, so it has no spread")

    def __iter__(self):
        """Refuse one exposure where a list of them is wanted."""
        raise TypeError(
            f"the exposure {self.identity!r} stands where a list of exposures is "
            "wanted: put it into brackets, [exposure]"
        )

    def __str__(self) -> str:
        """Describe the exposure in one line."""
        if not is_concrete(self):
            return repr(self)
        if self.start is None:
            start = f"from {float(self.start_s):.0f} s"
        else:
            start = f"from {as_time(self.start).isot} {self.start.scale.upper()}"
        frames, offset = self.plan, self.pointing.offset_mas
        roll = f"roll {float(self.pointing.roll_deg):g}"
        if self.pointing.roll_stop_deg is not None:
            roll += f" to {float(self.pointing.roll_stop_deg):g}"
        parts = [
            f"{self.identity!r}: {self.target!r} with {self.instrument!r}",
            start,
            f"{float(frames.n_frames):g} frames of {float(frames.frame_time_s):g} s",
            f"{roll} deg",
        ]
        if offset is not None and np.any(offset):
            parts.append(f"star at ({float(offset[0]):g}, {float(offset[1]):g}) mas")
        if self.settings:
            parts.append(", ".join(map(repr, self.settings)))
        if self.command is not None:
            parts.append("mirror adds " + ", ".join(self.command.names))
        if self.slew_kick_nm is not None:
            parts.append("slew kicks " + ", ".join(self.slew_kick_nm.names))
        return ", ".join(parts)


class PreparedExposure(eqx.Module):
    """One exposure as numbers, with everything it named and none of the names.

    This is what a compiled function takes. Prepared exposures with parts of the same
    kind and shape share one program, whatever they were called.

    Attributes:
        scene: Scene of the target.
        telescope: The telescope, with the settings of the exposure.
        detector: The detector, with the settings of the exposure.
        instrument: The instrument, with the settings of the exposure. It has lost the
            name of its detector, which is the one above.
        start_s: Start of the first frame, in seconds from ``scene.epoch``.
        stop_s: End of the light of the last frame.
        pointing: Roll, and where the star lands behind the mask: what was commanded
            plus the telescope's errors of both.
        plan: Frames taken.
        command: Known wavefront that a mirror adds, or None.
        slew_kick_nm: What a slew did to the drifting modes, or None.
        noise: How the exposure was read, or None for ``detector.noise``.
        powers: For an answer to the roll that lags, the powers of the roll that the
            wavefront has followed to when the exposure starts. None otherwise.
    """

    scene: Any
    telescope: Telescope
    detector: AbstractDetector
    instrument: Instrument
    start_s: Array
    stop_s: Array
    pointing: Pointing
    plan: FramePlan
    command: Wavefront | None
    slew_kick_nm: Gaussian | None
    noise: Callable | None
    powers: Array | None = None

    @property
    def magnification(self) -> Array | None:
        """The telescope's diameter over the one that the optics are drawn for.

        None without ``Telescope.diameter_m``.
        """
        diameter = self.telescope.diameter_m
        if diameter is None:
            return None
        return diameter / self.instrument.optics.diameter_m

    @property
    def optics(self) -> AbstractOptics:
        """The optics of the instrument with the errors of the telescope's mirror.

        All light of an exposure goes through these. ``instrument.optics`` is the
        design, which says how wide the mirror is drawn and which points hold a sky.
        """
        errors, design = self.telescope.wavefront_error, self.instrument.optics
        if errors is None:
            return design
        return design.with_errors(*errors.on(self.pupil_axes_m()))

    @property
    def passband(self) -> Passband:
        """What filter and detector make of light, with which a sky is read."""
        return self.instrument.passband(self.detector)

    def magnified(self, angle):
        """Return angles on the sky as they are in the drawing of the optics.

        Places on the detector, and all angles that the optics and pixels take, are in
        the drawing. Places that a person gives or gets are angles on the sky.

        Args:
            angle: Angles on the sky, or paths, in any unit of angle.

        Returns:
            ``angle`` times :attr:`magnification`, or ``angle`` itself without one.
        """
        size = self.magnification
        return angle if size is None else size * angle

    def pupil_axes_m(self) -> tuple[Array, Array]:
        """Return the places in meters of the columns and rows of the entrance pupil."""
        # Known places stay numbers in a compiled function: they say how many ripples
        # an error has.
        with jax.ensure_compile_time_eval():
            return tuple(map(self.magnified, self.instrument.optics.pupil_axes_m()))

    def background_track(self, *, pm_mas_per_yr=(0.0, 0.0), parallax_mas=0.0) -> Array:
        """Return how far a source behind the target has moved, in this exposure.

        It is ``Scene.background_track`` with the date and the telescope of this
        exposure, so neither can contradict its frame. A star behind the target is seen
        at one trial place plus this, whatever the exposure. With the maps of some
        single-exposure visits, key places and fluxes by the tuple of exposure
        identities of each visit::

            places = {
                (name,): trial_place + ready.background_track()
                for name, ready in prepared.items()
            }
            log_ratio_of_visits(maps, places, fluxes)

        Args:
            pm_mas_per_yr: The source's own proper motion (east, north), shape (..., 2).
            parallax_mas: Its own parallax, shape (...).

        Returns:
            East and north in arcsec, shape (..., 2), in the middle of the exposure.

        Raises:
            ValueError: If the telescope does not say where it is, or not for this
                date, or if the scene has no date.
        """
        observer, window_s = self.telescope.observer, (self.start_s, self.stop_s)
        _require_place(self.scene, observer, "the track of a star behind it", window_s)
        track = self.scene.background_track(
            sum(window_s) / 2 / d2s,
            observer,
            pm_mas_per_yr=pm_mas_per_yr,
            parallax_mas=parallax_mas,
        )
        return track[..., 0, :]

    def known_wavefront(self) -> Wavefront | None:
        """Return what is known to be added to the optics in this exposure.

        It is the command of the mirror and the history of the telescope over the
        exposure, with the scatter of the history inside it. None without either.
        """
        history = self.telescope.history
        if history is None:
            return self.command
        past = history.over(self.start_s, self.stop_s)
        return past if self.command is None else past + self.command

    def predicted_wavefront(self) -> Wavefront | None:
        """Return what the drift of the telescope is expected to add in this exposure.

        It is the mean and the scatter over the exposure of a drift that nothing is
        known about, after the kick of the slew if there was one. Without a kick they
        are those of the drift at any instant, whatever the length. The answer of the
        telescope to its roll is in it. None for a telescope without either.
        """
        drift = self.telescope.process
        if drift is None or not drift.names:
            return None
        belief = drift.stationary()
        if self.slew_kick_nm is None:
            now = belief.select(drift.names)
            return self.modes(Wavefront(now.names, now.mean, now.root))
        belief = drift.kick(belief, self.slew_kick_nm)
        length_s = self.stop_s - self.start_s
        ahead = drift.advance(belief, 0.0, length_s, "window")
        here = ahead.select([f"window:{name}" for name in drift.names])
        here = Gaussian(drift.names, here.mean, here.root)
        return self.modes(_over_window(drift, here, belief, length_s))

    def modes(self, wavefront: Wavefront) -> Wavefront:
        """Return the modes of the optics for the modes of ``Telescope.process``.

        They are the same but for a telescope that answers to its roll. There the
        wavefront has to hold the states of ``Telescope.attitude_response`` too, and the
        roll of this exposure says what the optics see of them.
        """
        answer = self.telescope.attitude_response
        if answer is None:
            return wavefront
        length_s = self.stop_s - self.start_s
        return answer.modes(wavefront, self.pointing, length_s, self.powers)

    def powers_at(self, fraction) -> Array | None:
        """Return ``powers`` at an instant, as a share of the time to the stop."""
        if self.powers is None:
            return None
        pointing, length_s = self.pointing, self.stop_s - self.start_s
        if pointing.roll_stop_deg is not None:
            now_deg = pointing.at(fraction).roll_deg
            pointing = replace(pointing, roll_stop_deg=now_deg)
        answer = self.telescope.attitude_response
        return answer.after(pointing, fraction * length_s, self.powers)


def _over_window(drift: Process, mean: Gaussian, first: Gaussian, length_s):
    """Return the wavefront of a window, as an optic takes it.

    Args:
        drift: The drift.
        mean: What is believed about the mean of each state over the window, the modes
            first, as in ``drift.states``.
        first: What is believed about the states when the window opens.
        length_s: Length of the window.

    Returns:
        The mean, and the scatter within the window together with that of its mean.
    """
    # An optic pays for each column of a root.
    seen = len(drift.names)  # the camera sees no lead of a drive
    here = mean.mean[:seen]
    root = jnp.hstack((mean.root[:seen], drift.spread(first, length_s)))
    root = Gaussian(drift.names, here, root).select(drift.names).root
    return Wavefront(drift.names, here, root)


def prepare(
    sky: Mapping[str, Any], observatory: Observatory, exposure: Exposure
) -> PreparedExposure:
    """Look up what an exposure names, and return its numbers without the names.

    A public function of named exposures calls it outside its compiled part, so that a
    new name does not compile a new program. For a list of them::

        rates = {one.identity: rate(prepare(sky, observatory, one)) for one in visits}

    It also works on traced values.

    An answer of the wavefront to the roll that lags is taken to have settled at the
    roll of this exposure. :func:`prepare_all` knows the exposures before it.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure.

    Returns:
        The exposure as numbers.

    Raises:
        ValueError: If the target is not in the sky, if its scene has no disk or no
            local zodi and does not say ``dust_free``, if the start is a date and the
            scene has none to count from, if there is something behind the target and
            the telescope does not say where it is on that date, if the exposure has a
            slew and the telescope no drift that it could kick, if it does not lie
            inside the history of the telescope, or for a reason of
            :meth:`Observatory.configured`. Where the times are traced, an exposure
            outside of the history gets marks and no number.
    """
    if not isinstance(sky, Mapping):
        raise TypeError(
            "the sky is a dictionary of scenes by the names that exposures use, as in "
            f"{{'Sun twin': scene}}, got {type(sky).__name__}"
        )
    _require_type("the exposure", exposure, Exposure)
    if exposure.target not in sky:
        raise ValueError(
            f"the exposure {exposure.identity!r} names the target "
            f"{exposure.target!r}, which is not in the sky"
        )
    scene = sky[exposure.target]
    telescope, detector, instrument = observatory.configured(exposure)
    _require_dust(scene, exposure.target)
    if exposure.slew_kick_nm is not None and telescope.drift is None:
        raise ValueError(
            f"the exposure {exposure.identity!r} follows a slew, and the telescope has "
            "no drift that a slew could kick"
        )
    start = exposure.start_s
    if start is None:
        if not _has_date(scene):
            raise ValueError(
                f"the exposure {exposure.identity!r} starts at a date, and the scene "
                f"of {exposure.target!r} has none to count from. Give the scene an "
                "epoch, or the exposure a start_s"
            )
        start = as_float_leaf(seconds_between(scene.epoch, exposure.start))
    clock = detector.hardware
    span = exposure.plan.collection_span_s(
        read_time_s=clock.read_time_s, overlaps_read=clock.overlaps_read
    )
    if telescope.history is not None:
        what = f"the exposure {exposure.identity!r}"
        telescope.history.require_covers(start, start + span, what)
    if scene.requires_observer:
        what = f"the exposure {exposure.identity!r}"
        _require_place(scene, telescope.observer, what, (start, start + span))
    offset_mas = telescope.pointing_error_mas
    if exposure.pointing.offset_mas is not None:
        offset_mas = offset_mas + exposure.pointing.offset_mas
    error_deg = telescope.roll_error_deg
    stop_deg = exposure.pointing.roll_stop_deg
    pointing = replace(
        exposure.pointing,
        roll_deg=exposure.pointing.roll_deg + error_deg,
        roll_stop_deg=None if stop_deg is None else stop_deg + error_deg,
        offset_mas=offset_mas,
    )
    answer, powers = telescope.attitude_response, None
    if answer is not None and answer.lag_s is not None:
        powers = answer.settled(pointing.roll_deg)
    return PreparedExposure(
        scene,
        telescope,
        detector,
        replace(instrument, detector=""),
        start,
        start + span,
        pointing,
        exposure.plan,
        exposure.command,
        exposure.slew_kick_nm,
        exposure.noise,
        powers,
    )


def require_prepared(ready) -> None:
    """Refuse an exposure that still holds names, where one as numbers is wanted."""
    if not isinstance(ready, PreparedExposure):
        raise TypeError(
            "expected an exposure as numbers, prepare(sky, observatory, exposure), got "
            f"{type(ready).__name__}"
        )


def _require_dust(scene, target) -> None:
    """Refuse a scene that leaves dust out without saying that it means to."""
    parts = ("disk", scene.disk), ("local zodi", scene.local_zodi)
    missing = [name for name, part in parts if part is None]
    if missing and not scene.dust_free:
        raise ValueError(
            f"the scene of {target!r} has no {' and no '.join(missing)}. Dust is most "
            "of the background of a small planet: give it, or make the scene with "
            "dust_free=True to say that none is meant"
        )


def _has_date(scene) -> bool:
    """Say whether seconds from the scene's epoch are a date."""
    # Days from the epoch to 1858: positive for an epoch before that.
    return float(scene.epoch.days(jd=MJD_ZERO_JD)) <= 0


def _require_place(scene, observer, what, window_s) -> None:
    """Refuse what stands behind a target if nobody says from where it is seen."""
    if observer is None:
        raise ValueError(
            f"{what}: what stands behind a target shifts against it with the place of "
            "the telescope on that date. Say where it is with Telescope(observer=...): "
            "GeocentricObserver() near the Earth or L2HaloObserver.from_default() at "
            "L2, both from orbix.observatory"
        )
    if not _has_date(scene):
        raise ValueError(
            f"{what}: something stands behind the target, and its scene has no date. "
            "Give the scene an epoch"
        )
    if is_concrete((observer, window_s)):
        days = [float(time_s) / d2s for time_s in window_s]
        observer.require_covers(scene.epoch, days, what)


def check_exposures(
    sky: Mapping[str, Any], observatory: Observatory, exposures: Iterable[Exposure]
) -> None:
    """Refuse a list of exposures that this observatory cannot take of this sky.

    Exposures on two detectors may run at the same time. Two on one detector may not,
    whatever their instruments, and a detector is busy until its last read ends. Starts
    that were rounded may overlap by half of their steps, and an exposure that is not
    longer than its own step has no known place in time.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposures: Exposures in any order.

    Raises:
        ValueError: If two exposures have one identity or overlap on one detector, if
            one is not longer than the rounding of its start, if the targets count time
            from different epochs, or for a reason of :func:`prepare`.
    """
    _prepare_in_time(sky, observatory, tuple(exposures))


def prepare_all(
    sky: Mapping[str, Any], observatory: Observatory, exposures: Iterable[Exposure]
) -> list[PreparedExposure]:
    """Prepare the exposures of one visit, in any order.

    One wavefront drifts through all of them, so no setting changes the drift, nor the
    errors that nobody names, nor the history, nor how the telescope answers to its
    roll. Only the center of the roll may differ, since it hangs on the target.

    An answer that lags has settled when the first exposure starts. Then the telescope
    turns to the roll of each next exposure when the one before it ends.
    Otherwise the rules are those of :func:`check_exposures`.

    It works on traced values too. When the times themselves are traced, nobody can say
    which came first: then the exposures have to be given in the order of time, and none
    may overlap another.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposures: The exposures.

    Returns:
        Each exposure as numbers, in the order given.
    """
    exposures = tuple(exposures)
    if not exposures:
        raise ValueError("a call needs at least one exposure")
    ready = _prepare_in_time(sky, observatory, exposures)
    lasting = ("drift", "one law"), ("unknown", "one law"), ("history", "one past")
    lasting = (*lasting, ("attitude_response", "one law"))
    for what, rule in lasting:
        baseline = jax.tree.leaves(_lasting(observatory.telescope, what))
        for exposure, one in zip(exposures, ready, strict=True):
            mine = jax.tree.leaves(_lasting(one.telescope, what))
            if any(a is not b for a, b in zip(mine, baseline, strict=True)):
                raise ValueError(
                    f"a setting of the exposure {exposure.identity!r} changes "
                    f"Telescope.{what}, which goes on between exposures and has {rule}"
                )
    return _follow_rolls(ready)


def _lasting(telescope, what):
    """Return a part of a telescope without what may differ between exposures."""
    part = getattr(telescope, what)
    if what == "attitude_response" and part is not None:
        return part.sigma_nm, part.unit_deg, part.lag_s
    return part


def _follow_rolls(ready) -> list[PreparedExposure]:
    """Carry an answer to the roll that lags through the exposures of a visit."""
    if ready[0].powers is None:
        return ready
    order, known = range(len(ready)), _times_are_known(ready)
    if known:
        order = sorted(order, key=lambda i: float(ready[i].start_s))
    ready, before = list(ready), ready[order[0]]
    with jax.ensure_compile_time_eval():
        for i in order[1:]:
            one = ready[i]
            # Another detector may still expose, and its roll is this one.
            length_s = before.stop_s - before.start_s
            seen = jnp.minimum((one.start_s - before.start_s) / length_s, 1.0)
            gap_s = jnp.maximum(one.start_s - before.stop_s, 0.0)
            powers = one.telescope.attitude_response.after(
                Pointing(one.pointing.roll_deg), gap_s, before.powers_at(seen)
            )
            ready[i] = one = replace(one, powers=powers)
            if not known or one.stop_s >= before.stop_s:
                before = one
    return ready


def _prepare_in_time(sky, observatory, exposures) -> list[PreparedExposure]:
    """Prepare exposures, and refuse those that cannot be on one clock."""
    names = [exposure.identity for exposure in exposures]
    twice = [name for name, count in Counter(names).items() if count > 1]
    if twice:
        raise ValueError(
            f"exposures need different identities, and two have the identity "
            f"{twice[0]!r}"
        )
    # Times that stand in the exposures are numbers, also inside the caller's program.
    with jax.ensure_compile_time_eval():
        ready = [prepare(sky, observatory, exposure) for exposure in exposures]
    epochs = {
        e.target: one.scene.epoch for e, one in zip(exposures, ready, strict=True)
    }
    if len(set(epochs.values())) > 1:
        raise ValueError(f"the targets count time from different epochs: {epochs}")

    known = _times_are_known(ready)
    order = range(len(ready))
    detectors = _detectors_of(observatory, exposures)
    if known:
        order = sorted(
            order, key=lambda i: (float(ready[i].start_s), float(ready[i].stop_s))
        )
    last = {}
    for i in order:
        name, one = names[i], ready[i]
        where = detectors[i] if known else "any"
        with jax.ensure_compile_time_eval():
            slack_s = _slack_s(exposures[i], one)
            short = one.stop_s - one.start_s <= 2 * slack_s
            busy_s = one.start_s + one.plan.occupied_time_s(one.detector.hardware)
        why = f"the exposure {name!r} is not longer than the rounding of its start"
        start_s = refuse_if(short, one.start_s, why)
        # Each is longer than its rounding, so one that comes after the exposure before
        # it comes after all earlier ones too.
        if where in last:
            before, free_s, its_slack_s = last[where]
            with jax.ensure_compile_time_eval():
                early_s = free_s - one.start_s
                over = early_s > its_slack_s + slack_s
            why = f"the exposure {name!r} starts before {before!r} has been read"
            if known:
                early_s = f"{float(early_s):.6g} s"
                why += f", and overlaps by {early_s} on the detector {where!r}"
            else:
                why += ". Traced times have to come in order, without any overlap"
            start_s = refuse_if(over, start_s, why)
        last[where] = name, busy_s, slack_s
        ready[i] = replace(one, start_s=start_s)
    return ready


def _slack_s(exposure, ready) -> Array:
    """Return how far a time of an exposure may be off: half its step, and roundoff."""
    far_s = jnp.maximum(jnp.abs(ready.start_s), jnp.abs(ready.stop_s))
    return exposure.start_rounded_to_s / 2 + roundoff(far_s, n_ops=2)


def _times_are_known(ready) -> bool:
    """Say whether the starts and ends can be compared outside of a program."""
    return is_concrete([(one.start_s, one.stop_s) for one in ready])


def _detectors_of(observatory, exposures) -> list[str]:
    """Return the name of the detector of each exposure."""
    return [observatory.instruments[e.instrument].detector for e in exposures]


@eqx.filter_jit
def _loop(function, common, varying, count, args):
    def one(item):
        return function(eqx.combine(common, item[1]), *args)

    return jax.lax.map(one, (jnp.arange(count), varying))


@eqx.filter_jit
def _once(function, item, args):
    return function(item, *args)


def for_each(function, items, *args):
    """Call a function on every item, and stack the results in order.

    Outside a program each item runs by itself, so one compiled program serves any
    number of items. Inside a program items of one kind and shape run in one loop, which
    holds the arrays that they have in common once. For exposures that is most of an
    observatory.

    Args:
        function: A function of a module, not one made on the spot, which would compile
            at every call. It takes an item, and then ``args``.
        items: Trees of arrays, such as prepared exposures.
        *args: The same for every item. What is not an array is static.
    """
    if is_concrete((items, args)):
        results = [_once(function, item, args) for item in items]
        return jax.tree.map(lambda *x: jnp.stack(x), *results)
    kinds = {}
    for i, item in enumerate(items):
        leaves, structure = jax.tree.flatten(item)
        shapes = tuple((leaf.shape, leaf.dtype) for leaf in leaves)
        kinds.setdefault((structure, shapes), []).append((i, leaves))
    order, results = [], []
    for (structure, _), members in kinds.items():
        places, leaves = zip(*members, strict=True)
        columns = list(zip(*leaves, strict=True))
        same = [all(leaf is column[0] for leaf in column) for column in columns]
        pairs = list(zip(columns, same, strict=True))
        common = structure.unflatten([c[0] if s else None for c, s in pairs])
        varying = structure.unflatten([None if s else jnp.stack(c) for c, s in pairs])
        results.append(_loop(function, common, varying, len(places), args))
        order += places
    if len(results) == 1:
        return results[0]
    back = np.argsort(order)
    return jax.tree.map(lambda *x: jnp.concatenate(x)[back], *results)


class Frame(eqx.Module):
    """What one exposure recorded, from a file or from a simulation.

    A value that is not finite stays in ``data`` and is marked unknown.

    The quality flags of an archive give their own meaning to each bit. Translate them
    into those of ``hwoutils.status``::

        Frame("roll 1", counts * gain, jnp.where(quality & 1, REJECTED, 0))

    Attributes:
        exposure: Identity of the exposure.
        data: The record in the unit of the detector: electrons, or counts of a
            counting detector, shape (ny, nx).
        status: Status words as in ``hwoutils.status``, shape (ny, nx).
    """

    exposure: str = eqx.field(static=True)
    data: Array
    status: Array

    def __init__(self, exposure: str, data: ArrayLike, status: ArrayLike):
        """Store a record, and mark its values that are not finite.

        Args:
            exposure: Identity of the exposure.
            data: The record in the unit of the detector, in any real type and byte
                order.
            status: Signed integer words that broadcast to ``data``, 0 for good pixels.
        """
        if not isinstance(exposure, str):
            raise TypeError(
                "a frame takes the identity of its exposure first, then the image: got "
                f"{type(exposure).__name__} for the identity"
            )
        words = as_leaf(status)
        if not jnp.issubdtype(words.dtype, jnp.signedinteger):
            raise TypeError(
                f"status must hold signed integer words, got {words.dtype}: a mask "
                "does not say which value is good, and an archive's quality flags "
                "use their own bits, so translate both"
            )
        self.exposure = exposure
        self.data = as_float_leaf(data).astype(float_dtype())
        words = jnp.broadcast_to(as_status(words), self.data.shape)
        self.status = words | nonfinite_status(self.data)

    def __check_init__(self):
        """Refuse data that are not one image."""
        if self.data.ndim != 2:
            raise ValueError(f"a frame has two axes (y, x), got {self.data.shape}")
        require_float64("a frame", self.data)


def _in_order(frames, exposures, kind="frame") -> list:
    """Return one frame or backdrop per exposure in the order of a law."""
    frames = tuple(frames)
    by_name = {frame.exposure: frame for frame in frames}
    if len(by_name) < len(frames) or set(by_name) != set(exposures):
        raise ValueError(
            f"this law needs one {kind} of each of {list(exposures)}, and got "
            f"{[frame.exposure for frame in frames]}"
        )
    return [by_name[name] for name in exposures]
