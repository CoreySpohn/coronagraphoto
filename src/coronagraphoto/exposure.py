"""What was commanded and what was recorded: ``Exposure`` and ``Frame``.

An :class:`Exposure` is a page of a log book: names, a start, a pointing, a frame plan.
:func:`check_exposures` compares the pages with the sky and the observatory, and
:func:`prepare` turns one into numbers, without names, for a compiled function.

Times are those of a clock at the observatory. They are not corrected for the light's
way to the barycenter of the solar system, which takes up to 8.3 minutes.
"""

import warnings
from collections.abc import Callable, Iterable, Mapping
from contextlib import contextmanager
from dataclasses import replace
from itertools import pairwise
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup.integration import AbstractDetector
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, as_leaf, is_concrete, require_range
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import NONFINITE, REJECTED, as_status, is_left_out, is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan, Pointing
from optixstuff.light import Wavefront
from priorities import Gaussian

from coronagraphoto.observatory import (
    Instrument,
    Observatory,
    Telescope,
    _require_type,
)

__all__ = [
    "REJECTED",
    "Exposure",
    "Frame",
    "PreparedExposure",
    "check_exposures",
    "for_each_exposure",
    "prepare",
    "read_date",
]


@contextmanager
def _refuse_guesses(what):
    """Turn a bad date, or one whose leap seconds nobody knows, into a short error."""
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            yield
    except (ValueError, Warning) as error:
        raise ValueError(
            f"cannot read {what}. Write 2023-11-04T03:12:00Z for UTC, or leave out "
            "the Z and give the scale. UTC in the far future has leap seconds that "
            "nobody knows yet: use TDB or TT there"
        ) from error


def read_date(
    date: Any = None, *, mjd: float | None = None, scale: str | None = None
) -> Epoch:
    """Return the instant of a date, on a stated time scale.

    Args:
        date: ISO 8601 such as ``"2023-11-04T03:12:00.125Z"``, where Z says UTC, or
            without the Z if ``scale`` is given. An ``astropy.time.Time`` or an
            ``Epoch`` states its scale itself.
        mjd: Modified Julian date, in place of ``date``. A 64-bit one is rounded to
            about a microsecond.
        scale: Time scale: ``"utc"``, ``"tai"``, ``"tt"``, ``"tdb"`` or ``"tcb"``.

    Returns:
        The instant on that scale. Leap seconds are kept.
    """
    from astropy.time import Time

    if (date is None) == (mjd is None):
        raise ValueError("give either a date or mjd=")
    stated = getattr(date, "scale", None)
    if isinstance(date, str) and date.endswith("Z"):
        date, stated = date[:-1], "utc"
    if stated and scale and stated != scale:
        raise ValueError(f"{date} is {stated}, and the scale is given as {scale}")
    scale = stated or scale
    if scale is None:
        raise ValueError(
            f"say on which time scale {mjd if date is None else date} is, for example "
            'with scale="utc"; UTC and TDB differ by more than a minute'
        )
    if hasattr(date, "jd1"):
        return Epoch(date.jd1, date.jd2, scale)
    with _refuse_guesses(f"{mjd if date is None else date!r} on the scale {scale!r}"):
        if date is None:
            instant = Time(mjd, format="mjd", scale=scale)
        else:
            instant = Time(date, scale=scale)
        return Epoch(instant.jd1, instant.jd2, scale)


def _seconds_between(epoch: Epoch, instant: Epoch) -> float:
    """Return elapsed seconds on the scale of the epoch.

    A difference of two UTC times is one of TAI, so it counts the leap seconds.
    """
    with _refuse_guesses(f"the time from {epoch} to {instant}"):
        last = getattr(_as_time(instant), epoch.scale)
        return float((last - _as_time(epoch)).sec)


def _as_time(instant: Epoch):
    """Return an instant as an astropy ``Time``, which knows the leap seconds."""
    from astropy.time import Time

    return Time(instant.jd1, instant.jd2, format="jd", scale=instant.scale)


class Exposure(eqx.Module):
    """One coadd on one target with one instrument, as it was commanded.

    How long it takes follows from ``plan`` and the read time of the detector.

    Attributes:
        identity: Name of this exposure.
        target: Name of the target in the sky.
        instrument: Name of the instrument.
        start: Start of the first frame as a date, or None if ``start_s`` is given.
        start_s: Start in seconds from the epoch of the target's scene, or None.
        start_rounded_to_s: Step to which the start was rounded when it was written
            down, such as 0.001 for a file header with milliseconds.
        pointing: Roll, at the start and the stop if it changes, and where the
            telescope puts the target relative to the mask. It moves the star on the
            mask. An instrument's pose moves the image only.
        plan: Frames taken, one after the other. A ramp is one frame.
        settings: Names of the settings of the observatory that hold.
        command: Known wavefront that a mirror adds during this exposure, by mode, or
            None. It is the whole of it: it does not add to that of earlier exposures.
            It adds to the optics' own wavefront and to a drift, mode by mode.
        slew_kick_nm: What a slew just before this exposure did to the drifting modes,
            as a belief, or None without a slew. Exposures that start together with
            the same belief share one kick.
    """

    identity: str = eqx.field(static=True)
    target: str = eqx.field(static=True)
    instrument: str = eqx.field(static=True)
    start: Epoch | None = eqx.field(static=True)
    start_s: Array | None
    start_rounded_to_s: float = eqx.field(static=True)
    pointing: Pointing
    plan: FramePlan
    settings: tuple[str, ...] = eqx.field(static=True)
    command: Wavefront | None
    slew_kick_nm: Gaussian | None

    def __init__(
        self,
        identity: str,
        *,
        target: str,
        instrument: str,
        start: Any = None,
        start_s: ArrayLike | None = None,
        start_rounded_to_s: float = 0.0,
        pointing: Pointing,
        plan: FramePlan,
        settings: Iterable[str] = (),
        command: Wavefront | None = None,
        slew_kick_nm: Gaussian | None = None,
    ):
        """Write down one exposure.

        Args:
            identity: Name of this exposure.
            target: Name of the target.
            instrument: Name of the instrument.
            start: Start as a date that states its scale: a string that ends in Z, or
                what :func:`read_date` returns or accepts with a scale of its own.
            start_s: Start in seconds from the epoch of the target's scene, instead.
            start_rounded_to_s: Step to which the start was rounded.
            pointing: Roll and offset.
            plan: Frames taken.
            settings: Names of settings.
            command: Known wavefront that a mirror adds.
            slew_kick_nm: What a slew did to the drifting modes.
        """
        if isinstance(settings, str):
            raise TypeError(f"settings must be a list of names, got {settings!r}")
        self.identity, self.target, self.instrument = identity, target, instrument
        self.start = None if start is None else read_date(start)
        self.start_s = None if start_s is None else as_float_leaf(start_s)
        self.start_rounded_to_s = float(start_rounded_to_s)
        self.pointing, self.plan = pointing, plan
        self.settings = tuple(settings)
        self.command, self.slew_kick_nm = command, slew_kick_nm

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
        if self.plan.live_time_s.shape != ():
            raise ValueError(f"{what} needs a plan with one frame time and one count")
        if is_concrete(self.plan) and not np.asarray(self.plan.n_frames) > 0:
            raise ValueError(f"{what} takes no frames")
        if self.command is not None and self.command.spread_nm is not None:
            raise ValueError(f"the command of {what} is known, so it has no spread")

    def __str__(self) -> str:
        """Describe the exposure in one line."""
        if not is_concrete(self):
            return repr(self)
        if self.start is None:
            start = f"from {float(self.start_s):.0f} s"
        else:
            start = f"from {_as_time(self.start).isot} {self.start.scale.upper()}"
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
        pointing: Roll, and where the star lands behind the mask: the commanded offset
            plus the telescope's pointing error.
        plan: Frames taken.
        command: Known wavefront that a mirror adds, or None.
        slew_kick_nm: What a slew did to the drifting modes, or None.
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


def prepare(
    sky: Mapping[str, Any], observatory: Observatory, exposure: Exposure
) -> PreparedExposure:
    """Look up what an exposure names, and return its numbers without the names.

    A public function of named exposures calls it outside its compiled part, so that a
    new name does not compile a new program. It also works on traced values.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure.

    Returns:
        The exposure as numbers.

    Raises:
        ValueError: If the target is not in the sky, if a slew kicks a mode that does
            not drift, or for a reason of :meth:`Observatory.configured`.
    """
    what = f"the exposure {exposure.identity!r}"
    if exposure.target not in sky:
        raise ValueError(
            f"{what} names the target {exposure.target!r}, which is not in the sky"
        )
    scene = sky[exposure.target]
    telescope, detector, instrument = observatory.configured(exposure)
    kick = exposure.slew_kick_nm
    if kick is not None:
        modes = () if telescope.drift is None else telescope.drift.names
        still = sorted(set(kick.names) - set(modes))
        if still:
            raise ValueError(
                f"the slew of {what} kicks {still}, and the telescope drifts in "
                f"{list(modes)}"
            )
    start = exposure.start_s
    if start is None:
        start = as_float_leaf(_seconds_between(scene.epoch, exposure.start))
    clock = detector.hardware
    span = exposure.plan.collection_span_s(
        read_time_s=clock.read_time_s, overlaps_read=clock.overlaps_read
    )
    offset_mas = telescope.pointing_error_mas
    if exposure.pointing.offset_mas is not None:
        offset_mas = offset_mas + exposure.pointing.offset_mas
    return PreparedExposure(
        scene,
        telescope,
        detector,
        replace(instrument, detector=""),
        start,
        start + span,
        replace(exposure.pointing, offset_mas=offset_mas),
        exposure.plan,
        exposure.command,
        kick,
    )


def for_each_exposure(
    function: Callable[..., Any],
    sky: Mapping[str, Any],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    *args: Any,
) -> dict[str, Any]:
    """Call a function on each exposure as numbers, and label the results.

    Compile the function once, outside, with ``equinox.filter_jit``. It then runs
    without compiling again for exposures whose parts have the same kind and shape.

    Args:
        function: Takes a :class:`PreparedExposure`, then ``args``.
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposures: Exposures with different identities.
        *args: More arguments, the same for every exposure.

    Returns:
        The result for each identity. A :class:`Frame` in it carries the identity.
    """
    results = {}
    for exposure in exposures:
        name = exposure.identity
        if name in results:
            raise ValueError(f"two exposures have the identity {name!r}")
        result = function(prepare(sky, observatory, exposure), *args)
        results[name] = jax.tree.map(
            lambda x, name=name: replace(x, exposure=name) if _is_frame(x) else x,
            result,
            is_leaf=_is_frame,
        )
    return results


def check_exposures(
    sky: Mapping[str, Any], observatory: Observatory, exposures: Iterable[Exposure]
) -> None:
    """Refuse a list of exposures that this observatory cannot take of this sky.

    Exposures on two detectors may run at the same time. Two on one detector may not,
    whatever their instruments, and a detector is busy until its last read ends. Starts
    that were rounded may overlap by half of their steps.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposures: Exposures in any order.

    Raises:
        ValueError: If two exposures have one identity or overlap on one detector, if
            the targets count time from different epochs, or for a reason of
            :func:`prepare`.
    """
    busy, names, epochs = [], set(), {}
    for exposure in exposures:
        name = exposure.identity
        if name in names:
            raise ValueError(f"two exposures have the identity {name!r}")
        names.add(name)
        ready = prepare(sky, observatory, exposure)
        epochs[exposure.target] = ready.scene.epoch
        start = float(ready.start_s)
        stop = start + float(exposure.plan.occupied_time_s(ready.detector.hardware))
        detector = observatory.instruments[exposure.instrument].detector
        busy.append((detector, start, stop, name, exposure))
    if len(set(epochs.values())) > 1:
        raise ValueError(f"the targets count time from different epochs: {epochs}")
    busy.sort(key=lambda entry: entry[:3])
    for before, after in pairwise(busy):
        rounded = before[4].start_rounded_to_s + after[4].start_rounded_to_s
        slack = rounded / 2 + float(roundoff(abs(before[2]), n_ops=4))
        if before[0] == after[0] and before[2] > after[1] + slack:
            raise ValueError(
                f"the exposures {before[3]!r} and {after[3]!r} overlap by "
                f"{before[2] - after[1]:.6g} s on the detector {before[0]!r}"
            )


class Frame(eqx.Module):
    """What one exposure recorded, from a file or from a simulation.

    A value that is not finite stays in ``data`` and is marked unknown.

    The quality flags of an archive give their own meaning to each bit. Translate them::

        Frame("roll 1", counts * gain, jnp.where(quality & 1, REJECTED, 0))

    Attributes:
        exposure: Identity of the exposure, or None in a compiled function, where
            :func:`for_each_exposure` fills it in.
        data: Recorded electrons, shape (ny, nx).
        status: Status words as in ``hwoutils.status``, shape (ny, nx).
    """

    exposure: str | None = eqx.field(static=True)
    data: Array
    status: Array

    def __init__(self, exposure: str | None, data: ArrayLike, status: ArrayLike):
        """Store a record, and mark its values that are not finite.

        Args:
            exposure: Identity of the exposure.
            data: Recorded electrons, in any real type and byte order.
            status: Signed integer words that broadcast to ``data``, 0 for good pixels.
        """
        words = as_leaf(status)
        if not jnp.issubdtype(words.dtype, jnp.signedinteger):
            raise TypeError(
                f"status must hold signed integer words, got {words.dtype}: a mask "
                "does not say which value is good, and an archive's quality flags "
                "use their own bits, so translate both"
            )
        lost = jnp.any(words != words.astype(jnp.int32))
        if not is_concrete(lost):
            words = eqx.error_if(words, lost, "a status word must fit in 32 bits")
        elif lost:
            raise ValueError("a status word must fit in 32 bits")
        self.exposure = exposure
        self.data = as_float_leaf(data).astype(float_dtype())
        unusable = jnp.where(jnp.isfinite(self.data), 0, NONFINITE)
        words = jnp.broadcast_to(as_status(words), self.data.shape)
        self.status = words | unusable.astype(jnp.int32)

    def __check_init__(self):
        """Refuse data that are not one image."""
        if self.data.ndim != 2:
            raise ValueError(f"a frame has two axes (y, x), got {self.data.shape}")
        require_float64("a frame", self.data)

    def __str__(self) -> str:
        """Report the size and the pixels that are not good."""
        if not is_concrete(self) or self.data.ndim != 2:
            return repr(self)
        ny, nx = self.data.shape
        lost = int(jnp.sum(is_unknown(self.status)))
        nonfinite = int(jnp.sum(self.status & NONFINITE != 0))
        partial = int(jnp.sum(is_left_out(self.status)))
        return (
            f"{self.exposure!r}: {nx} x {ny} pixels, {lost} unknown "
            f"({nonfinite} not finite), {partial} with something left out"
        )


def _is_frame(x) -> bool:
    return isinstance(x, Frame)
