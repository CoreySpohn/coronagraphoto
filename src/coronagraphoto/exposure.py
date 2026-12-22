"""What was commanded and what was recorded: ``Exposure`` and ``Frame``.

Times are seconds from the epoch of the scene, which all targets of one observation
share. :func:`seconds_since` is the one way in from a calendar date or an MJD.
"""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import d2s
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, as_leaf, is_concrete, require_range
from hwoutils.precision import float_dtype, require_float64
from hwoutils.status import NONFINITE, is_left_out, is_unknown
from jaxtyping import Array, ArrayLike
from optixstuff import FramePlan
from optixstuff.light import Wavefront
from priorities import Gaussian

from coronagraphoto.observatory import Observatory, _require_type

__all__ = [
    "REJECTED",
    "Exposure",
    "Frame",
    "check_exposures",
    "read_date",
    "seconds_since",
    "stack",
]

REJECTED = 1 << 11
"""The record itself says that this pixel is bad. This bit is of the kind unknown."""
_CLOCK_S = 1e-3  # tol: physical, s, the resolution of times in a file header
_DAY_ONE_JD = 1721425.5  # Julian date at the start of 0001-01-01


def read_date(date: str, *, scale: str = "utc") -> Epoch:
    """Return the instant of a calendar date, for an epoch or for its seconds.

    Args:
        date: ISO 8601, such as ``"2023-11-04"`` or ``"2023-11-04T03:12:00.125"``, to
            the microsecond. A date that ends in ``Z`` or states an offset is UTC.
        scale: Time scale on which a date without an offset is read.

    Returns:
        The instant on that scale.
    """
    moment = datetime.fromisoformat(date)
    if moment.tzinfo is not None:
        if scale != "utc":
            raise ValueError(f"the date {date!r} is UTC, and the scale is {scale!r}")
        moment = moment.astimezone(UTC).replace(tzinfo=None)
    midnight = datetime(moment.year, moment.month, moment.day)
    day = _DAY_ONE_JD + midnight.toordinal() - 1
    return Epoch(day, (moment - midnight).total_seconds() / d2s, scale)


def seconds_since(epoch: Epoch, date: Any = None, *, mjd: ArrayLike | None = None):
    """Return the seconds from an epoch to a date.

    The date is read on the time scale of the epoch and nothing is converted. UTC and
    TDB differ by 69 s, so an object that states another scale is refused, and so is a
    UTC date (one that ends in ``Z``) against an epoch on another scale.

    Args:
        epoch: The epoch of the scene, ``scene.epoch``.
        date: An ISO 8601 date, or an object with ``jd1`` and ``jd2`` such as an
            ``Epoch`` or an ``astropy.time.Time``.
        mjd: Modified Julian date, in place of ``date``. A 64-bit one resolves about a
            microsecond.

    Returns:
        Seconds, a 64-bit host value.
    """
    if isinstance(date, str):
        date = read_date(date, scale=epoch.scale)
    return epoch.days(date, mjd=mjd) * d2s


class Exposure(eqx.Module):
    """One stretch of time on one target with one instrument, as it was commanded.

    ``identity``, ``target``, ``instrument`` and ``settings`` are names and static. A
    compiled function is compiled again for every new name, so a caller that maps or
    loops over exposures drops the names that differ: :func:`stack`, :meth:`unnamed`.

    Attributes:
        identity: Name of this exposure. None for one that was stacked.
        target: Name of the target in the sky. None for one that was stacked.
        instrument: Name of the instrument.
        start_s: Start, in seconds from the epoch of the scene.
        stop_s: End, in seconds from the epoch of the scene.
        roll_deg: Position angle of the detector's +y axis, from north through east.
        plan: Frames taken between the start and the end.
        settings: Names of the settings of the observatory that hold.
        command: Known change of the wavefront by a mirror, by name of the mode, or
            None. It adds to the drift and holds during the exposure.
        slew: What moving to the target did to the modes of the drift just before the
            start, or None. A root of zeros says that it is known.
    """

    identity: str | None = eqx.field(static=True)
    target: str | None = eqx.field(static=True)
    instrument: str = eqx.field(static=True)
    start_s: Array
    stop_s: Array
    roll_deg: Array
    plan: FramePlan
    settings: tuple[str, ...] = eqx.field(static=True)
    command: Wavefront | None
    slew: Gaussian | None

    def __init__(
        self,
        identity: str | None,
        *,
        target: str | None,
        instrument: str,
        start_s: ArrayLike,
        stop_s: ArrayLike | None = None,
        roll_deg: ArrayLike,
        plan: FramePlan,
        settings: Iterable[str] = (),
        command: Wavefront | None = None,
        slew: Gaussian | None = None,
    ):
        """Write down one exposure.

        Args:
            identity: Name of this exposure.
            target: Name of the target.
            instrument: Name of the instrument.
            start_s: Start, in seconds from the epoch of the scene.
            stop_s: End, or None for frames that follow each other without a gap.
            roll_deg: Position angle of the detector's +y axis.
            plan: Frames taken.
            settings: Names of settings.
            command: Known change of the wavefront.
            slew: What moving to the target did.
        """
        if isinstance(settings, str):
            raise TypeError(f"settings must be a list of names, got {settings!r}")
        _require_type("plan", plan, FramePlan)
        self.identity, self.target, self.instrument = identity, target, instrument
        self.start_s = as_float_leaf(start_s)
        self.stop_s = as_float_leaf(
            self.start_s + plan.live_time_s if stop_s is None else stop_s
        )
        self.roll_deg = as_float_leaf(roll_deg)
        self.plan = plan
        self.settings = tuple(settings)
        self.command, self.slew = command, slew

    def __check_init__(self):
        """Refuse times that contradict each other, and a command that is not known."""
        what = f"the exposure {self.identity!r}"
        times = {name: getattr(self, name) for name in ("start_s", "stop_s")}
        for name, value in {**times, "roll_deg": self.roll_deg}.items():
            if value.shape != ():
                raise ValueError(f"{name} of {what} must be one number; map over more")
            require_range(f"{name} of {what}", value)
        require_float64(what, times)
        if self.plan.live_time_s.shape != ():
            raise ValueError(f"{what} needs a plan with one frame time and one count")
        if self.command is not None and self.command.spread_nm is not None:
            raise ValueError(f"the command of {what} is known, so it has no spread")
        if is_concrete(self.start_s, self.stop_s, self.plan):
            window = float(self.stop_s) - float(self.start_s)
            if window < 0:
                raise ValueError(
                    f"{what} ends at {float(self.stop_s)} s, before it starts at "
                    f"{float(self.start_s)} s"
                )
            if not float(self.plan.live_time_s) <= window + _CLOCK_S:
                raise ValueError(
                    f"{what} lasts {window} s, and its frames need "
                    f"{float(self.plan.live_time_s)} s"
                )

    def unnamed(self) -> "Exposure":
        """Return this exposure without its identity and target.

        Such exposures share one compiled program for all times, rolls and frame plans.
        """
        return replace(self, identity=None, target=None)

    def __str__(self) -> str:
        """Describe the exposure in one line."""
        if not is_concrete(self) or self.start_s.ndim:
            return repr(self)
        frames = self.plan
        parts = [
            f"{self.identity!r}: {self.target!r} with {self.instrument!r}",
            f"{float(self.start_s):.0f} to {float(self.stop_s):.0f} s",
            f"roll {float(self.roll_deg):g} deg",
            f"{float(frames.n_frames):g} frames of {float(frames.frame_time_s):g} s",
        ]
        if self.settings:
            parts.append("settings " + ", ".join(map(repr, self.settings)))
        if self.command is not None:
            parts.append("command in " + ", ".join(self.command.names))
        if self.slew is not None:
            parts.append("slew in " + ", ".join(self.slew.names))
        return ", ".join(parts)


def stack(exposures: Sequence[Exposure]) -> Exposure:
    """Join exposures of one shape into one record, to map over with ``jax.vmap``.

    Every array gains a leading axis. The identities and targets are dropped, because
    one record has one name for each: keep the list for them. Exposures with different
    settings stack after :meth:`Observatory.configured`, not here.

    Args:
        exposures: Exposures with the same instrument, settings, modes and kind of plan.

    Returns:
        The joined record.
    """
    exposures = [exposure.unnamed() for exposure in exposures]
    for name in ("instrument", "settings"):
        found = sorted({getattr(exposure, name) for exposure in exposures})
        if len(found) > 1:
            raise ValueError(f"cannot stack exposures with different {name}: {found}")
    if len(set(map(jax.tree.structure, exposures))) != 1:
        raise ValueError(
            "cannot stack exposures whose commands or slews differ in kind"
        )
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *exposures)


def check_exposures(
    exposures: Iterable[Exposure], observatory: Observatory, sky: Mapping[str, Any]
) -> None:
    """Refuse a list of exposures that this observatory cannot take of this sky.

    Two instruments may observe at the same time, and one instrument may not take two
    exposures at once. Call it before compiling anything.

    Args:
        exposures: Exposures in any order, not stacked.
        observatory: The observatory.
        sky: The scene of each target, by name.

    Raises:
        ValueError: If two exposures have one identity or overlap on one instrument, if
            one names an unknown target, instrument or setting, if its settings clash
            (see :meth:`Observatory.configured`), if a slew moves a mode without a
            drift, or if the targets count time from different epochs.
    """
    drift = observatory.telescope.drift
    modes = () if drift is None else drift.names
    first: dict[str, Exposure] = {}
    for exposure in exposures:
        what = f"the exposure {exposure.identity!r}"
        if exposure.identity is None or exposure.target is None:
            raise ValueError("check exposures before their names are dropped")
        if exposure.identity in first:
            raise ValueError(f"two exposures have the identity {exposure.identity!r}")
        first[exposure.identity] = exposure
        if exposure.target not in sky:
            raise ValueError(
                f"{what} names the target {exposure.target!r}, which is not in the sky"
            )
        observatory.configured(exposure)
        still = () if exposure.slew is None else set(exposure.slew.names) - set(modes)
        if still:
            raise ValueError(
                f"the slew of {what} moves {sorted(still)}, and the telescope drifts "
                f"in {list(modes)}"
            )
    latest: dict[str, tuple[float, str]] = {}
    for exposure in sorted(first.values(), key=lambda e: float(e.start_s)):
        used = exposure.instrument
        stop, before = latest.get(used, (-np.inf, None))
        if stop > float(exposure.start_s) + _CLOCK_S:
            raise ValueError(
                f"the exposures {before!r} and {exposure.identity!r} overlap on "
                f"{used!r}"
            )
        latest[used] = float(exposure.stop_s), exposure.identity
    epochs = {name: sky[name].epoch for name in {e.target for e in first.values()}}
    if len(set(epochs.values())) > 1:
        raise ValueError(f"the targets count time from different epochs: {epochs}")


class Frame(eqx.Module):
    """What one exposure recorded, from a file or from a simulation.

    A value that is not finite stays in ``data`` and is marked unknown.

    The quality flags of an archive give their own meaning to each bit. Translate them::

        Frame("roll 1", counts * gain, jnp.where(quality & 1, REJECTED, 0))

    Attributes:
        exposure: Identity of the exposure, or None inside a map over exposures.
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
        if is_concrete(words) and jnp.any(words != words.astype(jnp.int32)):
            raise ValueError("a status word must fit in 32 bits")
        self.exposure = exposure
        self.data = as_float_leaf(data).astype(float_dtype())
        lost = jnp.where(jnp.isfinite(self.data), 0, NONFINITE)
        self.status = (
            jnp.broadcast_to(words, self.data.shape).astype(jnp.int32) | lost
        ).astype(jnp.int32)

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
