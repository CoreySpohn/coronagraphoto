"""The logbook of an instrument: what was measured, what happened, what a fit takes.

A mirror is measured every few days, is hit, and is measured again. A logbook is a text
file of such entries. Entries are added and never changed. Arrays stay in their files.

- A :class:`Part` is a piece of the instrument.
- A :class:`Report` is a measurement of a part, or a value learned from a star.
- An :class:`Event` is something that happened to a part between two reports.

:meth:`Logbook.read` says which report each exposure of a fit takes, and why. It runs
before a fit and knows no arrays: to load the files is the caller's work.
"""

import tomllib
import warnings
from collections.abc import Callable, Iterable
from dataclasses import KW_ONLY, asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from functools import cache, cached_property
from itertools import combinations
from pathlib import Path
from typing import Any

from hwoutils.constants import MJD_ZERO_JD
from hwoutils.epoch import Epoch
from hwoutils.provenance import file_sha256

from coronagraphoto.exposure import Exposure

__all__ = ["Choice", "Event", "Logbook", "Part", "Reading", "Report", "what_changed"]

# If four maps are equally good, a given one lies outside the other three by chance in 1
# case of 20. Beside only two others it would be 1 of 3.
_NEIGHBORS = 3
_SHOWN = 6  # reports beside the chosen one that a reading names


class _NoneAllowed(ValueError):
    """No report of a part may be taken."""


@dataclass(frozen=True)
class Part:
    """A piece of the instrument.

    Attributes:
        name: Its name, such as ``"telescope.path"``.
        unit: Unit of its values.
        still: True if a value holds until an event, as for a flat field. False if the
            part wanders, as a mirror does: then the report nearest in time counts.
        about: What it is, with its sign and frame.
    """

    name: str
    unit: str
    still: bool
    about: str = ""


@dataclass(frozen=True, eq=False)
class Report:
    """What somebody measured, or learned from the frames of a star.

    Attributes:
        name: Name of this entry.
        of: The part that it is about.
        taken: When it was true: the time of the measurement, in UTC.
        known: The day since when anybody could know it.
        includes: Other parts that are in the value too and have to come off, such as
            the optics of the sensor through which a mirror was measured.
        file: Name of the file with the value.
        sha256: Checksum of that file.
        value: The value itself in place of a file, where it is a few numbers.
        error: How wrong it may be, in words, with a unit.
        taught_by: Stars from whose frames it was learned, under every name in use.
        held: Reports that were held while it was learned.
        readers: What turned files into values while it was learned, with a version.
        replaces: Reports that are no longer valid because of this one.
        about: Anything else that one has to know.
    """

    name: str
    of: str
    taken: datetime
    known: date
    _: KW_ONLY
    includes: tuple[str, ...] = ()
    file: str = ""
    sha256: str = ""
    value: Any = None
    error: str = ""
    taught_by: tuple[str, ...] = ()
    held: tuple[str, ...] = ()
    readers: tuple[str, ...] = ()
    replaces: tuple[str, ...] = ()
    about: str = ""

    def __post_init__(self):
        """Refuse a time without a zone, and a file that nobody can check."""
        if getattr(self.taken, "tzinfo", None) is None:
            raise ValueError("taken has to be a time in UTC, as 2027-03-02T08:00:00Z")
        if len(set(self.includes)) != len(self.includes):
            raise ValueError(f"{self.name} includes the same part twice")
        if not (bool(self.file) == bool(self.sha256) == (self.value is None)):
            raise ValueError("it needs either a file with its sha256, or a value")


@dataclass(frozen=True)
class Event:
    """Something that happened to a part, at a time that lies between two others.

    Attributes:
        name: Name of this entry.
        of: The part that it changed.
        between: The last report without it and the first one with it, or two times.
        known: The day since when anybody could know it.
        about: What happened.
    """

    name: str
    of: str
    between: tuple[str | datetime, str | datetime]
    known: date
    about: str = ""


@dataclass(frozen=True)
class Choice:
    """What one exposure takes for one part.

    Attributes:
        exposure: Identity of the exposure.
        part: Name of the part.
        report: The report to load.
        reason: Why this one.
        take_off: Reports of what it includes, to be subtracted from it.
        missing: What it includes and nobody has reported.
        warnings: What a person should look at before the fit.
        rejected: The next six reports of the part in time, by name: how far away each
            one is and, if it is not allowed here, the reason.
    """

    exposure: str
    part: str
    report: Report
    reason: str
    take_off: tuple[Report, ...]
    missing: tuple[str, ...]
    warnings: tuple[str, ...]
    rejected: dict[str, str]


@dataclass(frozen=True)
class Reading:
    """What a logbook says for the exposures of a fit. Print it before the fit.

    Attributes:
        choices: One for each exposure and part, as in ``reading["visit 1", "mirror"]``.
        asked: The checksum of the logbook, and how it was asked.
    """

    choices: tuple[Choice, ...]
    asked: dict[str, Any]

    def __getitem__(self, exposure_and_part: tuple[str, str]) -> Choice:
        """Return the choice for the identity of an exposure and the name of a part."""
        return {(c.exposure, c.part): c for c in self.choices}[exposure_and_part]

    def record(self) -> dict[str, Any]:
        """Return the choices as plain values, for a JSON file beside the result."""
        chosen, used = {}, {}
        for c in self.choices:
            for one in (c.report, *c.take_off):
                used[one.name] = one.value if one.file == "" else [one.file, one.sha256]
            chosen.setdefault(c.exposure, {})[c.part] = {
                "report": c.report.name,
                "reason": c.reason,
                "take_off": [one.name for one in c.take_off],
                "missing": list(c.missing),
                "warnings": list(c.warnings),
                "rejected": c.rejected,
            }
        return {**self.asked, "used": used, "exposures": chosen}

    def __str__(self) -> str:
        """Say first what nobody has reported, then what is taken and why."""
        lines = [f"MISSING: {text}" for text in _once(self.choices, "missing")]
        alike = {}
        for c in self.choices:
            key = c.part, c.report, c.take_off, c.warnings, *c.rejected
            alike.setdefault(key, []).append(c)
        for c, *more in alike.values():
            who = f"{c.exposure} and {len(more)} more" if more else c.exposure
            lines.append(f"{who}, {c.part}: {c.report.name}, {c.reason}")
            lines += [f"    take off {one.name}" for one in c.take_off]
            lines += [f"    WARNING: {text}" for text in c.warnings]
            lines += [f"    not {name}: {why}" for name, why in c.rejected.items()]
        return "\n".join(lines)


@dataclass(frozen=True)
class Logbook:
    """The entries of one observatory.

    Attributes:
        parts: The pieces of the instrument.
        reports: What was measured.
        events: What happened.
        sha256: Checksum of the file that it was read from.
        until: The day after which entries are left out, or None.
    """

    parts: tuple[Part, ...]
    reports: tuple[Report, ...]
    events: tuple[Event, ...] = ()
    sha256: str = ""
    until: date | None = None

    def __post_init__(self):
        """Refuse a name that is used twice or leads nowhere, or an event in reverse."""
        if len(self._entries) < len((*self.parts, *self.reports, *self.events)):
            raise ValueError("two entries have the same name")
        for entry in (*self.reports, *self.events):
            for name in (entry.of, *getattr(entry, "includes", ())):
                self._entry(name, Part)
            for field in ("held", "replaces", "between"):
                for name in getattr(entry, field, ()):
                    if isinstance(name, str):
                        other = self._entry(name, Report)
                        if field == "replaces" and other.of != entry.of:
                            raise ValueError(
                                f"{entry.name} replaces {name} of another part, {other.of}"
                            )
                        if other.known > entry.known:
                            raise ValueError(
                                f"{entry.name} {field}: {name} was known only on {other.known}"
                            )
        for event in self.events:
            first, last = self._times(event)
            if first > last:
                raise ValueError(f"{event.name} ends before it begins")

    @classmethod
    def from_toml(cls, path: str | Path) -> "Logbook":
        """Read a file with the tables ``[[part]]``, ``[[report]]`` and ``[[event]]``.

        Their keys are the attributes of the three classes.
        """
        kinds = {"part": Part, "report": Report, "event": Event}
        entries = {kind: [] for kind in kinds}
        for kind, rows in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
            for row in rows:
                try:
                    for key in ("includes", "held", "replaces", "readers", "taught_by"):
                        if key in row:
                            names = row[key]
                            if not isinstance(names, list) or not all(
                                isinstance(n, str) for n in names
                            ):
                                raise ValueError(f"{key} needs a list of names")
                            row[key] = tuple(names)
                    if "between" in row:
                        ends = row["between"]
                        if (
                            not isinstance(ends, list)
                            or len(ends) != 2
                            or not all(
                                isinstance(t, str)
                                or isinstance(t, datetime)
                                and t.tzinfo
                                for t in ends
                            )
                        ):
                            raise ValueError(
                                "between needs two names or times with zones"
                            )
                        row["between"] = tuple(ends)
                    if "still" in row and not isinstance(row["still"], bool):
                        raise ValueError("still needs true or false")
                    if "known" in row and type(row["known"]) is not date:
                        raise ValueError("known needs a date")
                    entries[kind].append(kinds[kind](**row))
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{kind} {row.get('name')}: {error}") from error
        return cls(*map(tuple, entries.values()), sha256=file_sha256(path))

    def known_by(self, day: str) -> "Logbook":
        """Return the logbook of an earlier day, to repeat a fit or for a forecast."""
        until = min(self.until or date.max, date.fromisoformat(day))
        reports = tuple(one for one in self.reports if one.known <= until)
        events = tuple(one for one in self.events if one.known <= until)
        return replace(self, reports=reports, events=events, until=until)

    def read(
        self,
        exposures: Iterable[Exposure],
        parts: Iterable[str],
        *,
        use: Iterable[str] = (),
        readers: Iterable[str] = (),
        distance: Callable[[Report, Report], float] | None = None,
    ) -> Reading:
        """Find the report that each exposure takes for each part.

        Args:
            exposures: **All** exposures of the fit, with their dates. A value that one
                of their stars has taught is not taken for any of them.
            parts: Names of the parts that the fit does not find out by itself.
            use: Names of reports that you have decided on. A part with one of them is
                read from these alone.
            readers: What turns files into values in this fit, with a version.
            distance: Loads two reports and returns how far apart their values are, in
                the unit of the part. A choice is then compared with its neighbors.

        Returns:
            The choices and the reasons. What is missing or needs a look is given as a
            Python warning too.

        Raises:
            ValueError: No report of a part is allowed, or two have equal rights, or a
                value was learned with something else than what this fit uses. The
                message has a line for every case.
        """
        use, readers, exposures = tuple(use), tuple(readers), list(exposures)
        for name in use:
            self._entry(name, Report)
        if len({exposure.identity for exposure in exposures}) < len(exposures):
            raise ValueError("two exposures have the same identity")
        stars = {_plain(exposure.target) for exposure in exposures}
        distance = None if distance is None else cache(distance)
        parts, choices, refused = list(parts), [], []
        for exposure in exposures:
            mine = []
            for part in parts:
                try:
                    mine.append(self._choose(exposure, part, stars, use, distance))
                except ValueError as error:
                    refused.append(str(error))
            refused += self._learned_otherwise(mine, readers)
            choices += mine
        if refused:
            raise ValueError("\n".join(dict.fromkeys(refused)))
        for text in _once(choices, "missing") + _once(choices, "warnings"):
            warnings.warn(text, stacklevel=2)
        asked = {
            "logbook": self.sha256,
            "visits": {
                e.identity: {"target": e.target, "start": asdict(e.start)}
                for e in exposures
            },
            "known_by": self.until and self.until.isoformat(),
            "use": list(use),
            "readers": list(readers),
        }
        return Reading(tuple(choices), asked)

    @cached_property
    def _entries(self):
        return {one.name: one for one in (*self.parts, *self.reports, *self.events)}

    def _entry(self, name, kind):
        """Return the entry of a name, and refuse one of another kind."""
        entry = self._entries.get(name)
        if not isinstance(entry, kind):
            raise ValueError(f"there is no {kind.__name__.lower()} {name!r}")
        return entry

    def _choose(self, exposure, part, stars, use, distance):
        """Return what one exposure takes for one part, or raise what is in the way."""
        when, what = _instant(exposure), self._entry(part, Part)
        report, others = self._pick(part, when, stars, use)
        why = "named in use" if report.name in use else "the nearest"
        why = f"{why}, {_ago(report.taken - when)}"
        if what.still and report.name not in use:
            why = "the only one"
        warned, take_off, missing = self._unsure(part, when, report), [], []
        for other in report.includes:
            try:
                piece, _ = self._pick(other, report.taken, stars, use, alone=True)
                warned += self._unsure(other, report.taken, piece)
                take_off.append(piece)
            except _NoneAllowed as nothing:
                missing.append(f"{report.name} includes {other}. {nothing}")
        if distance is not None and not what.still:
            near = [one for one, reason in others.items() if not reason]
            text, is_odd = _compare(report, near, distance, what.unit)
            why = f"{why}, {text}"
            warned += [f"{report.name} may be a bad one: {text}"] if is_odd else []
        rejected = {
            one.name: f"{_ago(one.taken - when)}{reason and ', '}{reason}"
            for one, reason in list(others.items())[:_SHOWN]
        }
        lists = map(tuple, (take_off, missing, warned))
        return Choice(exposure.identity, part, report, why, *lists, rejected)

    def _pick(self, part, when, stars, use, *, alone=False):
        """Return the report that counts at an instant, and why not each of the others.

        The others come in the order of time, and one that is only farther away has no
        reason. With ``alone`` a report that includes other parts is left out.
        """
        still = self._entry(part, Part).still
        every = [r for r in self.reports if r.of == part]

        def gap(one):
            return abs(one.taken - when)

        every.sort(key=gap)
        why_not = {}
        for one in every:
            if alone and one.includes:
                reason = f"includes {', '.join(one.includes)}"
            else:
                reason = self._why_not(one, when, stars)
            if alone and reason and one.name in use:
                raise ValueError(f"Cannot subtract {one.name}: {reason}")
            why_not[one] = reason
        wanted = [one for one in every if one.name in use] or every
        good = [one for one in wanted if not why_not[one]]
        if not good:
            if not every:
                raise _NoneAllowed(f"Nobody has reported {part}")
            if alone and all(one.includes for one in every):
                raise _NoneAllowed(f"No report of {part} stands alone")
            why = "; ".join(f"{one.name}: {why_not[one]}" for one in wanted[:_SHOWN])
            raise _NoneAllowed(f"No report of {part} is allowed ({why})")
        equal = [one.name for one in good if still or gap(one) == gap(good[0])]
        if len(equal) > 1:
            raise ValueError(f"{part} has rivals, name one of them in use: {equal}")
        return good[0], {one: why_not[one] for one in every if one is not good[0]}

    def _why_not(self, report, when, stars):
        """Say why a report must not be taken at an instant, or return nothing."""
        for one in self.reports:
            if report.name in one.replaces:
                return f"replaced by {one.name}"
        for event, side in self._sides(report.of, when, report):
            if side < 0:
                return f"on the other side of {event}"
        # A star also taught what was learned while its value was held.
        seen, todo = [], [report]
        for one in todo:
            seen.append(one)
            for star in one.taught_by:
                if _plain(star) in stars:
                    through = "" if one is report else f"rests on {one.name}, "
                    return f"{through}taught by {star}, a star of this fit"
            held = (self._entries[name] for name in one.held)
            todo += [other for other in held if other not in seen]
        return ""

    def _sides(self, part, when, report):
        """Yield the events of a part, and 1 for one side, -1 for two, 0 for unknown."""
        for event in self.events:
            if event.of == part:
                first, last = self._times(event)
                a, b = ((t >= last) - (t <= first) for t in (when, report.taken))
                yield event.name, a * b

    def _times(self, event):
        ends = event.between
        return [self._entries[t].taken if isinstance(t, str) else t for t in ends]

    def _unsure(self, part, when, report):
        return [
            f"nobody knows whether {event} came between {report.name} and its use"
            for event, side in self._sides(part, when, report)
            if side == 0
        ]

    def _learned_otherwise(self, choices, readers):
        """Name each value that was learned with something else than what is used."""
        used = {one.name: one for c in choices for one in (c.report, *c.take_off)}
        now = {one.of: one.name for one in used.values()}
        found = []
        for one in used.values():
            for held in (self._entries[name] for name in one.held):
                # The map of another day differs, and is meant to.
                if self._entries[held.of].still and held.name not in used:
                    here = f"{held.of} is {now.get(held.of, 'not read')} here"
                    found.append(f"{one.name} was learned with {held.name}, and {here}")
            for reader in one.readers:
                if reader not in readers:
                    here = f"readers here are {list(readers)}"
                    found.append(f"{one.name} was learned with {reader!r}, and {here}")
        return found


def what_changed(old: dict, new: dict) -> list[str]:
    """Return one line for each value that differs between two records.

    Args:
        old: What :meth:`Reading.record` returned, or what ``json`` read back.
        new: The other one.
    """
    lines = []
    for key in old | new:
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            lines += [f"{key} > {line}" for line in what_changed(a, b)]
        elif a != b:
            lines.append(f"{key}: {a} -> {b}")
    return lines


def _compare(report, others, distance, unit):
    """Say how far a report lies from its neighbors, and whether it is the odd one."""
    near = {one.taken: one for one in others if one.includes == report.includes}
    near = [near[t] for t in sorted(near, key=lambda t: abs(t - report.taken))]
    near = [one for one in near if one.taken != report.taken][:_NEIGHBORS]
    if len(near) < _NEIGHBORS:
        return f"not compared: neighbors allowed {len(near)} of {_NEIGHBORS}", False
    its = [distance(report, one) for one in near]
    theirs = [distance(*pair) for pair in combinations(near, 2)]
    nearest, widest = min(its), max(theirs)
    text = f"{nearest:.2g} {unit} or more from its {_NEIGHBORS} neighbors in time"
    text = f"{text}, which lie {widest:.2g} {unit} or less from each other"
    return text, nearest > widest


def _once(choices, field):
    return list(dict.fromkeys(text for c in choices for text in getattr(c, field)))


def _plain(star):
    """Return the name of a star without spaces, dashes and capitals."""
    return "".join(c for c in star.casefold() if c.isalnum() or c == "+")


def _instant(exposure):
    """Return the start of an exposure, on whatever time scale: 70 s off at most."""
    if exposure.start is None:
        raise ValueError(
            f"the exposure {exposure.identity!r} has no date: give a start"
        )
    days = exposure.start.days_between(Epoch(MJD_ZERO_JD, 0.0, exposure.start.scale))
    return datetime(1858, 11, 17, tzinfo=UTC) + timedelta(days=days)


def _ago(gap):
    hours = gap.total_seconds() / 3600
    size = f"{abs(hours):.1f} h" if abs(hours) < 100 else f"{abs(hours) / 24:.0f} days"
    return f"{size} {'after' if hours > 0 else 'before'} the start"
