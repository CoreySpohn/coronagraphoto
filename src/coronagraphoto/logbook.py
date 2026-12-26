"""An append-only log of measurements, events and the choices for each exposure."""

import tomllib
import warnings
from collections.abc import Callable, Iterable
from dataclasses import KW_ONLY, asdict, dataclass, replace
from datetime import date, datetime, timedelta
from functools import cache, cached_property
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

from astropy.time import Time
from hwoutils.epoch import as_time
from hwoutils.provenance import file_sha256

from coronagraphoto.exposure import Exposure

__all__ = ["Choice", "Event", "Logbook", "Part", "Reading", "Report", "what_changed"]

_NEIGHBORS = 3
_SHOWN = 6  # reports beside the chosen one that a reading names


class _NoneAllowed(ValueError):
    """No report of a part may be taken."""


@dataclass(frozen=True)
class Part:
    """A still part holds until an event. Otherwise the nearest report wins."""

    name: str
    unit: str
    still: bool
    about: str = ""


@dataclass(frozen=True, eq=False)
class Report:
    """A value or file for part ``of``, measured at ``taken``, published on ``known``.

    List parts to subtract in ``includes``. For a learned value give every star
    alias in ``taught_by``, versioned ``readers``, and all reports in ``held``
    together with their corrections. Use ``replaces`` to retire older reports.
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

    @cached_property
    def _time(self):
        return _tai(self.taken)


@dataclass(frozen=True)
class Event:
    """A change between two reports or zoned times, published on day ``known``."""

    name: str
    of: str
    between: tuple[str | datetime, str | datetime]
    known: date
    about: str = ""


@dataclass(frozen=True)
class Choice:
    """Check ``missing`` before subtracting standalone corrections at the map date."""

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
    """Print before a fit. Look up a choice with ``reading["visit 1", "mirror"]``."""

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
        lines = [f"MISSING: {c.exposure}: {m}" for c in self.choices for m in c.missing]
        for c in self.choices:
            lines.append(f"{c.exposure}, {c.part}: {c.report.name}, {c.reason}")
            lines += [f"    take off {one.name}" for one in c.take_off]
            lines += [f"    WARNING: {text}" for text in c.warnings]
            lines += [f"    not {name}: {why}" for name, why in c.rejected.items()]
        return "\n".join(lines)


class _History(NamedTuple):
    veto: str
    roles: list[tuple[str | None, Report]]
    missing: list[str]
    warnings: list[str]


@dataclass(frozen=True)
class Logbook:
    """Entries of one observatory, optionally limited to those known by ``until``."""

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
                        link = f"{entry.name} {field} {name}"
                        if field == "replaces" and other.of != entry.of:
                            raise ValueError(f"{link} of another part, {other.of}")
                        if other.known > entry.known:
                            raise ValueError(f"{link}, known only on {other.known}")
        for event, (first, last) in self._bounds.items():
            if first > last:
                raise ValueError(f"{event.name} ends before it begins")

    @classmethod
    def from_toml(cls, path: str | Path) -> "Logbook":
        """Read TOML arrays of tables named part, report and event."""
        kinds = {"part": Part, "report": Report, "event": Event}
        entries = {kind: [] for kind in kinds}
        lists = {"includes", "held", "replaces", "readers", "taught_by", "between"}
        for kind, rows in tomllib.loads(Path(path).read_text(encoding="utf-8")).items():
            for row in rows:
                try:
                    for key in lists.intersection(row):
                        names = row[key]
                        if not isinstance(names, list):
                            raise ValueError(f"{key} needs a list")
                        if key == "between" and len(names) != 2:
                            raise ValueError("between needs two bounds")
                        for n in names:
                            if key == "between" and getattr(n, "tzinfo", None):
                                continue
                            if not isinstance(n, str):
                                raise ValueError(f"invalid {key} entry {n!r}")
                        row[key] = tuple(names)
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
        """Choose reports for ``parts`` at each dated exposure of a fit.

        Give all exposures together. Their stars veto what they taught throughout
        the fit. Each exposure must use the still reports and the corrections
        held during learning in their original roles. A fit reads with one version
        of each reader. List those versions in ``readers`` and settle rivals with
        report names in ``use``. Inconsistent or ambiguous choices raise ValueError.

        Selection uses the start. Check event warnings through the live time
        stated by the frames. Gaps for detector reads are unknown here.
        Optional ``distance`` compares two reports in units of their part.
        Missing corrections and warnings also produce Python warnings.
        """
        use, readers, exposures = list(use), list(readers), list(exposures)
        for name in use:
            self._entry(name, Report)
        stars = {_plain(exposure.target) for exposure in exposures}
        replaced = {n: one.name for one in self.reports for n in one.replaces}
        history = cache(lambda r: self._history(r, stars, readers, replaced))
        distance = None if distance is None else cache(distance)
        parts, visits, choices, refused = list(parts), {}, [], []
        for exposure in exposures:
            name, at = exposure.identity, _instant(exposure)
            if name in visits:
                raise ValueError(f"two exposures have the same identity: {name}")
            visits[name] = {"target": exposure.target, "start": asdict(exposure.start)}
            mine, errors = [], []
            for part in parts:
                try:
                    mine.append(self._choose(name, at, part, history, use, distance))
                except ValueError as error:
                    errors.append(str(error))
            now = {(None, c.part): c.report for c in mine}
            now.update({(c.part, p.of): p for c in mine for p in c.take_off})
            for one in now.values():
                errors.extend(history(one).missing)
                for parent, held in history(one).roles:
                    current = now.get((parent, held.of))
                    if current is not held:
                        here = current.name if current else "not read"
                        role = f" on {parent}" if parent else ""
                        errors.append(
                            f"{one.name} was learned with {held.name}, "
                            f"and {held.of} is {here} here{role}"
                        )
            refused.extend(f"{name}: {error}" for error in errors)
            choices += mine
        if refused:
            raise ValueError("\n".join(dict.fromkeys(refused)))
        for c in choices:
            for text in (*c.missing, *c.warnings):
                warnings.warn(f"{c.exposure}: {text}", stacklevel=2)
        cutoff = self.until and self.until.isoformat()
        asked = {"logbook": self.sha256, "visits": visits, "known_by": cutoff}
        return Reading(tuple(choices), dict(asked, use=use, readers=readers))

    @cached_property
    def _entries(self):
        return {one.name: one for one in (*self.parts, *self.reports, *self.events)}

    def _entry(self, name, kind):
        entry = self._entries.get(name)
        if not isinstance(entry, kind):
            raise ValueError(f"there is no {kind.__name__.lower()} {name!r}")
        return entry

    def _choose(self, name, instant, part, history, use, distance):
        when, what = instant[0], self._entry(part, Part)
        report, others, warned = self._pick(part, instant, history, use)
        why = "named in use" if report.name in use else "the nearest"
        why = f"{why}, {_ago(report._time - when)}"
        if what.still and report.name not in use:
            why = "the only one"

        def correction(p, t):
            return self._pick(p, (t,), history, use, alone=True)

        take_off, missing = [], []
        for other in report.includes:
            try:
                piece, _, notes = correction(other, report._time)
                warned += notes
                take_off.append(piece)
            except _NoneAllowed as nothing:
                missing.append(f"{report.name} includes {other}. {nothing}")
        if distance is not None and not what.still:
            peers = {} if missing else others
            text, is_odd = self._compare(
                report, peers, take_off, correction, use, distance
            )
            why = f"{why}, {text}"
            if is_odd:
                warned.append(f"{report.name} may be a bad one: {text} (a hint)")
        rejected = {
            one.name: f"{_ago(one._time - when)}{reason and ', '}{reason}"
            for one, reason in list(others.items())[:_SHOWN]
        }
        lists = map(tuple, (take_off, missing, warned))
        return Choice(name, part, report, why, *lists, rejected)

    def _pick(self, part, instant, history, use, *, alone=False):
        still = self._entries[part].still
        gaps = {r: abs(r._time - instant[0]) for r in self.reports if r.of == part}
        every = sorted(gaps, key=lambda r: (gaps[r], r._time))
        why_not, warnings = {}, {}
        for one in every:
            reason, warnings[one] = self._events(one, *instant)
            reason = history(one).veto or reason
            if alone and one.includes:
                reason = f"includes {', '.join(one.includes)}"
            if alone and reason and one.name in use:
                raise ValueError(f"Cannot subtract {one.name}: {reason}")
            why_not[one] = reason
        wanted = _wanted(every, use)
        good = [one for one in wanted if not why_not[one]]
        if not good:
            if not every:
                raise _NoneAllowed(f"Nobody has reported {part}")
            if alone and all(one.includes for one in every):
                raise _NoneAllowed(f"No report of {part} stands alone")
            why = "; ".join(f"{one.name}: {why_not[one]}" for one in wanted[:_SHOWN])
            raise _NoneAllowed(f"No report of {part} is allowed ({why})")
        equal = [one.name for one in good if still or gaps[one] == gaps[good[0]]]
        if len(equal) > 1 or history(good[0]).missing:
            compatible = [
                r.name for r in every if not why_not[r] and not history(r).missing
            ]
            hint = f"with these readers: {compatible}"
            if len(equal) > 1:
                raise ValueError(f"{part} has rivals, name one in use: {equal}, {hint}")
            if compatible:
                raise ValueError(", ".join([*history(good[0]).missing, hint]))
        chosen = good[0]
        del why_not[chosen]
        return chosen, why_not, warnings[chosen] + history(chosen).warnings

    def _compare(self, report, others, corrections, correction, use, distance):
        dates, near, corrections = {}, [], set(corrections)
        for one in others:
            if one._time != report._time:
                dates.setdefault(one._time, []).append(one)
        for t in sorted(dates, key=lambda t: abs(t - report._time)):
            good = [r for r in _wanted(dates[t], use) if not others[r]]
            if len(good) != 1 or any(self._events(good[0], report._time)):
                continue
            try:
                pieces = {correction(p, t)[0] for p in good[0].includes}
            except ValueError:
                continue
            if pieces == corrections:
                near.append(good[0])
                if len(near) == _NEIGHBORS:
                    break
        if len(near) < _NEIGHBORS:
            return f"not compared: neighbors allowed {len(near)} of {_NEIGHBORS}", False
        nearest = min(distance(report, r) for r in near)
        widest = max(distance(*pair) for pair in combinations(near, 2))
        names = ", ".join(r.name for r in near)
        unit = self._entries[report.of].unit
        text = f"{nearest:.2g} {unit} or more from {names}"
        return f"{text}, {widest:.2g} {unit} or less apart", nearest > widest

    def _history(self, report, stars, readers, replaced):
        """Visit each report once. A correction belongs to the map it came off."""
        todo, seen = [report], {report}
        roles, missing, notes = [], [], []
        veto = f"replaced by {replaced[report.name]}" if report.name in replaced else ""
        for one in todo:
            if one is not report and one.name in replaced:
                notes.append(f"{one.name} was replaced by {replaced[one.name]}")
            for star in one.taught_by:
                if not veto and _plain(star) in stars:
                    via = "" if one is report else f"rests on {one.name}, "
                    veto = f"{via}taught by {star}, a star of this fit"
            for reader in one.readers:
                if reader not in readers:
                    why = f"{one.name} was learned with {reader!r}"
                    missing.append(f"{why}, and readers here are {readers}")
            held = [self._entries[n] for n in one.held]
            maps = {}
            for m in held:
                for part in m.includes:
                    maps.setdefault(part, []).append(m.of)
            for piece in held:
                direct = (None,) if self._entries[piece.of].still else ()
                roles.extend((p, piece) for p in maps.get(piece.of, direct))
                if piece not in seen:
                    seen.add(piece)
                    todo.append(piece)
        return _History(veto, roles, missing, notes)

    @cached_property
    def _bounds(self):
        def time(t):
            return self._entries[t]._time if isinstance(t, str) else _tai(t)

        return {e: tuple(map(time, e.between)) for e in self.events}

    def _events(self, report, when, doubt=timedelta(), span=timedelta()):
        notes = []
        for event, (first, last) in self._bounds.items():
            if event.of != report.of:
                continue
            a = (when - doubt >= last) - (when + doubt <= first)
            b = (report._time >= last) - (report._time <= first)
            if a * b < 0:
                return f"on the other side of {event.name}", []
            during = span and when - doubt < last and when + doubt + span > first
            if not a * b and (when != report._time or doubt):
                gap = f"nobody knows whether {event.name} came between {report.name}"
                end = " or during the exposure" if during else ""
                notes.append(f"{gap} and its use{end}")
            elif during:
                notes.append(f"{event.name} falls or may fall during the exposure")
        return "", notes


def what_changed(old: dict, new: dict) -> list[str]:
    """List differences between live or JSON records, one per line."""
    lines = []
    for key in old | new:
        a, b = old.get(key), new.get(key)
        if isinstance(a, dict) and isinstance(b, dict):
            lines += [f"{key} > {line}" for line in what_changed(a, b)]
        elif a != b:
            lines.append(f"{key}: {a} -> {b}")
    return lines


def _wanted(rows, use):
    return [r for r in rows if r.name in use] or rows


def _plain(star):
    return "".join(c for c in star.casefold() if c.isalnum() or c == "+")


def _tai(utc):
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*dubious year.*")
        return Time(utc).tai.to_datetime()


def _instant(exposure):
    """On a forecast with unknown leap seconds, trust UTC only to a day."""
    if exposure.start is None:
        raise ValueError(f"{exposure.identity} has no date: give a start")
    with warnings.catch_warnings(record=True) as doubt:
        warnings.filterwarnings("always", message=".*dubious year.*")
        when = as_time(exposure.start).utc.tai.to_datetime()
    slack = timedelta(seconds=exposure.start_rounded_to_s / 2, days=bool(doubt))
    return when, slack, timedelta(seconds=float(exposure.plan.live_time_s))


def _ago(gap):
    if not gap:
        return "at the start"
    hours = gap / timedelta(hours=1)
    size = f"{abs(hours):.1f} h" if abs(hours) < 100 else f"{abs(hours) / 24:.0f} days"
    return f"{size} {'after' if hours > 0 else 'before'} the start"
