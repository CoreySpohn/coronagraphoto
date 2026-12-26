"""Which report an exposure takes, and what a logbook refuses."""

import json
import re
import warnings
from dataclasses import replace

import pytest
from hwoutils.epoch import as_time, read_date
from optixstuff import FramePlan, Pointing

from coronagraphoto.exposure import Exposure
from coronagraphoto.logbook import Logbook, what_changed


def table(kind, name, **fields):
    """Write one entry. Days are those of March 2027, and ``04T08`` has an hour too."""
    lines = [f"[[{kind}]]", f"name = {json.dumps(name)}"]
    for key, value in fields.items():
        if key == "taken":
            value = f"2027-03-{value}T00:00:00Z"
        elif key == "known":
            value = f"2027-03-{value}"
        else:
            value = json.dumps(value)
        lines.append(f"{key} = {value}")
    text = "\n".join(lines) + "\n"
    return re.sub(r'"(\d\dT\d\d)"', r"2027-03-\1:00:00Z", text)


def report(name, of, taken, known=None, **fields):
    """Write a report whose file and checksum follow from its name."""
    known = known or taken
    files = {"file": f"{name}.fits", "sha256": f"sum of {name}"}
    return table("report", name, of=of, taken=taken, known=known, **files | fields)


FIRST = {"includes": ["sensor 1"]}
LEARNED = {"taught_by": ["HD 1"], "held": ["map 02", "own 1"], "readers": ["reader 1"]}
BOOK = "\n".join(
    [
        table("part", "mirror", unit="nm", still=False),
        table("part", "sensor 1", unit="nm", still=True),
        table("part", "sensor 2", unit="nm", still=True),
        table("part", "camera", unit="nm", still=True),
        table("part", "flat", unit="1", still=True),
        report("map 02", "mirror", "02", **FIRST),
        report("map 04", "mirror", "04", **FIRST),
        report("map 06", "mirror", "06", **FIRST),
        report("map 08", "mirror", "08", **FIRST),
        report("map 10", "mirror", "10", **FIRST),
        report("map 20", "mirror", "20", includes=["sensor 2"]),
        report("own 1", "sensor 1", "01"),
        report("camera 1", "camera", "02", "03", **LEARNED),
        report("flat 1", "flat", "01"),
    ]
)
HIT = table("event", "hit", of="mirror", between=["map 04", "map 06"], known="06")


@pytest.fixture
def logbook(tmp_path):
    """Return a function that reads the made-up logbook with more entries at its end."""

    def read(*more):
        path = tmp_path / "logbook.toml"
        path.write_text("\n".join([BOOK, *more]))
        return Logbook.from_toml(path)

    return read


def seen(start, target="HD 2", name="a"):
    """Return an exposure that starts at a day and an hour of March 2027."""
    return Exposure(
        name,
        target=target,
        instrument="camera",
        start=f"2027-03-{start}:00:00Z",
        pointing=Pointing(0.0),
        plan=FramePlan(1.0, 1),
    )


def test_the_nearest_map_on_the_same_side_of_an_event(logbook):
    """Fails if a map is taken from across a hit, or only maps from before are taken.

    Or if nobody is told that a hit may lie between an exposure and its map.
    """
    log = logbook(HIT)
    before, after = seen("03T20", name="before"), seen("06T01", name="after")
    reading = log.read([before, after], ["mirror"])
    one = reading["before", "mirror"]
    assert one.report.name == "map 04"  # it was taken 4 h later
    assert [r.name for r in one.take_off] == ["own 1"]
    assert one.rejected["map 06"] == "52.0 h after the start, on the other side of hit"
    # At 6 March, 1 h, map 04 is only 49 h away and lies across the hit.
    two = reading["after", "mirror"]
    assert two.report.name == "map 06"
    assert list(two.rejected) == ["map 08", "map 04", "map 10", "map 02", "map 20"]
    assert "hit" in two.rejected["map 04"]
    assert "hit" not in two.rejected["map 08"]
    with pytest.warns(UserWarning, match="whether hit came between map 04"):
        inside = log.read([seen("04T10")], ["mirror"])
    assert "WARNING: nobody knows whether hit" in str(inside)
    timed = table("event", "hit", of="mirror", between=["04T08", "04T09"], known="06")
    reading = logbook(timed).read([seen("04T10")], ["mirror"])
    assert reading["a", "mirror"].report.name == "map 06"
    middle = table(
        "event", "shift", of="mirror", between=["03T00", "05T00"], known="06"
    )
    visits = [seen("01T00", name="early"), seen("25T00", name="late")]
    with pytest.warns(UserWarning) as told:
        same = logbook(middle).read(visits, ["mirror"], use=["map 04"])
    assert len(told) == 2
    for name, warning in zip(("early", "late"), told, strict=True):
        assert name in str(warning.message) and "shift" in str(warning.message)
    early, late = str(same).split("late, mirror:")
    assert "early, mirror:" in early and "72.0 h after" in early
    assert "on the other side of shift" in early.split("not map 06:")[1].splitlines()[0]
    assert "21 days before" in late
    assert "on the other side" not in late.split("not map 06:")[1].splitlines()[0]


def test_one_instant_on_every_clock(logbook):
    """Fails if an exposure changes sides when its time scale changes."""
    hit = HIT.replace(
        '"map 04", "map 06"', "2027-03-03T00:00:10Z, 2027-03-03T00:00:20Z"
    )
    utc = as_time(seen("03T00").start)
    visits = [
        replace(seen("03T00", name=s), start=getattr(utc, s))
        for s in ("utc", "tai", "tt", "tdb", "tcb")
    ]
    assert [c.report.name for c in logbook(hit).read(visits, ["mirror"]).choices] == [
        "map 02"
    ] * 5
    # On a positive leap day 18:00:00 is three quarters of a second
    # later than the time inferred from a uniform 86400-second day.
    leap = HIT.replace(
        '"map 04", "map 06"', "2016-12-31T17:59:59.5Z, 2016-12-31T18:00:00Z"
    )
    earlier = report("before", "mirror", "01").replace("2027-03-01", "2016-12-31")
    night = replace(seen("03T00"), start="2016-12-31T18:00:00Z")
    choice = logbook(earlier, leap).read([night], ["mirror"])["a", "mirror"]
    assert choice.report.name == "map 02"
    assert "other side" in choice.rejected["before"]


def test_an_event_during_collection(logbook):
    """Fails if a hit during a long frame or a later frame is silent."""
    hit = HIT.replace(
        '"map 04", "map 06"', "2027-03-02T12:00:10Z, 2027-03-02T12:00:20Z"
    )
    log = logbook(hit)
    same = table("event", "hit", of="mirror", between=["01T00", "03T00"], known="03")
    with pytest.warns(UserWarning, match=r"hit.*during"):
        coincident = logbook(same).read([seen("02T00")], ["mirror"])["a", "mirror"]
    assert coincident.reason.endswith("at the start")
    assert "between" not in coincident.warnings[0]
    short = seen("02T12")
    assert not log.read([short], ["mirror"])["a", "mirror"].warnings
    for plan in (FramePlan(120.0, 1), FramePlan(5.0, 3)):
        with pytest.warns(UserWarning, match=r"a: .*hit.*during"):
            reading = log.read([replace(short, plan=plan)], ["mirror"])
        assert reading["a", "mirror"].report.name == "map 02"
        assert "during" in reading["a", "mirror"].warnings[0]


def test_a_moved_sensor_is_named_until_somebody_reports_it(logbook):
    """Fails if what came along with a map is forgotten, or that of another sensor used.

    Or if a value that was learned with the first sensor is used behind the second.
    """
    moved = seen("20T05")
    with pytest.warns(UserWarning, match="Nobody has reported sensor 2"):
        reading = logbook().read([moved], ["mirror"])
    assert str(reading).startswith("MISSING: a: map 20 includes sensor 2.")
    assert reading["a", "mirror"].take_off == ()
    log = logbook(report("own 2", "sensor 2", "25"))
    choice = log.read([moved], ["mirror"])["a", "mirror"]
    assert [r.name for r in choice.take_off] == ["own 2"]
    with pytest.raises(ValueError, match="camera 1 was learned with own 1"):
        log.read([moved], ["mirror", "camera"], readers=["reader 1"])
    extra = logbook(
        report("own 2", "sensor 2", "25"),
        report("aux", "flat", "02", replaces=["flat 1"], **FIRST),
    )
    for part in ("sensor 1", "flat"):
        with pytest.raises(
            ValueError, match=r"camera 1 was learned with own 1.*mirror"
        ):
            extra.read([moved], ["mirror", "camera", part], readers=["reader 1"])


def test_what_comes_off_is_that_of_the_day_of_the_map(logbook):
    """Fails if a sensor that was cleaned between map and exposure is mixed up.

    Or if something is taken off that would bring in another part.
    """
    cleaned = table(
        "event", "cleaned", of="sensor 1", between=["02T06", "02T12"], known="02"
    )
    later = report("own 1, clean", "sensor 1", "03")
    both = report("both", "sensor 1", "01", includes=["sensor 2"])
    log = logbook(cleaned, later, both)
    with pytest.raises(ValueError, match=r"both.*includes.*sensor 2"):
        log.read([seen("02T20")], ["mirror"], use=["both"])
    with pytest.raises(ValueError, match=r"own 1, clean.*other side of cleaned"):
        log.read([seen("02T20")], ["mirror"], use=["own 1, clean"])
    mixed = report("mixed", "sensor 2", "02", includes=["flat"])
    with pytest.warns(UserWarning, match="No report of sensor 2 stands alone"):
        missing = logbook(mixed).read([seen("20T00")], ["mirror"])
    assert missing["a", "mirror"].missing
    old, new = seen("02T20", name="old map"), seen("03T20", name="new map")
    reading = log.read([old, new], ["mirror"])
    for exposure, piece in (("old map", "own 1"), ("new map", "own 1, clean")):
        assert [r.name for r in reading[exposure, "mirror"].take_off] == [piece]


def test_a_star_does_not_judge_what_it_taught(logbook):
    """Fails if a taught value comes back under another spelling, or in a joint fit.

    Or through a value that was learned while it was held, or if two reports that hold
    each other are followed for ever.
    """
    sky = logbook(report("north", "sensor 2", "01", taught_by=["J1234+56"]))
    south = sky.read([seen("02T00", "J1234-56")], ["sensor 2"])
    assert south["a", "sensor 2"].report.name == "north"
    with pytest.raises(ValueError, match="taught by J1234"):
        sky.read([seen("02T00", "j1234+56")], ["sensor 2"])
    second = {"taught_by": ["HD 3"], "held": ["camera 1"]}
    log = logbook(report("flat 2", "flat", "05", replaces=["flat 1"], **second))
    parts, readers = ["mirror", "camera", "flat"], ["reader 1"]
    reading = log.read([seen("03T01")], parts, readers=readers)
    assert reading["a", "camera"].report.name == "camera 1"
    other = seen("09T01", "hd-1", "b")
    with pytest.raises(ValueError) as refused:
        log.read([seen("03T01"), other], parts, readers=readers)
    lines = str(refused.value).splitlines()
    assert [line.split(":")[0] for line in lines] == ["a", "a", "b", "b"]
    assert "camera 1: taught by HD 1, a star of this fit" in lines[0]
    assert "flat 2: rests on camera 1, taught by HD 1" in lines[1]
    deep = logbook(
        report("via", "flat", "05", held=["camera 1"]),
        report("last", "sensor 2", "06", held=["via"]),
    )
    with pytest.raises(ValueError, match="last: rests on camera 1, taught by HD 1"):
        deep.read([other], ["sensor 2"])
    pair = [
        report("x", "sensor 2", "01", held=["y"]),
        report("y", "sensor 2", "01", held=["x"], taught_by=["HD 1"], replaces=["x"]),
    ]
    loop = logbook(
        report("u", "mirror", "01", held=["v"]), report("v", "mirror", "01", held=["u"])
    )
    assert loop.read([other], ["mirror"], use=["u"])["b", "mirror"].report.name == "u"
    with pytest.raises(ValueError, match="y: taught by HD 1"):
        logbook(*pair).read([other], ["sensor 2"])


def test_a_learned_value_wants_what_it_was_learned_with(logbook):
    """Fails if a value is used with another correction, or another reader of maps."""
    log = logbook(report("own 1b", "sensor 1", "01", "09", replaces=["own 1"]))
    asked = [seen("03T01")], ["mirror", "camera"]
    with pytest.raises(ValueError, match="with own 1, and sensor 1 is own 1b here"):
        log.read(*asked, readers=["reader 1"])
    earlier = log.known_by("2027-03-08")
    assert earlier.read(*asked, readers=["reader 1"])["a", "camera"]
    with pytest.raises(ValueError, match=r"'reader 1', and readers here are \['r 2'\]"):
        earlier.read(*asked, readers=["r 2"])

    old = report("old", "mirror", "02", held=["flat 1"], readers=["map reader"])
    trained = report("trained", "sensor 2", "03", held=["old"])
    flight = report("flight", "flat", "04", replaces=["flat 1"])
    chain = logbook(old, trained, flight)
    with pytest.raises(ValueError) as wrong:
        chain.read([seen("08T01")], ["sensor 2", "mirror", "flat"])
    assert "map reader" in str(wrong.value) and "flat 1" in str(wrong.value)


def test_a_wandering_correction_must_still_match(logbook):
    """Fails if changing a subtraction leaves a learned value valid."""
    log = logbook(
        table("part", "bias", unit="nm", still=False),
        report("dark", "bias", "01"),
        report("closer", "bias", "03", "08"),
        report("raw", "mirror", "04", includes=["bias"]),
        report("fit", "sensor 2", "05", held=["raw", "dark"]),
    )
    ask = [seen("06T00")], ["mirror", "sensor 2"]
    early = log.known_by("2027-03-05").read(*ask, use=["raw"])
    assert early["a", "mirror"].take_off[0].name == "dark"
    with pytest.raises(ValueError, match=r"dark.*closer"):
        log.read(*ask, use=["raw"])
    restored = log.read(*ask, use=["raw", "dark"])
    assert restored["a", "mirror"].take_off[0].name == "dark"


def test_replaced_measurements_behind_a_fit(logbook):
    """Fails if a reprocessing silently changes the basis of an earlier fit."""
    log = logbook(
        report("new", "mirror", "02", "05", replaces=["map 02"], **FIRST),
        report("final", "mirror", "02", "07", replaces=["new"], **FIRST),
    )
    ask = [seen("02T01")], ["mirror", "camera"]
    before = log.known_by("2027-03-04").read(*ask, readers=["reader 1"])
    assert not before["a", "camera"].warnings
    with pytest.warns(UserWarning, match=r"map 02.*replaced by new"):
        later = log.read(*ask, readers=["reader 1"])
    assert later["a", "mirror"].report.name == "final"
    assert later["a", "camera"].warnings


def test_shared_ancestors_count_once(logbook):
    """Fails if a shared input gets checked again for each path to it."""

    class Teachers(tuple):
        checks = 0

        def __iter__(self):
            Teachers.checks += 1
            return super().__iter__()

    log = logbook(
        report("left", "mirror", "03", held=["map 02"]),
        report("right", "mirror", "03", held=["map 02"]),
        report("top", "sensor 2", "04", held=["left", "right"]),
    )
    rows = tuple(
        replace(r, taught_by=Teachers()) if r.name == "map 02" else r
        for r in log.reports
    )
    replace(log, reports=rows).read([seen("04T00")], ["sensor 2"])
    assert Teachers.checks == 1


def test_two_flats_are_not_chosen_by_the_logbook(logbook):
    """Fails if one of two valid reports is taken in silence, or an old fit is lost.

    Or if a report that somebody named is quietly exchanged for one that is allowed.
    """
    for part, alternative in (("flat", "flat 1"), ("mirror", "map 02")):
        mismatch = logbook(report("new", part, "03", readers=["reader 2"]))
        with pytest.raises(ValueError, match=f"with these readers.*{alternative}"):
            mismatch.read([seen("03T01")], [part])
        ok = mismatch.read([seen("03T01")], [part], use=[alternative])
        assert ok["a", part].report.name == alternative
    log = logbook(report("flat 2", "flat", "01", "09"), HIT)
    asked = [seen("03T01")], ["flat"]
    with pytest.raises(ValueError, match="flat has rivals"):
        log.read(*asked)
    assert log.read(*asked, use=["flat 2"])["a", "flat"].reason.startswith("named")
    # A forecast knows no later entry. No clock knows the leap seconds of 2041.
    far = Exposure(
        "far",
        target="HD 2",
        instrument="camera",
        start=read_date("2041-03-01T06:00:00", scale="tdb"),
        pointing=Pointing(0.0),
        plan=FramePlan(1.0, 1),
    )
    edge = HIT.replace(
        '"map 04", "map 06"', "2041-03-01T05:58:45Z, 2041-03-01T05:58:47Z"
    )
    with pytest.warns(UserWarning, match=r"far.*nobody knows.*hit"):
        logbook(edge).read([far], ["mirror"], use=["map 08"])
    earlier = log.known_by("2027-03-08").known_by("2027-03-10")
    reading = earlier.read([far], ["flat", "mirror"])
    assert reading.record()["known_by"] == "2027-03-08"
    assert reading["far", "flat"].report.name == "flat 1"
    assert reading["far", "mirror"].report.name == "map 08"
    with pytest.raises(ValueError, match="map 06: on the other side of hit"):
        log.read([seen("03T01")], ["mirror"], use=["map 06"])
    twice = logbook(report("map 04, again", "mirror", "04", "30", **FIRST))
    with pytest.raises(ValueError, match="mirror has rivals"):
        twice.read([seen("04T01")], ["mirror"])
    with pytest.raises(ValueError, match=r"rivals.*map 02.*map 04"):
        log.read([seen("03T00")], ["mirror"])
    drift = logbook(
        table("part", "bias", unit="nm", still=False),
        report("left", "bias", "01"),
        report("right", "bias", "03"),
        report("mixed", "sensor 2", "02", includes=["bias"]),
    )
    with pytest.raises(ValueError, match=r"rivals.*left.*right"):
        drift.read([far], ["sensor 2"])
    chosen = drift.read([far], ["sensor 2"], use=["right"])
    assert chosen["far", "sensor 2"].take_off[0].name == "right"


def test_the_odd_map_is_named(logbook):
    """Fails if a map far from its neighbors passes, or if a good one is suspected.

    A map through another sensor is no neighbor, since it differs by the two sensors.
    """
    nm = {"map 02": 1.0, "map 04": 2.0, "map 06": 9.0, "map 08": 1.5, "map 10": 2.5}

    def distance(one, other):
        return abs(nm[one.name] - nm[other.name])

    log = logbook()
    with pytest.warns(UserWarning, match="map 06 may be a bad one: 6.5 nm or more"):
        log.read([seen("06T01")], ["mirror"], distance=distance)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fine = log.read([seen("04T01")], ["mirror"], distance=distance)
    # map 08 differs by 0.5 nm, and map 06 is 8 nm from map 02.
    assert "0.5 nm or more" in fine["a", "mirror"].reason
    assert "8 nm or less" in fine["a", "mirror"].reason
    with pytest.warns(UserWarning, match="Nobody has reported sensor 2"):
        alone = log.read([seen("19T01")], ["mirror"], distance=distance)
    assert "neighbors allowed 0 of 3" in alone["a", "mirror"].reason
    rival = report("alternate", "mirror", "08", **FIRST)
    nm["alternate"] = 9.0
    resolved = logbook(rival)
    with pytest.warns(UserWarning, match=r"map 06.*6.5 nm.*hint"):
        chosen = resolved.read(
            [seen("06T01")], ["mirror"], distance=distance, use=["map 06", "map 08"]
        )
    assert "map 08" in chosen["a", "mirror"].reason
    assert "alternate" not in chosen["a", "mirror"].reason


def test_only_maps_with_the_same_correction_count(logbook):
    """Fails if changing the sensor correction makes a good mirror look bad."""

    def distance(a, b):
        return abs(a.value - b.value)

    for still in (True, False):
        entries = [
            table("part", "drift", unit="nm", still=False),
            table("part", "bias", unit="nm", still=still),
            table("report", "zero", of="bias", taken="01", known="01", value=0),
            table("report", "ten", of="bias", taken="05", known="05", value=10),
        ]
        if still:
            entries.append(
                table(
                    "event", "reset", of="bias", between=["02T00", "05T00"], known="05"
                )
            )
        maps = [
            table(
                "report",
                day,
                of="drift",
                taken=day,
                known=day,
                includes=["bias"],
                value=0 if day == "02" else 10,
            )
            for day in ("02", "05", "06", "07")
        ]
        log = logbook(*entries, *maps)
        choice = log.read([seen("02T00")], ["drift"], distance=distance)["a", "drift"]
        assert choice.take_off[0].name == "zero"
        assert "neighbors allowed 0 of 3" in choice.reason


def test_a_map_cannot_be_compared_across_a_hit(logbook):
    """Fails if an uncertain visit allows comparison across a definite hit."""
    with pytest.warns(UserWarning, match="whether hit"):
        reading = logbook(HIT).read(
            [seen("04T10")], ["mirror"], distance=lambda a, b: 0
        )
    assert "neighbors allowed 1 of 3" in reading["a", "mirror"].reason


def test_the_record_tells_two_fits_apart(logbook):
    """Fails if a record is no JSON, or lacks a checksum or a change of a choice."""
    modes = table(
        "report", "modes", of="flat", taken="02", known="02", value=[1.25, -0.5]
    )
    log = logbook(modes)
    exposures = [seen("03T01", name="a"), seen("03T02", name="b")]

    def record(visit):
        return log.read([visit], ["flat"], use=["modes"]).record()

    same = record(exposures[0])
    assert same["used"]["modes"] == [1.25, -0.5]
    assert what_changed(same, json.loads(json.dumps(same))) == []
    assert any("target" in x for x in what_changed(same, record(seen("03T01", "HD 3"))))
    assert any("start" in x for x in what_changed(same, record(seen("03T02"))))
    assert same["visits"]["a"]["start"]["scale"] == "utc"
    old, new = (
        log.read(exposures, ["mirror"], use=use).record() for use in ([], ["map 02"])
    )
    assert json.loads(json.dumps(old)) == old
    assert old["used"]["map 04"] == ["map 04.fits", "sum of map 04"]
    assert what_changed(old, old) == []
    changes = what_changed(old, new)
    assert "exposures > a > mirror > report: map 04 -> map 02" in changes
    assert "use: [] -> ['map 02']" in changes
    with pytest.raises(ValueError, match="the same identity"):
        log.read([exposures[0], exposures[0]], ["mirror"])


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        (report("x", "flat", "02", taught_by="HD 1"), "x.*taught_by"),
        (report("x", "flat", "02", readers=[1]), "x.*readers"),
        (table("part", "x", unit="nm", still="false"), "x.*still"),
        (HIT.replace('["map 04", "map 06"]', '"map 04"'), "hit.*between"),
        (HIT.replace('"map 04"', "2027-03-04T08:00:00"), "hit.*between"),
        (HIT.replace("2027-03-06", '"2027-03-06"'), "hit.*known"),
        (report("x", "flat", "02").replace("00Z", "00"), "x.*taken"),
        (
            HIT.replace("known = 2027-03-06", "known = 2027-03-05"),
            "hit.*between.*map 06",
        ),
        (report("x", "flat", "02", held=["map 04"]), "x.*held.*map 04"),
        (report("x", "mirror", "02", replaces=["map 04"]), "x.*replaces.*map 04"),
        (report("x", "flat", "02", replaces=["map 02"]), "x.*replaces.*map 02.*mirror"),
        (report("x", "mirror", "02", includes=["flat", "flat"]), "x.*includes"),
        (table("report", "x", of="flat", takn="02"), "report x: .*takn"),
        (report("x", "flap", "02"), "there is no part 'flap'"),
        (report("x", "flat", "02", held=["mirror"]), "there is no report 'mirror'"),
        (report("map 02", "flat", "02"), "the same name"),
        (report("x", "flat", "02").replace("T00:00:00Z", ""), "time in UTC"),
        (report("x", "flat", "02", sha256=""), "file with its sha256"),
        (HIT.replace('"map 04", "map 06"', '"map 06", "map 04"'), "before it begins"),
    ],
)
def test_a_slip_in_the_file_is_refused(logbook, entry, message):
    """Fails if a slip of the pen would change in silence what a fit takes."""
    with pytest.raises(ValueError, match=message):
        logbook(entry)
