---
file_format: mystnb
kernelspec:
  name: python3
  display_name: Python 3
mystnb:
  execution_mode: force
---

# Keep a logbook of an instrument that changes

A telescope lives for years. Its mirror is measured every few days and is hit by dust in
between, a sensor is moved, a flat field is measured again. A fit of frames from two dates
needs the state of each date.

A file name that somebody types into a script answers "which file". It does not say why this
one, what else is in it, or who must not use it. A **logbook** does. It is a text file to
which people add entries. {class}`~coronagraphoto.logbook.Logbook` reads it, picks the
measurement for each exposure, and says why.

The telescope on this page is made up. The path error of its mirror is 7 nm rms.

```{code-cell} ipython3
import json
import warnings
from pathlib import Path
from tempfile import mkdtemp
from typing import NamedTuple

import hwostyle
import matplotlib.pyplot as plt
import numpy as np
from hwoutils.provenance import file_sha256
from optixstuff import FramePlan, Pointing

from coronagraphoto import Exposure, Logbook
from coronagraphoto.logbook import what_changed

hwostyle.use("light")
folder = Path(mkdtemp())
x, y = np.meshgrid(np.linspace(-1, 1, 32), np.linspace(-1, 1, 32))
noise = np.random.default_rng(0)

mirror_nm = 20 * x * y
dent_nm = 60 * (np.hypot(x - 0.5, y - 0.4) < 0.2)
sensor_nm = {1: 6 * (x**2 - y**2), 2: 6 * x**3}


def measure(name, mirror, sensor, noise_nm=1):
    """Measure the mirror through a sensor and return the checksum."""
    values = mirror + sensor_nm[sensor] + noise.normal(0, noise_nm, x.shape)
    np.save(folder / f"{name}.npy", values)
    return file_sha256(folder / f"{name}.npy")
```

## A map is a sum

Nobody sees the mirror alone. Light goes from the mirror through the optics of a sensor, and
the map that comes out holds the errors of both:

$$\text{map} = \text{mirror} + \text{sensor} + \text{noise}.$$

So the logbook gets two **parts**. The mirror wanders, and the measurement nearest in time
is the best one. The sensor is still: one value holds until something happens to it.

```{code-cell} ipython3
book = folder / "telescope.toml"
book.write_text("""
[[part]]
name = "mirror"
unit = "nm"
still = false
about = "Path error of the mirror. Late light is positive."

[[part]]
name = "sensor 1"
unit = "nm"
still = true
about = "Path error of the optics between the mirror and sensor 1"
""")
```

Each measurement is a **report**. Its `of` field names the part we measured.
The list in `includes` names the other parts whose errors came along with it.
Even a single name needs brackets.

The first map was measured on 1 March. The file became available the next day.
Put the measurement time with its zone in `taken` and the publication day in
`known`. The Z at the end of a time means UTC. Leave the date unquoted so that
the file reader sees a date.

```{code-cell} ipython3
def add(text):
    """Write at the end of the logbook, and read it again."""
    with book.open("a") as file:
        file.write(text)
    return Logbook.from_toml(book)


np.save(folder / "sensor-1.npy", sensor_nm[1])
log = add(f"""
[[report]]
name = "map of 1 March"
of = "mirror"
includes = ["sensor 1"]
taken = 2027-03-01T00:00:00Z
known = 2027-03-02
file = "map-1.npy"
sha256 = "{measure("map-1", mirror_nm, 1)}"
error = "1 nm rms in each cell"

[[report]]
name = "map of 5 March"
of = "mirror"
includes = ["sensor 1"]
taken = 2027-03-05T00:00:00Z
known = 2027-03-06
file = "map-5.npy"
sha256 = "{measure("map-5", mirror_nm + dent_nm, 1)}"
error = "1 nm rms in each cell"

[[report]]
name = "sensor 1 in the laboratory"
of = "sensor 1"
taken = 2026-01-01T00:00:00Z
known = 2026-02-01
file = "sensor-1.npy"
sha256 = "{file_sha256(folder / "sensor-1.npy")}"
""")
```

## What does an exposure get?

A star is observed on 2 March. {meth}`~coronagraphoto.logbook.Logbook.read` takes the
exposures of the fit and the names of the parts that the fit needs. Give each
exposure a distinct name and an explicit `start` with its time scale. A count of
seconds from an unspecified scene epoch cannot locate a visit on this calendar.

```{code-cell} ipython3
def look(name, star, start):
    """Observe one star for ten frames of 100 seconds each."""
    plan, straight = FramePlan(100.0, 10), Pointing(roll_deg=0.0)
    return Exposure(name, target=star, instrument="camera", start=start, pointing=straight, plan=plan)


first = look("first visit", "HD 1", "2027-03-02T12:00:00Z")
reading = log.read([first], ["mirror"])
print(reading)
```

The start of the first frame sets the distances. The map of 1 March is 36 h
away and that of 5 March is 60 h away. We get the first map. At exactly equal
distances, choose one with `use`.

Now look at `take_off`. It gives the sensor report for **the time of the map**.
Suppose the sensor was cleaned on 2 March before the visit. We would still
subtract its error on 1 March. The correction must stand alone. A report that
includes another part would put that part's error into our answer.

Before loading any arrays, check `missing`. An empty sum would leave the
sensor in the mirror. Here we also give the little program that reads the map
a version. Keep this name available to the fit even before it opens a file.

```{code-cell} ipython3
def load(report):
    """Return the values of a report, in nm, if the file is the one that was entered."""
    path = folder / report.file
    if file_sha256(path) != report.sha256:
        raise ValueError(f"{path} is another file")
    return np.load(path)


MAP_READER = "map reader 1"


class Wavefront(NamedTuple):
    path_nm: np.ndarray
    reader: str


def read_map(choice):
    """Return the mirror path alone, with the version that produced it."""
    if choice.missing:
        raise ValueError(" ".join(choice.missing))
    path_nm = load(choice.report) - sum(load(piece) for piece in choice.take_off)
    return Wavefront(path_nm, MAP_READER)


choice = reading["first visit", "mirror"]
wavefront = read_map(choice)
seen_nm = load(choice.report)
found_nm = wavefront.path_nm

fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.0), layout="constrained")
titles = ["Map of 1 March", "Sensor 1", "Mirror = map - sensor"]
maps = [seen_nm, load(choice.take_off[0]), found_nm]
for ax, values, title in zip(axes, maps, titles):
    drawn = ax.imshow(values, origin="lower", cmap="RdBu_r", vmin=-20, vmax=20)
    ax.set(title=title, xticks=[], yticks=[])
fig.colorbar(drawn, ax=axes, label="Path error [nm]")
plt.show()
for name, values in (("map", seen_nm), ("map less sensor", found_nm)):
    print(f"error of the {name}: {np.std(values - mirror_nm):.1f} nm rms")
```

What is left is the noise of the measurement.

## Something hits the mirror

The map of 5 March has a dent that the map of 1 March does not have. Nobody saw it happen. It
is known only that it happened between the two. That is an **event**:

```{code-cell} ipython3
log = add("""
[[event]]
name = "dent"
of = "mirror"
between = ["map of 1 March", "map of 5 March"]
known = 2027-03-06
about = "60 nm deep, a fifth of the mirror wide"
""")

fig, ax = plt.subplots(figsize=(7.5, 1.9), layout="constrained")
ax.axvspan(1, 5, color="0.88")
ax.text(3, 1.32, "the dent came here", ha="center")
ax.plot([1, 5], [1, 1], "o", ms=9, label="Maps")
ax.plot([2.5, 6.5], [0, 0], "*", ms=13, label="Visits of stars")
ax.set(xlabel="Day of March 2027", yticks=[], xlim=(0, 9), ylim=(-0.6, 1.8))
ax.legend(loc="center right")
plt.show()
```

For a star on 6 March the logbook takes the map of 5 March. The dent separates
that visit from the map of 1 March. The first visit lies in the gray interval.
Nobody knows which side it saw. Look at the explanation for each visit and the
Python warning that a script can catch.

```{code-cell} ipython3
second = look("second visit", "HD 2", "2027-03-06T12:00:00Z")
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    reading = log.read([first, second], ["mirror"])
print(reading)
print("\nPython warning:", told[0].message)
```

An event can fall inside an exposure even if it starts before the gray interval.
The logbook checks through the 1,000 seconds of light collection here. If the
detector pauses to read between frames, check the extra time separately. Inspect
the frames on either side of a possible change before fitting one state to them.

Write two zoned times in `between` if the event was known before the maps
were published. Any report you name in an entry must already have been known
on that entry's publication day. For forecasts with unknown leap seconds, the
logbook treats a start within a day of an event boundary as uncertain.

## The sensor moves

In April the mirror is measured through sensor 2. A script that takes the nearest file and
subtracts "the sensor" would now subtract the wrong one. The new map says what it includes:

```{code-cell} ipython3
log = add(f"""
[[part]]
name = "sensor 2"
unit = "nm"
still = true

[[report]]
name = "map of 2 April"
of = "mirror"
includes = ["sensor 2"]
taken = 2027-04-02T00:00:00Z
known = 2027-04-03
file = "map-32.npy"
sha256 = "{measure("map-32", mirror_nm + dent_nm, 2)}"
""")

third = look("third visit", "HD 2", "2027-04-01T12:00:00Z")
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    april = log.read([third], ["mirror"])
print(april)
try:
    read_map(april["third visit", "mirror"])
except ValueError as missing:
    print(missing)
```

The first line names the missing correction. We need a standalone report
for sensor 2 that applies on 2 April. If you name a correction in `use`, the
logbook refuses it if it cannot serve, and tells you why.

## A star teaches a value

The optics of the camera have a path error too, and there is no sensor behind them. So it is
learned from the frames of a bright star, HD 1, with the mirror and sensor 1 held as they
were read. The entry says all of that:

```{code-cell} ipython3
log = add("""
[[part]]
name = "camera"
unit = "nm"
still = true
about = "Astigmatism of the camera"

[[report]]
name = "camera from HD 1"
of = "camera"
taken = 2027-03-02T12:00:00Z
known = 2027-05-01
value = 3.2
error = "0.4 nm"
taught_by = ["HD 1"]
held = ["map of 1 March", "sensor 1 in the laboratory"]
readers = ["map reader 1"]
""")
camera = log.read([second], ["mirror", "camera"], readers=[wavefront.reader])
print(camera)
```

HD 2 can use this camera value. Its map is from another day, as we expect
for a wandering mirror. It still has the same sensor report subtracted.

Give **all** the exposures of a fit in one call. Even one visit to HD 1
rules out this value for the entire fit. The same rule follows every link
through `held`. Supply all the star's aliases in `taught_by`. Spaces, dashes
and case are ignored, and the plus sign in a coordinate name is kept.

```{code-cell} ipython3
try:
    log.read([first, second], ["camera"], readers=[MAP_READER])
except ValueError as refused:
    print(refused)
```

The third visit is refused as well. Its map came through sensor 2, and the value was learned
with sensor 1 taken off. If the entry of sensor 1 is 1 nm too large, the mirror came out 1 nm
too small, and the camera made up for it with 1 nm too much. Behind sensor 1 the two cancel.
Behind sensor 2 only the camera's error is left.

```{code-cell} ipython3
try:
    log.read([third], ["mirror", "camera"], readers=[MAP_READER])
except ValueError as refused:
    print(refused)
```

The logbook checks what was held separately for each exposure. Reading
sensor 1 for another purpose cannot make it the correction for this mirror.
A correction must match even if the sensor wanders. Keep the same reports
for still parts too. A warning names any older measurement in the chain
that has since been replaced.

The programs that read the files matter all the way back through that chain.
A fit uses one version of each reader. Above we had already read a map and
could give `readers=[wavefront.reader]`. Before opening the next file we can
use `readers=[MAP_READER]`. If a reader only returns its version with the
data, read one known example first. Here is what happens after a change.

```{code-cell} ipython3
try:
    log.read([second], ["mirror", "camera"], readers=["map reader 2"])
except ValueError as refused:
    print(refused)
```

## Two values, one choice

A flat field is measured again from other data. The new one need not be better, and the
logbook does not decide that. If two reports of a still part are valid, it asks:

```{code-cell} ipython3
log = add("""
[[part]]
name = "gain"
unit = "electrons per count"
still = true

[[report]]
name = "gain from the laboratory"
of = "gain"
taken = 2026-01-01T00:00:00Z
known = 2026-02-01
value = 1.52

[[report]]
name = "gain from flight"
of = "gain"
taken = 2027-03-20T00:00:00Z
known = 2027-04-10
value = 1.49
""")
try:
    log.read([second], ["gain"])
except ValueError as refused:
    print(refused)
print(log.read([second], ["gain"], use=["gain from flight"]))
```

`use` settles the question for this fit. Suppose that on 11 April we decide
to adopt the flight gain for everyone. A third entry would compete with
both older ones. Name **both** in `replaces`.

```{code-cell} ipython3
log = add("""
[[report]]
name = "adopted gain"
of = "gain"
taken = 2027-03-20T00:00:00Z
known = 2027-04-11
value = 1.49
replaces = ["gain from the laboratory", "gain from flight"]
""")
print(log.read([second], ["gain"]))
```

Now repeat a fit made on 31 March. The flight result was still unpublished,
so the laboratory value wins.

```{code-cell} ipython3
print(log.known_by("2027-03-31").read([second], ["gain"]))
```

Use the same cutoff for a forecast made on that day. Calling `known_by`
again keeps the earlier cutoff. Start from the full book to move it forward.

## Is the map itself a good one?

A measurement can go wrong. Give the logbook a function that loads two
reports and measures how far their values lie apart. For these maps we use
the standard deviation of their difference in nm.

The logbook looks for three neighbors in time around the chosen map.
It checks the event boundaries against the map itself and requires the
same corrections. Each measurement time contributes at most one reduction.
Use `use` to settle a tie or that date is left out.

Here the map of 8 March has 5 nm of noise. The others have 1 nm each.

```{code-cell} ipython3
def distance(one, other):
    """Return the difference of two maps in nm rms."""
    return float(np.std(load(one) - load(other)))


for day, noise_nm in ((7, 1), (8, 5), (9, 1), (11, 1)):
    log = add(f"""
[[report]]
name = "map of {day} March"
of = "mirror"
includes = ["sensor 1"]
taken = 2027-03-{day:02d}T00:00:00Z
known = 2027-03-{day + 1:02d}
file = "map-{day}.npy"
sha256 = "{measure(f"map-{day}", mirror_nm + dent_nm, 1, noise_nm)}"
""")
fourth = look("fourth visit", "HD 2", "2027-03-08T03:00:00Z")
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    reading = log.read([fourth], ["mirror"], distance=distance)
print(reading)
```

Compare the smallest distance from the chosen map to any neighbor with the
largest distance between two neighbors. If the first is larger, the map
stands apart and the logbook warns. Treat this as a hint. Its frequency
depends on the noise and on how you measure distance. Inspect the maps
before deciding whether to name another one in `use`.

## Keep the record beside the result

{meth}`~coronagraphoto.logbook.Reading.record` gives the target, start and
time scale for each visit, the choices, and the checksums of the files used.
Save it beside the fit. Here we choose the map of 7 March for a second fit.
Look for that change with {func}`~coronagraphoto.logbook.what_changed`.

```{code-cell} ipython3
again = log.read([fourth], ["mirror"], use=["map of 7 March"])
(folder / "fit-1.json").write_text(json.dumps(reading.record(), indent=1))
(folder / "fit-2.json").write_text(json.dumps(again.record(), indent=1))
old, new = (json.loads((folder / f"fit-{i}.json").read_text()) for i in (1, 2))
for line in what_changed(old, new):
    if "report" in line or "use" in line:
        print(line)
```

In the observatory each chosen state is a named setting, and the exposures that took it list
its name. [Change the observation](change_the_observation.md) shows settings.

## What a logbook cannot do

- It does not know of a change that came and went between two measurements.
- It does not say which of two valid reports is right.
- It does not combine several maps into a better one. It picks one.
- It believes the entries. `taught_by` has to hold every name under which a star is observed.
