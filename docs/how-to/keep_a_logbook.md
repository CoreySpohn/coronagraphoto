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


def measure(name, mirror, sensor):
    """Measure the mirror through a sensor, with 1 nm of noise, and return the checksum."""
    values = mirror + sensor_nm[sensor] + noise.normal(0, 1, x.shape)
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

Each measurement is a **report**. `of` names the part that it is about, and `includes` what
came along and has to come off again. A report has two dates: `taken` is when it was true, and
`known` is the day since when anybody could know it.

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
exposures of the fit and the names of the parts that the fit needs.

```{code-cell} ipython3
def look(name, star, start):
    """One exposure of a star. Only its name, star and date matter to a logbook."""
    plan, straight = FramePlan(100.0, 10), Pointing(roll_deg=0.0)
    return Exposure(name, target=star, instrument="camera", start=start, pointing=straight, plan=plan)


first = look("first visit", "HD 1", "2027-03-02T12:00:00Z")
reading = log.read([first], ["mirror"])
print(reading)
```

The map of 1 March is 36 h away and that of 5 March 60 h, so the first is taken. The sensor
has to come off. The reading hands over the entries, and to load the files is your work:

```{code-cell} ipython3
def load(report):
    """Return the values of a report, in nm, if the file is the one that was entered."""
    path = folder / report.file
    if file_sha256(path) != report.sha256:
        raise ValueError(f"{path} is another file")
    return np.load(path)


choice = reading["first visit", "mirror"]
seen_nm = load(choice.report)
found_nm = seen_nm - sum(load(piece) for piece in choice.take_off)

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

For a star on 6 March the logbook takes the map of 5 March, and never one from the other side
of the dent. The first visit lies in the gray time. Nobody knows whether its frames saw the
dent, and the logbook says so. It is a Python warning too, for a script that prints nothing:

```{code-cell} ipython3
second = look("second visit", "HD 2", "2027-03-06T12:00:00Z")
with warnings.catch_warnings(record=True) as told:
    warnings.simplefilter("always")
    reading = log.read([first, second], ["mirror"])
print(reading)
print("\nPython warning:", told[0].message)
```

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
    print(log.read([third], ["mirror"]))
```

What is missing stands in the first line. It goes away when somebody measures sensor 2 and adds
the report.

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
""")
print(log.read([second], ["mirror", "camera"]))
```

HD 2 may use it. HD 1 may not: a star that has taught a value cannot test it. The logbook
refuses, and also when HD 1 stands beside HD 2 in a joint fit, or when the value comes back
through another one that was learned while it was held.

```{code-cell} ipython3
try:
    log.read([first, second], ["camera"])
except ValueError as refused:
    print(refused)
```

The third visit is refused as well. Its map came through sensor 2, and the value was learned
with sensor 1 taken off. If the entry of sensor 1 is 1 nm too large, the mirror came out 1 nm
too small, and the camera made up for it with 1 nm too much. Behind sensor 1 the two cancel.
Behind sensor 2 only the camera's error is left.

```{code-cell} ipython3
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        log.read([third], ["mirror", "camera"])
except ValueError as refused:
    print(refused)
```

The same holds for the program that reads the files. A value may say `readers = ["map reader
1"]`, and `read` is told what is in use now, `readers=["map reader 2"]`.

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

`use` is for one fit. To settle it for all, add a report with `replaces = ["gain from the
laboratory"]`. The old entry stays in the file, and an old fit can still be repeated with
the logbook of its day:

```{code-cell} ipython3
print(log.known_by("2027-03-31").read([second], ["gain"]))
```

`known_by` is also right for a forecast: on that day, later entries did not exist.

## Is the map itself a good one?

A measurement can go wrong. A logbook knows no arrays, but if you hand it a function that
loads two reports and says how far they lie apart, it compares its choice with the three
neighbors in time. It warns if the choice is farther from each of them than any two of them
from each other. Here the map of 8 March has 5 nm of noise in place of 1 nm:

```{code-cell} ipython3
def distance(one, other):
    """Return the difference of two maps in nm rms."""
    return float(np.std(load(one) - load(other)))


for day, noise_nm in ((7, 0), (8, 5), (9, 0), (11, 0)):
    bad = noise.normal(0, noise_nm, x.shape)
    log = add(f"""
[[report]]
name = "map of {day} March"
of = "mirror"
includes = ["sensor 1"]
taken = 2027-03-{day:02d}T00:00:00Z
known = 2027-03-{day + 1:02d}
file = "map-{day}.npy"
sha256 = "{measure(f"map-{day}", mirror_nm + dent_nm + bad, 1)}"
""")
fourth = look("fourth visit", "HD 2", "2027-03-08T03:00:00Z")
with warnings.catch_warnings(record=True):
    warnings.simplefilter("always")
    reading = log.read([fourth], ["mirror"], distance=distance)
print(reading)
```

It is a warning and no refusal. Four maps that are equally good give it in 1 case of 20. Look
at the maps, and then name another one in `use` or keep this one.

## Keep the record beside the result

{meth}`~coronagraphoto.logbook.Reading.record` returns what was decided, as plain values with
the checksums of all files, for a JSON file beside the result of the fit. When two fits
disagree, {func}`~coronagraphoto.logbook.what_changed` says whether they were given the same:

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
