# coronagraphoto

Images, exposure times and probabilities of coronagraphic observations.

Give it a sky (stars with their planets and dust), an observatory (a telescope with its
instruments and detectors) and an exposure (which star, which instrument, when, how long).
It returns

- the **mean image** of the exposure, taken apart by kind of light,
- **frames** with the noise of the detector,
- the **time** to see a planet at a chosen signal to noise ratio,
- the **law** of the frames: how probable they are, for any fit.

All four are made from the same electrons, so they agree with each other. Everything is
written in JAX: it is compiled, can be mapped over many cases, and has derivatives.

```python notest
# A sketch: the first tutorial builds the sky, the observatory and the exposure.
from coronagraphoto import expected, simulate

image, light = expected(sky, observatory, exposure)
(frame,) = simulate(sky, observatory, [exposure], key)
```

The sky comes from [skyscapes](https://skyscapes.readthedocs.io/en/latest/), and what a
coronagraph does to light from [yippy](https://yippy.readthedocs.io/en/latest/) (delivered
images) or [physicaloptix](https://physicaloptix.readthedocs.io/en/latest/) (masks and
mirrors).

## Where to start

Most pages look at one system: a Sun-like star at 10 pc with an Earth-like planet and dust,
behind a public vortex coronagraph on a telescope 7.2 m wide.

- New here: the [first image](tutorials/first_image.md) builds it from nothing.
- A number and not a picture: [from a count of electrons to an exposure
  time](tutorials/count_rates_and_exposure_time.md), by hand, from a table, and checked on
  frames.
- A spectrum and not an image: [the water of an Earth](tutorials/spectrum_of_an_earth.md), from the
  scene through a coronagraph and a spectrograph to nine points with their errors.
- Another day, roll, band or length: [change the
  observation](how-to/change_the_observation.md).
- Your own mirror, mask and stop in place of a delivered coronagraph: [draw a coronagraph of
  your own](how-to/draw_your_own_coronagraph.md).
- A year of one star, or other mirrors: [exposure times through a
  year](how-to/exposure_times_for_a_scene.md).
- Starlight that somebody else computed, such as a thermal run of an observatory: [play it
  back](how-to/play_delivered_starlight.md).
- A telescope whose mirror is measured again and again, hit, and moved: [keep a
  logbook](how-to/keep_a_logbook.md), and each exposure of a fit gets the map of its date.
- A whole observation to copy and change: the scripts in
  [`docs/observations`](https://github.com/CoreySpohn/coronagraphoto/tree/main/docs/observations)
  describe a dark hole that drifts for 24 hours, an Earth twin in eight channels on three dates, a
  survey of 300 stars, a warm telescope at 1800 nm, two rolls of NIRCam and a reference sequence
  of the Roman Coronagraph.
- Why it is built as it is: [how the parts fit together](explanation/architecture.md),
  [from light to a record](explanation/charge_and_record.md), [which way is
  up](explanation/image_orientation.md), [exposure time from a circle of
  pixels](explanation/exposure_time.md), [one planet, three
  routes](explanation/three_routes.md) and [JAX](explanation/performance.md).

```{toctree}
:maxdepth: 1
:caption: Get started
:hidden:

installation
dependency-floors
```

```{toctree}
:maxdepth: 1
:caption: Tutorials
:hidden:

tutorials/first_image
tutorials/count_rates_and_exposure_time
tutorials/spectrum_of_an_earth
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/change_the_observation
how-to/draw_your_own_coronagraph
how-to/exposure_times_for_a_scene
how-to/play_delivered_starlight
how-to/keep_a_logbook
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/charge_and_record
explanation/image_orientation
explanation/exposure_time
explanation/three_routes
explanation/performance
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
