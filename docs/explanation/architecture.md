# How the parts fit together

An image of a planet needs a star's spectrum, an orbit, dust, a mirror, a coronagraph, a
detector and a clock. Each is a subject of its own, so each has a library of its own.
coronagraphoto holds the telescope and the exposure, and follows the light from the sky into
the pixels. This page says which part knows what, and how the answers of the library hang
together.

## Who holds what

| Question | Answered by |
|---|---|
| How bright are star, planet and dust, and where are they? | [skyscapes](https://skyscapes.readthedocs.io/en/latest/), as a `Scene`. Orbits come from [orbix](https://orbix.readthedocs.io/en/latest/) |
| What does a coronagraph make of a point of light? | an *optic*: [yippy](https://yippy.readthedocs.io/en/latest/) from delivered images, or [physicaloptix](https://physicaloptix.readthedocs.io/en/latest/) from masks and mirrors |
| Which form do light, bands, pixels and wavefronts have? | [optixstuff](https://optixstuff.readthedocs.io/en/latest/), which both sides of an interface use |
| How does a pixel gather light, and what does its electronics write? | `chargedup` |
| How does a wavefront drift? | `priorities` |
| Which instrument, with which filter, looked where and when? | **coronagraphoto** |
| Which measurement of mirror, sensor or flat belongs to the date of a frame? | **coronagraphoto**, from a [logbook](../how-to/keep_a_logbook.md) |
| How many electrons is that, and how probable are these frames? | **coronagraphoto** |

None of the others knows an exposure, and coronagraphoto knows no optics of its own. So a
new coronagraph, disk or detector needs no change here, as long as it keeps the contract of
its kind: an optic is an `optixstuff.optics.AbstractOptics`, a detector a
`chargedup.integration.AbstractDetector`, a spectrograph an `optixstuff.camera.AbstractCamera`.

## Three records

```mermaid
flowchart LR
    sky["<b>sky</b><br/>scenes by name"] --> prepare
    obs["<b>Observatory</b><br/>telescope, detectors,<br/>instruments, settings"] --> prepare
    exp["<b>Exposure</b><br/>names, start, pointing,<br/>frame plan, command"] --> prepare
    prepare["prepare<br/><i>names become numbers</i>"] --> collect["collect<br/><i>charge by kind of light</i>"]
    collect --> expected["expected<br/>mean record"]
    collect --> simulate["simulate<br/>frames"]
    collect --> law["law<br/>probability of frames"]
    collect --> counts["collect_background<br/>exposure time"]
```

- The **sky** is what is there, whether anybody looks or not.
- The {class}`~coronagraphoto.Observatory` is what exists on the telescope's side. Each number
  stands on the part that it describes: the size of the mirror, its drift and how it answers
  to the roll on the {class}`~coronagraphoto.Telescope`, the coronagraph, filter and band on an
  {class}`~coronagraphoto.Instrument`, the noise on a detector. What differs between
  exposures is a named setting.
- The {class}`~coronagraphoto.Exposure` is what was commanded, like a line in a log book. It
  holds names and no hardware.

`prepare` compares the three, refuses what does not fit, and turns names into numbers.

## One path for all answers

Every answer of the library is made from the same charge, the result of
{func}`~coronagraphoto.collect`. So an image, a drawn frame, an exposure time and a fit agree
about how bright a planet is, and an effect that is added in one place appears in all of
them. In `collect` the light goes through these steps, for each kind of light by itself:

1. `sources`, `lattice_flux` and `background` of skyscapes give the light of points, disk
   and local sky in the band, for the time of the exposure.
2. The losses of mirrors, filter and detector, the area and the time make electrons of it.
3. The roll and the pointing put each source on the detector's axes.
4. The optic draws each point, the disk and the even sky at the wavelengths of the rule.
5. The detector gathers the light in its pixels. A spectrograph spreads it over them first.

From there the ways part:

| You want | Use |
|---|---|
| the picture, without noise | {func}`~coronagraphoto.expected` |
| pictures with noise and drift | {func}`~coronagraphoto.simulate` |
| the time to see a planet | {func}`~coronagraphoto.collect_background` and {func}`~coronagraphoto.reduce_to_apertures` |
| what frames say about anything: a planet's light, a drift, a calibration | {func}`~coronagraphoto.law`, and [photomancy](https://github.com/CoreySpohn/photomancy) for a fit |
| starlight that no model explains, and its size from the frames of the star | a {class}`~coronagraphoto.Leftover` of {class}`~coronagraphoto.Speckles`, {class}`~coronagraphoto.EvenLight`, {class}`~coronagraphoto.ModelErrors` or {class}`~coronagraphoto.PixelErrors`, given to `law` as `image=`, and {func}`~coronagraphoto.learn_hyperparameters` |
| the law of the few pixels around one place, with all of the starlight | {func}`~coronagraphoto.near.law_near` |
| what one source adds to the frames at each wavelength, to measure its spectrum | {func}`~coronagraphoto.source_response` |
| the field of the star and how it answers a mirror, to dig a dark hole | {func}`~coronagraphoto.night.star_field`, and [tiptilt](https://tiptilt.readthedocs.io/en/latest/two_mirrors.html) for the command |

[One planet, three routes](three_routes.md) runs the image, the table and the numbers of a
paper side by side.

## What is true, and what is assumed

`simulate` is given a sky and an observatory, and so is `law`. They need not be the same.
The first two are the truth of a simulation, and the second two are what an analysis
believes. Give `simulate` a drift that the law does not know, and the difference shows what
such a mistake costs.
