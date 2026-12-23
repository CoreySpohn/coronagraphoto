# coronagraphoto

Coronagraphic images and count rates from a scene and an optical path.

Give it a sky (a star, its planets, a disk and the local zodiacal light), a telescope with a
coronagraph and a detector, and an observation (a band, a day, a roll, a number of frames). It
returns three kinds of answer:

- an image: `observe` draws a noisy detector image, and `expected` gives its noiseless mean,
  in electrons per pixel,
- a count rate: `photon_rates` and `expected` give the rate of each source in every pixel,
  and the aperture functions give the rate in one photometric aperture,
- an exposure time: the aperture rates, passed to `optixstuff.exposure_time`, give the time to a
  chosen signal-to-noise ratio.

The sky comes from [skyscapes](https://skyscapes.readthedocs.io/en/latest/), and the telescope,
coronagraph, detector and observation from
[optixstuff](https://optixstuff.readthedocs.io/en/latest/). coronagraphoto owns none of them. It
integrates each source over the band through the coronagraph and the detector's quantum efficiency
and survival fraction, and returns the result as the shared `optixstuff.Rates` and
`optixstuff.ExposureData` records.

The tutorials build one system throughout, the same one used by
[orbix](https://orbix.readthedocs.io/en/latest/) and [skyscapes](https://skyscapes.readthedocs.io/en/latest/):
a Sun-like star at 10 pc with an Earth-like planet at 1 AU (eccentricity 0.0167, inclination 60 degrees),
with no exozodi (the per-source page adds one disk), seen through the public EAC1 AAVC coronagraph on a 7.2 m telescope. Counts from the published numbers
of a coronagraph are in [jaxedith](https://jaxedith.readthedocs.io/en/latest/), and the equations behind S/N and
exposure time are explained in
[optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).

## Where to go next

- New here: [first image](tutorials/first_image) takes the system from nothing to a noiseless and a noisy detector image.
- Want a number rather than a picture: [count rates and exposure time](tutorials/count_rates_and_exposure_time) estimates the
  planet rate by hand, reads it from an aperture and solves for the exposure time.
- Want each source separately: [per-source records](tutorials/per_source_records).
- A specific task: the how-to pages change the band, roll or frame plan, compute exposure times across a
  season, use the local zodi along a telescope orbit, or
  [play back starlight that somebody else computed](how-to/play_delivered_starlight).
- Why it is built this way: the explanation pages cover [rate contracts](explanation/rate_vs_readout),
  [image orientation](explanation/image_orientation), [aperture rates](explanation/exposure_time),
  [JAX and memory](explanation/performance) and the [architecture](explanation/architecture).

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
tutorials/per_source_records
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

how-to/change_the_observation
how-to/exposure_times_for_a_scene
how-to/local_zodi_from_telescope_orbit
how-to/play_delivered_starlight
```

```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/architecture
explanation/rate_vs_readout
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
