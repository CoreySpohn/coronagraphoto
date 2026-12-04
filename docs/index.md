# coronagraphoto

Coronagraphic images and count rates from a scene and an optical path.

`photon_rates` returns per-pixel spectral photon integrands; `expected`
streams those nodes through the detector yield into band electron rates.
`observe` draws an electron `Image` on the detector sky grid. Individual source
terms remain accessible through the shared records.

Inputs are a `skyscapes.Scene` (star, planets, disk and local zodi), an
`optixstuff.Observatory` (a `Telescope` and its named `Instrument`
configurations), an `optixstuff.Exposure` built with `build_exposure` from
wavelength `Band`s, an epoch, an instrument name, a start time in days from that
epoch and a roll in degrees, and an `optixstuff.SpectralSampling` built with
`build_sampling`. `observe` returns an `optixstuff.ExposureData`.

`aperture_record` tabulates one target's aperture rates from the same images,
and `aperture_rates` reads that table once per planet under `jax.vmap`, with
`planet=` for photon flux density or `contrast=` for a build-time stellar hypothesis;
`optixstuff.snr` and `optixstuff.exposure_time` turn the rates into S/N and time.

The tutorials build one system throughout, the same one used by
[orbix](https://orbix.readthedocs.io/en/latest/) and [skyscapes](https://skyscapes.readthedocs.io/en/latest/):
a Sun-like star at 10 pc with an Earth-like planet at 1 AU (eccentricity 0.0167, inclination 60 degrees),
seen through the public EAC1 AAVC coronagraph on a 7.2 m telescope. The exposure-time calculation built on
the same pieces is in [jaxedith](https://jaxedith.readthedocs.io/en/latest/), and the equations behind S/N and
exposure time are explained in
[optixstuff](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html).

## Where to go next

- New here: [first image](tutorials/first_image) takes the system from nothing to a noiseless and a noisy detector image.
- Want a number rather than a picture: [count rates and exposure time](tutorials/count_rates_and_exposure_time) estimates the
  planet rate by hand, reads it from an aperture and solves for the exposure time.
- Want each source separately: [per-source records](tutorials/per_source_records).
- A specific task: the how-to pages change the band, roll or frame plan, compute exposure times across a
  season, or use the local zodi along a telescope orbit.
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
