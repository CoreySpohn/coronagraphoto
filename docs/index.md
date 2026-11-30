# coronagraphoto

Coronagraphic image readers for shared photon and electron budgets.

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

See the [README quick start](https://github.com/CoreySpohn/coronagraphoto#quick-start),
[rate contracts](explanation/rate_vs_readout),
[aperture rates and exposure time](explanation/exposure_time),
[how an exposure time is computed](https://optixstuff.readthedocs.io/en/latest/explanation/exposure_time.html), and
[JAX and memory](explanation/performance).

Upgrading from 7.0: see [Moving from 7.0 to 8.0](migration).

```{toctree}
:maxdepth: 1
:caption: Get started
:hidden:

installation
dependency-floors
migration
```

<!-- TODO(post-1.0): write tutorials/01_first_simulation and re-add to toctree. -->


```{toctree}
:maxdepth: 1
:caption: Explanation
:hidden:

explanation/rate_vs_readout
explanation/exposure_time
explanation/architecture
explanation/performance
explanation/three_routes
```

```{toctree}
:maxdepth: 1
:caption: How-to
:hidden:

simulating_zodi_with_telescope_orbit
```

```{toctree}
:maxdepth: 2
:caption: API Reference
:hidden:

autoapi/index
```
