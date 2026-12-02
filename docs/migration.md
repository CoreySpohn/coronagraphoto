# Moving from 7.0 to 8.0

## One Observatory, a commanded Exposure and a SpectralSampling

Three objects replace the one `Instrument` and the one `Exposure` of the 7.0
calls. The `Observatory` holds a `Telescope` (the pupil and the shared
throughput) and the named `Instrument` configurations, so the `primary=` field
is gone and a YIP's pupil comes from `Coronagraph.pupil`. The `Exposure` is
only the commanded event and holds no scene. The `SpectralSampling` holds the
wavelength quadrature and the `Resolution` that `build_exposure` used to attach.
Every reader takes the sampling as a keyword.

`time_d` now counts days from `exposure.epoch`, not from the scene epoch: pass
`epoch=scene.epoch` to keep the old meaning. `observe` returns an
`ExposureData` and `observe_data` is gone. Read the image as `data.image`; the
roll is `data.exposure.pointing.roll_deg`, and the image grid no longer carries
it. A simulated draw has `data.variance` equal to None, and `data.valid` marks
every pixel valid. A sampling or observation built by an older stack is refused
with a `hwoutils.provenance.StampMismatchError`.

Aperture products follow the same objects. `aperture_response(selected=observatory.select(name), ...)`
replaces `aperture_response(instrument=...)`, and `aperture_record` takes
`(scene, observatory, exposure, response, *, sampling)`. An `ApertureRecord` holds its
`sampling`, `build_time_d` and `epoch`, so the quadrature and resolution are read-only
properties. A response built for other hardware is refused by its build stamps, also under
`jax.jit`; `check_response` is the host step for the value comparison. The stamps use the owner-path
labels `telescope.pupil_id`, `coronagraph.pupil_id`, `coronagraph.child{i}.pupil_id` and
`coronagraph.children`, and one full 64-hex layout, so observations built at different nodes no
longer stack. The thermal term always reads `sel.thermal_photon_rate_per_sr`.

Before (historical, not executed):

```text
instrument = Instrument(
    primary=coronagraph.primary,
    attenuating_elements=(ConstantThroughput(throughput=0.4),),
    coronagraph=coronagraph,
    detector=detector,
)
exposure = build_exposure(
    scene, instrument, bands, time_d=0.0, roll_deg=30.0, plan=plan
)
rates = expected(scene, instrument, exposure)
image = observe(key, scene, instrument, exposure)
```

After:

```python notest
# scene, coronagraph, detector, bands, plan and key come from the caller.
from optixstuff import ConstantThroughput, Instrument, Observatory, Telescope
from coronagraphoto import build_exposure, build_sampling, expected, observe

observatory = Observatory(
    Telescope(coronagraph.pupil),
    (
        Instrument(
            "imager",
            attenuating_elements=(ConstantThroughput(throughput=0.4),),
            coronagraph=coronagraph,
            detector=detector,
        ),
    ),
)
exposure = build_exposure(
    bands,
    epoch=scene.epoch,
    instrument="imager",
    time_d=0.0,
    roll_deg=30.0,
    plan=plan,
)
sampling = build_sampling(observatory, exposure, scene=scene)
rates = expected(scene, observatory, exposure, sampling=sampling)
data = observe(key, scene, observatory, exposure, sampling=sampling)
image = data.image
```

## The stellar-companion rate is `field_sources`

`Rates.stellar_companions` is now `Rates.field_sources` (optixstuff 8), because the
component carries every unbound source in the field. `photon_rates`, `expected` and
`observe` render a scene's field sources and field galaxies on the planet path into that
component; in 7.0 it was always zero. `scene_aperture_rates` does not model them and
refuses a scene with field sources.

```text
# 7.0
companions = rates.stellar_companions
```

```python
import jax.numpy as jnp
from optixstuff import Band, Rates

rates = Rates((Band(500.0, 600.0),), "electron", field_sources=jnp.ones(1))
field = rates.field_sources
```

## A scene with a field names the observer

Field sources and field galaxies are new in skyscapes 7.0, so a 7.0 scene renders as before.
Their parallax depends on where the telescope is, so `photon_rates`, `expected`, `observe`
and `field_source_support` read `observatory.observer` and raise `ValueError` for a scene
with field sources or field galaxies when it is None.

- Build the `Observatory` with `observer=`, or set it on an existing one with
  `dataclasses.replace(observatory, observer=...)`.
- Use `L2HaloObserver.from_default()` for a telescope at L2 and `GeocentricObserver()` for
  data taken from Earth orbit, whose positions include the barycentric offset of the Sun.
- For a scene with a field, a concrete event time outside a tabulated observer raises
  `ValueError`, but a traced event time or a traced observer is not checked. Check the
  time on the host with `observer.require_covers(scene.epoch, time_d, what)` before
  tracing.

```python
import dataclasses

import jax.numpy as jnp
from hwoutils.epoch import Epoch
from orbix.observatory import GeocentricObserver, L2HaloObserver
from optixstuff import Detector, Instrument, Observatory, SimplePupil, Telescope

pupil = SimplePupil(circumscribed_diameter_m=6.0, collecting_area_m2=28.0)
detector = Detector(pixel_scale_arcsec=0.01, shape=(1, 1), qe=0.9)
observatory = Observatory(
    Telescope(pupil),
    (Instrument("imager", detector=detector),),
    observer=GeocentricObserver(),
)

# Or on an existing observatory, with a host check of traced event times.
observatory = dataclasses.replace(observatory, observer=L2HaloObserver.from_default())
observatory.observer.require_covers(
    Epoch(2451545.0), jnp.array([0.0, 10.0]), "the exposure times"
)
```

## Unverified reads warn

`scene_aperture_rates` and `aperture_record`, and every read that renders an image
(`photon_rates`, `expected`, `observe`, `planet_source_support`,
`field_source_support`), now emit
`hwoutils.provenance.UnverifiedWarning` when their inputs are concrete and a build
fact could not be verified. The causes that remain are:

- a record or response built under `jax.jit` or by hand, which has an empty
  `built_at` and no digests;
- a response or sampling stored before it kept stamps;
- a sampling assembled by hand (`SpectralSampling` with no `built_at`); a hand-built
  `Quadrature` alone is not a cause, since its layout stamps as `absent`;
- a pupil identifier declared on one side and not on the other (a declared id against
  an undeclared one is left unverified, because neither can say the pupil is the same).
  Every other pair of pupil facts is known, a missing coronagraph included, and a mismatch
  raises in `check_response` and in the sampling's event check alike.

A hardware object that declares no pupil identifier or design is not a cause: an
undeclared telescope pupil is digested from its geometry, an undeclared coronagraph
pupil from its frame, and a YIP that omits its design, jitter, Zernike or wavefront
cards stamps each as `absent`, so adding a `pupil_id` to silence the warning does
nothing. `check_record` and `check_response` still only return the labels. Call them on
the host first to see which facts are open, and filter the warning to an error for a
strict run with `warnings.simplefilter("error", UnverifiedWarning)`. Under a trace the
reads stay silent. `routed_coronagraphs` is now `routed_coronagraph_indices`, with the
same arguments and result.

## Dependency floors

coronagraphoto 8.0 requires `hwoutils>=4.0.0`, `optixstuff>=8.0.0`, `orbix>=7.0.0` and
`skyscapes>=7.0.0`. The test extra requires `jaxedith>=5.0.0`, `physicaloptix>=5.0.0` and
`yippy>=5.0.0`.
