"""Per-pixel readers of the shared photon and electron rate budgets.

Arrays are (band, node, y, x) for photons/s/nm and (band, y, x) for
band-integrated electrons/s. Detector shape, grid axes, frame and band
selection are static; the wavelength nodes and weights, the roll and the event
time are traced leaves, so one compiled program serves any node values and any
roll (a new node count or band count is a new array shape and compiles once).
The compiled stage sees leaves only: the commanded event and the sampling stay
on the host, which checks them against the observatory and translates the event
time to the scene's epoch and to the speckle field's own epoch, one clock each.
Scenes, observatories, events and samplings can all be arguments of JAX
transformations. For a band-averaged product, planet source images are read
once per observing band at its centre. Each node weights them by its planet
flux and gain, with detector terms applied per node for electrons.
Single-wavelength responses and the speckle field use the node wavelength.
The field size still sets the node count. For a band product, extra nodes
sample the spectra and speckles without refining the coronagraph geometry.
Scene positions, spectra, angular diameter and disk radiance enter instrument
calculations at the working precision of the band centers. The observatory,
the event and the sampling must have one uniform working precision.
A roll changes the position angle of detector +y, north through east.
"""

from collections.abc import Sequence
from typing import Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import is_concrete, is_traced
from hwoutils.precision import like, precision_of
from hwoutils.provenance import build_stamps, merge_stamps, qualify
from optixstuff import (
    ELECTRON_COUNT_QUANTITIES,
    Exposure,
    ExposureData,
    FramePlan,
    Observatory,
    Pointing,
    Rates,
    SpectralSampling,
    status_ok,
)
from optixstuff.coronagraph import (
    AbstractCoronagraph,
    MultiBandCoronagraph,
)
from optixstuff.grids import (
    Image,
    Measure,
)
from optixstuff.sampling import build_facts, quadrature_facts
from optixstuff.spectral import Band, Quadrature, Resolution
from skyscapes import Scene

from coronagraphoto._render import (
    _band_centers,
    _band_ids,
    _detector_grid,
    _field_offsets,
    _host_child_indices,
    _host_stage,
    _planet_positions,
    _refuse_numpy_leaves,
    _require_on_axis,
    _routed_children,
    _run,
    _scalar_event_times,
    _source_offsets_lod,
)
from coronagraphoto._version import __version__


def _require_covered(observer, scene, time_d):
    """Refuse event times outside the observer's trajectory, on the host.

    The observer's position there is NaN (a tabulated trajectory), so the field
    light would be NaN and the support flags would not say so. Traced times or a
    traced observer (one passed into ``jax.jit`` or ``jax.grad``) are left to the
    caller, who checks the times before the trace.

    Raises:
        ValueError: A concrete event time lies outside the trajectory, for a
            scene with field sources or galaxies.
    """
    if observer is None or is_traced(time_d):
        return
    if not is_concrete(observer):
        return
    if scene.field_sources is None and scene.field_galaxies is None:
        return
    observer.require_covers(scene.epoch, time_d, "the event time on the scene epoch")


def _scene_observer(scene, observatory):
    """The observatory's observer, refused when the scene's field needs one.

    Field sources and field galaxies move by parallax, which depends on where
    the telescope is; planets, the star and the disks do not. A scene without a
    field renders with any observer, None included.

    Raises:
        ValueError: The scene has field sources or galaxies and the observatory
            states no observer.
    """
    observer = observatory.observer
    if observer is None and (
        scene.field_sources is not None or scene.field_galaxies is not None
    ):
        raise ValueError(
            "the scene has field sources or field galaxies, whose parallax "
            "depends on where the telescope is, but the observatory states no "
            "observer; set one on the observatory, for example "
            "dataclasses.replace(observatory, "
            "observer=orbix.observatory.L2HaloObserver.from_default()) for a "
            "telescope at L2, or observer=GeocentricObserver() for Earth-orbit "
            "data"
        )
    return observer


@eqx.filter_jit
def _source_valid(model, center, x, y):
    """Return only admission flags so unused image work can be eliminated."""
    return model.source_psfs(center, x.ravel(), y.ravel()).valid


def _planet_support(model, pointing, center, positions):
    """Read one band's source-domain mask on the detector orientation."""
    native = model.at_wavelength(center).source_grid
    x, y = _source_offsets_lod(center, pointing, native, positions)
    return _source_valid(model, center, x, y).reshape(positions.shape[1:])


def planet_source_support(
    scene: Scene,
    observatory: Observatory,
    exposure: Exposure,
    *,
    sampling: SpectralSampling,
) -> np.ndarray:
    """Read whether each planet is inside the coronagraph's source domain.

    Entry ``[w, k, t]`` is True where planet ``k`` at time ``t`` lies inside
    the source domain of the coronagraph component the renderer selects for
    band ``w``: ``source_psfs(...).valid`` of that component, read at the band
    center with the renderer's planet positions, roll and lambda/D conversion.
    For a band average the renderer selects a component covering the whole
    band. For single-wavelength products, the sole component held for the
    real nodes is used directly. When several are held, the first component
    covering the center is selected using the spectral merge tolerance.
    For single-wavelength products the renderer admits each planet at each
    node: the separation in lambda/D changes across a band, and if it crosses a
    component boundary the nodes on either side read different components. A
    False flag therefore does not guarantee a zero band image, nor a True flag a
    nonzero one, when admission changes inside the band. Times are
    ``exposure.on_epoch(scene.epoch).time_d`` (a scalar gives T = 1).
    This is a host function on concrete values. It checks the event against
    the sampling and renders nothing.

    Examples:
        Two bands, each read through the component that covers its center::

            bands = (Band(520.0, 530.0), Band(570.0, 580.0))
            exposure = build_exposure(
                bands, epoch=scene.epoch, instrument="imager", time_d=0.0
            )
            sampling = build_sampling(observatory, exposure, scene=scene)
            support = planet_source_support(
                scene, observatory, exposure, sampling=sampling
            )
            support.shape  # (2, number of planets, 1)
            support[:, 0, 0]  # e.g. [False, True]: outside the blue grid only

    Args:
        scene: The unbatched scene supplying planet positions.
        observatory: The observatory supplying the coronagraph and detector grid.
        exposure: The commanded event supplying the bands, times and roll.
        sampling: The wavelength rule built for this event.

    Returns:
        A NumPy Boolean array of shape (W, K, T), one entry per band, planet
        and time. A planet-free scene has K equal to zero.

    Raises:
        NotImplementedError: The exposure has an explicit pointing offset.
        ValueError: A band center falls outside every multiband component the
            renderer holds for the quadrature, or the instrument is not named
            in the observatory.
        hwoutils.provenance.StampMismatchError: The sampling was built for other
            hardware.
    """
    return _source_support(
        scene,
        observatory,
        exposure,
        sampling,
        lambda time_d, centers: _planet_positions(scene, time_d, centers)[1],
    )


def field_source_support(
    scene: Scene,
    observatory: Observatory,
    exposure: Exposure,
    *,
    sampling: SpectralSampling,
) -> np.ndarray:
    """Read whether each field point source is inside the coronagraph's source domain.

    The field-source counterpart of :func:`planet_source_support`, with the same
    component selection, band-centre read and caveats. Entry ``[w, f, t]`` is
    True where slot ``f`` of ``scene.field_sources`` is a real slot (``valid``)
    and its star-relative offset at time ``t`` (``Scene.field_offsets`` seen from
    ``observatory.observer``) lies
    inside the source domain of the component the renderer selects for band
    ``w``. A field source outside the domain is rendered as zero light, which
    is normal for a star far from the host; this function reports which slots
    that applies to. A padded slot reads False. Resolved field galaxies take the
    scene render, whose domain is the scene grid, and are not reported here.
    This is a host function on concrete values; it renders nothing.

    Args:
        scene: The unbatched scene supplying the field sources.
        observatory: The observatory supplying the coronagraph and detector grid.
        exposure: The commanded event supplying the bands, times and roll.
        sampling: The wavelength rule built for this event.

    Returns:
        A NumPy Boolean array of shape (W, F, T), one entry per band, field-source
        slot and time. A scene without field sources has F equal to zero.

    Raises:
        NotImplementedError: The exposure has an explicit pointing offset.
        ValueError: A band center falls outside every multiband component the
            renderer holds for the quadrature, the instrument is not named
            in the observatory, or the scene has field sources and the
            observatory states no observer or one whose trajectory misses the
            event time.
        hwoutils.provenance.StampMismatchError: The sampling was built for other
            hardware.
    """
    field = scene.field_sources
    observer = _scene_observer(scene, observatory)

    def read(time_d, centers):
        times = jnp.atleast_1d(time_d)
        if field is None:
            return jnp.zeros((2, 0, times.size), centers.dtype)
        _require_covered(observer, scene, times)
        return _field_offsets(scene, observer, times, centers, scene.ephemeris(times))

    support = _source_support(scene, observatory, exposure, sampling, read)
    if field is None:
        return support
    return support & np.asarray(field.valid, dtype=bool)[None, :, None]


def routed_coronagraph_indices(
    coronagraph: AbstractCoronagraph, scene: Scene, sampling: SpectralSampling
) -> tuple[int, ...]:
    """Name the coronagraph components the render reads for a sampling.

    A multiband coronagraph holds several components and the render reads only
    the ones its route selects: for a band average, the component covering each
    observing band; for single-wavelength products, the components the
    quadrature's nodes can reach, in dispatch order (all of them when the nodes
    are traced). A caller that needs the same components as the render (to read
    or differentiate the hardware the render actually uses) takes the indices
    here instead of repeating the route.

    Args:
        coronagraph: A coronagraph product, multiband or single.
        scene: The unbatched scene. A scene with a disk or field galaxies needs
            components that can render a scene.
        sampling: The wavelength rule built for the event.

    Returns:
        Indices into ``coronagraph.coronagraphs`` in the render's order, with
        repeats where two bands share a component; ``(0,)`` for a single
        coronagraph.

    Raises:
        TypeError: A selected component cannot form images, or the scene has a
            disk or field galaxies and a selected component cannot render a
            scene.
    """
    return _band_ids(coronagraph, scene, sampling.quadrature)


def _source_support(scene, observatory, exposure, sampling, read_positions):
    """The (W, N, T) source-domain flags of the sources ``read_positions`` places.

    ``read_positions(time_d, centers)`` returns the star-relative (east, north)
    offsets in arcsec, shape (2, N, T), at the event's times on the scene epoch.
    """
    sel, coro, time_d, _ = _host_stage(scene, observatory, exposure, sampling)
    quadrature = sampling.quadrature
    centers = _band_centers(quadrature, sel)
    positions = read_positions(like(time_d, centers), centers)
    _, n_sources, n_times = positions.shape
    support = np.zeros((len(quadrature.bands), n_sources, n_times), dtype=bool)
    if not n_sources:
        return support
    # The components the renderer holds for this quadrature, in dispatch order.
    models = (
        tuple(coro.coronagraphs[i] for i in _routed_children(coro, quadrature))
        if isinstance(coro, MultiBandCoronagraph)
        else (coro,)
    )
    if len(models) == 1:
        models = models * len(quadrature.bands)
    elif not coro.band_averaged:
        ids = _host_child_indices(models, [band.center_nm for band in quadrature.bands])
        models = tuple(models[i] for i in ids)
    for w, (model, center) in enumerate(zip(models, centers, strict=True)):
        support[w] = np.asarray(
            _planet_support(model, exposure.pointing, center, positions)
        )
    return support


@eqx.filter_jit
def _draw(detector, key, electrons, plan):
    """Stage detector noise separately so observations share the renderer."""
    return detector.draw(key, electrons, plan)


def _resolve(scene, quadrature):
    """Build the Resolution of a scene's tables on ``quadrature``, on the host.

    The tables are resolved on the exposure's own quadrature. A disk calibrated
    under the bolometric luminosity rule averages the star over a band, so each
    such band gets a quadrature of its own, resolved for the star's table only:
    the other tables need no rule on a band they do not cover.
    """
    tables = scene.spectral_tables()
    resolution = Resolution.build(quadrature, *tables)
    star = scene.star
    if not any(table is star for table in tables):
        return resolution
    quadratures, keys, rules = (
        list(resolution.quadratures),
        list(resolution.keys),
        list(resolution.rules),
    )
    for band in scene.calibration_bands():
        extra = Quadrature.build((band,))
        added = Resolution.build(extra, star)
        quadratures.append(extra)
        for key, rule in zip(added.keys, added.rules, strict=True):
            if key not in keys:
                keys.append(key)
                rules.append(rule)
    return Resolution(tuple(quadratures), tuple(keys), tuple(rules))


def build_exposure(
    bands: Sequence[Band],
    *,
    epoch: Epoch,
    instrument: str,
    time_d,
    roll_deg=0.0,
    offset_mas=None,
    plan: FramePlan | None = None,
) -> Exposure:
    """Build the commanded event of one observation.

    The event holds no scene, no observatory and no wavelength rule; it is what
    a scheduler commands. Build the rule that serves it with
    :func:`build_sampling`. ``roll_deg`` is the position angle of detector +y,
    north through east. ``plan`` is only needed by :func:`observe`. Nothing is
    checked against hardware here: an explicit offset is refused when the event
    is rendered.

    Args:
        bands: The bands to observe, in order.
        epoch: Day zero of ``time_d``.
        instrument: Name of the instrument configuration.
        time_d: Start of collection in days from ``epoch``.
        roll_deg: Position angle of detector +y, in degrees.
        offset_mas: Target position from the optical axis in detector (x, y)
            milliarcseconds. Rendering requires None (on axis).
        plan: The frame plan, needed only by :func:`observe`. None for none.

    Returns:
        The commanded event.

    Raises:
        ValueError: An explicit pointing offset has a shape other than (2,).
    """
    return Exposure(
        time_d,
        Pointing(roll_deg, offset_mas),
        plan,
        epoch=epoch,
        instrument=instrument,
        bands=tuple(bands),
    )


def _scene_reads(scene, resolution):
    """Owner-qualified scene paths of the tables whose operators the build froze."""
    if not resolution.keys:
        return ()
    paths = []

    def tabulated(source):
        return getattr(source, "knot_digest", None) is not None

    if tabulated(scene.star):
        paths.append("star")
    for i, planet in enumerate(scene.planets):
        if tabulated(planet.physical_model):
            paths += [f"planets[{i}].physical_model", "star"]
    if tabulated(scene.local_zodi):
        paths.append("local_zodi")
    if scene.field_sources is not None and tabulated(scene.field_sources.spectrum):
        paths.append("field_sources.spectrum")
    if scene.field_galaxies is not None and tabulated(scene.field_galaxies.spectrum):
        paths.append("field_galaxies.spectrum")
    return qualify("scene", dict.fromkeys(paths))


def build_sampling(
    observatory: Observatory,
    exposure: Exposure,
    *,
    scene: Scene | None = None,
    order: int = 4,
    field_lod=None,
    allow_wide_bands: bool = False,
) -> SpectralSampling:
    """Build the wavelength rule and operators that serve one commanded event.

    Each band of the event is split at the breaks the selected instrument (its
    telescope included), the scene's local zodi and its disk declare, and a
    Gauss-Legendre rule is applied to every piece: ``order`` nodes, raised for a
    piece the diffraction pattern slides across by the detector field
    (``field_lod``). The field sets the node count for both product types. For a
    band-averaged product, every node uses the observing band's central
    lambda/D scale. Extra nodes sample the source spectra and speckle field, and
    do not refine the coronagraph image. For a single-wavelength product the
    diffraction pattern scales at every node. The star, the planets and a
    tabulated local zodi supply no breaks. The sampling holds the
    ``Resolution`` that reduces each tabulated spectrum on the nodes, so a band
    integral of a rough stellar spectrum is exact in the spectrum however few
    nodes the band has. A disk has no such reduction and is read at the nodes,
    so a disk with a tabulated spectrum (an ExoVista contrast cube) declares its
    wavelength knots as breaks and every knot interval inside a band gets its
    own nodes; a disk that declares no breaks adds none.

    The build reads the static knot grids of the scene's tables. When the
    resolution holds an operator, ``reads`` names the frozen node rule
    (``sampling.quadrature.nodes_nm`` and ``weights_nm``) and the scene tables
    the operators were built from; a smooth scene declares none. ``built_at``
    records the host facts that determined the sampling, so the renderer can
    check that it serves the event and the hardware it is given.

    Args:
        observatory: The observatory, whose selected instrument declares its own
            spectral breaks.
        exposure: The commanded event, which names the bands and the instrument.
        scene: The scene, whose tabulated sources are resolved on the nodes, or
            None to build from the hardware and the event alone. Without a
            scene the sampling adds no scene breaks, holds no resolution, reads
            no scene tables and carries no scene-layout stamp, so the check
            reports the scene layout as unverified.
        order: Number of quadrature nodes in each piece of a band.
        field_lod: Largest separation, in lambda/D at the band center, at which
            the response is read: a number, one value per band, or None for the
            field the instrument declares, its detector half-diagonal. Pieces
            the diffraction pattern slides across get more nodes, so a caller
            that reads a smaller field passes it here and pays for fewer
            renders; zero gives every piece ``order`` nodes.
        allow_wide_bands: Allow an observing band wider in fractional width
            than 1.25 times a band-averaged product. As in the YIP count rate
            recipe, the image then has only the product's blur at one scale and
            is under-blurred for the wider band.

    Returns:
        The quadrature, its resolution, the frozen reads and the build stamps.

    Raises:
        ValueError: The instrument is not named in the observatory, or an
            observing band exceeds the coverage of a tabulated source.
        TypeError: The scene contains NumPy leaves.
    """
    sel = observatory.select(exposure.instrument)
    if scene is None:
        models = [sel]
        disk_breaks = ()
    else:
        _refuse_numpy_leaves(scene)
        models = [m for m in (sel, scene.local_zodi) if m is not None]
        # The disk supplies breaks only: its knots split the band, and it has no
        # say in the field that sets the node count of a piece.
        disk_breaks = () if scene.disk is None else scene.disk.spectral_breaks_nm()
    quadrature = Quadrature.build(
        exposure.bands,
        *models,
        order=order,
        breaks_nm=disk_breaks,
        field_lod=field_lod,
        allow_wide_bands=allow_wide_bands,
    )
    if scene is None:
        resolution = Resolution.build(quadrature)
    else:
        resolution = _resolve(scene, quadrature)
    reads = ()
    if resolution.keys:
        reads = qualify(
            "sampling", ("quadrature.nodes_nm", "quadrature.weights_nm")
        ) + _scene_reads(scene, resolution)
    built_at = build_facts(
        quadrature,
        instrument=exposure.instrument,
        selected=sel,
        scene=scene,
        field_lod=field_lod,
        order=order,
        allow_wide_bands=allow_wide_bands,
        precision=str(precision_of(observatory)),
        producer="coronagraphoto.build_sampling",
        producer_version=__version__,
    )
    return SpectralSampling(quadrature, resolution, reads=reads, built_at=built_at)


def _read(kind, scene, observatory, exposure, sampling, *, static_beyond_speckle):
    """Run the host stage and the render for one reader.

    ``kind`` is ``"photons"`` or ``"electrons"``. Returns the rates and the
    selected instrument, so a reader that needs the selection (the detector of
    :func:`observe`) takes it from the stage that already made it.
    """
    observer = _scene_observer(scene, observatory)
    sel, coro, time_d, speckle_time_d = _host_stage(
        scene, observatory, exposure, sampling
    )
    time_d, speckle_time_d = _scalar_event_times(time_d, speckle_time_d)
    _require_covered(observer, scene, time_d)
    rates = _run(
        scene,
        sel,
        coro,
        exposure,
        (time_d, speckle_time_d),
        sampling,
        kind,
        observer=observer,
        static_beyond_speckle=static_beyond_speckle,
    )
    return rates, sel


def photon_rates(
    scene: Scene,
    observatory: Observatory,
    exposure: Exposure,
    *,
    sampling: SpectralSampling,
    static_beyond_speckle: bool = False,
) -> Rates:
    """Return full (W,Q,ny,nx) photon integrands, in photons/s/nm/pixel.

    One entry per source term and wavelength node of ``sampling.quadrature``.
    Call integrate() on the returned record to integrate its spectral nodes.
    Component images are signed: a band-limited source image has lobes below zero
    at the level of its reconstruction; the detector floors the total.
    No QE or survival is applied. Local zodi comes from ``scene.local_zodi`` (None
    disables it); the speckle field from the selected instrument (None adds
    none). Thermal is the warm telescope's uniform emission from the selected
    instrument's ``warm_emission`` (zero when None). The field term is the light of
    the scene's ``field_sources`` and ``field_galaxies``, zero without them.

    The scene is read at ``exposure.on_epoch(scene.epoch).time_d`` and the
    speckle field at the event stated on the field's own epoch. Field sources
    and field galaxies are placed as seen from ``observatory.observer``, which a
    scene with either requires. A concrete event time outside the observer's
    trajectory (a tabulated observer's span) is refused; a traced one cannot be
    checked, and its field light is NaN, so the caller checks the time on the
    host first with ``observer.require_covers(scene.epoch, time_d, ...)``.

    A nonzero electronic pedestal is refused (INFEASIBLE_RATE under a trace).
    A lit planet outside the source domain at any real node renders as no light
    and sets OUT_OF_CALIBRATION_DOMAIN, an unverified bit: the other sources
    keep their rates, and whoever applies a status policy decides.
    The coronagraph renders only what its data hold. ``supported`` of shape
    (W, ny, nx) is False at a detector pixel whose footprint, with the reach of
    each product's reconstruction, leaves any product the render reads at any
    node of the band, the speckle field included; the planet, star leakage,
    local zodi and exozodi are zero there at every node. ``static_supported``
    is the same flag without the speckle field. A planet or a field point
    source outside the coronagraph's source domain contributes zero and leaves
    every other source as it would be alone; :func:`planet_source_support` and
    :func:`field_source_support` report which.

    With charge diffusion installed, the detector averages the displaced
    optical pixel integrals with a ten-point Gaussian rule per axis. Every
    displacement must be covered for a pixel to be supported. A disk or
    resolved field galaxies with charge diffusion raise NotImplementedError.

    A hardware image offset shifts the star, planets, field point sources,
    speckle and local zodi together. The extended renders do not take a shift
    yet: a disk read through a coronagraph whose scene render refuses it, and
    resolved field galaxies, raise NotImplementedError with an offset.

    Args:
        scene: The scene to render.
        observatory: The observatory to render it with.
        exposure: The commanded event giving the time, roll and instrument.
        sampling: The wavelength rule built for this event.
        static_beyond_speckle: Keep the static light where only the speckle
            field is missing. By default the product terms are zero wherever
            ``supported`` is False. With True they are zero only where
            ``static_supported`` is False: where that flag is True and
            ``supported`` is False the record is the static-only model, with
            no drift beyond the speckle field, and its star leakage is the
            static leakage plus the field's stored samples, zero-filled, under
            the field's own reconstruction. Both flags are the same as in the
            default render. A frame drawn from such a record (``detector.draw``
            on it) carries no flags, so an injection and recovery made that way
            has no drift to recover beyond the field, and its frame peak, which
            sets the tolerance of the detector's negative-rate floor, can be
            higher than the default's. :func:`observe` has no such option.

    ``Rates.status`` is the bitwise or of the speckle field's word at every
    node (``NO_LINEAR_BOUND`` for a linear field with no remainder bound) and
    NONFINITE for a node outside every declared band. No pixel is changed
    because of a bit; a consumer that drops the word applies its own
    ``unverified`` policy.

    Returns:
        The photon integrands in photons/s/nm/pixel, with the ``supported``
        and ``static_supported`` flags of shape (W, ny, nx) and the status word.

    Raises:
        NotImplementedError: The exposure has an explicit pointing offset, or a
            hardware image offset meets resolved field galaxies or a disk
            render that takes no shift.
        ValueError: The event bands differ from the sampling bands, the
            instrument is not named in the observatory, or the scene has field
            sources or galaxies and the observatory states no observer or an
            observer whose trajectory misses the event time, or
            ``exposure.time_d`` does not contain exactly one element.
        hwoutils.provenance.StampMismatchError: The sampling was built for other
            hardware.
        PrecisionError: A float32 event time would lose an epoch difference.
    """
    return _read(
        "photons",
        scene,
        observatory,
        exposure,
        sampling,
        static_beyond_speckle=static_beyond_speckle,
    )[0]


def expected(
    scene: Scene,
    observatory: Observatory,
    exposure: Exposure,
    *,
    sampling: SpectralSampling,
    static_beyond_speckle: bool = False,
) -> Rates:
    """Stream nodes into (W,ny,nx) electrons/s with detector-owned yield.

    These are the expected rates for the instantaneous scene at the event time;
    ``exposure.plan`` does not enter. The exposure and the sampling may be
    arguments of JIT, vmap and grad: node wavelengths, weights, time and roll
    are traced, and one program serves any of their values. Each scan step
    sends one photon image and its wavelength and weight to the detector.
    Forward storage includes the band accumulator, one node's images and any
    shared planet PSFs for the band. JAX reverse-mode may retain residuals.

    Component images are signed: a band-limited source image has lobes below zero
    at the level of its reconstruction; the detector floors the total.

    A nonzero electronic pedestal is refused (INFEASIBLE_RATE under a trace).
    A lit planet outside the source domain at any real node renders as no light
    and sets OUT_OF_CALIBRATION_DOMAIN, an unverified bit: the other sources
    keep their rates, and whoever applies a status policy decides.
    ``supported`` of shape (W, ny, nx) is False where any node of the band
    reads beyond a product's data (see :func:`photon_rates`); the band-integrated
    planet, star leakage, local zodi and exozodi are zero there before the
    detector frame; an installed inter-pixel coupling can then move light into
    such a pixel from a supported neighbour. ``static_supported`` is the same
    flag without the speckle field.

    ``SelectedInstrument.detector_frame`` tags the electron rates.
    ``Rates.status`` combines the photon status with the detector yield status.

    Field sources and galaxies are placed as seen from ``observatory.observer``
    (see :func:`photon_rates`). The coverage check of the observer's trajectory
    runs only on a concrete event time: a traced time outside a tabulated
    observer's span gives NaN field light, so the caller checks it on the host
    before the trace.

    Args:
        scene: The scene to render.
        observatory: The observatory to render it with, including its detector.
        exposure: The commanded event giving the time, roll and instrument.
        sampling: The wavelength rule built for this event.
        static_beyond_speckle: Keep the static light where only the speckle
            field is missing, as in :func:`photon_rates`; the flags and the
            zeroing are the same, applied to the band-integrated electrons.
            :func:`observe` has no such option.

    Returns:
        The expected rates in electrons/s, band integrated, shape (W, ny, nx),
        with the ``supported`` and ``static_supported`` flags of shape
        (W, ny, nx).

    Raises:
        NotImplementedError: The exposure has an explicit pointing offset.
        ValueError: The event bands differ from the sampling bands, the
            instrument is not named in the observatory, or the scene has field
            sources or galaxies and the observatory states no observer or an
            observer whose trajectory misses the event time, or
            ``exposure.time_d`` does not contain exactly one element.
        hwoutils.provenance.StampMismatchError: The sampling was built for other
            hardware.
        PrecisionError: A float32 event time would lose an epoch difference.
    """
    return _read(
        "electrons",
        scene,
        observatory,
        exposure,
        sampling,
        static_beyond_speckle=static_beyond_speckle,
    )[0]


def observe(
    key,
    scene: Scene,
    observatory: Observatory,
    exposure: Exposure,
    *,
    sampling: SpectralSampling,
    unverified: Literal["reject", "allow"] = "reject",
) -> ExposureData:
    """Draw one detector observation and retain its exposure.

    Rates describe the instantaneous scene at the event time, held throughout
    ``exposure.plan``, which is required. Plan fields are scalar or (W,), with W
    matching the band axis. Detector noise is drawn once after combining all
    source terms. The roll lives on ``data.exposure.pointing``, not on the
    image grid. The variance and flags are absent. A valid pixel must be
    supported by the render and its trial admitted. ``built_at`` records the
    producer, its version, the detector class and the sampling's ``layout``
    stamp. A readout that measures only part of the live time also records
    its ``effective_time_fraction`` for conversion back to a rate.

    An image drops the status word of the expected rates, so the policy is
    applied here (``optixstuff.status_ok``). Where the word is not admitted,
    every pixel is marked invalid and the image is NaN; the detector draws such
    a trial from zero rates, so a fatal render cannot raise in the draw. The
    image is always floating: an integer draw is returned in the rates' dtype.
    A fatal bit is never admitted. Under ``unverified="allow"`` a word holding
    only unverified bits (``optixstuff.UNVERIFIED_BITS``) is drawn as usual
    and ``built_at`` records ``unverified="allow"``.

    A lit planet beyond the coronagraph's source domain, such as an outer giant,
    sets the unverified bit ``OUT_OF_CALIBRATION_DOMAIN``. By default the whole
    image is therefore NaN and invalid. Pass ``unverified="allow"`` to draw every
    source the coronagraph data cover, without the light of that planet;
    :func:`planet_source_support` names it. Clearing its ``scene.valid`` slot
    leaves it out of the scene instead.

    Args:
        key: JAX PRNG key for the detector noise draw.
        scene: The scene to render.
        observatory: The observatory to render with, including its detector.
        exposure: The commanded event, with the required frame plan.
        sampling: The wavelength rule built for this event.
        unverified: ``"reject"`` (default) or ``"allow"``, keyword-only and
            static.

    Returns:
        The detector observable, with axes (band, y, x), and its exposure.
        Integrated electron counts retain the quantity ``"electrons"``.

    Raises:
        NotImplementedError: The exposure has an explicit pointing offset or
            detector registration would be lost in the recorded coordinates.
        ValueError: The plan is missing or incompatible with the detector,
            the detector requires delivered variance or declares an unsupported
            observable, the event bands differ from
            the sampling bands, the instrument is not named in the
            observatory, or the scene has field sources or galaxies and the
            observatory states no observer or one whose trajectory misses the
            event time, ``exposure.time_d`` does not contain exactly one element, or
            ``unverified`` is neither ``"reject"`` nor ``"allow"``.
        hwoutils.provenance.StampMismatchError: The sampling was built for other
            hardware.
    """
    # Refuse an unknown policy before the render.
    status_ok(0, unverified=unverified)
    _require_on_axis(exposure)
    if exposure.plan is None:
        raise ValueError("observe needs an exposure built with a FramePlan")
    detector = observatory.select(exposure.instrument).detector
    if detector.registration_mas is not None:
        raise NotImplementedError(
            "observe cannot record registration_mas for sky coordinates; "
            "use a detector with registration_mas=None or render expected rates"
        )
    rates, sel = _read(
        "electrons",
        scene,
        observatory,
        exposure,
        sampling,
        static_beyond_speckle=False,
    )
    if not isinstance(exposure.plan, detector.plan_type):
        raise ValueError(
            f"observe needs a {detector.plan_type.__name__} for this detector"
        )
    if "model" not in detector.variance_sources:
        raise ValueError("observe requires a detector with model variance")
    quantity = detector.observable
    if quantity in ELECTRON_COUNT_QUANTITIES:
        quantity = "electrons"
    elif quantity not in ("counted frame", "electron/s"):
        raise ValueError(f"unsupported detector observable {quantity!r}")
    admitted = status_ok(rates.status, unverified=unverified)
    # A refused trial is drawn from zero rates, so a NaN or negative rate of a
    # fatal render cannot trip the detector's checks before it is masked.
    drawn = jax.tree.map(
        lambda x: (
            jnp.where(admitted, x, jnp.zeros((), x.dtype))
            if eqx.is_inexact_array(x)
            else x
        ),
        rates,
    )
    values = _draw(detector, key, drawn, exposure.plan)
    if not jnp.issubdtype(values.dtype, jnp.floating):
        values = values.astype(rates.planet.dtype)
    values = jnp.where(admitted, values, values.dtype.type(jnp.nan))
    image = Image(
        values,
        _detector_grid(sel, None),
        ("band",),
        Measure.integral(),
        quantity,
    )
    policy = {"unverified": "allow"} if unverified == "allow" else {}
    if detector.effective_time_fraction != 1.0:
        policy["effective_time_fraction"] = detector.effective_time_fraction
    built_at = merge_stamps(
        build_stamps(
            producer="coronagraphoto.observe",
            producer_version=__version__,
            detector=type(sel.detector).__name__,
            **policy,
        ),
        quadrature_facts(sampling.quadrature, values=True),
    )
    valid = jnp.broadcast_to(admitted & rates.supported, values.shape)
    return ExposureData(image, exposure, valid=valid, built_at=built_at)
