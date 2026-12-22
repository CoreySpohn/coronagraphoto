"""The shared render core: the per-node program, its host stage and its helpers.

The public readers in :mod:`coronagraphoto.simulation` and the aperture tables
in :mod:`coronagraphoto.aperture` both run the program through :func:`_run`.
"""

import os
from dataclasses import replace
from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete, is_traced, require_tree
from hwoutils.numerics import COARSEST
from hwoutils.precision import PrecisionError, like, precision_of
from hwoutils.provenance import warn_unverified
from optixstuff import (
    INFEASIBLE_RATE,
    NONFINITE,
    OUT_OF_CALIBRATION_DOMAIN,
    Rates,
)
from optixstuff.coronagraph import (
    AbstractImagingCoronagraph,
    AbstractSceneCoronagraph,
    MultiBandCoronagraph,
)
from optixstuff.grids import (
    SkyOrientation,
    coverage,
    footprint_overlap,
    integrate_footprints,
    resample,
)
from optixstuff.spectral import Quadrature, merge_tolerance_nm

# Handedness of the detector axes: this package renders the inside-sphere frame
# only, so every sky-to-detector map is taken at this parity.
_DETECTOR_PARITY = -1


def _detector_grid(sel, orientation):
    """Construct the one sky grid shared by planets, disks and observations."""
    if orientation is not None and orientation.parity != _DETECTOR_PARITY:
        raise ValueError("detector pointing must have parity=-1")
    return replace(sel.detector.grid, orientation=orientation)


def _exposure_grid(sel, pointing):
    """Read the detector grid at the commanded roll."""
    return _detector_grid(sel, SkyOrientation(pointing.roll_deg, _DETECTOR_PARITY))


def _source_offsets_lod(wavelength_nm, pointing, native, positions):
    """Convert sky positions to detector offsets in the source product frame."""
    x, y = pointing.detector_offsets_arcsec(
        positions[0], positions[1], _DETECTOR_PARITY
    )
    lod_arcsec = native.frame.lod_to_arcsec(wavelength_nm)
    return x / lod_arcsec, y / lod_arcsec


def _detector_pixels(grid, scale_nm, product_grid):
    """Express the detector pixels in the aligned axes of a product grid."""
    return replace(
        grid.to_lod(scale_nm, product_grid.frame), orientation=product_grid.orientation
    )


def _shift_keyword(shift_pix):
    """Keyword of a coronagraph read for the detector-frame image shift.

    ``shift_pix`` is in detector pixels, and the pixels every read is given
    (``_detector_pixels``) are the detector's own, so one value serves every
    product and node. Nothing is passed for no shift, so a model without the
    keyword is unaffected.
    """
    return {} if shift_pix is None else {"shift_pix": shift_pix}


def _planet_samples(
    coro, wavelength_nm, scale_nm, grid, pointing, native, positions, shift_pix=None
):
    """Read all planet images, zeroing each source outside the product domain."""
    x, y = _source_offsets_lod(scale_nm, pointing, native, positions)
    psfs = coro.source_psfs(
        wavelength_nm,
        x,
        y,
        grid=_detector_pixels(grid, scale_nm, native),
        **_shift_keyword(shift_pix),
    )
    return jnp.where(psfs.valid[:, None, None], psfs.image.data, 0), psfs.valid


# Disk and galaxy sub-samples per source-cell side.
_DISK_SUBSAMPLE = 4

# The unverified-stamp warning blames the first frame outside this package, the
# caller's line, however many internal layers a public reader has.
_OWN_FRAMES = (os.path.join(os.path.dirname(__file__), ""),)


def _node_rates(
    wavelength_nm,
    band_center_nm,
    coro,
    scene,
    sel,
    time_d,
    speckle_time_d,
    grid,
    pointing,
    positions,
    node,
    samples,
    shift_pix=None,
    defer_scenes=False,
):
    """Render the photon rates at one node.

    For a band-averaged product, ``samples`` holds the planet source images
    read once per observing band at its centre. This node weights the images
    by its planet flux and gain. The electron reader applies its detector terms.

    ``node`` holds this node's row of ``Scene.sources``: ``star`` (the
    node-effective stellar photon flux density, with its scale), ``planets``
    (one node-effective photon flux density per planet), ``field_sources`` (the
    same per field source, or None), ``sky_radiance`` (the
    local-zodi radiance in photons s^-1 m^-2 nm^-1 sr^-1, or None for no local
    zodi), ``field_galaxies`` (the total flux density of each resolved field
    galaxy, with its centre ``galaxy_centres``, or None), ``diameter`` (stellar
    angular diameter in arcsec) and ``node_star``, the star the disk is
    rendered against. Returns the
    component images, two booleans (ny, nx) of detector pixels covered at
    this node: the static coverage, the AND of ``coverage`` over every
    coronagraph product the render reads, each with the reach of the read
    ``resample`` performs, and the coverage of the speckle field's grid (all
    True without a field), and the int32 status word for speckles
    and lit planets outside the source domain. Nothing is reflected or
    extrapolated, so the light at an uncovered pixel is not modeled; the
    caller zeroes it.

    With ``defer_scenes`` the disk and the galaxies are not passed through the
    scene operator here. Their node flux, times the node gain, is returned as
    cell-integral Images on the operator's source grid under
    ``components["scenes"]`` (keys ``exozodi`` and ``field_sources``), and
    ``exozodi`` is zero and ``field_sources`` holds the point sources only. The
    caller sums those Images over the band's nodes and applies the operator
    once to the sum, which is the same result because the operator is linear
    and the same at every node (the model's ``scene_operator_achromatic``).
    """
    speckle = sel.speckle
    # A band average already includes the chromatic blur across its band.
    scale_nm = coro.scale_wavelength_nm(wavelength_nm, band_center_nm)
    products = coro.at_wavelength(wavelength_nm)
    native = products.source_grid
    gain = sel.effective_area_m2(wavelength_nm)

    detector_pixels = partial(_detector_pixels, grid, scale_nm)
    shift = _shift_keyword(shift_pix)

    def onto_detector(image):
        # Native coordinates describe detector axes, so attach the live pointing
        # only after the coronagraph has rendered its instrumental response.
        product_grid = replace(
            image.grid.to_arcsec(wavelength_nm), orientation=grid.orientation
        )
        return resample(
            replace(image, grid=product_grid), grid, shift_pix=shift_pix
        ).data

    phi_star = node["star"]
    diameter = node["diameter"]
    stellar = coro.stellar_map(
        wavelength_nm,
        diameter / products.stellar_grid.frame.lod_to_arcsec(scale_nm),
        grid=detector_pixels(products.stellar_grid),
        **shift,
    )
    leakage = stellar.data
    speckle_covered = jnp.ones(grid.shape, bool)
    word = jnp.zeros((), jnp.int32)
    supported = coverage(
        products.stellar_grid,
        detector_pixels(products.stellar_grid),
        reconstruction=stellar.reconstruction,
        measure=stellar.measure,
        shift_pix=shift_pix,
    )
    if speckle is not None:
        # The field owns its native lod grid, Frame and reconstruction, and
        # ends where its data end: its grid, narrowed by its data mask when
        # its array is wider than its data. The event time is converted by the
        # field's ``elapsed_s`` from the event stated on the field's own epoch
        # (``speckle_time_d``), which refuses a float32 time at a nonzero
        # epoch. Its coverage is kept apart from the static products'. The
        # excess is signed (coherent interference can lower the floor); only
        # the total leakage is clipped at zero below.
        realization = speckle.realize(
            wavelength_nm=wavelength_nm, elapsed_s=speckle.elapsed_s(speckle_time_d)
        )
        excess = realization.image
        word = realization.status
        leakage = leakage + onto_detector(excess)
        speckle_covered = coverage(
            replace(excess.grid.to_arcsec(wavelength_nm), orientation=grid.orientation),
            grid,
            reconstruction=excess.reconstruction,
            measure=excess.measure,
            valid=speckle.data_mask(),
            shift_pix=shift_pix,
        )
    # A guard on the star plus the signed speckle excess: a star read alone is
    # positive wherever it is supported, so this binds only on an excess.
    leakage = gain * phi_star * jnp.maximum(leakage, 0)

    zero = jnp.zeros_like(leakage)
    planet = field = zero
    if positions is not None:
        if samples is None:
            samples = _planet_samples(
                coro,
                wavelength_nm,
                scale_nm,
                grid,
                pointing,
                native,
                positions,
                shift_pix,
            )
        # Planets first, then field sources, on one set of source images.
        n_planets = node["planets"].shape[0]
        samples, valid = samples
        missing = jnp.any((node["planets"] > 0) & ~valid[:n_planets])
        word = word | jnp.where(missing, OUT_OF_CALIBRATION_DOMAIN, 0).astype(jnp.int32)
        planet = gain * jnp.einsum("k,kyx->yx", node["planets"], samples[:n_planets])
        if node["field_sources"] is not None:
            field = gain * jnp.einsum(
                "f,fyx->yx", node["field_sources"], samples[n_planets:]
            )

    omega_sr = grid.cell_area("sr")
    local = zero
    sky_radiance = node["sky_radiance"]
    if sky_radiance is not None:
        sky_map = coro.uniform_sky_map(
            wavelength_nm,
            grid=detector_pixels(products.sky_grid),
            **shift,
        )
        local = (gain * sky_radiance * omega_sr) * sky_map.data
        supported = supported & coverage(
            products.sky_grid,
            detector_pixels(products.sky_grid),
            reconstruction=sky_map.reconstruction,
            measure=sky_map.measure,
            shift_pix=shift_pix,
        )

    disk = zero
    deferred = {}
    galaxies = node["field_galaxies"]
    if galaxies is not None and shift_pix is not None:
        raise NotImplementedError(
            "resolved field galaxies cannot be rendered with a hardware image "
            "offset yet: the scene render takes no image shift; remove the "
            "offset or the galaxies"
        )
    if scene.disk is not None or galaxies is not None:
        # The operator deposits cell integrals at the source cell centers.
        # Refine its full grid so light off the detector can scatter onto it.
        sources = coro.scene_grid
        fine = sources.refined(_DISK_SUBSAMPLE)
        sky_grid = replace(fine.to_arcsec(scale_nm), orientation=grid.orientation)
        overlap = footprint_overlap(fine, sources)
        pixels = detector_pixels(native)

        def project(name, radiance):
            radiance = replace(radiance, data=like(radiance.data, band_center_nm))
            cells = integrate_footprints(
                replace(radiance.integrated(), grid=fine), overlap
            )
            if defer_scenes:
                deferred[name] = replace(cells, data=gain * cells.data)
                return zero
            rendered = coro.render_scene(cells, wavelength_nm, grid=pixels, **shift)
            return gain * rendered.image.data

        if scene.disk is not None:
            radiance = scene.photon_radiance(
                wavelength_nm, time_d, grid=sky_grid, star=node["node_star"]
            )
            disk = project("exozodi", radiance)
        if galaxies is not None:
            radiance = scene.field_galaxy_radiance(
                galaxies, node["galaxy_centres"], grid=sky_grid
            )
            field = field + project("field_sources", radiance)
        supported = supported & coverage(native, pixels, shift_pix=shift_pix)

    # The warm telescope radiates uniformly: no coronagraph factor, system
    # throughput, flux scale or sky transmission, only the pixel solid angle.
    # A cold instrument reads exactly zero; a custom model is honored by its hook.
    thermal_per_pixel = sel.thermal_photon_rate_per_sr(wavelength_nm) * omega_sr
    thermal = jnp.broadcast_to(thermal_per_pixel, grid.shape)
    components = dict(
        planet=planet,
        star_leakage=leakage,
        local_zodi=local,
        exozodi=disk,
        thermal=thermal,
        field_sources=field,
    )
    if deferred:
        components["scenes"] = deferred
    return components, supported, speckle_covered, word


def _routed_children(coro, quadrature):
    """Select, on the host, which coronagraph models a quadrature can reach.

    For averaged products, return the covering child index for each observing
    band. For single-wavelength products, return the children the real nodes
    can select, in dispatch order (all children when the nodes are traced). A
    single product has one model, index 0.
    """
    models = coro.coronagraphs if isinstance(coro, MultiBandCoronagraph) else (coro,)
    nodes = quadrature.nodes_nm
    if isinstance(coro, MultiBandCoronagraph) and coro.band_averaged:
        # One branch per observing band, even when child bandpasses overlap.
        indices = {id(model): i for i, model in enumerate(models)}
        return tuple(
            indices[id(coro.coronagraph_for_band(band))] for band in quadrature.bands
        )
    if isinstance(coro, MultiBandCoronagraph) and not is_traced(nodes):
        return _node_child_ids(models, quadrature)
    return tuple(range(len(models)))


def _band_ids(coro, scene, quadrature):
    """Select the coronagraph models the program needs and check they can image.

    The indices are those of :func:`_routed_children`; a scene with a disk
    needs a scene-capable model.
    """
    models = coro.coronagraphs if isinstance(coro, MultiBandCoronagraph) else (coro,)
    ids = _routed_children(coro, quadrature)
    for i in ids:
        if not isinstance(models[i], AbstractImagingCoronagraph):
            raise TypeError("image formation requires an AbstractImagingCoronagraph")
        if (
            scene.disk is not None or scene.field_galaxies is not None
        ) and not isinstance(models[i], AbstractSceneCoronagraph):
            raise TypeError(
                "a system with a disk or field galaxies requires an "
                "AbstractSceneCoronagraph"
            )
    return ids


def _identity(fn):
    return fn


def _planet_positions(scene, time_d, ref):
    """Read sky positions and retain the ephemeris for other source reads."""
    times = jnp.atleast_1d(time_d)
    ephemeris = scene.ephemeris(times)
    return ephemeris, like(scene.positions(times, ephemeris=ephemeris), ref)


def _galaxy_centres(scene, observer, time_d, ref, ephemeris):
    """Read the field galaxies' star-relative centres at one time, ``(2, G)``."""
    times = jnp.atleast_1d(time_d)
    centres = scene.field_galaxy_offsets(times, observer, ephemeris=ephemeris)
    return like(centres[:, :, 0], ref)


def _field_offsets(scene, observer, time_d, ref, ephemeris):
    """Read the field sources' star-relative offsets with the shared ephemeris."""
    times = jnp.atleast_1d(time_d)
    return like(scene.field_offsets(times, observer, ephemeris=ephemeris), ref)


def _covering_models(models, wavelength_nm, xp):
    """Compare inclusive band edges on the common float32 wavelength grid.

    Expand the host edges by the spectral merge tolerance. Comparing at the
    coarsest precision lets concrete and traced nodes make the same choice.
    The original wavelength still supplies the radiometric read.
    """
    edges = np.array(
        [(m.bandpass.low_nm, m.bandpass.high_nm) for m in models], dtype=np.float64
    )
    direction = np.array([1, -1], dtype=COARSEST)
    expanded = edges - direction * merge_tolerance_nm(edges)
    limits = expanded.astype(COARSEST)
    # Round each threshold inward so the common grid adds no extra slack.
    limits = np.where(
        direction * (limits - expanded) < 0,
        np.nextafter(limits, direction * np.inf),
        limits,
    )
    wave = xp.asarray(wavelength_nm, dtype=COARSEST)
    return (limits[:, 0] <= wave) & (wave <= limits[:, 1])


def _host_child_indices(models, wavelengths_nm):
    """Select the first covering child for each concrete wavelength, in order."""
    waves = np.asarray(wavelengths_nm)
    covered = _covering_models(models, waves[:, None], np)
    missing = np.flatnonzero(~covered.any(axis=1))
    if missing.size:
        raise ValueError(f"No coronagraph bandpass covers {waves[missing[0]]} nm")
    return covered.argmax(axis=1)


def _node_child_ids(models, quadrature):
    """Select real nodes' children on the host, in dispatch order."""
    rows = np.asarray(quadrature.nodes_nm)
    real = np.concatenate(
        [row[:n] for row, n in zip(rows, _real_counts(quadrature), strict=True)]
    )
    selected = _host_child_indices(models, np.unique(real))
    return tuple(int(i) for i in np.unique(selected))


def _band_center_dtype(quadrature, sel):
    """Floating working precision for a band center, even with integer nodes."""
    floating = (
        values
        for values in (quadrature.nodes_nm, quadrature.weights_nm)
        if jnp.issubdtype(values.dtype, jnp.floating)
    )
    return jnp.result_type(sel.flux_scale, *floating)


def _band_centers(quadrature, sel):
    """Band centers in the floating working precision, including for integer nodes."""
    return jnp.asarray(
        [band.center_nm for band in quadrature.bands],
        dtype=_band_center_dtype(quadrature, sel),
    )


def _node_function(
    models,
    scene,
    sel,
    quadrature,
    resolution,
    pointing,
    grid,
    ephemeris,
    positions,
    galaxy_centres,
    time_d,
    speckle_time_d,
    centers,
    uniform_sky,
    band_branches,
    shift_pix=None,
    defer_scenes=False,
):
    """Return the checkpointed function for one node's rates and pixel support.

    ``w`` is the traced node wavelength and ``(i, j)`` its band and node index
    in the sampling's quadrature. The sources are read once, on the sampling's
    quadrature and resolution, and each node takes its row. Works for any model
    count; the result is ``(components, static, speckle, word)``, the static
    and speckle coverage and the speckle status word of :func:`_node_rates`. A
    node outside every declared band adds NONFINITE to its word.

    A band-averaged product's planet source images are read once per observing
    band at its centre and passed into the checkpoint. Each node weights them
    by its flux and gain, with detector terms applied per node for electrons.
    With no planet positions the planet term is zero, and without field
    sources the field term is. ``positions`` holds the planets' offsets then
    the field sources', and both are read as one batch of source images. The
    local zodi is the
    scene model's node-effective radiance for its sky frame at observation
    time. With ``uniform_sky`` it is one photon s^-1 m^-2 nm^-1 sr^-1 at every
    wavelength (still absent when the scene has no local zodi).

    The returned function is wrapped in :func:`jax.checkpoint`, so reverse-mode
    differentiation recomputes one node on the backward pass instead of
    holding every node's intermediates of the coronagraph synthesis. Forward
    evaluation and forward-mode differentiation are unchanged. Under
    ``jax.disable_jit()`` the wrapper is skipped, because a checkpoint traces its
    body even eagerly and eager debugging then loses concrete values.

    With ``defer_scenes`` the node leaves the disk and galaxies in front of the
    scene operator (see :func:`_node_rates`). Each band then picks its child on
    the host, so the node function must be called with a Python band index.
    """
    zodi = scene.local_zodi

    # A uniform sky reads no zodi, so a model that needs a sightline is not
    # asked for one.
    read = (
        eqx.tree_at(lambda s: s.local_zodi, scene, None, is_leaf=lambda x: x is None)
        if uniform_sky
        else scene
    )
    sources = read.sources(
        quadrature,
        resolution,
        jnp.atleast_1d(time_d),
        ephemeris=ephemeris,
    )
    star_nodes = like(sources.star[..., 0], centers)
    planet_nodes = like(sources.planets[..., 0], centers)
    field_nodes = (
        None
        if sources.field_sources is None
        else like(sources.field_sources[..., 0], centers)
    )
    galaxy_nodes = (
        None
        if sources.field_galaxies is None or galaxy_centres is None
        else like(sources.field_galaxies[..., 0], centers)
    )
    zodi_nodes = None
    if zodi is not None and not uniform_sky:
        zodi_nodes = like(sources.local_zodi[..., 0], centers)
    diameter = like(sources.star_diameter_arcsec, centers)

    def row(w, i, j):
        if zodi is None:
            sky = None
        elif uniform_sky:
            sky = jnp.ones_like(w, dtype=centers.dtype)
        else:
            sky = zodi_nodes[i, j]
        return dict(
            star=star_nodes[i, j],
            planets=planet_nodes[i, j],
            field_sources=None if field_nodes is None else field_nodes[i, j],
            field_galaxies=None if galaxy_nodes is None else galaxy_nodes[i, j],
            galaxy_centres=galaxy_centres,
            sky_radiance=sky,
            diameter=diameter,
            node_star=sources.node_star(i, j) if scene.disk is not None else None,
        )

    def with_model(model):
        return lambda w, i, j, samples=None: _node_rates(
            w,
            centers[i],
            model,
            scene,
            sel,
            time_d,
            speckle_time_d,
            grid,
            pointing,
            positions,
            row(w, i, j),
            samples,
            shift_pix,
            defer_scenes,
        )

    remat = _identity if jax.config.jax_disable_jit else jax.checkpoint

    if len(models) == 1:
        return remat(with_model(models[0]))

    branches = [with_model(m) for m in models]
    if band_branches is not None and defer_scenes:
        # The children's source grids may differ, so their results cannot share
        # one switch. The band index is a Python int when the node is called, so
        # the owning child is picked before the checkpoint traces its arguments.
        return lambda w, i, j, samples=None: remat(branches[band_branches[i]])(
            w, i, j, samples
        )
    if band_branches is not None:
        indices = jnp.asarray(band_branches)
        return remat(
            lambda w, i, j, samples=None: jax.lax.switch(
                indices[i], branches, w, i, j, samples
            )
        )

    def node(w, i, j):
        covering = _covering_models(models, w, jnp)
        covered = jnp.any(covering)
        rates, static, speckle, word = jax.lax.switch(
            jnp.argmax(covering), branches, w, i, j
        )
        # A node outside every declared band has no performance model.
        return (
            jax.tree.map(lambda x: jnp.where(covered, x, x.dtype.type(jnp.nan)), rates),
            static,
            speckle,
            word | jnp.where(covered, 0, NONFINITE).astype(jnp.int32),
        )

    return remat(node)


# Terms that read a coronagraph product. Thermal emission is uniform and reads
# none, so it stays where the products end (and the aperture record reads one
# pixel of it).
_PRODUCT_TERMS = ("planet", "star_leakage", "local_zodi", "exozodi", "field_sources")


def _zero_unsupported(values, supported):
    """Set the product-read terms to zero where ``supported`` is False.

    A band-integrated pixel is unsupported when any node of its band is, so the
    zero covers every node of the band and integrating the spectral record
    equals the streamed electrons.
    """
    # A NaN from a node outside every declared band is a different failure and
    # stays NaN.
    return {
        name: jnp.where(supported, x, jnp.where(jnp.isnan(x), x, 0))
        if name in _PRODUCT_TERMS
        else x
        for name, x in values.items()
    }


def _real_counts(quadrature):
    """Real nodes of each band from the static layout; every node if unknown."""
    if quadrature.pieces is None:
        return (quadrature.nodes_nm.shape[1],) * len(quadrature.bands)
    return tuple(sum(n for *_, n in band) for band in quadrature.pieces)


def _real_nodes(quadrature):
    """Band index, node index and padded-slot source of the real nodes, as host arrays.

    The first two list every real node in band order. ``source`` has the
    quadrature's (W, Q) shape, flattened, and gives for each slot the position of
    its node in that list; a padded slot points at the first real node of its
    band.
    """
    counts = _real_counts(quadrature)
    q = quadrature.nodes_nm.shape[1]
    bands = np.concatenate([np.full(n, i) for i, n in enumerate(counts)])
    nodes = np.concatenate([np.arange(n) for n in counts])
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    slot = np.where(
        np.arange(q)[None, :] < np.asarray(counts)[:, None], np.arange(q), 0
    )
    source = (starts[:, None] + slot).ravel()
    return jnp.asarray(bands), jnp.asarray(nodes), jnp.asarray(source)


def _apply_scene_operator(total, model, center, grid, shift_pix):
    """Pass a band's summed scene electrons through the operator, once.

    ``total`` holds the band's electron rates and, under ``scenes``, the summed
    cell-integral disk and galaxy Images in front of the operator. Returns the
    rates with the rendered disk in ``exozodi`` and the rendered galaxies added
    to ``field_sources``.
    """
    total = dict(total)
    scenes = total.pop("scenes", {})
    native = model.at_wavelength(center).source_grid
    pixels = _detector_pixels(grid, model.scale_wavelength_nm(center, center), native)
    shift = _shift_keyword(shift_pix)
    for name, cells in scenes.items():
        rendered = model.render_scene(cells, center, grid=pixels, **shift)
        total[name] = total[name] + rendered.image.data
    return total


@eqx.filter_jit
def _render(scene, sel, *args, **kwargs):
    """Average the shifted optical pixel integrals before applying detector noise."""
    render = partial(_render_at_shift, scene, sel, *args, **kwargs)
    response = getattr(sel.detector, "response", None)
    if response is None:
        return render()
    if scene.disk is not None or scene.field_galaxies is not None:
        # The scene render returns light already integrated over pixels. Reading
        # that image at displaced pixels would integrate it a second time.
        raise NotImplementedError(
            "charge diffusion cannot be applied to a disk or resolved field "
            "galaxies yet: the scene render takes no image shift; remove them "
            "from the scene or use a detector with response=None"
        )
    offsets, weights = response.displacements(sel.detector.pixel_pitch_um)

    # Diffusion commutes with pixel integration. Query the optics for each
    # displaced box, including light beyond the edge of the detector.
    def step(carry, node):
        xy, weight = node
        total, static, speckle, word = carry
        values, static_xy, speckle_xy, word_xy = render(diffusion_xy=xy)
        return (
            jax.tree.map(lambda a, v: a + like(weight, v) * v, total, values),
            static & static_xy,
            speckle & speckle_xy,
            word | word_xy,
        ), None

    template = (
        render(diffusion_xy=offsets[0])
        if jax.config.jax_disable_jit
        else jax.eval_shape(lambda xy: render(diffusion_xy=xy), offsets[0])
    )
    values, static, speckle, word = jax.tree.map(
        lambda x: jnp.zeros(x.shape, x.dtype), template
    )
    initial = (values, ~static, ~speckle, word)
    total, static, speckle, word = jax.lax.scan(step, initial, (offsets, weights))[0]
    kept = static if kwargs["static_beyond_speckle"] else static & speckle
    if kwargs["kind"] == "photons":
        kept = kept[:, None]
    return _zero_unsupported(total, kept), static, speckle, word


def _render_at_shift(
    scene,
    sel,
    observer,
    coro,
    pointing,
    time_d,
    speckle_time_d,
    quadrature,
    resolution,
    *,
    kind,
    band_ids,
    companions_and_field,
    uniform_sky,
    image_offset=True,
    static_beyond_speckle=False,
    diffusion_xy=None,
):
    """Render every node of one observation as a single traced program.

    Returns the component images, the (W, ny, nx) static and speckle
    support, and the trial status word, the bitwise or of every node's speckle
    word, which :func:`_run` wraps in the Rates record. The product terms
    are zeroed where the strict support (both) is False, or only where the
    static support is False when ``static_beyond_speckle``. Without
    ``companions_and_field`` the planets, field point sources and field
    galaxies are not rendered; without ``image_offset`` the hardware image
    offset is not applied, so the image is in the unshifted detector frame.
    """
    models = (coro,)
    band_branches = None
    if isinstance(coro, MultiBandCoronagraph):
        # Several observing bands can use the same averaged product. Trace
        # its renderer only once and select that branch for each of its bands.
        model_ids = tuple(dict.fromkeys(band_ids))
        models = tuple(coro.coronagraphs[i] for i in model_ids)
        if coro.band_averaged:
            band_branches = tuple(model_ids.index(i) for i in band_ids)
    grid = _exposure_grid(sel, pointing)
    offset = sel.image_offset_arcsec() if image_offset else None
    shift_pix = None if offset is None else grid.shift_to_pixels(offset)
    if diffusion_xy is not None:
        shift_pix = diffusion_xy if shift_pix is None else shift_pix + diffusion_xy
    centers = _band_centers(quadrature, sel)
    time_d = like(time_d, centers)
    if speckle_time_d is not None:
        speckle_time_d = like(speckle_time_d, centers)
    ephemeris, positions, galaxy_centres = None, None, None
    if companions_and_field:
        offsets = []
        if scene.planets:
            ephemeris, planet_positions = _planet_positions(scene, time_d, centers)
            offsets.append(planet_positions[:, :, 0])
        if scene.field_sources is not None:
            if ephemeris is None:
                ephemeris = scene.ephemeris(jnp.atleast_1d(time_d))
            offsets.append(
                _field_offsets(scene, observer, time_d, centers, ephemeris)[:, :, 0]
            )
        if offsets:
            positions = jnp.concatenate(offsets, axis=1)
        if scene.field_galaxies is not None:
            if ephemeris is None:
                ephemeris = scene.ephemeris(jnp.atleast_1d(time_d))
            galaxy_centres = _galaxy_centres(
                scene, observer, time_d, centers, ephemeris
            )

    # A band-averaged product places the disk and galaxies through one fixed
    # operator, so their flux is summed over a band's nodes (with the node
    # weights and yield) and the operator applied once. An operator that does
    # not declare itself achromatic, and photon rates, which keep their nodes,
    # render per node.
    owners = (0,) * len(quadrature.bands) if band_branches is None else band_branches
    fold = (
        kind == "electrons"
        and coro.band_averaged
        and (scene.disk is not None or galaxy_centres is not None)
        and all(models[owner].scene_operator_achromatic for owner in set(owners))
    )
    node = _node_function(
        models,
        scene,
        sel,
        quadrature,
        resolution,
        pointing,
        grid,
        ephemeris,
        positions,
        galaxy_centres,
        time_d,
        speckle_time_d,
        centers,
        uniform_sky,
        band_branches,
        shift_pix,
        fold,
    )
    reuse_samples = positions is not None and coro.band_averaged

    def band_samples(i):
        model = models[0 if band_branches is None else band_branches[i]]
        center = centers[i]
        native = model.at_wavelength(center).source_grid
        scale_nm = model.scale_wavelength_nm(center, center)
        return _planet_samples(
            model, center, scale_nm, grid, pointing, native, positions, shift_pix
        )

    if kind == "photons":
        shape = quadrature.nodes_nm.shape
        bands, nodes, source = _real_nodes(quadrature)
        per_band = [band_samples(i) for i in range(shape[0])] if reuse_samples else []
        # Stacking promotes every band to one dtype, so children that read in
        # different dtypes keep the per-node read here.
        samples = (
            jax.tree.map(lambda *rows: jnp.stack(rows), *per_band)
            if per_band and len({images.dtype for images, _ in per_band}) == 1
            else None
        )

        def mapped(indices):
            w, i, j = indices
            if samples is None:
                return node(w, i, j)
            return node(w, i, j, jax.tree.map(lambda row: row[i], samples))

        values, static, speckle, words = jax.lax.map(
            mapped,
            (quadrature.nodes_nm[bands, nodes], bands, nodes),
        )
        # Each padded slot repeats the first real node of its band.
        values = jax.tree.map(
            lambda x: x[source].reshape((*shape, *grid.shape)), values
        )
        static, speckle = (
            jnp.all(c[source].reshape((*shape, *grid.shape)), axis=1)
            for c in (static, speckle)
        )
        kept = static if static_beyond_speckle else static & speckle
        status = jnp.bitwise_or.reduce(words)
        return _zero_unsupported(values, kept[:, None]), static, speckle, status

    # Stream each band with its accumulated rate, shared PSFs and one node image.
    def render_band(i):
        row = quadrature.band(i)
        band_node = partial(node, samples=band_samples(i)) if reuse_samples else node

        def read_node(node_and_weight):
            w, weight, j = node_and_weight
            components, static_node, speckle_node, word_node = band_node(w, i, j)
            components = dict(components)
            scenes = components.pop("scenes", {})
            single = Quadrature(row.bands, w[None, None], weight[None, None])
            photons = Rates(
                single,
                "photon",
                status=word_node,
                **jax.tree.map(lambda x: x[None, None], components),
            )
            electrons = sel.detector.electrons(photons)
            values = {name: getattr(electrons, name)[0] for name in components}
            if scenes:
                # The detector yield and the node weight are linear, so they
                # apply to the scene flux in front of the operator.
                yielded = sel.detector.electrons(
                    Rates(
                        single,
                        "photon",
                        status=word_node,
                        **{k: image.data[None, None] for k, image in scenes.items()},
                    )
                )
                values["scenes"] = {
                    k: replace(image, data=getattr(yielded, k)[0])
                    for k, image in scenes.items()
                }
                return (
                    values,
                    static_node,
                    speckle_node,
                    electrons.status | yielded.status,
                )
            return values, static_node, speckle_node, electrons.status

        def step(carry, node_and_weight):
            total, static, speckle, word = carry
            values, static_node, speckle_node, word_node = read_node(node_and_weight)
            return (
                jax.tree.map(lambda a, b: a + b, total, values),
                static & static_node,
                speckle & speckle_node,
                word | word_node,
            ), None

        real = _real_counts(quadrature)[i]
        xs = (row.nodes_nm[0, :real], row.weights()[0, :real], jnp.arange(real))
        # The detector result sets each carry's dtype. Keep every node in the
        # same scan so the reduction order and checkpointing stay the same.
        first = jax.tree.map(lambda x: x[0], xs)
        template, _, _, _ = (
            read_node(first)
            if jax.config.jax_disable_jit
            else jax.eval_shape(read_node, first)
        )
        initial = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), template)
        everywhere = jnp.ones(grid.shape, bool)
        clean = jnp.zeros((), jnp.int32)
        total, static, speckle, status = jax.lax.scan(
            step, (initial, everywhere, everywhere, clean), xs
        )[0]
        if fold:
            total = _apply_scene_operator(
                total,
                models[0 if band_branches is None else band_branches[i]],
                centers[i],
                grid,
                shift_pix,
            )
        kept = static if static_beyond_speckle else static & speckle
        return _zero_unsupported(total, kept), static, speckle, status

    rows = [render_band(i) for i in range(len(quadrature.bands))]
    return (
        jax.tree.map(lambda *x: jnp.stack(x), *(row[0] for row in rows)),
        jnp.stack([row[1] for row in rows]),
        jnp.stack([row[2] for row in rows]),
        jnp.bitwise_or.reduce(jnp.stack([row[3] for row in rows])),
    )


def _scalar_event_times(time_d, speckle_time_d):
    """Return the event time on each epoch as a scalar, preserving precision.

    Args:
        time_d: The event time on the scene's epoch.
        speckle_time_d: The event time on the speckle field's epoch, or None.

    Returns:
        The scalar scene and speckle times, with None for an absent speckle time.

    Raises:
        ValueError: An event clock does not contain exactly one time.
    """
    if np.size(time_d) != 1:
        raise ValueError(
            f"exposure.time_d has shape {np.shape(time_d)}. An event has one start "
            "time. Map a stacked event with jax.vmap for several times."
        )

    def scalar(time):
        if isinstance(time, jax.Array) or is_traced(time):
            return jnp.reshape(time, ())
        return np.reshape(time, ())

    return scalar(time_d), None if speckle_time_d is None else scalar(speckle_time_d)


def _run(
    scene,
    sel,
    coro,
    exposure,
    clocks,
    sampling,
    kind,
    *,
    observer=None,
    companions_and_field=True,
    uniform_sky=False,
    image_offset=True,
    static_beyond_speckle=False,
):
    """Run the shared program for one scene, selected instrument and event.

    ``clocks`` is the pair ``(time_d, speckle_time_d)`` stated on the scene's
    epoch and on the speckle field's epoch. ``observer`` is the observatory's
    trajectory, which places the field sources and galaxies (see
    :func:`_scene_observer`). The compiled stage receives leaves
    and structure only, never the event or the sampling object.
    ``companions_and_field`` and ``image_offset`` are as in :func:`_render`.

    The record always carries both flags: ``supported`` is the static support
    AND the speckle field's, and ``static_supported`` the static support alone
    (the two are equal without a field). Its status word merges the speckle
    realization's words, a node outside every declared band (NONFINITE), and
    for electrons the detector's yield. Electron rates leave through
    ``sel.detector_frame``, which tags the record as the detector frame.
    """
    pedestal = exposure.pedestal_e_per_s
    if is_concrete(pedestal) and np.any(np.asarray(pedestal) != 0):
        raise ValueError(
            "this rate route cannot apply an electronic pedestal; set "
            "pedestal_e_per_s=0 and pass the offset to the detector separately"
        )
    quadrature = sampling.quadrature
    values, static, speckle, status = _render(
        scene,
        sel,
        observer,
        coro,
        exposure.pointing,
        *clocks,
        quadrature,
        sampling.resolution,
        kind=kind,
        band_ids=_band_ids(coro, scene, quadrature),
        companions_and_field=companions_and_field,
        uniform_sky=uniform_sky,
        image_offset=bool(image_offset),
        # Structure, not a value: a NumPy or JAX boolean is read on the host so
        # that filter_jit does not trace it.
        static_beyond_speckle=bool(static_beyond_speckle),
    )
    status = status | jnp.where(jnp.any(pedestal != 0), INFEASIBLE_RATE, 0).astype(
        jnp.int32
    )
    axis, carrier = (
        (quadrature, "photon") if kind == "photons" else (quadrature.bands, "electron")
    )
    rates = Rates(
        axis,
        carrier,
        supported=static & speckle,
        static_supported=static,
        status=status,
        **values,
    )
    return rates if kind == "photons" else sel.detector_frame(rates)


def _refuse_numpy_leaves(scene):
    """Raise ``TypeError`` naming every NumPy leaf of the scene.

    A NumPy leaf is the one violation that can stand in for a value the host
    build depends on, so it is refused here with its path, by the same walk as
    ``require_tree`` (it enters a user's own Module nested in the scene). The
    other leaf violations of the rule (weak scalars, Python numbers, a float
    dtype that is not the active one) are still produced by the libraries that
    build scenes and are left to those constructors; widen this to
    ``require_tree`` once they convert every field. Tracers are never NumPy
    leaves, so a scene under ``jit`` passes.
    """
    try:
        require_tree(scene)
    except TypeError as err:
        lines = [x for x in str(err).splitlines() if x.endswith("(NumPy leaf)")]
        if lines:
            raise TypeError(
                "the scene holds NumPy leaves; build it through its constructors, or "
                "pass replacement values through as_float_leaf or as_leaf:\n"
                + "\n".join(lines)
            ) from None


def _require_on_axis(exposure):
    """Reject explicit pointing offsets before reading any exposure data."""
    if exposure.pointing.offset_mas is not None:
        raise NotImplementedError(
            "coronagraphoto does not yet render pointing offsets; use offset_mas=None"
        )


def _check_render_inputs(scene, observatory, exposure, sampling):
    """Require on-axis pointing and check render precision and scene leaves."""
    _require_on_axis(exposure)
    precision_of(observatory)
    precision_of(exposure)
    precision_of(sampling)
    _refuse_numpy_leaves(scene)


def _on_epoch(exposure, epoch, owner, remedy):
    """The event time on another epoch, with a refusal that names its owner."""
    try:
        return exposure.on_epoch(epoch).time_d
    except PrecisionError as error:
        raise PrecisionError(
            f"the event time cannot be stated on the epoch of {owner}: the event "
            f"is on {exposure.epoch!r} and {owner} is on {epoch!r}, and a float32 "
            f"time has no form at that offset. To fix it, {remedy}."
        ) from error


def _require_servable(scene, coro, quadrature):
    """Refuse a scene or band a coronagraph model declares it cannot serve.

    Host only, the pattern of the freshness check: a model that defines
    ``require_servable`` is asked with the concrete node wavelengths and the
    star's angular diameter, and a traced value is left to the model's
    documented in-graph behavior (a traced finite diameter reads as NaN).
    """
    models = coro.coronagraphs if isinstance(coro, MultiBandCoronagraph) else (coro,)
    try:
        routed = _routed_children(coro, quadrature)
    except ValueError:
        # A node no child covers is the renderer's own refusal, raised where
        # the render needs the component; a planet-free query never does.
        return
    asked = [models[i] for i in routed if hasattr(models[i], "require_servable")]
    if not asked:
        return
    diameter = scene.star.angular_diameter_arcsec(scene.dist_pc)
    nodes = quadrature.nodes_nm
    if not is_traced(nodes):
        nodes = np.concatenate(
            [np.asarray(nodes)[i, :n] for i, n in enumerate(_real_counts(quadrature))]
        )
    for model in asked:
        model.require_servable(nodes, diameter)


def _host_stage(scene, observatory, exposure, sampling):
    """Run the host checks and translations that precede every render.

    Selects the configuration, binds its coronagraph once, checks the event
    against the sampling, states the event time on the scene's epoch and on the
    speckle field's own epoch (in binary64 on the host, before any precision
    cast), then refuses an explicit offset and mixed precision. Facts of the
    event the sampling cannot verify are warned about on concrete inputs.

    Args:
        scene: The target scene.
        observatory: The observatory the exposure is rendered with.
        exposure: The commanded event.
        sampling: The wavelength rule built for the event.

    Returns:
        ``(sel, coronagraph, time_d, speckle_time_d)``; the last is None
        without a speckle field.
    """
    sel = observatory.select(exposure.instrument)
    sel.require_imager()
    # A closed-over relay builds its entrance field here. Keep it concrete
    # so aperture probes can check this same binding during tracing.
    with jax.ensure_compile_time_eval():
        coro = sel.coronagraph
    if exposure.bands != sampling.bands:
        # check_event admits a sampling that refines the commanded bands (a
        # dispersed exposure); an imager render has one plane per sampling band.
        raise ValueError(
            "the event bands differ from the sampling bands: "
            f"{exposure.bands!r} vs {sampling.bands!r}"
        )
    unverified = sampling.check_event(exposure, selected=sel, scene=scene)
    if is_concrete(scene, observatory, exposure, sampling):
        warn_unverified(
            unverified,
            what="spectral sampling",
            skip_file_prefixes=_OWN_FRAMES,
        )
    time_d = _on_epoch(
        exposure,
        scene.epoch,
        "the scene",
        "build the event on the scene epoch from the original host date",
    )
    field = sel.speckle
    speckle_time_d = (
        None
        if field is None
        else _on_epoch(
            exposure,
            field.epoch,
            sel.owner_path("speckle"),
            "move the field onto the event epoch with a zero epoch_d, "
            "or run the float64 lane",
        )
    )
    _check_render_inputs(scene, observatory, exposure, sampling)
    _require_servable(scene, coro, sampling.quadrature)
    return sel, coro, time_d, speckle_time_d
