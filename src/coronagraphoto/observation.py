"""What an exposure collects and records on average.

:func:`collect` follows the light of one prepared exposure to the charge in the pixels,
component by component, and :func:`read` makes the mean record from all of that charge.
:func:`expected` does both for an exposure that is given by its names. A law, a fit or a
survey maps the first one over exposures and reads the charge itself::

    collected = jax.vmap(collect)(exposures)
"""

from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from operator import add

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.constants import arcsec2rad
from hwoutils.leaves import is_concrete, refuse_if
from hwoutils.status import BLUR_LEFT_OUT, PIXEL_UNKNOWN, SOURCE_LEFT_OUT
from jax import Array
from optixstuff import Pointing
from optixstuff.camera import IndependentSpots
from optixstuff.far_sky import FarSky
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, FocalField, Image, Lattice, Wavefront
from optixstuff.spectrum import SourceResponse
from skyscapes.light import (
    background,
    disk_brightness,
    even_flux,
    galaxy_brightness,
    galaxy_flux,
    lattice_flux,
    sources,
)
from skyscapes.scene import Scene

from coronagraphoto.exposure import (
    Exposure,
    PreparedExposure,
    prepare,
    require_prepared,
)
from coronagraphoto.observatory import Observatory

__all__ = [
    "COMPONENTS",
    "Collected",
    "collect",
    "detector_places",
    "expected",
    "place_responses",
    "read",
    "source_response",
]

COMPONENTS = ("star", "planets", "disk", "local_sky", "thermal", "field")
"""The order of the components on the axis of that name. The field is what stands behind
the target: other stars, and galaxies."""

LONGEST_PATH = 1.0  # tol: physical, path in units of the resolution
"""Path of a source, or of a pixel of a disk under a turning roll, within a time bin, in
units of the shortest wavelength over the diameter, above which the light carries
``BLUR_LEFT_OUT``."""

FAR_ERROR = 5e-3  # tol: physical, share of the dust or the galaxies in a pixel
"""How wrong the light of dust and galaxies from beyond the points of the optics may be,
as a share of all their light in a pixel, before it carries ``SOURCE_LEFT_OUT``. A
delivered table is itself good to about 0.5 percent for real dust, so a mark below that
would say nothing about which pixel to trust."""

_CORE_LOD = 1.0  # tol: physical, radius of the core of an image, in lambda/D
_NEGATIVE = 1e-3  # tol: physical, share of a star's light left out of its field

_SIDES = -(12**-0.5), 12**-0.5
"""Light that is even along a path has the mean and the spread of two places: the
middle, plus and minus the path over the root of twelve."""


class Collected(eqx.Module):
    """The mean charge of one exposure before it is read.

    Attributes:
        charge: Electrons that the light gives in the pixels of
            ``detector.charge_grid``, which reaches past the recorded ones where
            neighbors are coupled. Its axis ``"component"`` follows ``COMPONENTS``. The
            dark charge is not in it.
        starlight_e: Electrons that the star would give if the optics let all of its
            light pass.
        missing_e: The same for the sources of each component that the optics could not
            place, shape (6,). Their light is not in ``charge``, and near them a pixel
            is unknown. The disk, the local sky and the glow of warm parts have no
            sources, so theirs is 0, and galaxies are not counted.
    """

    charge: Image
    starlight_e: Array
    missing_e: Array

    def total(self) -> Image:
        """Return the charge of all components together, with their status."""
        return self.charge.weigh("component", jnp.ones(len(COMPONENTS)))


def _sum(function, inputs):
    """Add the images and numbers that a function returns, without a stack of them."""
    first = jax.tree.map(lambda x: x[0], inputs)
    if len(jax.tree.leaves(inputs)[0]) == 1:
        return function(first)
    layout = jax.eval_shape(function, first)
    zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), layout)

    @partial(jax.checkpoint, prevent_cse=False)
    def step(total, item):
        return tuple(map(add, total, function(item))), None

    return jax.lax.scan(step, zero, inputs)[0]


def _glow(surfaces, passband):
    """Return the radiance of warm surfaces together, or None without any."""
    if not surfaces:
        return None

    def radiance(wavelength_nm):
        return sum(one.photon_radiance(wavelength_nm) for one in surfaces.values())

    return passband.moments(radiance)


def positive_light(light: Array) -> Array:
    """Return the light of a star at the nodes for a field, which is the root of it.

    The light of whole spectra can be negative at a node, and only an image adds that
    up. Where a fit has moved a filter it happens at nodes with next to no light, and
    those count as dark. A star with much of its light in one line is refused.

    Args:
        light: Light of the star at each node, with the weight of the node in it.

    Raises:
        RuntimeError: If over 0.1 percent of the light is negative.
    """
    whole = jnp.sum(light)
    light = eqx.error_if(
        light,
        -jnp.sum(jnp.minimum(light, 0.0)) > _NEGATIVE * whole,
        "a line holds so much of the light of this star that its image is no sum of "
        "positive images at the nodes, and its field has no root: give the rule of the "
        "instrument another number of nodes, make the observatory anew if its filter "
        "has moved, or take an image",
    )
    # A root has no finite slope at zero.
    return jnp.maximum(light, 1e-12 * whole)


def _wavefront(ready, wavefront):
    """Return what a drift, a history and the command of the exposure add to the optics.

    A wavefront that is given takes the place of the predicted one. Its modes are those
    of ``Telescope.process``.
    """
    if wavefront is None:
        wavefront = ready.predicted_wavefront()
    else:
        wavefront = ready.modes(wavefront)
    return _both(wavefront, ready.known_wavefront())


def _both(one, other):
    """Add two wavefronts, either of which may be None."""
    if one is None or other is None:
        return other if one is None else one
    return one + other


def _mark(image: Image, where, word) -> Image:
    """Add a mark to an image, in all pixels or one by one."""
    words = image.status | jnp.where(where, word, 0).astype(jnp.int32)
    return eqx.tree_at(lambda x: x.status, image, words)


def _with_far_nodes(ready) -> PreparedExposure:
    """Return an exposure whose nodes hold twice as far from a source.

    The nodes of an instrument hold from the middle of the detector to its rim. For a
    source at one rim the other one is twice as far. An optic that shows one picture,
    a rule of bare nodes and a spectrograph keep the nodes that they have.
    """
    instrument, rule = ready.instrument, ready.instrument.rule
    one_picture = not instrument.optics.varies_with_wavelength
    if instrument.camera is not None or rule.pieces is None or one_picture:
        return ready
    breaks = [low for low, *_ in rule.pieces[1:]]
    with jax.ensure_compile_time_eval():  # the band and its nodes are fixed numbers
        far = BandRule.from_band(rule.band, breaks_nm=breaks)
        far = far.reaching(2 * rule.held_lod())
    return replace(ready, instrument=replace(instrument, rule=far))


def _mark_beyond(ready, image: Image, source_arcsec, word=PIXEL_UNKNOWN) -> Image:
    """Mark the pixels too far from a source for the nodes of the rule.

    There the image of the source slides by more between nodes than their sum follows.
    ``source_arcsec`` is where the source lands, in the coordinates of the optics.
    """
    instrument = ready.instrument
    optics, rule = instrument.optics, instrument.rule
    # A spectrograph does not put a place on the sky on a pixel.
    if instrument.camera is not None or not optics.varies_with_wavelength:
        return image
    lod_arcsec = optics.lod_arcsec(rule.band.center_nm)
    if lod_arcsec is None:
        return image
    x, y = image.grid.coordinates()
    if instrument.pose is not None:
        shift = instrument.pose.shift_arcsec
        x, y = x - shift[0], y - shift[1]
    far = jnp.hypot(x - source_arcsec[0], y - source_arcsec[1])
    return _mark(image, far > rule.held_lod() * lod_arcsec, word)


def _mark_blur(image: Image, path_arcsec) -> Image:
    """Mark light that moves too far within a time bin."""
    return _mark(image, path_arcsec * image.cutoff > LONGEST_PATH, BLUR_LEFT_OUT)


def _turn_rad(pointing, time_bins=1):
    """Return the angle by which the roll turns in one time bin."""
    if pointing.roll_stop_deg is None:
        return 0.0
    turn_deg = pointing.roll_stop_deg - pointing.roll_deg
    return jnp.radians(jnp.abs(turn_deg)) / time_bins


def _follow(ready, offset_arcsec, moved_arcsec, i=0, time_bins=1):
    """Return the pointing at two instants of a time bin, and where sources are then.

    Offsets and ways are (east, north) from the star on the sky, shape (..., 2), and the
    places are on the detector, in the drawing of the optics.
    """
    pointing = ready.pointing
    views = [pointing.at((i + 0.5 + side) / time_bins) for side in _SIDES]
    places = []
    for view, side in zip(views, _SIDES, strict=True):
        xy = offset_arcsec + side * moved_arcsec
        places.append(view.detector_offsets_arcsec(xy[..., 0], xy[..., 1], parity=-1))
    return views, [ready.magnified(jnp.stack(place, axis=-1)) for place in places]


def _draw(draw, nodes_nm, values, path) -> tuple[Image, Array]:
    """Draw a source at some nodes, and count its electrons where it has no place."""
    image = draw(nodes_nm)
    # An image that ends inside the grid has a place, and marks its own end.
    lost = jnp.all(image.status & SOURCE_LEFT_OUT, axis=(-2, -1))
    image = _mark_blur(image.weigh("node", values), jnp.where(jnp.all(lost), 0, path))
    return image, jnp.sum(jnp.where(lost, values, 0))


def _through_field(optics, offset, diameter, nm, rest, value, path, project):
    """Relay one source before mixing it with any other light.

    Decide loss and motion at the entrance, where distances still measure
    angles on the sky. A signed spectral weight scales the outgoing power.
    """
    field = optics.focal_field(offset, diameter, nm, *rest)
    lost = jnp.all(field.status & SOURCE_LEFT_OUT)
    blurred = ~lost & (path * field.cutoff > LONGEST_PATH)
    words = field.status | jnp.where(blurred, BLUR_LEFT_OUT, 0).astype(jnp.int32)
    image = project(replace(field, status=words))
    return replace(image, data=value * image.data), jnp.where(lost, value, 0.0)


def _lay_points(instrument, grid) -> Lattice:
    """Return the points on which the optics take the light of disk and galaxies."""
    optics, reach = instrument.optics, instrument.sky_reach_arcsec
    lattice = optics.lattice(grid)
    if reach is None or lattice.room_arcsec >= reach:
        return lattice
    # An optic lays points past the samples of an image, so ask for a smaller image.
    lod_arcsec = optics.lod_arcsec(np.max(instrument.rule.nodes_nm)) or 0.0
    farthest = max(reach - Lattice.room_for(0.0, lod_arcsec), 0.0)
    farthest = max(farthest, np.abs(grid.corners()).max())
    return optics.lattice(PixelGrid.regular((1, 1), 2 * farthest, "arcsec"))


def _draw_skies(optics, nodes_nm, rest, lattice, near_end, evens, spread):
    """Return the image of each even light, and of each other part without points.

    The light on the points comes first. The light from beyond them is that of an even
    sky there, as bright as each pixel sees the real one: the image of an even sky
    without an end, less that of the same sky on the points. A pixel is marked where
    this can be wrong by more than ``FAR_ERROR``, and where the points end so close to
    it that the core of its image reaches past them.

    ``evens`` holds the light per steradian at the nodes by name. ``spread`` holds, by
    name and with the nodes first, the light on the points, the mean brightness beyond
    them as each pixel sees it, and the doubt of that mean.
    """
    if not spread:
        stack = jnp.stack(list(evens.values()))
        images = jax.vmap(lambda one: optics.uniform(one, nodes_nm, *rest))(stack)
        return {name: _pick(images, i) for i, name in enumerate(evens)}
    lights, means, doubts = map(jnp.stack, zip(*spread.values(), strict=True))
    # An even sky of the mean color of each brightness, which ends with the points.
    colors = jnp.mean(means, axis=(-2, -1))
    ended = colors[..., None, None] * even_flux(lattice)
    images, skies = optics.apply_together(
        jnp.concatenate((lights, ended)),
        jnp.stack([*colors, *evens.values()]),
        nodes_nm,
        *rest,
        lattice,
    )

    def full(i):
        here, even, whole = _pick(images, i), _pick(images, i + count), _pick(skies, i)
        total = jnp.sum(colors[i])
        outside = (whole.data - even.data) / jnp.where(total == 0, 1.0, total)
        data = here.data + outside * jnp.sum(means[i], axis=0)
        wrong = jnp.abs(outside * jnp.sum(doubts[i], axis=0))
        words = here.status | even.status | whole.status
        unsure = near_end | (wrong > FAR_ERROR * jnp.abs(data))
        return _mark(replace(here, data=data, status=words), unsure, SOURCE_LEFT_OUT)

    count = len(spread)
    drawn = {name: full(i) for i, name in enumerate(spread)}
    return drawn | {name: _pick(skies, count + i) for i, name in enumerate(evens)}


def _disperse_skies(optics, nm, rest, lattice, evens, spread, project, arc):
    """Sum independent sky points through a phase-sensitive camera.

    A small batch shares one propagation per point across all maps. The light comes
    from the room of the lattice alone, and the exterior is left out: an image of
    the even sky cannot give its waves, so the omission is reported everywhere.
    Against the cells that ``optics.uniform`` fills, an even sky has the room over
    their area, such as 4/9 for a room of 0.2 by 0.2 arcsec in cells of 0.3 by 0.3.
    """
    points = jnp.stack(lattice.grid.coordinates(), axis=-1).reshape(-1, 2)
    maps = [item[0][0] for item in spread.values()]
    if evens:
        unit = even_flux(lattice)
        maps.extend(value[0] * unit for value in evens.values())
    weights = jnp.stack(maps).reshape(len(maps), -1).T

    def one(at):
        return project(optics.focal_field(at, None, nm, *rest))

    def block(pair):
        at, weight = pair
        images = jax.vmap(one)(at)
        data = jnp.einsum("bs,byx->syx", weight, images.data)
        words = jnp.bitwise_or.reduce(images.status, axis=0) | SOURCE_LEFT_OUT
        return (
            Image(data, words, images.grid, ("component",), "density", images.cutoff),
        )

    batch = min(8, len(points))
    padding = -len(points) % batch
    pairs = tuple(
        jnp.pad(x, ((0, padding), (0, 0)), mode="edge").reshape(-1, batch, x.shape[1])
        for x in (points, weights)
    )
    if padding:
        pairs = pairs[0], pairs[1].at[-1, -padding:].set(0)
    (all_light,) = _sum(block, pairs)
    result = {}
    for i, name in enumerate((*spread, *evens)):
        image = replace(_pick(all_light, i), axes=())
        if name in spread:
            image = _mark(
                image, jnp.max(arc) * lattice.cutoff > LONGEST_PATH, BLUR_LEFT_OUT
            )
        result[name] = image
    return result


def _pick(images, i) -> Image:
    """Return one image of a stack."""
    return jax.tree.map(lambda x: x[i], images)


def collect(
    ready: PreparedExposure,
    wavefront: Wavefront | None = None,
    *,
    nodes: int | None = None,
    time_bins: int = 1,
    components: tuple[str, ...] = COMPONENTS,
) -> Collected:
    """Return the mean charge of one exposure by component, before it is read.

    It takes an exposure as numbers, from :func:`~coronagraphoto.exposure.prepare`, so
    it can be mapped over exposures, compiled and differentiated. Exposures whose parts
    have the same kind and shape share one program.

    **Motion.** Each planet is drawn at two places, which have the mean and the spread
    of its path in a time bin. Along a path of 0.9 lambda/D behind a vortex the peak is
    then off by 0.1 percent, and by 3 percent along 0.4 lambda/D beside the dark line of
    a mask. A disk under a turning roll is drawn at two rolls. The error falls as the
    fourth power of the number of bins. Above ``LONGEST_PATH``, counted as the way on
    the sky plus the arc of the roll, the light carries ``BLUR_LEFT_OUT``. The roll
    turns about the star, which keeps its place on the detector.

    **A detector that counts photons** sees the mean of light that changed, and a count
    is not linear, so ``time_bins`` above one is refused for it. In one bin the counts
    of a planet that moves by one lambda/D are too high by 2 percent in all, and by 5
    percent of the peak in the worst pixel, at one electron per frame in the peak. That
    falls in proportion to its light, and as the square of the path.

    **Pixels far from the star** are marked unknown where the nodes of the rule are
    too few for their distance (:meth:`~optixstuff.light.BandRule.held_lod`). An
    observatory adds nodes for its pixels to a rule that says nothing about their
    number, so this happens to a rule with a given one.

    **Stars and galaxies behind the target** are the component ``"field"``, seen from
    ``Telescope.observer`` at the date. A star is drawn as a planet is, with nodes that
    hold twice as far, so that its wings are right on all of the detector where it lands
    on it. Farther from it, as from a star outside of the frame, the rings of its image
    are not smeared as the band smears them, and the pixels carry ``BLUR_LEFT_OUT``. A
    galaxy is imaged as a disk is, and beside a disk it costs next to nothing.

    **A diameter** (``Telescope.diameter_m``) magnifies the sky in front of the drawing
    of the optics: places of star and planets, their way in the exposure, the star's
    diameter and the pointing times s, the light of the disk, of the local sky and of
    warm parts per solid angle over s^2, and the area times s^2. The image is in the
    drawing: a pixel of a mirror s times as wide sees 1/s of its angle on the sky.

    **Warm parts** of the telescope shine as an even sky: mask and stops act on their
    light. Those of the instrument sit behind the stop, and their light is even over the
    detector: a pixel of solid angle W gets their radiance times A W times
    ``instrument.response``, with A the open area of the whole pupil, whatever the
    optics are. This takes the parts to fill the beam of the whole pupil and no more:
    behind a cold stop that leaves 0.8 of that area in view, give 0.8 of the
    emissivity. Neither light turns with the roll or changes with the date. Neither
    depends on ``Telescope.diameter_m``: a pixel of the drawing collects over an area
    that grows as fast as its solid angle shrinks.

    **A spectrograph** takes one wavelength at a time. A camera that reads the
    brightness (``IndependentSpots``) gets the image of all sources at its entrance,
    drawn as for a detector, and spreads it once. One that reads the phase gets the
    field of each source and each point of the sky, and the powers are added behind
    it. It draws diffuse light only within the lattice and reports the missing
    exterior with ``SOURCE_LEFT_OUT``.

    **Detail of a disk.** Its light is put on the points of the lattice of the optics,
    which hold all that the telescope can see, and the image is that of those points
    (:func:`~skyscapes.light.lattice_flux`). Behind a charge six vortex a belt
    0.1 lambda/D wide is then right to 4e-6 of the peak of its image, and a sharp
    inner edge to 4e-4.

    **Dust beyond the detector** shines into its pixels through the wings of their
    images. The points end 8 lambda/D past the detector, or where the optics can draw no
    farther. The dust beyond them counts as an even sky, as bright as each pixel sees it
    (:class:`~optixstuff.far_sky.FarSky`). For dust that falls with the distance from
    the star a pixel is then right to about 1e-3 of the light of the dust in it, with
    optics that draw 8 lambda/D past the detector. The mark comes later: a pixel carries
    ``SOURCE_LEFT_OUT`` where the estimate can be wrong by more than ``FAR_ERROR``,
    which is 5e-3, as beside a bright belt, and within 1 lambda/D of the end of the
    points.
    ``Instrument.sky_reach_arcsec`` moves the end of the points past such a belt.
    Galaxies are treated in the same way.

    Args:
        ready: The exposure as numbers.
        wavefront: What a drift adds to the optics during this exposure. None takes
            what the telescope predicts, mean and scatter, with the kick of the slew
            (:meth:`~coronagraphoto.exposure.PreparedExposure.predicted_wavefront`).
            One that is given takes its place. The command of the exposure and the
            history of the telescope are added here, and the optics add their own.
            Optics that cannot take a wavefront refuse a telescope with a drift.
        nodes: Number of wavelength nodes for the optics, for the preconditioner of a
            solver and never for a number that is reported. None takes the full rule.
            An instrument with a spectrograph needs all of them, because few nodes are
            few spots and not a coarse spectrum.
        time_bins: Equal parts of the time from start to stop, for a source that moves
            far. The light is spread evenly over all of it, reads between the frames
            included. A detector that counts photons takes one.
        components: The ones of ``COMPONENTS`` to image. The others stay dark, and cost
            nothing.

    Returns:
        The charge, and the light of sources that the optics could not place.
    """
    require_prepared(ready)
    if not set(components) <= set(COMPONENTS):
        raise ValueError(f"components must be among {COMPONENTS}, got {components}")
    components = tuple(name for name in COMPONENTS if name in components)
    # A compiled function takes a default that is written out for another call.
    return _collect(ready, wavefront, nodes, time_bins, components)


# A program that takes many images compiles one that is inlined late only once.
@eqx.filter_jit(inline=jax.Inline.XLA_LATE)
def _collect(ready, wavefront, nodes, time_bins, components) -> Collected:
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    optics, rule = ready.optics, instrument.rule
    if type(time_bins) is not int or time_bins < 1:
        raise ValueError("time_bins must be a positive integer")
    if time_bins > 1 and not detector.gaussian_reads:
        raise ValueError(
            "this detector counts, and the count of a mean is not the mean of the "
            "counts: take one exposure for each part of the time, and add their records"
        )
    wavefront = _wavefront(ready, wavefront)
    camera = instrument.camera
    if camera is not None and nodes is not None:
        raise ValueError("a spectrograph needs all nodes of the rule")
    few = rule if nodes is None else optics.coarse(rule, nodes)
    grid = detector.cells() if camera is None else camera.cells()
    coherent = camera is not None and not isinstance(camera, IndependentSpots)
    rest = grid, wavefront, instrument.pose
    response, passband = instrument.response(ready.telescope, detector), ready.passband
    observer, first_behind = ready.telescope.observer, 1 + scene.n_planets
    far = ready if scene.field_sources is None or nodes else _with_far_nodes(ready)
    turn_rad = _turn_rad(ready.pointing, time_bins)
    warm = ready.telescope.warm_surfaces, instrument.warm_surfaces
    holds_light = {
        "star": True,
        "planets": scene.n_planets > 0,
        "disk": scene.disk is not None,
        "local_sky": scene.local_zodi is not None,
        "thermal": any(warm),
        "field": scene.requires_observer,
    }
    lit = {name for name in components if holds_light[name]}
    galaxies = "field" in lit and scene.field_galaxies is not None
    lattice = lod_arcsec = beyond = None
    if (
        "disk" in lit
        or galaxies
        or (coherent and ("local_sky" in lit or ("thermal" in lit and warm[0])))
    ):
        lattice = _lay_points(instrument, grid)
        lod_arcsec = optics.lod_arcsec(np.max(rule.nodes_nm)) or 1 / lattice.cutoff
        if not coherent:
            beyond = FarSky(lattice, lod_arcsec)
    ahead, after = (
        _glow(some if "thermal" in lit else None, passband) for some in warm
    )
    # A dark component costs a camera as much as a bright one, so it stays behind.
    rows = [i for i, name in enumerate(COMPONENTS) if name in lit] or [0]

    def electrons(flux, rule=few, response=response):
        # The sky and the losses are cheap and stay on the full rule. Only the optics
        # run on the few nodes.
        at_nodes = rule.condense(flux * response, axis=-1)
        return at_nodes * rule.weights_nm * ready.plan.live_time_s / time_bins

    def draw(nodes_nm, source, *, project=None):
        """Draw one source, and count its electrons if it has no place."""
        present, offset, diameter, values, path = source
        if project is not None:
            drawn = _through_field(
                optics, offset, diameter, nodes_nm[0], rest, values[0], path, project
            )
            return jax.tree.map(lambda x: jnp.where(present, x, 0), drawn)
        at, size = optics.drawing(offset, diameter, *rest)
        nodes, size = (nodes_nm, values), min(size, len(values))
        full = len(values) - len(values) % size
        parts = [x[:full].reshape(-1, size) for x in nodes]
        drawn = _sum(lambda part: _draw(at, *part, path), parts)
        if full < len(values):
            drawn = tuple(map(add, drawn, _draw(at, *(x[full:] for x in nodes), path)))
        return jax.tree.map(lambda x: jnp.where(present, x, 0), drawn)

    def in_bin(i):
        start, middle, stop = (
            ready.start_s + (i + part) / time_bins * (ready.stop_s - ready.start_s)
            for part in (0, 0.5, 1)
        )
        sky = sources(scene, passband, start, stop, observer)
        moved = sky.ends_arcsec[:, 1] - sky.ends_arcsec[:, 0]
        path = jnp.hypot(*moved.T) + jnp.hypot(*sky.offset_arcsec.T) * turn_rad
        path = ready.magnified(path)
        diameter_arcsec = ready.magnified(sky.diameter_arcsec[0])
        views, places = _follow(ready, sky.offset_arcsec, moved, i, time_bins)
        counts, center = electrons(sky.flux), places[0][0]
        behind = jnp.asarray(few.nodes_nm), counts.T
        if far is not ready:
            rule = far.instrument.rule
            passed = far.instrument.response(ready.telescope, detector)
            light = sources(scene, far.passband, start, stop, observer).flux
            behind = jnp.asarray(rule.nodes_nm), electrons(light, rule, passed).T
        spread, even, near_end, arc = {}, None, None, None
        if "disk" in lit:
            spread["disk"] = lattice_flux, disk_brightness
        if galaxies:
            spread["field"] = tuple(
                partial(one, observer=observer)
                for one in (galaxy_flux, galaxy_brightness)
            )
        if spread:
            seen = views[:1] if ready.pointing.roll_stop_deg is None else views

            def light_on(where, function):
                """Return the light of one part on points or places, nodes first."""
                flux = [
                    function(scene, passband, middle, where, view, ready.magnification)
                    for view in seen
                ]
                flux = jnp.moveaxis(sum(flux) / len(flux), 0, -1)
                return jnp.moveaxis(electrons(flux), -1, 0)

            x, y = grid.coordinates()
            shift = jnp.zeros(2)
            if instrument.pose is not None:
                shift = instrument.pose.shift_arcsec
            x, y = x - shift[0], y - shift[1]
            arc = jnp.hypot(x - center[0], y - center[1]) * turn_rad
            if not coherent:
                near_end = lattice.end_is_near(x, y, _CORE_LOD * lod_arcsec)
                outside = beyond.places()
                passes = optics.far_transmission(*outside)
            for name, (on_points, brightness) in spread.items():
                far_light = ()
                if not coherent:
                    radiance = light_on(outside, brightness)
                    far_light = beyond.seen_from(grid, radiance, passes, shift)
                spread[name] = light_on(lattice, on_points), *far_light
        # Light per solid angle: the drawing holds that of s^-2 as much sky.
        per_angle = ready.magnified(1.0) ** 2
        if "local_sky" in lit:
            even = electrons(background(scene, passband, middle)) / per_angle

        def points(one, counts, rows):
            """Draw the sources of some rows, each at two places."""
            slots = [(sky.present, at, None, counts.T / 2, path) for at in places]
            both = [jax.tree.map(lambda x: x[rows], slot) for slot in slots]
            return _sum(one, jax.tree.map(lambda *x: jnp.concatenate(x), *both))

        def through_optics(
            nodes_nm, counts, behind, spread, even, ahead, after, *, project=None
        ):
            """Return the image of each component, summed over some of the nodes."""
            source_image = partial(draw, project=project)
            star = nodes_nm, (True, center, diameter_arcsec, counts[:, 0], path[0])
            dark = jax.tree.map(
                lambda x: jnp.zeros(x.shape, x.dtype),
                jax.eval_shape(source_image, *star),
            )
            planets = disk = local_sky = thermal = field = dark
            star = source_image(*star) if "star" in lit else dark
            if "planets" in lit:
                some = slice(1, first_behind)
                planets = points(partial(source_image, nodes_nm), counts, some)
            if "field" in lit and scene.field_sources is not None:

                def draw_marked(source):
                    image, lost = source_image(behind[0], source)
                    marked = _mark_beyond(far, image, source[1], BLUR_LEFT_OUT)
                    words = jnp.where(source[0], marked.status, 0)
                    return replace(image, status=words), lost

                field = points(draw_marked, behind[1], slice(first_behind, None))
            evens = {"local sky": even, "thermal": ahead}
            evens = {name: one for name, one in evens.items() if one is not None}
            drawn = {}
            if coherent and (evens or spread):
                drawn = _disperse_skies(
                    optics, nodes_nm[0], rest, lattice, evens, spread, project, arc
                )
            elif evens or spread:
                drawn = _draw_skies(
                    optics, nodes_nm, rest, lattice, near_end, evens, spread
                )
            if not coherent:
                for name in spread:
                    drawn[name] = _mark_blur(drawn[name], arc)
            if "disk" in drawn:
                disk = drawn["disk"], dark[1]
            if "field" in drawn:
                image = drawn["field"]
                both = field[0].data + image.data
                words = field[0].status | image.status
                field = replace(field[0], data=both, status=words), field[1]
            if even is not None:
                local_sky = drawn["local sky"], dark[1]
            if ahead is not None:
                thermal = drawn["thermal"], dark[1]
            if after is not None:
                # Light from behind the stop meets no optics, and is even.
                glow = thermal[0].data + after.sum() * arcsec2rad**2
                thermal = replace(thermal[0], data=glow), dark[1]
            parts = star, planets, disk, local_sky, thermal, field
            images, missing = zip(*parts, strict=True)
            images = [images[i] for i in rows]
            together = Image(
                jnp.stack([image.data for image in images]),
                jnp.stack([image.status for image in images]),
                images[0].grid,
                ("component",),
                "density",
                max(image.cutoff for image in images),
            )
            return together, jnp.stack(missing)

        def through_camera(node):
            """Return what one node puts on the detector."""
            part = jax.tree.map(lambda x: x[None], node)
            nm = node[0]
            if coherent:
                return through_optics(
                    *part,
                    project=lambda field: camera.disperse(field, nm, detector.cells()),
                )
            light, missing = through_optics(*part)
            return camera.disperse_density(light, nm, detector.cells()), missing

        warm = [None if x is None else electrons(x) / per_angle for x in (ahead, after)]
        parts = jnp.asarray(few.nodes_nm), counts.T, behind, spread, even, *warm
        if camera is None:
            light, missing = through_optics(*parts)
        else:
            light, missing = _sum(through_camera, parts)
        return light, missing, jnp.sum(counts[0])

    light, missing_e, starlight_e = _sum(in_bin, jnp.arange(time_bins))
    charge = _gather(detector, light, np.array(rows))
    # The star keeps its place on the detector while the roll turns about it.
    star = sources(scene, passband, ready.start_s, ready.stop_s, observer)
    star = star.offset_arcsec[0]
    star = ready.pointing.at(0.5).detector_offsets_arcsec(*star, parity=-1)
    star = ready.magnified(jnp.stack(star))
    charge = _mark_beyond(ready, charge, star)
    return Collected(charge, starlight_e, missing_e)


def _gather(detector, light: Image, rows) -> Image:
    """Gather the light of some components, and leave the other rows dark."""
    some = detector.gather(light)
    shape = len(COMPONENTS), *some.data.shape[1:]
    return replace(
        some,
        data=jnp.zeros(shape).at[rows].set(some.data),
        status=jnp.zeros(shape, some.status.dtype).at[rows].set(some.status),
    )


@eqx.filter_jit
def read(ready: PreparedExposure, charge: Image) -> Image:
    """Return the mean record of the charge of one exposure.

    A detector makes the record from all the charge of a pixel: a count of a sum is not
    a sum of counts. The record is a sum over frames before it is converted to data
    numbers. For the same charge, ``detector.variance`` gives its variance.

    Args:
        ready: The exposure as numbers.
        charge: Charge on ``detector.charge_grid`` without the dark charge, by component
            as :func:`collect` gives it, or already summed.

    Returns:
        The recorded pixels, dark charge and offset included, in the unit of the
        detector: electrons, or frames that count. The status combines that of the
        charge and of the detector.
    """
    if charge.axes:
        charge = charge.weigh("component", jnp.ones(len(COMPONENTS)))
    detector, plan = ready.detector, ready.plan
    (ny, nx), (wide_y, wide_x) = detector.grid.shape, charge.grid.shape
    top, left = (wide_y - ny) // 2, (wide_x - nx) // 2
    words = charge.status[top : top + ny, left : left + nx]
    return Image(
        detector.read_out(charge.data, plan),
        words | detector.status(charge.data, plan),
        detector.grid,
        (),
        "total",
    )


def expected(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    wavefront: Wavefront | None = None,
    **options,
) -> tuple[Image, Collected]:
    """Return the mean record of one exposure, and the charge that it was read from.

    ::

        image, collected = expected(sky, observatory, exposure)

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure.
        wavefront: As for :func:`collect`.
        **options: ``nodes``, ``time_bins`` and ``components`` of :func:`collect`.

    Returns:
        The record as :func:`read` gives it, and the charge as :func:`collect` does.
    """
    ready = prepare(sky, observatory, exposure)
    collected = collect(ready, wavefront, **options)
    return read(ready, collected.charge), collected


def source_response(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    *,
    planet: int | None = None,
    offset_arcsec=None,
    wavefront: Wavefront | None = None,
) -> SourceResponse:
    """Return what one exposure holds of a point source and of the levels beside it.

    With the frames and their law it is all that a measurement of the source's spectrum
    needs. ``measure_spectrum`` of ``coronachrome`` takes one per exposure, in the order
    of the law::

        response = [source_response(sky, observatory, one, planet=0) for one in visit]

    The source is drawn as :func:`collect` draws a planet in one time bin, at two places
    if it moves or if the roll turns, and with the same marks. The images are the slope
    of the record in the light, so an offset or a dark charge costs them no digits.
    Their marks are those of the optics, the grid and the detector without light: how
    full a pixel gets is in the status of the law and of the frames. The exozodiacal and
    the local zodiacal light of the scene and the glow of warm parts come as levels,
    named ``target.disk``, ``target.local_sky`` and ``target.thermal``.

    **A detector that counts photons** records less of a source the fuller its pixels
    are, and the slope is that at all the light of this sky, where a law of the same sky
    and wavefront stands. A source that the sky does not hold then reads low, by about
    ``x / 5`` of its light for ``x`` electrons per frame in its brightest pixel, and
    its own photons are missing in the noise. So put the spectrum that was found into
    the sky, and make the law, the response and the measurement once more, until it
    stays: one more round was enough at 0.4 electrons per frame, and two at 2.

    Args:
        sky: The scene of each target, by name, as the law has it.
        observatory: The observatory.
        exposure: The exposure.
        planet: A planet of the scene. Its place and motion come from its orbit, and
            what a law of this sky holds of its light comes with them.
        offset_arcsec: In its place, position (east, north) from the star of a source
            that stands still and that the sky does not have. A place within one
            wavelength over the diameter (or within a pixel, if that is more) of a
            planet of the sky, or of a star behind it, is refused: what is measured
            there would be a change of its light.
        wavefront: As for :func:`collect`.

    Returns:
        The response. Its images cover the recorded pixels.
    """
    if (planet is None) == (offset_arcsec is None):
        raise ValueError("give either a planet of the scene or offset_arcsec")
    ready = prepare(sky, observatory, exposure)
    passband, scene = ready.passband, ready.scene
    observer = ready.telescope.observer
    seen = sources(scene, passband, ready.start_s, ready.stop_s, observer)
    if planet is None:
        offset, moved = jnp.asarray(offset_arcsec), None
        held = jnp.zeros_like(seen.flux[0])
        apart = jnp.hypot(*(seen.offset_arcsec[1:] - offset).T)
        radius = _closest_arcsec(ready, offset, wavefront)
        near = seen.present[1:] & (apart < radius)
        why = "of this place, and a law of this sky holds its light: give planet, or "
        why += "take it out"
        if not is_concrete(near):
            offset = eqx.error_if(offset, near.any(), f"a source is within reach {why}")
        elif near.any():
            raise ValueError(
                f"{seen.names[1 + int(near.argmax())]} of the scene is within "
                f"{radius:.3g} arcsec {why}"
            )
    else:
        missing = f"the scene has no planet {planet}"
        if not 0 <= planet < scene.n_planets:
            raise ValueError(missing)
        source = seen.offset_arcsec[1 + planet], seen.flux[1 + planet]
        offset, held = refuse_if(~scene.valid[planet], source, missing)
        moved = seen.ends_arcsec[1 + planet, 1] - seen.ends_arcsec[1 + planet, 0]
    warm = ready.telescope.warm_surfaces or ready.instrument.warm_surfaces
    present = {
        "disk": scene.disk is not None,
        "local_sky": scene.local_zodi is not None,
        "thermal": bool(warm),
    }
    at = tuple(COMPONENTS.index(name) for name in present if present[name])
    image, levels = _response(ready, offset, moved, wavefront, at, True)
    names = [f"{exposure.target}.{COMPONENTS[i]}" for i in at]
    return SourceResponse(
        image,
        passband,
        jnp.stack([ready.start_s, ready.stop_s]),
        exposure.identity,
        exposure.target,
        seen.flux[0],
        held,
        dict(zip(names, levels, strict=True)),
    )


def _closest_arcsec(ready, offset, wavefront):
    """Return how close two sources may stand on the sky and still be told apart.

    It is one over the cutoff of the optic's image, a wavelength over the diameter at
    the blue end of the band, and never less than a pixel.
    """
    cutoff = _cutoff(ready, offset, wavefront)
    pixel = float(ready.detector.hardware.pixel_scale_arcsec)
    drawn = pixel if cutoff is None else max(pixel, 1 / cutoff)
    return drawn / ready.magnified(1.0)


def _cutoff(ready, offset, wavefront):
    """Return the finest detail in the optic's image of a source, or None."""
    instrument, camera = ready.instrument, ready.instrument.camera
    grid = ready.detector.cells() if camera is None else camera.cells()
    rest = grid, _wavefront(ready, wavefront), instrument.pose
    return jax.eval_shape(
        lambda nm: instrument.optics.columns(offset, None, nm, *rest),
        jnp.asarray(instrument.rule.nodes_nm[:1]),
    ).cutoff


def detector_places(
    ready: PreparedExposure,
    offset_arcsec,
    *,
    moved_arcsec=None,
    i: int = 0,
    time_bins: int = 1,
) -> Array:
    """Return the detector positions used to draw sources during one time bin.

    Args:
        ready: A prepared exposure.
        offset_arcsec: Mid-bin (east, north) offsets from the star in arcsec,
            shape (..., 2).
        moved_arcsec: End minus start within this bin, same axes, units and shape.
            None means stationary on the sky.
        i: Zero-based bin index for the pointing.
        time_bins: Number of equal bins in the exposure.

    Returns:
        Positions (x, y) in optical arcsec from the axis after pointing, east
        reversal and magnification, at the camera entrance for a disperser.
        Shape (K, ..., 2). A turning roll or explicit motion gives two samples
        in time order at 1/2 +/- 1/sqrt(12) of the bin, each with half the
        light. Otherwise K is one.

    Raises:
        ValueError: Offsets lack a pair, motion has another shape or the bin
            lies outside the exposure.
    """
    require_prepared(ready)
    offset = jnp.asarray(offset_arcsec)
    moved = (
        jnp.zeros_like(offset) if moved_arcsec is None else jnp.asarray(moved_arcsec)
    )
    if offset.shape[-1:] != (2,) or moved.shape != offset.shape:
        raise ValueError("expected matching (..., 2) sky offsets and motion")
    offset = refuse_if((i < 0) | (i >= time_bins), offset, "bin outside exposure")
    _, places = _follow(ready, offset, moved, i, time_bins)
    if moved_arcsec is None and ready.pointing.roll_stop_deg is None:
        places = places[:1]
    return jnp.stack(places)


_LIT = 1e-3  # tol: physical, share of the light of the best pixel


@eqx.filter_jit
def _seen_through_camera(ready: PreparedExposure, inside) -> Array:
    """Say which pixels see marked places of the sky through a camera that disperses.

    Args:
        ready: The exposure as numbers.
        inside: Booleans on ``camera.cells()``, the entrance of the camera.

    Returns:
        Booleans on ``detector.grid``: pixels which take more than half of an even light
        from the places marked. A pixel between two spectra that gets next to nothing of
        such light sees no place.
    """
    detector, instrument = ready.detector, ready.instrument
    cells = instrument.camera.cells()
    # The rim of the marked places is sharper than any light. That moves some light
    # near it, and the question is where the most of it comes from.
    cutoff = 1.0 / (cells.step * max(cells.shape))
    even = jnp.ones(cells.shape)
    light = jnp.stack((inside * even, even))
    # These are two artificial test illuminations for a geometric footprint.
    # No sky intensities are converted into waves here.
    light = light + 0j

    def through(node):
        nm, weight = node

        def illuminate(amplitude):
            field = FocalField(amplitude[None], weight[None], 0, cells, cutoff)
            return instrument.camera.disperse(field, nm, detector.cells())

        return (replace(jax.vmap(illuminate)(light), axes=("component",)),)

    weights = instrument.rule.weights_nm * instrument.response(
        ready.telescope, detector
    )
    (both,) = _sum(through, (jnp.asarray(instrument.rule.nodes_nm), weights))
    marked, whole = map(detector.recorded, detector.gather(both).data)
    return (2 * marked > whole) & (whole > _LIT * jnp.max(whole))


@eqx.filter_jit
def place_responses(
    ready: PreparedExposure, places_arcsec, spectrum, *, batch_size: int = 32
) -> tuple[Image, float | None]:
    """Return what a still source at places on the detector adds to the record.

    These are the images of :func:`source_response` for many places at once, with
    their places given on the detector, so that no roll and no pointing is in them.

    Args:
        ready: The exposure as numbers. Its pointing is not read.
        places_arcsec: Positions (x, y) from the optical axis along the detector's
            axes, in arcsec of the drawing of the optics, shape (S, 2).
        spectrum: Flux of the source in photons/s/m^2/nm at the nodes of the
            instrument's rule, shape (Q,).
        batch_size: Places that are drawn side by side.

    Returns:
        The records with the axis ``"source"``, one per place, marked as records
        without light, and the finest detail that the optic's image of a source
        has, in cycles per arcsec, or None. It is as fine in the place of the source.

    Each record is the slope at no light. For a detector that counts photons, whose
    record bends, an electron adds less in a pixel that already holds some. Multiply by
    what ``detector.push_forward`` gives an even charge at that of the exposure, over
    what it gives at no charge.
    """
    upright = replace(ready, pointing=Pointing(0.0))

    def at(place):
        # At roll zero, +x of the detector is west and +y is north.
        offset = place * jnp.array([-1.0, 1.0]) / upright.magnified(1.0)
        image, _ = _response(upright, offset, None, None, (), False)
        return image.weigh("node", jnp.asarray(spectrum))

    images = jax.lax.map(at, jnp.asarray(places_arcsec), batch_size=batch_size)
    return replace(images, axes=("source",)), _cutoff(upright, jnp.zeros(2), None)


@eqx.filter_jit
def _response(ready, offset, moved_arcsec, wavefront, components, among_light):
    """Return the record of one unit of light at each node, and of some components.

    ``among_light`` takes them on top of all the light of the scene, else alone.
    """
    instrument, detector, plan = ready.instrument, ready.detector, ready.plan
    optics, rule, camera = ready.optics, instrument.rule, instrument.camera
    grid = detector.cells() if camera is None else camera.cells()
    rest = grid, _wavefront(ready, wavefront), instrument.pose
    each = instrument.response(ready.telescope, detector) * rule.weights_nm
    coherent = camera is not None and not isinstance(camera, IndependentSpots)
    moved = jnp.zeros(2) if moved_arcsec is None else moved_arcsec
    path = jnp.hypot(*moved) + jnp.hypot(*offset) * _turn_rad(ready.pointing)
    path = ready.magnified(path)
    places = detector_places(ready, offset, moved_arcsec=moved_arcsec)

    dark = held = jnp.zeros(detector.charge_grid.shape)
    # A record that is linear says the same at any charge, and at none for free.
    bends = among_light and not detector.gaussian_reads
    if components or bends:
        light = collect(ready, wavefront)
        if bends:
            held = light.total().data

    def slope(charge):
        """Return what a charge adds to the record, marked as a record without it."""
        marked = read(ready, replace(charge, data=dark))
        return replace(marked, data=detector.push_forward(charge.data, held, plan))

    def at_node(node):
        nm, value = node[0], node[1] / len(places)

        def at(place):
            if coherent:
                return _through_field(
                    optics,
                    place,
                    None,
                    nm,
                    rest,
                    value,
                    path,
                    lambda field: camera.disperse(field, nm, detector.cells()),
                )
            draw, _ = optics.drawing(place, None, *rest)
            return _draw(draw, nm[None], value[None], path)

        image, _ = _sum(at, places)
        if camera is not None and not coherent:
            image = camera.disperse_density(image, nm, detector.cells())
        source = sum(places) / len(places)
        return slope(_mark_beyond(ready, detector.gather(image), source))

    nodes = jnp.asarray(rule.nodes_nm), each * plan.live_time_s
    image = replace(jax.lax.map(at_node, nodes), axes=("node",))
    levels = tuple(
        detector.push_forward(light.charge.data[i], held, plan) for i in components
    )
    return image, levels
