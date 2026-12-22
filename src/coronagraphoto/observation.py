"""What an exposure collects and records on average.

:func:`collect` follows the light of one prepared exposure to the charge in the pixels,
component by component, and :func:`read` makes the mean record from all of that charge.
:func:`expected` does both for an exposure that is given by its names. A law, a fit or a
survey maps the first one over exposures and reads the charge itself::

    collected = jax.vmap(collect)(exposures)
"""

from collections.abc import Mapping
from functools import partial
from operator import add

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.status import BLUR_LEFT_OUT, SOURCE_LEFT_OUT
from jax import Array
from optixstuff.light import Image, Wavefront
from skyscapes.light import background, cell_flux, sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, PreparedExposure, prepare
from coronagraphoto.observatory import Observatory

__all__ = ["COMPONENTS", "Collected", "collect", "expected", "read"]

COMPONENTS = ("star", "planets", "disk", "local_sky")
"""The order of the components on the axis of that name."""

LONGEST_PATH = 1.0  # tol: physical, path in units of the resolution
"""Path of a source, or of a pixel of a disk under a turning roll, within a time bin, in
units of the shortest wavelength over the diameter, above which the light carries
``BLUR_LEFT_OUT``."""


class Collected(eqx.Module):
    """The mean charge of one exposure before it is read.

    Attributes:
        charge: Electrons that the light gives in the pixels of
            ``detector.charge_grid``, which reaches past the recorded ones where
            neighbors are coupled. Its axis ``"component"`` follows ``COMPONENTS``. The
            dark charge is not in it.
        starlight_e: Electrons that the star would give if the optics let all of its
            light pass. It is the size of a star image that exposures share.
        missing_e: The same for the sources of each component that the optics could not
            place, shape (4,). Their light is not in ``charge``, and near them a pixel
            is unknown. The disk and the local sky have no sources, so theirs is 0.
            Pixels that look beyond the cells of the optics get no light of a disk, and
            carry ``SOURCE_LEFT_OUT``.
    """

    charge: Image
    starlight_e: Array
    missing_e: Array


def _sum(function, inputs):
    """Add the images and numbers that a function returns, without a stack of them."""
    first = jax.tree.map(lambda x: x[0], inputs)
    layout = jax.eval_shape(function, first)
    zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), layout)

    @partial(jax.checkpoint, prevent_cse=False)
    def step(total, item):
        return tuple(map(add, total, function(item))), None

    return jax.lax.scan(step, zero, inputs)[0]


def _mark(image: Image, where, word) -> Image:
    """Add a mark to an image, in all pixels or one by one."""
    words = image.status | jnp.where(where, word, 0).astype(jnp.int32)
    return eqx.tree_at(lambda x: x.status, image, words)


def _mark_blur(image: Image, path_arcsec) -> Image:
    """Mark light that moves too far within a time bin."""
    return _mark(image, path_arcsec * image.cutoff > LONGEST_PATH, BLUR_LEFT_OUT)


@eqx.filter_jit
def collect(
    ready: PreparedExposure,
    wavefront: Wavefront | None = None,
    *,
    nodes: int | None = None,
    time_bins: int = 1,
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
    the sky plus the arc of the roll, the light carries ``BLUR_LEFT_OUT``.

    **Detail of a disk.** Its light is integrated over the cells of the optics and put
    at their centers, with a second difference that corrects for their width. With cells
    of 0.9 lambda/D, a smooth disk with detail of 2.7 lambda/D is off by 0.4 to 0.7
    percent of the peak of its image, and one with a sharp inner edge by 3 to 12
    percent. With cells of half that width it is 0.03 to 0.05 and 0.4 to 3 percent.
    Nothing marks this: an optic with narrower ``cells`` shows it.

    Args:
        ready: The exposure as numbers.
        wavefront: What a drift adds to the optics during this exposure, or None. The
            command of the exposure is added here, and the optics add their own. No
            drift and no slew is inferred from the telescope.
        nodes: Number of wavelength nodes for the optics, for the preconditioner of a
            solver and never for a number that is reported. None takes the full rule.
        time_bins: Equal parts of the time from start to stop, for a source that moves
            far. The light is spread evenly over all of it, reads between the frames
            included.

    Returns:
        The charge, and the light of sources that the optics could not place.
    """
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    optics, rule = instrument.optics, instrument.rule
    if not instrument.makes_images:
        raise TypeError("an aperture table cannot make an image")
    if type(time_bins) is not int or time_bins < 1:
        raise ValueError("time_bins must be a positive integer")
    if ready.command is not None:
        wavefront = ready.command if wavefront is None else wavefront + ready.command
    few = rule if nodes is None else optics.coarse(rule, nodes)
    nodes_nm, grid = jnp.asarray(few.nodes_nm), detector.cells()
    rest = grid, wavefront, instrument.pose
    response = instrument.response(ready.telescope, detector)
    turns, turn_rad = ready.pointing.roll_stop_deg is not None, 0.0
    if turns:
        turn_deg = ready.pointing.roll_stop_deg - ready.pointing.roll_deg
        turn_rad = jnp.radians(jnp.abs(turn_deg)) / time_bins

    def electrons(flux):
        # The sky and the losses are cheap and stay on the full rule. Only the optics
        # run on the few nodes.
        at_nodes = few.condense(flux * response, axis=-1)
        return at_nodes * few.weights_nm * ready.plan.live_time_s / time_bins

    def draw(source):
        """Draw one source, and count its electrons if it has no place."""
        present, offset, diameter, values, path = source

        def at_node(node):
            nm, value = node
            image = optics.columns(offset, diameter, nm[None], *rest)
            # An image that ends inside the grid has a place, and marks its own end.
            lost = jnp.all(image.status & SOURCE_LEFT_OUT)
            return image.weigh("node", value[None]), jnp.where(lost, value, 0)

        image, lost = _sum(at_node, (nodes_nm, values))
        drawn = _mark_blur(image, jnp.where(lost != 0, 0, path)), lost
        return jax.tree.map(lambda x: jnp.where(present, x, 0), drawn)

    def in_bin(i):
        start, middle, stop = (
            ready.start_s + (i + part) / time_bins * (ready.stop_s - ready.start_s)
            for part in (0, 0.5, 1)
        )
        sky = sources(scene, rule, start, stop)
        moved = sky.ends_arcsec[:, 1] - sky.ends_arcsec[:, 0]
        path = jnp.hypot(*moved.T) + jnp.hypot(*sky.offset_arcsec.T) * turn_rad
        # Light that is even along a path has the mean and the spread of two places: the
        # middle, plus and minus the path over the root of twelve.
        sides = -(12**-0.5), 12**-0.5
        views = [ready.pointing.at((i + 0.5 + side) / time_bins) for side in sides]

        def land(view, side):
            xy = sky.offset_arcsec + side * moved
            return jnp.stack(view.detector_offsets_arcsec(*xy.T, parity=-1), axis=-1)

        places = [land(view, side) for view, side in zip(views, sides, strict=True)]
        counts, center = electrons(sky.flux), places[0][0]
        star = draw((True, center, sky.diameter_arcsec[0], counts[0], path[0]))
        planets = disk = local_sky = dark = jax.tree.map(jnp.zeros_like, star)
        if len(sky.present) > 1:
            slots = [(sky.present, place, None, counts / 2, path) for place in places]
            both = jax.tree.map(lambda *x: jnp.concatenate([y[1:] for y in x]), *slots)
            planets = _sum(draw, both)
        if scene.disk is not None:
            cells = optics.cells(grid)
            wide = cells.padded(1)
            seen = views if turns else views[:1]
            flux = [cell_flux(scene, rule, middle, wide, view) for view in seen]
            flux = sum(flux) / len(flux)
            dust = jnp.moveaxis(electrons(jnp.moveaxis(flux, 0, -1)), -1, 0)
            # A sum over points needs the light at their places. Its mean over a cell
            # of width p differs from it by p**2 / 24 times the curvature.
            here = dust[:, 1:-1, 1:-1]
            beside = dust[:, 1:-1, 2:] + dust[:, 1:-1, :-2]
            beside = beside + dust[:, 2:, 1:-1] + dust[:, :-2, 1:-1]
            image = optics.apply(here - (beside - 4 * here) / 24, nodes_nm, *rest)
            x, y = grid.coordinates()
            arc = jnp.hypot(x - center[0], y - center[1]) * turn_rad
            if instrument.pose is not None:
                x, y = (
                    at - by
                    for at, by in zip((x, y), instrument.pose.shift_arcsec, strict=True)
                )
            i, j = cells.unit_to_pixel(x, y)
            beyond = (jnp.abs(i - (cells.shape[1] - 1) / 2) > cells.shape[1] / 2) | (
                jnp.abs(j - (cells.shape[0] - 1) / 2) > cells.shape[0] / 2
            )
            disk = _mark(_mark_blur(image, arc), beyond, SOURCE_LEFT_OUT), dark[1]
        if scene.local_zodi is not None:
            light = electrons(background(scene, rule, middle))
            local_sky = optics.uniform(light, nodes_nm, *rest), dark[1]

        images, missing = zip(star, planets, disk, local_sky, strict=True)
        together = Image(
            jnp.stack([image.data for image in images]),
            jnp.stack([image.status for image in images]),
            grid,
            ("component",),
            "density",
            max(image.cutoff for image in images),
        )
        return together, jnp.stack(missing), jnp.sum(counts[0])

    if time_bins == 1:
        light, missing_e, starlight_e = in_bin(0)
    else:
        light, missing_e, starlight_e = _sum(in_bin, jnp.arange(time_bins))
    return Collected(detector.gather(light), starlight_e, missing_e)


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
        wavefront: What a drift adds to the optics during this exposure, or None.
        **options: ``nodes`` and ``time_bins`` of :func:`collect`.

    Returns:
        The record as :func:`read` gives it, and the charge as :func:`collect` does.
    """
    ready = prepare(sky, observatory, exposure)
    collected = collect(ready, wavefront, **options)
    return read(ready, collected.charge), collected
