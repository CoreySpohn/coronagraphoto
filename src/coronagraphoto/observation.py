"""What an exposure collects and records on average, and what the prediction lacks.

:func:`collect` follows the light of one prepared exposure to the charge in the pixels,
component by component. :func:`expected` adds the mean of the record, which a detector
makes from the sum of the charges. A law, a fit or a survey maps the first one over
exposures and reads the charge itself::

    collected = jax.vmap(collect)(exposures)
"""

from collections.abc import Mapping
from functools import partial
from operator import add
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.status import (
    BLUR_LEFT_OUT,
    DISK_LEFT_OUT,
    SOURCE_LEFT_OUT,
    is_unknown,
)
from jax import Array
from jax.lax import stop_gradient
from optixstuff.grids import PixelGrid
from optixstuff.light import Image, Pose, Wavefront
from optixstuff.optics import AbstractOptics, Support
from skyscapes.light import background, cell_flux, sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, PreparedExposure, prepare
from coronagraphoto.observatory import Observatory

__all__ = ["COMPONENTS", "Collected", "Prediction", "collect", "expected", "read"]

COMPONENTS = ("star", "planets", "disk", "local_sky")
"""The order of the components on the axis of that name."""

LARGEST_BLUR = 0.02  # tol: physical, share of the peak of a source
"""Error from motion within a time bin, over the peak of the image, above which a source
carries ``BLUR_LEFT_OUT``. Away from the mask that is a path of about 0.4 lambda/D."""
LONGEST_ARC = 0.3  # tol: physical, path in units of the resolution
"""Arc that a turning roll draws in one time bin, in units of the shortest wavelength
over the diameter, above which a pixel of a disk carries ``BLUR_LEFT_OUT``."""
LARGEST_SHARE = 0.01  # tol: physical, share of the light in a pixel
"""Share of a disk's light in a pixel that may come from outside the cells before the
pixel carries ``DISK_LEFT_OUT``."""


class Collected(eqx.Module):
    """The mean charge of one exposure before it is read, and what it lacks.

    All of it is in electrons in the pixels of ``detector.charge_grid``, which reach
    past the recorded ones where neighbors are coupled. The dark charge is not in it.
    For the charge ``q`` summed over the components, ``detector.read_out(q, plan)`` is
    the mean of the record and ``detector.variance(q, plan)`` its variance.

    ``missing_e`` and ``error_e`` are estimates of a size, not of a bias, and they have
    no part in the charge. Add them over the pixels of an aperture and over exposures as
    they are. Noise adds in squares, so a ratio to the noise is formed after the sums
    and not pixel by pixel. They say nothing about the wavelength nodes, the wavefront
    or the data behind the optics.

    Attributes:
        charge: Light that the pixels collect, with the axes ``("component",)`` in the
            order of ``COMPONENTS``.
        starlight_e: Electrons that the star would give if the optics let all of its
            light pass. It is the size of a star image that exposures share.
        missing_e: Light that a component may lack, from ``optics.support``, in the
            shape of ``charge.data`` and before the flat. For the star and the planets
            it is that of sources which the optics cannot place. For the disk it is
            light from a ring one cell wide around the cells of the optics; a disk that
            goes on beyond it lacks more, and cells that the optics cannot place carry
            ``SOURCE_LEFT_OUT`` and are not counted. It is infinite where a pixel is
            unknown, or where the optics give no estimate. What an even sky lacks is
            not known here.
        error_e: Size of the error of the light that is there, in the same shape. For
            planets it is the blur of their motion within a time bin, from the optics at
            one wavelength. For the disk it is what the width of the cells would do
            without its correction, which lies above the error that remains, and the
            blur of a changing roll. That blur is the one of the image: what the mask
            changes along the arc is not in it.
    """

    charge: Image
    starlight_e: Array
    missing_e: Array
    error_e: Array


class Prediction(eqx.Module):
    """The mean of one record, and the charge that it was read from.

    Attributes:
        image: Mean of the recorded pixels, dark charge and offset included, in the unit
            of the detector: electrons, or frames that count. Its status combines those
            of the components and of the detector.
        collected: The charge by component.
    """

    image: Image
    collected: Collected


class _Light(NamedTuple):
    """Sums over an exposure: densities on the optical grid, and light on the pixels."""

    image: Image
    error: Array
    missing_e: Array


def _sum(function, inputs):
    """Add what a function returns for each input, without a stack of images."""

    def plus(one, other):
        return jax.tree.map(add, one, other, is_leaf=lambda x: isinstance(x, Image))

    first = jax.tree.map(lambda x: x[0], inputs)
    layout = jax.eval_shape(function, first)
    zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), layout)

    @partial(jax.checkpoint, prevent_cse=False)
    def step(total, item):
        return plus(total, function(item)), None

    return jax.lax.scan(step, zero, inputs)[0]


def _curvature(image: Image) -> Array:
    """Return the second derivatives along both axes, added, from differences."""
    data = image.data
    rim = jnp.pad(data, 1, mode="edge")
    dx, dy = np.hypot(*np.asarray(image.grid.basis))
    across = (rim[1:-1, 2:] + rim[1:-1, :-2] - 2 * data) / dx**2
    return across + (rim[2:, 1:-1] + rim[:-2, 1:-1] - 2 * data) / dy**2


def _mark(image: Image, where, bit) -> Image:
    """Set one status bit of an image, in all of it or pixel by pixel."""
    words = image.status | jnp.where(where, bit, 0).astype(jnp.int32)
    return eqx.tree_at(lambda x: x.status, image, words)


class _Camera(NamedTuple):
    """Everything between the sky and the charge that holds during an exposure."""

    optics: AbstractOptics
    support: Support | None
    nodes_nm: Array
    grid: PixelGrid
    pixels: PixelGrid
    wavefront: Wavefront | None
    pose: Pose | None

    @property
    def rest(self) -> tuple:
        """The arguments that follow the light in every method of an optic."""
        return self.nodes_nm, self.grid, self.wavefront, self.pose

    def _density_from(self, offset) -> Array:
        """Return the estimated wings of unit light from a place, per pixel."""
        x, y = self.pixels.coordinates()
        center = stop_gradient(offset)
        if self.pose is not None:
            center = center + stop_gradient(self.pose.shift_arcsec)
        apart = jnp.hypot(x - center[0], y - center[1])
        return self.support.density(apart) * self.pixels.cell_area("grid")

    def draw(self, offset, diameter, electrons) -> _Light:
        """Draw one source that holds still, with its electrons at each node."""

        def at_node(node):
            nm, value = node
            image = self.optics.columns(
                offset, diameter, nm[None], self.grid, self.wavefront, self.pose
            )
            lost = jnp.any(image.status & SOURCE_LEFT_OUT)
            return image.weigh("node", value[None]), jnp.where(lost, abs(value), 0)

        image, lost = _sum(at_node, (self.nodes_nm, electrons))
        if self.support is None:
            missing = jnp.zeros(self.pixels.shape)  # the image is unknown everywhere
        else:
            missing = lost * self._density_from(offset)
        return _Light(image, jnp.zeros_like(image.data), missing)

    def draw_moving(self, offset, ends, electrons) -> _Light:
        """Draw a planet at its mean place, and say what its motion would change.

        An even motion changes the image by a sixth of the second difference between
        the ends and the middle of the path (Simpson's rule). It takes the optics,
        because a mask can change the light more along the path than the image moves.
        One wavelength is enough for a size.
        """
        nm = self.nodes_nm[self.nodes_nm.size // 2]

        def alone(place):
            args = nm[None], self.grid, self.wavefront, self.pose
            image = self.optics.columns(place, None, *args)
            return image.weigh("node", jnp.ones(1)).data

        start, middle, stop = jax.lax.map(alone, jnp.stack((ends[0], offset, ends[1])))
        error = jnp.sum(electrons) * (start - 2 * middle + stop) / 6
        light = self.draw(offset, None, electrons)
        blurred = jnp.max(jnp.abs(error)) > LARGEST_BLUR * jnp.max(light.image.data)
        return light._replace(
            image=_mark(light.image, blurred, BLUR_LEFT_OUT),
            error=stop_gradient(error),
        )

    def draw_disk(self, electrons, cells: PixelGrid, divisions, center, turn_rad):
        """Draw light in cells, given with a ring one cell of the optic wide."""
        n = divisions
        inner = np.s_[:, n:-n, n:-n]
        light = electrons[inner]
        # A sum over points needs the light at their places. Its mean over a cell of
        # width p differs from it by p**2 / 24 times the curvature.
        shifted = [
            jnp.roll(electrons, k, axis)[inner] for k in (1, -1) for axis in (1, 2)
        ]
        light = light - (sum(shifted) - 4 * light) / 24
        if n == 1:
            image = self.optics.apply(light, *self.rest)
        else:
            image = self.optics.sum_cells(light, cells.refined(n), *self.rest)

        x, y = self.grid.coordinates()
        arc = jnp.hypot(x - center[0], y - center[1]) * turn_rad
        image = _mark(image, arc * image.cutoff > LONGEST_ARC, BLUR_LEFT_OUT)
        # A motion over a path L gives L**2 / 24 of the curvature along the path, which
        # is half of the whole one where the image is round.
        width = cells.cell_area("grid") / n**2
        error = stop_gradient((width / 24 + arc**2 / 48) * _curvature(image))

        outer = cells.padded(1)
        blocks = electrons.reshape(-1, outer.shape[0], n, outer.shape[1], n)
        rim = np.pad(np.zeros(cells.shape, bool), 1, constant_values=True)
        ring = stop_gradient(blocks.sum(axis=(0, 2, 4))[rim])
        if self.support is None:
            missing = jnp.where(jnp.any(ring != 0), jnp.inf, 0.0)
            return _Light(image, error, jnp.full(self.pixels.shape, missing))
        places = jnp.stack([axis[rim] for axis in outer.coordinates()], axis=-1)
        missing = _sum(
            lambda cell: cell[1] * self._density_from(cell[0]), (places, abs(ring))
        )
        return _Light(image, error, missing)


def _check_options(ready, time_bins, cell_divisions):
    if not ready.instrument.makes_images:
        raise TypeError("an aperture table cannot make an image")
    if ready.instrument.rule.shares is not None:
        raise ValueError("supply the full rule and use nodes for a coarse prediction")
    for name, value in (("time_bins", time_bins), ("cell_divisions", cell_divisions)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")


@eqx.filter_jit
def collect(
    ready: PreparedExposure,
    wavefront: Wavefront | None = None,
    *,
    nodes: int | None = None,
    time_bins: int = 1,
    cell_divisions: int = 1,
) -> Collected:
    """Return the mean charge of one exposure by component, before it is read.

    It takes an exposure as numbers, from :func:`~coronagraphoto.exposure.prepare`, so
    it can be mapped over exposures, compiled and differentiated. Exposures whose parts
    have the same kind and shape share one program.

    **Motion.** With one time bin a planet is a point at its mean place, although it
    moves and the roll may turn. A path of 0.9 lambda/D in one bin makes its peak 10
    percent too high, and beside the dark line of a mask a third of that length made it
    30 percent too low. ``error_e`` holds the size, which falls as the square of the
    number of bins. Above ``LARGEST_BLUR`` the image carries ``BLUR_LEFT_OUT``. If reads
    interrupt the light, a multiple of the number of frames leaves them out exactly.

    **Detail of a disk.** Disk light is integrated over the cells of the optics and
    put at their centers, with a second difference that corrects for the width of a
    cell. Beside a sharp edge a cell can then be negative. For a spot of two cells
    between its half-power points the error that remains is 0.7 percent of the peak of
    the image, with cells of half the width 0.05 and of a third 0.01. For a disk with
    a sharp inner edge it was 0.15, 0.06 and 0.02 percent. The largest ``error_e`` was
    above the largest error that remained in all of these, by 1.2 to 35 times.

    Args:
        ready: The exposure as numbers.
        wavefront: What a drift adds to the optics during this exposure, or None. The
            command of the exposure is added here, and the optics add their own. No
            drift and no slew is inferred from the telescope.
        nodes: Number of wavelength nodes for the optics, for the preconditioner of a
            solver and never for a number that is reported. None takes the full rule.
        time_bins: Parts of equal collecting time, each with one place per source.
        cell_divisions: Parts of each cell of the optics per side, for a disk with
            detail finer than about two cells. The time for the disk grows as its
            square.

    Returns:
        The charge, and estimates of what it lacks.
    """
    _check_options(ready, time_bins, cell_divisions)
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    optics, rule = instrument.optics, instrument.rule
    if ready.command is not None:
        wavefront = ready.command if wavefront is None else wavefront + ready.command
    few = rule if nodes is None else optics.coarse(rule, nodes)
    grid = detector.cells()
    camera = _Camera(
        optics,
        # A live optic works its estimate out, so read it once.
        jax.tree.map(stop_gradient, optics.support),
        jnp.asarray(few.nodes_nm),
        grid,
        detector.charge_grid,
        wavefront,
        instrument.pose,
    )
    response = instrument.response(ready.telescope, detector)
    duration_s = ready.plan.live_time_s / time_bins

    def electrons(flux):
        # The sky and the losses are cheap and stay on the full rule. Only the optics
        # run on the few nodes.
        at_nodes = few.condense(flux * response, axis=-1)
        return at_nodes * few.weights_nm * duration_s

    def in_bin(i):
        start, stop = _bin_edges(ready, i, time_bins, duration_s)
        middle = (start + stop) / 2
        span = ready.stop_s - ready.start_s
        first, pointing, last = (
            ready.pointing.at((time - ready.start_s) / span)
            for time in (start, middle, stop)
        )

        def on_detector(pointing, offsets):
            xy = pointing.detector_offsets_arcsec(*offsets.T, parity=-1)
            return jnp.stack(xy, axis=-1)

        sky = sources(scene, rule, start, stop)
        places = on_detector(pointing, sky.offset_arcsec)
        ends = (
            on_detector(first, sky.ends_arcsec[:, 0]),
            on_detector(last, sky.ends_arcsec[:, 1]),
        )
        counts = electrons(sky.flux)
        star = camera.draw(places[0], sky.diameter_arcsec[0], counts[0])
        dark = jax.tree.map(jnp.zeros_like, star)

        def planet(item):
            present, *light = item
            drawn = camera.draw_moving(*light)
            return jax.tree.map(lambda x: jnp.where(present, x, 0), drawn)

        planets = disk = local = dark
        if len(sky.present) > 1:
            one = (sky.present, places, ends, counts)
            planets = _sum(planet, jax.tree.map(lambda x: x[1:], one))
        if scene.disk is not None:
            cells = optics.cells(grid)
            wide = cells.padded(1).refined(cell_divisions)
            flux = cell_flux(scene, rule, middle, wide, pointing)
            dust = jnp.moveaxis(electrons(jnp.moveaxis(flux, 0, -1)), -1, 0)
            turn_rad = stop_gradient(
                jnp.radians(jnp.abs(last.roll_deg - first.roll_deg))
            )
            disk = camera.draw_disk(dust, cells, cell_divisions, places[0], turn_rad)
        if scene.local_zodi is not None:
            even = optics.uniform(
                electrons(background(scene, rule, middle)), *camera.rest
            )
            local = _Light(even, dark.error, dark.missing_e)
        return _stack((star, planets, disk, local)), jnp.sum(counts[0])

    if time_bins == 1:
        light, starlight_e = in_bin(0)
    else:
        light, starlight_e = _sum(in_bin, jnp.arange(time_bins))
    return _gather(detector, light, starlight_e)


def _bin_edges(ready, i, time_bins, duration_s):
    """Return the start and stop of one time bin, without the reads at its ends.

    The bins split the collecting time. If their number is a multiple of the frames,
    none of them spans a read.
    """
    if time_bins == 1:
        return ready.start_s, ready.stop_s
    frames = ready.plan.n_frames
    dead_s = ready.stop_s - ready.start_s - ready.plan.live_time_s
    read_s = dead_s / jnp.maximum(frames - 1, 1)
    before = jnp.floor(i * frames / time_bins)
    after = jnp.ceil((i + 1) * frames / time_bins) - 1
    start = ready.start_s + i * duration_s + before * read_s
    return start, ready.start_s + (i + 1) * duration_s + after * read_s


def _stack(parts) -> _Light:
    """Put the components on a named axis."""
    images = [part.image for part in parts]
    image = Image(
        jnp.stack([image.data for image in images]),
        jnp.stack([image.status for image in images]),
        images[0].grid,
        ("component",),
        "density",
        max(image.cutoff for image in images),
    )
    rest = (jnp.stack([getattr(p, x) for p in parts]) for x in ("error", "missing_e"))
    return _Light(image, *rest)


def _gather(detector, light: _Light, starlight_e) -> Collected:
    """Collect the light, and its error by the same linear map, in the pixels."""
    image, count = light.image, len(COMPONENTS)
    both = detector.gather(
        Image(
            jnp.concatenate((image.data, light.error)),
            jnp.concatenate((image.status, jnp.zeros_like(image.status))),
            image.grid,
            image.axes,
            image.measure,
            image.cutoff,
        )
    )
    data, words = both.data[:count], both.status[:count]
    missing = jnp.where(is_unknown(words), jnp.inf, light.missing_e)
    at = COMPONENTS.index("disk")
    noticed = missing[at] > LARGEST_SHARE * jnp.abs(data[at])
    words = words.at[at].set(words[at] | jnp.where(noticed, DISK_LEFT_OUT, 0))
    charge = Image(data, words, both.grid, ("component",), "total")
    return Collected(charge, starlight_e, missing, jnp.abs(both.data[count:]))


@eqx.filter_jit
def _predict(ready, wavefront, nodes, time_bins, cell_divisions) -> Prediction:
    collected = collect(
        ready,
        wavefront,
        nodes=nodes,
        time_bins=time_bins,
        cell_divisions=cell_divisions,
    )
    # The record is made from all the charge: a count of a sum is not a sum of counts.
    total = collected.charge.weigh("component", jnp.ones(len(COMPONENTS)))
    return Prediction(read(ready, total), collected)


def read(ready: PreparedExposure, charge: Image) -> Image:
    """Return the mean record of all the charge of an exposure.

    Args:
        ready: The exposure as numbers.
        charge: Charge in the pixels of ``detector.charge_grid``, summed over the
            components and without the dark charge.

    Returns:
        The mean of the recorded pixels, dark charge and offset included. Its status
        combines that of the charge with that of the detector.
    """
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
    *,
    nodes: int | None = None,
    time_bins: int = 1,
    cell_divisions: int = 1,
) -> Prediction:
    """Return the mean of the record of one exposure, with the charge by component.

    The record is a sum over frames before it is converted to data numbers. See
    :func:`collect` for the options, for what one time bin and one cell stand for, and
    for the marks that say when they are too coarse.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure.
        wavefront: What a drift adds to the optics during this exposure, or None.
        nodes: Number of wavelength nodes for the optics, or None for the full rule.
        time_bins: Parts of equal collecting time.
        cell_divisions: Parts of each cell of a disk per side.

    Returns:
        The mean record and the charge.
    """
    ready = prepare(sky, observatory, exposure)
    return _predict(ready, wavefront, nodes, time_bins, cell_divisions)
