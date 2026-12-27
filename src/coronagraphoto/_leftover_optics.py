"""How the light of two pixels goes together, taken from the optics."""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import refuse_if
from hwoutils.status import is_unknown
from jax import Array
from priorities import Grain

from coronagraphoto.observation import _draw, _sum


def color_of(ready) -> tuple[tuple[float, ...], Array]:
    """Return the wavelengths of an exposure, and what an even light gives at each.

    The light at the wavelengths adds up to one.
    """
    instrument = ready.instrument
    light = instrument.response(ready.telescope, ready.detector)
    light = light * instrument.rule.weights_nm
    return tuple(map(float, instrument.rule.nodes_nm)), light / jnp.sum(light)


def picture_of(ready) -> Grain:
    """Return the correlation of the light of two pixels in the picture of a point.

    It is that of the optics and of the band, and of nothing that an exposure adds.

    Args:
        ready: Any exposure with these optics.
    """
    if ready.instrument.camera is not None:
        raise ValueError(
            "a spectrograph shows no picture of a point source on its detector: give "
            "each part of the leftover light a grain, or correlation=None"
        )
    parts = ready.instrument.optics, ready.instrument.pose, ready.detector
    table, lost = _picture(*parts, *color_of(ready))
    table = refuse_if(
        lost > 0,
        table,
        "these optics show no point source halfway between the axis and the corners of "
        "the frame, so they cannot say how the pixels of a speckle go together. Give "
        "the parts of the leftover light a grain of your own as correlation",
    )
    return Grain(correlation=table)


def _halfway(grid, axis_arcsec) -> tuple[Array, Array, Array]:
    """Return four places halfway from the axis to the corners of a frame.

    Each is on the middle of a pixel: the places ``(4, 2)``, their rows and columns.
    """
    (ny, nx), corners = grid.shape, grid.corners().T
    columns, rows = (
        jnp.clip(jnp.round((edge + axis) / 2), 0, size - 1).astype(int)
        for edge, axis, size in zip(
            grid.unit_to_pixel(*corners),
            grid.unit_to_pixel(*axis_arcsec),
            (nx, ny),
            strict=True,
        )
    )
    return jnp.stack(grid.pixel_to_unit(columns, rows), axis=-1), rows, columns


def _by_step(images, known, rows, columns) -> Array:
    """Return the mean of images by the step from a pixel, ``(2 ny - 1, 2 nx - 1)``.

    The frame cuts off other wings of each. So the image at a step from its point is the
    mean of those that reach as far, and where the optics know it.
    """
    _, ny, nx = images.shape

    def from_point(image, row, column):
        wide = jnp.pad(image, ((ny - 1, ny - 1), (nx - 1, nx - 1)))
        return jax.lax.dynamic_slice(wide, (row, column), (2 * ny - 1, 2 * nx - 1))

    images = jnp.where(known, images, 0.0)
    seen = jnp.sum(jax.vmap(from_point)(images, rows, columns), axis=0)
    counts = 1 * jnp.broadcast_to(known, images.shape)
    reached = jnp.sum(jax.vmap(from_point)(counts, rows, columns), axis=0)
    return seen / jnp.maximum(reached, 1)


@eqx.filter_jit
def _picture(optics, pose, detector, nodes_nm, light) -> tuple[Array, Array]:
    """Return how the light of two pixels goes together in the picture of a point.

    Returns:
        The correlation by the step between two pixels ``(2 ny - 1, 2 nx - 1)``, and the
        light that the optics could not place.
    """
    nodes = jnp.array(nodes_nm), light
    shift = jnp.zeros(2) if pose is None else pose.shift_arcsec
    (ny, nx), cells = detector.charge_grid.shape, detector.cells()
    places, rows, columns = _halfway(detector.charge_grid, shift)

    def picture(place):
        draw, _ = optics.drawing(place - shift, None, cells, None, pose)

        def at_node(node):
            return _draw(draw, node[0][None], node[1][None], 0.0)

        image, lost = _sum(at_node, nodes)
        image = detector.gather(image)
        return image.data, ~is_unknown(image.status), lost

    seen, known, lost = jax.lax.map(picture, places)
    table = _by_step(seen, known, rows, columns)
    whole = [(0, 1), (0, 1)]
    table = jnp.roll(jnp.pad(table, whole), (1 - ny, 1 - nx), (0, 1))
    # A field without the phases that the optics add has the same light at two opposite
    # steps, and so has a correlation. Those phases are in the transform of a picture.
    power = jnp.abs(jnp.fft.rfft2(table))
    # A picture is light that a pixel has summed once. In the covariance of two pixels
    # both of them sum.
    box = np.sinc(np.fft.fftfreq(2 * ny))[:, None] * np.sinc(np.fft.rfftfreq(2 * nx))
    table = jnp.fft.irfft2(power * box, (2 * ny, 2 * nx))
    steps = np.ix_(*(np.arange(1 - n, n) % (2 * n) for n in (ny, nx)))
    return table[steps] / table[0, 0], jnp.sum(lost)
