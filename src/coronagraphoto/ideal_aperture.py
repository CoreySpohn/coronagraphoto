"""The counts of an ideal aperture in even light, for a calculation without an image."""

from dataclasses import replace

import equinox as eqx
import jax.numpy as jnp
from chargedup.integration import (
    AbstractDetector,
    AbstractPixelArray,
    IntegratingDetector,
)
from chargedup.readout import FlaggedPlan
from hwoutils.status import as_status
from jax.typing import ArrayLike
from optixstuff import FramePlan
from optixstuff.light import Image

from coronagraphoto.aperture_counts import (
    Counts,
    Subtraction,
    _floor_status,
    _read_maps,
)


def _middle_of(detector: AbstractDetector) -> AbstractDetector:
    """Return the smallest window that keeps the middle pixel and all that leaks in."""
    reach, (ny, nx) = detector.margin_px, detector.grid.shape
    size = 2 * reach + 1
    if not isinstance(detector, AbstractPixelArray) or size > min(ny, nx):
        return detector
    row, column = detector.origin_yx
    first = row + ny // 2 - reach, column + nx // 2 - reach
    window = dict(shape=(size, size), origin_yx=first)
    if isinstance(detector, IntegratingDetector) and detector.offset_e.ndim:
        y, x = ny // 2 - reach, nx // 2 - reach
        window["offset_e"] = detector.offset_e[y : y + size, x : x + size]
    return replace(detector, **window)


@eqx.filter_jit
def ideal_counts(
    detector: AbstractDetector,
    plan: FramePlan,
    electrons: ArrayLike,
    pixels: ArrayLike,
    response: ArrayLike,
    star_flux: ArrayLike,
    passed: ArrayLike,
    subtraction: Subtraction,
    status: ArrayLike = 0,
) -> Counts:
    """Return the sums of an ideal aperture whose pixels all take the same light.

    It is what :meth:`~coronagraphoto.aperture_counts.Background.counts` returns for an
    ``IdealCircle`` on an even image, through the same code for the noise. The pixel in
    the middle of the array stands for all of them, its dark charge, flat and reads
    included.

    Args:
        detector: The detector.
        plan: Frames of one exposure.
        electrons: Electrons of light in one pixel in one exposure, by ``COMPONENTS``
            (star, planets, disk, local_sky, thermal, field), shape (6,), without the
            planet of interest. The dark charge is the detector's own.
        pixels: Number of pixels under the aperture, a fraction allowed.
        response: Electrons in the whole aperture in one exposure for one
            photon/s/m^2/nm from the planet at each node, shape (Q,).
        star_flux: Photons/s/m^2/nm of the star at the nodes, shape (Q,).
        passed: The planet's light that passes here over that at the best place.
        subtraction: How the light around the planet is taken away.
        status: One word of ``hwoutils.status`` for what the light does not know.
    """
    # Ramp flags are defined on the same window as the offset map.
    original = detector.grid.shape
    detector = _middle_of(detector)
    if isinstance(plan, FlaggedPlan) and plan.kept.shape[-2:] == original:
        ny, nx = detector.grid.shape
        y, x = original[0] // 2 - ny // 2, original[1] // 2 - nx // 2
        plan = eqx.tree_at(
            lambda p: p.kept, plan, plan.kept[..., y : y + ny, x : x + nx]
        )
    grid = detector.charge_grid.shape
    row, column = grid[0] // 2, grid[1] // 2
    # What the pixel takes of even light: its flat, as an image would have it.
    cells = detector.cells()
    per_area = jnp.full(cells.shape, 1 / detector.grid.pixel_area)
    words = jnp.zeros(cells.shape, dtype=as_status(0).dtype)
    # An even density has no detail: any small cutoff states that.
    even = Image(per_area, words, cells, (), "density", cutoff=1e-9)
    flat = detector.gather(even).data[row, column]
    light = jnp.asarray(electrons)[:, None, None] * flat
    light = jnp.broadcast_to(light, (len(light), *grid))
    light = jnp.concatenate((light, detector.dark_charge(plan)[None]))
    words = jnp.full(grid, 0, dtype=as_status(0).dtype)
    maps = _read_maps(detector, plan, light, words)
    status = as_status(status) | maps["words"][row, column]
    # Background.counts forms these sums from weights on a patch of pixels. One
    # function could serve both, from the maps and the sums of the weights.
    background = pixels * maps["parts"][:, :, row, column]
    read = pixels * maps["terms"][:, row, column]
    reference = pixels * maps["reference"][:, row, column] + read[1]
    slopes = jnp.maximum(maps["slopes"][:, row, column], 0)
    response = slopes[:, None] * jnp.asarray(response) * flat
    status = status | _floor_status(subtraction, background[0, 0])
    return Counts(
        background,
        response,
        response[0] @ jnp.asarray(star_flux),
        read,
        reference,
        passed,
        plan.live_time_s,
        status,
        subtraction,
    )
