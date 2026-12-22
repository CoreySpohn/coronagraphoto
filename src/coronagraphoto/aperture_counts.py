"""How long a planet takes to see: sums under an aperture in place of images.

A survey asks this 100,000 times for every star. The signal of a planet and its noise
are weighted sums of pixels. :func:`reduce_to_apertures` works out once what unit light
adds to them at a lattice of places, and :func:`counts` adds up the light of a visit::

    survey = reduce_to_apertures(
        observatory, "imager", Circular(0.7), lattice, [0, 5e-4, 1e-3]
    )
    leftover = Subtraction(star=0.02, basis="change of the halo in a day, campaign 3")
    here = counts(sky, survey, exposure, (0.10, 0.05), leftover)
    time_s = here.exposure_time_s(flux, snr=7.0)

The image of :func:`~coronagraphoto.observation.collect` is the reference for each
number, and :func:`counts` sums that image itself if the optics still make one.
"""

import math
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, optional, require_range
from hwoutils.map_coordinates import map_coordinates
from hwoutils.status import (
    BLUR_LEFT_OUT,
    PIXEL_UNKNOWN,
    SOURCE_LEFT_OUT,
    SOURCE_UNKNOWN,
    as_status,
    is_unknown,
)
from jax import Array
from optixstuff import FramePlan
from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular
from skyscapes.light import background, cell_flux, sources

from coronagraphoto.exposure import PreparedExposure, prepare
from coronagraphoto.observation import (
    COMPONENTS,
    LONGEST_PATH,
    _at_centers,
    _two_places,
    collect,
)
from coronagraphoto.observatory import Instrument, Observatory

__all__ = [
    "BACKGROUND",
    "HIDDEN",
    "TOO_FAINT",
    "Counts",
    "Subtraction",
    "counts",
    "counts_of",
    "reduce_to_apertures",
]

BACKGROUND = (*COMPONENTS, "dark")
"""The order of the parts of ``Counts.background``."""

# Free bits of the kind that reports something and does not stop a read. Their place is
# the register, hwoutils.status.
HIDDEN = 1 << 21
"""The planet is not seen in time, and at the best place of the table it would be."""
TOO_FAINT = 1 << 22
"""The planet would not be seen in time at the best place of the table either."""

_FAINT_E = 0.01  # tol: algorithm, electrons in a pixel at which weights are formed
_RINGING = 1e-6  # tol: algorithm, share of the largest sum that a cell may be below 0


class Subtraction(eqx.Module):
    """What taking away the light around a planet leaves behind, and what it costs.

    Photon noise averages down. An error in the light that is taken away does not: it
    grows as fast as the signal, so it sets a limit that no time overcomes. Nothing in
    an exposure tells its size, so it has to be given.

    Attributes:
        star: Starlight under the aperture that differs between the exposures and stays,
            one standard deviation, as a share of the mean starlight there.
        disk: The same for the light of the disk.
        reference_share: Share of the whole visit that is spent on a reference, from 0
            for none to below 1. The reference is as bright as this star, and its
            starlight, local sky, dark charge and reads add their noise. A visit takes
            the time on this star over one minus the share.
        reference_system: How much of the disk and of the other planets the reference
            shows too: 0 for a star without them, 1 for this star at another roll. With
            half of the visit on it, 1 doubles every background, as the calculators of
            AYO and pyEDITH do.
        basis: Where the numbers come from, for a person to read.
    """

    star: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    disk: Array = eqx.field(converter=as_float_leaf, kw_only=True, default=0.0)
    reference_share: Array = eqx.field(
        converter=as_float_leaf, kw_only=True, default=0.0
    )
    reference_system: Array = eqx.field(
        converter=as_float_leaf, kw_only=True, default=0.0
    )
    basis: str = eqx.field(static=True, kw_only=True)

    def __check_init__(self):
        """Refuse shares that cannot be one, and numbers without an origin."""
        require_range("star", self.star, 0.0)
        require_range("disk", self.disk, 0.0)
        require_range("reference_system", self.reference_system, 0.0, 1.0)
        require_range("reference_share", self.reference_share, 0.0, 1.0, open_high=True)
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError("basis must say where the shares come from")


class Counts(eqx.Module):
    """The mean and the variance of one weighted sum of pixels, part by part.

    The first axis of every array is (mean, variance). All values are those of one
    exposure, in the unit that the detector records: electrons, or frames that count.
    Photons, dark charge and reads all add to the variance in proportion to the time, at
    the frame time of the exposure.

    Attributes:
        background: All but the planet of interest, shape (2, 5), in the order of
            ``BACKGROUND``.
        gain: For one photon/s/m^2/nm from the planet at each node, shape (2, Q).
        read: What the reads add, shape (2,).
        best_gain: ``gain`` at the place in the table where most light passes, or None
            where an image was summed.
        live_time_s: Time in which this exposure collects light.
        status: One word of ``hwoutils.status``. If it is unknown, every answer is NaN,
            and NaN means nothing else.
        subtraction: The assumptions about the light that is taken away.
    """

    background: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)
    read: Array = eqx.field(converter=as_float_leaf)
    best_gain: Array | None = eqx.field(converter=optional(as_float_leaf))
    live_time_s: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=as_status)
    subtraction: Subtraction

    def _rates(self, gain, flux) -> tuple[Array, Array, Array]:
        """Return the signal, the variance and the square of the lasting error.

        Per second, per second and per second squared.
        """
        left, (mean, variance) = self.subtraction, self.background
        signal, own = gain @ as_float_leaf(flux)
        share = left.reference_share
        # The reference is scaled up to the time on the star.
        scale = jnp.where(share > 0, (1 - share) / jnp.where(share > 0, share, 1), 0)
        system = left.reference_system
        there = jnp.stack([1.0, system, system, 1.0, 1.0]) @ variance + self.read[1]
        noise = own + jnp.sum(variance) + self.read[1] + scale * there
        lasting = (left.star * mean[0]) ** 2 + (left.disk * mean[2]) ** 2
        time = self.live_time_s
        return signal / time, noise / time, lasting / time**2

    def _time_s(self, gain, flux, snr) -> Array:
        signal, noise, lasting = self._rates(gain, flux)
        room = signal**2 - snr**2 * lasting
        reached = (signal > 0) & (room > 0)
        time = snr**2 * noise / jnp.where(reached, room, 1.0)
        time = jnp.where(reached, time, jnp.inf)
        time = jnp.where(jnp.isfinite(signal + noise), time, jnp.nan)
        return jnp.where(is_unknown(self.status), jnp.nan, time)

    def moments(self, flux, duration_s) -> tuple[Array, Array]:
        """Return the signal of a planet and the variance of its measurement.

        Args:
            flux: Photons/s/m^2/nm from the planet at the nodes of the rule, shape (Q,).
            duration_s: Time that collects light on this star, any number of frames.

        Returns:
            The mean of the planet, and the variance of the sum after the subtraction.
        """
        signal, noise, lasting = self._rates(self.gain, flux)
        variance = noise * duration_s + lasting * duration_s**2
        moments = signal * duration_s, variance
        return tuple(
            jnp.where(is_unknown(self.status), jnp.nan, value) for value in moments
        )

    def snr(self, flux, duration_s) -> Array:
        """Return the signal over its standard deviation, 0 for no time.

        Args:
            flux: As for :meth:`moments`.
            duration_s: As for :meth:`moments`.
        """
        signal, variance = self.moments(flux, duration_s)
        return signal / jnp.sqrt(jnp.where(variance == 0, 1.0, variance))

    def exposure_time_s(self, flux, snr) -> Array:
        """Return the time on this star that reaches a signal to noise ratio.

        The inverse of :meth:`snr`. It is infinite if no time does, and :meth:`reason`
        then says why. Reads that do not overlap the light and time on a reference star
        come on top.

        Args:
            flux: As for :meth:`moments`.
            snr: The ratio to reach, above 0.
        """
        return self._time_s(self.gain, flux, snr)

    def reason(self, flux, snr, longest_s=jnp.inf) -> Array:
        """Return why the planet is not seen in time, as a status word.

        Args:
            flux: As for :meth:`moments`.
            snr: The ratio to reach, above 0.
            longest_s: The most time on this star that a survey would give. Without a
                lasting error every planet is seen in the end, so give one.

        Returns:
            ``status``, with ``HIDDEN`` or ``TOO_FAINT`` in it if the time is known and
            longer than ``longest_s``. A place beyond the table has ``SOURCE_UNKNOWN``.
        """
        if self.best_gain is None:
            raise ValueError(
                "an image does not say where its mask is clear; reduce the instrument "
                "to apertures first"
            )
        time = self.exposure_time_s(flux, snr)
        late = (time > longest_s) | jnp.isinf(time)
        best = self._time_s(self.best_gain, flux, snr)
        seen = (best <= longest_s) & jnp.isfinite(best)
        return self.status | jnp.where(late, jnp.where(seen, HIDDEN, TOO_FAINT), 0)


class _Pixel(NamedTuple):
    """What the detector makes of one pixel: a tangent to its mean and its variance."""

    slopes: Array  # of (mean, variance) in the charge, light and dark together
    dark_e: Array
    terms: Array  # (mean, variance) that the charge does not carry
    status: Array


def _read_pixel(detector, charge_e, plan) -> _Pixel:
    """Read a pixel in the middle of an even light, without reading the whole array."""
    hardware = detector.hardware
    values = (
        hardware.dark_current_e_per_pixel_s,
        hardware.clock_induced_charge_e_per_pixel_frame,
        hardware.read_noise_e_rms,
        hardware.excess_noise_factor_sq,
        getattr(detector, "offset_e", 0.0),
    )
    if any(jnp.ndim(value) for value in values):
        raise ValueError(
            "sums under an aperture need one dark current, one noise and one offset "
            "for all pixels, and this detector has a map of them"
        )
    ny, nx = detector.grid.shape
    row, col = detector.origin_yx[0] + ny // 2, detector.origin_yx[1] + nx // 2
    one = replace(detector, shape=(1, 1), origin_yx=(row, col))
    # All the pixels that a charge reaches are recorded, so its weight is whole.
    reach = one.charge_grid.shape[0] // 2
    patch = replace(
        detector, shape=(2 * reach + 1,) * 2, origin_yx=(row - reach, col - reach)
    )
    charge = jnp.full(patch.charge_grid.shape, charge_e)
    _, slopes, _ = patch.pull_back(jnp.ones(patch.grid.shape), charge, plan)
    at = slopes.shape[1] // 2
    return _Pixel(
        slopes[:, at, at],
        patch.dark_charge(plan)[at, at],
        patch.read_terms(charge, plan)[:, reach, reach],
        patch.status(charge, plan)[reach, reach],
    )


def _on_pixels(aperture, frame, detector, center_arcsec):
    """Return the weight of each recorded pixel, and whether the circle is cut off."""
    grid = replace(detector.grid, frame=frame)
    center = jnp.stack(grid.unit_to_pixel(*center_arcsec))
    circle = Circular(aperture.radius_lod).weights_on(
        grid, center, wavelength_nm=frame.reference_wavelength_nm
    )
    return circle.weights, circle.clipped


def _marks(detector, charge, weights) -> Array:
    """Combine the status words of a charge in the recorded pixels with a weight."""
    (ny, nx), (wide_y, wide_x) = detector.grid.shape, charge.grid.shape
    top, left = (wide_y - ny) // 2, (wide_x - nx) // 2
    words = charge.status[..., top : top + ny, left : left + nx]
    return jnp.bitwise_or.reduce(jnp.where(weights != 0, words, 0), axis=None)


class _Weights(NamedTuple):
    """One aperture as weights for (mean, variance), before the detector's tangent."""

    image: Array  # on a charge in pixels, or for an ideal circle on a density
    charge: Array  # their sum for one electron in every pixel, (2,)
    read: Array  # their sum for one electron at every read, (2,)


def _weigh(aperture, frame, detector, center_arcsec) -> _Weights:
    if isinstance(aperture, IdealCircle):
        return _weigh_circle(aperture, frame, detector, center_arcsec)
    weights, _ = _on_pixels(aperture, frame, detector, center_arcsec)
    plan = FramePlan(1.0, 1)
    faint = jnp.full(detector.charge_grid.shape, _FAINT_E)
    _, charge, read = detector.pull_back(weights, faint, plan)
    # The tangent of the detector is taken out here and put back at each visit, so that
    # its noise, its dark current and a count of photons follow that.
    charge = charge / _read_pixel(detector, _FAINT_E, plan).slopes[:, None, None]
    return _Weights(charge, jnp.sum(charge, axis=(1, 2)), jnp.sum(read, axis=(1, 2)))


def _weigh_circle(aperture, frame, detector, center_arcsec) -> _Weights:
    """Integrate a density over the circle itself.

    The density is band limited, so sinc functions read it between its samples. The
    points of the integral are even in angle and Gaussian in the square of the radius.
    """
    radius = aperture.radius_lod * frame.lod_to_arcsec(frame.reference_wavelength_nm)
    order = 8 + 4 * math.ceil(aperture.radius_lod)
    square, part = np.polynomial.legendre.leggauss(order)
    angle = np.pi * np.arange(2 * order) / order
    out = radius * np.sqrt((square + 1) / 2)[:, None]
    x, y = (
        center_arcsec[0] + out * np.cos(angle),
        center_arcsec[1] + out * np.sin(angle),
    )
    cells, area = detector.cells(), np.pi * radius**2
    columns, rows = cells.unit_to_pixel(x, y)
    across = jnp.sinc(columns[..., None] - jnp.arange(cells.shape[1]))
    up = jnp.sinc(rows[..., None] - jnp.arange(cells.shape[0]))
    light = jnp.einsum("r,ray,rax->yx", part, up, across) * area / (4 * order)
    pixels = jnp.full(2, area / detector.grid.pixel_area)
    return _Weights(jnp.stack((light, light)), pixels, pixels)


def reduce_to_apertures(
    observatory: Observatory,
    name: str,
    aperture: Circular | IdealCircle,
    offsets,
    diameters_arcsec,
    *,
    cells=None,
    batch_size: int = 16,
) -> Observatory:
    """Return an observatory in which one instrument holds sums and makes no images.

    It images each unit of light once: a planet at each place of a lattice, the star, an
    even sky, and every cell of a disk. It sums each image under the aperture at every
    place. The table then holds the optics, and the pixels with their flat, diffusion
    and coupling: **changing one of these afterwards has no effect.** Dark current,
    noise, photon counting, throughput and quantum efficiency stay on the observatory
    and are read at each visit.

    **The lattice** has to resolve a pixel. With 8 steps per pixel the light is right to
    0.5 percent and the read variance to 0.2, in three coronagraphs. The errors of other
    steps are in :meth:`~optixstuff.aperture_table.ApertureTable.at`. An ``IdealCircle``
    has no pixels, and 2 steps per lambda/D do.

    **Size.** The disk takes two numbers for each place and cell, and that again for
    each node if the optics have an image of their own there. A lattice over a whole
    dark hole does not fit in memory. Cut it to the places that are needed.

    Settings are not carried over, because one may change what the table holds. An
    exposure that names a setting is refused.

    Args:
        observatory: The observatory, whose instrument makes images.
        name: Name of the instrument.
        aperture: A circle on the pixels, or an ideal one that no pixel blurs.
        offsets: Lattice of places on the detector's axes, a ``PixelGrid`` in arcsec
            whose frame defines the lambda/D of the aperture. Its outer ring only serves
            the interpolation.
        diameters_arcsec: Diameters of the star, increasing from 0. With steps of 0.05
            lambda/D its light is right to 0.5 percent of the largest.
        cells: Cells for the light of a disk and of other planets, or None for those of
            the optics. Another planet under the aperture is read between the cells: its
            light is off by up to 24, 3 and 0.2 percent with cells of 0.8, 0.4 and 0.2
            lambda/D.
        batch_size: Places worked out at a time. More take more memory.

    Returns:
        The observatory with an ``ApertureTable`` as the optics of that instrument.
    """
    instrument = observatory.instruments[name]
    if not instrument.makes_images:
        raise ValueError(f"the instrument {name!r} holds sums already")
    table = _reduce(
        instrument,
        observatory.detectors[instrument.detector],
        aperture,
        offsets,
        as_float_leaf(diameters_arcsec),
        cells,
        batch_size,
    )
    reduced = Instrument(table, instrument.detector, instrument.rule, instrument.gain)
    return Observatory(
        observatory.telescope,
        observatory.detectors,
        {**observatory.instruments, name: reduced},
    )


def _crop(image, first, size) -> Array:
    """Cut (y, x) out of the last two axes, inside the image."""
    for axis in (-2, -1):
        start, count = first[axis], size[axis]
        image = jax.lax.dynamic_slice_in_dim(image, start, count, axis)
    return image


@eqx.filter_jit
def _reduce(instrument, detector, aperture, offsets, diameters, cells, batch_size):
    """Image every unit of light once, and sum each image under all apertures."""
    optics, grid, frame = instrument.optics, detector.cells(), offsets.frame
    nodes = jnp.asarray(instrument.rule.nodes_nm)
    rest = grid, None, instrument.pose
    cells = optics.cells(grid) if cells is None else cells
    places, points = (
        jnp.stack([jnp.ravel(axis) for axis in lattice.coordinates()], axis=-1)
        for lattice in (offsets, cells)
    )
    pose = instrument.pose
    centers = places if pose is None else places + pose.shift_arcsec

    # A circle on pixels weighs few of them, and only a window around it is kept.
    ideal, size = isinstance(aperture, IdealCircle), grid.shape
    if not ideal:
        radius = aperture.radius_lod * frame.lod_to_arcsec(
            frame.reference_wavelength_nm
        )
        coupled = detector.charge_grid.shape[0] - detector.grid.shape[0]
        width = 2 * math.ceil(radius / math.sqrt(detector.grid.pixel_area)) + 3
        width += 2 * detector.margin_px + coupled
        size = tuple(min(n, width) for n in detector.charge_grid.shape)

    def window(center):
        """Return the weights around one place, and the first pixel of the window."""
        weights = _weigh(aperture, frame, detector, center)
        middle = jnp.stack(detector.charge_grid.unit_to_pixel(*center)[::-1])
        first = jnp.round(middle - jnp.array(size) / 2).astype(jnp.int32)
        return weights._replace(image=_crop(weights.image, first, size)), first

    weights, first = jax.lax.map(window, centers, batch_size=batch_size)

    def add(light, weights, first):
        """Sum one image under one aperture: (2, Q), or (2,) without the nodes."""
        part = _crop(light, first, size)
        return jnp.tensordot(weights, part, ((1, 2), (-2, -1)))

    def add_all(look, units, words):
        """Sum the image of each unit of light under all apertures, and keep marks."""

        def step(words, unit):
            image = look(unit)
            light = image.data if ideal else detector.gather(image).data
            marks = jnp.bitwise_or.reduce(image.status.reshape(-1, *grid.shape))
            sums = jax.vmap(add, (None, 0, 0))(light, weights.image, first)
            return words | marks, sums

        return jax.lax.scan(step, words, units)

    words, star = add_all(
        lambda diameter: optics.columns(jnp.zeros(2), diameter, nodes, *rest),
        diameters,
        jnp.zeros(grid.shape, jnp.int32),
    )
    words, sky = add_all(
        lambda nm: optics.uniform(jnp.ones(1), nm[None], *rest), nodes, words
    )
    words, disk = add_all(
        lambda point: optics.columns(point, None, nodes, *rest), points, words
    )

    def add_own(inputs):
        """Sum a planet in the middle of its aperture, and combine all marks there."""
        place, center, weights, first = inputs
        image = optics.columns(place, None, nodes, *rest)
        image = eqx.tree_at(lambda i: i.status, image, image.status | words)
        charge = detector.gather(image)
        on, clipped = _on_pixels(aperture, frame, detector, center)
        status = _marks(detector, charge, on) | jnp.where(clipped, PIXEL_UNKNOWN, 0)
        return add(image.data if ideal else charge.data, weights, first), status

    source, status = jax.lax.map(
        add_own, (places, centers, weights.image, first), batch_size=batch_size
    )

    def on_lattice(sums):
        return jnp.moveaxis(sums.reshape(*offsets.shape, *sums.shape[1:]), 2, 0)

    by_node = source.ndim == 3
    # Images through a Fourier transform ring about zero far from their source, and a
    # table marks every negative sum.
    disk = on_lattice(jnp.moveaxis(disk, 0, -1).reshape(*source.shape, *cells.shape))
    disk = jnp.where(disk > -_RINGING * jnp.max(disk), jnp.maximum(disk, 0.0), disk)
    star = jnp.moveaxis(star, 0, 2)
    sky = jnp.moveaxis(sky, 0, 2) if by_node else sky[0]

    return ApertureTable(
        offsets,
        diameters,
        nodes,
        source=on_lattice(source),
        star=jnp.moveaxis(on_lattice(star), 3, 1),
        sky=on_lattice(sky),
        charge=on_lattice(weights.charge),
        read=on_lattice(weights.read),
        status=status.reshape(offsets.shape),
        aperture=aperture,
        disk=disk,
        cells=cells,
    )


def counts(
    sky, observatory, exposure, offset_arcsec, subtraction: Subtraction, **options
) -> Counts:
    """Return the sums of one exposure under an aperture around one place.

    See :func:`counts_of`, which takes the same exposure as numbers.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory, from :func:`reduce_to_apertures` or not.
        exposure: The exposure.
        offset_arcsec: As for :func:`counts_of`.
        subtraction: As for :func:`counts_of`.
        **options: ``diameter_m`` and ``band_nm``, or ``aperture`` and ``frame``, of
            :func:`counts_of`.
    """
    ready = prepare(sky, observatory, exposure)
    return counts_of(ready, offset_arcsec, subtraction, **options)


def counts_of(
    ready: PreparedExposure,
    offset_arcsec,
    subtraction: Subtraction,
    *,
    diameter_m=None,
    band_nm=None,
    aperture: Circular | None = None,
    frame=None,
) -> Counts:
    """Return the sums of a prepared exposure under an aperture around one place.

    Map it over places, and that over stars: what does not depend on the place is worked
    out once. One program serves all stars, places and telescope sizes.

    The planet of interest enters only through the flux that is given to the result.
    **Every planet of the scene is background**, one at this very place included: take
    the planet of interest out of the scene first. It is taken to hold still. The other
    planets move as in :func:`~coronagraphoto.observation.collect`.

    **A table with a detector that counts photons** is read as if the background were
    even under the aperture. For dust and local sky at 0.3 electrons per pixel and frame
    that is right to 0.5 percent. It is wrong for light that a few pixels hold: with
    starlight at the edge of a mask the time was off by 6 percent at 0.02 electrons, and
    by 60 at 0.2. Nothing marks this. Sum the image there.

    Args:
        ready: The exposure as numbers. Its instrument holds an aperture table, or makes
            images, which are then summed.
        offset_arcsec: Where the planet is, east and north of the star, shape (2,).
        subtraction: What taking away the other light leaves behind. It has no default,
            because leaving it out would promise that every planet can be seen.
        diameter_m: For a table: diameter of the telescope, or None for that of the
            table's frame. Masks and pixels keep their size in lambda/D, and the area
            grows as the square.
        band_nm: For a table: lower and upper edge of a band inside that of the
            instrument, or None for all of it. The aperture keeps its size.
        aperture: For images: the circle, which a table brings along.
        frame: For images: the ``Frame`` that defines the lambda/D of the circle.

    Returns:
        The sums. Their status is unknown outside the table, for a star that is not on
        its axis, and where the camera or the detector does not know a pixel.
    """
    if ready.pointing.roll_stop_deg is not None:
        raise ValueError("the roll changes and smears the planet out of the aperture")
    if ready.noise is not None:
        raise ValueError("the exposure has a noise of its own, which no sum follows")
    x, y = ready.pointing.detector_offsets_arcsec(*as_float_leaf(offset_arcsec), -1)
    place = jnp.stack((x, y))
    if ready.instrument.makes_images:
        if diameter_m is not None or band_nm is not None:
            raise ValueError("only a table can take another diameter or band")
        if not isinstance(aperture, Circular) or frame is None:
            raise ValueError(
                "a sum over an image needs a Circular aperture and a frame"
            )
        return _sum_image(ready, place, subtraction, aperture, frame)
    if aperture is not None or frame is not None:
        raise ValueError("the table has its own aperture and frame")
    if ready.command is not None:
        raise ValueError("an aperture table cannot apply the command of a mirror")
    diameter_m, band_nm = (
        None if value is None else as_float_leaf(value)
        for value in (diameter_m, band_nm)
    )
    return _read_table(ready, place, subtraction, diameter_m, band_nm)


def _finish(ready, subtraction, status, background, gain, read, best_gain) -> Counts:
    """Leave no value where the status is unknown, so that derivatives stay finite."""
    unknown = is_unknown(status)
    background, gain, read = (
        jnp.where(unknown, 0.0, value) for value in (background, gain, read)
    )
    time = ready.plan.live_time_s
    return Counts(background, gain, read, best_gain, time, status, subtraction)


@eqx.filter_jit
def _sum_image(ready, place, subtraction, aperture, frame) -> Counts:
    """Sum the camera's image, and the image of a planet, under a circle on pixels."""
    instrument, detector, plan = ready.instrument, ready.detector, ready.plan
    rule, pose = instrument.rule, instrument.pose
    center = place if pose is None else place + pose.shift_arcsec
    weights, clipped = _on_pixels(aperture, frame, detector, center)
    charge = collect(ready).charge
    total = charge.weigh("component", jnp.ones(len(COMPONENTS)))
    _, on_charge, on_read = detector.pull_back(weights, total.data, plan)
    nodes, grid = jnp.asarray(rule.nodes_nm), detector.cells()
    own = instrument.optics.columns(place, None, nodes, grid, ready.command, pose)
    own = detector.gather(own)

    status = _marks(detector, total, weights) | _marks(detector, own, weights)
    status = status | jnp.where(clipped, PIXEL_UNKNOWN, 0)
    read_words = jnp.where(weights != 0, detector.status(total.data, plan), 0)
    status = status | jnp.bitwise_or.reduce(read_words, axis=None)
    response = instrument.response(ready.telescope, detector)
    per_flux = response * rule.weights_nm * plan.live_time_s
    gain = jnp.tensordot(on_charge, own.data, ((1, 2), (-2, -1)))
    gain = (gain if own.axes else gain[:, None]) * per_flux
    light = jnp.einsum("ryx,cyx->rc", on_charge, charge.data)
    dark = jnp.sum(on_charge * detector.dark_charge(plan), axis=(1, 2))
    read = jnp.sum(on_read * detector.read_terms(total.data, plan), axis=(1, 2))
    parts = jnp.column_stack((light, dark))
    return _finish(ready, subtraction, status, parts, gain, read, None)


@eqx.filter_jit
def _read_table(ready, place, subtraction, diameter_m, band_nm) -> Counts:
    """Add the light of one star over the table, then read the table at one place."""
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    table, rule, plan = instrument.optics, instrument.rule, ready.plan
    frame = table.offsets_arcsec.frame
    # A larger telescope sees the sky of the table's own with all angles stretched.
    stretch = 1.0 if diameter_m is None else diameter_m / frame.diameter_m
    response = instrument.response(ready.telescope, detector)
    weights_nm = _weights_between(rule, band_nm)
    per_flux = response * weights_nm * plan.live_time_s * stretch**2

    seen = sources(scene, rule, ready.start_s, ready.stop_s)
    middle_s = (ready.start_s + ready.stop_s) / 2
    _, landings, path = _two_places(ready.pointing, seen)
    status = jnp.where(jnp.all(landings[0][0] == 0), 0, SOURCE_UNKNOWN)
    glow = background(scene, rule, middle_s) * per_flux / stretch**2

    def add(sums, light, others):
        """Sum over nodes and cells. Without their axis all nodes have one value."""
        by_node = sums.ndim == others + light.ndim
        light = light if by_node else jnp.sum(light, axis=0)
        return jnp.tensordot(sums, light, light.ndim)

    # Everything but the place of the aperture is summed before it is read.
    star, sky = add(table.star, seen.flux[0] * per_flux, 4), add(table.sky, glow, 3)
    extended = jnp.zeros((2, *table.offsets_arcsec.shape, 2))
    if len(seen.present) > 1 or scene.disk is not None:
        if table.disk is None:
            raise ValueError("the table has no cells for the light of planets and disk")
        there = jnp.concatenate([seen.present[1:]] * 2)
        points = jnp.concatenate([xy[1:] for xy in landings]) * stretch
        half = jnp.concatenate([seen.flux[1:] * per_flux] * 2).T / 2
        planets, inside = _share_among(table.cells, points, jnp.where(there, half, 0.0))
        basis = tuple(tuple(b / stretch for b in row) for row in table.cells.basis)
        wide = replace(table.cells, basis=basis).padded(1)
        dust = cell_flux(scene, rule, middle_s, wide, ready.pointing)
        dust = _at_centers(dust * per_flux[:, None, None])
        extended = [add(table.disk, light, 3) for light in (planets, dust)]
        extended = jnp.stack(extended, axis=-1)
        path = path * stretch / frame.lod_to_arcsec(rule.band.low_nm)
        far = jnp.any(seen.present & (path > LONGEST_PATH))
        status = status | jnp.where(jnp.all(inside | ~there), 0, SOURCE_LEFT_OUT)
        status = status | jnp.where(far, BLUR_LEFT_OUT, 0)
    lit = eqx.tree_at(
        lambda t: (t.star, t.sky, t.disk),
        table,
        (star, sky, extended),
        is_leaf=lambda x: x is None,
    )
    sums = lit.at(place * stretch, seen.diameter_arcsec[0] * stretch)
    lights = jnp.column_stack((sums.star, sums.disk, sums.sky))

    pixels = jnp.where(sums.charge[0] > 0, sums.charge[0], 1.0)
    pixel = _read_pixel(detector, jnp.sum(lights[0]) / pixels, plan)
    parts = jnp.column_stack((lights, sums.charge * pixel.dark_e))
    by_node = pixel.slopes[:, None] * per_flux
    source = table.source if table.source.ndim == 4 else table.source[..., None]
    passed = jnp.sum(source[0] * per_flux, axis=-1)
    passed = jnp.where(is_unknown(table.status), 0.0, passed)
    best = source.reshape(2, -1, source.shape[-1])[:, jnp.argmax(passed)]
    return _finish(
        ready,
        subtraction,
        sums.status | status | pixel.status,
        pixel.slopes[:, None] * parts,
        by_node * sums.source.reshape(2, -1),
        sums.read * pixel.terms,
        by_node * best,
    )


def _share_among(cells, points, light) -> tuple[Array, Array]:
    """Share points among the cells around them, and say which have such cells.

    A sum over the cells then equals the one read between the cells at the points.

    Args:
        cells: The cells.
        points: Positions (x, y), shape (S, 2).
        light: Light of each point, shape (Q, S).
    """
    (x, y), (ny, nx) = cells.unit_to_pixel(*points.T), cells.shape
    inside = (x >= 1) & (x <= nx - 2) & (y >= 1) & (y <= ny - 2)
    at = [jnp.where(inside, value, 0.0) for value in (y, x)]
    _, share = jax.vjp(lambda sums: map_coordinates(sums, at, 3), jnp.zeros((ny, nx)))
    return jax.vmap(lambda one: share(one)[0])(jnp.where(inside, light, 0.0)), inside


def _weights_between(rule, band_nm) -> Array:
    """Return weights at the nodes of a rule that integrate between two traced edges.

    On each piece of the rule they integrate the polynomial through its nodes.
    """
    if band_nm is None:
        return jnp.asarray(rule.weights_nm)
    if rule.pieces is None:
        raise ValueError("another band needs a rule from BandRule.from_band")
    low, high = band_nm
    outside = ~((low >= rule.band.low_nm) & (low < high) & (high <= rule.band.high_nm))
    low = eqx.error_if(low, outside, f"band_nm must increase, inside {rule.band}")
    weights, first = [], 0
    for start, stop, order in rule.pieces:
        nodes = rule.nodes_nm[first : first + order]
        first += order
        a, b = jnp.clip(low, start, stop), jnp.clip(high, start, stop)
        points, parts = np.polynomial.legendre.leggauss(order)
        at = (a + b) / 2 + (b - a) / 2 * points
        same = np.eye(order, dtype=bool)
        apart = np.where(same, 1.0, nodes[:, None] - nodes)
        factors = jnp.where(same, 1.0, (at[:, None, None] - nodes) / apart)
        weights.append((b - a) / 2 * parts @ jnp.prod(factors, axis=-1))
    return jnp.concatenate(weights)
