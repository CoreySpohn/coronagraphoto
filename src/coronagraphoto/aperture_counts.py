"""How long a planet takes to see: one image per star and visit, one circle per planet.

A survey asks this for 100,000 places around every star. What is around a planet belongs
to the star and the visit, so :func:`collect_background` images it once, with the camera
itself. The light of the planet belongs to its place, so :func:`reduce_to_apertures`
works it out once for each instrument, at a lattice of places. A planet then costs a
circle on a few pixels and a read of that table::

    table = reduce_to_apertures(ready, Circular(0.7), lattice)
    left = Subtraction(star=0.02, basis="change of the halo in a day, campaign 3")
    around = collect_background(ready)
    here = jax.vmap(lambda place: around.counts(table, place, left))(places)

One image also serves the other dates and rolls of that star, see
:meth:`Background.revisit`::

    later = around.revisit(roll_deg, background(scene, rule, time_s))

:func:`counts` does all of it for one planet of an exposure that is given by its names.
"""

import math
from collections.abc import Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup.integration import AbstractDetector
from hwoutils.leaves import as_float_leaf, is_concrete, require_range
from hwoutils.status import (
    HIDDEN,
    PIXEL_UNKNOWN,
    TOO_FAINT,
    as_status,
    is_unknown,
)
from jax import Array
from jax.typing import ArrayLike
from optixstuff import FramePlan, Pointing
from optixstuff.aperture_table import ApertureTable, IdealCircle
from optixstuff.apertures import Circular
from optixstuff.grids import PixelGrid
from optixstuff.light import BandRule, Pose, Wavefront
from skyscapes.disk import AYOExozodi
from skyscapes.light import background, sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, PreparedExposure, prepare
from coronagraphoto.observation import COMPONENTS, collect
from coronagraphoto.observatory import Observatory

__all__ = [
    "BACKGROUND",
    "Background",
    "Counts",
    "Subtraction",
    "collect_background",
    "counts",
    "reduce_to_apertures",
]

BACKGROUND = (*COMPONENTS, "dark")
"""The order of the parts of a background."""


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
            shows too. With 0 it is another star without dust, and the photon noise of
            the exozodi counts once. With 1 it is this star at another roll, and that
            noise counts again, as AYO and pyEDITH take it. **No other choice here moves
            a yield as much:** with half of the visit on the reference, an Earth twin
            behind three zodis of dust (HIP 32439) takes 2.3e4 s with 0 and 4.0e4 s with
            1.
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
        best_gain: ``gain`` at the place in the table where most light passes.
        live_time_s: Time in which this exposure collects light.
        status: One word of ``hwoutils.status``. If it is unknown, every answer is NaN,
            and NaN means nothing else.
        subtraction: The assumptions about the light that is taken away.
    """

    background: Array = eqx.field(converter=as_float_leaf)
    gain: Array = eqx.field(converter=as_float_leaf)
    read: Array = eqx.field(converter=as_float_leaf)
    best_gain: Array = eqx.field(converter=as_float_leaf)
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
            ``status``, with one of two marks in it if the time is known and longer than
            ``longest_s``: ``HIDDEN`` if the planet would be seen in time with the light
            that passes at the best place of the table, and else ``TOO_FAINT``. A place
            beyond the table has ``SOURCE_UNKNOWN``.
        """
        time = self.exposure_time_s(flux, snr)
        late = (time > longest_s) | jnp.isinf(time)
        best = self._time_s(self.best_gain, flux, snr)
        seen = (best <= longest_s) & jnp.isfinite(best)
        return self.status | jnp.where(late, jnp.where(seen, HIDDEN, TOO_FAINT), 0)


class Background(eqx.Module):
    """What a star and a visit put around a planet, pixel by pixel.

    The maps are on the detector's ``charge_grid``. The first axis is what a pixel adds
    to the mean of a weighted sum, per weight, and to its variance, per squared weight.

    Attributes:
        parts: The background in the order of ``BACKGROUND``, shape (2, 5, y, x).
        slopes: One more electron in a pixel, shape (2, y, x). For a detector that
            counts photons it is a tangent at the background.
        terms: What the reads add, shape (2, y, x).
        words: Status words. A pixel that is not recorded is unknown.
        per_flux: Electrons for one photon/s/m^2/nm at each node, if the optics pass all
            of the light, shape (Q,).
        live_time_s: Time in which the exposure collects light.
        offset_arcsec: Where the planet of interest is, east and north of the star, or
            None if it is not one of the scene or after :meth:`revisit`.
        flux: Its photons/s/m^2/nm at the nodes, shape (Q,), or None.
        light: Electrons in the pixels, by ``BACKGROUND``, shape (5, y, x).
        light_words: Status words of that light.
        local_sky: Photons/s/m^2/nm/sr of the local sky at the nodes, shape (Q,).
        round_dust: Whether the dust is known to look the same at every roll.
        plan: The frames of the exposure.
        detector: The detector, for its pixels and how they leak into each other.
        pointing: Roll, and where the star lands.
        pose: Where the detector sits behind the optics, or None.
        rule: The wavelengths.
    """

    parts: Array
    slopes: Array
    terms: Array
    words: Array
    per_flux: Array
    live_time_s: Array
    offset_arcsec: Array | None
    flux: Array | None
    detector: AbstractDetector
    pointing: Pointing
    pose: Pose | None
    rule: BandRule
    light: Array
    light_words: Array
    local_sky: Array
    plan: FramePlan
    round_dust: bool = eqx.field(static=True)

    def revisit(self, roll_deg: ArrayLike, local_sky: ArrayLike) -> "Background":
        """Return the background of the same star at another date and roll.

        It costs no image. Starlight, dark charge and reads stay with the telescope, so
        a planet reads them at the pixels where the roll puts it. Dust that is round
        about the star, and the even local sky, look the same at every roll, behind any
        optics. Only the brightness of the local sky belongs to the date. Against an
        image made at that roll and date, times to see a planet agree to 0.05 percent
        behind three coronagraphs. What is left is the color of the local sky, which
        changes a little with the date and is not followed.

        It is taken as given that the star, the wavefront, the frames and the place of
        the star on the mask are those of the image. Map it over dates::

            later = around.revisit(roll_deg, background(scene, rule, time_s))
            here = later.counts(table, place, subtraction)

        Args:
            roll_deg: Roll at that date, as in :class:`~optixstuff.Pointing`.
            local_sky: Radiance of the local sky then at the nodes of the rule, from
                :func:`skyscapes.light.background`, shape (Q,). The scene that was
                imaged has to have a local sky for one to change.

        Returns:
            The background then. It knows no planet of interest: give its place to
            :meth:`counts` and its flux to the answers, both of that date.

        Raises:
            RuntimeError: If the dust is not known to be round and the roll is another,
                if the image holds other planets, which have moved since, or if a sky
                appears where the image had none. Image those anew.
        """
        roll = as_float_leaf(roll_deg)
        if not self.round_dust:
            roll = eqx.error_if(
                roll,
                roll != self.pointing.roll_deg,
                "the dust is not known to be round: image this roll",
            )
        # The electrons of the sky if the optics passed all of it, then and now.
        before, now = (
            jnp.sum(self.per_flux * value) for value in (self.local_sky, local_sky)
        )
        now = eqx.error_if(
            now, (before == 0) & (now != 0), "the image has no local sky to scale"
        )
        factor = now / jnp.where(before == 0, 1.0, before)
        light = eqx.error_if(
            self.light,
            jnp.any(self.light[BACKGROUND.index("planets")] != 0),
            "the image holds other planets, which have moved: image this date",
        )
        light = light.at[BACKGROUND.index("local_sky")].multiply(factor)
        parts, slopes, terms, words = _read_maps(
            self.detector, self.plan, light, self.light_words
        )
        return replace(
            self,
            parts=parts,
            slopes=slopes,
            terms=terms,
            words=words,
            pointing=eqx.tree_at(lambda x: x.roll_deg, self.pointing, roll),
            light=light,
            local_sky=as_float_leaf(local_sky),
            offset_arcsec=None,
            flux=None,
        )

    def counts(
        self,
        table: ApertureTable,
        offset_arcsec: ArrayLike,
        subtraction: Subtraction,
    ) -> Counts:
        """Return the sums under a circle around one place. Map it over places.

        The background is the exact sum of its image. The light of the planet is read
        from the table. A detector that counts photons takes it along the mean tangent
        of the pixels under the circle. At the edge of two masks that was right to 0.5
        percent up to 0.3 electrons in the fullest pixel and frame, and to 3 percent up
        to 3 electrons. The light of the planet itself is taken as faint: with ``x``
        electrons in a pixel and frame its counts are about ``x / 3`` too many.

        Args:
            table: The light of a planet, from :func:`reduce_to_apertures` for the same
                optics, pixels and mirror command. **Nothing notices a table of
                others,** apart from its wavelengths.
            offset_arcsec: Where the planet is, east and north of the star, shape (2,).
                It holds still.
            subtraction: What taking away the background leaves behind. It has no
                default: leaving it out would promise that every planet can be seen.

        Returns:
            The sums. They are unknown beyond the table, for a circle that leaves the
            array, and where the camera or the detector does not know a pixel.
        """
        if not np.array_equal(table.nodes_nm, self.rule.nodes_nm):
            raise ValueError("the table holds for other wavelengths than the exposure")
        x, y = self.pointing.detector_offsets_arcsec(*as_float_leaf(offset_arcsec), -1)
        place = jnp.stack((x, y))
        source, status = table.at(place)
        ideal = isinstance(table.aperture, IdealCircle)
        frame = table.offsets_arcsec.frame
        center = place if self.pose is None else place + self.pose.shift_arcsec
        at, on, leaked = _weigh_pixels(table.aperture, frame, self.detector, center)
        on_read, on_charge = (
            jnp.stack((w, w if ideal else w**2)) for w in (on, leaked)
        )
        background = jnp.einsum("ryx,rcyx->rc", on_charge, _cut(self.parts, at))
        read = jnp.einsum("ryx,ryx->r", on_read, _cut(self.terms, at))
        slopes = jnp.einsum("ryx,ryx->r", on_charge, _cut(self.slopes, at))
        per_flux = (slopes / jnp.sum(on_charge, axis=(1, 2)))[:, None] * self.per_flux

        light = table.source.reshape(2, table.status.size, -1)
        passed = jnp.sum(light[0] * self.per_flux, axis=-1)
        passed = jnp.where(is_unknown(jnp.ravel(table.status)), 0.0, passed)
        best = light[:, jnp.argmax(passed)] * per_flux
        gain = source.reshape(2, -1) * per_flux

        status = status | _marks_under(self.words, at, on)
        # No value where the status is unknown, so that derivatives stay finite.
        known = ~is_unknown(status)
        background, gain, read = (
            jnp.where(known, value, 0.0) for value in (background, gain, read)
        )
        return Counts(
            background, gain, read, best, self.live_time_s, status, subtraction
        )


def collect_background(
    ready: PreparedExposure,
    planet: int | None = None,
    wavefront: Wavefront | None = None,
    *,
    time_bins: int = 1,
) -> Background:
    """Image all that is around a planet in one exposure.

    It costs one image of the camera, whatever the number of places that are read from
    it. Every light is that of :func:`~coronagraphoto.observation.collect`, and the
    detector makes its mean and its variance of all of it.

    Args:
        ready: The exposure as numbers, from :func:`~coronagraphoto.exposure.prepare`.
        planet: Index of the planet of interest among those of the scene. It is left
            out. None for a planet that is not in the scene, and then all of them are
            background.
        wavefront: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As for :func:`~coronagraphoto.observation.collect`.
    """
    if ready.pointing.roll_stop_deg is not None:
        raise ValueError("the roll changes and smears the planet out of the aperture")
    if ready.noise is not None:
        raise ValueError("the exposure has a noise of its own, which no sum follows")
    if ready.instrument.camera is not None:
        raise ValueError("a circle on the frame of a spectrograph is no aperture")
    if planet is not None:
        count = ready.scene.n_planets
        if is_concrete(planet) and not 0 <= planet < count:
            raise ValueError(f"the scene has no planet {planet}, only {count} planets")
        planet = jnp.asarray(planet)
    return _collect_background(ready, planet, wavefront, time_bins)


@eqx.filter_jit
def _collect_background(ready, planet, wavefront, time_bins) -> Background:
    scene, instrument, detector = ready.scene, ready.instrument, ready.detector
    rule, plan = instrument.rule, ready.plan
    offset = flux = None
    if planet is not None:
        seen = sources(scene, rule, ready.start_s, ready.stop_s)
        offset, flux = seen.offset_arcsec[1 + planet], seen.flux[1 + planet]
        rest = scene.valid.at[planet].set(False)
        ready = replace(ready, scene=eqx.tree_at(lambda s: s.valid, scene, rest))
    charge = collect(ready, wavefront, time_bins=time_bins).charge
    total = charge.weigh("component", jnp.ones(len(COMPONENTS)))
    light = jnp.concatenate((charge.data, detector.dark_charge(plan)[None]))
    parts, slopes, terms, words = _read_maps(detector, plan, light, total.status)
    response = instrument.response(ready.telescope, detector)
    middle = (ready.start_s + ready.stop_s) / 2
    return Background(
        parts,
        slopes,
        terms,
        words,
        response * rule.weights_nm * plan.live_time_s,
        plan.live_time_s,
        offset,
        flux,
        detector,
        ready.pointing,
        instrument.pose,
        rule,
        light,
        total.status,
        background(scene, rule, middle),
        plan,
        scene.disk is None or isinstance(scene.disk, AYOExozodi),
    )


@eqx.filter_jit
def _read_maps(detector, plan, light, words):
    """Make the maps of a background from the electrons of its parts."""
    total = jnp.sum(light[: len(COMPONENTS)], axis=0)
    own = detector.status(total, plan)
    # An aperture of one everywhere gives what each pixel adds to any sum.
    ones = jnp.where(is_unknown(own), 0.0, 1.0)
    _, slopes, _ = detector.pull_back(ones, total, plan)
    whole = _leak_back(detector, _on_charge_grid(detector, ones, 0.0))
    held = jnp.where(whole > 0, whole, 1.0)
    slopes = jnp.where(whole > 0, slopes / jnp.stack((held, held**2)), 0.0)
    return (
        slopes[:, None] * light,
        slopes,
        _on_charge_grid(detector, detector.read_terms(total, plan), 0.0),
        words | _on_charge_grid(detector, own, PIXEL_UNKNOWN),
    )


def counts(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    planet: int,
    table: ApertureTable,
    subtraction: Subtraction,
    **options,
) -> tuple[Counts, Array]:
    """Return the sums under an aperture around a planet of the scene, and its flux.

    ::

        here, flux = counts(sky, observatory, exposure, 0, table, subtraction)
        time_s = here.exposure_time_s(flux, snr=7.0)

    For other places, and for many of them, see :func:`collect_background`.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure.
        planet: Index of the planet of interest. It is no background to itself.
        table: As for :meth:`Background.counts`.
        subtraction: As for :meth:`Background.counts`.
        **options: ``wavefront`` and ``time_bins`` of :func:`collect_background`.

    Returns:
        The sums, and the photons/s/m^2/nm of the planet at the nodes of the rule.
    """
    ready = prepare(sky, observatory, exposure)
    around = collect_background(ready, planet, **options)
    return around.counts(table, around.offset_arcsec, subtraction), around.flux


def reduce_to_apertures(
    ready: PreparedExposure,
    aperture: Circular | IdealCircle,
    offsets: PixelGrid,
    *,
    batch_size: int = 16,
) -> ApertureTable:
    """Work out what an aperture collects from a planet, at a lattice of places.

    It images one planet at each place, and nothing of the scene. The table holds the
    optics with the settings and the mirror command of this exposure, and the pixels
    with their flat, diffusion and coupling. All else is read from the exposure that is
    counted.

    **The lattice** has to resolve a pixel. With 8 steps per pixel the light is right to
    0.05 percent in three coronagraphs. The errors of other steps are in
    :meth:`~optixstuff.aperture_table.ApertureTable.at`. An ``IdealCircle`` has no
    pixels, and 2 steps per lambda/D do.

    Args:
        ready: An exposure as numbers, for its hardware.
        aperture: A circle on the pixels, or an ideal one that no pixel blurs.
        offsets: Lattice of places on the detector's axes, in arcsec, whose frame
            defines the lambda/D of the aperture. Its outer ring only serves the
            interpolation.
        batch_size: Places worked out at a time. More take more memory.
    """
    if ready.instrument.camera is not None:
        raise ValueError("a circle on the frame of a spectrograph is no aperture")
    return _reduce(ready, aperture, offsets, batch_size)


@eqx.filter_jit
def _reduce(ready, aperture, offsets, batch_size) -> ApertureTable:
    instrument, detector, frame = ready.instrument, ready.detector, offsets.frame
    nodes_nm, grid = instrument.rule.nodes_nm, detector.cells()
    rest = jnp.asarray(nodes_nm), grid, ready.command, instrument.pose
    ideal = isinstance(aperture, IdealCircle)
    shift = 0.0 if instrument.pose is None else instrument.pose.shift_arcsec

    def at_place(place):
        image = instrument.optics.columns(place, None, *rest)
        charge = detector.gather(image)
        at, on, leaked = _weigh_pixels(aperture, frame, detector, place + shift)
        if ideal:
            weights = _weigh_density(aperture, frame, grid, place + shift)
            weights, light = jnp.stack((weights, weights)), image.data
        else:
            weights, light = jnp.stack((leaked, leaked**2)), _cut(charge.data, at)
        source = jnp.tensordot(weights, light, ((1, 2), (-2, -1)))
        return source, _marks_under(charge.status, at, on)

    places = jnp.stack([jnp.ravel(axis) for axis in offsets.coordinates()], axis=-1)
    source, status = jax.lax.map(at_place, places, batch_size=batch_size)
    source = source.reshape(*offsets.shape, *source.shape[1:])
    source, status = jnp.moveaxis(source, 2, 0), status.reshape(offsets.shape)
    return ApertureTable(offsets, nodes_nm, source, status, aperture)


def _weigh_pixels(aperture, frame, detector, center_arcsec):
    """Weigh the few charge pixels around a place by their share in a circle.

    Returns:
        The rows and columns of the pixels, their weights at the read, and their weights
        on the charge, a part of which their neighbors record.
    """
    grid, nm = detector.charge_grid, frame.reference_wavelength_nm
    ipc = detector.hardware.ipc
    reach = 0 if ipc is None else max(ipc.neighbours.shape) // 2
    radius = aperture.radius_lod * frame.lod_to_arcsec(nm) / math.sqrt(grid.pixel_area)
    half = math.floor(radius + 1) + reach
    middle = jnp.stack(grid.unit_to_pixel(*center_arcsec))
    middle = jnp.where(jnp.isfinite(middle), middle, 0.0)
    first = jnp.round(middle).astype(jnp.int32) - half
    patch = replace(grid, shape=(2 * half + 1,) * 2, frame=frame)
    circle = Circular(aperture.radius_lod)
    on = circle.weights_on(patch, middle - first, wavelength_nm=nm).weights
    column, row = first[:, None] + jnp.arange(2 * half + 1)
    return (row[:, None], column), on, _leak_back(detector, on)


def _weigh_density(aperture, frame, grid, center_arcsec) -> Array:
    """Weigh the samples of a density so that they give its integral over a circle.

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
    columns, rows = grid.unit_to_pixel(x, y)
    across = jnp.sinc(columns[..., None] - jnp.arange(grid.shape[1]))
    up = jnp.sinc(rows[..., None] - jnp.arange(grid.shape[0]))
    weights = jnp.einsum("r,ray,rax->yx", part, up, across)
    return weights * np.pi * radius**2 / (4 * order)


def _leak_back(detector, weights) -> Array:
    """Turn weights on recorded pixels into weights on the charge that feeds them."""
    ipc = detector.hardware.ipc
    if ipc is None:
        return weights
    return jax.linear_transpose(ipc.couple, weights)(weights)[0]


def _cut(maps, at, fill=0) -> Array:
    """Read pixels out of the last two axes, with one value beyond the edges."""
    # A negative index would count from the other end.
    row, column = (jnp.where(i < 0, maps.shape[-1] + maps.shape[-2], i) for i in at)
    return maps.at[..., row, column].get(mode="fill", fill_value=fill)


def _marks_under(words, at, on) -> Array:
    """Combine the status words of the pixels with a weight. Outside is unknown."""
    words = jnp.where(on != 0, _cut(words, at, PIXEL_UNKNOWN), 0)
    return jnp.bitwise_or.reduce(words, axis=None)


def _on_charge_grid(detector, value, fill) -> Array:
    """Put a map of the recorded pixels on the charge grid, with a rim around it."""
    rim = (detector.charge_grid.shape[0] - detector.grid.shape[0]) // 2
    sides = [(0, 0)] * (value.ndim - 2) + [(rim, rim)] * 2
    return jnp.pad(value, sides, constant_values=fill)
