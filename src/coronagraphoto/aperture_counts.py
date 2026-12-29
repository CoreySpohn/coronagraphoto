"""How long a planet takes to see: one image per star and visit, one circle per planet.

:func:`collect_background` images what surrounds a planet once, with the camera, and
:func:`reduce_to_apertures` tables the planet's own light once per instrument::

    table = reduce_to_apertures(ready, Circular(0.7), lattice)
    left = Subtraction(
        star_residual=0.02, disk_residual=0.0, rolls=2, reference_share=0, basis="halo"
    )
    around = collect_background(ready)
    here = jax.vmap(lambda place: around.counts(table, place, left))(places)

Warm parts are background, as far as the observatory states them. Not in the answers:
planet light lost to the subtraction, the time of slews, dark-hole digging and
the glow of an instrument's housing or detector, which its dark current has to hold.
A "dQE" of 0.75 from a yield code already holds both cosmic rays
(``cosmic_ray_survival`` of the instrument) and a counting detector's threshold.
"""

import math
from dataclasses import replace
from typing import Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup.integration import AbstractDetector
from hwoutils.leaves import (
    as_float_leaf,
    is_concrete,
    optional,
    refuse_if,
    require_range,
)
from hwoutils.numerics import roundoff
from hwoutils.status import (
    BLUR_LEFT_OUT,
    FLOOR_LEFT_OUT,
    HIDDEN,
    NONFINITE,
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

from coronagraphoto.exposure import PreparedExposure, require_prepared
from coronagraphoto.observation import COMPONENTS, _wavefront, collect

__all__ = [
    "BACKGROUND",
    "Background",
    "Counts",
    "Subtraction",
    "collect_background",
    "reduce_to_apertures",
]

BACKGROUND = (*COMPONENTS, "dark")
"""The order of the parts of a background."""

_MOST_MOVED = 0.5  # tol: physical, path in radii that loses 1 percent of the light
_DIAMETER_ROOM = 0.05  # tol: physical, two ways to measure the diameter of one pupil
_LEAST_STARLIGHT = 1.0  # tol: physical, counts under the aperture in one exposure
_PARTS = 256  # tol: algorithm, parts of a large array whose sums stand for it
_SAME = 1e-6  # tol: algorithm, roundoff between two computations of one value


class Subtraction(eqx.Module):
    """How the light around a planet is taken away, and what that leaves behind.

    An error in the light that is taken away grows as fast as the signal, so no time
    overcomes it, and no exposure tells its size. The reference is as bright as this
    star, and one of two:

    - **Rolls of this star** (``rolls`` of 2 or more) split the visit evenly, and each
      is the reference of the others, so all of it sees the planet. At the planet's
      pixels they are taken to see the same starlight, round dust, local sky, dark
      charge and reads, and no planet: for ``n`` rolls the noise of a visit is
      ``planet + background * n / (n - 1)``, other planets counted once. A disk that is
      not round differs, which only ``disk_residual`` can stand for.
    - **A reference star** (``reference_share`` above 0) shows no disk and no planets,
      whose light is taken as removed by a model. The planet is seen in the rest.

    ``rolls=1`` and ``reference_share=0`` say that there is no reference, and only
    photon noise and reads are left. Neither has a default, since a visit without its
    reference is about half of its true length. An Earth twin behind three zodis
    of dust (HIP 32439) takes a visit of 4.0e4 s with 2 rolls, and of 4.6e4 s with a
    reference star on half of it.

    **The starlight that stays** is stated in one way or both, one standard deviation
    each, and there is no default. A share says how well the starlight of the model is
    taken away. It is no floor behind optics that let next to none of it through, such
    as an ideal mask or a dark hole without errors, and then the counts carry
    ``FLOOR_LEFT_OUT``. A contrast says how faint a planet the instrument has been shown
    to see in any time, whatever the model lets through. Two of them add as errors that
    know nothing of each other.

    Attributes:
        star_residual: What stays as a share of the mean starlight under the aperture.
            One number holds for an aperture of about one resolution element. Give it
            anew where the starlight changes for another reason than the wavefront, near
            the mask above all.
        star_contrast: What stays as a contrast: the flux of a planet at the same place
            that gives as many counts, over the flux of the star.
        disk_residual: What stays of the light of the disk, as a share of it. No
            default: 0 says that a disk is taken away without any error.
        rolls: Equal rolls of this star in the visit, 1 for none.
        reference_share: Share of the visit on a reference star, below 1.
        basis: Where the numbers come from, for a person to read.
    """

    star_residual: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )
    star_contrast: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )
    disk_residual: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    rolls: int = eqx.field(static=True, kw_only=True)
    reference_share: Array = eqx.field(converter=as_float_leaf, kw_only=True)
    basis: str = eqx.field(static=True, kw_only=True)

    def __check_init__(self):
        """Refuse two references at once, and numbers without an origin."""
        stated = self.star_residual, self.star_contrast
        if all(value is None for value in stated):
            raise TypeError(
                "say how much starlight stays: star_residual as a share of it, or "
                "star_contrast. 0 says that it is known without any error"
            )
        for name, value in zip(("star_residual", "star_contrast"), stated, strict=True):
            if value is not None:
                require_range(name, value, 0.0)
        require_range("disk_residual", self.disk_residual, 0.0)
        if not isinstance(self.rolls, int) or self.rolls < 1:
            raise ValueError("rolls must be a whole number of at least 1")
        require_range("reference_share", self.reference_share, 0.0, 1.0, open_high=True)
        if self.rolls > 1:
            require_range("reference_share with rolls", self.reference_share, 0.0, 0.0)
        if not isinstance(self.basis, str) or not self.basis.strip():
            raise ValueError("basis must say where the shares come from")


class Counts(eqx.Module):
    """The mean and the variance of one weighted sum of pixels, part by part.

    The first axis of ``background``, ``response`` and ``read`` is (mean, variance), for
    one exposure, in what the detector records: electrons, or frames that count.

    Attributes:
        background: All but the planet of interest, shape (2, 7), by ``BACKGROUND``.
        response: For one photon/s/m^2/nm from the planet at each node, shape (2, Q).
        star_as_planet: Mean of the star itself, if it stood in the place of the planet:
            what a contrast here counts from. The starlight of the model has the
            contrast ``background[0, 0] / star_as_planet``.
        read: What the reads add, shape (2,).
        reference: Variance of the sum on a reference at its own charge, reads
            included: (a roll of this star, a reference star).
        passed: The planet's light that passes here over that at the table's best place.
        live_time_s: Time in which this exposure collects light.
        status: One word of ``hwoutils.status``. If it is unknown, every answer is NaN.
        subtraction: How the light around the planet is taken away.
    """

    background: Array = eqx.field(converter=as_float_leaf)
    response: Array = eqx.field(converter=as_float_leaf)
    star_as_planet: Array = eqx.field(converter=as_float_leaf)
    read: Array = eqx.field(converter=as_float_leaf)
    reference: Array = eqx.field(converter=as_float_leaf)
    passed: Array = eqx.field(converter=as_float_leaf)
    live_time_s: Array = eqx.field(converter=as_float_leaf)
    status: Array = eqx.field(converter=as_status)
    subtraction: Subtraction

    def _rates(self, flux) -> tuple[Array, Array, Array]:
        """Return the signal, the variance and the square of the lasting error.

        Per second of the visit, per second and per second squared.
        """
        left, (mean, variance) = self.subtraction, self.background
        signal, own = self.response @ as_float_leaf(flux)
        noise = own + jnp.sum(variance) + self.read[1]
        if left.rolls > 1:
            kept, added = 1.0, self.reference[0] / (left.rolls - 1)
        else:
            share = left.reference_share
            kept = 1 - share
            # The reference is scaled up to the time on the star.
            scale = jnp.where(share > 0, kept / jnp.where(share > 0, share, 1.0), 0.0)
            added = scale * self.reference[1]
        lasting = (left.disk_residual * mean[2]) ** 2
        if left.star_residual is not None:
            lasting += (left.star_residual * mean[0]) ** 2
        if left.star_contrast is not None:
            lasting += (left.star_contrast * self.star_as_planet) ** 2
        per_s = kept / self.live_time_s
        return per_s * signal, per_s * (noise + added), per_s**2 * lasting

    def moments(self, flux, visit_s) -> tuple[Array, Array]:
        """Return the counts of a planet and the variance after the subtraction.

        Args:
            flux: Photons/s/m^2/nm from the planet at the nodes of the rule, shape (Q,).
            visit_s: Time of the whole visit that collects light, reference included.
        """
        signal, noise, lasting = self._rates(flux)
        moments = signal * visit_s, noise * visit_s + lasting * visit_s**2
        return tuple(
            jnp.where(is_unknown(self.status), jnp.nan, value) for value in moments
        )

    def snr(self, flux, visit_s) -> Array:
        """Return the signal over its standard deviation, 0 for no time."""
        signal, variance = self.moments(flux, visit_s)
        noisy = variance > 0
        ratio = signal / jnp.sqrt(jnp.where(noisy, variance, 1.0))
        return jnp.where(~noisy & (signal > 0), jnp.inf, ratio)

    def visit_time_s(self, flux, snr) -> Array:
        """Return the time of the whole visit that reaches a signal to noise ratio.

        The inverse of :meth:`snr`: time that collects light, of which the star gets
        ``1 - reference_share``. It is infinite if no time does, or only one that
        rounding hides, see :meth:`reason`. It is NaN if the sum is unknown or ``snr``
        is not above 0. Where it is infinite its slope is zero, so an optimizer starts
        from :meth:`snr` at a fixed time.
        """
        signal, noise, lasting = self._rates(flux)
        room = signal**2 - snr**2 * lasting
        # At the largest ratio of all, what is left of the two sides is their rounding.
        reached = (signal > 0) & (room > roundoff(signal**2, n_ops=16))
        time = snr**2 * noise / jnp.where(reached, room, 1.0)
        time = jnp.where(reached, time, jnp.inf)
        known = jnp.isfinite(signal + noise) & (snr > 0) & ~is_unknown(self.status)
        return jnp.where(known, time, jnp.nan)

    def reason(self, flux, snr, longest_visit_s=jnp.inf) -> Array:
        """Return why the planet is not seen in a visit, as a status word.

        A visit longer than ``longest_visit_s`` adds ``HIDDEN`` to ``status`` where
        less than half of the light of the best place passes, and else ``TOO_FAINT``.
        Where the flux or ``snr`` gives no time, it adds ``NONFINITE``.
        """
        time = self.visit_time_s(flux, snr)
        late = (time > longest_visit_s) | jnp.isinf(time)
        word = jnp.where(self.passed < 0.5, HIDDEN, TOO_FAINT)
        word = jnp.where(late, word, 0)
        none = jnp.isnan(time) & ~is_unknown(self.status)
        return self.status | jnp.where(none, NONFINITE, word)


class Background(eqx.Module):
    """What a star and a visit put around a planet, on the detector's ``charge_grid``.

    A leading axis of 2 is what a pixel adds to a weighted sum's mean and variance.

    Attributes:
        parts: The background by ``BACKGROUND``, shape (2, 7, y, x).
        slopes: One more electron in a pixel, shape (2, y, x), a tangent for counts.
        terms: What the reads add, shape (2, y, x).
        reference: Variance from a reference's charge, shape (2, y, x), as ``Counts``.
        words, light_words: Status words of the sums and of the light.
        live_time_s: Time in which the exposure collects light.
        per_flux: Electrons per photon/s/m^2/nm at each node with nothing lost, (Q,).
        star_flux: Photons/s/m^2/nm of the star at the nodes, shape (Q,).
        offset_arcsec, flux: Place east and north of the star, and photons/s/m^2/nm at
            the nodes, of the planet of interest, or None without one.
        moved_arcsec: How far that planet moves in the exposure.
        light: Electrons in the pixels by ``BACKGROUND``, shape (7, y, x).
        local_sky: Photons/s/m^2/nm/sr of the local sky at the nodes, shape (Q,).
        round_dust: Whether the dust is known to look the same at every roll.
        detector, pointing, pose, rule, plan: Those of the exposure and its instrument.
        roll_error_deg: ``Telescope.roll_error_deg``, which ``pointing`` holds.
        made_of: Optics, wavefront, pixels and pose of the image, which a table of
            the planet's light has to share. Sums stand for the large arrays in them.
        magnification: The telescope's diameter over the one that the optics are drawn
            for, or None.
    """

    parts: Array
    slopes: Array
    terms: Array
    reference: Array
    words: Array
    per_flux: Array
    live_time_s: Array
    star_flux: Array
    offset_arcsec: Array | None
    flux: Array | None
    moved_arcsec: Array
    detector: AbstractDetector
    pointing: Pointing
    pose: Pose | None
    rule: BandRule
    light: Array
    light_words: Array
    local_sky: Array
    plan: FramePlan
    made_of: Any
    magnification: Array | None
    roll_error_deg: Array
    round_dust: bool = eqx.field(static=True)

    def revisit(self, roll_deg: ArrayLike, local_sky: ArrayLike) -> "Background":
        """Return the background of the same star at another date and roll, no image.

        Only the brightness of the local sky belongs to the date, not the change of its
        color. Times agree with an image made then to 0.05 percent behind three
        coronagraphs. It is for another visit: the ``rolls`` of a :class:`Subtraction`
        lie within one, and one read stands for all of them, at this roll's pixels.

        Args:
            roll_deg: Roll at that date, as in :class:`~optixstuff.Pointing`.
            local_sky: Radiance of the local sky then at the nodes of the rule, from
                :func:`skyscapes.light.background`, shape (Q,).

        Raises:
            RuntimeError: If the dust is not known to be round and the roll is another,
                if the image holds other planets or what stands behind the target,
                which have moved since, or if a sky appears where the image had none.
                Image those anew.
        """
        roll = as_float_leaf(roll_deg) + self.roll_error_deg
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
        at = np.array([BACKGROUND.index(name) for name in ("planets", "field")])
        light = eqx.error_if(
            self.light,
            jnp.any(self.light[at] != 0),
            "the image holds other planets, or stars and galaxies behind the target, "
            "which have moved: image this date",
        )
        factor = now / jnp.where(before == 0, 1.0, before)
        light = light.at[BACKGROUND.index("local_sky")].multiply(factor)
        maps = _read_maps(self.detector, self.plan, light, self.light_words)
        return replace(
            self,
            **maps,
            pointing=eqx.tree_at(lambda x: x.roll_deg, self.pointing, roll),
            light=light,
            local_sky=as_float_leaf(local_sky),
            offset_arcsec=None,
            flux=None,
            moved_arcsec=jnp.zeros(()),
        )

    def counts(
        self,
        table: ApertureTable,
        offset_arcsec: ArrayLike,
        subtraction: Subtraction,
    ) -> Counts:
        """Return the sums under a circle around one place. Map it over places.

        Background and reference are exact sums of the image. The planet's light is read
        from the table. A counting detector takes it along the mean tangent, right to
        0.5 percent up to 0.3 electrons in a pixel and frame, and takes the planet as
        faint: at ``x`` electrons its counts are about ``x / 3`` too many.

        Args:
            table: From :func:`reduce_to_apertures` for the same optics, pixels, pose,
                drift, history and mirror command. A table of others is refused. One
                that was built by hand, without ``made_of``, is checked for its
                wavelengths and for the diameter of its frame only. A table is in the
                drawing of the optics, so one serves every ``Telescope.diameter_m``.
            offset_arcsec: Place of the planet east and north of the star on the sky,
                shape (2,).
            subtraction: No default: it would promise that every planet can be seen.

        Returns:
            The sums, unknown beyond the table, for a circle that leaves the array and
            where a pixel is unknown. The planet's counts are the tangent at the
            background. In a counting detector so full that more light lowers its
            variance, the planet adds no noise, and a bright one is promised too many
            counts, with no mark. ``BLUR_LEFT_OUT`` marks a planet of interest that
            moved by over half the circle's radius. It is taken to hold still, and over
            1 percent of its light is lost. ``FLOOR_LEFT_OUT`` marks a
            ``star_residual``, without a ``star_contrast``, of less than one electron of
            starlight in this exposure.
        """
        if not np.array_equal(table.nodes_nm, self.rule.nodes_nm):
            raise ValueError("the table holds for other wavelengths than the exposure")
        _require_diameter(self.made_of[0], table.offsets_arcsec.frame)
        size = 1.0 if self.magnification is None else self.magnification
        offset_arcsec = as_float_leaf(offset_arcsec)
        if table.made_of is not None:
            offset_arcsec = refuse_if(
                _differs(table.made_of, self.made_of),
                offset_arcsec,
                "the table was made with other optics, pixels, pose, drift, history or "
                "command than this background: make it with reduce_to_apertures from "
                "an exposure with the same instrument and settings, and with a history "
                "from the same one",
            )
        x, y = self.pointing.detector_offsets_arcsec(*offset_arcsec, -1)
        place = size * jnp.stack((x, y))
        throughput, status = table.at(place)
        throughput = throughput.reshape(2, -1)
        ideal = isinstance(table.aperture, IdealCircle)
        frame = table.offsets_arcsec.frame
        center = place if self.pose is None else place + self.pose.shift_arcsec
        at, on, leaked = _weigh_pixels(table.aperture, frame, self.detector, center)
        on_read, on_charge = (
            jnp.stack((w, w if ideal else w**2)) for w in (on, leaked)
        )
        background = jnp.einsum("ryx,rcyx->rc", on_charge, _cut(self.parts, at))
        read = jnp.einsum("ryx,ryx->r", on_read, _cut(self.terms, at))
        reference = jnp.einsum("yx,ryx->r", on_charge[1], _cut(self.reference, at))
        slopes = jnp.einsum("ryx,ryx->r", on_charge, _cut(self.slopes, at))
        whole = jnp.sum(on_charge, axis=(1, 2))
        slopes = slopes / jnp.where(whole > 0, whole, 1.0)
        response = throughput * (jnp.maximum(slopes, 0)[:, None] * self.per_flux)
        best = jnp.sum(table.peak_throughput * self.per_flux)
        passed = jnp.sum(throughput[0] * self.per_flux)
        passed = passed / jnp.where(best > 0, best, 1.0)

        status = status | _marks_under(self.words, at, on)
        radius = table.aperture.radius_lod
        radius = radius * frame.lod_to_arcsec(frame.reference_wavelength_nm)
        moved = size * self.moved_arcsec
        status |= jnp.where(moved > _MOST_MOVED * radius, BLUR_LEFT_OUT, 0)
        status |= _floor_status(subtraction, background[0, 0])
        # No value where the status is unknown, so that derivatives stay finite.
        known = ~is_unknown(status)
        star = response[0] @ self.star_flux
        values = (background, response, star, read, reference + read[1])
        values = (jnp.where(known, value, 0.0) for value in values)
        return Counts(*values, passed, self.live_time_s, status, subtraction)


def collect_background(
    ready: PreparedExposure,
    planet: int | None = None,
    wavefront: Wavefront | None = None,
    *,
    time_bins: int = 1,
) -> Background:
    """Image all that is around a planet in one exposure, one image for all places.

    For a planet of the scene::

        around = collect_background(ready, 0)
        here = around.counts(table, around.offset_arcsec, subtraction)
        time_s = here.visit_time_s(around.flux, snr=7.0)

    **With no planet named,** all planets of the scene are background, so the chance to
    see a trial orbit depends on the true planets. A survey can set ``scene.valid``
    to False.

    Args:
        ready: The exposure as numbers, from :func:`~coronagraphoto.exposure.prepare`.
        planet: Index of the planet of interest, left out of the background, or None.
        wavefront: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As for :func:`~coronagraphoto.observation.collect`.
    """
    require_prepared(ready)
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
    moved = jnp.zeros(())
    window_s, observer = (ready.start_s, ready.stop_s), ready.telescope.observer
    seen = sources(scene, ready.passband, *window_s, observer)
    if planet is not None:
        offset, flux = seen.offset_arcsec[1 + planet], seen.flux[1 + planet]
        moved = jnp.hypot(*jnp.diff(seen.ends_arcsec[1 + planet], axis=0)[0])
        rest = scene.valid.at[planet].set(False)
        ready = replace(ready, scene=eqx.tree_at(lambda s: s.valid, scene, rest))
    collected = collect(ready, wavefront, time_bins=time_bins)
    charge, words = collected.charge, collected.total().status
    light = jnp.concatenate((charge.data, detector.dark_charge(plan)[None]))
    response = instrument.response(ready.telescope, detector)
    middle = (ready.start_s + ready.stop_s) / 2
    return Background(
        **_read_maps(detector, plan, light, words),
        per_flux=response * rule.weights_nm * plan.live_time_s,
        live_time_s=plan.live_time_s,
        star_flux=seen.flux[0],
        offset_arcsec=offset,
        flux=flux,
        moved_arcsec=moved,
        detector=detector,
        pointing=ready.pointing,
        pose=instrument.pose,
        rule=rule,
        light=light,
        light_words=words,
        local_sky=background(scene, ready.passband, middle),
        plan=plan,
        made_of=_made_of(ready, wavefront),
        magnification=ready.magnification,
        roll_error_deg=ready.telescope.roll_error_deg,
        round_dust=scene.disk is None or isinstance(scene.disk, AYOExozodi),
    )


@eqx.filter_jit
def _read_maps(detector, plan, light, words):
    """Make the maps of a background from the electrons of its parts."""

    def tangent(photo):
        """Return the slopes, the terms and the status of one charge in each pixel."""
        own = detector.status(photo, plan)
        # An aperture of one everywhere gives what each pixel adds to any sum.
        ones = jnp.where(is_unknown(own), 0.0, 1.0)
        _, slopes, _ = detector.pull_back(ones, photo, plan)
        whole = detector.charge_weights(_on_charge_grid(detector, ones, 0.0), (0, 0))
        held = jnp.where(whole > 0, whole, 1.0)
        slopes = jnp.where(whole > 0, slopes / jnp.stack((held, held**2)), 0.0)
        terms = _on_charge_grid(detector, detector.read_terms(photo, plan), 0.0)
        return slopes, terms, own

    star, planets, disk, sky, thermal, field, dark = light
    planets = planets + field  # a reference shows neither at the same place
    even = sky + thermal
    slopes, terms, own = tangent(star + planets + disk + even)
    # A roll of this star shows its dust, and a reference star does not.
    others = [(x, *tangent(x)) for x in (star + disk + even, star + even)]
    reference = [s[1] * (x + dark) + t[1] - terms[1] for x, s, t, _ in others]
    return dict(
        parts=slopes[:, None] * light,
        slopes=slopes,
        terms=terms,
        reference=jnp.stack(reference),
        words=words | _on_charge_grid(detector, own, PIXEL_UNKNOWN),
    )


@eqx.filter_jit
def reduce_to_apertures(
    ready: PreparedExposure,
    aperture: Circular | IdealCircle,
    offsets: PixelGrid,
    wavefront: Wavefront | None = None,
    *,
    batch_size: int = 16,
) -> ApertureTable:
    """Work out what an aperture collects from a planet, at a lattice of places.

    The table holds this exposure's optics settings, drift, history of the telescope,
    mirror command, pose and pixels.

    Args:
        ready: An exposure as numbers, for its hardware.
        aperture: A circle on the pixels, or an ideal one that no pixel blurs.
        offsets: Lattice of places on the detector's axes, in arcsec, whose frame
            defines lambda/D. Its outer ring only serves the interpolation, its best
            place defines what is hidden, and
            :meth:`~optixstuff.aperture_table.ApertureTable.at` says how fine it is.
            The diameter of its frame has to be that of the optics, or smaller for an
            inscribed one. Places and frame are in the drawing of the optics, so
            ``Telescope.diameter_m`` does not enter.
        wavefront: As for :func:`~coronagraphoto.observation.collect`.
        batch_size: Places worked out at a time. More take more memory.
    """
    require_prepared(ready)
    if ready.instrument.camera is not None:
        raise ValueError("a circle on the frame of a spectrograph is no aperture")
    instrument, detector, frame = ready.instrument, ready.detector, offsets.frame
    optics = ready.optics
    _require_diameter(optics, frame)
    nodes_nm, grid = instrument.rule.nodes_nm, detector.cells()
    added = _wavefront(ready, wavefront)
    rest = jnp.asarray(nodes_nm), grid, added, instrument.pose
    ideal = isinstance(aperture, IdealCircle)
    shift = 0.0 if instrument.pose is None else instrument.pose.shift_arcsec

    def at_place(place):
        image = optics.columns(place, None, *rest)
        charge = detector.gather(image)
        at, on, leaked = _weigh_pixels(aperture, frame, detector, place + shift)
        if ideal:
            weights = aperture.weights_on(frame, grid, place + shift)
            weights, light = jnp.stack((weights, weights)), image.data
        else:
            weights, light = jnp.stack((leaked, leaked**2)), _cut(charge.data, at)
        throughput = jnp.tensordot(weights, light, ((1, 2), (-2, -1)))
        return throughput, _marks_under(charge.status, at, on)

    places = jnp.stack([jnp.ravel(axis) for axis in offsets.coordinates()], axis=-1)
    throughput, status = jax.lax.map(at_place, places, batch_size=batch_size)
    throughput = throughput.reshape(*offsets.shape, *throughput.shape[1:])
    throughput, status = jnp.moveaxis(throughput, 2, 0), status.reshape(offsets.shape)
    made_of = _made_of(ready, wavefront)
    return ApertureTable(offsets, nodes_nm, throughput, status, aperture, made_of)


def _floor_status(subtraction, starlight) -> Array:
    """Mark a share of starlight that is no floor, because there is none to share."""
    share, contrast = subtraction.star_residual, subtraction.star_contrast
    if share is None:
        return jnp.int32(0)
    none = (share > 0) & (starlight < _LEAST_STARLIGHT)
    if contrast is not None:
        none = none & (contrast == 0)
    return jnp.where(none, FLOOR_LEFT_OUT, 0).astype(jnp.int32)


def _sum_parts(x):
    """Return a small array as it is, and for a large one the sums of its parts.

    They serve to tell two optics apart, so that the background of each star of a survey
    does not keep all images of a delivery. The weights of the sums tell an array from
    its mirror image. Values of both signs are added apart: nothing cancels, and two
    arrays that agree to some share have sums that do.
    """
    if not eqx.is_array(x) or x.size <= 16 * _PARTS:
        return x
    if jnp.iscomplexobj(x):
        x = jnp.stack((x.real, x.imag))
    # Steps of the golden ratio spread the weights evenly over 1 to 2.
    turn = jnp.arange(x.size, dtype=jnp.uint32) * jnp.uint32(2654435769)
    x = x.ravel() * (1 + turn / 2.0**32)
    parts = jnp.pad(x, (0, -x.size % _PARTS)).reshape(_PARTS, -1)
    return jnp.stack([jnp.sum(jnp.maximum(s * parts, 0), axis=1) for s in (1, -1)])


def _made_of(ready, wavefront) -> tuple:
    """Return all that the light of a source at a place depends on.

    A wavefront stands as its mean and its covariance: a scatter has many roots. Large
    arrays stand as :func:`_sum_parts`.
    """
    detector, instrument = ready.detector, ready.instrument
    optics = ready.optics
    added = optics.point_wavefront(_wavefront(ready, wavefront))
    if added is not None and added.names:
        spread = added.spread_nm
        covariance = None if spread is None else spread @ spread.T
        added = added.names, added.mean_nm, covariance
    else:
        added = None
    # The table includes the flat and diffusion from gather and the full
    # coupling kernel, even when two kernels have the same central tap.
    hardware = detector.hardware
    pixels = (
        detector.charge_grid,
        detector.cells(),
        jnp.asarray(detector.origin_yx, jnp.int32),
        jnp.asarray(hardware.shape, jnp.int32),
        hardware.flat,
        hardware.response,
        None
        if hardware.pixel_pitch_um is None
        else as_float_leaf(hardware.pixel_pitch_um),
        hardware.ipc,
    )
    made_of = optics, added, pixels, instrument.pose
    return jax.tree.map(_sum_parts, made_of)


def _differs(one, other):
    """Say whether two trees differ: a bool, or an array inside a program."""
    a, first = jax.tree.flatten(one)
    b, second = jax.tree.flatten(other)
    if first != second or any(
        jnp.shape(x) != jnp.shape(y) for x, y in zip(a, b, strict=True)
    ):
        return True
    differs = False
    for x, y in zip(a, b, strict=True):
        if x is not y:
            close = jnp.isclose(x, y, rtol=_SAME, atol=0, equal_nan=True)
            differs = differs | ~jnp.all(close)
    return differs


def _require_diameter(optics, frame) -> None:
    """Refuse a lattice whose lambda/D is not that of the optics."""
    nm = frame.reference_wavelength_nm
    own = optics.lod_arcsec(nm)
    if own is None:
        return
    ratio = float(frame.lod_to_arcsec(nm)) / own
    larger = ratio > 1 + _DIAMETER_ROOM and frame.diameter_convention != "inscribed"
    if larger or ratio < 1 - _DIAMETER_ROOM:
        raise ValueError(
            f"the frame of the lattice has a lambda/D of {ratio:.3g} times that of "
            "the optics: give it the diameter of this telescope"
        )


def _weigh_pixels(aperture, frame, detector, center_arcsec):
    """Weigh the few charge pixels around a place by their share in a circle.

    Returns their rows and columns, their weights at the read, and on the charge.
    """
    grid, nm = detector.charge_grid, frame.reference_wavelength_nm
    radius = aperture.radius_lod * frame.lod_to_arcsec(nm) / math.sqrt(grid.pixel_area)
    # The margin of the detector holds all that leaks into the circle.
    half = math.floor(radius + 1) + detector.margin_px
    middle = jnp.stack(grid.unit_to_pixel(*center_arcsec))
    middle = jnp.where(jnp.isfinite(middle), middle, 0.0)
    first = jnp.round(middle).astype(jnp.int32) - half
    patch = replace(grid, shape=(2 * half + 1,) * 2, frame=frame)
    circle = Circular(aperture.radius_lod)
    on = circle.weights_on(patch, middle - first, wavelength_nm=nm).weights
    column, row = first[:, None] + jnp.arange(2 * half + 1)
    leaked = detector.charge_weights(on, (first[1], first[0]))
    return (row[:, None], column), on, leaked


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
