"""What some exposures say about their leftover starlight, and the pattern it makes.

Everything that combines exposures is here: which of them count, how bright the pattern
is in each, what it follows and how far that may go.
"""

import math
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, refuse_if
from hwoutils.numerics import roundoff, safe_hypot, safe_sqrt
from hwoutils.transforms import correlate_separable
from jax import Array
from priorities import AbstractGrain, GridNoise, PatternPart, Patterns, pixel_root
from skyscapes.light import sources

from coronagraphoto._leftover_optics import color_of, picture_of
from coronagraphoto.leftover import PICTURE, Leftover

_REACH = 4  # tol: algorithm, half width of the smoothing in standard deviations
_PER_LOD = 7.0  # tol: physical, most that light changes in one lambda/D, over itself
_ONE_COLOR = 1e-6  # tol: algorithm, two curves of light that differ by rounding alone


class LeftoverLight(eqx.Module):
    """What a law takes a leftover from, for the exposures of one group of pixels.

    Attributes:
        leftover: The leftover, as it stands in the law.
        starlight: Modeled electrons of the star before pixels are coupled,
            ``(E, ny, nx)`` on ``detector.charge_grid``.
        starlight_e: Electrons that the star gives at the pupil, ``(E,)``.
        response_per_electron: What an electron adds to the record, ``(E, 1, 1)`` or for
            each pixel.
        distance_arcsec: Distance of each pixel from the star, on the sky.
        place_arcsec: Where the star is on the detector ``(E, 2)``, on the sky.
        live_time_s: Time in which each exposure collects light, ``(E,)``. Zero for one
            of which nothing was recorded.
        grains: How near pixels go together in each part, or None.
        stars: For each exposure the number of its star, or -1 for one that the leftover
            does not name.
        lod_arcsec: The wavelength over the diameter of the mirror, on the sky.
        pointing_fixed: Whether every star is known to stand at one place behind the
            mask.
        coupled: Whether neighboring pixels are coupled in the law.
        limit_scale: Factor on the limit of light that follows the pointing.
    """

    leftover: Leftover
    starlight: Array
    starlight_e: Array
    response_per_electron: Array
    distance_arcsec: Array
    place_arcsec: Array
    live_time_s: Array
    grains: tuple[AbstractGrain | None, ...]
    names: tuple[str, ...] = eqx.field(static=True)
    stars: tuple[int, ...] = eqx.field(static=True)
    lod_arcsec: Array = eqx.field(default=1.0, converter=as_float_leaf)
    pointing_fixed: bool = eqx.field(static=True, default=False)
    coupled: bool = eqx.field(static=True, default=False)
    limit_scale: Array = eqx.field(default=1.0, converter=as_float_leaf)

    @property
    def around(self) -> Array:
        """The smoothed light of the star around each pixel, ``(E, ny, nx)``."""
        return _smooth(self.starlight, self.leftover.smooth_px)

    @property
    def slope_squared(self) -> Array:
        """How steep the light of the star is, in electrons per pixel, squared."""
        return sum(_slope(self.starlight, axis) ** 2 for axis in (1, 2))

    @property
    def _counted(self) -> Array:
        """Which exposures say something, of those of one star, ``(E, E)``.

        Where no exposure of a star has data, all of them say how bright it would be.
        """
        stars = jnp.array(self.stars)
        of_star = stars[:, None] == stars
        some = of_star & (self.live_time_s > 0)
        return jnp.where(jnp.any(some, axis=1, keepdims=True), some, of_star)

    def of_one_pattern(self) -> "LeftoverLight":
        """Return the light with the same image of a star in all of its exposures.

        They share one pattern, which has one image of the star to stand beside: that
        of their light together. In each exposure it is as bright as the smoothed light
        of that exposure. A pixel in which two exposures differ more than their
        neighborhoods says nothing on how the pattern differs there.
        """
        whole = jnp.einsum("ef,fyx->eyx", 1 * self._counted, self.starlight)
        around = _smooth(whole, self.leftover.smooth_px)
        lit = around > 0
        ratio = jnp.where(lit, self.around / jnp.where(lit, around, 1.0), 0.0)
        return replace(self, starlight=whole * ratio)

    @property
    def power(self) -> Array:
        """The variance of each part in each pixel, in electrons, ``(P, E, ny, nx)``."""
        sees = jnp.array(self.stars)[:, None, None] >= 0
        light, frame = self.of_one_pattern(), self.starlight.shape
        each = [jnp.broadcast_to(x.size(light), frame) for x in self.leftover.parts]
        return jnp.where(sees, jnp.stack(each), 0.0) ** 2

    def patterns(self) -> Patterns:
        """Return the unknown patterns of these exposures."""
        one, power = self.leftover, self.power
        size = safe_sqrt(jnp.sum(power, axis=0)) * self.response_per_electron
        parts = ()
        if one.linked:
            # One pattern serves all exposures, so its links are those of their mean.
            sees = jnp.array(self.stars) >= 0
            some = sees & (self.live_time_s > 0)
            some = jnp.where(jnp.any(some), some, sees)[:, None, None]
            sizes = safe_sqrt(jnp.sum(jnp.where(some, power, 0.0), axis=1))
            pairs = zip(sizes, self.grains, strict=True)
            parts = tuple(PatternPart(*pair) for pair in pairs)
        loads, free, limits = self._tables()
        patterns = Patterns(size, loads, free, parts, max_bytes=one.max_bytes)
        if limits is None:
            return patterns
        bound = patterns.std_bound() * size
        limits = limits[:, :, None, None] * bound[:, None]
        return replace(patterns, limits=limits)

    def recorded(self, seen) -> "LeftoverLight":
        """Return the light where some exposures show nothing.

        Args:
            seen: Whether a pixel of each exposure is good, ``(E,)``.
        """
        return replace(self, live_time_s=jnp.where(seen, self.live_time_s, 0.0))

    def _tables(self) -> tuple[Array | None, Array | None, Array | None]:
        """Return the exposures by patterns: with a size, without, and limits."""
        one, count = self.leftover, max(self.stars) + 1
        stars = jnp.array(self.stars)
        # An exposure that sees nothing of it has a size of zero, and any load will do.
        if count == 1 or one.common == 1:
            loads = [jnp.ones((len(stars), 1))]
        else:
            both = jnp.full((count, count), one.common)
            root = jnp.linalg.cholesky(jnp.fill_diagonal(both, 1.0, inplace=False))
            loads = [root[stars]]
        free, limits = [], []
        for each in one.follows:
            pointing, width, into = isinstance(each.what, str), each.width, loads
            if pointing and self.pointing_fixed:
                continue
            number, power = self._numbers(each.what)
            columns = 1.0 * (stars[:, None] == jnp.arange(count))
            columns = (columns[:, :, None] * number[:, None, :]).reshape(len(stars), -1)
            if width is None and pointing:
                width = _PER_LOD / self.lod_arcsec
                columns = self.limit_scale * columns
                # Coupled pixels are in one matrix anyway, and cannot leave before it.
                if not self.coupled:
                    into = limits
            elif width is None or math.isinf(width):
                width, into = 1.0, free
            into.append(jnp.tile(width**power, count) * columns)
        if loads[0].shape[1] == len(loads) == 1:
            loads = []
        return tuple(
            jnp.concatenate(each, axis=1) if each else None
            for each in (loads, free, limits)
        )

    def _numbers(self, what) -> tuple[Array, np.ndarray]:
        """Return what a leftover follows, ``(E, k)``, and the power of its width."""
        if isinstance(what, str):
            x, y = self._from_mean(self.place_arcsec).T
            products = self._from_mean(jnp.stack((x * x, x * y, y * y), axis=-1))
            steps = jnp.stack((x, y), axis=-1)
            return jnp.concatenate((steps, products), axis=1), np.array([1, 1, 2, 2, 2])
        mine = [
            name for name, star in zip(self.names, self.stars, strict=True) if star >= 0
        ]
        missing = [name for name in mine if name not in what]
        if missing:
            raise ValueError(f"leftover light follows a number that {missing} lack")
        some = jnp.ravel(what[mine[0]])
        number = jnp.stack(
            [jnp.ravel(what[name]) if name in mine else 0 * some for name in self.names]
        )
        return self._from_mean(number), np.ones(some.size)

    def _from_mean(self, number: Array) -> Array:
        """Return numbers ``(E, k)`` from their mean over the time on each star.

        So an exposure says the same as its parts.
        """
        stars = jnp.array(self.stars)
        of_star = stars[:, None] == jnp.arange(max(self.stars) + 1)
        time_s = self.live_time_s[:, None] * of_star
        all_s = jnp.sum(time_s, axis=0)[:, None]
        mean = (time_s.T @ number / jnp.where(all_s > 0, all_s, 1.0))[stars]
        # Equal numbers have a rounded mean. A pattern of no known size would take the
        # rest for a change, and with it all that the exposures share.
        size = jnp.maximum(jnp.abs(number), jnp.abs(mean))
        rounded = roundoff(size, n_ops=2 * len(stars))
        return jnp.where(jnp.abs(number - mean) > rounded, number - mean, 0.0)


def _smooth(images: Array, smooth_px: float) -> Array:
    """Return images smoothed by a normal curve of some pixels."""
    reach = math.ceil(_REACH * smooth_px)
    steps = np.arange(-reach, reach + 1) / (smooth_px or 1.0)
    taps = np.exp(-0.5 * steps**2) / np.sum(np.exp(-0.5 * steps**2))
    return jax.vmap(lambda image: correlate_separable(image, taps, taps, mode="edge"))(
        images
    )


def _slope(images: Array, axis: int) -> Array:
    """Return the change of images from pixel to pixel along an axis.

    It is that of their Fourier series, continued as in a mirror at the edges.
    """
    size = images.shape[axis]
    both = jnp.concatenate((images, jnp.flip(images, axis)), axis)
    waves = 2j * np.pi * np.fft.rfftfreq(2 * size)
    waves[-1] = 0.0  # the shortest wave has no slope at a pixel
    waves = jnp.expand_dims(waves, tuple(range(1, images.ndim - axis)))
    slope = jnp.fft.irfft(jnp.fft.rfft(both, axis=axis) * waves, 2 * size, axis)
    return jax.lax.slice_in_dim(slope, 0, size, axis=axis)


def limit_moments(pixels, good) -> tuple[Array | float, Array | float]:
    """Return what the limit on light in a law adds to the mean of its chi square.

    Neighbors count as independent, so the sum has one small matrix for each pixel.

    Args:
        pixels: The ``SetLaw`` of one group of exposures.
        good: Which pixels are data, ``(E, ny, nx)``.

    Returns:
        The trace of the matrix that the limit has in units of the whole covariance,
        and that of its square.
    """
    image = pixels.image
    if image is None or image.limits is None:
        return 0.0, 0.0
    variance = pixels.noise.variance
    noise = GridNoise(jnp.zeros_like(variance), variance)
    root = pixel_root(noise, replace(image, parts=()), good)
    white = root.whiten(jnp.stack(image.columns()[2], axis=-1))
    gram = jnp.einsum("eyxm,eyxn->mnyx", white, white)
    return jnp.einsum("mmyx->", gram), jnp.sum(gram**2)


def _lod_arcsec(ready) -> Array | float:
    """Return one wavelength over the diameter of the mirror, in arcsec on the sky."""
    instrument, telescope = ready.instrument, ready.telescope
    diameter = telescope.diameter_m
    if diameter is None:
        diameter = instrument.optics.diameter_m
    if diameter is None:
        diameter = 2 * jnp.sqrt(instrument.collecting_area_m2(telescope) / jnp.pi)
    return lambda_d_to_arcsec(1.0, instrument.rule.band.center_nm, diameter)


def reach_lod(ready) -> Array:
    """Return how far the window of an exposure goes along its axes, in lambda/D."""
    axes = ready.detector.charge_grid.coordinates()
    return jnp.max(jnp.stack([jnp.max(jnp.abs(x)) for x in axes])) / _lod_arcsec(ready)


def pixels_in_lod(ready) -> Array:
    """Return how many pixels a square of one lambda/D has, or 1 if it has less."""
    (a, b), (c, d) = ready.detector.charge_grid.basis
    return jnp.maximum(_lod_arcsec(ready) ** 2 / jnp.abs(a * d - b * c), 1.0)


def fills(errors, sizes, reach) -> Array:
    """Say whether a mirror has a ripple at each wave whose light falls into a window.

    Args:
        errors: The errors of the mirror.
        sizes: Standard deviation of each ripple, in the shape of ``errors.ripples``.
        reach: How far the window goes, in lambda/D.
    """
    waves = np.hypot(*(errors.cycles_per_m * errors.diameter_m).T)
    some = jnp.any(sizes > 0, axis=(0, 1))
    return (errors.waves >= reach) & jnp.all(some | (waves > reach))


def light_of(
    leftover, exposures, prepared, starlight, starlight_e, response, *, coupled=False
) -> LeftoverLight:
    """Return what one group of exposures says about its leftover.

    Args:
        leftover: The leftover, which names some of the exposures.
        exposures: The exposures of the group.
        prepared: The same as numbers.
        starlight: As :class:`LeftoverLight` has it.
        starlight_e: As there.
        response: ``response_per_electron`` there.
        coupled: Whether neighboring pixels are coupled in the law that takes it.
    """
    # The columns of a shared pattern must mean the same thing in another order.
    targets = sorted({e.target for e in exposures if e.identity in leftover.exposures})
    stars = [
        targets.index(e.target) if e.identity in leftover.exposures else -1
        for e in exposures
    ]
    if len(targets) > 1:
        if leftover.common is None:
            raise ValueError(
                f"the targets {targets} are in one leftover. Say how far their "
                "patterns go together: common=1 for one pattern, common=0 for one of "
                "each"
            )
        least = -1 / (len(targets) - 1)
        if not least < leftover.common <= 1:
            raise ValueError(
                f"common is a correlation of {len(targets)} patterns, above "
                f"{least:.2g} and up to 1, got {leftover.common}"
            )
    grid = prepared[0].detector.charge_grid
    x, y = grid.coordinates()
    places, distances = [], []
    pairs = list(zip(exposures, prepared, strict=True))
    for each, one in pairs:
        where = _offsets(one)
        here = jnp.stack(one.pointing.at(0.5).detector_offsets_arcsec(*where[0], -1))
        if each.identity in leftover.exposures:
            starlight_e = refuse_own(leftover, each, one, starlight_e)
        drawn = one.magnified(here)
        if one.instrument.pose is not None:
            drawn = drawn + one.instrument.pose.shift_arcsec
        # The star may stand on the middle of a pixel, where a root has no slope.
        far = safe_hypot(x - drawn[0], y - drawn[1]) / one.magnified(1.0)
        places.append(here)
        distances.append(far)
    names = tuple(each.identity for each in exposures)
    mine = [pair for pair, star in zip(pairs, stars, strict=True) if star >= 0]
    starlight_e = _refuse_two_colors(mine, starlight_e)
    # A place that nobody stated is the axis, also where no number is known yet.
    on_axis = all(each.pointing.offset_mas is None for each, _ in mine)
    asked = [part.correlation for part in leftover.parts]
    if PICTURE in asked:
        picture = picture_of(mine[0][1])
        asked = [picture if x == PICTURE else x for x in asked]
    light = LeftoverLight(
        leftover,
        starlight,
        starlight_e,
        response,
        jnp.stack(distances),
        jnp.stack(places),
        jnp.stack([one.plan.live_time_s for one in prepared]),
        tuple(asked),
        names,
        tuple(stars),
        _lod_arcsec(prepared[0]),
        pointing_fixed=on_axis and len({each.settings for each, _ in mine}) == 1,
        coupled=coupled,
    )
    moved = light._from_mean(light.place_arcsec)
    if is_concrete(moved):
        light = replace(light, pointing_fixed=not np.any(moved))
    return light


def _offsets(ready) -> Array:
    """Return where the star and each planet are on the sky, the star first."""
    seen = sources(
        ready.scene,
        ready.passband,
        ready.start_s,
        ready.stop_s,
        ready.telescope.observer,
    )
    return seen.offset_arcsec[: 1 + ready.scene.n_planets]


def refuse_own(errors, exposure, ready, value):
    """Refuse a planet whose own light was in what is to judge it.

    Args:
        errors: The errors that nobody can name, with the exposures that their numbers
            were learned from: a leftover, or those of a mirror.
        exposure: The exposure.
        ready: The same as numbers.
        value: What to return.
    """
    if exposure.identity not in errors.learned_from:
        return value
    where = _offsets(ready)
    here = where[1:] - where[0]
    for i in range(ready.scene.n_planets):
        away = [
            jnp.hypot(here[i, 0] - e, here[i, 1] - n) > r for e, n, r in errors.left_out
        ]
        outside = jnp.all(jnp.array(away)) if away else jnp.array(True)
        value = refuse_if(
            ready.scene.valid[i] & outside,
            value,
            f"the numbers of the {type(errors).__name__} were learned from the "
            f"exposure {exposure.identity!r} without a word of planet {i} of "
            f"{exposure.target!r}, so its light is in what is to judge it. Take the "
            "numbers from before, and learn them again with learn_hyperparameters: a "
            "planet of the scene gets any brightness there",
        )
    return value


def _refuse_two_colors(pairs, value):
    """Refuse exposures of one pattern that see it in other colors, or by other optics.

    Args:
        pairs: The exposures that share a pattern, each with its numbers.
        value: What to return.
    """
    first, ready = pairs[0]
    nodes, color = color_of(ready)
    for other, one in pairs[1:]:
        why = (
            f"the exposures {first.identity!r} and {other.identity!r} are in one "
            "leftover and see their star in other colors or by other optics, so no "
            "pattern is the same in both. Name them in two leftovers"
        )
        its_nodes, its_color = color_of(one)
        if its_nodes != nodes:
            raise ValueError(why)
        differ = jnp.max(jnp.abs(its_color - color)) > _ONE_COLOR
        if first.settings != other.settings:
            optics = ready.instrument.optics, one.instrument.optics
            differ = differ | ~jnp.asarray(eqx.tree_equal(*optics))
        value = refuse_if(differ, value, why)
    return value
