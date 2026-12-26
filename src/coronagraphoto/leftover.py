"""Starlight that no model explains, and how to learn from frames how large it is.

A fit of a real star leaves light that is not noise: the optics are not quite those of
the model. A planet stands beside that light, and a law that does not know of it quotes
errors that are too small and finds planets that are not there. :class:`Leftover` tells
a law how large this light is, how near pixels go together, and what of it exposures
share. :func:`learn_leftover` reads the first two off the frames of a star whose sky is
known, for use beside another one::

    told = learn_leftover(law(sky, observatory, seen, state, image=start), frames)
    light = Leftover(names, share=told.share, grain=told.grain)
    scored, _ = law(sky, observatory, exposures, state, image=light).given(frames)
"""

import math
from collections.abc import Iterable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, optional, refuse_if
from hwoutils.numerics import roundoff, safe_hypot
from hwoutils.status import PIXEL_UNKNOWN, is_unknown
from hwoutils.transforms import correlate_separable
from jax import Array
from priorities import Grain, GridNoise, Patterns, pixel_root
from skyscapes.light import sources

__all__ = ["Follows", "Leftover", "Share", "learn_leftover"]

_REACH = 4  # tol: algorithm, half width of the smoothing in standard deviations
_STILL = 0.03  # tol: statistical, change of a share that ends the learning
_PER_LOD = 7.0  # tol: physical, most that light changes in one lambda/D, over itself


class Share(eqx.Module):
    """How large leftover light is, as a share of the star's modeled light around it.

    The modeled light is smoothed first. Its dark places are where the model has light
    cancel, and an error of the optics does not cancel there.

    Attributes:
        at_arcsec: Distances from the star on the sky, rising. The share runs in a
            straight line between two of them, and is constant beyond the ends.
        values: Standard deviation of the light in a pixel over the smoothed light.
        smooth_px: Standard deviation of the smoothing, in pixels. The values hold for
            this one only. The resolution of the camera is a good width.
        learned_from: Identities of the exposures whose frames gave the values.
        left_out: Places that did not count in that, as ``(east, north, radius)`` from
            the star in arcsec. A law refuses a planet of the same exposures elsewhere,
            because its light would be in the values that are to judge it.
    """

    at_arcsec: Array = eqx.field(converter=as_float_leaf)
    values: Array = eqx.field(converter=as_float_leaf)
    smooth_px: float = eqx.field(static=True, default=2.0)
    learned_from: tuple[str, ...] = eqx.field(
        static=True, default=(), converter=lambda names: tuple(names)
    )
    left_out: tuple[tuple[float, float, float], ...] = eqx.field(
        static=True, default=(), converter=lambda all_: tuple(map(_as_place, all_))
    )

    def __check_init__(self):
        """Refuse values that do not go with the distances."""
        if self.at_arcsec.ndim != 1 or self.at_arcsec.shape != self.values.shape:
            raise ValueError(
                "a share needs one value for each distance, got "
                f"{self.values.shape} for {self.at_arcsec.shape}"
            )
        if is_concrete((self.at_arcsec, self.values)):
            rising = np.all(np.diff(self.at_arcsec) > 0)  # false where one is NaN
            if not rising or not np.all(np.greater_equal(self.values, 0)):
                raise ValueError("a share needs rising distances, and no value below 0")

    def of(self, starlight: Array, distance_arcsec: Array) -> Array:
        """Return the size of the leftover light beside the modeled light of a star.

        Args:
            starlight: Light of the star in each pixel ``(ny, nx)``.
            distance_arcsec: Distance of each pixel from the star on the sky.
        """
        reach = math.ceil(_REACH * self.smooth_px)
        steps = np.arange(-reach, reach + 1) / (self.smooth_px or 1.0)
        taps = np.exp(-0.5 * steps**2) / np.sum(np.exp(-0.5 * steps**2))
        smooth = correlate_separable(starlight, taps, taps, mode="edge")
        return jnp.interp(distance_arcsec, self.at_arcsec, self.values) * smooth


def _as_place(place) -> tuple[float, float, float]:
    east, north, radius = map(float, place)
    return east, north, radius


def _as_share(share) -> Share | None:
    """Take a number for a share that is the same at all distances."""
    if share is None or isinstance(share, Share):
        return share
    return Share([0.0], jnp.reshape(as_float_leaf(share), 1))


class Follows(eqx.Module):
    """Leftover light that grows with a known number of each exposure.

    It is one pattern times that number, for each star. The mean of the number over the
    time on the star is taken out, since what does not change is in the leftover
    already. An exposure of which every pixel is rejected does not count in that mean.
    One with a few good pixels counts in full. If it stood far from the others the
    errors come out too large: leave it out.

    Attributes:
        what: ``"pointing"`` for the place of the star behind the mask, or the numbers
            of each exposure by its identity: one, or several that have a pattern each.
            Light is quadratic in a small tilt, so with the pointing go the steps of the
            star along x and y, in arcsec from its mean place, and their three products.
        width: Size of the light that one unit of the number adds, over that of the
            leftover itself. For the products of two steps it is squared. Infinite where
            nothing is known of it: the law then keeps of each pixel what no such
            pattern can make. That costs the light of a planet in one contrast of the
            exposures for each number, until the mean of the exposures alone is left,
            also for a step of next to nothing. None is infinite for numbers of your
            own. **For the pointing None is 7 for each lambda/D**, which the law takes
            from the band and the mirror. Behind 48 drawn mirrors and a vortex the
            light changed by up to 2.0 times itself (rms) in one lambda/D, and random
            light of a round pupil by 2.4 times. The rest is a margin of 3.

    **The 7 is an upper limit, and not a size.** With a grain the law takes such a
    change as different from pixel to pixel, which a real one is not: it goes together
    over a speckle. So that no error comes out too small by this, the limit is raised to
    the most that near pixels can add up to. Beside a dither of 0.08 lambda/D the error
    of a planet is then within 1 percent of that for a change of any size. What is left
    of the light in the mean of the exposures is as far from normal as before: quoted
    errors were 2.0 times too small at 3 lambda/D and 2.1 times at 4, over 48 pairs of
    stars with learned shares. For two rolls and a step far below that the error goes
    over to the one of no step. A draw of the law holds the whole limit, which is more
    than a telescope does. :func:`~coronagraphoto.frames.simulate` draws none of it:
    state a width to draw some.

    **A width that you give** is taken as it is, with the grain. One matrix then links
    all pixels of all patterns, and a score of five exposures of 40 by 40 pixels takes
    11 s in place of 0.1 s. Coupled pixels are always in such a matrix.
    """

    what: str | dict[str, Array] = eqx.field(
        converter=lambda what: (
            what
            if isinstance(what, str)
            else {name: as_float_leaf(value) for name, value in what.items()}
        )
    )
    width: float | None = eqx.field(
        static=True, default=None, converter=optional(float)
    )

    def __check_init__(self):
        """Refuse a name that means nothing, and a width that leaves nothing."""
        if isinstance(self.what, str) and self.what != "pointing":
            raise ValueError(
                f"leftover light follows 'pointing' or numbers that are given for each "
                f"exposure, and not {self.what!r}"
            )
        if self.width is not None and not self.width > 0:
            raise ValueError(
                f"light that follows a number needs a width above 0, got {self.width}. "
                "Leave it out if nothing follows the number"
            )


_POINTING = Follows("pointing")


def _as_follows(follows) -> tuple[Follows, ...]:
    if follows is None:
        follows = "pointing"
    if isinstance(follows, str | Follows):
        follows = (follows,)
    return tuple(f if isinstance(f, Follows) else Follows(f) for f in follows)


class Leftover(eqx.Module):
    """Starlight that the optics do not predict, one unknown per pixel.

    It has one pattern on the detector for each star, in all the exposures named here,
    and follows the starlight of each. They may turn the telescope or point at a
    reference star. They have to use one instrument, and are scored in one call, which
    integrates the light out. After a change that makes new speckles, name the exposures
    in another leftover. No exposure is in two.

    **How large it is** in a pixel is ``share`` of the star's modeled light around it,
    plus ``floor`` for each electron of the star at the pupil. A share that was learned
    from the frames of another star, behind the same mask and filter, is what makes the
    quoted error of a planet hold: see :func:`learn_leftover`.

    **Two cameras that see the same speckles** get independent patterns, since the law
    does not know that link, and one pattern then counts as two. With a single roll,
    and both cameras limited by speckles in one band, the quoted error of a planet is
    0.7 of the real one. With a spectrograph it is lower, because each of its channels
    counts as one more pattern. So score such a pair together only where rolls or a
    reference star take the pattern out of each camera by itself.

    **Two stars** have patterns that go together by ``common``. One pattern for both
    needs one place of the star on the mask, and one color. Speckles grow with the
    wavelength and fade with its square. If the mean wavelengths of two stars in the
    band differ by 3 percent, a speckle of theirs differs by 6 percent in light and at
    5 lambda/D by 0.15 lambda/D in place.

    **It is light and not field.** A static wavefront error that the optics do not hold
    also interferes with the drift, and the law does not know that part.

    **It stands for errors of many shapes**, more than there are pixels under a planet.
    An error of a few shapes moves the whole pattern together, and this takes only near
    pixels to go together. For 5 nm in each of three modes real errors of a planet were
    2.5 times the quoted ones with rolls 40 degrees apart, and 2.9 times with 10 degrees
    (200 visits each, without a grain). **No mark says so**: 7 percent of these visits
    had one. State such an error by its shapes, as modes of ``Telescope.drift`` with
    ``tau_s=jnp.inf``, and give :func:`~coronagraphoto.visit.law` ``squares=True``. The
    ratio was then 0.96 and 0.92. A :class:`~coronagraphoto.visit.Shared` value of the
    optics gave 1.03 and 1.00. It is taken as a straight line, so it is right only
    beside a larger error that is known: without one, at 10 nm, its ratio was 26, and
    that of the drift 1.12.

    **A speckle is as wide as a planet.** Without a ``grain`` each pixel has a value for
    itself, and then this light cannot say how much of a planet is a speckle: another
    roll or a reference star has to. With many independent speckles, a planet that one
    roll sees had real errors of 1.8 times the quoted ones on pixels of half a lambda/D,
    and 3.3 times on pixels half as wide. With a second roll that moves it by 0.5
    lambda/D they were 1.10 and 1.9 times, by 1 lambda/D 1.04 and 1.4. A score of one
    roll without a grain carries ``MISFIT_LEFT_OUT``.
    :func:`~coronagraphoto.near.law_near` takes the width of a speckle from the optics.

    **Its photons** are not in the noise at the charge of the model. Where the leftover
    is brighter than the modeled light, give the law a ``noise_charge`` that holds the
    light that was seen, or errors come out too small.

    **It is light, so it lies on the** ``charge_grid`` **of the detector**, which has a
    rim around the recorded pixels where charge leaks in from outside of a window. It
    reaches the record through the coupling of the detector, also where the exposures
    state a noise of their own that has none.

    Attributes:
        exposures: Identities of all exposures that share it.
        share: Size beside the star's modeled light, or a number for one share at all
            distances, or None.
        floor: Standard deviation of the charge in a pixel per electron of starlight at
            the pupil: a number, or a map on the ``charge_grid``.
        grain: How near pixels of the detector go together, or None.
        common: Correlation of the patterns of two targets. It has to be said where the
            exposures have more than one: 1 is one pattern for all, 0 shares nothing.
            A number of Python, since it says how many patterns there are.
        follows: What grows with a number of the exposure: ``"pointing"``, a
            :class:`Follows`, or several. The pointing is followed unless you say
            otherwise, and counts for nothing where the star stands at one place behind
            the mask, as in two rolls about it. Without that, errors beside a dither of
            0.08 lambda/D came out 10 times too small. ``()`` says that nothing changes.
    """

    exposures: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    share: Share | None = eqx.field(default=None, converter=_as_share)
    floor: Array = eqx.field(default=0.0, converter=as_float_leaf)
    grain: Grain | None = None
    common: float | None = eqx.field(
        default=None, static=True, converter=optional(float)
    )
    follows: tuple[Follows, ...] = eqx.field(default=None, converter=_as_follows)

    def __check_init__(self):
        """Refuse light without a size."""
        if is_concrete(self.floor) and not np.all(np.greater_equal(self.floor, 0)):
            raise ValueError("the floor of a leftover is a standard deviation")
        if self.share is None and is_concrete(self.floor) and not np.any(self.floor):
            raise ValueError(
                "say how large the leftover light is: a share of the star's modeled "
                "light, a floor for each electron of the star, or both"
            )


class LeftoverLight(eqx.Module):
    """What a law takes a leftover from, for the exposures of one group of pixels.

    Attributes:
        leftover: The leftover, as it stands in the law.
        starlight: Modeled electrons of the star before pixels are coupled,
            ``(E, ny, nx)`` on ``detector.charge_grid``.
        starlight_e: Electrons that the star gives at the pupil, ``(E,)``.
        adds: What an electron adds to the record, ``(E, 1, 1)`` or for each pixel.
        distance_arcsec: Distance of each pixel from the star, on the sky.
        place_arcsec: Where the star is on the detector ``(E, 2)``, on the sky.
        live_time_s: Time in which each exposure collects light, ``(E,)``. Zero for one
            of which nothing was recorded.
        stars: For each exposure the number of its star, or -1 for one that the leftover
            does not name.
        lod_arcsec: The wavelength over the diameter of the mirror, on the sky.
        still: Whether every star is known to stand at one place behind the mask.
        coupled: Whether neighboring pixels are coupled in the law.
    """

    leftover: Leftover
    starlight: Array
    starlight_e: Array
    adds: Array
    distance_arcsec: Array
    place_arcsec: Array
    live_time_s: Array
    names: tuple[str, ...] = eqx.field(static=True)
    stars: tuple[int, ...] = eqx.field(static=True)
    lod_arcsec: Array = eqx.field(default=1.0, converter=as_float_leaf)
    still: bool = eqx.field(static=True, default=False)
    coupled: bool = eqx.field(static=True, default=False)

    def patterns(self) -> Patterns:
        """Return the unknown patterns of these exposures."""
        one = self.leftover
        size = self.starlight_e[:, None, None] * one.floor
        size = jnp.broadcast_to(size, self.starlight.shape)
        if one.share is not None:
            size = size + jax.vmap(one.share.of)(self.starlight, self.distance_arcsec)
        sees = jnp.array(self.stars)[:, None, None] >= 0
        size = jnp.where(sees, size, 0.0) * self.adds
        loads, free, ungrained = self._tables()
        return Patterns(size, loads, free, one.grain, ungrained)

    def recorded(self, seen) -> "LeftoverLight":
        """Return the light where some exposures show nothing.

        Args:
            seen: Whether a pixel of each exposure is good, ``(E,)``.
        """
        return replace(self, live_time_s=jnp.where(seen, self.live_time_s, 0.0))

    def counted_from_mean(self, patterns: Patterns) -> Patterns:
        """Return patterns with what follows a number as it stands here."""
        loads, free, ungrained = self._tables()
        return replace(patterns, loads=loads, free=free, ungrained=ungrained)

    def _tables(self) -> tuple[Array | None, Array | None, Array | None]:
        """Return the exposures by patterns: with a size, without, and ungrained."""
        one, count = self.leftover, max(self.stars) + 1
        stars = jnp.array(self.stars)
        # An exposure that sees nothing of it has a size of zero, and any load will do.
        if count == 1 or one.common == 1:
            loads = [jnp.ones((len(stars), 1))]
        else:
            both = jnp.full((count, count), one.common)
            root = jnp.linalg.cholesky(jnp.fill_diagonal(both, 1.0, inplace=False))
            loads = [root[stars]]
        free, ungrained = [], []
        for each in one.follows:
            pointing, width, into = isinstance(each.what, str), each.width, loads
            if pointing and self.still:
                continue
            number, power = self._numbers(each.what)
            columns = 1.0 * (stars[:, None] == jnp.arange(count))
            columns = (columns[:, :, None] * number[:, None, :]).reshape(len(stars), -1)
            if width is None and pointing:
                width = _PER_LOD / self.lod_arcsec
                # Coupled pixels are in one matrix anyway, and cannot leave before it.
                if not self.coupled:
                    into = ungrained
                    if one.grain is not None:
                        frame = self.starlight.shape[1:]
                        columns = _most_together(one.grain, frame) * columns
            elif width is None or math.isinf(width):
                width, into = 1.0, free
            into.append(jnp.tile(width**power, count) * columns)
        if loads[0].shape[1] == len(loads) == 1:
            loads = []
        return tuple(
            jnp.concatenate(each, axis=1) if each else None
            for each in (loads, free, ungrained)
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


def _most_together(grain: Grain, frame: tuple[int, int]) -> Array:
    """Return how much larger light without the grain has to be to hold all with it.

    No sum over pixels then varies less than under the grain. It is the root of the
    power of a grained pattern at the scale that has most of it, over the mean power.
    """
    spread = grain.on(frame)
    return jnp.max(jnp.abs(spread.transform)) / jnp.linalg.norm(spread.weights)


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
    if image is None or image.ungrained is None:
        return 0.0, 0.0
    variance = pixels.noise.variance
    noise = GridNoise(jnp.zeros_like(variance), variance)
    root = pixel_root(noise, replace(image, grain=None), good)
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


def light_of(
    leftover, exposures, prepared, starlight, starlight_e, adds, *, coupled=False
) -> LeftoverLight:
    """Return what one group of exposures says about its leftover.

    Args:
        leftover: The leftover, which names some of the exposures.
        exposures: The exposures of the group.
        prepared: The same as numbers.
        starlight: As :class:`LeftoverLight` has it.
        starlight_e: As there.
        adds: As there.
        coupled: Whether neighboring pixels are coupled in the law that takes it.
    """
    targets, stars = [], []
    for each in exposures:
        if each.identity not in leftover.exposures:
            stars.append(-1)
            continue
        if each.target not in targets:
            targets.append(each.target)
        stars.append(targets.index(each.target))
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
    for each, one in zip(exposures, prepared, strict=True):
        where = _offsets(one)
        here = jnp.stack(one.pointing.at(0.5).detector_offsets_arcsec(*where[0], -1))
        if each.identity in leftover.exposures:
            starlight_e = _refuse_own(leftover, each, one, where, starlight_e)
        drawn = one.magnified(here)
        if one.instrument.pose is not None:
            drawn = drawn + one.instrument.pose.shift_arcsec
        # The star may stand on the middle of a pixel, where a root has no slope.
        far = safe_hypot(x - drawn[0], y - drawn[1]) / one.magnified(1.0)
        places.append(here)
        distances.append(far)
    names = tuple(each.identity for each in exposures)
    # A place that nobody stated is the axis, also where no number is known yet.
    mine = [each for each, star in zip(exposures, stars, strict=True) if star >= 0]
    on_axis = all(each.pointing.offset_mas is None for each in mine)
    light = LeftoverLight(
        leftover,
        starlight,
        starlight_e,
        adds,
        jnp.stack(distances),
        jnp.stack(places),
        jnp.stack([one.plan.live_time_s for one in prepared]),
        names,
        tuple(stars),
        _lod_arcsec(prepared[0]),
        still=on_axis and len({each.settings for each in mine}) == 1,
        coupled=coupled,
    )
    moved = light._from_mean(light.place_arcsec)
    if is_concrete(moved):
        light = replace(light, still=not np.any(moved))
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


def _refuse_own(leftover, exposure, ready, where, value):
    """Refuse a planet whose own light was in what is to judge it."""
    share = leftover.share
    if share is None or exposure.identity not in share.learned_from:
        return value
    here = where[1:] - where[0]
    for i in range(ready.scene.n_planets):
        away = [
            jnp.hypot(here[i, 0] - e, here[i, 1] - n) > r for e, n, r in share.left_out
        ]
        outside = jnp.all(jnp.array(away)) if away else jnp.array(True)
        value = refuse_if(
            ready.scene.valid[i] & outside,
            value,
            f"the share of the leftover light was learned from the exposure "
            f"{exposure.identity!r} at the place where planet {i} of "
            f"{exposure.target!r} is asked about, so its light is in the number that "
            "is to judge it. Learn from another star, or give learn_leftover the place "
            "in without",
        )
    return value


def learn_leftover(
    joint,
    frames: Iterable,
    without: Iterable[tuple[float, float, float]] = (),
    *,
    key: Array | None = None,
    draws: int = 16,
    turns: int = 12,
) -> Leftover:
    """Learn from frames how large leftover light is, and how near pixels go together.

    The law says what else there is: noise, and the values that a fit would find. Give
    it all values of the star and of the optics as
    :class:`~coronagraphoto.visit.Shared` ones. Those of a fit take up a part of the
    leftover light, and what is left at the end of the fit holds less of it than a
    planet meets.

    Each turn draws patterns that the frames allow, for the numbers so far, and takes
    the share at each distance and the grain from the draws. That climbs towards the
    numbers that make the frames most likely. It ends when no share changes by more than
    3 percent, and the best turn is returned. The grain is the same in all directions.

    **Where the light lies below the noise** frames hardly say how large it is, and a
    share there moves slowly from where it started. One with no pixel stays there.

    **Another star** behind the same mask and filter is the better teacher: a planet or
    a disk that nobody knows of is then not in the numbers that are to judge it.

    **What the numbers do not hold.** The light of a real star is no normal noise, and
    a planet beside it may still scatter by more than its error. Ask places where there
    is no planet, such as those around the star that was learned from.

    Args:
        joint: :class:`~coronagraphoto.visit.FrameLaw` of the exposures of one
            instrument, whose leftover has a ``share`` to start from. That gives the
            distances, and what the light follows.
        frames: One record of every exposure of the law.
        without: Places ``(east, north, radius)`` in arcsec from the star whose pixels
            do not count, such as those of known planets, and of the one to be judged.
        key: PRNG key of the draws, or None for a fixed one.
        draws: Draws in a turn.
        turns: Most turns.

    Returns:
        The leftover of the law with the share and the grain that were learned.
    """
    if len(joint.leftover) != 1:
        raise ValueError(
            f"this law has {len(joint.leftover)} groups of pixels. Learn from one "
            "detector and one leftover at a time"
        )
    (light,) = joint.leftover
    start = None if light is None else light.leftover
    if start is None or start.share is None or np.any(start.floor):
        raise ValueError(
            "learning starts from a leftover with a share and without a floor: give "
            "one to the law, such as Leftover(names, share=Share(at_arcsec, values))"
        )
    if np.any(start.share.values == 0):
        raise ValueError("a share of 0 stays 0: start from one above it, such as 0.05")
    data, status = joint.ordered(frames)
    places = tuple(map(_as_place, without))
    if places:
        status = status | joint.near(places) * PIXEL_UNKNOWN
    joint = joint.for_status(status)
    (light,) = joint.leftover
    key = jax.random.key(0) if key is None else key
    share, grain = _learn(joint.pixels, light, data, status, key, draws, turns)
    learned = replace(
        light.leftover.share,
        values=share,
        learned_from=light.leftover.exposures,
        left_out=places,
    )
    return replace(light.leftover, share=learned, grain=grain)


def _learn(pixels, light, data, status, key, draws, turns) -> tuple[Array, Grain]:
    """Return the values of the share, and the grain, of the most likely leftover."""
    one, frame = light.leftover, light.starlight.shape[1:]
    # White noise has light at every scale, if nothing else is given.
    grain = Grain([[1.0]]) if one.grain is None else one.grain
    one = replace(one, grain=replace(grain, kernel=grain.on(frame).weights))
    # A limit is no size. It grows with the share, so a small share would look likely.
    limited = [each.what == "pointing" and each.width is None for each in one.follows]
    limited = np.array(limited, bool) & (not light.still)
    if not light.coupled:
        free = replace(_POINTING, width=math.inf)
        each = zip(one.follows, limited, strict=True)
        one = replace(one, follows=tuple(free if x else f for f, x in each))
        limited = limited & False
    # A pattern for each star. Those after them only follow a number.
    stars = 1 if one.common == 1 else max(light.stars) + 1
    best, highest = one, -math.inf
    for turn in range(turns):
        log_prob, factor, kernel = _turn(
            replace(pixels, image=replace(light, leftover=one).patterns()),
            light.distance_arcsec,
            one.share,
            data,
            status,
            jax.random.fold_in(key, turn),
            draws,
            stars,
        )
        if log_prob > highest or np.any(limited):
            best, highest = one, log_prob
        if np.all(np.abs(factor - 1) < _STILL):
            break
        one = replace(
            one,
            share=replace(one.share, values=one.share.values * factor),
            grain=replace(one.grain, kernel=kernel),
        )
    return best.share.values, best.grain


@eqx.filter_jit
def _turn(pixels, distance_arcsec, share, data, status, key, draws, stars: int):
    """Return the log density, how much each share is off, and a better kernel.

    The mean square of the draws is the variance that is wanted, over the one that is
    there. Each value takes its mean over the pixels, by the part of it in their share.
    That is one everywhere where the likelihood of independent pixels is highest.
    """
    scored, unknowns = pixels.imagine(data, status, key, draws)
    # A pixel that no exposure knows, by its record or by the law, has nothing to say.
    # Neither has the rim around the recorded ones, from which little charge leaks in.
    seen = jnp.any(~is_unknown(status | pixels.status), axis=0)
    rim = (distance_arcsec.shape[1] - seen.shape[0]) // 2
    seen = jnp.pad(seen, rim)
    drawn = jnp.where(seen, pixels.image.unfold(unknowns)[:, :stars], 0.0)
    drawn = drawn.reshape(-1, *seen.shape)
    far = jnp.mean(distance_arcsec, axis=0)
    each = jax.vmap(lambda one: jnp.interp(far, share.at_arcsec, one))
    parts = each(jnp.diag(share.values))
    parts = parts / jnp.sum(parts, axis=0)
    size = jnp.sum(jnp.where(seen, parts, 0.0), axis=(1, 2))
    power = jnp.sum(parts * jnp.mean(drawn**2, axis=0), axis=(1, 2))
    factor = jnp.where(size > 0, jnp.sqrt(power / jnp.where(size > 0, size, 1)), 1.0)
    white = unknowns[: stars * seen.size].T.reshape(-1, *seen.shape)
    white = jnp.where(seen, white / jnp.einsum("k,kyx->yx", factor, parts), 0.0)
    return scored.log_prob, factor, _sharpened(pixels.image.grain.kernel, white)


def _sharpened(kernel: Array, white: Array) -> Array:
    """Return the kernel under which what was white noise in the law would be white.

    Light at a scale is off by the power of that noise there. Its spectrum is flat
    where the kernel is right, so the edge of the frame does not carry the light of one
    scale into another, and no scale becomes impossible. The spectrum is averaged over
    all directions: one star shows about three independent values of each scale and
    direction, and a grain that keeps them all fits that star and not the next one.
    """
    shape = tuple(2 * size for size in white.shape[1:])
    power = jnp.mean(jnp.abs(jnp.fft.fft2(white, shape)) ** 2, axis=0)
    power = power * jnp.abs(jnp.fft.fft2(kernel, shape)) ** 2
    kernel = jnp.fft.ifft2(jnp.sqrt(_all_directions(power))).real
    middle = tuple(size - 1 for size in white.shape[1:])
    return jnp.roll(kernel, middle, axis=(0, 1))[:-1, :-1]


def _all_directions(spectrum: Array) -> Array:
    """Return a spectrum with each value replaced by the mean over its ring."""
    size = max(spectrum.shape)
    steps = [jnp.fft.fftfreq(n) for n in spectrum.shape]
    ring = size * jnp.hypot(steps[0][:, None], steps[1])
    low = jnp.floor(ring).astype(int)
    up = ring - low
    sums = jnp.zeros((2, size + 1))
    each = jnp.stack([spectrum, jnp.ones_like(spectrum)])
    sums = sums.at[:, low].add(each * (1 - up)).at[:, low + 1].add(each * up)
    mean = sums[0] / jnp.maximum(sums[1], 1e-9)
    return mean[low] * (1 - up) + mean[low + 1] * up
