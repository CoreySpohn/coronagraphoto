"""Starlight that no model explains, and how to learn from frames how large it is.

A fit of a real star leaves light that is not noise: the optics are not quite those of
the model. A planet stands beside that light, and a law that does not know of it quotes
errors that are too small and finds planets that are not there. :class:`Leftover` tells
a law how large this light is, how near pixels go together, and what of it exposures
share. :func:`learn_leftover` reads the first two off the frames of a star whose sky is
known, for use beside another one::

    told = learn_leftover(law(sky, observatory, seen, state, image=start), frames)
    light = Leftover(names, share=told.share, grain=told.grain, follows="pointing")
    scored, _ = law(sky, observatory, exposures, state, image=light).given(frames)
"""

import math
from collections.abc import Iterable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.status import PIXEL_UNKNOWN
from hwoutils.transforms import correlate_separable
from jax import Array
from priorities import Grain, Patterns
from skyscapes.light import sources

from coronagraphoto.exposure import _refuse_if

__all__ = ["Follows", "Leftover", "Share", "learn_leftover"]

_REACH = 4  # tol: algorithm, half width of the smoothing in standard deviations
_LONGEST = 10.0  # tol: algorithm, most times that a step of learning is stretched
_GAIN = 1.0  # tol: statistical, log density that a further turn has to add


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
            if np.any(np.diff(self.at_arcsec) <= 0) or np.any(self.values < 0):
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
    exposures of the star is taken out, since what does not change is in the leftover
    already.

    Attributes:
        what: ``"pointing"`` for the place of the star behind the mask, in arcsec along
            x and y, or the numbers of each exposure by its identity: one, or several
            that have a pattern each.
        width: Size of the light that one unit of the number adds, over that of the
            leftover itself. Infinite where nothing is known of it: the law then keeps
            of each pixel what no such pattern can make. That costs the light of a
            planet in one contrast of the exposures for each number.
    """

    what: str | dict[str, Array] = eqx.field(
        converter=lambda what: (
            what
            if isinstance(what, str)
            else {name: as_float_leaf(value) for name, value in what.items()}
        )
    )
    width: float = eqx.field(static=True, default=math.inf, converter=float)

    def __check_init__(self):
        """Refuse a name that means nothing, and a width that leaves nothing."""
        if isinstance(self.what, str) and self.what != "pointing":
            raise ValueError(
                f"leftover light follows 'pointing' or numbers that are given for each "
                f"exposure, and not {self.what!r}"
            )
        if not self.width > 0:
            raise ValueError(
                f"light that follows a number needs a width above 0, got {self.width}. "
                "Leave it out if nothing follows the number"
            )


def _as_follows(follows) -> tuple[Follows, ...]:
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
        follows: What grows with a number of the exposure: ``"pointing"``, a
            :class:`Follows`, or several.
    """

    exposures: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    share: Share | None = eqx.field(default=None, converter=_as_share)
    floor: Array = eqx.field(default=0.0, converter=as_float_leaf)
    grain: Grain | None = None
    common: Array | None = eqx.field(default=None, converter=optional(as_float_leaf))
    follows: tuple[Follows, ...] = eqx.field(default=(), converter=_as_follows)

    def __check_init__(self):
        """Refuse light without a size."""
        if is_concrete(self.floor) and np.any(self.floor < 0):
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
        starlight: Modeled light of the star in the units of the record before pixels
            are coupled, ``(E, ny, nx)`` on ``detector.charge_grid``.
        starlight_e: Electrons that the star gives at the pupil, in the same units.
        distance_arcsec: Distance of each pixel from the star, on the sky.
        place_arcsec: Where the star is on the detector ``(E, 2)``, on the sky.
        stars: For each exposure the number of its star, or -1 for one that the leftover
            does not name.
    """

    leftover: Leftover
    starlight: Array
    starlight_e: Array
    distance_arcsec: Array
    place_arcsec: Array
    names: tuple[str, ...] = eqx.field(static=True)
    stars: tuple[int, ...] = eqx.field(static=True)

    def patterns(self) -> Patterns:
        """Return the unknown patterns of these exposures."""
        one = self.leftover
        size = self.starlight_e[:, None, None] * one.floor
        size = jnp.broadcast_to(size, self.starlight.shape)
        if one.share is not None:
            size = size + jax.vmap(one.share.of)(self.starlight, self.distance_arcsec)
        sees = jnp.array(self.stars)[:, None, None] >= 0
        size = jnp.where(sees, size, 0.0)
        return Patterns(size, *self._tables(), one.grain)

    def _tables(self) -> tuple[Array | None, Array | None]:
        """Return the exposures by patterns, of a known size and of an unknown one."""
        one, count = self.leftover, max(self.stars) + 1
        stars = jnp.array(self.stars)
        # An exposure that sees nothing of it has a size of zero, and any load will do.
        alike = is_concrete(one.common) and one.common == 1
        if count == 1 or alike:
            loads = [jnp.ones((len(stars), 1))]
        else:
            both = jnp.full((count, count), one.common)
            root = jnp.linalg.cholesky(jnp.fill_diagonal(both, 1.0, inplace=False))
            loads = [root[stars]]
        free = []
        of_star = 1.0 * (stars[:, None] == jnp.arange(count))
        for each in one.follows:
            number = self._numbers(each.what)
            mean = of_star.T @ number / jnp.sum(of_star, axis=0)[:, None]
            number = number - mean[stars]
            columns = of_star[:, :, None] * number[:, None, :]
            columns = columns.reshape(len(stars), -1)
            if math.isinf(each.width):
                free.append(columns)
            else:
                loads.append(each.width * columns)
        return (
            jnp.concatenate(loads, axis=1)
            if loads[0].shape[1] + len(loads) > 2
            else None,
            jnp.concatenate(free, axis=1) if free else None,
        )

    def _numbers(self, what) -> Array:
        """Return the numbers of each exposure, ``(E, k)``, for one that it follows."""
        if isinstance(what, str):
            return self.place_arcsec
        mine = [
            name for name, star in zip(self.names, self.stars, strict=True) if star >= 0
        ]
        missing = [name for name in mine if name not in what]
        if missing:
            raise ValueError(f"leftover light follows a number that {missing} lack")
        some = jnp.ravel(what[mine[0]])
        return jnp.stack(
            [jnp.ravel(what[name]) if name in mine else 0 * some for name in self.names]
        )


def light_of(leftover, exposures, prepared, starlight, starlight_e) -> LeftoverLight:
    """Return what one group of exposures says about its leftover.

    Args:
        leftover: The leftover, which names some of the exposures.
        exposures: The exposures of the group.
        prepared: The same as numbers.
        starlight: As :class:`LeftoverLight` has it.
        starlight_e: As there.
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
        if is_concrete(leftover.common) and not least < leftover.common <= 1:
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
        far = jnp.hypot(x - drawn[0], y - drawn[1]) / one.magnified(1.0)
        places.append(here)
        distances.append(far)
    names = tuple(each.identity for each in exposures)
    return LeftoverLight(
        leftover,
        starlight,
        starlight_e,
        jnp.stack(distances),
        jnp.stack(places),
        names,
        tuple(stars),
    )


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
        value = _refuse_if(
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
    the share at each distance and the grain from the draws. That climbs to the numbers
    that make the frames most likely. It ends when a turn adds less than 1 to their log
    density. The grain is the same in all directions.

    **Where the light lies below the noise** frames do not say how large it is. A share
    there stays about where it started.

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
    if light is None or light.leftover.share is None or np.any(light.leftover.floor):
        raise ValueError(
            "learning starts from a leftover with a share and without a floor: give "
            "one to the law, such as Leftover(names, share=Share(at_arcsec, values))"
        )
    data, status = joint.ordered(frames)
    places = tuple(map(_as_place, without))
    if places:
        status = status | joint.near(places) * PIXEL_UNKNOWN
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
    best, highest, reach = one, -math.inf, 1.0
    for turn in range(turns):
        log_prob, factor, kernel = _turn(
            replace(pixels, image=replace(light, leftover=one).patterns()),
            light.distance_arcsec,
            one.share.at_arcsec,
            data,
            status,
            jax.random.fold_in(key, turn),
            draws,
            reach,
        )
        if log_prob < highest and reach > 1:
            # The step went too far. One that is not stretched nearly always climbs.
            one, reach = best, 1.0
            continue
        if log_prob > highest:
            best = one
        if log_prob < highest + _GAIN:
            break
        highest, reach = log_prob, 2 * reach
        one = replace(
            one,
            share=replace(one.share, values=one.share.values * factor),
            grain=replace(one.grain, kernel=kernel),
        )
    return best.share.values, best.grain


@eqx.filter_jit
def _turn(pixels, distance_arcsec, at_arcsec, data, status, key, draws, reach):
    """Return the log density, how much each share is off, and a better kernel."""
    scored, drawn = pixels.imagine(data, status, key, draws)
    before, after = (each[:, 0] for each in drawn)
    far = jnp.mean(distance_arcsec, axis=0)
    # The weight of a pixel for each distance is that of its value in the line.
    weigh = jax.vmap(lambda unit: jnp.interp(far, at_arcsec, unit))
    weights = weigh(jnp.eye(at_arcsec.size))

    def at_distances(images):
        return jnp.sum(weights * jnp.mean(images**2, axis=0), axis=(1, 2))

    factor = jnp.sqrt(_change(at_distances, before, after, reach))
    kernel = pixels.image.grain.kernel
    middle = [size // 2 for size in kernel.shape]
    shape = [size + 1 for size in kernel.shape]
    rolled = jnp.roll(jnp.pad(kernel, (0, 1)), [-m for m in middle], (0, 1))
    more = jnp.sqrt(_change(_spectrum_of, before, after, reach))
    rolled = jnp.fft.ifft2(jnp.fft.fft2(rolled, shape) * more).real
    return scored.log_prob, factor, jnp.roll(rolled, middle, (0, 1))[:-1, :-1]


def _change(measure, before: Array, after: Array, reach) -> Array:
    """Return by how much some mean squares grow with what data say.

    The mean square of draws that data allow is the next guess. Where data say little
    those are mostly the guess before, and the true value is farther along. So the step
    is divided by the share of the scatter that data take away, as far as ``reach``.

    Args:
        measure: Takes images ``(count, ny, nx)`` to mean squares.
        before: Draws from before the data.
        after: The same with data.
        reach: Most times that a step is stretched.
    """

    def apart(images):
        return measure(images - jnp.mean(images, axis=0))

    def over(some, all_):
        return jnp.where(all_ > 0, some / jnp.where(all_ > 0, all_, 1.0), 1.0)

    known = 1 - over(apart(after), apart(before))
    ratio = over(measure(after), measure(before))
    return ratio ** (1 / jnp.clip(known, 1 / jnp.minimum(reach, _LONGEST), 1.0))


def _spectrum_of(images: Array) -> Array:
    """Return the power of images at each scale, the same in all directions.

    One star shows about three independent values of each scale and direction. A grain
    that keeps them all fits that star, and not the next one.
    """
    ny, nx = images.shape[-2:]
    # Without a taper the edges of the frame put light of large scales into small ones.
    taper = [jnp.sin(jnp.pi * (jnp.arange(n) + 0.5) / n) for n in (ny, nx)]
    images = images * taper[0][:, None] * taper[1]
    shape = 2 * ny, 2 * nx
    power = jnp.mean(jnp.abs(jnp.fft.fft2(images, shape)) ** 2, axis=0)
    steps = [jnp.fft.fftfreq(n) for n in shape]
    ring = max(shape) * jnp.hypot(steps[0][:, None], steps[1])
    low = jnp.floor(ring).astype(int)
    up = ring - low
    sums = jnp.zeros((2, max(shape) + 1))
    each = jnp.stack([power, jnp.ones_like(power)])
    sums = sums.at[:, low].add(each * (1 - up)).at[:, low + 1].add(each * up)
    mean = sums[0] / jnp.maximum(sums[1], 1e-9)
    return mean[low] * (1 - up) + mean[low + 1] * up
