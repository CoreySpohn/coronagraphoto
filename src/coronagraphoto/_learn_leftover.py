"""Learn from the frames of a star how large each part of its leftover light is."""

import math
import warnings
from collections.abc import Iterable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.status import PIXEL_UNKNOWN, is_unknown, status_names
from jax import Array
from priorities import Gaussian
from skyscapes.light import sources

from coronagraphoto._leftover_light import LeftoverLight
from coronagraphoto.leftover import AbstractPart, Follows, Leftover, as_place
from coronagraphoto.observation import _response

_STRIDE = 1.2  # tol: algorithm, most that the logarithm of a number moves in one turn
_GAIN = 0.01  # tol: statistical, log density that is left to win when learning ends
_TOLD = 2.0  # tol: statistical, two standard deviations, as a loss of log density
_VAGUE = 3.0  # tol: physical, error of a logarithm, a factor of 20, that tells nothing
_PROBE = math.log(3)  # tol: algorithm, how far a number is moved to ask both sides
_NOTHING = 12.0  # tol: algorithm, a size over that of the light left, as a logarithm
_NUDGE = 0.05  # tol: algorithm, step of a logarithm for the change of a slope
_ROUNDS = 4
"""Climbs from places that are better than the end of the last one."""


def learn_leftover(
    joint,
    frames: Iterable,
    without: Iterable[tuple[float, float, float]] = (),
    *,
    turns: int = 40,
) -> tuple[Leftover, tuple[Array, ...]]:
    """Learn from frames how large each part of the leftover light is.

    The law says what else there is: noise, and the values that a fit would find. Give
    it all values of the star and of the optics as
    :class:`~coronagraphoto.visit.Shared` ones. Those of a fit take up a part of the
    leftover light, and what is left at the end of the fit holds less of it than a
    planet meets.

    It climbs to the numbers that make the frames most likely, in the logarithm of each.
    A turn takes the slopes of the log density, and the curvature that the frames have
    in the mean. At the end it asks both sides of each number, and none of it, and it
    looks at the curvature of the density itself. If one of these places is better, it
    climbs again from there. So a start that is far too small, or on the wrong side of a
    dip, is no end.

    **Whose frames.** The star's own say how large its leftover light is. Name the
    places of its known planets and of the one that is asked about in ``without``: their
    light must not be in the numbers that are to judge them. A law refuses a planet
    elsewhere in the same exposures. The pixels near such a place do not count. Side
    lights of a planet reach farther, so a point there also gets any brightness, with
    the colors of the star, and any small step from the place, for each star by itself.

    **A planet that nobody has named**, or a place that is off, makes the numbers larger
    and with them its own error and all others. So look at the frames, name what you
    see, at its place, and learn again.

    **What the numbers do not hold.** The light of a real star is no normal noise, and
    a planet beside it may still scatter by more than its error. Ask places where there
    is no planet.

    Args:
        joint: :class:`~coronagraphoto.visit.FrameLaw` of the exposures of one
            instrument, with a leftover to start from.
        frames: One record of every exposure of the law.
        without: Places ``(east, north, radius)`` in arcsec from the star whose light
            does not count, such as those of known planets, and of the one to be judged.
        turns: Most turns of each climb. A warning says if they were too few.

    Returns:
        told: The leftover of the law with the numbers that were learned. One that the
            frames do not need is next to nothing.
        errors: For each part, the standard deviation of the natural logarithm of each
            of its numbers, about its relative error. **Infinite for a number that the
            frames do not tell**: none of it, or a far larger one, is as likely within
            two standard deviations, or another number can take its place.
    """
    if len(joint.leftover) != 1:
        raise ValueError(
            f"this law has {len(joint.leftover)} groups of pixels. Learn from one "
            "detector and one leftover at a time"
        )
    if joint.leftover[0] is None:
        raise ValueError(
            "learning starts from a leftover with parts: give one to the law, such as "
            "Leftover(names, Speckles(0.01))"
        )
    data, status = joint.ordered(frames)
    places = tuple(map(as_place, without))
    if places:
        status = status | joint.near(places) * PIXEL_UNKNOWN
        joint = _with_free_points(joint, places)
    joint = joint.for_status(status)
    (light,) = joint.leftover
    if not np.any(~is_unknown(status | joint.pixels.status)):
        raise ValueError(
            "no pixel of these frames is good, by the status of the frames, that of "
            "the law and the places left out, so they tell nothing"
        )
    ask = _Question(joint.pixels, _with_free_limit(light), data, status)
    logs, errors = _learn(ask, turns)
    one = light.leftover
    told = replace(
        one,
        parts=_scaled_parts(one.parts, np.exp(logs)),
        learned_from=one.exposures,
        left_out=places,
    )
    return told, tuple(jnp.split(jnp.array(errors), _ends(one.parts)))


def _with_free_points(joint, places):
    """Return a law in which a point at each place beside each star has any brightness.

    Its unknowns are the brightness and what a step to the east and to the north adds.
    One of them is the light of the star, and that times a step of the radius. So the
    prior says nothing.
    """

    def columns(case):
        ready = case.ready(case.here())
        window = ready.start_s, ready.stop_s, ready.telescope.observer
        light = sources(ready.scene, ready.passband, *window).flux[0]

        def seen(place):
            image, _ = _response(ready, place, None, None, (), False)
            return image.weigh("node", light).data

        for *place, radius in places:
            place = jnp.array(place)
            yield seen(place)[..., None]
            yield radius * jax.jacfwd(seen)(place)

    each = [jnp.concatenate([*columns(case)], axis=-1) for case in joint.camera.cases]
    more, pixels, before = joint.arrange(each), joint.pixels, joint.pixels.belief
    count, known = more.shape[-1], len(before.names)
    # An exposure of no star of the leftover, number -1, has unknowns of its own too.
    stars = [star + 1 for star in joint.leftover[0].stars]
    whole = count * (max(stars) + 1)
    belief = Gaussian(
        before.names + tuple(f"left out:{i}" for i in range(whole)),
        jnp.concatenate((before.mean, jnp.zeros(whole))),
        jax.scipy.linalg.block_diag(before.root, jnp.eye(whole)),
    )
    reads = tuple(
        at + tuple(range(known + star * count, known + (star + 1) * count))
        for at, star in zip(pixels.reads, stars, strict=True)
    )
    pixels = replace(
        pixels,
        response=jnp.concatenate((pixels.response, more), axis=-1),
        belief=belief,
        reads=reads,
    )
    return replace(joint, pixels=pixels)


def _ends(parts) -> list[int]:
    """Return where the numbers of each part but the last end among all numbers."""
    return np.cumsum([part.count for part in parts])[:-1].tolist()


def _scaled_parts(parts, factors) -> tuple[AbstractPart, ...]:
    """Return parts with each number times its factor."""
    each = jnp.split(jnp.asarray(factors), _ends(parts))
    return tuple(part.scaled(mine) for part, mine in zip(parts, each, strict=True))


def _with_free_limit(light: LeftoverLight) -> LeftoverLight:
    """Return light whose limit cannot make a size likely, where pixels are alone.

    A limit is no size. It grows with the leftover, so a small one would look likely.
    """
    one = light.leftover
    if light.coupled or light.pointing_fixed:
        return light
    free = Follows("pointing", width=math.inf)
    limited = [each.what == "pointing" and each.width is None for each in one.follows]
    pairs = zip(one.follows, limited, strict=True)
    follows = tuple(free if held else each for each, held in pairs)
    return replace(light, leftover=replace(one, follows=follows))


class _Question(eqx.Module):
    """The log density of some records against the logarithm of a factor on each number.

    Attributes:
        pixels: The law of the records, with any leftover.
        light: What the exposures say about the leftover to start from.
        data, status: The records.
    """

    pixels: eqx.Module
    light: LeftoverLight
    data: Array
    status: Array

    def law(self, logs):
        """Return the law with other numbers."""
        light, one = self.light, self.light.leftover
        there = replace(one, parts=_scaled_parts(one.parts, jnp.exp(logs)))
        there = replace(light, leftover=there)
        if light.coupled and not light.pointing_fixed:
            # The limit stays as it is at the start, or a small size would look likely.
            sizes = [jnp.sum(x.patterns().size ** 2) for x in (light, there)]
            there = replace(there, limit_scale=jnp.sqrt(sizes[0] / sizes[1]))
        return replace(self.pixels, image=there.patterns())

    def score(self, logs):
        """Return the log density, and all that comes with it."""
        scored = self.law(logs).given(self.data, self.status)
        return scored.log_prob, scored

    @property
    def misfit(self) -> Array:
        """The records less what the law expects, zero where nothing is recorded."""
        known = ~is_unknown(self.status | self.pixels.status)
        return jnp.where(known, self.data - self.pixels.center, 0.0)


@eqx.filter_jit
def _value(ask, logs) -> Array:
    """Return the log density alone."""
    return ask.score(logs)[0]


@eqx.filter_jit
def _slope(ask, logs) -> Array:
    """Return the slope of the log density."""
    return jax.grad(lambda logs: ask.score(logs)[0])(logs)


@eqx.filter_jit
def _score_gradient_information(ask, logs) -> tuple[Array, Array, Array, Array]:
    """Return the log density, its slope, the information in the mean and the status.

    The information is the mean of what the frames have and what the law expects of
    them, half of ``(dS a) . P (dS a)`` with ``P`` the inverse covariance of the data
    and ``a = P (data - mean)``. It needs no more than one solve for each number.
    """
    (value, scored), slope = jax.value_and_grad(ask.score, has_aux=True)(logs)
    solved = scored.solve(ask.misfit[..., None])
    moves = jax.jacfwd(lambda logs: ask.law(logs).covary_image(solved)[..., 0])(logs)
    known = ~is_unknown(ask.status | ask.pixels.status)
    moves = jnp.where(known[..., None], moves, 0.0)
    curve = 0.5 * jnp.einsum("eyxi,eyxj->ij", moves, scored.solve(moves))
    return value, slope, curve, scored.status


@eqx.filter_jit
def _natural(ask) -> Array:
    """Return the logarithm of the factor that makes each part all that is left."""
    left = jnp.sum(ask.misfit**2)
    known = ~is_unknown(ask.status | ask.pixels.status)
    _, ny, nx = known.shape
    one, logs = ask.light.leftover, []
    for part, grain in zip(one.parts, ask.light.grains, strict=True):
        leftover = replace(one, parts=(part,))
        size = replace(ask.light, leftover=leftover, grains=(grain,)).patterns().size
        top, left_rim = (size.shape[1] - ny) // 2, (size.shape[2] - nx) // 2
        size = size[:, top : top + ny, left_rim : left_rim + nx]
        full = jnp.sum(jnp.where(known, size, 0.0) ** 2)
        factor = jnp.where(full > 0, left / jnp.where(full > 0, full, 1.0), 1.0)
        logs.append(jnp.full(part.count, 0.5 * jnp.log(factor)))
    return jnp.concatenate(logs)


def _climb(ask, logs, turns) -> tuple[np.ndarray, float, bool]:
    """Climb from some numbers, and return where it ends, and whether it settled."""

    def look(logs):
        value, slope, curve, words = _score_gradient_information(ask, jnp.array(logs))
        return float(value), np.asarray(slope), np.asarray(curve), int(words)

    value, slope, curve, words = look(logs)
    if not np.isfinite(value):
        raise ValueError(
            f"the law refuses these frames at the numbers to start from: "
            f"{', '.join(status_names(words)) or value}"
        )
    for _ in range(turns):
        sizes, ways = np.linalg.eigh(curve)
        sizes = np.maximum(sizes, 1.0)  # frames that say little move a number little
        along = ways.T @ slope
        if np.sum(along**2 / sizes) < 2 * _GAIN:
            return logs, value, True
        step = ways @ (along / sizes)
        step *= min(1.0, _STRIDE / np.max(np.abs(step)))
        for _ in range(8):
            new = look(logs + step)
            if new[0] > value:
                break
            step /= 3
        else:  # rounding hides what is left to win
            return logs, value, False
        logs, (value, slope, curve, _) = logs + step, new
    return logs, value, False


def _learn(ask, turns) -> tuple[np.ndarray, np.ndarray]:
    """Return the logarithm of the factor on each number, and the error of each."""
    natural = np.asarray(_natural(ask))
    none = natural - _NOTHING
    logs, settled = np.zeros(len(natural)), False

    def at(i, value, logs):
        return np.where(np.arange(len(logs)) == i, value, logs)

    for _ in range(_ROUNDS):
        logs, value, settled = _climb(ask, logs, turns)
        tried = {}

        def value_at(place, tried=tried):
            tried[tuple(place)] = found = float(_value(ask, jnp.array(place)))
            return found if np.isfinite(found) else -np.inf

        told = np.zeros(len(logs), bool)
        for i in range(len(logs)):
            low = value - value_at(at(i, min(none[i], logs[i] - _PROBE), logs))
            for up in (_PROBE, 2 * _PROBE):
                high = value - value_at(at(i, logs[i] + up, logs))
                if not 0 <= high < _TOLD:
                    break
            value_at(at(i, logs[i] - _PROBE, logs))
            told[i] = low > _TOLD and high > _TOLD
            if low < _TOLD:  # it may be larger, and not only somewhat
                for less in (0.0, 1.0, 2.0, 3.0):
                    value_at(at(i, natural[i] - less, logs))
        curve = _curvature(ask, logs)
        sizes, ways = np.linalg.eigh(curve)
        if sizes[0] < -_GAIN:
            for way in (ways[:, 0], -ways[:, 0]):
                for far in (0.3, _PROBE):
                    value_at(logs + far * way)
        best = max(tried, key=lambda place: np.nan_to_num(tried[place], nan=-np.inf))
        if not tried[best] > value + _GAIN:
            break
        logs, settled = np.array(best), False
    if not settled:
        warnings.warn(
            "the numbers of the leftover light have not settled: the log density still "
            f"rises. Start again from the ones returned, with more than {turns} turns, "
            "or in 64 bits",
            stacklevel=3,
        )
    errors = np.sqrt(ways**2 @ (1 / np.maximum(sizes, 1e-12)))
    return logs, np.where(told & (errors < _VAGUE), errors, np.inf)


def _curvature(ask, logs) -> np.ndarray:
    """Return how the log density falls to all sides, from its slopes nearby."""
    steps = _NUDGE * np.eye(len(logs))
    ends = [
        np.stack([_slope(ask, jnp.array(logs + sign * step)) for step in steps])
        for sign in (-1, 1)
    ]
    curve = (ends[0] - ends[1]) / (2 * _NUDGE)
    return (curve + curve.T) / 2
