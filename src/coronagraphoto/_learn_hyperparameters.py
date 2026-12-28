"""Learn from the frames of a star how large the errors are that nobody can name."""

import math
import warnings
from collections.abc import Iterable
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from hwoutils.status import PIXEL_UNKNOWN, is_unknown, status_names
from jax import Array
from optixstuff.wavefront_error_map import WavefrontErrorMap
from priorities import Gaussian
from skyscapes.light import sources

from coronagraphoto._leftover_light import (
    LeftoverLight,
    _lod_arcsec,
    fills,
    reach_lod,
)
from coronagraphoto.leftover import AbstractPart, Follows, Leftover, as_place
from coronagraphoto.observation import _response

_STRIDE = 1.2  # tol: algorithm, most that the logarithm of a number moves in one turn
_GAIN = 0.01  # tol: statistical, log density that is left to win when learning ends
_TOLD = 2.0  # tol: statistical, two standard deviations, as a loss of log density
_VAGUE = 3.0  # tol: physical, error of a logarithm, a factor of 20, that tells nothing
_PROBE = math.log(3)  # tol: algorithm, how far a number is moved to ask both sides
_NOTHING = 12.0  # tol: algorithm, a size over that of the light left, as a logarithm
_NUDGE = 0.05  # tol: algorithm, step of a logarithm for the change of a slope
_SIZES = "path", "amplitude"  # the errors of a mirror, in the order of its ripples
_ROUNDED = 1e-9  # tol: algorithm, rounding of a prior that is one
_BEYOND = 10  # tol: physical, waves beyond the window whose light still counts
_SAME = 0.1  # tol: physical, lambda/D within which two places are one
_ROUNDS = 4
"""Climbs from places that are better than the end of the last one."""


class Learned(eqx.Module):
    """What the frames of a star say about the numbers of their law.

    Attributes:
        leftover: The leftover of the law with the numbers that were learned, or None
            for a law without one. A part that the frames do not need is next to
            nothing.
        wavefront_error: The mirror of the law under the statistic that was learned, or
            None if its errors are no unknown of the law. Its path and amplitude are
            those of the law.
        moved: How far each number has moved, by name: the natural logarithm of the
            factor on a size, and what was added to a slope. ``"leftover.parts[0]"`` has
            all numbers of the first part, and ``"wavefront_error.path"`` that of the
            rms of the path.
        errors: Standard deviation of each of these, by the same names. For a size it is
            about its relative error. A size is the most probable one, and that lies low
            on average, by 0.4 of this error over 1500 frames of 121 pixels each. The
            error covers it. **Infinite for a number that the frames do not
            tell**: none of it, or a far larger one, is as likely within two standard
            deviations, or another number can take its place.
    """

    leftover: Leftover | None
    wavefront_error: WavefrontErrorMap | None
    moved: dict[str, Array]
    errors: dict[str, Array]


def learn_hyperparameters(
    joint,
    frames: Iterable,
    without: Iterable[tuple[float, float, float]] = (),
    *,
    turns: int = 40,
) -> Learned:
    """Learn how large the errors are that nobody can name, from the frames themselves.

    The law says what is unknown: the errors of the mirror, the leftover light, and the
    values that a fit would find. This finds the numbers that say how large those errors
    are: of the statistic of ``Telescope.wavefront_error``, if its ``ripples`` are a
    :class:`~coronagraphoto.visit.Shared` value, and of each part of the leftover.
    Give the law all values of the star and of the optics as shared ones. Those of a fit
    take up a part of the light, and what is left at its end holds less of it than a
    planet meets.

    It climbs to the numbers that make the frames most likely, with all unknowns of the
    law integrated out. A turn takes the slopes of the log density, and the curvature
    that the frames have in the mean. At the end it asks both sides of each number, and
    none of it, and it looks at the curvature of the density itself. If one of these
    places is better, it climbs again from there. So a start that is far too small, or
    on the wrong side of a dip, is no end.

    **The errors of the mirror are a line** about those that stand in the model. So find
    the most likely mirror first and learn about it, and find it again with the numbers
    that were learned, until neither moves:
    ``photomancy.records.learn_hyperparameters`` does all of this for a fit.

    **Whose frames.** The star's own say how large these errors are, if the light of its
    planets is no part of them. A planet of the scene gets any brightness here, and any
    small step from its place, whatever the model says of it. The same is done for each
    place in ``without``, and there the near pixels do not count either. Name there what
    you see and do not want to model. A law of the same exposures refuses a planet at
    any other place later: put it into the scene, and learn again.

    **A planet that nobody has named** makes the numbers larger, and with them its own
    error and all others. In trials on 16 drawn mirrors of each of two kinds this did
    little up to 10 times its quoted error. A planet of 30 came out too bright by half
    an error to more than one, with errors a third larger, and one of 100 made false
    planets elsewhere.

    **What the numbers do not hold.** The leftover light of a real star is no normal
    noise, and a planet beside it may still scatter by more than its error. Ask places
    where there is no planet.

    Args:
        joint: :class:`~coronagraphoto.visit.FrameLaw` of exposures on one detector.
        frames: One record of every exposure of the law.
        without: Places ``(east, north, radius)`` in arcsec from the star whose light
            does not count.
        turns: Most turns of each climb. A warning says if they were too few.

    Returns:
        The leftover and the mirror with the numbers that were learned, and the error of
        each number.
    """
    if len(joint.leftover) != 1:
        raise ValueError(
            f"this law has {len(joint.leftover)} groups of pixels. Learn from one "
            "detector and one leftover at a time"
        )
    (light,), mirror = joint.leftover, _mirror_of(joint)
    if light is None and mirror is None:
        raise ValueError(
            "nothing to learn: give the law a leftover with parts to start from, such "
            "as Leftover(names, Speckles(0.01)), or make the ripples of "
            "Telescope.wavefront_error an unknown of it, with a standard deviation of 1"
        )
    data, status = joint.ordered(frames)
    places = tuple(map(as_place, without))
    if places:
        status = status | joint.near(places) * PIXEL_UNKNOWN
    joint, planets = _with_free_points(joint, places)
    joint = joint.for_status(status)
    (light,) = joint.leftover
    if not np.any(~is_unknown(status | joint.pixels.status)):
        raise ValueError(
            "no pixel of these frames is good, by the status of the frames, that of "
            "the law and the places left out, so they tell nothing"
        )
    light = None if light is None else _with_free_limit(light)
    ask = _Question(joint.pixels, light, mirror, data, status)
    logs, errors = _learn(ask, turns)
    of_parts = ask.count
    whose = dict(learned_from=joint.exposures, left_out=places + planets)
    leftover = None
    if light is not None:
        leftover = joint.leftover[0].leftover
        parts = _scaled_parts(leftover.parts, np.exp(logs[:of_parts]))
        leftover = replace(leftover, parts=parts, **whose)
    found = None
    if mirror is not None:
        found = mirror.errors.under(mirror.statistic(logs[of_parts:]))
        found = replace(found, **whose)
    return Learned(leftover, found, ask.by_name(logs), ask.by_name(errors))


def _mirror_of(joint) -> "_Mirror | None":
    """Return the errors of the mirror, if they are an unknown of the law."""
    case = joint.camera.cases[0]
    if (at := case.ripples()) is None:
        return None
    errors = case.parts[1].wavefront_error
    mine = np.array(joint.pixels.reads[0])[at]
    prior = joint.pixels.belief
    if is_concrete(prior):
        root = np.asarray(prior.root)
        alone = np.zeros((len(mine), len(root)))
        alone[np.arange(len(mine)), mine] = 1.0
        apart = np.max(np.abs(root[mine] @ root.T - alone))
        if np.any(np.asarray(prior.mean)[mine]) or apart > _ROUNDED:
            raise ValueError(
                "the ripples of Telescope.wavefront_error count in units of the "
                "standard deviations that their statistic says, and that is what is "
                "learned here. So their prior is standard normal, Normal(0.0, 1.0), "
                "and no other frames have been scored"
            )
    sizes = errors.deviations
    if is_concrete(sizes) and not np.all(np.any(np.asarray(sizes) > 0, axis=1)):
        raise ValueError(
            "the errors of the mirror have an unknown path and an unknown amplitude, "
            "and their statistic gives no power to one of them, which no factor "
            "changes. Start from some, or lay the ripples with path_only=True"
        )
    _warn_of_waves_left_out(errors, case)
    return _Mirror(errors, tuple(mine.tolist()))


def _warn_of_waves_left_out(errors, case) -> None:
    """Say it if errors that have no ripple send light into the window."""
    ready = case.ready(case.here())
    # The last ripples stand for all errors up to their number of waves. Less than an
    # eighth of a wave more is the edge of a statistic, and holds next to nothing.
    beyond = errors.waves + 0.25 * (np.arange(4 * _BEYOND) + 0.5)
    power = errors.statistic.at(jnp.asarray(beyond / errors.diameter_m))
    power = jnp.stack(power[: len(errors.ripples)])
    sizes = jnp.broadcast_to(errors.deviations[:, None], errors.ripples.shape)
    if not is_concrete((power, sizes, _lod_arcsec(ready))):
        return
    with jax.ensure_compile_time_eval():
        reach = float(reach_lod(ready))
        whole = bool(fills(errors, sizes, reach))
    if not np.any(np.asarray(power)):
        if not whole:
            warnings.warn(
                "the statistic of the mirror has errors that end inside the window, "
                f"which reaches {reach:.1f} lambda/D from the star. Farther out "
                "the law takes every speckle for something else, and errors of single "
                "pixels can hide it. End the statistic (cycles_per_m) beyond the "
                "window, unless this mirror has no such errors",
                stacklevel=4,
            )
    elif errors.waves + 1 <= reach + _BEYOND:
        warnings.warn(
            f"the ripples of the mirror end at {errors.waves} waves, its statistic "
            f"goes on, and the window reaches {reach:.1f} lambda/D from the star. "
            "Errors a little beyond the window still send light into it, which nothing "
            "in this law holds. Then the error of a planet comes out too small, and "
            f"the misfits need not show it. Take waves={math.ceil(reach) + _BEYOND}, "
            "or end the statistic (cycles_per_m) where the errors end",
            stacklevel=4,
        )


class _Mirror(eqx.Module):
    """The errors of the mirror in a law, and where they are among its unknowns."""

    errors: WavefrontErrorMap
    at: tuple[int, ...] = eqx.field(static=True)

    def statistic(self, logs):
        """Return the statistic with its numbers moved."""
        moved = dict(zip(self.errors.numbers, logs, strict=True))
        return self.errors.statistic.moved(**moved)

    def spread(self, belief: Gaussian, logs) -> Gaussian:
        """Return the belief about all unknowns with these errors of another size.

        The unknowns stay in the units of the law, so its slopes stay too.
        """
        there = replace(self.errors, statistic=self.statistic(logs))
        old, new = self.errors.deviations, there.deviations
        ratio = jnp.where(old > 0, new / jnp.where(old > 0, old, 1.0), 0.0)
        each = jnp.broadcast_to(ratio[:, None], self.errors.ripples.shape)
        factor = jnp.ones(len(belief.mean)).at[np.array(self.at)].set(each.ravel())
        return replace(belief, root=factor[:, None] * belief.root)


def _with_free_points(joint, places):
    """Return a law in which some points beside each star have any brightness.

    These are the ``places``, and the planets of the scene. Its unknowns are the
    brightness of each and what a step to the east and to the north adds. One of them is
    the light of the star, and that times a step of the radius. So the prior says
    nothing.

    Returns:
        The law, and the places of the planets with a radius of one lambda/D.
    """
    cases, planets = joint.camera.cases, []

    def seen_from(case):
        ready = case.ready(case.here())
        window = ready.start_s, ready.stop_s, ready.telescope.observer
        light = sources(ready.scene, ready.passband, *window)

        def seen(place):
            image, _ = _response(ready, place, None, None, (), False)
            return image.weigh("node", light.flux[0]).data

        points = [(jnp.array(place), r, True) for *place, r in places]
        wide = _lod_arcsec(ready)
        for i in range(1, 1 + ready.scene.n_planets):
            place = light.offset_arcsec[i] - light.offset_arcsec[0]
            points.append((place, wide, light.present[i]))
            east, north, radius = *map(float, place), float(wide)
            # It moves a little from one exposure to the next, and is written down once.
            new = all(
                math.hypot(east - e, north - n) > _SAME * r for e, n, r in planets
            )
            if bool(light.present[i]) and new:
                planets.append(as_place((east, north, radius)))
        for place, radius, present in points:
            yield present * seen(place)[..., None]
            yield present * radius * jax.jacfwd(seen)(place)

    each = [[*seen_from(case)] for case in cases]
    if not any(each):
        return joint, ()
    each = [jnp.concatenate(some, axis=-1) if some else None for some in each]
    count = max(0 if one is None else one.shape[-1] for one in each)
    shape = next(one.shape[:2] for one in each if one is not None)
    each = [jnp.zeros((*shape, 0)) if one is None else one for one in each]
    each = [jnp.pad(one, ((0, 0), (0, 0), (0, count - one.shape[-1]))) for one in each]
    more, pixels, before = joint.arrange(each), joint.pixels, joint.pixels.belief
    known, stars = len(before.names), _stars_of(cases)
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
    return replace(joint, pixels=pixels), tuple(planets)


def _stars_of(cases) -> list[int]:
    """Return the number of the star that each exposure sees."""
    scenes, stars = [], []
    for case in cases:
        mine = case.parts[0]
        for i, other in enumerate(scenes):
            if other is mine or bool(eqx.tree_equal(other, mine)):
                stars.append(i)
                break
        else:
            stars.append(len(scenes))
            scenes.append(mine)
    return stars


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
    """The log density of some records against how far each number moves.

    First come the numbers of the parts of the leftover, as the logarithm of a factor on
    each, and then those of the statistic of the mirror.

    Attributes:
        pixels: The law of the records, with any leftover.
        light: What the exposures say about the leftover to start from, or None.
        mirror: The errors of the mirror, or None.
        data, status: The records.
    """

    pixels: eqx.Module
    light: LeftoverLight | None
    mirror: _Mirror | None
    data: Array
    status: Array

    @property
    def count(self) -> int:
        """How many numbers the parts of the leftover have."""
        if self.light is None:
            return 0
        return sum(part.count for part in self.light.leftover.parts)

    @property
    def sizes(self) -> np.ndarray:
        """Which numbers are sizes. The others are slopes."""
        sizes = np.ones(self.count, bool)
        if self.mirror is None:
            return sizes
        mine = [name in _SIZES for name in self.mirror.errors.numbers]
        return np.concatenate((sizes, mine))

    def by_name(self, values) -> dict[str, Array]:
        """Return one value for each number, by the name of its part."""
        out, values = {}, jnp.asarray(values)
        if self.light is not None:
            parts = self.light.leftover.parts
            each = jnp.split(values[: self.count], _ends(parts))
            out = {f"leftover.parts[{i}]": one for i, one in enumerate(each)}
        if self.mirror is not None:
            for name, one in zip(
                self.mirror.errors.numbers, values[self.count :], strict=True
            ):
                out[f"wavefront_error.{name}"] = one
        return out

    def law(self, logs):
        """Return the law with other numbers."""
        pixels = self.pixels
        if self.mirror is not None:
            belief = self.mirror.spread(pixels.belief, logs[self.count :])
            pixels = replace(pixels, belief=belief)
        if self.light is None:
            return pixels
        light, one = self.light, self.light.leftover
        there = replace(
            one, parts=_scaled_parts(one.parts, jnp.exp(logs[: self.count]))
        )
        there = replace(light, leftover=there)
        if light.coupled and not light.pointing_fixed:
            # The limit stays as it is at the start, or a small size would look likely.
            sizes = [jnp.sum(x.patterns().size ** 2) for x in (light, there)]
            there = replace(there, limit_scale=jnp.sqrt(sizes[0] / sizes[1]))
        return replace(pixels, image=there.patterns())

    def covary(self, logs, images) -> Array:
        """Apply the covariance of all that the numbers say to images, ``(E, y, x)``."""
        law, total = self.law(logs), 0.0
        if self.light is not None:
            total = law.covary_image(images[..., None])[..., 0]
        if self.mirror is not None:
            at, root = np.array(law.reads), law.belief.root
            slopes = jnp.where(self.known[..., None], law.response, 0.0)
            pulled = jnp.einsum("eyxk,eyx->ek", slopes, images)
            pulled = jnp.zeros(len(root)).at[at].add(pulled)
            pushed = (root @ (root.T @ pulled))[at]
            total = total + jnp.einsum("eyxk,ek->eyx", slopes, pushed)
        return total

    def score(self, logs):
        """Return the log density, and all that comes with it."""
        scored = self.law(logs).given(self.data, self.status)
        return scored.log_prob, scored

    @property
    def known(self) -> Array:
        """Which pixels count."""
        return ~is_unknown(self.status | self.pixels.status)

    @property
    def misfit(self) -> Array:
        """The records less what the law expects, zero where nothing is recorded."""
        return jnp.where(self.known, self.data - self.pixels.center, 0.0)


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
    solved = scored.solve(ask.misfit[..., None])[..., 0]
    moves = jax.jacfwd(lambda logs: ask.covary(logs, solved))(logs)
    moves = jnp.where(ask.known[..., None], moves, 0.0)
    curve = 0.5 * jnp.einsum("eyxi,eyxj->ij", moves, scored.solve(moves))
    return value, slope, curve, scored.status


@eqx.filter_jit
def _natural(ask) -> Array:
    """Return the logarithm of the factor that makes each size all that is left.

    What is no size, such as a slope, stays where it is.
    """
    left, logs = jnp.sum(ask.misfit**2), []

    def alone(full):
        some = full > 0
        factor = jnp.where(some, left / jnp.where(some, full, 1.0), 1.0)
        return 0.5 * jnp.log(factor)

    if ask.light is not None:
        logs += _natural_of_parts(ask, alone)
    if ask.mirror is not None:
        slopes = jnp.where(ask.known[..., None], ask.pixels.response, 0.0)
        light = jnp.zeros(len(ask.pixels.belief.names))
        light = light.at[np.array(ask.pixels.reads)].add(jnp.sum(slopes**2, (1, 2)))
        light = light[np.array(ask.mirror.at)].reshape(ask.mirror.errors.ripples.shape)
        sizes = dict(zip(_SIZES, light, strict=False))
        logs.append(
            jnp.stack(
                [
                    alone(jnp.sum(sizes[name])) if name in sizes else jnp.zeros(())
                    for name in ask.mirror.errors.numbers
                ]
            )
        )
    return jnp.concatenate(logs)


def _natural_of_parts(ask, alone) -> list[Array]:
    """Return what :func:`_natural` gives for each part of the leftover."""
    known, logs = ask.known, []
    _, ny, nx = known.shape
    one = ask.light.leftover
    for part, grain in zip(one.parts, ask.light.grains, strict=True):
        leftover = replace(one, parts=(part,))
        size = replace(ask.light, leftover=leftover, grains=(grain,)).patterns().size
        top, left_rim = (size.shape[1] - ny) // 2, (size.shape[2] - nx) // 2
        size = size[:, top : top + ny, left_rim : left_rim + nx]
        full = jnp.sum(jnp.where(known, size, 0.0) ** 2)
        logs.append(jnp.full(part.count, alone(full)))
    return logs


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
    # A slope that is not there is no error that is not there.
    none = np.where(ask.sizes, natural - _NOTHING, np.inf)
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
            "the numbers that are learned have not settled: the log density still "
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
