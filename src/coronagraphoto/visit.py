"""The probability of all frames of a visit together, given a sky and an observatory.

Exposures share unknowns: a wavefront that drifts from one into the next, values of the
model that are only known to some width, and starlight that the optics do not predict.
:func:`law` integrates all of them out at once. For exposure ``e`` the record is

``y[e] = m[e] + G[e] @ t + J[e] @ d[e] + K @ (s[e] * i) + noise[e]``

- ``m`` is the mean record at the **point of expansion**: the values that stand in the
  sky and the observatory, and the motion of the wavefront that was predicted before any
  data. It is an average over what the drift may do, because light is quadratic in the
  wavefront and a drift adds starlight on average.
- ``t`` are departures of the :class:`Shared` values, and ``d`` those of the mean
  wavefront in each window. ``G`` and ``J`` are derivatives of the camera.
- ``i`` is a :class:`StarImage`, one unknown per pixel, and ``s`` the starlight.
  ``K`` couples neighboring pixels.

**Where it fails.** The record is a straight line in the unknowns, and light is not. For
a drift ``d`` of a mode the line misses ``c * (d**2 - var(d))``, with the leak ``c`` of
that mode per nm squared. This averages to zero but adds scatter that the law does not
quote. In frames of a toy coronagraph with 36 nm of static error and a quiet detector,
two modes that drifted by 5 nm each left the quoted error of a planet right to 1
percent. At 10 nm it was 4 percent too small, at 14 nm 20, and at 20 nm a factor of two.
With noise that made the error four times larger, 20 nm did no harm. ``J`` holds for the
static wavefront of the optics. Static light that only a :class:`StarImage` covers
interferes with the drift too, and the law does not know that.

A sequence may be scored in parts. A :class:`State` carries over what is needed, and
then two calls give what one gives::

    state = settled(sky, observatory, shared)
    scored, state = law(sky, observatory, first, state).given(frames)
    scored, state = law(sky, observatory, second, state).given(more_frames)
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf
from hwoutils.numerics import roundoff
from hwoutils.status import is_unknown
from jax import Array
from jax.typing import ArrayLike
from optixstuff.light import Image, Wavefront
from priorities import Gaussian, GridNoise, Process, Scored, SetLaw
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, Frame, PreparedExposure, prepare
from coronagraphoto.observation import COMPONENTS, collect, read
from coronagraphoto.observatory import Observatory

__all__ = [
    "FrameLaw",
    "Shared",
    "StarImage",
    "State",
    "law",
    "settled",
    "simulate",
]


class Shared(eqx.Module):
    """A value of the sky or the observatory that is known to some width only.

    The exposures that read it share one departure from the value that stands there. It
    may be a value of a setting, and then the exposures with that setting read it::

        Shared("dust", lambda sky, _: sky["a"].disk.flux_scale, sd=0.2)

    Attributes:
        name: Its name in a belief. An array gives ``name[0]``, ``name[1]`` and so on.
        where: Picks one array, from the sky and the observatory.
        sd: Standard deviation, in the unit of the array and broadcast to its shape.
    """

    name: str = eqx.field(static=True)
    where: Callable[[Mapping[str, Scene], Observatory], Array] = eqx.field(static=True)
    sd: Array = eqx.field(converter=as_float_leaf)


class StarImage(eqx.Module):
    """Starlight that the optics do not predict, one unknown per pixel.

    It has one pattern on the detector in all the exposures named here, and follows the
    starlight of each. They may turn the telescope or point at a reference star, but
    have to use one instrument. They are scored in one call, which integrates the image
    out. After a change that makes new speckles, name the exposures in another image.

    Attributes:
        exposures: Identities of all exposures that share it.
        sd: Standard deviation of a pixel per electron of starlight at the pupil: a
            number, or a map on the ``charge_grid`` of the detector, before neighboring
            pixels couple. For a ramp it counts the electrons that the slope reports.
    """

    exposures: tuple[str, ...] = eqx.field(static=True)
    sd: Array = eqx.field(converter=as_float_leaf)

    def __init__(self, exposures: Iterable[str], sd: ArrayLike):
        """Name the exposures that share the image, and its size."""
        if isinstance(exposures, str):
            raise TypeError(f"exposures must be a list of names, got {exposures!r}")
        self.exposures, self.sd = tuple(exposures), as_float_leaf(sd)


def _as_square(belief: Gaussian) -> Gaussian:
    """Give a root as many columns as rows, so that states can replace each other."""
    rows, columns = belief.root.shape
    if columns >= rows:
        return belief.select(belief.names)
    root = jnp.pad(belief.root, ((0, 0), (0, rows - columns)))
    return Gaussian(belief.names, belief.mean, root)


class State(eqx.Module):
    """What an observatory hands on from one exposure to the next.

    Attributes:
        clock_s: Time up to which it holds, in seconds from ``epoch``.
        epoch: Day zero of the scenes seen so far, or None before the first exposure.
        predicted: The drifting modes at that time as they were predicted **without any
            data**, in nm. The next law is expanded about its mean, and averages over
            its width.
        belief: What is known now, data included: the shared values and the drifting
            modes. These are values and not departures, so they stay right when the
            point of expansion moves.
        shared: The shared values.
    """

    clock_s: Array = eqx.field(converter=as_float_leaf)
    epoch: Epoch | None = eqx.field(static=True)
    predicted: Gaussian = eqx.field(converter=_as_square)
    belief: Gaussian = eqx.field(converter=_as_square)
    shared: tuple[Shared, ...]

    def expanded_about(self, found: "State") -> "State":
        """Return this state with a law to be expanded about the drift found later on.

        For data that find the drift far from its prediction. Score the same frames once
        more from here, until what they find stays where it is::

            scored, found = law(sky, observatory, first, state).given(frames)
            again = state.expanded_about(found)
            scored, found = law(sky, observatory, first, again).given(frames)

        The belief does not change, so no frame counts twice. Do not only move the
        point for the frames that follow: the drift found by a law that is expanded in
        the wrong place is wrong as well. It is right for a drift that is slow against
        the call, because ``found`` holds at its end. The point now depends on the data.
        In a comparison of models, take one point for all of them.

        Args:
            found: The state after those frames.
        """
        return replace(self, predicted=found.belief.select(self.predicted.names))


def _values(sky, observatory, shared) -> list[Array]:
    """Return the present value of each shared array."""
    values = [one.where(sky, observatory) for one in shared]
    for one, value in zip(shared, values, strict=True):
        if not eqx.is_inexact_array(value):
            raise TypeError(f"{one.name!r} must pick one array of real numbers")
    return values


def _drift_of(telescope) -> Process:
    """Return the drift, without any modes for a telescope that holds still."""
    return telescope.drift or Process((), jnp.zeros(0), jnp.zeros(0))


def settled(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    shared: Iterable[Shared] = (),
    clock_s: ArrayLike = 0.0,
) -> State:
    """Return the state of an observatory that nobody has touched for a long time.

    The present values are the centers of the priors. A fit that tries other values
    calls this once before it starts, and passes the same state with every trial.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        shared: Values that are known to some width only.
        clock_s: A time before the first exposure, in seconds from the scenes' epoch.

    Returns:
        The state.
    """
    shared, drift = tuple(shared), _drift_of(observatory.telescope)
    names, mean, sd = [], [], []
    for one, value in zip(shared, _values(sky, observatory, shared), strict=True):
        several = range(value.size) if value.ndim else ()
        names += [f"{one.name}[{i}]" for i in several] or [one.name]
        mean.append(value.ravel())
        sd.append(jnp.broadcast_to(one.sd, value.shape).ravel())
    still = drift.stationary()
    root = jnp.diag(jnp.concatenate((*sd, drift.sigma)))
    belief = Gaussian(
        (*names, *drift.names), jnp.concatenate((*mean, still.mean)), root
    )
    return State(clock_s, None, still, belief, shared)


class FrameLaw(eqx.Module):
    """The joint law of the records of some exposures.

    Attributes:
        pixels: The law of the data ``(exposure, y, x)``. Its unknowns are departures
            from the point of expansion. Those of the window of exposure ``i`` are
            called ``"i:mode"``, by its place in the call.
        charge: Mean charge of each exposure on ``detector.charge_grid``, without the
            dark charge. Pass it to the next :func:`law` to hold the noise there.
        exposures: Identities of the exposures.
        before: The state that came in.
        after: The state at the end if nothing is learned from the records: the clock
            and the slews have gone on.
        point: Value of each entry of ``after.belief`` at the point of expansion.
    """

    pixels: SetLaw
    charge: Array
    exposures: tuple[str, ...] = eqx.field(static=True)
    before: State
    after: State
    point: Array

    def _state(self, belief: Gaussian) -> State:
        """Return the state at the end for a belief about the unknowns of ``pixels``."""
        names = self.after.belief.names
        n = len(names)  # they come first
        values = Gaussian(names, belief.mean[:n] + self.point, belief.root[:n])
        return replace(self.after, belief=values)

    def sample(self, key: Array) -> tuple[tuple[Frame, ...], State]:
        """Draw one record of every exposure, from the law and not from the camera.

        Args:
            key: PRNG key.

        Returns:
            The records, and the state in which the shared values and the drift are
            known to be the ones drawn. The next law draws on from there.
        """
        data, known = _draw(self.pixels, key)
        frames = map(Frame, self.exposures, data, self.pixels.status)
        return tuple(frames), self._state(known)

    def given(self, frames: Iterable[Frame]) -> tuple[Scored, State]:
        """Score one record of every exposure, and learn from them.

        **A refused score** changes nothing: the state is the one that came in, and
        ``Scored.status`` says why. A later exposure can be scored from it. If a slew
        of the refused exposures still matters, go on from ``after``.

        Args:
            frames: The records, in any order.

        Returns:
            The score of ``pixels``, and the state after these data.
        """
        frames = tuple(frames)
        by_name = {frame.exposure: frame for frame in frames}
        if len(by_name) < len(frames) or set(by_name) != set(self.exposures):
            raise ValueError(
                f"this law needs one frame of each of {list(self.exposures)}, and got "
                f"{[frame.exposure for frame in frames]}"
            )
        ordered = [by_name[name] for name in self.exposures]
        data, status = (
            jnp.stack([getattr(frame, field) for frame in ordered])
            for field in ("data", "status")
        )
        scored = _score(self.pixels, data, status)
        refused = is_unknown(scored.status)
        state = jax.tree.map(
            lambda old, new: jnp.where(refused, old, new),
            self.before,
            self._state(scored.belief),
        )
        return scored, state


@eqx.filter_jit
def _score(pixels: SetLaw, data, status) -> Scored:
    return pixels.given(data, status)


@eqx.filter_jit
def _draw(pixels: SetLaw, key) -> tuple[Array, Gaussian]:
    """Draw data, and return the unknowns that they were drawn with as a known value."""
    first, second = jax.random.split(key)
    drawn = pixels.belief.sample(first)
    known = Gaussian(pixels.belief.names, drawn, jnp.zeros((drawn.size, 0)))
    return eqx.tree_at(lambda p: p.belief, pixels, known).sample(second), known


@eqx.filter_jit
def _forecast(drift: Process, clock_s, predicted, belief, windows):
    """Carry the drift through the windows, once without data and once as believed.

    Each window is a start, a stop, the most by which it may overlap the one before, and
    the kick of a slew at its start, or None.

    Returns:
        The wavefront of each window: its mean, and a root of the scatter about it. Then
        the modes at the end without data, the values of the modes and of the window
        means at the point of expansion, and the belief about all.
    """
    modes, kept = drift.names, belief.names
    wavefronts = []

    def wait(state, gap_s, kick):
        waited = drift.advance(state, gap_s, 0.0, "wait")
        rows = np.s_[: len(state.names)]
        state = Gaussian(state.names, waited.mean[rows], waited.root[rows])
        return state if kick is None else drift.kick(state, kick)

    for i, (start_s, stop_s, slack_s, kick) in enumerate(windows):
        gap_s = eqx.error_if(
            start_s - clock_s,
            start_s < clock_s - slack_s,
            "an exposure starts before the light of the one before it has ended",
        )
        gap_s = jnp.where(gap_s > 0, gap_s, 0.0)
        predicted, belief = (wait(x, gap_s, kick) for x in (predicted, belief))
        length_s, clock_s = stop_s - start_s, stop_s
        inside = drift.spread(predicted, length_s)
        predicted, belief = (
            drift.advance(x, 0.0, length_s, str(i)) for x in (predicted, belief)
        )
        window = predicted.select([f"{i}:{name}" for name in modes])
        # The scatter within the window and the one of its mean, together that of the
        # drift about the prediction. An optic pays for each column of a root.
        whole = Gaussian(modes, window.mean, jnp.hstack((window.root, inside)))
        wavefronts.append(Wavefront(modes, whole.mean, whole.select(modes).root))
    means = predicted.names[len(modes) :]
    return (
        wavefronts,
        predicted.select(modes),
        predicted.mean,
        belief.select((*kept, *means)),
    )


class _Case(eqx.Module):
    """One exposure as numbers, and what the law adds to it."""

    parts: tuple  # scene, telescope, detector, instrument
    exposure: Exposure  # without names
    drift: Wavefront | None
    moved: tuple[int, ...] = eqx.field(static=True)  # the shared leaves of parts

    def ready(self, shift) -> PreparedExposure:
        """Return the exposure with its shared values displaced."""
        leaves, structure = jax.tree.flatten(self.parts)
        for i in self.moved:
            change, shift = jnp.split(shift, [leaves[i].size])
            leaves[i] = leaves[i] + change.reshape(leaves[i].shape)
        scene, telescope, detector, instrument = structure.unflatten(leaves)
        observatory = Observatory(telescope, {"": detector}, {"": instrument})
        return prepare({"": scene}, observatory, self.exposure)


def _expand(case: _Case, width: int, options: dict):
    """Return the mean record of an exposure and its derivatives.

    The derivatives in the shared values come first, filled up to ``width`` columns.
    """
    drift = case.drift
    here = jnp.zeros(sum(jax.tree.leaves(case.parts)[i].size for i in case.moved))
    there = jnp.zeros(0 if drift is None else drift.mean_nm.size)

    def predict(shift, change_nm, spread_nm):
        wavefront = None
        if drift is not None:
            moved = drift.mean_nm + change_nm
            wavefront = Wavefront(drift.names, moved, spread_nm)
        ready = case.ready(shift)
        light = collect(ready, wavefront, **options)
        charge = light.charge.weigh("component", jnp.ones(len(COMPONENTS)))
        record = read(ready, charge)
        return record.data, (record.status, charge.data, light.starlight_e)

    def slopes(push, count):
        return jnp.moveaxis(jax.lax.map(push, jnp.eye(count)), 0, -1)

    spread = None if drift is None else drift.spread_nm
    mean, push, (words, charge, starlight_e) = jax.linearize(
        lambda shift: predict(shift, there, spread), here, has_aux=True
    )
    shared = slopes(push, here.size)
    # The scatter is of second order already. It changes a slope at third order, and
    # would make each of these images as dear as the mean.
    _, push = jax.linearize(lambda nm: predict(here, nm, None)[0], there)
    modes = slopes(push, there.size)
    idle = jnp.zeros((*mean.shape, width - here.size))
    response = jnp.concatenate((shared, idle, modes), axis=-1)

    return mean, words, charge, starlight_e, response


@eqx.filter_jit
def _loop(function, common, varying, count, args):
    def one(item):
        return function(eqx.combine(common, item[1]), *args)

    return jax.lax.map(one, (jnp.arange(count), varying))


def _for_each(function, items, *args):
    """Call a function on every item, and stack the results in order.

    Items of one kind and shape run in one program, which holds the arrays that they
    have in common once. That is most of an observatory.
    """
    kinds = {}
    for i, item in enumerate(items):
        leaves, structure = jax.tree.flatten(item)
        shapes = tuple((leaf.shape, leaf.dtype) for leaf in leaves)
        kinds.setdefault((structure, shapes), []).append((i, leaves))
    order, results = [], []
    for (structure, _), members in kinds.items():
        places, leaves = zip(*members, strict=True)
        columns = list(zip(*leaves, strict=True))
        same = [all(leaf is column[0] for leaf in column) for column in columns]
        pairs = list(zip(columns, same, strict=True))
        common = structure.unflatten([c[0] if s else None for c, s in pairs])
        varying = structure.unflatten([None if s else jnp.stack(c) for c, s in pairs])
        results.append(_loop(function, common, varying, len(places), args))
        order += places
    if len(results) == 1:
        return results[0]
    back = np.argsort(order)
    return jax.tree.map(lambda *x: jnp.concatenate(x)[back], *results)


def _prepare_all(sky, observatory, exposures) -> list[PreparedExposure]:
    """Prepare the exposures of a call, and refuse what no single one can show."""
    names = [exposure.identity for exposure in exposures]
    if not names or len(set(names)) < len(names):
        raise ValueError(f"a call needs exposures with different identities: {names}")
    ready = [prepare(sky, observatory, exposure) for exposure in exposures]
    epochs = {one.scene.epoch for one in ready}
    if len(epochs) > 1:
        raise ValueError(f"the targets count time from different epochs: {epochs}")
    baseline = jax.tree.leaves(observatory.telescope.drift)
    for name, one in zip(names, ready, strict=True):
        mine = jax.tree.leaves(one.telescope.drift)
        if any(a is not b for a, b in zip(mine, baseline, strict=True)):
            raise ValueError(
                f"a setting of the exposure {name!r} changes the drift, which goes on "
                "between exposures and has one law"
            )
    return ready


def _copy_shared(sky, observatory, shared):
    """Give each shared array a copy, an object of its own that can be recognized."""
    copies = [value + 0.0 for value in _values(sky, observatory, shared)]
    if not copies:
        return sky, observatory, copies
    sky, observatory = eqx.tree_at(
        lambda model: [one.where(*model) for one in shared],
        (sky, observatory),
        copies,
    )
    drift = jax.tree.leaves(observatory.telescope.drift)
    values = _values(sky, observatory, shared)
    for one, value, copy in zip(shared, values, copies, strict=True):
        if value is not copy:
            raise ValueError(f"{one.name!r} picks an array that is shared twice")
        if any(leaf is copy for leaf in drift):
            raise ValueError(
                f"{one.name!r} belongs to the law of the drift itself, and a record is "
                "not linear in it. Fit it as a free value"
            )
    return sky, observatory, copies


def _parts(ready: PreparedExposure, copies) -> tuple[tuple, list[tuple[int, int]]]:
    """Return what an exposure reads, and where the shared arrays are in it.

    A pair is the place of a leaf in the parts, and that of its array in ``copies``.
    """
    parts = (ready.scene, ready.telescope, ready.detector, ready.instrument)
    found = [
        (i, k)
        for i, leaf in enumerate(jax.tree.leaves(parts))
        for k, copy in enumerate(copies)
        if leaf is copy
    ]
    return parts, found


def _noise_of(exposure: Exposure, ready: PreparedExposure, charge) -> GridNoise:
    """Return the noise of one exposure, with an axis of length one for it in front.

    It is that of its detector, unless the exposure has its own: jumps and saturation
    cut each ramp in another way.
    """
    own = getattr(exposure, "noise", None)
    if own is not None:
        return own(ready.detector, charge, ready.plan)
    noise = ready.detector.noise(charge, ready.plan)
    parts = (noise.before, noise.after, noise.offsets)
    before, after, offsets = jax.tree.map(lambda x: x[None], parts)
    return GridNoise(before, after, noise.kernel, offsets)


def _join(noises) -> GridNoise:
    """Put the noise of all exposures on one axis. A law has one coupling of pixels."""
    if len({jax.tree.structure(noise) for noise in noises}) > 1:
        raise ValueError(
            "the exposures of one law need the same terms in their noise: a coupling "
            "between pixels, or offsets of lines, in all of them or in none"
        )
    kernel = noises[0].kernel
    if kernel is not None:
        differs = [jnp.any(noise.kernel != kernel) for noise in noises]
        kernel = eqx.error_if(
            kernel,
            jnp.any(jnp.stack(differs)),
            "the exposures of one law need one coupling between pixels",
        )
    parts = [(noise.before, noise.after, noise.offsets) for noise in noises]
    before, after, offsets = jax.tree.map(lambda *x: jnp.concatenate(x), *parts)
    return GridNoise(before, after, kernel, offsets)


def law(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    state: State | None = None,
    *,
    images: Iterable[StarImage] = (),
    noise_charge: ArrayLike | None = None,
    nodes: int | None = None,
    time_bins: int = 1,
) -> FrameLaw:
    """Return the joint law of the records of some exposures.

    **The point of expansion** is given and never follows the data. For the shared
    values it is what stands in ``sky`` and ``observatory``, so a fit moves it by
    filling other values in there, and the prior in ``state`` stays where it was. For
    the drift it is ``state.predicted``. See :meth:`State.expanded_about`.

    **Noise.** The variance is formed at the charge of the model, or at
    ``noise_charge``. A fit holds it at the last accepted step. With the variance of the
    trial itself, a trial gains by predicting less light, and errors come out too small
    at few counts. An exposure may have a noise of its own, a function
    ``noise(detector, charge, plan)``, in place of that of its detector::

        trial = law(sky, observatory, exposures, state, noise_charge=accepted.charge)

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its telescope says how the wavefront drifts.
        exposures: Exposures of one instrument, in the order of time.
        state: The state in which they find the observatory, or None for one that has
            settled and has no shared values.
        images: The star image that some of the exposures share, at most one per call.
        noise_charge: Charge at which the noise is formed, as ``FrameLaw.charge``.
        nodes: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As there.

    Returns:
        The law. It can be drawn and scored, and leads to the next state.
    """
    exposures, images = tuple(exposures), tuple(images)
    shared = () if state is None else state.shared
    values = _values(sky, observatory, shared)
    sky, observatory, copies = _copy_shared(sky, observatory, shared)
    prepared = _prepare_all(sky, observatory, exposures)
    if state is None:
        state = settled(sky, observatory, clock_s=prepared[0].start_s)
    drift = _drift_of(observatory.telescope)
    before = replace(state, epoch=prepared[0].scene.epoch)
    _check_call(exposures, prepared, state, images)

    windows = [
        (
            one.start_s,
            one.stop_s,
            exposure.start_rounded_to_s + roundoff(jnp.abs(one.start_s), n_ops=4),
            one.slew_kick_nm,
        )
        for one, exposure in zip(prepared, exposures, strict=True)
    ]
    wavefronts, predicted, drift_point, belief = _forecast(
        drift, state.clock_s, state.predicted, state.belief, windows
    )

    # Where the entries of each shared array are in the belief. The modes follow, and
    # then the window means, exposure by exposure.
    ends = np.cumsum([0, *(value.size for value in values)])
    kept, count = len(state.belief.names), len(drift.names)
    everything = [_parts(one, copies) for one in prepared]
    reads = [
        [n for _, k in found for n in range(ends[k], ends[k + 1])]
        for _, found in everything
    ]
    width = max(map(len, reads))
    cases = []
    for i, (exposure, one) in enumerate(zip(exposures, prepared, strict=True)):
        parts, found = everything[i]
        if copies and exposure.settings:
            plain = prepare(sky, observatory, replace(exposure, settings=()))
            lost = {k for _, k in _parts(plain, copies)[1]} - {k for _, k in found}
            if lost:
                raise ValueError(
                    f"the exposure {exposure.identity!r} has a setting that replaces "
                    f"{[shared[k].name for k in lost]}. Share the value of the setting"
                )
        # A new name or date must not compile anything, so only numbers go on.
        numbers = Exposure(
            "",
            target="",
            instrument="",
            start_s=one.start_s,
            pointing=exposure.pointing,
            plan=exposure.plan,
            command=exposure.command,
        )
        window = wavefronts[i] if count else None
        cases.append(_Case(parts, numbers, window, tuple(at for at, _ in found)))
        own = range(kept + i * count, kept + (i + 1) * count)
        reads[i] += [0] * (width - len(reads[i])) + [*own]  # some columns are zero

    options = dict(nodes=nodes, time_bins=time_bins)
    mean, words, charge, starlight_e, response = _for_each(
        _expand, cases, width, options
    )
    held = charge if noise_charge is None else as_float_leaf(noise_charge)
    noise = _join(
        [_noise_of(*each) for each in zip(exposures, prepared, held, strict=True)]
    )
    # Starlight that changes between exposures and is smooth in space belongs here, as
    # a term of the noise before the coupling. Its mean is in the mean already.
    image = None
    for one in images:
        listed = jnp.array([e.identity in one.exposures for e in exposures])
        size = jnp.where(listed, starlight_e, 0.0)[:, None, None]
        image = jnp.broadcast_to(size * one.sd, charge.shape)

    point = jnp.concatenate((*(value.ravel() for value in values), drift_point))
    pixels = SetLaw(
        mean,
        words,
        noise,
        image,
        response,
        Gaussian(belief.names, belief.mean - point, belief.root),
        reads,
    )
    after = State(
        prepared[-1].stop_s,
        before.epoch,
        predicted,
        belief.select(state.belief.names),
        shared,
    )
    names = tuple(exposure.identity for exposure in exposures)
    return FrameLaw(pixels, charge, names, before, after, point[:kept])


def _check_call(exposures, prepared, state, images) -> None:
    """Refuse a call whose parts do not belong together."""
    instruments = {exposure.instrument for exposure in exposures}
    if len(instruments) > 1:
        raise ValueError(f"one law holds one instrument, got {sorted(instruments)}")
    if not prepared[0].detector.gaussian_reads:
        raise ValueError(
            "this detector counts, and no Gaussian law describes that. Score each read "
            "with detector.law, and give what the reads share a value in the fit"
        )
    epoch, modes = prepared[0].scene.epoch, _drift_of(prepared[0].telescope).names
    if state.epoch not in (None, epoch):
        raise ValueError(
            f"the state counts time from {state.epoch}, and these scenes from {epoch}"
        )
    if state.predicted.names != modes:
        raise ValueError(
            f"the state drifts in {state.predicted.names}, and the telescope in {modes}"
        )
    if len(images) > 1:
        raise ValueError(
            "a call can integrate one star image out; score those of two in two calls"
        )
    names = {exposure.identity for exposure in exposures}
    for image in images:
        missing = [name for name in image.exposures if name not in names]
        if missing:
            raise ValueError(
                f"{missing} share a star image with other exposures of this call, and "
                "all of them have to be scored together"
            )


def simulate(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    key: Array,
    *,
    images: Iterable[StarImage] = (),
    windows: int = 8,
    time_bins: int = 1,
) -> tuple[Frame, ...]:
    """Draw records from the camera itself, to test a law or an analysis.

    Nothing here is linearized. One history of the drift runs through all exposures, on
    top of what is left of each slew. Every exposure is the mean of its images in short
    windows, and its electrons arrive one by one. Where pixels are read together, by a
    coupling or by offsets of lines, the noise is normal. A detector that counts draws
    from its own law of a read.

    The sky and the observatory are the truth. To draw a shared value, fill the drawn
    one in.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory, settled before the first exposure.
        exposures: Exposures in the order of time.
        key: PRNG key. The history of the drift is a function of it and of time alone.
        images: Star images that exposures share. Each one is drawn once.
        windows: Parts of an exposure in which the wavefront holds still. The scatter of
            the drift inside one of them is missing from the light.
        time_bins: As for :func:`~coronagraphoto.observation.collect`, in each window.

    Returns:
        One record per exposure.
    """
    exposures, images = tuple(exposures), tuple(images)
    prepared = _prepare_all(sky, observatory, exposures)
    drift = _drift_of(observatory.telescope)
    keys = jax.random.split(key, 3)
    path = drift.path(keys[0])
    slewed_nm, clock_s = jnp.zeros(len(drift.names)), prepared[0].start_s
    patterns = [
        image.sd
        * jax.random.normal(
            jax.random.fold_in(keys[1], i), prepared[0].detector.charge_grid.shape
        )
        for i, image in enumerate(images)
    ]
    items, read_keys = [], []
    for i, (exposure, one) in enumerate(zip(exposures, prepared, strict=True)):
        kick_key, read_key = jax.random.split(jax.random.fold_in(keys[2], i))
        _, slewed_nm = drift.coast(slewed_nm, one.start_s - clock_s)
        if one.slew_kick_nm is not None:
            kick = one.slew_kick_nm
            at = np.array([drift.names.index(name) for name in kick.names])
            slewed_nm = slewed_nm.at[at].add(kick.sample(kick_key))
        clock_s = one.start_s
        edges_s = jnp.linspace(one.start_s, one.stop_s, windows + 1)

        def mean_nm(start_s, stop_s, first_s=clock_s, slewed_nm=slewed_nm):
            _, left_nm = drift.coast(slewed_nm, start_s - first_s)
            left_nm, _ = drift.coast(left_nm, stop_s - start_s)
            return left_nm + path.window(start_s, stop_s)

        wavefronts_nm = jax.vmap(mean_nm)(edges_s[:-1], edges_s[1:])
        pattern = sum(
            (
                pattern
                for image, pattern in zip(images, patterns, strict=True)
                if exposure.identity in image.exposures
            ),
            jnp.zeros(one.detector.charge_grid.shape),
        )
        items.append((replace(one, slew_kick_nm=None), wavefronts_nm, pattern))
        read_keys.append(read_key)
    charge, words = _for_each(_collect_in_windows, items, drift.names, time_bins)
    return tuple(
        Frame(exposure.identity, *_draw_read(exposure, one, *light, key))
        for exposure, one, *light, key in zip(
            exposures, prepared, charge, words, read_keys, strict=True
        )
    )


def _collect_in_windows(item, modes, time_bins):
    """Return the charge of an exposure while its wavefront moves, and its status."""
    ready, wavefronts_nm, pattern = item

    def in_window(nm):
        wavefront = Wavefront(modes, nm) if modes else None
        light = collect(ready, wavefront, time_bins=time_bins)
        charge = light.charge.weigh("component", jnp.ones(len(COMPONENTS)))
        return charge.data, charge.status, light.starlight_e

    charge, words, starlight_e = jax.lax.map(in_window, wavefronts_nm)
    words = jnp.bitwise_or.reduce(words, axis=0)
    return charge.mean(axis=0) + starlight_e[0] * pattern, words


def _draw_read(exposure, ready, charge, words, key):
    """Let the electrons of an exposure arrive, and read them once."""
    detector, plan = ready.detector, ready.plan
    record = read(ready, Image(charge, words, detector.charge_grid, (), "total"))
    if not detector.gaussian_reads:
        return detector.law(charge, plan, record.status).sample(key)[0], record.status
    noise = _noise_of(exposure, ready, charge)
    if noise.kernel is not None or noise.offsets is not None:
        nothing = Gaussian((), jnp.zeros(0), jnp.zeros((0, 0)))
        slopes = jnp.zeros((1, *record.data.shape, 0))
        one = SetLaw(
            record.data[None], record.status[None], noise, None, slopes, nothing, ((),)
        )
        return one.sample(key)[0], record.status
    first, second = jax.random.split(key)
    electrons = jnp.maximum(charge + detector.dark_charge(plan), 0.0)
    arrived = jax.random.poisson(first, electrons) - electrons
    # An electron adds more scatter where the gain is noisy, and less in a ramp.
    each = jnp.sqrt(noise.before[0] / jnp.where(electrons > 0, electrons, 1.0))
    last = jnp.sqrt(noise.after[0]) * jax.random.normal(second, record.data.shape)
    return record.data + each * arrived + last, record.status
