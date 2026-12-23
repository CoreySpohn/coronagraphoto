"""The probability of all frames of a visit together, given a sky and an observatory.

Exposures share unknowns: a wavefront that drifts from one into the next, values of the
model that are only known to some width, and starlight that the optics do not predict.
:func:`law` integrates all of them out at once. For exposure ``e`` the record is

``y[e] = m[e] + G[e] @ (t - t0) + J[e] @ (w[e] - w0[e]) + K @ (s[e] * i) + noise[e]``

- ``m`` is the mean record at the **point of expansion**: the values ``t0`` that stand
  in the sky and the observatory, and a wavefront ``w0`` for each window. It is an
  average over what the drift may do about ``w0``, because light is quadratic in the
  wavefront and a drift adds starlight on average.
- ``t`` are the :class:`Shared` values and ``w`` the mean wavefront of each window.
  ``G`` and ``J`` are derivatives of the camera.
- ``i`` is a :class:`StarImage`, one unknown per pixel, ``s`` the starlight, and ``K``
  couples neighboring pixels.

**Where it fails.** The record is a straight line in the unknowns, and light is not. For
a drift ``d`` of a mode the line misses ``c * (d**2 - var(d))``, with the leak ``c`` of
that mode per nm squared. That averages to zero and adds scatter that the law does not
quote. The size of it does not depend on the noise, so the more precise the data, the
smaller the drift at which it matters. Two cameras that expose together miss the same,
and the law calls them independent: in a window ``T`` much shorter than the memory
``tau``, the drift inside it alone moves both by ``0.3 * c * var(d) * T / tau``.

**Several cameras and several stars.** Exposures of any instruments may be scored in
one call. Those on one detector follow each other, and those on two may run at the same
time: one drift runs through all. Each detector, and each star image, has its own pixels
and its own unknown per pixel. Such a group shares nothing with the others but the
values and the drift, so ``pixels`` of the law is then a ``priorities.GroupedLaw``.

**A known history** of the wavefront (``Telescope.history``) is no unknown. It moves
``m``, and ``J`` with it, and ``w`` is what is left: the drift about the history.

A sequence may be scored in parts. A :class:`State` carries over what is needed, and
then two calls give what one gives::

    state = settled(sky, observatory, shared)
    scored, state = law(sky, observatory, first, state).given(frames)
    scored, state = law(sky, observatory, second, state).given(more_frames)
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype
from hwoutils.status import is_unknown
from jax import Array
from jax.scipy.linalg import block_diag
from jax.typing import ArrayLike
from optixstuff.history import WavefrontHistory
from optixstuff.light import Wavefront
from priorities import (
    Gaussian,
    GridNoise,
    GroupedLaw,
    Process,
    Scored,
    SetLaw,
)
from skyscapes.scene import Scene

from coronagraphoto.exposure import (
    Exposure,
    Frame,
    PreparedExposure,
    _detectors_of,
    _over_window,
    _refuse_if,
    _slack_s,
    _times_are_known,
    for_each,
    prepare,
    prepare_all,
)
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Observatory

__all__ = ["FrameLaw", "Shared", "StarImage", "State", "law", "settled"]


class Shared(eqx.Module):
    """A value of the sky or the observatory that is known to some width only.

    The exposures that read it share one unknown. It may be a value of a setting, and
    then the exposures with that setting read it::

        Shared("dust", lambda sky, _: sky["a"].disk.flux_scale, sd=0.2)

    It is the value in one place. One array that stands in two places of the model is
    refused where that can be seen, which it cannot in a compiled function.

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
    starlight of each. They may turn the telescope or point at a reference star. They
    have to use one instrument, and are scored in one call, which integrates the image
    out. After a change that makes new speckles, or for another star, name the
    exposures in another image. No exposure is in two.

    **Two cameras that see the same speckles** get independent images, since the law
    does not know that link, and one pattern then counts as two. With a single roll,
    and both cameras limited by speckles in one band, the quoted error of a planet is
    0.7 of the real one. With a spectrograph it is lower, because each of its channels
    counts as one more pattern. So score such a pair together only where rolls or a
    reference star take the pattern out of each camera by itself.

    **One pattern** needs one place of the star on the mask, and one color. Speckles
    grow with the wavelength and fade with its square. If the mean wavelengths of two
    stars in the band differ by 3 percent, a speckle of theirs differs by 6 percent in
    light and at 5 lambda/D by 0.15 lambda/D in place, and nothing here covers that.

    **It is light and not field.** A static wavefront error that the optics do not hold
    also interferes with the drift, and the law does not know that part.

    **Its photons** are not in the noise at the charge of the model. Where the image is
    brighter than the modeled light, give :func:`law` a ``noise_charge`` that holds the
    light that was seen, or errors come out too small.

    Attributes:
        exposures: Identities of all exposures that share it.
        sd: Standard deviation of the charge in a pixel per electron of starlight at the
            pupil: a number, or a map on the ``charge_grid`` of the detector.
    """

    exposures: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    sd: Array = eqx.field(converter=as_float_leaf)


def _as_square(belief: Gaussian) -> Gaussian:
    """Give a root as many columns as rows, so that states can replace each other."""
    rows, columns = belief.root.shape
    if columns >= rows:
        return belief.select(belief.names)
    root = jnp.pad(belief.root, ((0, 0), (0, rows - columns)))
    return Gaussian(belief.names, belief.mean, root)


def _rename(belief: Gaussian, old, new) -> Gaussian:
    """Take some coordinates of a belief, and give them other names."""
    missing = [name for name in old if name not in belief.names]
    if missing:
        raise ValueError(f"nothing is said about {missing}, only about {belief.names}")
    at = np.array([belief.names.index(name) for name in old], dtype=int)
    return Gaussian(new, belief.mean[at], belief.root[at])


class State(eqx.Module):
    """What an observatory hands on from one exposure to the next.

    Attributes:
        clock_s: Time up to which it holds, in seconds from ``epoch``, or None before
            the first exposure.
        epoch: Day zero of the scenes seen so far, or None before the first exposure.
        predicted: The drifting states at that time (``Process.states``) as they were
            predicted **without any data**, in nm. A law is expanded about its mean,
            and averages over its width, unless told otherwise.
        belief: What is known now, data included: the shared values and the drifting
            modes, as values and not as departures from a point.
        shared: The shared values.
        drift: The drift that it was made with. A law refuses a state of another one:
            what data have said about one drift is not true of the next.
        history: The known history that the drift is a departure from.
        learned: Whether frames have been scored. From then on a law refuses another
            history. Before that a fit may move it, with one state for all trials.
    """

    clock_s: Array | None = eqx.field(converter=optional(as_float_leaf))
    epoch: Epoch | None = eqx.field(static=True)
    predicted: Gaussian = eqx.field(converter=_as_square)
    belief: Gaussian = eqx.field(converter=_as_square)
    shared: tuple[Shared, ...]
    drift: Process
    history: WavefrontHistory | None
    learned: Array


def _same(value, other, why):
    """Return a value that must equal another one, and refuse it if it does not."""
    with jax.ensure_compile_time_eval():
        differ = jnp.logical_not(eqx.tree_equal(value, other))
    return _refuse_if(differ, value, why)


def _values(sky, observatory, shared) -> list[Array]:
    """Return the present value of each shared array, in 64 bits."""
    values = []
    for one in shared:
        value = one.where(sky, observatory)
        if not jnp.issubdtype(jnp.result_type(value), jnp.floating):
            raise TypeError(f"{one.name!r} must pick one array of real numbers")
        if not jnp.size(value):
            raise ValueError(f"{one.name!r} picks an array without entries")
        values.append(as_float_leaf(value).astype(float_dtype()))
    return values


def _drift_of(telescope) -> Process:
    """Return the drift, without any modes for a telescope that holds still."""
    return telescope.drift or Process((), jnp.zeros(0), jnp.zeros(0))


def _names_of(shared, values) -> tuple[str, ...]:
    """Return the names of the shared values in a belief."""
    names = []
    for one, value in zip(shared, values, strict=True):
        several = range(value.size) if value.ndim else ()
        names += [f"{one.name}[{i}]" for i in several] or [one.name]
    return tuple(names)


def settled(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    shared: Iterable[Shared] = (),
    clock_s: ArrayLike | None = None,
) -> State:
    """Return the state of an observatory that nobody has touched for a long time.

    The present values are the centers of the priors. A fit that tries other values
    calls this once before it starts, and passes the same state with every trial. That
    holds as long as the drift is not what it tries, because a state belongs to one
    drift. A fit of the drift makes a state for each trial, from the first sky and
    observatory with the drift of the trial.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        shared: Values that are known to some width only.
        clock_s: A time before the first exposure, in seconds from the scenes' epoch, or
            None for the start of that exposure.
    """
    shared, drift = tuple(shared), _drift_of(observatory.telescope)
    values, still = _values(sky, observatory, shared), drift.stationary()
    widths = [
        jnp.broadcast_to(one.sd, value.shape).ravel()
        for one, value in zip(shared, values, strict=True)
    ]
    belief = Gaussian(
        (*_names_of(shared, values), *drift.states),
        jnp.concatenate((*(value.ravel() for value in values), still.mean)),
        block_diag(jnp.diag(jnp.concatenate((jnp.zeros(0), *widths))), still.root),
    )
    past = observatory.telescope.history
    return State(clock_s, None, still, belief, shared, drift, past, jnp.array(False))


class FrameLaw(eqx.Module):
    """The joint law of the records of some exposures.

    Attributes:
        pixels: The law of the data ``(exposure, y, x)``. Its unknowns are values: the
            shared ones, the drifting states at the end, and the mean of each state in
            the window of exposure ``i`` by its place in the call, called ``"i:mode"``
            or ``"i:mode:lead"``. So its
            ``mean`` is the line continued to where all of them are zero. What the law
            expects is ``pixels.center``. With more than one group of pixels it is a
            ``priorities.GroupedLaw``, and its data, draws, ``center`` and images are
            tuples with one stack for each group: see :meth:`arrange`.
        charge: Mean charge of each exposure on ``detector.charge_grid``, without the
            dark charge. Pass it to the next :func:`law` to hold the noise there. One
            array ``(E, ny, nx)``, or a tuple with one image per exposure where the
            detectors differ in shape.
        exposures: Identities of the exposures.
        groups: For each group of pixels, the places of its exposures in the call. A
            group is one detector and one star image.
        names: The unknowns of ``pixels`` with the identity of the exposure in place of
            ``i``, as they are called in a belief that leaves this law.
        before: The state that came in.
        after: The state at the end if nothing is learned from the records: the clock
            and the slews have gone on.
    """

    pixels: SetLaw | GroupedLaw
    charge: Array | tuple[Array, ...]
    exposures: tuple[str, ...] = eqx.field(static=True)
    groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)
    before: State
    after: State

    def _state(self, belief: Gaussian) -> State:
        """Return the state at the end for a belief about the unknowns of ``pixels``."""
        belief = belief.select(self.after.belief.names)
        return replace(self.after, belief=belief, learned=jnp.array(True))

    @property
    def belief(self) -> Gaussian:
        """What is believed before these records, the window means included."""
        return replace(self.pixels.belief, names=self.names)

    def arrange(self, images):
        """Stack one image per exposure as ``pixels`` takes them.

        Args:
            images: One array for each exposure of the call, in its order. They may
                have more axes after ``(y, x)``, such as that of ``solve``.

        Returns:
            One stack ``(exposure, y, x)``, or a tuple with one for each group.
        """
        stacks = tuple(jnp.stack([images[i] for i in group]) for group in self.groups)
        return stacks if isinstance(self.pixels, GroupedLaw) else stacks[0]

    def by_exposure(self, stacks) -> list[Array]:
        """Undo :meth:`arrange`: return one array per exposure, in the order of a call.

        Args:
            stacks: As ``pixels`` takes and gives them.
        """
        if not isinstance(self.pixels, GroupedLaw):
            stacks = (stacks,)
        images = {
            i: image
            for group, stack in zip(self.groups, stacks, strict=True)
            for i, image in zip(group, stack, strict=True)
        }
        return [images[i] for i in range(len(self.exposures))]

    def sample(self, key: Array) -> tuple[tuple[Frame, ...], State]:
        """Draw one record of every exposure, from the law and not from the camera.

        Args:
            key: PRNG key.

        Returns:
            The records, and the state in which the shared values and the drift are
            known to be the ones drawn. The next law draws on from there.
        """
        data, known = _draw(self.pixels, key)
        data, status = map(self.by_exposure, (data, self.pixels.status))
        frames = map(Frame, self.exposures, data, status)
        return tuple(frames), self._state(known)

    def given(self, frames: Iterable[Frame]) -> tuple[Scored, State]:
        """Score one record of every exposure, and learn from them.

        **A refused score** is minus infinity, or NaN, and changes nothing: the state is
        the one that came in, and ``Scored.status`` says why. A fit adds it to its sum
        like any other, because that is what rejects the trial. A sum without the
        refused calls grows by leaving them out. Outside of a fit a later exposure can
        be scored from the state. If a slew of the refused exposures still matters, go
        on from ``after``.

        Args:
            frames: The records, in any order.

        Returns:
            The score, whose belief names the mean of a mode in a window
            ``"identity:mode"``, and the state after these data.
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
            self.arrange([getattr(frame, field) for frame in ordered])
            for field in ("data", "status")
        )
        scored = _score(self.pixels, data, status)
        refused = is_unknown(scored.status)
        state = jax.tree.map(
            lambda old, new: jnp.where(refused, old, new),
            self.before,
            self._state(scored.belief),
        )
        return replace(scored, belief=replace(scored.belief, names=self.names)), state


@eqx.filter_jit
def _score(pixels: SetLaw | GroupedLaw, data, status) -> Scored:
    return pixels.given(data, status)


@eqx.filter_jit
def _draw(pixels: SetLaw | GroupedLaw, key) -> tuple:
    """Draw data, and return the unknowns that they were drawn with as a known value."""
    first, second = jax.random.split(key)
    drawn = pixels.belief.sample(first)
    known = Gaussian(pixels.belief.names, drawn, jnp.zeros((drawn.size, 0)))
    return eqx.tree_at(lambda p: p.belief, pixels, known).sample(second), known


class _Cluster(NamedTuple):
    """Exposures whose windows overlap, or one that stands alone.

    It names exposures by their places in the call, and holds no time, so that a program
    serves every timing with the same order of starts and stops.
    """

    members: tuple[int, ...]  # by their starts
    cuts: tuple[tuple[int, int], ...]  # (exposure, 0 its start or 1 its stop), in time
    spans: tuple[tuple[int, int], ...]  # the cuts at which each member starts and stops


def _timeline(exposures, prepared, detectors) -> tuple[tuple, list[Gaussian | None]]:
    """Sort exposures into clusters in time, and cut each at all starts and stops.

    Rounded starts decide what overlaps and what starts together, and no more: every
    window keeps its own length.

    Returns:
        The clusters, and the kick of the slew before each one, or None.
    """
    places = range(len(prepared))
    if _times_are_known(prepared):
        with jax.ensure_compile_time_eval():
            times = [(float(one.start_s), float(one.stop_s)) for one in prepared]
            slack = [float(_slack_s(exposures[i], prepared[i])) for i in places]
    else:  # they are in order, and prepare_all has refused any overlap
        times, slack = [(2.0 * i, 2.0 * i + 1) for i in places], [0.0 for _ in places]

    def overlap(i, j):
        return times[j][1] - times[i][0] > slack[i] + slack[j]

    def together(i, others):
        """Say whether an exposure starts with the first of the others."""
        late_s = times[i][0] - times[others[0]][0]
        free = detectors[i] not in [detectors[j] for j in others]
        return free and late_s <= slack[i] + slack[others[0]]

    groups = []
    for i in sorted(places, key=lambda i: times[i]):
        # Who comes after all of a cluster comes after all earlier ones too.
        if groups and (
            together(i, groups[-1]) or any(overlap(i, j) for j in groups[-1])
        ):
            groups[-1].append(i)
        else:
            groups.append([i])

    clusters, slews = [], []
    for members in groups:
        cuts, at, last_s = [], {}, -np.inf
        for time_s, side, i in sorted(
            (times[i][side], side, i) for i in members for side in (0, 1)
        ):
            if time_s - last_s > 4 * np.spacing(abs(time_s)):  # else it is roundoff
                cuts.append((i, side))
                last_s = time_s
            at[i, side] = len(cuts) - 1
        spans = tuple((at[i, 0], at[i, 1]) for i in members)
        clusters.append(_Cluster(tuple(members), tuple(cuts), spans))
        slew = None
        for k, i in enumerate(members):
            name, kick = exposures[i].identity, prepared[i].slew_kick_nm
            if kick is None:
                continue
            if k > 0 and not together(i, members[:k]):
                raise ValueError(
                    f"the exposure {name!r} starts while another one is running, so no "
                    "slew can come before it. Give a kick to exposures that start "
                    "together"
                )
            if slew is None:
                slew, first = kick, name
                continue
            why = f"the exposures {first!r} and {name!r} start together after one slew"
            slew = _same(slew, kick, why + ", and have two different kicks")
        slews.append(slew)
    return tuple(clusters), slews


def _through(drift: Process, state, edges_s, cluster) -> Gaussian:
    """Carry a belief through the windows of a cluster, which starts at its state.

    The drift is carried from cut to cut. The mean over a window is then the sum of the
    means over its pieces, weighted by their lengths, and the pieces are dropped.

    Returns:
        The belief at the last cut, with the mean of each mode in the window of member
        ``i`` appended as ``"i:mode"``.
    """
    lengths_s, size = jnp.diff(edges_s), len(state.names)
    names = [f"{i}:{name}" for i in cluster.members for name in drift.states]
    ahead = state
    for k, length_s in enumerate(lengths_s):
        ahead = drift.advance(ahead, 0.0, length_s, f"piece {k}")
    covers = [[a <= k < b for k in range(len(lengths_s))] for a, b in cluster.spans]
    weight = np.array(covers) * lengths_s
    weight = weight / weight.sum(axis=1, keepdims=True)
    average = jnp.kron(weight, jnp.eye(len(drift.states)))
    mean, root = (
        jnp.concatenate((x[:size], average @ x[size:]))
        for x in (ahead.mean, ahead.root)
    )
    return Gaussian((*state.names, *names), mean, root)


@eqx.filter_jit
def _forecast(
    drift: Process, clock_s, predicted, belief, windows, slews, about, timeline
) -> tuple:
    """Carry the drift through the windows, once without data and once as believed.

    Each window is a start and a stop. Each slew is the kick before a cluster, or None.

    Returns:
        The wavefront of each window for the camera: the point of expansion, and a root
        of the scatter about it. Then the modes at the end without data, the belief
        about the shared values, the modes and the window means, and the end.
    """
    states, kept = drift.states, belief.names
    wavefronts = {}

    def wait(state, gap_s, kick):
        waited = drift.advance(state, gap_s, 0.0, "wait")
        rows = np.s_[: len(state.names)]
        state = Gaussian(state.names, waited.mean[rows], waited.root[rows])
        return state if kick is None else drift.kick(state, kick)

    for cluster, kick in zip(timeline, slews, strict=True):
        edges_s = jnp.stack([windows[i][side] for i, side in cluster.cuts])
        gap_s = edges_s[0] - clock_s
        gap_s = jnp.where(gap_s > 0, gap_s, 0.0)
        start, belief = (wait(x, gap_s, kick) for x in (predicted, belief))
        ahead, belief = (_through(drift, x, edges_s, cluster) for x in (start, belief))
        # Rounded starts may leave an earlier stop last.
        predicted, clock_s = ahead.select(states), jnp.maximum(clock_s, edges_s[-1])
        point = ahead if about is None else about
        for i, (opens, _) in zip(cluster.members, cluster.spans, strict=True):
            start_s, stop_s = windows[i]
            here = first = _rename(point, [f"{i}:{name}" for name in states], states)
            if about is None:
                first = start if opens == 0 else wait(start, start_s - edges_s[0], None)
            wavefronts[i] = _over_window(drift, here, first, stop_s - start_s)
    places = range(len(windows))
    means = tuple(f"{i}:{name}" for i in places for name in states)
    belief = belief.select((*kept, *means))
    return [wavefronts[i] for i in places], predicted, belief, clock_s


class _Case(eqx.Module):
    """One exposure as numbers, and what the law adds to it."""

    parts: tuple  # scene, telescope, detector, instrument
    exposure: Exposure  # without names
    drift: Wavefront | None
    moved: tuple[int, ...] = eqx.field(static=True)  # the shared leaves of parts

    def ready(self, values) -> PreparedExposure:
        """Return the exposure with other shared values."""
        leaves, structure = jax.tree.flatten(self.parts)
        for i in self.moved:
            value, values = jnp.split(values, [leaves[i].size])
            leaves[i] = value.reshape(leaves[i].shape)
        scene, telescope, detector, instrument = structure.unflatten(leaves)
        observatory = Observatory(telescope, {"": detector}, {"": instrument})
        return prepare({"": scene}, observatory, self.exposure)


def _expand(case: _Case, width: int, slopes: bool, options: dict):
    """Return the line that stands for the record of an exposure, and its light.

    The line is its value where all unknowns are zero, and its slopes: first those in
    the shared values, filled up to ``width`` columns, then those in the modes. Without
    ``slopes`` it stays at the predicted modes, and has no columns for them.
    """
    drift, leaves = case.drift, jax.tree.leaves(case.parts)
    here = jnp.concatenate((jnp.zeros(0), *(leaves[i].ravel() for i in case.moved)))
    there = jnp.zeros(0) if drift is None else drift.mean_nm

    def predict(values, mean_nm, spread_nm):
        wavefront = None
        if drift is not None:
            wavefront = Wavefront(drift.names, mean_nm, spread_nm)
        ready = case.ready(values)
        light = collect(ready, wavefront, **options)
        charge = light.total()
        record = read(ready, charge)
        # What one electron in every pixel adds, away from an edge that loses charge.
        even = jnp.ones(charge.data.shape)
        _, each = jax.jvp(
            lambda q: ready.detector.read_out(q, ready.plan), (charge.data,), (even,)
        )
        rest = record.status, charge.data, light.starlight_e * jnp.max(each)
        return record.data, rest

    def line(function, point):
        """Return values, slopes along the last axis, and the rest of the output."""

        def along(tangent):
            value, slope, rest = jax.jvp(function, (point,), (tangent,), has_aux=True)
            return value, slope, rest

        axes = (None, -1, None)  # the values are the same along every tangent
        return jax.vmap(along, out_axes=axes)(jnp.eye(point.size))

    spread = None if drift is None else drift.spread_nm
    mean, shared, (words, charge, starlight) = line(
        lambda values: predict(values, there, spread), here
    )
    # The scatter is of second order already. It changes a slope at third order, and
    # would make each of these images as dear as the mean.
    modes = jnp.zeros((*mean.shape, 0))
    if slopes:
        _, modes, _ = line(lambda nm: predict(here, nm, None), there)
        mean = mean - modes @ there
    mean = mean - shared @ here
    idle = jnp.zeros((*mean.shape, width - here.size))
    response = jnp.concatenate((shared, idle, modes), axis=-1)
    return mean, response, words, charge, starlight


def _copy_shared(sky, observatory, shared):
    """Give each shared array a copy, an object of its own that can be recognized."""
    copies = [value + 0.0 for value in _values(sky, observatory, shared)]
    if not copies:
        return sky, observatory, copies
    model = sky, observatory
    everything = jax.tree.leaves(model)
    for one in shared:
        value = one.where(*model)
        if sum(leaf is value for leaf in everything) > 1:
            raise ValueError(
                f"{one.name!r} picks an array that stands in two places of the model. "
                "Give each place an array of its own"
            )
    model = eqx.tree_at(lambda m: [one.where(*m) for one in shared], model, copies)
    drift = jax.tree.leaves(model[1].telescope.drift)
    for one, copy in zip(shared, copies, strict=True):
        if one.where(*model) is not copy:
            raise ValueError(f"{one.name!r} picks an array that is shared twice")
        if any(leaf is copy for leaf in drift):
            raise ValueError(
                f"{one.name!r} belongs to the law of the drift itself, and a record is "
                "not linear in it. Fit it as a free value, with a state for each trial"
            )
    return *model, copies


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


def _join_noise(prepared, charges) -> GridNoise:
    """Put the noise of all exposures on one axis, formed at a charge for each."""
    kernels, parts = [], []
    for one, charge in zip(prepared, charges, strict=True):
        if one.noise is None:
            noise = one.detector.noise(charge, one.plan)
        else:
            noise = one.noise(one.detector, charge, one.plan)
        part = noise.before, noise.after, noise.offsets
        if one.noise is None:  # it has no axis for the exposure
            part = jax.tree.map(lambda x: x[None], part)
        kernels.append(noise.kernel)
        parts.append(part)
    if len({jax.tree.structure(kind) for kind in zip(kernels, parts, strict=True)}) > 1:
        raise ValueError(
            "the exposures of one law need the same terms in their noise: a coupling "
            "between pixels, or offsets of lines, in all of them or in none"
        )
    kernel = kernels[0]
    if kernel is not None:
        kernel = eqx.error_if(
            kernel,
            jnp.stack(kernels) != kernel,
            "the exposures of one law need one coupling between pixels",
        )
    before, after, offsets = jax.tree.map(lambda *x: jnp.concatenate(x), *parts)
    return GridNoise(before, after, kernel, offsets)


def law(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    state: State | None = None,
    *,
    image: StarImage | Iterable[StarImage] | None = None,
    about: Gaussian | None = None,
    noise_charge: ArrayLike | tuple[ArrayLike, ...] | None = None,
    nodes: int | None = None,
    time_bins: int = 1,
    drift_slopes: bool = True,
) -> FrameLaw:
    """Return the joint law of the records of some exposures.

    **The point of expansion** never follows the data by itself. For the shared values
    it is what stands in ``sky`` and ``observatory``, so a fit moves it by filling in
    others. For the drift it is ``state.predicted``, or for each window the mean of
    ``about``, whose width is then averaged over. The prior in ``state`` stays where it
    was in both cases, so no frame counts twice. When data find the drift far from the
    prediction, expand again about what they found, until it stays::

        scored, _ = law(sky, observatory, exposures, state).given(frames)
        again = law(sky, observatory, exposures, state, about=scored.belief)

    Before there are frames, ``about=law(...).belief`` takes what earlier exposures say.
    The point then depends on data. A comparison of models needs one point for all.

    **Noise.** The variance is formed at the charge of the model, or at
    ``noise_charge``. A fit holds it at that of the last accepted step. Otherwise a
    trial gains by predicting less light, and errors come out too small at few counts.
    ``Exposure.noise`` takes the place of the detector's.

    **A detector that counts photons** (``chargedup.counting``) gets a normal law with
    the exact mean and variance of its counts at the charge of the model. At that charge
    real errors were 0.98 to 1.06 times the quoted ones, for 400 visits each at S/N
    5 and 30 with 0.01 to 1.5 electrons in the brightest pixel of a planet in one
    frame, also with a drift of 3 nm. The record bends: a law expanded without a planet
    of ``x`` electrons per frame reads it low by about ``x / 5``, so a fit expands again
    where it ends. Much fuller frames, and the binomial tails of a few counts, were not
    tried.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its telescope says how the wavefront drifts.
        exposures: Exposures of any instruments, in any order. Two on one detector
            do not overlap by more than the rounding of their starts. Times that are
            traced have to come in order, without any overlap.
        state: The state in which they find the observatory, or None for one that has
            settled and has no shared values. It has to come from the same drift.
        image: Star image that some of the exposures share, or several, or None.
        about: Belief about the mean of each drifting state in each window,
            ``"identity:state"`` in nm, from a score of these exposures or of more, or
            None.
        noise_charge: Charge at which the noise is formed, as ``FrameLaw.charge``.
        nodes: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As there.
        drift_slopes: False leaves out how the records answer to the drift, each mode of
            which costs an image. Then this is no law of the records, but the part of
            one that holds the drift itself, such as
            :func:`~coronagraphoto.near.law_near`.
    """
    exposures = tuple(exposures)
    names = tuple(exposure.identity for exposure in exposures)
    shared = () if state is None else state.shared
    sky, observatory, copies = _copy_shared(sky, observatory, shared)
    prepared = prepare_all(sky, observatory, exposures)
    if state is None:
        state = settled(sky, observatory)
    drift = _same(
        _drift_of(observatory.telescope),
        state.drift,
        "the state was made with another drift than that of this telescope. Make it "
        "anew with settled, and score all exposures again",
    )
    modes, states = drift.names, drift.states
    kept = (*_names_of(shared, copies), *states)
    images = _images_of(image, exposures)
    _check_call(prepared, state)
    detectors = _detectors_of(observatory, exposures)
    timeline, slews = _timeline(exposures, prepared, detectors)
    head = timeline[0].members[0]
    first_s = prepared[head].start_s
    clock_s = first_s if state.clock_s is None else state.clock_s
    # The exposure before may have had a start that was rounded to the same step.
    slack_s = exposures[head].start_rounded_to_s + roundoff(jnp.abs(clock_s), n_ops=4)
    clock_s = eqx.error_if(
        clock_s,
        first_s < clock_s - slack_s,
        "the state holds for a later time. Exposures that overlap, on any detectors, "
        "are scored in one call",
    )
    past = observatory.telescope.history
    with jax.ensure_compile_time_eval():
        differ = jnp.logical_not(eqx.tree_equal(state.history, past))
        differ = state.learned & differ
    clock_s = _refuse_if(
        differ,
        clock_s,
        "the state has learned from frames about the drift around another history than "
        "that of this telescope. Make it anew with settled, and score all exposures "
        "again",
    )
    epoch = prepared[0].scene.epoch
    before = replace(state, clock_s=clock_s, epoch=epoch, history=past)

    windows = [(one.start_s, one.stop_s) for one in prepared]
    means = [f"{name}:{state}" for name in names for state in states]
    if about is not None:
        # A program must not know identities, or each new one compiles another.
        places = [f"{i}:{state}" for i in range(len(exposures)) for state in states]
        about = _rename(about, means, places)
    wavefronts, predicted, belief, end_s = _forecast(
        drift,
        clock_s,
        state.predicted,
        state.belief.select(kept),
        windows,
        slews,
        about,
        timeline,
    )

    # Where the entries of each shared array are in the belief. The modes follow, and
    # then the window means, exposure by exposure.
    ends = np.cumsum([0, *(value.size for value in copies)])
    everything = [_parts(one, copies) for one in prepared]
    reads = [
        [n for _, k in found for n in range(ends[k], ends[k + 1])]
        for _, found in everything
    ]
    widest = tuple(max(reads, key=len))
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
        numbers = Exposure(
            "",
            target="",
            instrument="",
            start_s=one.start_s,
            pointing=exposure.pointing,
            plan=exposure.plan,
            command=exposure.command,
        )
        window = wavefronts[i] if modes else None
        cases.append(_Case(parts, numbers, window, tuple(at for at, _ in found)))
        idle = widest[len(reads[i]) :]  # their columns are zero
        first = len(kept) + i * len(states)
        own = range(first, first + len(modes))  # the camera sees no lead of a drive
        reads[i] += [*idle, *(own if drift_slopes else ())]

    options = dict(nodes=nodes, time_bins=time_bins)
    lines, row = _on_each_detector(
        _expand, cases, detectors, len(widest), drift_slopes, options
    )
    charges = [lines[name][3][k] for name, k in zip(detectors, row, strict=True)]
    held = charges if noise_charge is None else noise_charge
    held = jax.tree.map(as_float_leaf, held)
    if len(held) != len(exposures):
        raise ValueError(f"noise_charge needs one image for each of {list(names)}")

    groups = _groups_of(names, detectors, images)
    laws = []
    for places, one in groups:
        line = lines[detectors[places[0]]]
        if len(places) < len(line[0]):  # the detector has other groups too
            at = np.array([row[i] for i in places])
            line = jax.tree.map(lambda x, at=at: x[at], line)
        mean, response, words, charge, starlight = line
        noise = _join_noise([prepared[i] for i in places], [held[i] for i in places])
        # Starlight that changes between exposures and is smooth in space belongs here,
        # as a term of the noise before the coupling. Its mean is in the mean already.
        unknown = None
        if one is not None:
            sees = jnp.array([names[i] in one.exposures for i in places])
            size = jnp.where(sees, starlight, 0.0)[:, None, None]
            unknown = jnp.broadcast_to(size * one.sd, charge.shape)
        mine = [reads[i] for i in places]
        laws.append(SetLaw(mean, words, noise, unknown, response, belief, mine))
    pixels = laws[0] if len(laws) == 1 else GroupedLaw(laws, belief)
    alike = len({charge.shape for charge in charges}) == 1
    after = replace(
        before,
        clock_s=end_s,
        predicted=predicted,
        belief=belief.select(kept),
    )
    return FrameLaw(
        pixels,
        jnp.stack(charges) if alike else tuple(charges),
        names,
        tuple(places for places, _ in groups),
        (*kept, *means),
        before,
        after,
    )


def _images_of(image, exposures) -> tuple[StarImage, ...]:
    """Return the star images of a call, and refuse those that cannot be of it."""
    images = (image,) if isinstance(image, StarImage) else tuple(image or ())
    instrument = {e.identity: e.instrument for e in exposures}
    shared = [name for one in images for name in one.exposures]
    if len(shared) != len(set(shared)):
        raise ValueError(f"an exposure can be in one star image only, got {shared}")
    missing = [name for name in shared if name not in instrument]
    if missing:
        raise ValueError(
            f"{missing} share the star image, and are not in this call: all exposures "
            "of an image have to be scored together"
        )
    for one in images:
        used = sorted({instrument[name] for name in one.exposures})
        if len(used) > 1:
            raise ValueError(
                f"one star image has one pattern of one color, and is named by the "
                f"instruments {used}"
            )
    return images


def _on_each_detector(function, items, detectors, *args) -> tuple[dict, list[int]]:
    """Run ``for_each`` on the items of each detector, whose results have one shape.

    Returns:
        The stacked results of each detector, and the row of each item in its stack.
    """
    places = {}
    for i, name in enumerate(detectors):
        places.setdefault(name, []).append(i)
    results = {
        name: for_each(function, [items[i] for i in at], *args)
        for name, at in places.items()
    }
    return results, [places[name].index(i) for i, name in enumerate(detectors)]


def _groups_of(names, detectors, images) -> list[tuple[tuple[int, ...], object]]:
    """Sort exposures into sets that share one unknown per pixel.

    A set is the places of its exposures and its star image. Exposures of a detector
    that share no image go with its first set, since to them it makes no difference.
    """
    of = {name: image for image in images for name in image.exposures}
    seen = {}
    for name, detector in zip(names, detectors, strict=True):
        if name in of:
            seen.setdefault(detector, of[name])
    groups = {}
    for i, (name, detector) in enumerate(zip(names, detectors, strict=True)):
        image = of.get(name, seen.get(detector))
        groups.setdefault((detector, id(image)), ([], image))[0].append(i)
    return [(tuple(places), image) for places, image in groups.values()]


def _check_call(prepared, state) -> None:
    """Refuse a call whose parts do not belong together."""
    epoch = prepared[0].scene.epoch
    if state.epoch not in (None, epoch):
        raise ValueError(
            f"the state counts time from {state.epoch}, and these scenes from {epoch}"
        )
