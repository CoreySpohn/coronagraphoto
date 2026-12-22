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
smaller the drift at which it matters.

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
from hwoutils.leaves import as_float_leaf, optional
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype
from hwoutils.status import is_unknown
from jax import Array
from jax.typing import ArrayLike
from optixstuff.light import Wavefront
from priorities import Gaussian, GridNoise, Process, Scored, SetLaw
from skyscapes.scene import Scene

from coronagraphoto.exposure import (
    Exposure,
    Frame,
    PreparedExposure,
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
    out. After a change that makes new speckles, name the exposures in another image.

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
        predicted: The drifting modes at that time as they were predicted **without any
            data**, in nm. A law is expanded about its mean, and averages over its
            width, unless told otherwise.
        belief: What is known now, data included: the shared values and the drifting
            modes, as values and not as departures from a point.
        shared: The shared values.
    """

    clock_s: Array | None = eqx.field(converter=optional(as_float_leaf))
    epoch: Epoch | None = eqx.field(static=True)
    predicted: Gaussian = eqx.field(converter=_as_square)
    belief: Gaussian = eqx.field(converter=_as_square)
    shared: tuple[Shared, ...]


def _values(sky, observatory, shared) -> list[Array]:
    """Return the present value of each shared array, in 64 bits."""
    values = []
    for one in shared:
        value = one.where(sky, observatory)
        if not jnp.issubdtype(jnp.result_type(value), jnp.floating):
            raise TypeError(f"{one.name!r} must pick one array of real numbers")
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
    calls this once before it starts, and passes the same state with every trial.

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
        (*_names_of(shared, values), *drift.names),
        jnp.concatenate((*(value.ravel() for value in values), still.mean)),
        jnp.diag(jnp.concatenate((*widths, drift.sigma))),
    )
    return State(clock_s, None, still, belief, shared)


class FrameLaw(eqx.Module):
    """The joint law of the records of some exposures.

    Attributes:
        pixels: The law of the data ``(exposure, y, x)``. Its unknowns are values: the
            shared ones, the modes at the end, and the mean of each mode in the window
            of exposure ``i``, called ``"i:mode"`` by its place in the call. So its
            ``mean`` is the line continued to where all of them are zero. What the law
            expects is ``pixels.center``.
        charge: Mean charge of each exposure on ``detector.charge_grid``, without the
            dark charge. Pass it to the next :func:`law` to hold the noise there.
        exposures: Identities of the exposures.
        names: The unknowns of ``pixels`` with the identity of the exposure in place of
            ``i``, as they are called in a belief that leaves this law.
        before: The state that came in.
        after: The state at the end if nothing is learned from the records: the clock
            and the slews have gone on.
    """

    pixels: SetLaw
    charge: Array
    exposures: tuple[str, ...] = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)
    before: State
    after: State

    def _state(self, belief: Gaussian) -> State:
        """Return the state at the end for a belief about the unknowns of ``pixels``."""
        return replace(self.after, belief=belief.select(self.after.belief.names))

    @property
    def belief(self) -> Gaussian:
        """What is believed before these records, the window means included."""
        return replace(self.pixels.belief, names=self.names)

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
        return replace(scored, belief=replace(scored.belief, names=self.names)), state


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
def _forecast(drift: Process, clock_s, predicted, belief, windows, about):
    """Carry the drift through the windows, once without data and once as believed.

    Each window is a start, a stop and the kick of a slew at its start, or None.

    Returns:
        The wavefront of each window for the camera: the point of expansion, and a root
        of the scatter about it. Then the modes at the end without data, and the belief
        about the shared values, the modes and the window means.
    """
    modes, kept = drift.names, belief.names
    wavefronts = []

    def wait(state, gap_s, kick):
        waited = drift.advance(state, gap_s, 0.0, "wait")
        rows = np.s_[: len(state.names)]
        state = Gaussian(state.names, waited.mean[rows], waited.root[rows])
        return state if kick is None else drift.kick(state, kick)

    for i, (start_s, stop_s, kick) in enumerate(windows):
        gap_s = start_s - clock_s
        gap_s = jnp.where(gap_s > 0, gap_s, 0.0)
        start, belief = (wait(x, gap_s, kick) for x in (predicted, belief))
        length_s, clock_s = stop_s - start_s, stop_s
        ahead, belief = (
            drift.advance(x, 0.0, length_s, str(i)) for x in (start, belief)
        )
        predicted = ahead.select(modes)
        point = ahead if about is None else about
        here = _rename(point, [f"{i}:{name}" for name in modes], modes)
        # The scatter within the window and the one of its mean, together that of the
        # drift about the point. An optic pays for each column of a root.
        inside = drift.spread(start if about is None else here, length_s)
        root = jnp.hstack((here.root, inside))
        root = Gaussian(modes, here.mean, root).select(modes).root
        wavefronts.append(Wavefront(modes, here.mean, root))
    means = belief.names[len(kept) :]
    return wavefronts, predicted, belief.select((*kept, *means))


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


def _expand(case: _Case, width: int, options: dict):
    """Return the line that stands for the record of an exposure, and its light.

    The line is its value where all unknowns are zero, and its slopes: first those in
    the shared values, filled up to ``width`` columns, then those in the modes.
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
        charge = light.charge.weigh("component", jnp.ones(len(light.missing_e)))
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
    _, modes, _ = line(lambda nm: predict(here, nm, None), there)
    mean = mean - shared @ here - modes @ there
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
                "not linear in it. Fit it as a free value"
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
    image: StarImage | None = None,
    about: Gaussian | None = None,
    noise_charge: ArrayLike | None = None,
    nodes: int | None = None,
    time_bins: int = 1,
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

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its telescope says how the wavefront drifts.
        exposures: Exposures of one instrument, in the order of time.
        state: The state in which they find the observatory, or None for one that has
            settled and has no shared values.
        image: Star image that some of the exposures share, or None.
        about: Belief about the mean of each mode in each window, ``"identity:mode"`` in
            nm, from a score of these exposures or of more, or None.
        noise_charge: Charge at which the noise is formed, as ``FrameLaw.charge``.
        nodes: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As there.
    """
    exposures = tuple(exposures)
    names = tuple(exposure.identity for exposure in exposures)
    shared = () if state is None else state.shared
    sky, observatory, copies = _copy_shared(sky, observatory, shared)
    prepared = prepare_all(sky, observatory, exposures)
    if state is None:
        state = settled(sky, observatory)
    drift = _drift_of(observatory.telescope)
    modes, kept = drift.names, (*_names_of(shared, copies), *drift.names)
    _check_call(exposures, prepared, state, image)
    first_s = prepared[0].start_s
    clock_s = first_s if state.clock_s is None else state.clock_s
    # The exposure before may have had a start that was rounded to the same step.
    slack_s = exposures[0].start_rounded_to_s + roundoff(jnp.abs(clock_s), n_ops=4)
    clock_s = eqx.error_if(
        clock_s, first_s < clock_s - slack_s, "the state holds for a later time"
    )
    before = replace(state, clock_s=clock_s, epoch=prepared[0].scene.epoch)

    windows = [(one.start_s, one.stop_s, one.slew_kick_nm) for one in prepared]
    means = [f"{name}:{mode}" for name in names for mode in modes]
    if about is not None:
        # A program must not know identities, or each new one compiles another.
        places = [f"{i}:{mode}" for i in range(len(exposures)) for mode in modes]
        about = _rename(about, means, places)
    wavefronts, predicted, belief = _forecast(
        drift, clock_s, state.predicted, state.belief.select(kept), windows, about
    )

    # Where the entries of each shared array are in the belief. The modes follow, and
    # then the window means, exposure by exposure.
    ends = np.cumsum([0, *(value.size for value in copies)])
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
        idle = [0] * (width - len(reads[i]))  # their columns are zero
        own = range(len(kept) + i * len(modes), len(kept) + (i + 1) * len(modes))
        reads[i] += [*idle, *own]

    options = dict(nodes=nodes, time_bins=time_bins)
    mean, response, words, charge, starlight = for_each(_expand, cases, width, options)
    held = charge if noise_charge is None else as_float_leaf(noise_charge)
    # Starlight that changes between exposures and is smooth in space belongs here, as
    # a term of the noise before the coupling. Its mean is in the mean already.
    unknown = None
    if image is not None:
        sees = jnp.array([name in image.exposures for name in names])
        size = jnp.where(sees, starlight, 0.0)[:, None, None]
        unknown = jnp.broadcast_to(size * image.sd, charge.shape)
    pixels = SetLaw(
        mean, words, _join_noise(prepared, held), unknown, response, belief, reads
    )
    after = replace(
        before,
        clock_s=prepared[-1].stop_s,
        predicted=predicted,
        belief=belief.select(kept),
    )
    return FrameLaw(pixels, charge, names, (*kept, *means), before, after)


def _check_call(exposures, prepared, state, image) -> None:
    """Refuse a call whose parts do not belong together."""
    instruments = {exposure.instrument for exposure in exposures}
    if len(instruments) > 1:
        raise ValueError(f"one law holds one instrument, got {sorted(instruments)}")
    if not prepared[0].detector.gaussian_reads:
        raise ValueError(
            "this detector counts, and no Gaussian law describes that. Score each read "
            "with detector.law, and give what the reads share a value in the fit"
        )
    epoch = prepared[0].scene.epoch
    if state.epoch not in (None, epoch):
        raise ValueError(
            f"the state counts time from {state.epoch}, and these scenes from {epoch}"
        )
    names = {exposure.identity for exposure in exposures}
    missing = [] if image is None else [n for n in image.exposures if n not in names]
    if missing:
        raise ValueError(
            f"{missing} share the star image, and are not in this call: all exposures "
            "of an image have to be scored together"
        )
