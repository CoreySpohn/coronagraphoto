"""Frames of a telescope whose wavefront has errors that no model holds.

:func:`simulate_disturbed` draws the errors of ``Telescope.unknown`` where they arise,
as path and amplitude on the entrance pupil, and sends the star through the whole optic
with them. Nothing is linearized. It shares with a law only the spectrum that is stated,
so a law that describes speckles wrongly fails against these frames.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from jax import Array
from optixstuff.light import Wavefront
from optixstuff.starlight import wave_axis
from priorities import Process
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, Frame, _detectors_of, prepare_all
from coronagraphoto.frames import (
    _edges,
    _named_key,
    _read_each,
    _seen_by_each,
    _split_history,
)
from coronagraphoto.observation import COMPONENTS, _both, collect
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import _drift_of

__all__ = ["simulate_disturbed"]


def simulate_disturbed(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    key: Array,
    *,
    windows: int | None = None,
) -> tuple[Frame, ...]:
    """Draw one record of each exposure, with the errors that nobody names.

    Each error has one history for the whole visit, and all exposures see it, in any
    camera. Planets, dust and sky are imaged without the errors, which take almost no
    light from them. What a slew adds is not drawn, and an exposure with a slew is
    refused.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its optics have to take errors on their entrance.
        exposures: Exposures in any order. Two cameras may expose at one time.
        key: PRNG key.
        windows: Parts of an exposure in which the errors and the drift hold still, as
            they are in the middle of it, or None for four in the shortest memory, and
            two at least.
    """
    exposures = tuple(exposures)
    ready = prepare_all(sky, observatory, exposures)
    if any(one.slew_kick_nm is not None for one in ready):
        raise ValueError(
            "these frames hold no light that a slew adds: take frames.simulate, or "
            "leave the slews out"
        )
    if any(
        one.telescope.attitude_response is not None
        and (one.powers is not None or one.pointing.roll_stop_deg is not None)
        for one in ready
    ):
        raise ValueError(
            "in these frames an answer of the telescope to its roll holds still in an "
            "exposure: take frames.simulate for one that lags, or for a roll that "
            "changes"
        )
    drift = _drift_of(observatory.telescope)
    path_key, error_key, read_key = jax.random.split(key, 3)
    if windows is None:
        windows = _count_windows(ready, drift)
    history = drift.path(path_key)
    edges_s = jnp.stack([_edges(one.start_s, one.stop_s, windows) for one in ready])
    middle_s = (edges_s[:, :-1] + edges_s[:, 1:]) / 2
    # The mean over a window would lose the light of what moves inside it.
    moved_nm = [_read_at(history, times_s) for times_s in middle_s]
    errors = _draw_errors(ready, error_key, middle_s)
    plain = [replace(one, noise=None) for one in ready]
    items = list(zip(plain, moved_nm, errors, strict=True))
    detectors = _detectors_of(observatory, exposures)
    seen = _seen_by_each(_collect_disturbed, items, detectors, drift.names)
    return _read_each(read_key, exposures, ready, seen)


def _names_of(one) -> tuple[str, ...]:
    return one.instrument.unknown or ()


@eqx.filter_jit
def _read_at(history, times_s) -> Array:
    """Return the modes of a history at some instants, ``(W, M)``."""
    return jax.vmap(history.window)(times_s, times_s)


def _count_windows(ready, drift) -> int:
    """Return how many parts of each exposure follow what changes fastest.

    A settling time only smooths an error, so the memory sets the number.
    """
    memories = [one.telescope.unknown[n].tau_s for one in ready for n in _names_of(one)]
    windows = [(one.start_s, one.stop_s) for one in ready]
    if not is_concrete((memories, drift.tau_s, windows)):
        raise ValueError("give a number of windows if times or memories are traced")
    longest = max(float(stop) - float(start) for start, stop in windows)
    shortest = min(map(float, (*memories, *np.asarray(drift.tau_s))), default=np.inf)
    return max(2, int(np.ceil(4 * longest / shortest)))


def _draw_errors(ready, key, times_s) -> list[Array]:
    """Return path in nm and log amplitude on the pupil of each exposure at some times.

    Every ripple across the pupil has an amplitude of its own, which moves as one mode
    of a drift with the times of its error. The ripples are the same on the pupils of
    all cameras.

    Args:
        ready: The prepared exposures.
        key: PRNG key.
        times_s: Times in each exposure, shape ``(E, W)``.

    Returns:
        For each exposure ``(W, 2, ny, nx)``.
    """
    pupils = [one.pupil_axes_m() for one in ready]
    axis = jnp.asarray(wave_axis(pupils))
    cycles = jnp.hypot(axis[:, None], axis)
    # Exposures of two cameras overlap, so the instants are put in the order of time.
    order = jnp.argsort(times_s.ravel())
    back = jnp.argsort(order)
    instants_s = times_s.ravel()[order]
    lag_s = jnp.diff(instants_s, prepend=instants_s[:1])
    ripples = {}
    for one in ready:
        for name in _names_of(one):
            if name in ripples:
                continue
            error = one.telescope.unknown[name]
            size = (axis[1] - axis[0]) * jnp.sqrt(jnp.stack(error.at(cycles)))
            settle_s = None if error.settle_s is None else error.settle_s[None]
            history = Process((name,), jnp.ones(1), error.tau_s[None], settle_s)
            flow, noise = jax.vmap(history.step)(lag_s)
            # The first instant owes nothing to an earlier one.
            flow = flow.at[0].set(0.0)
            noise = noise.at[0].set(history.stationary().root)
            drawn = _remember(_named_key(key, name), flow, noise, size.shape)[back]
            ripples[name] = size * drawn.reshape(*times_s.shape, *size.shape)
    errors = []
    for i, (one, pupil) in enumerate(zip(ready, pupils, strict=True)):
        turn_x, turn_y = (
            jnp.exp(2j * jnp.pi * axis[:, None] * jnp.asarray(at)) for at in pupil
        )
        total = jnp.zeros((times_s.shape[1], 2, len(pupil[1]), len(pupil[0])))
        for name in _names_of(one):
            waves = jnp.einsum("fy,wkfg,gx->wkyx", turn_y, ripples[name][i], turn_x)
            total = total + waves.real
        errors.append(total)
    return errors


@eqx.filter_jit
def _remember(key, flow, noise, shape) -> Array:
    """Draw complex normal numbers at some times, from the steps of one mode.

    The real and the imaginary part each have a variance of one. ``flow`` and ``noise``
    are ``(K, S, S)``, for the ``S`` states of a mode, of which the first is returned.
    """
    drawn = jax.random.normal(key, (len(flow), 2, flow.shape[-1], *shape))

    def step(state, new):
        flow, noise, fresh = new
        moved = jnp.einsum("ij,cj...->ci...", flow, state)
        state = moved + jnp.einsum("ij,cj...->ci...", noise, fresh)
        return state, state[:, 0]

    start = jnp.zeros(drawn.shape[1:])
    _, history = jax.lax.scan(step, start, (flow, noise, drawn))
    return history[:, 0] + 1j * history[:, 1]


def _collect_disturbed(item, modes):
    """Return the charge of an exposure while its errors move, and its status."""
    whole, moved_nm, errors = item
    ready, past = _split_history(whole, len(moved_nm))

    def in_window(window):
        nm, known, (path_nm, log_amplitude) = window
        optics = ready.instrument.optics.with_errors(path_nm, log_amplitude)
        disturbed = replace(ready, instrument=replace(ready.instrument, optics=optics))
        wavefront = _both(Wavefront(modes, nm) if modes else None, known)
        light = collect(disturbed, wavefront, components=("star",)).total()
        star = light.data
        if ready.telescope.diameter_m is not None:
            # The area is that of the design. Errors on the pupil are not another share
            # of it that is open.
            design, errored = (
                x.instrument.response(x.telescope, x.detector).sum()
                for x in (ready, disturbed)
            )
            star = star * (design / errored)
        return star, light.status

    star, words = jax.lax.map(in_window, (moved_nm, past, errors))
    calm = collect(whole, components=COMPONENTS[1:]).total()
    words = jnp.bitwise_or.reduce(words, axis=0) | calm.status
    return star.mean(axis=0) + calm.data, words
