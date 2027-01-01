"""Frames from the camera itself, to test a law or an analysis."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from functools import partial
from hashlib import sha256

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import require_range
from jax import Array
from optixstuff.light import Image, Wavefront
from priorities import Gaussian
from skyscapes.scene import Scene

from coronagraphoto._leftover_light import light_of
from coronagraphoto.exposure import Exposure, Frame, _detectors_of, prepare_all
from coronagraphoto.leftover import Leftover
from coronagraphoto.observation import COMPONENTS, _both, collect, read
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import (
    _drift_of,
    _images_of,
    _on_each_detector,
    _timeline,
)

__all__ = ["simulate"]


def simulate(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    key: Array,
    *,
    image: Leftover | Iterable[Leftover] | None = None,
    windows: int = 8,
    time_bins: int = 1,
) -> tuple[Frame, ...]:
    """Draw records from the camera, and not from the law of a visit.

    Nothing here is linearized. One path of the drift runs through all exposures of all
    detectors, on top of the known history of the telescope and of what is left of each
    slew, which acts once. The numbers of an answer to the roll are drawn once. Every
    exposure is the mean of its images in short windows, and its detector draws one read
    of that charge.

    The sky and the observatory are the truth. To draw a shared value, fill the drawn
    one in.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory, settled before the first exposure.
        exposures: Exposures of any instruments, as for
            :func:`~coronagraphoto.visit.law`.
        key: PRNG key. The history of the drift is a function of it and of time alone,
            the noise of a read of it and the identity of the exposure, a slew's kick of
            it and the second nearest to the first start after the slew, and leftover
            light of it and the identities that it names. So visits may be drawn one by
            one with one key. Two slews that end in one second are drawn alike.
        image: Starlight that the optics do not predict and that exposures share, or
            several such, each drawn once, or None. What follows a number with an
            infinite width is not drawn, since nothing says how large it is, and what
            follows the pointing without a width neither: that is only a limit. The
            drawn light has both signs, as an error of the predicted one, and beside a
            bright star it can leave a pixel with less than nothing.
        windows: Parts of an exposure in which the wavefront holds still. The scatter of
            the drift inside one of them is missing from the light. That of the history
            is there.
        time_bins: As for :func:`~coronagraphoto.observation.collect`, in each window.
    """
    exposures = tuple(exposures)
    prepared = prepare_all(sky, observatory, exposures)
    drift = _drift_of(observatory.telescope)
    path_key, image_key, read_key, kick_key = _keys_of(key)
    leftovers = _images_of(image, exposures)
    detectors = _detectors_of(observatory, exposures)
    timeline, slews = _timeline(exposures, prepared, detectors)
    path, clock_s = drift.path(path_key), prepared[timeline[0].members[0]].start_s
    slewed_nm = jnp.zeros(len(drift.states))
    items = [None] * len(exposures)
    for cluster, kick in zip(timeline, slews, strict=True):
        first_s = prepared[cluster.members[0]].start_s
        _, slewed_nm = drift.coast(slewed_nm, jnp.maximum(first_s - clock_s, 0.0))
        clock_s = first_s
        if kick is not None:
            slewed_nm = _slew(drift, slewed_nm, kick, kick_key, first_s)
        for i in cluster.members:
            one = prepared[i]
            window_s = one.start_s, one.stop_s
            wavefronts_nm = _in_windows(
                drift, path, slewed_nm, clock_s, window_s, windows
            )
            items[i] = (replace(one, slew_kick_nm=None, noise=None), wavefronts_nm)
    seen = _seen_by_each(_collect_in_windows, items, detectors, drift.names, time_bins)
    # Noise is keyed by what it belongs to, never by a place in a list.
    for one in leftovers:
        at = [i for i, each in enumerate(exposures) if each.identity in one.exposures]
        mine = _named_key(image_key, *sorted(one.exposures))
        light = [jnp.stack([seen[i][k] for i in at]) for k in (2, 3)]
        some = [exposures[i] for i in at], [prepared[i] for i in at]
        electrons = jnp.ones((len(at), 1, 1))  # as the detector gathers them
        patterns = light_of(one, *some, *light, electrons).patterns()
        # A limit on light is no light that is there.
        drawn = replace(patterns, limits=None).sample(mine)
        for i, more in zip(at, drawn, strict=True):
            seen[i][0] = seen[i][0] + more
    return _read_each(read_key, exposures, prepared, seen)


def _seen_by_each(collect, items, detectors, *args) -> list[list[Array]]:
    """Return what a function collects in each exposure, run detector by detector."""
    collected, row = _on_each_detector(collect, items, detectors, *args)
    return [
        [each[k] for each in collected[name]]
        for name, k in zip(detectors, row, strict=True)
    ]


def _read_each(key, exposures, prepared, seen) -> tuple[Frame, ...]:
    """Read the charge of each exposure once, with noise keyed by its identity."""
    frames = []
    for exposure, one, (charge, words, *_) in zip(
        exposures, prepared, seen, strict=True
    ):
        mine = _named_key(key, exposure.identity)
        frames.append(_draw(exposure.identity, one, charge, words, mine))
    return tuple(frames)


def _keys_of(key) -> tuple[Array, Array, Array, Array]:
    """Return the keys of the drift, the leftovers, the reads and the slews."""
    path_key, image_key, key = jax.random.split(key, 3)
    return path_key, image_key, *jax.random.split(key)


def _named_key(key, *names) -> Array:
    """Return the key of what has these names, the same in every call and process."""
    digest = sha256(repr(names).encode()).digest()
    return _fold_64(key, np.uint64(int.from_bytes(digest[:8], "big")))


def _fold_64(key, number) -> Array:
    """Fold all bits of an unsigned number into a key, which takes 32 at a time."""
    key = jax.random.fold_in(key, (number & 0xFFFFFFFF).astype(jnp.uint32))
    return jax.random.fold_in(key, (number >> 32).astype(jnp.uint32))


def _slew(drift, slewed_nm, kick, key, stop_s) -> Array:
    """Add the kick of a slew to what earlier ones left.

    One slew is one event, whoever names it: the one that ends at this second.
    """
    second = jnp.round(stop_s).astype(jnp.int64).astype(jnp.uint64)
    drawn = kick.sample(_fold_64(key, second))
    before, event = (
        Gaussian(names, nm, jnp.zeros((nm.size, 0)))
        for names, nm in ((drift.states, slewed_nm), (kick.names, drawn))
    )
    return drift.kick(before, event).mean


def _edges(start_s, stop_s, windows) -> Array:
    """Return the edges of equal parts of a time, ``(windows + 1,)``."""
    require_range("windows", windows, 1)
    return jnp.linspace(start_s, stop_s, windows + 1)


@eqx.filter_jit
def _in_windows(drift, path, slewed_nm, since_s, window_s, windows) -> Array:
    """Return the mean wavefront in equal parts of an exposure, ``(windows, M)``.

    What slews left holds at ``since_s`` and decays from there. The path is read in a
    loop, which outside of a compiled function is a new program at every call.
    """
    edges_s = _edges(*window_s, windows)

    def mean_nm(start_s, stop_s):
        _, left_nm = drift.coast(slewed_nm, start_s - since_s)
        left_nm, _ = drift.coast(left_nm, stop_s - start_s)
        return left_nm + path.window(start_s, stop_s)

    return jax.vmap(mean_nm)(edges_s[:-1], edges_s[1:])


def _split_history(ready, windows):
    """Take the history off an exposure, and give it for equal parts of the time.

    Returns:
        The exposure of a telescope without one, and the wavefronts with the windows
        first, or None.
    """
    telescope = ready.telescope
    if telescope.history is None:
        return ready, None
    edges_s = _edges(ready.start_s, ready.stop_s, windows)
    past = jax.vmap(telescope.history.over)(edges_s[:-1], edges_s[1:])
    return replace(ready, telescope=replace(telescope, history=None)), past


def _draw(identity, ready, charge, words, key) -> Frame:
    """Read the charge of an exposure once."""
    detector, plan = ready.detector, ready.plan
    light = Image(charge, words, detector.charge_grid, (), "total")
    noise = None if ready.noise is None else ready.noise(detector, charge, plan)
    data = detector.draw(key, charge, plan, noise)
    return Frame(identity, data, read(ready, light).status)


def _collect_in_windows(item, modes, time_bins):
    """Return what an exposure collects while its wavefront moves.

    Returns:
        The charge, its status, that of the star alone, and the electrons of the star.
    """
    ready, wavefronts_nm = item
    ready, past = _split_history(ready, len(wavefronts_nm))

    def in_window(window, components):
        i, nm, known = window
        # Sky and roll move with the wavefront. The frames stay those of the exposure.
        start, stop = i / count, (i + 1) / count
        pointing, length_s = ready.pointing, ready.stop_s - ready.start_s
        if pointing.roll_stop_deg is not None:
            last_deg = pointing.at(stop).roll_deg
            pointing = replace(pointing.at(start), roll_stop_deg=last_deg)
        part = replace(
            ready,
            start_s=ready.start_s + start * length_s,
            stop_s=ready.start_s + stop * length_s,
            pointing=pointing,
            powers=ready.powers_at(start),
        )
        wavefront = _both(Wavefront(modes, nm) if modes else None, known)
        light = collect(part, wavefront, time_bins=time_bins, components=components)
        charge, star = light.total(), light.charge.data[COMPONENTS.index("star")]
        return charge.data, charge.status, star, light.starlight_e

    count = len(wavefronts_nm)
    windows = jnp.arange(count), wavefronts_nm, past
    # Under ``vmap`` all windows share what does not change with the wavefront: behind a
    # mask, the propagations of extended light. Sources gain nothing, and need memory.
    shared = ("disk", "local_sky", "thermal")
    if ready.scene.field_sources is None:
        shared = (*shared, "field")
    others = tuple(name for name in COMPONENTS if name not in shared)
    charge, words, star, starlight_e = jax.lax.map(
        partial(in_window, components=others), windows
    )
    more, marks, *_ = jax.vmap(partial(in_window, components=shared))(windows)
    words = jnp.bitwise_or.reduce(words | marks, axis=0)
    charge = (charge + more).mean(axis=0)
    return charge, words, star.mean(axis=0), starlight_e.mean(axis=0)
