"""Frames from the camera itself, to test a law or an analysis."""

from collections.abc import Iterable, Mapping
from dataclasses import replace
from hashlib import sha256

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from optixstuff.light import Image, Wavefront
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, Frame, _detectors_of, prepare_all
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import (
    StarImage,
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
    image: StarImage | Iterable[StarImage] | None = None,
    windows: int = 8,
    time_bins: int = 1,
) -> tuple[Frame, ...]:
    """Draw records from the camera, and not from the law of a visit.

    Nothing here is linearized. One history of the drift runs through all exposures of
    all detectors, on top of what is left of each slew, which acts once. Every exposure
    is the mean of its images in short windows, and its detector draws one read of that
    charge.

    The sky and the observatory are the truth. To draw a shared value, fill the drawn
    one in.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory, settled before the first exposure.
        exposures: Exposures of any instruments, as for
            :func:`~coronagraphoto.visit.law`.
        key: PRNG key. The history of the drift is a function of it and of time alone,
            the noise of a read of it and the identity of the exposure, a slew's kick of
            it and the second nearest to the first start after the slew, and a star
            image of it and the identities that the image names. So visits may be drawn
            one by one with one key. Two slews that end in one second are drawn alike.
        image: Star image that exposures share, or several, each drawn once, or None.
        windows: Parts of an exposure in which the wavefront holds still. The scatter of
            the drift inside one of them is missing from the light.
        time_bins: As for :func:`~coronagraphoto.observation.collect`, in each window.
    """
    exposures = tuple(exposures)
    prepared = prepare_all(sky, observatory, exposures)
    drift = _drift_of(observatory.telescope)
    path_key, image_key, key = jax.random.split(key, 3)
    read_key, kick_key = jax.random.split(key)
    # Noise is keyed by what it belongs to, never by a place in a list.
    drawn = {
        name: (one, _named_key(image_key, *sorted(one.exposures)))
        for one in _images_of(image, exposures)
        for name in one.exposures
    }
    detectors = _detectors_of(observatory, exposures)
    timeline, slews = _timeline(exposures, prepared, detectors)
    path, clock_s = drift.path(path_key), prepared[timeline[0].members[0]].start_s
    slewed_nm = jnp.zeros(len(drift.names))
    items = [None] * len(exposures)
    for cluster, kick in zip(timeline, slews, strict=True):
        first_s = prepared[cluster.members[0]].start_s
        _, slewed_nm = drift.coast(slewed_nm, jnp.maximum(first_s - clock_s, 0.0))
        clock_s = first_s
        if kick is not None:
            # One slew is one event, whoever names it: the one that ends at this second.
            second = jnp.round(first_s).astype(jnp.int64).astype(jnp.uint64)
            drawn_nm = kick.sample(_fold_64(kick_key, second))
            at = jnp.array([drift.names.index(name) for name in kick.names])
            slewed_nm = slewed_nm.at[at].add(drawn_nm)
        for i in cluster.members:
            exposure, one = exposures[i], prepared[i]
            edges_s = jnp.linspace(one.start_s, one.stop_s, windows + 1)

            def mean_nm(start_s, stop_s, first_s=clock_s, slewed_nm=slewed_nm):
                _, left_nm = drift.coast(slewed_nm, start_s - first_s)
                left_nm, _ = drift.coast(left_nm, stop_s - start_s)
                return left_nm + path.window(start_s, stop_s)

            wavefronts_nm = jax.vmap(mean_nm)(edges_s[:-1], edges_s[1:])
            pattern = jnp.zeros(one.detector.charge_grid.shape)
            if exposure.identity in drawn:
                shared, seed = drawn[exposure.identity]
                pattern = shared.sd * jax.random.normal(seed, pattern.shape)
            light = replace(one, slew_kick_nm=None, noise=None)
            items[i] = (light, wavefronts_nm, pattern)
    collected, row = _on_each_detector(
        _collect_in_windows, items, detectors, drift.names, time_bins
    )

    frames = []
    for i, (exposure, one) in enumerate(zip(exposures, prepared, strict=True)):
        charge, words = (each[row[i]] for each in collected[detectors[i]])
        detector, plan = one.detector, one.plan
        light = Image(charge, words, detector.charge_grid, (), "total")
        noise = None if one.noise is None else one.noise(detector, charge, plan)
        mine = _named_key(read_key, exposure.identity)
        data = detector.draw(mine, charge, plan, noise)
        frames.append(Frame(exposure.identity, data, read(one, light).status))
    return tuple(frames)


def _named_key(key, *names) -> Array:
    """Return the key of what has these names, the same in every call and process."""
    digest = sha256(repr(names).encode()).digest()
    return _fold_64(key, np.uint64(int.from_bytes(digest[:8], "big")))


def _fold_64(key, number) -> Array:
    """Fold all bits of an unsigned number into a key, which takes 32 at a time."""
    key = jax.random.fold_in(key, (number & 0xFFFFFFFF).astype(jnp.uint32))
    return jax.random.fold_in(key, (number >> 32).astype(jnp.uint32))


def _collect_in_windows(item, modes, time_bins):
    """Return the charge of an exposure while its wavefront moves, and its status."""
    ready, wavefronts_nm, pattern = item

    def in_window(nm):
        wavefront = Wavefront(modes, nm) if modes else None
        light = collect(ready, wavefront, time_bins=time_bins)
        charge = light.charge.weigh("component", jnp.ones(len(light.missing_e)))
        return charge.data, charge.status, light.starlight_e

    charge, words, starlight_e = jax.lax.map(in_window, wavefronts_nm)
    words = jnp.bitwise_or.reduce(words, axis=0)
    return charge.mean(axis=0) + starlight_e[0] * pattern, words
