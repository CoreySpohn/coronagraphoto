"""Frames from the camera itself, to test a law or an analysis."""

from collections.abc import Iterable, Mapping
from dataclasses import replace

import jax
import jax.numpy as jnp
from jax import Array
from optixstuff.light import Image, Wavefront
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, Frame, for_each, prepare_all
from coronagraphoto.observation import collect, read
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import StarImage, _drift_of

__all__ = ["simulate"]


def simulate(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    key: Array,
    *,
    image: StarImage | None = None,
    windows: int = 8,
    time_bins: int = 1,
) -> tuple[Frame, ...]:
    """Draw records from the camera, and not from the law of a visit.

    Nothing here is linearized. One history of the drift runs through all exposures, on
    top of what is left of each slew. Every exposure is the mean of its images in short
    windows, and its detector draws one read of that charge.

    The sky and the observatory are the truth. To draw a shared value, fill the drawn
    one in.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory, settled before the first exposure.
        exposures: Exposures in the order of time.
        key: PRNG key. The history of the drift is a function of it and of time alone.
        image: Star image that exposures share, drawn once, or None.
        windows: Parts of an exposure in which the wavefront holds still. The scatter of
            the drift inside one of them is missing from the light.
        time_bins: As for :func:`~coronagraphoto.observation.collect`, in each window.
    """
    exposures = tuple(exposures)
    prepared = prepare_all(sky, observatory, exposures)
    drift = _drift_of(observatory.telescope)
    path_key, image_key, key = jax.random.split(key, 3)
    path, clock_s = drift.path(path_key), prepared[0].start_s
    slewed_nm = jnp.zeros(len(drift.names))
    items, read_keys = [], []
    for i, (exposure, one) in enumerate(zip(exposures, prepared, strict=True)):
        kick_key, read_key = jax.random.split(jax.random.fold_in(key, i))
        read_keys.append(read_key)
        _, slewed_nm = drift.coast(slewed_nm, one.start_s - clock_s)
        if (kick := one.slew_kick_nm) is not None:
            at = jnp.array([drift.names.index(name) for name in kick.names])
            slewed_nm = slewed_nm.at[at].add(kick.sample(kick_key))
        clock_s = one.start_s
        edges_s = jnp.linspace(one.start_s, one.stop_s, windows + 1)

        def mean_nm(start_s, stop_s, first_s=clock_s, slewed_nm=slewed_nm):
            _, left_nm = drift.coast(slewed_nm, start_s - first_s)
            left_nm, _ = drift.coast(left_nm, stop_s - start_s)
            return left_nm + path.window(start_s, stop_s)

        wavefronts_nm = jax.vmap(mean_nm)(edges_s[:-1], edges_s[1:])
        pattern = jnp.zeros(one.detector.charge_grid.shape)
        if image is not None and exposure.identity in image.exposures:
            pattern = image.sd * jax.random.normal(image_key, pattern.shape)
        light = replace(one, slew_kick_nm=None, noise=None)
        items.append((light, wavefronts_nm, pattern))
    charge, words = for_each(_collect_in_windows, items, drift.names, time_bins)

    frames = []
    for i, (exposure, one) in enumerate(zip(exposures, prepared, strict=True)):
        detector, plan = one.detector, one.plan
        light = Image(charge[i], words[i], detector.charge_grid, (), "total")
        noise = None if one.noise is None else one.noise(detector, charge[i], plan)
        data = detector.draw(read_keys[i], charge[i], plan, noise)
        frames.append(Frame(exposure.identity, data, read(one, light).status))
    return tuple(frames)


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
