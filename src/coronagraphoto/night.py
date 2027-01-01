"""One frame at a time from the camera, for a loop that decides what comes next.

:func:`take` runs the steps of :func:`~coronagraphoto.frames.simulate` for one
exposure: its frames are the same bit for bit, and to rounding after a slew. So a night
that a loop has commanded can be drawn again from its exposures.

:func:`take` sees one exposure. It draws no leftover light, which exposures share.
Cameras that start together after one slew need one start and one kick, to feel the same
slew.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import is_concrete
from jax import Array
from optixstuff.grids import PixelGrid
from optixstuff.light import Pose, Wavefront
from optixstuff.optics import AbstractOptics
from skyscapes.light import sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import (
    Exposure,
    Frame,
    PreparedExposure,
    for_each,
    prepare,
)
from coronagraphoto.frames import (
    _collect_in_windows,
    _draw,
    _in_windows,
    _keys_of,
    _named_key,
    _slew,
)
from coronagraphoto.observation import positive_light
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import _drift_of

__all__ = ["read_keys", "star_field", "take"]


def read_keys(key: Array, identities: Iterable[str]) -> Array:
    """Return the key of the read of each exposure, for :func:`take`.

    A name is hashed outside of compiled code. A loop that is compiled as one scan
    takes the row of its frame from here. An identity that repeats is refused, since
    its frames would have one noise.
    """
    names = tuple(identities)
    if len(set(names)) < len(names):
        raise ValueError(f"the identities {names} repeat")
    _, _, reads, _ = _keys_of(key)
    return jnp.stack([_named_key(reads, name) for name in names])


def take(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    key: Array,
    *,
    read_key: Array | None = None,
    slewed_nm: Array | None = None,
    windows: int = 8,
    time_bins: int = 1,
) -> tuple[Frame, Array]:
    """Draw one record from the camera. The start and the command may be traced.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        exposure: The exposure. If it follows a slew, the kick in it acts at its start,
            keyed as in :func:`~coronagraphoto.frames.simulate`.
        key: PRNG key of the night, the same for all of its exposures: the history of
            the drift is a function of it and of time.
        read_key: Key of this read, or None for the one that belongs to the identity.
            An exposure with a traced start stands for many frames of a compiled loop
            and needs one that changes with the frame, such as a row of
            :func:`read_keys`.
        slewed_nm: What is left of earlier kicks in each drifting state when the
            exposure starts, in the order of ``drift.states``, or None for nothing.
        windows: As for :func:`~coronagraphoto.frames.simulate`.
        time_bins: As there.

    Returns:
        The record, and what is left of all kicks when it stops. Let it decay up to the
        next start with ``drift.coast(slewed_nm, gap_s)[1]``.
    """
    ready = prepare(sky, observatory, exposure)
    if ready.powers is not None:
        raise ValueError(
            "the telescope answers to its roll with a lag, and one exposure does not "
            "say where it was before: take frames.simulate"
        )
    drift = _drift_of(observatory.telescope)
    path_key, _, reads, kicks = _keys_of(key)
    if read_key is None:
        if not is_concrete(ready.start_s):
            raise ValueError(
                f"the start of the exposure {exposure.identity!r} is traced, so it may "
                "stand for many frames, and all would have one noise. Give a read_key"
            )
        read_key = _named_key(reads, exposure.identity)
    if slewed_nm is None:
        slewed_nm = jnp.zeros(len(drift.states))
    if ready.slew_kick_nm is not None:
        slewed_nm = _slew(drift, slewed_nm, ready.slew_kick_nm, kicks, ready.start_s)
    path = drift.path(path_key)
    window_s = ready.start_s, ready.stop_s
    wavefronts_nm = _in_windows(
        drift, path, slewed_nm, ready.start_s, window_s, windows
    )
    item = replace(ready, slew_kick_nm=None, noise=None), wavefronts_nm
    charge, words, *_ = for_each(_collect_in_windows, [item], drift.names, time_bins)
    frame = _draw(exposure.identity, ready, charge[0], words[0], read_key)
    return frame, drift.coast(slewed_nm, ready.stop_s - ready.start_s)[1]


class _StarFieldOf(eqx.Module):
    """What :func:`star_field` returns: a function that a file can hold."""

    names: tuple[str, ...] = eqx.field(static=True)
    optics: AbstractOptics
    nodes_nm: Array
    at: Array
    diameter_arcsec: Array
    grid: PixelGrid
    rest: Wavefront | None
    root: Array
    places: Array

    def __call__(self, nm):
        wavefront = Wavefront(self.names, nm)
        if self.rest is not None:
            wavefront = wavefront + self.rest

        def at_place(shift):
            return self.optics.fields(
                self.at,
                self.diameter_arcsec,
                self.nodes_nm,
                self.grid,
                wavefront,
                Pose(shift),
            )

        # The places share the way to the last transform.
        copies = self.root * jax.vmap(at_place)(self.places)
        return copies.reshape(-1, *self.grid.shape)


def star_field(
    ready: PreparedExposure, names: Iterable[str]
) -> Callable[[Array], Array]:
    """Return the star's field on the recorded pixels as a function of some modes.

    ``linearize`` of :class:`optixstuff.star_field.StarField` takes it. The function
    takes coefficients ``(M,)`` in nm and returns ``(C, ny, nx)`` in roots of electrons
    per second: the sum of the squares, times the live time of the exposure, is the
    charge that
    :func:`~coronagraphoto.observation.collect` gives the star for that wavefront.

    **The coefficients are the whole of a mode**, as ``StarField.at`` takes them: what
    the exposure commands in a mode of ``names``, and what the history of the telescope
    has in one, is not added to them. Other modes stay as the command has them, plus the
    mean of the history over the exposure.

    The copies are the wavelengths, the copies of the optics, and four places in a
    pixel, which integrate the light over it by the rule of Gauss. With pixels of 0.45
    lambda/D that is right to 2e-4 of the brightest pixel behind a coronagraph, and to
    2e-3 for the core of an open pupil. Diffusion, a coupling, a flat and a
    spectrograph are left out.

    With ``Telescope.diameter_m`` the star lands and is as wide as the magnified sky
    has it, and the field holds the light of that mirror. A field that was sensed with
    probes instead belongs to the diameter that it was sensed with.

    Args:
        ready: The exposure as numbers. Its optics have to give ``fields``.
        names: Modes of the optics.
    """
    names, instrument, grid = tuple(names), ready.instrument, ready.detector.grid
    rule, rest = instrument.rule, None
    optics, nodes_nm = ready.optics, jnp.asarray(rule.nodes_nm)
    if (held := ready.known_wavefront()) is not None:
        rows = [i for i, name in enumerate(held.names) if name not in names]
        others = [held.names[i] for i in rows]
        rest = Wavefront(others, held.mean_nm[np.array(rows, dtype=int)])
    window_s, observer = (ready.start_s, ready.stop_s), ready.telescope.observer
    light = sources(ready.scene, ready.passband, *window_s, observer)
    east_north = light.offset_arcsec[0]
    at = ready.pointing.at(0.5).detector_offsets_arcsec(*east_north, parity=-1)
    at = ready.magnified(jnp.stack(at))
    diameter_arcsec = ready.magnified(light.diameter_arcsec[0])
    rate = light.flux[0] * instrument.response(ready.telescope, ready.detector)
    rate = positive_light(rate * rule.weights_nm) * grid.pixel_area
    root = jnp.sqrt(rate / 4)[:, None, None, None]
    corners = jnp.array([[-1, -1], [-1, 1], [1, -1], [1, 1]]) / 12**0.5
    places = corners @ jnp.asarray(grid.basis).T
    if instrument.pose is not None:
        places = places + instrument.pose.shift_arcsec
    return _StarFieldOf(
        names, optics, nodes_nm, at, diameter_arcsec, grid, rest, root, places
    )
