"""The hardware of an observation: telescope, instruments and named settings.

These are the values a scientist writes down. Nothing here computes an image. A
parameter is stored once, on the object it describes: the area and the drift on the
telescope, the optics, the detector and the calibration on the instrument, and what was
commanded on the :class:`~coronagraphoto.exposure.Exposure`.

Every number that a fit may move is an array. Names, grids and bands are static.
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from chargedup.integration import AbstractDetector
from hwoutils.conversions import jy_to_photons_per_nm_per_m2
from hwoutils.leaves import (
    as_float_leaf,
    as_leaf,
    is_concrete,
    is_param,
    optional,
    require_range,
)
from hwoutils.precision import require_float64
from jaxtyping import Array, ArrayLike
from optixstuff.aperture_table import ApertureTable
from optixstuff.light import BandRule, Pose
from optixstuff.optics import AbstractOptics
from optixstuff.spectral import Band, Transmission
from orbix.observatory import AbstractObserver
from priorities import Process

__all__ = ["Configuration", "Instrument", "Observatory", "Telescope", "ZeroPoint"]


def _is_none(x) -> bool:
    return x is None


def _require_type(name, value, kinds) -> None:
    """Refuse a part of another kind, in the words of the field that holds it."""
    if not isinstance(value, kinds):
        kinds = kinds if isinstance(kinds, tuple) else (kinds,)
        wanted = " or ".join(k.__name__ for k in kinds if k is not type(None))
        got = f"{type(value).__module__}.{type(value).__name__}"
        raise TypeError(f"{name} must be of type {wanted}, got {got}")


class Telescope(eqx.Module):
    """What all instruments share.

    Attributes:
        area_m2: Open area of the entrance pupil, in m^2. The optics count a photon that
            arrives on this area as one.
        drift: How the wavefront moves by itself, as named modes in nm, or None for a
            telescope that holds still.
        observer: Where the telescope is, or None when nothing needs it.
    """

    area_m2: Array = eqx.field(converter=as_float_leaf)
    drift: Process | None = None
    observer: AbstractObserver | None = None

    def __check_init__(self):
        """Refuse an area that collects nothing, and parts of another kind."""
        _require_type("drift", self.drift, (Process, type(None)))
        _require_type("observer", self.observer, (AbstractObserver, type(None)))
        if self.area_m2.shape != ():
            raise ValueError("area_m2 must be one number")
        require_range("area_m2", self.area_m2, 0.0, open_low=True)
        require_float64("a telescope", self.area_m2)


class ZeroPoint(eqx.Module):
    """A measured count rate, in place of an area, a throughput and a detector yield.

    The reference is a source of 1 Jy at every wavelength, without the focal mask. Its
    rate holds everything between the sky and the counted electrons. Where it was
    measured through a stop, that includes the loss at the stop, which the optics count
    as well. ``passed_by_optics`` takes it out again.

    Attributes:
        electrons_per_s_per_jy: Electrons per second from the reference, summed over all
            pixels and over the whole of ``relative_response``.
        relative_response: Relative number of electrons per photon against wavelength:
            mirrors, filter and detector together. Its scale does not matter.
        passed_by_optics: Share of the reference's light on the entrance pupil that the
            stop let through, as the optics count it. It is 1 for a rate measured, or
            corrected to, without a stop.
    """

    electrons_per_s_per_jy: Array = eqx.field(converter=as_float_leaf)
    relative_response: Transmission
    passed_by_optics: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse a rate, a share or a response that cannot calibrate anything."""
        _require_type("relative_response", self.relative_response, Transmission)
        for name, high in (("electrons_per_s_per_jy", np.inf), ("passed_by_optics", 1)):
            value = getattr(self, name)
            if value.shape != ():
                raise ValueError(f"{name} must be one number")
            require_range(name, value, 0.0, high, open_low=True)
        response = self.relative_response.transmission
        if is_concrete(response) and not np.any(np.asarray(response)):
            raise ValueError("relative_response is zero at every wavelength")
        require_float64("a zero point", self)

    def electrons_per_photon_m2(self, wavelength_nm: ArrayLike) -> Array:
        """Return electrons per photon/m^2 at the pupil, before the optics' own loss.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Area times throughput times detector yield, in m^2, as measured.
        """
        response = self.relative_response
        photons = response.integrate(
            Band(response.low_nm, response.high_nm),
            lambda nm: jy_to_photons_per_nm_per_m2(1.0, nm),
        )
        scale = self.electrons_per_s_per_jy / (photons * self.passed_by_optics)
        return scale * response(wavelength_nm)


class Instrument(eqx.Module):
    """One band of one instrument. Another filter is another instrument.

    Each loss of light has one home:

    ============================ ====================================================
    Loss                         Where it is counted
    ============================ ====================================================
    Collecting area              ``Telescope.area_m2``
    Focal mask and pupil stops   ``optics``: 1 is a photon on the entrance pupil
    Mirrors, windows, the filter ``gain``, as a ``Transmission``
    Electrons per photon         ``detector.quantum_yield``
    Pixel to pixel differences   ``detector.gather``
    ============================ ====================================================

    A :class:`ZeroPoint` is a measurement of the area, the mirrors, the filter and the
    yield together. With one, neither ``area_m2`` nor ``quantum_yield`` is applied.
    :meth:`response` is the product either way.

    Attributes:
        optics: Optics that make images, or an ``ApertureTable``, which gives the sums
            under one aperture and no image. :attr:`makes_images` says which.
        detector: Turns light into recorded electrons. The electronic offset and the
            part of the array that is read are its properties.
        rule: Wavelength nodes and weights of the band.
        gain: Fraction of the photons that mirrors, windows and filter pass, against
            wavelength, or a measured zero point.
        pose: Where the detector sits behind the optics, or None. A setting can move it
            only if it is given here, for example as ``Pose([0.0, 0.0])``.
        starlight: Light of the star that the optics do not predict, as a fraction of
            the starlight in each pixel of ``detector.charge_grid``, or None. That grid
            is wider than the recorded one for a window whose pixels are coupled.
    """

    optics: AbstractOptics | ApertureTable
    detector: AbstractDetector
    rule: BandRule
    gain: Transmission | ZeroPoint
    pose: Pose | None = None
    starlight: Array | None = eqx.field(
        default=None, converter=optional(as_float_leaf), kw_only=True
    )

    def __check_init__(self):
        """Refuse parts of another kind, and parts that do not fit each other."""
        _require_type("optics", self.optics, (AbstractOptics, ApertureTable))
        _require_type("detector", self.detector, AbstractDetector)
        _require_type("rule", self.rule, BandRule)
        _require_type("gain", self.gain, (Transmission, ZeroPoint))
        _require_type("pose", self.pose, (Pose, type(None)))
        if isinstance(self.gain, Transmission):
            require_range("the throughput in gain", self.gain.transmission, 0.0, 1.0)
        passed = self.gain
        if isinstance(passed, ZeroPoint):
            passed = passed.relative_response
        if is_concrete(passed, self.rule) and not np.any(passed(self.rule.nodes_nm)):
            raise ValueError(
                f"gain is zero at every node of the band, {self.rule.band}; it covers "
                f"{passed.low_nm} to {passed.high_nm} nm"
            )
        if self.starlight is not None:
            require_float64("starlight", self.starlight)
            collecting = self.detector.charge_grid.shape
            if self.starlight.shape != collecting:
                raise ValueError(
                    f"starlight has shape {self.starlight.shape}, and the detector "
                    f"collects charge in {collecting} pixels"
                )
        if not self.makes_images:
            self._check_table()

    def _check_table(self) -> None:
        """Refuse what an aperture table cannot follow after it was calculated."""
        for name in ("pose", "starlight"):
            if getattr(self, name) is not None:
                raise ValueError(
                    f"an aperture table cannot apply {name}; reduce the instrument "
                    f"with its {name} in place"
                )
        table, rule = self.optics.nodes_nm, self.rule.nodes_nm
        if is_concrete(table, rule) and not np.array_equal(table, rule):
            raise ValueError("the aperture table holds for other nodes than the rule")

    @property
    def makes_images(self) -> bool:
        """Whether the optics give images. An aperture table gives sums only."""
        return isinstance(self.optics, AbstractOptics)

    def response(self, telescope: Telescope) -> Array:
        """Return the electrons per second that a photon flux gives at each node.

        The product with a flux in photons/s/m^2/nm, summed over the nodes, is the
        rate that all pixels together count if the optics pass everything. The weights
        of the rule are in it. The optics' own loss and the detector's flat are not.

        Args:
            telescope: The telescope that feeds this instrument.

        Returns:
            Electrons per photon/m^2/nm, shape (Q,).
        """
        nodes = self.rule.nodes_nm
        if isinstance(self.gain, ZeroPoint):
            counted = self.gain.electrons_per_photon_m2(nodes)
        else:
            counted = telescope.area_m2 * self.gain(nodes)
            counted = counted * self.detector.quantum_yield(nodes)
        return self.rule.weights_nm * counted


class Configuration(NamedTuple):
    """The telescope and the instrument of one exposure, with its settings applied."""

    telescope: Telescope
    instrument: Instrument


class Observatory(eqx.Module):
    """A telescope, its instruments, and what differs between exposures.

    What differs is a named **setting**: an observatory in which only the changed values
    are filled in, and every other leaf is None. Exposures that name one setting share
    its values, so a fit that moves such a value moves it for all of them. Add one with
    :meth:`with_setting`, and read an exposure's hardware with :meth:`configured`.

    A setting changes values. It cannot add, remove or resize a part: that makes another
    instrument.

    Attributes:
        telescope: What all instruments share.
        instruments: The instruments by name.
        settings: The settings by name.
    """

    telescope: Telescope
    instruments: dict[str, Instrument] = eqx.field(converter=dict)
    settings: dict[str, "Observatory"] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )

    def __check_init__(self):
        """Refuse parts of another kind, and settings written for other hardware."""
        _require_type("telescope", self.telescope, Telescope)
        if not self.instruments:
            raise ValueError("an observatory needs at least one instrument")
        for name, instrument in self.instruments.items():
            _require_type(f"instruments[{name!r}]", instrument, Instrument)
        bare = _structure((self.telescope, self.instruments))
        for name, changed in self.settings.items():
            if _structure((changed.telescope, changed.instruments)) != bare:
                raise ValueError(
                    f"the setting {name!r} was written for other hardware; add it "
                    "again after replacing an instrument"
                )

    def with_setting(
        self, name: str, where: Callable[["Observatory"], Any], value: Any
    ) -> "Observatory":
        """Return this observatory with one more setting.

        The arguments follow ``equinox.tree_at``::

            observatory.with_setting(
                "wheel at 3",
                lambda o: o.instruments["F335M"].pose.shift_arcsec,
                [0.004, -0.002],
            )

        A value equal to the present one is refused, because it is almost always a
        mistake. A value that a fit starts from its baseline can be written into
        ``settings`` with ``equinox.tree_at`` afterwards.

        Args:
            name: Name by which exposures ask for it.
            where: Picks an array of this observatory, or a tuple of arrays.
            value: The value in this setting, or a tuple of values. It must broadcast
                to the shape of the array it replaces.

        Returns:
            The new observatory. The baseline is unchanged.
        """
        if name in self.settings:
            raise ValueError(f"there is already a setting {name!r}")
        bare = Observatory(self.telescope, self.instruments)
        picked = where(bare)
        single = not isinstance(picked, tuple)
        olds, values = ((picked,), (value,)) if single else (picked, value)
        if not isinstance(values, tuple) or len(values) != len(olds) or not olds:
            raise ValueError(
                f"the setting {name!r} needs a tuple of {len(olds)} values"
            )
        stored = jax.tree.leaves(bare)
        for old in olds:
            if not any(old is leaf for leaf in stored):
                raise ValueError(
                    f"the setting {name!r} must pick arrays that this observatory "
                    f"holds, got {type(old).__name__}. A part, a static property or a "
                    "missing value cannot be set: other hardware is another instrument"
                )
        news = tuple(_fit(name, *pair) for pair in zip(olds, values, strict=True))
        if is_concrete(olds, news) and all(map(np.array_equal, olds, news)):
            raise ValueError(f"the setting {name!r} changes nothing")
        empty = jax.tree.map(lambda _: None, bare)
        changed = eqx.tree_at(
            where, empty, news[0] if single else news, is_leaf=_is_none
        )
        return Observatory(
            self.telescope,
            self.instruments,
            settings={**self.settings, name: changed},
        )

    def configured(self, exposure) -> Configuration:
        """Return the telescope and the instrument of an exposure, settings applied.

        It reads names and the structure of the observatory, so it works in compiled
        code. Derivatives reach the setting's value, and not the one it replaces.

        Args:
            exposure: An :class:`~coronagraphoto.exposure.Exposure`.

        Returns:
            The telescope and the instrument.

        Raises:
            ValueError: If the exposure names an unknown instrument or setting, if two
                of its settings fill one value, or if a setting changes nothing on the
                telescope or this instrument.
        """
        what = f"the exposure {exposure.identity!r}"
        name = exposure.instrument
        if name not in self.instruments:
            raise ValueError(
                f"{what} names the instrument {name!r}, and there are only "
                f"{list(self.instruments)}"
            )
        paths, leaves, structure = _read(self, name)
        filled_by = {}
        for setting in exposure.settings:
            if setting not in self.settings:
                raise ValueError(
                    f"{what} names the setting {setting!r}, and there are only "
                    f"{list(self.settings)}"
                )
            _, values, _ = _read(self.settings[setting], name)
            changed = [i for i, value in enumerate(values) if value is not None]
            if not changed:
                raise ValueError(
                    f"{what} names the setting {setting!r}, which changes nothing on "
                    f"the telescope or on {name!r}"
                )
            for i in changed:
                if i in filled_by:
                    raise ValueError(
                        f"{what} names the settings {filled_by[i]!r} and {setting!r}, "
                        f"which both set {paths[i]}"
                    )
                filled_by[i] = setting
                leaves[i] = values[i]
        return Configuration(*jax.tree.unflatten(structure, leaves))

    def __str__(self) -> str:
        """Describe the parts in one line each."""
        drift = self.telescope.drift
        area = self.telescope.area_m2
        area = f"{float(area):g} m2" if is_concrete(area) else "traced area"
        lines = [
            f"telescope: {area}, "
            + (f"drift in {', '.join(drift.names)}" if drift else "no drift")
        ]
        for name, part in self.instruments.items():
            band, (ny, nx) = part.rule.band, part.detector.grid.shape
            kind = "images from" if part.makes_images else "sums from"
            lines.append(
                f"instrument {name!r}: {band.low_nm:g} to {band.high_nm:g} nm, "
                f"{nx} x {ny} pixels, {kind} {type(part.optics).__name__}, "
                f"gain from {type(part.gain).__name__}"
            )
        for name, changed in self.settings.items():
            parts = (changed.telescope, changed.instruments)
            paths = [
                _path_name(path, instrument=None)
                for path, _ in jax.tree.leaves_with_path(parts)
            ]
            lines.append(f"setting {name!r}: changes {', '.join(paths)}")
        return "\n".join(lines)


def _structure(parts):
    """Return the kind of hardware: everything but the values."""
    return jax.tree.structure(parts, is_leaf=_is_none)


def _read(observatory, instrument):
    """Return the names, values and structure of what an exposure reads."""
    parts = (observatory.telescope, observatory.instruments[instrument])
    pairs, structure = jax.tree.flatten_with_path(parts, is_leaf=_is_none)
    names = [_path_name(path, instrument) for path, _ in pairs]
    return names, [value for _, value in pairs], structure


def _path_name(path, instrument) -> str:
    """Name a leaf of (telescope, instrument) or of (telescope, instruments)."""
    if path[0].idx == 0:
        owner = "telescope"
    else:
        owner = "instruments" + ("" if instrument is None else f"[{instrument!r}]")
    return owner + jax.tree_util.keystr(path[1:])


def _fit(name, old, value) -> Array:
    """Return a value of a setting in the kind and shape of the array it replaces."""
    new = as_float_leaf(value) if is_param(old) else as_leaf(value)
    if new.dtype.kind != old.dtype.kind:
        raise TypeError(
            f"the setting {name!r} gives {new.dtype} values for an array of {old.dtype}"
        )
    if jnp.broadcast_shapes(new.shape, old.shape) != old.shape:
        raise ValueError(
            f"the setting {name!r} gives a value of shape {new.shape} for an array of "
            f"shape {old.shape}"
        )
    return jnp.broadcast_to(new, old.shape).astype(old.dtype)
