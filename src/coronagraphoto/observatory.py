"""The hardware of an observation: telescope, detectors, instruments and settings.

These are the values a scientist writes down. Nothing here computes an image. A
parameter is stored once, on the object it describes: the area and the drift on the
telescope, noise and offset on the detector, the optics and the calibration on the
instrument, and what was commanded on the :class:`~coronagraphoto.exposure.Exposure`.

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

_REPRODUCED = 1e-6  # tol: algorithm, relative error of a calibrated rate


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
        pointing_error_mas: Where the star lands before the mask, minus where the
            pointing of the exposure puts it: (x, y) on the detector's axes, shape (2,).
            It is one value for as long as the star is not placed again, so each
            placement is a setting, and a fit frees the value of that setting.
    """

    area_m2: Array = eqx.field(converter=as_float_leaf)
    drift: Process | None = None
    observer: AbstractObserver | None = None
    pointing_error_mas: Array = eqx.field(
        default=(0.0, 0.0), converter=as_float_leaf, kw_only=True
    )

    def __check_init__(self):
        """Refuse an area that collects nothing, and parts of another kind."""
        _require_type("drift", self.drift, (Process, type(None)))
        _require_type("observer", self.observer, (AbstractObserver, type(None)))
        if self.area_m2.shape != ():
            raise ValueError("area_m2 must be one number")
        require_range("area_m2", self.area_m2, 0.0, open_low=True)
        if self.pointing_error_mas.shape != (2,):
            raise ValueError("pointing_error_mas must have shape (2,): (x, y)")
        require_range("pointing_error_mas", self.pointing_error_mas)
        require_float64("a telescope", self.area_m2, self.pointing_error_mas)


class ZeroPoint(eqx.Module):
    """A measured count rate, in place of an area, a throughput and a detector yield.

    The reference is a source of 1 Jy at every wavelength, away from the focal mask. Its
    rate holds everything between the sky and the counted electrons. The optics count
    the loss at the pupil stop as well, so say what the rate was measured through:
    :meth:`through_stop` or :meth:`corrected_for_stop`.

    Attributes:
        electrons_per_s_per_jy: Electrons per second from the reference, summed over all
            pixels and over the whole of ``relative_response``.
        relative_response: Relative number of electrons per photon against wavelength:
            mirrors, filter and detector together. Its scale does not matter.
        stop_fraction_at_calibration: Share of the reference's light that the stop
            passed when the rate was measured, or None for a rate corrected for the
            stop. A fit that moves the stop of the optics leaves it as it was.
    """

    electrons_per_s_per_jy: Array = eqx.field(converter=as_float_leaf)
    relative_response: Transmission
    stop_fraction_at_calibration: Array | None = eqx.field(
        converter=optional(as_float_leaf)
    )

    def __check_init__(self):
        """Refuse a rate, a share or a response that cannot calibrate anything."""
        _require_type("relative_response", self.relative_response, Transmission)
        rate, fraction = self.electrons_per_s_per_jy, self.stop_fraction_at_calibration
        if rate.shape != () or (fraction is not None and fraction.shape != ()):
            raise ValueError("the rate and the fraction of a zero point are one number")
        require_range("electrons_per_s_per_jy", rate, 0.0, open_low=True)
        if fraction is not None:
            require_range(
                "the fraction of light that a stop passes",
                fraction,
                0.0,
                1.0,
                open_low=True,
                open_high=True,
            )
        response = self.relative_response.transmission
        if is_concrete(response) and not np.any(np.asarray(response)):
            raise ValueError("relative_response is zero at every wavelength")
        require_float64("a zero point", self)

    @classmethod
    def through_stop(
        cls,
        electrons_per_s_per_jy: ArrayLike,
        relative_response: Transmission,
        *,
        fraction_passed: ArrayLike,
    ) -> "ZeroPoint":
        """Return the calibration of a rate that was measured behind the pupil stop.

        Args:
            electrons_per_s_per_jy: The rate as measured.
            relative_response: Relative number of electrons per photon.
            fraction_passed: Share of the light on the entrance pupil that the stop
                passed at the calibration, between 0 and 1.

        Returns:
            The zero point.
        """
        return cls(electrons_per_s_per_jy, relative_response, fraction_passed)

    @classmethod
    def corrected_for_stop(
        cls, electrons_per_s_per_jy: ArrayLike, relative_response: Transmission
    ) -> "ZeroPoint":
        """Return the calibration of a rate for the open pupil.

        Args:
            electrons_per_s_per_jy: The rate without a stop, or corrected for its loss.
            relative_response: Relative number of electrons per photon.

        Returns:
            The zero point.
        """
        return cls(electrons_per_s_per_jy, relative_response, None)

    def for_part_of_band(self, band: Band) -> "ZeroPoint":
        """Return the zero point of an instrument that sees only a part of the band.

        Args:
            band: The part, inside the wavelengths of ``relative_response``.

        Returns:
            The same calibration with the response cut to ``band``, and with the share
            of the rate that comes from there.
        """
        whole = self.relative_response
        if not whole.low_nm <= band.low_nm < band.high_nm <= whole.high_nm:
            raise ValueError(
                f"{band} is not a part of {whole.low_nm} to {whole.high_nm} nm"
            )
        inside = [
            nm for nm in whole.wavelength_nm.nm if band.low_nm < nm < band.high_nm
        ]
        nodes = np.array([band.low_nm, *inside, band.high_nm])
        part = Transmission(nodes, whole(nodes))
        share = _reference_photons(part) / _reference_photons(whole)
        return ZeroPoint(
            self.electrons_per_s_per_jy * share, part, self.stop_fraction_at_calibration
        )

    def electrons_per_photon_m2(self, wavelength_nm: ArrayLike) -> Array:
        """Return electrons per photon/m^2 at the pupil, before the optics' own loss.

        Args:
            wavelength_nm: Wavelengths in nm.

        Returns:
            Area times throughput times detector yield, in m^2, as measured.
        """
        rate = self.electrons_per_s_per_jy
        if self.stop_fraction_at_calibration is not None:
            rate = rate / self.stop_fraction_at_calibration
        response = self.relative_response
        return rate / _reference_photons(response) * response(wavelength_nm)

    def check_rule(self, rule: BandRule) -> None:
        """Refuse a rule whose sum over the nodes misses the calibrated rate.

        Args:
            rule: Wavelength rule of the instrument.
        """
        if not is_concrete(self, rule):
            return
        nodes = rule.nodes_nm
        with jax.ensure_compile_time_eval():
            photons = jy_to_photons_per_nm_per_m2(1.0, nodes)
            summed = rule.weights_nm @ (photons * self.relative_response(nodes))
            share = float(summed / _reference_photons(self.relative_response))
        if abs(share - 1) > _REPRODUCED:
            response = self.relative_response
            raise ValueError(
                f"the rule counts {share:.4%} of the calibrated rate. For the whole "
                f"band, {response.low_nm} to {response.high_nm} nm, build it with "
                "BandRule.from_band(band, zero_point.relative_response). For less, "
                "take zero_point.for_part_of_band(band) as the gain"
            )


def _reference_photons(response: Transmission) -> Array:
    """Integrate a response times the photons/s/m^2/nm of 1 Jy over its whole table."""
    return response.integrate(
        Band(response.low_nm, response.high_nm),
        lambda nm: jy_to_photons_per_nm_per_m2(1.0, nm),
    )


def _as_detector_name(name) -> str:
    if not isinstance(name, str):
        raise TypeError(
            "detector must be the name of a detector of the observatory, got "
            f"{type(name).__name__}"
        )
    return name


class Instrument(eqx.Module):
    """One band of one instrument. Another filter is another instrument.

    Each loss of light has one home:

    ============================ ====================================================
    Loss                         Where it is counted
    ============================ ====================================================
    Collecting area              ``Telescope.area_m2``
    Focal mask and pupil stops   ``optics``: 1 is a photon on the entrance pupil
    Mirrors and the filter       ``gain``, as a ``Transmission``
    Window of the detector       ``quantum_yield`` of the detector (its survival)
    Electrons per photon         ``quantum_yield`` of the detector
    Pixel to pixel differences   ``gather`` of the detector
    ============================ ====================================================

    A :class:`ZeroPoint` is a measurement of the area, the mirrors, the filter and the
    yield together. With one, neither ``area_m2`` nor ``quantum_yield`` is applied.
    :meth:`response` is the product either way.

    Attributes:
        optics: Optics that make images, or an ``ApertureTable``, which gives the sums
            under one aperture and no image. :attr:`makes_images` says which.
        detector: Name of the detector that the light falls on. Instruments that name
            one detector take turns.
        rule: Wavelength nodes and weights of the band. They are fixed.
        gain: Fraction of the photons that mirrors and filter pass, against wavelength,
            or a measured zero point.
        pose: Where the detector sits behind the optics, or None. It is a calibration
            of the instrument. Where the telescope points belongs to the exposure.
    """

    optics: AbstractOptics | ApertureTable
    detector: str = eqx.field(static=True, converter=_as_detector_name)
    rule: BandRule
    gain: Transmission | ZeroPoint
    pose: Pose | None = None

    def __check_init__(self):
        """Refuse parts of another kind, and parts that do not fit each other."""
        _require_type("optics", self.optics, (AbstractOptics, ApertureTable))
        _require_type("rule", self.rule, BandRule)
        _require_type("gain", self.gain, (Transmission, ZeroPoint))
        _require_type("pose", self.pose, (Pose, type(None)))
        if isinstance(self.gain, ZeroPoint):
            self.gain.check_rule(self.rule)
        else:
            require_range("the throughput in gain", self.gain.transmission, 0.0, 1.0)
            if is_concrete(self.gain, self.rule):
                with jax.ensure_compile_time_eval():
                    dark = not np.any(self.gain(self.rule.nodes_nm))
                if dark:
                    raise ValueError(
                        f"gain is zero at every node of the band, {self.rule.band}; it "
                        f"covers {self.gain.low_nm} to {self.gain.high_nm} nm"
                    )
        if not self.makes_images:
            self._check_table()

    def _check_table(self) -> None:
        """Refuse what an aperture table cannot follow after it was calculated."""
        if self.pose is not None:
            raise ValueError(
                "an aperture table cannot apply a pose; reduce the instrument with its "
                "pose in place"
            )
        table, rule = self.optics.nodes_nm, self.rule.nodes_nm
        if is_concrete(table, rule) and not np.array_equal(table, rule):
            raise ValueError("the aperture table holds for other nodes than the rule")

    @property
    def makes_images(self) -> bool:
        """Whether the optics give images. An aperture table gives sums only."""
        return isinstance(self.optics, AbstractOptics)

    def response(self, telescope: Telescope, detector: AbstractDetector) -> Array:
        """Return the electrons per second that a photon flux gives at each node.

        The product with a flux in photons/s/m^2/nm, summed over the nodes, is the
        rate that all pixels together count if the optics pass everything. The weights
        of the rule are in it. The optics' own loss and the detector's flat are not.

        Args:
            telescope: The telescope that feeds this instrument.
            detector: The detector that this instrument names.

        Returns:
            Electrons per photon/m^2/nm, shape (Q,).
        """
        nodes = self.rule.nodes_nm
        if isinstance(self.gain, ZeroPoint):
            counted = self.gain.electrons_per_photon_m2(nodes)
        else:
            counted = telescope.area_m2 * self.gain(nodes)
            counted = counted * detector.quantum_yield(nodes)
        return self.rule.weights_nm * counted


class Configuration(NamedTuple):
    """The hardware of one exposure, with its settings applied."""

    telescope: Telescope
    detector: AbstractDetector
    instrument: Instrument


class _Slot:
    """Stands for one array of an observatory while a setting picks what it changes."""

    def __init__(self, index: int):
        self.index = index


class Observatory(eqx.Module):
    """A telescope, its detectors, its instruments, and what differs between exposures.

    What differs is a named **setting**: an observatory in which only the changed values
    are filled in, and every other array is None. Exposures that name one setting share
    its values, so a fit that moves such a value moves it for all of them. Add one with
    :meth:`with_setting`, and read an exposure's hardware with :meth:`configured`.

    A setting changes values. It cannot add, remove or resize a part: that makes another
    instrument. Where the telescope points is not a setting, it is on the exposure.

    Attributes:
        telescope: What all instruments share.
        detectors: The detectors by name. Each one exists once, whatever the number of
            instruments that use it.
        instruments: The instruments by name.
        settings: The settings by name.
    """

    telescope: Telescope
    detectors: dict[str, AbstractDetector] = eqx.field(converter=dict)
    instruments: dict[str, Instrument] = eqx.field(converter=dict)
    settings: dict[str, "Observatory"] = eqx.field(
        default_factory=dict, converter=dict, kw_only=True
    )

    def __check_init__(self):
        """Refuse parts of another kind, and names or settings that lead nowhere."""
        _require_type("telescope", self.telescope, Telescope)
        for name, detector in self.detectors.items():
            _require_type(f"detectors[{name!r}]", detector, AbstractDetector)
        if len(set(map(id, self.detectors.values()))) < len(self.detectors):
            raise ValueError(
                "one detector has two names; give it one, and let several instruments "
                "name it"
            )
        if not self.instruments:
            raise ValueError("an observatory needs at least one instrument")
        for name, instrument in self.instruments.items():
            _require_type(f"instruments[{name!r}]", instrument, Instrument)
            if instrument.detector not in self.detectors:
                raise ValueError(
                    f"the instrument {name!r} names the detector "
                    f"{instrument.detector!r}, and there are only "
                    f"{list(self.detectors)}"
                )
        for name, changed in self.settings.items():
            self._check_setting(name, changed)

    def _parts(self):
        """Return everything but the settings."""
        return self.telescope, self.detectors, self.instruments

    def _check_setting(self, name, changed) -> None:
        """Refuse a setting written for hardware that is no longer here."""
        olds, structure = jax.tree.flatten(self._parts(), is_leaf=_is_none)
        news, other = jax.tree.flatten(changed._parts(), is_leaf=_is_none)
        fits = structure == other and all(
            new is None
            or (old is not None and (old.shape, old.dtype) == (new.shape, new.dtype))
            for old, new in zip(olds, news, strict=True)
        )
        if not fits:
            raise ValueError(
                f"the setting {name!r} was written for other hardware; add it again "
                "after replacing a part"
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

        The value may equal the present one, for a fit that starts there.

        Args:
            name: Name by which exposures ask for it.
            where: Picks an array of this observatory, or a tuple of arrays.
            value: The value in this setting, or a tuple of values. It must broadcast
                to the shape of the array it replaces.

        Returns:
            The new observatory. The baseline is unchanged.
        """
        what = f"the setting {name!r}"
        if name in self.settings:
            raise ValueError(f"there is already a setting {name!r}")
        bare = Observatory(*self._parts())
        pairs, structure = jax.tree.flatten_with_path(bare, is_leaf=_is_none)
        slots = [None if old is None else _Slot(i) for i, (_, old) in enumerate(pairs)]
        try:
            picked = where(jax.tree.unflatten(structure, slots))
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(
                f"{what} picks something that this observatory does not have: {error}"
            ) from error
        values = value if isinstance(picked, tuple) else (value,)
        picked = picked if isinstance(picked, tuple) else (picked,)
        if not picked:
            raise ValueError(f"{what} picks nothing")
        if not isinstance(values, tuple) or len(values) != len(picked):
            raise ValueError(f"{what} needs a tuple of {len(picked)} values")
        news = [None] * len(pairs)
        for slot, new in zip(picked, values, strict=True):
            if not isinstance(slot, _Slot):
                raise ValueError(
                    f"{what} must pick arrays, got {type(slot).__name__}. A part, a "
                    "static property or a missing value cannot be set: other hardware "
                    "is another instrument"
                )
            path, old = pairs[slot.index]
            field = jax.tree_util.keystr(path)[1:]
            if "].rule." in field:
                raise ValueError(f"{what} picks {field}; another band is another rule")
            if news[slot.index] is not None:
                raise ValueError(f"{what} picks {field} twice")
            news[slot.index] = _fit(f"{what}, {field}", old, new)
        changed = jax.tree.unflatten(structure, news)
        return Observatory(*self._parts(), settings={**self.settings, name: changed})

    def configured(self, exposure) -> Configuration:
        """Return the hardware of an exposure, with its settings applied and checked.

        It reads names and the structure of the observatory, so it works in compiled
        code. Derivatives reach the setting's value, and not the one it replaces. The
        parts that a setting changes pass their own checks again, where their values are
        concrete: a fit has to keep its trials physical by itself.

        Args:
            exposure: An :class:`~coronagraphoto.exposure.Exposure`.

        Returns:
            The telescope, the detector and the instrument.

        Raises:
            ValueError: If the exposure names an unknown instrument or setting, if two
                of its settings fill one value, if a setting changes nothing that this
                exposure reads, or if a value of a setting is refused by its owner.
        """
        what = f"the exposure {exposure.identity!r}"
        name = exposure.instrument
        if name not in self.instruments:
            raise ValueError(
                f"{what} names the instrument {name!r}, and there are only "
                f"{list(self.instruments)}"
            )
        pairs, structure, fields = self._read(name)
        leaves = [leaf for _, leaf in pairs]
        filled_by = {}
        for setting in exposure.settings:
            if setting not in self.settings:
                raise ValueError(
                    f"{what} names the setting {setting!r}, and there are only "
                    f"{list(self.settings)}"
                )
            for i, (_, new) in enumerate(self.settings[setting]._read(name)[0]):
                if new is None:
                    continue
                if i in filled_by:
                    raise ValueError(
                        f"{what} names the settings {filled_by[i]!r} and {setting!r}, "
                        f"which both set {fields[i]}"
                    )
                filled_by[i] = setting
                leaves[i] = new
        parts = Configuration(*jax.tree.unflatten(structure, leaves))
        for i, setting in filled_by.items():
            try:
                _check_owners(parts, pairs[i][0])
            except (TypeError, ValueError) as error:
                raise type(error)(
                    f"{what} with the setting {setting!r}, {fields[i]}: {error}"
                ) from error
        idle = _measured_already(parts, filled_by)
        for setting in exposure.settings:
            mine = {i for i, by in filled_by.items() if by == setting}
            if not mine:
                raise ValueError(
                    f"{what} names the setting {setting!r}, which changes nothing on "
                    f"the telescope, the detector {parts.instrument.detector!r} or the "
                    f"instrument {name!r}"
                )
            if mine <= idle:
                raise ValueError(
                    f"{what} names the setting {setting!r}, which changes only what "
                    "the measured zero point already contains"
                )
        return parts

    def _read(self, instrument: str):
        """Return what an exposure with one instrument reads: leaves, structure, names.

        A leaf is a pair of its path and its value, None included.
        """
        part = self.instruments[instrument]
        parts = (self.telescope, self.detectors[part.detector], part)
        owners = (
            "telescope",
            f"detectors[{part.detector!r}]",
            f"instruments[{instrument!r}]",
        )
        pairs, structure = jax.tree.flatten_with_path(parts, is_leaf=_is_none)
        fields = [
            owners[path[0].idx] + jax.tree_util.keystr(path[1:]) for path, _ in pairs
        ]
        return pairs, structure, fields

    def __str__(self) -> str:
        """Describe the parts in one line each."""
        drift, area = self.telescope.drift, self.telescope.area_m2
        area = f"{float(area):g} m2" if is_concrete(area) else "traced area"
        moves = f"drift in {', '.join(drift.names)}" if drift else "no drift"
        lines = [f"telescope: {area}, {moves}"]
        for name, detector in self.detectors.items():
            ny, nx = detector.grid.shape
            lines.append(f"detector {name!r}: {nx} x {ny} pixels")
        for name, part in self.instruments.items():
            band = part.rule.band
            kind = "images from" if part.makes_images else "sums from"
            lines.append(
                f"instrument {name!r}: {band.low_nm:g} to {band.high_nm:g} nm on "
                f"{part.detector!r}, {kind} {type(part.optics).__name__}, "
                f"gain from {type(part.gain).__name__}"
            )
        for name, changed in self.settings.items():
            fields = [
                jax.tree_util.keystr(path)[1:]
                for path, _ in jax.tree.leaves_with_path(changed)
            ]
            lines.append(f"setting {name!r}: {', '.join(fields)}")
        return "\n".join(lines)


def _measured_already(parts: Configuration, changed) -> set[int]:
    """Return which changed leaves only enter an area or a yield that is not applied.

    With a zero point that is the area and whatever the yield depends on: a value whose
    loss makes the yield a NaN.
    """
    leaves, structure = jax.tree.flatten(parts, is_leaf=_is_none)
    if not isinstance(parts.instrument.gain, ZeroPoint) or not is_concrete(leaves):
        return set()
    idle = set()
    with jax.ensure_compile_time_eval():
        for i in changed:
            lost = [x * jnp.nan if j == i else x for j, x in enumerate(leaves)]
            telescope, detector, _ = jax.tree.unflatten(structure, lost)
            applied = detector.quantum_yield(parts.instrument.rule.nodes_nm)
            if any(np.any(np.isnan(x)) for x in (telescope.area_m2, applied)):
                idle.add(i)
    return idle


def _check_owners(parts, path) -> None:
    """Run the constructor checks of every module that holds a changed leaf.

    Replacing a leaf does not construct anything, so nothing else runs them. The
    innermost owner comes first, because its message is the closest to the value.
    """
    owners, node = [], parts
    for key in path:
        if isinstance(key, jax.tree_util.GetAttrKey):
            node = getattr(node, key.name)
        else:
            node = node[key.idx if hasattr(key, "idx") else key.key]
        if isinstance(node, eqx.Module):
            owners.append(node)
    for owner in reversed(owners):
        if is_concrete(owner):
            for kind in type(owner).__mro__:
                if "__check_init__" in vars(kind):
                    vars(kind)["__check_init__"](owner)


def _fit(what, old, value) -> Array:
    """Return a value of a setting in the kind and shape of the array it replaces."""
    new = as_float_leaf(value) if is_param(old) else as_leaf(value)
    if new.dtype.kind != old.dtype.kind:
        raise TypeError(f"{what}: got {new.dtype} values for an array of {old.dtype}")
    try:
        return jnp.broadcast_to(new, old.shape).astype(old.dtype)
    except ValueError as error:
        raise ValueError(
            f"{what}: got a value of shape {new.shape} for an array of shape "
            f"{old.shape}"
        ) from error
