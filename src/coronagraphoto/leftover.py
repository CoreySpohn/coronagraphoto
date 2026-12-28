"""Starlight that no model explains: what it is made of, and which exposures share it.

A fit of a real star leaves light that is not noise: the optics are not quite those of
the model. A planet stands beside that light, and a law that does not know of it quotes
errors that are too small and finds planets that are not there. :class:`Leftover` says
what this light is made of::

    start = Leftover(
        names,
        parts=(
            Speckles(0.01),  # a weak wrong field beside the field of the star
            EvenLight(1e-9, "picture"),  # light that does not follow the star's image
            ModelErrors(0.005, Grain.from_width(5.0)),  # errors over larger scales
            PixelErrors(gain=0.01, place_px=0.02),  # each pixel for itself
        ),
    )

The few numbers of the parts come from the frames of the star itself, by
:func:`~coronagraphoto.learn_hyperparameters`, with the place left out that is asked
about::

    near = law(sky, observatory, seen, state, image=start)
    told = learn_hyperparameters(near, frames, without=[(east, north, radius)])
    after = law(sky, observatory, seen, state, image=told.leftover)
    scored, _ = after.given(frames)
"""

from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import replace
from typing import TYPE_CHECKING

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from hwoutils.leaves import as_float_leaf, is_concrete, optional
from hwoutils.numerics import safe_hypot, safe_sqrt
from jax import Array
from priorities import AbstractGrain

if TYPE_CHECKING:
    from coronagraphoto._leftover_light import LeftoverLight

__all__ = [
    "AbstractPart",
    "EvenLight",
    "Follows",
    "Leftover",
    "ModelErrors",
    "PixelErrors",
    "Share",
    "Speckles",
]

PICTURE = "picture"
"""The name of a correlation that is taken from the picture of a point source."""


class Share(eqx.Module):
    """A size of leftover light that depends on the distance from the star.

    Its logarithm runs in a straight line between two distances, and is constant beyond
    the ends.

    Attributes:
        at_arcsec: Distances from the star on the sky, rising.
        values: The size at each of them, above zero.
    """

    at_arcsec: Array = eqx.field(converter=as_float_leaf)
    values: Array = eqx.field(converter=as_float_leaf)

    def __check_init__(self):
        """Refuse values that do not go with the distances."""
        if self.at_arcsec.ndim != 1 or self.at_arcsec.shape != self.values.shape:
            raise ValueError(
                "a share needs one value for each distance, got "
                f"{self.values.shape} for {self.at_arcsec.shape}"
            )
        if is_concrete((self.at_arcsec, self.values)):
            finite = np.all(np.isfinite(self.at_arcsec) & np.isfinite(self.values))
            rising = finite and np.all(np.diff(self.at_arcsec) > 0)
            if not rising or not np.all(np.greater(self.values, 0)):
                raise ValueError(
                    "a share needs rising distances, and finite values above 0"
                )

    def at(self, distance_arcsec: Array) -> Array:
        """Return the size at some distances from the star on the sky."""
        logs = jnp.log(self.values)
        return jnp.exp(jnp.interp(distance_arcsec, self.at_arcsec, logs))


def _as_share(share) -> Share:
    """Take a number for a share that is the same at all distances."""
    if isinstance(share, Share):
        return share
    return Share([0.0], jnp.reshape(as_float_leaf(share), 1))


class AbstractPart(eqx.Module):
    """One cause of leftover starlight, with its size and how near pixels go together.

    Attributes:
        correlation: That of two pixels. ``None`` where each pixel has a value for
            itself, and ``"picture"`` where near pixels go together as in the picture of
            a point source (see :class:`Leftover`). Or a grain of your own, as
            ``priorities.Grain.from_width(5.0)`` for one of 5 pixels.
    """

    correlation: eqx.AbstractVar[AbstractGrain | str | None]

    def __check_init__(self):
        """Refuse a name that means nothing."""
        if isinstance(self.correlation, str) and self.correlation != PICTURE:
            raise ValueError(
                f"near pixels go together as in the {PICTURE!r} of a point source, by "
                f"a grain or not at all, got {self.correlation!r}"
            )

    @abstractmethod
    def size(self, light: "LeftoverLight") -> Array:
        """Return its standard deviation in electrons in each pixel, ``(E, ny, nx)``.

        Args:
            light: What the exposures say about the star, such as its modeled light.
        """

    @abstractmethod
    def scaled(self, factors: Array) -> "AbstractPart":
        """Return the part with its numbers times some factors, ``(count,)``."""

    @property
    def count(self) -> int:
        """How many numbers are learned."""
        return 1


class _RadialPart(AbstractPart):
    """A part whose numbers are its sizes at some distances from the star.

    Attributes:
        relative_rms: They, as a :class:`Share`.
    """

    relative_rms: eqx.AbstractVar[Share]

    def scaled(self, factors):
        """Return it with the value at each distance times a factor."""
        values = self.relative_rms.values * factors
        return replace(self, relative_rms=replace(self.relative_rms, values=values))

    @property
    def count(self) -> int:
        """One for each distance."""
        return self.relative_rms.values.size


class Speckles(_RadialPart):
    """The light of a weak wrong field beside the field of the star.

    A field ``e`` that the model lacks turns the light of the star's field ``E`` into
    ``abs(E + e)**2``. That adds two lights, with one number for both. ``2 Re(conj(E)
    e)`` is as large as the root of the light in the pixel times the smoothed light
    around it, times ``relative_rms``. ``abs(e)**2`` has the size ``relative_rms**2 /
    2`` times the light around. It is small, but it is all that there is where the star
    is dark.

    Attributes:
        relative_rms: Its size, one number or a :class:`Share` of a few distances. An
            error of a tenth of the field of the star makes one of 0.14.
        correlation: As for every part. The picture of a point source is the mean over
            all fields that a star may have.
    """

    relative_rms: Share = eqx.field(converter=_as_share)
    correlation: AbstractGrain | str | None = PICTURE

    def size(self, light):
        """Return its standard deviation in electrons."""
        share = self.relative_rms.at(light.distance_arcsec)
        around = jnp.maximum(light.around, 0.0)
        beside = share * safe_sqrt(jnp.maximum(light.starlight, 0.0) * around)
        return safe_hypot(beside, share**2 / 2 * around)


class EvenLight(AbstractPart):
    """Light that does not follow the image of the star, such as light scattered widely.

    Attributes:
        floor: Its standard deviation in a pixel for each electron that the star gives
            at the pupil: a number, or a map on the ``charge_grid`` of the detector. A
            map is learned as a whole.
        correlation: As for every part.
    """

    floor: Array = eqx.field(converter=as_float_leaf)
    correlation: AbstractGrain | str | None = None

    def __check_init__(self):
        """Refuse light without a size."""
        _refuse_nothing("the floor of even light", self.floor)

    def size(self, light):
        """Return its standard deviation in electrons."""
        size = light.starlight_e[:, None, None] * self.floor
        return jnp.broadcast_to(size, light.starlight.shape)

    def scaled(self, factors):
        """Return it with the floor times a factor."""
        return replace(self, floor=self.floor * factors[0])


class ModelErrors(_RadialPart):
    """What the model of the star has wrong, as a share of its smoothed light.

    The dark places of the model are where it has light cancel, and an error of the
    optics does not cancel there. So it is a share of the light around a pixel.

    Attributes:
        relative_rms: Its size, one number or a :class:`Share` of a few distances.
        correlation: As for every part. Errors of a model go over larger scales than a
            speckle: give a grain of some pixels.
    """

    relative_rms: Share = eqx.field(converter=_as_share)
    correlation: AbstractGrain | str | None = None

    def size(self, light):
        """Return its standard deviation in electrons."""
        return self.relative_rms.at(light.distance_arcsec) * light.around


class PixelErrors(AbstractPart):
    """What single pixels do wrong: how much light they count, and where they lie.

    Both are learned with one factor, since they look alike where light is not even.

    Attributes:
        gain: Error of what a pixel counts, as a share of the light in it.
        place_px: Error of its place, in pixels. It counts by the slope of the light.
        correlation: As for every part.
    """

    gain: Array = eqx.field(converter=as_float_leaf)
    place_px: Array = eqx.field(default=0.0, converter=as_float_leaf)
    correlation: AbstractGrain | str | None = None

    def __check_init__(self):
        """Refuse errors without a size."""
        _refuse_nothing("an error of single pixels", self.gain, self.place_px)

    def size(self, light):
        """Return its standard deviation in electrons."""
        power = (self.gain * light.starlight) ** 2
        return safe_sqrt(power + self.place_px**2 * light.slope_squared)

    def scaled(self, factors):
        """Return it with both errors times a factor."""
        gain, place_px = self.gain * factors[0], self.place_px * factors[0]
        return replace(self, gain=gain, place_px=place_px)


def _refuse_nothing(what, *values) -> None:
    """Refuse sizes that are below zero, no number, or zero everywhere."""
    if not is_concrete(values):
        return
    if not all(np.all(np.isfinite(x) & np.greater_equal(x, 0)) for x in values):
        raise ValueError(f"{what} is a finite standard deviation, and not below 0")
    if not any(np.any(value) for value in values):
        raise ValueError(f"{what} needs a size above 0. Leave the part out for none")


def as_place(place) -> tuple[float, float, float]:
    """Return a place ``(east, north, radius)`` as numbers of Python."""
    east, north, radius = map(float, place)
    return east, north, radius


class Follows(eqx.Module):
    """Leftover light that grows with a known number of each exposure.

    It is one pattern times that number, for each star. The mean of the number over the
    time on the star is taken out, since what does not change is in the leftover
    already. An exposure of which every pixel is rejected does not count in that mean.
    One with a few good pixels counts in full. If it stood far from the others the
    errors come out too large: leave it out.

    Attributes:
        what: ``"pointing"`` for the place of the star behind the mask, or the numbers
            of each exposure by its identity: one, or several that have a pattern each.
            Light is quadratic in a small tilt, so with the pointing go the steps of the
            star along x and y, in arcsec from its mean place, and their three products.
        width: Size of the light that one unit of the number adds, over that of the
            leftover itself. For the products of two steps it is squared. Infinite where
            nothing is known of it: the law then keeps of each pixel what no such
            pattern can make. That costs the light of a planet in one contrast of the
            exposures for each number, until the mean of the exposures alone is left,
            also for a step of next to nothing. None is infinite for numbers of your
            own. **For the pointing None is 7 for each lambda/D**, which the law takes
            from the band and the mirror. Behind 48 drawn mirrors and a vortex the
            light changed by up to 2.0 times itself (rms) in one lambda/D, and random
            light of a round pupil by 2.4 times. The rest is a margin of 3.

    **The 7 is an upper limit, and not a size.** Where near pixels go together, the law
    takes such a change as different from pixel to pixel, which a real one is not: it
    goes together over a speckle. So that no error comes out too small by this, the
    limit is raised to the most that near pixels can add up to. For two rolls and a step
    far below 0.08 lambda/D the error of a planet goes over to the one of no step. A
    draw of the law holds the whole limit, which is more than a telescope does.
    :func:`~coronagraphoto.frames.simulate` draws none of it: state a width to draw
    some.

    **A width that you give** is taken as it is, with the links between pixels. One
    matrix then links all pixels of all patterns, and a score of five exposures of 40 by
    40 pixels takes 11 s in place of 0.1 s. Coupled pixels are always in such a matrix.
    """

    what: str | dict[str, Array] = eqx.field(
        converter=lambda what: (
            what
            if isinstance(what, str)
            else {name: as_float_leaf(value) for name, value in what.items()}
        )
    )
    width: float | None = eqx.field(
        static=True, default=None, converter=optional(float)
    )

    def __check_init__(self):
        """Refuse a name that means nothing, and a width that leaves nothing."""
        if isinstance(self.what, str) and self.what != "pointing":
            raise ValueError(
                f"leftover light follows 'pointing' or numbers that are given for each "
                f"exposure, and not {self.what!r}"
            )
        if self.width is not None and not self.width > 0:
            raise ValueError(
                f"light that follows a number needs a width above 0, got {self.width}. "
                "Leave it out if nothing follows the number"
            )


def _as_follows(follows) -> tuple[Follows, ...]:
    if follows is None:
        follows = "pointing"
    if isinstance(follows, str | Follows):
        follows = (follows,)
    return tuple(f if isinstance(f, Follows) else Follows(f) for f in follows)


class Leftover(eqx.Module):
    """Starlight that the optics do not predict, one unknown per pixel.

    It has one pattern on the detector for each star, in all the exposures named here.
    They may turn the telescope or point at a reference star. They have to use one
    instrument with one filter, and are scored in one call, which integrates the light
    out. After a change that makes new speckles, name the exposures in another leftover.
    No exposure is in two.

    **It is a sum of parts**, which are independent of each other. Each is one cause,
    with a size in every pixel and a correlation from pixel to pixel: :class:`Speckles`,
    :class:`EvenLight`, :class:`ModelErrors`, :class:`PixelErrors`, or an
    :class:`AbstractPart` of your own.

    **One pattern for all of its exposures.** Its sizes are those beside the light of
    all of them together, and in each exposure it is as bright as the smoothed light
    there. An exposure without a good pixel does not count in this. Two causes whose
    sizes change from one exposure to the other in different ways are taken as one
    pattern nevertheless, so what one exposure says of the first is believed of the
    second. Give such exposures leftovers of their own.

    **The correlation** ``"picture"``. A wrong field ``e`` that is different at each
    place of the pupil has at two places of the image the correlation ``A(p - q)``, with
    ``A`` that of the field of a point source. Beside the field ``E`` of the star its
    light goes together as ``Re(conj(E(p)) E(q) A(p - q))``, and the mean of this over
    all fields of a star is ``abs(A)**2``: the picture of a point source, with side
    lights at fixed angles where a mask or a stop with holes gives it some. It is that
    of the optics alone, without the command of an exposure, for a point at four places
    halfway from the axis to the corners of the frame. Three things are not in it.

    - An error of the path that is strong at few waves across the mirror. Its side
      lights go together over the whole frame. Make such an error an unknown of the
      optics.
    - The change of the image of a point with its place, close to a phase mask.
      :func:`~coronagraphoto.near.law_near` follows the field at the place itself.
    - The drift that this light interferes with. That law knows it too.

    **An error of a few known shapes** moves the whole pattern together, and this takes
    only near pixels to go together: quoted errors are then too small, and no mark says
    so. State such an error by its shapes, as modes of ``Telescope.drift`` with
    ``tau_s=jnp.inf`` and ``squares=True`` in :func:`~coronagraphoto.visit.law`, or as a
    :class:`~coronagraphoto.visit.Shared` value of the optics.

    **A speckle is as wide as a planet.** Where no part links near pixels, this light
    cannot say how much of a planet is a speckle: another roll or a reference star has
    to, and in an exposure that is deep enough to show the speckle. A score of one roll
    without any link, or with one far weaker than the errors of single pixels, carries
    ``MISFIT_LEFT_OUT`` (:meth:`~coronagraphoto.visit.FrameLaw.turned_of`).

    **Two cameras that see the same speckles** get independent patterns, since the law
    does not know that link, and one pattern then counts as two. Score such a pair
    together only where rolls or a reference star take the pattern out of each camera by
    itself.

    **Two stars** have patterns that go together by ``common``. One pattern for both
    needs one place of the star on the mask, and one color.

    **Its photons** are not in the noise at the charge of the model. Where the leftover
    is brighter than the modeled light, give the law a ``noise_charge`` that holds the
    light that was seen, or errors come out too small.

    **It is light, so it lies on the** ``charge_grid`` **of the detector**, which has a
    rim around the recorded pixels where charge leaks in from outside of a window. It
    reaches the record through the coupling of the detector, also where the exposures
    state a noise of their own that has none.

    **What the links between pixels cost** is in ``priorities.Patterns``: two matrices
    of all pixels by all pixels, and a time that grows as the third power of their
    number. Where every part has ``correlation=None`` there is no such matrix.

    Attributes:
        exposures: Identities of all exposures that share it.
        parts: What it is made of, one part or several.
        common: Correlation of the patterns of two targets. It has to be said where the
            exposures have more than one: 1 is one pattern for all, 0 shares nothing.
            A number of Python, since it says how many patterns there are.
        follows: What grows with a number of the exposure: ``"pointing"``, a
            :class:`Follows`, or several. The pointing is followed unless you say
            otherwise, and counts for nothing where the star stands at one place behind
            the mask, as in two rolls about it. ``()`` says that nothing changes.
        smooth_px: Standard deviation, in pixels, of the smoothing that gives the light
            around a pixel. The numbers of the parts hold for this one only. The
            resolution of the camera is a good width.
        learned_from: Identities of the exposures whose frames gave the numbers.
        left_out: Places that did not count in that, as ``(east, north, radius)`` from
            the star in arcsec. A law refuses a planet of the same exposures elsewhere,
            because its light would be in the numbers that are to judge it.
        max_bytes: Most memory that a law may take for the links between pixels, or None
            for any, as in ``priorities.Patterns``.
    """

    exposures: tuple[str, ...] = eqx.field(static=True, converter=tuple)
    parts: tuple[AbstractPart, ...] = eqx.field(
        converter=lambda parts: (
            tuple(parts) if isinstance(parts, Iterable) else (parts,)
        )
    )
    common: float | None = eqx.field(
        default=None, static=True, converter=optional(float)
    )
    follows: tuple[Follows, ...] = eqx.field(default=None, converter=_as_follows)
    smooth_px: float = eqx.field(static=True, default=2.0)
    learned_from: tuple[str, ...] = eqx.field(
        static=True, default=(), converter=lambda names: tuple(names)
    )
    left_out: tuple[tuple[float, float, float], ...] = eqx.field(
        static=True, default=(), converter=lambda all_: tuple(map(as_place, all_))
    )
    max_bytes: int | None = eqx.field(static=True, default=20 * 2**30)

    def __check_init__(self):
        """Refuse light without a part."""
        if not self.parts or not all(isinstance(x, AbstractPart) for x in self.parts):
            raise ValueError(
                "say what the leftover light is made of, such as Speckles(0.01) and "
                f"PixelErrors(0.01), got {self.parts}"
            )

    @property
    def linked(self) -> bool:
        """Whether any part links near pixels."""
        return any(part.correlation is not None for part in self.parts)
