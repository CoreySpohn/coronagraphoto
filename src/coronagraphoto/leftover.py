"""Starlight that no model explains, and how to learn from frames how large it is.

A fit of a real star leaves light that is not noise: the optics are not quite those of
the model. A planet stands beside that light, and a law that does not know of it quotes
errors that are too small and finds planets that are not there. :class:`Leftover` says
what this light is made of, and what of it exposures share::

    start = Leftover(
        names,
        parts=(
            Speckles(0.01),  # a weak wrong field beside the field of the star
            EvenLight(1e-9, "picture"),  # light that does not follow the star's image
            ModelErrors(0.005, Grain.from_width(5.0)),  # errors over larger scales
            PixelErrors(gain=0.01, place_px=0.02),  # each pixel for itself
        ),
    )

Each part has a size in every pixel and says how near pixels go together. For speckles
that is as in the picture of a point source, which the optics give in two dimensions: a
speckle passes the same stop as a planet, so it has the same side lights. The few
numbers of the parts come from the frames of the star itself, by :func:`learn_leftover`,
with the place left out that is asked about::

    near = law(sky, observatory, seen, state, image=start)
    told, errors = learn_leftover(near, frames, without=[(east, north, radius)])
    scored, _ = law(sky, observatory, seen, state, image=told).given(frames)
"""

import math
import warnings
from abc import abstractmethod
from collections.abc import Iterable
from dataclasses import replace
from typing import ClassVar

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete, optional, refuse_if
from hwoutils.memory import MemoryLimit
from hwoutils.numerics import roundoff, safe_hypot, safe_sqrt
from hwoutils.status import PIXEL_UNKNOWN, is_unknown, status_names
from hwoutils.transforms import correlate_separable
from jax import Array
from priorities import (
    AbstractGrain,
    Gaussian,
    Grain,
    GridNoise,
    Part,
    Patterns,
    TabulatedGrain,
    pixel_root,
)
from skyscapes.light import sources

from coronagraphoto.observation import _draw, _response, _sum, _wavefront

__all__ = [
    "AbstractPart",
    "EvenLight",
    "Follows",
    "Leftover",
    "ModelErrors",
    "PixelErrors",
    "Share",
    "Speckles",
    "learn_leftover",
]

_REACH = 4  # tol: algorithm, half width of the smoothing in standard deviations
_PER_LOD = 7.0  # tol: physical, most that light changes in one lambda/D, over itself
_STRIDE = 1.2  # tol: algorithm, most that the logarithm of a number moves in one turn
_GAIN = 0.01  # tol: statistical, log density that is left to win when learning ends
_FAINT = 1e-4  # tol: algorithm, power of a wave over the strongest that is left out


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
            rising = np.all(np.diff(self.at_arcsec) > 0)  # false where one is NaN
            if not rising or not np.all(np.greater(self.values, 0)):
                raise ValueError("a share needs rising distances, and values above 0")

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
        alike: ``None`` where each pixel has a value for itself. ``"picture"`` where
            near pixels go together as in the picture of a point source, and
            ``"drawn out"`` where that is also drawn out along the radius by the width
            of the band (see :class:`Leftover`). Or a grain of your own, as
            ``priorities.Grain.from_width(5.0)`` for one of 5 pixels.
    """

    alike: eqx.AbstractVar[AbstractGrain | str | None]
    names: ClassVar[tuple[str, ...]] = "picture", "drawn out"

    def __check_init__(self):
        """Refuse a name that means nothing."""
        if isinstance(self.alike, str) and self.alike not in self.names:
            raise ValueError(
                f"near pixels go together as in one of {self.names}, by a grain or not "
                f"at all, got {self.alike!r}"
            )

    @property
    def likenesses(self) -> tuple[AbstractGrain | str | None, ...]:
        """How near pixels go together in each light of this cause, here in one."""
        return (self.alike,)

    def sizes(self, light: "LeftoverLight") -> tuple[Array, ...]:
        """Return :meth:`size` for each light of this cause."""
        return (self.size(light),)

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
        """How many numbers :func:`learn_leftover` learns."""
        return 1


class Speckles(AbstractPart):
    """The light of a weak wrong field beside the field of the star.

    A field ``e`` that the model lacks turns the light of the star's field ``E`` into
    ``abs(E + e)**2``. That adds two lights, with one number for both. ``2 Re(conj(E)
    e)`` is as large as the root of the light in the pixel times the smoothed light
    around it, times ``share``. ``abs(e)**2`` has the size ``share**2 / 2`` times the
    light around. It is small, but it is all that there is where the star is dark.

    Attributes:
        share: Its size, one number or a :class:`Share` of a few distances. An error of
            a tenth of the field of the star makes one of 0.14.
        alike: How near pixels go together in the first light. ``"field"`` is that
            beside the star's own field, as the optics have it: it has the signs of that
            field, which change from one speckle of the star to the next. ``"picture"``
            is the mean of this over all fields of a star. ``"optics"`` takes the field
            from optics that carry an error of the pupil to the image, and from others
            the picture. The second light always goes together as the picture. A grain
            of your own, or None, is for both.
    """

    share: Share = eqx.field(converter=_as_share)
    alike: AbstractGrain | str | None = "optics"
    names: ClassVar[tuple[str, ...]] = "optics", "field", "picture"

    @property
    def likenesses(self):
        """That of the light beside the star's, and that of the wrong field alone."""
        alone = "picture" if isinstance(self.alike, str) else self.alike
        return self.alike, alone

    def sizes(self, light):
        """Return the size of each of the two."""
        share = self.share.at(light.distance_arcsec)
        around = jnp.maximum(light.around, 0.0)
        beside = share * safe_sqrt(jnp.maximum(light.starlight, 0.0) * around)
        return beside, share**2 / 2 * around

    def size(self, light):
        """Return its standard deviation in electrons."""
        return safe_hypot(*self.sizes(light))

    def scaled(self, factors):
        """Return it with the value at each distance times a factor."""
        return replace(self, share=_scaled(self.share, factors))

    @property
    def count(self) -> int:
        """One for each distance."""
        return self.share.values.size


class EvenLight(AbstractPart):
    """Light that does not follow the image of the star, such as light scattered widely.

    Attributes:
        floor: Its standard deviation in a pixel for each electron that the star gives
            at the pupil: a number, or a map on the ``charge_grid`` of the detector. A
            map is learned as a whole.
        alike: As for every part.
    """

    floor: Array = eqx.field(converter=as_float_leaf)
    alike: AbstractGrain | str | None = None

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


class ModelErrors(AbstractPart):
    """What the model of the star has wrong, as a share of its smoothed light.

    The dark places of the model are where it has light cancel, and an error of the
    optics does not cancel there. So it is a share of the light around a pixel.

    Attributes:
        share: Its size, one number or a :class:`Share` of a few distances.
        alike: As for every part. Errors of a model go over larger scales than a
            speckle: give a grain of some pixels.
    """

    share: Share = eqx.field(converter=_as_share)
    alike: AbstractGrain | str | None = None

    def size(self, light):
        """Return its standard deviation in electrons."""
        return self.share.at(light.distance_arcsec) * light.around

    def scaled(self, factors):
        """Return it with the value at each distance times a factor."""
        return replace(self, share=_scaled(self.share, factors))

    @property
    def count(self) -> int:
        """One for each distance."""
        return self.share.values.size


class PixelErrors(AbstractPart):
    """What single pixels do wrong: how much light they count, and where they lie.

    Both are learned with one factor, since they look alike where light is not even.

    Attributes:
        gain: Error of what a pixel counts, as a share of the light in it.
        place_px: Error of its place, in pixels. It counts by the slope of the light.
        alike: As for every part.
    """

    gain: Array = eqx.field(converter=as_float_leaf)
    place_px: Array = eqx.field(default=0.0, converter=as_float_leaf)
    alike: AbstractGrain | str | None = None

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


def _scaled(share, factors) -> Share:
    return replace(share, values=share.values * factors)


def _refuse_nothing(what, *values) -> None:
    """Refuse sizes that are below zero, or zero everywhere."""
    if not is_concrete(values):
        return
    if not all(np.all(np.greater_equal(value, 0)) for value in values):
        raise ValueError(f"{what} is a standard deviation, and not below 0")
    if not any(np.any(value) for value in values):
        raise ValueError(f"{what} needs a size above 0. Leave the part out for none")


def _as_place(place) -> tuple[float, float, float]:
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


_POINTING = Follows("pointing")


def _as_follows(follows) -> tuple[Follows, ...]:
    if follows is None:
        follows = "pointing"
    if isinstance(follows, str | Follows):
        follows = (follows,)
    return tuple(f if isinstance(f, Follows) else Follows(f) for f in follows)


class Leftover(eqx.Module):
    """Starlight that the optics do not predict, one unknown per pixel.

    It has one pattern on the detector for each star, in all the exposures named here.
    Its sizes are those beside their light together, and in each exposure it is as
    bright as the smoothed light there. They may turn the telescope or point at a
    reference star. They have to use one instrument, and are scored in one call, which
    integrates the light out. After a change that makes new speckles, name the exposures
    in another leftover. No exposure is in two.

    **It is a sum of parts**, which are independent of each other. Each is one cause,
    with a size in every pixel and a likeness from pixel to pixel: :class:`Speckles`,
    :class:`EvenLight`, :class:`ModelErrors`, :class:`PixelErrors`, or an
    :class:`AbstractPart` of your own. The numbers that :func:`learn_leftover` finds in
    the frames of the star are what makes the quoted error of a planet hold.

    **The likeness of two pixels** ``p`` and ``q`` of a speckle is taken from the
    optics. A wrong field ``e`` that is different at each place of the pupil has at two
    places of the image the correlation ``A(p - q)``, with ``A`` that of the field of a
    point source. Beside the field ``E`` of the star its light goes together as ``Re(
    conj(E(p)) E(q) A(p - q))``: as far as a speckle reaches, and with the signs of the
    star's own speckles. The mean of this over all fields of a star is ``abs(A)**2``,
    the picture of a point source, with side lights at fixed angles where a mask or a
    stop with holes gives it some. Light of ``e`` alone always goes together so. Both
    are taken from the image of the star in the model, and of a point at four places
    halfway from the star to the corners of the frame. A likeness ``"drawn out"`` holds
    light of the whole band: a speckle lies farther from the star the longer the
    wavelength is, so its light is a streak. That beside the field of the star has this
    in it.

    **What the field is worth.** A telescope had 30 nm of ripples that its model knows,
    and 3 nm that it does not, whose light was 50 times the noise. At places without a
    planet, 2 to 4 lambda/D from each of 48 stars, the flux in one exposure scattered by
    1.4 to 1.6 times its quoted error with the field, and by 1.8 to 2.0 times with the
    picture. The real error with the picture was 1.5 to 1.7 times that with the field.
    With five times the light the field gave 1.5 to 1.8. So ask such places around your
    own star. Where the model of the star is poor the two hardly differ.

    **Close to a phase mask** the image of a point changes with its place, and this
    takes one for the whole frame. Behind a vortex of charge 6 and a stop with three
    holes the real error of a planet was 1.14 times the quoted one at 2.5 lambda/D, 1.09
    at 4 and 1.05 at 5, with the picture and errors alone. With a round stop it was
    1.12, 1.03 and 1.02, and without a mask 1.00 behind either. Beside the fields of 100
    stars, at 4 lambda/D, it was 0.93 to 1.06 with the field and 0.84 to 1.85 with the
    picture. Beside two of them at 2.5 it was 1.01 and 1.11 with the field.
    :func:`~coronagraphoto.near.law_near` follows the field at the place itself.

    **What the links between pixels cost** is in ``priorities.Patterns``: two matrices
    of all pixels by all pixels, and a time that grows as the third power of their
    number. A likeness that is drawn out, or beside the field of the star, takes a third
    matrix and several times as long to make as a score. Where every part has
    ``alike=None`` there is no such matrix.

    **Two cameras that see the same speckles** get independent patterns, since the law
    does not know that link, and one pattern then counts as two. With a single roll,
    and both cameras limited by speckles in one band, the quoted error of a planet is
    0.7 of the real one. With a spectrograph it is lower, because each of its channels
    counts as one more pattern. So score such a pair together only where rolls or a
    reference star take the pattern out of each camera by itself.

    **Two stars** have patterns that go together by ``common``. One pattern for both
    needs one place of the star on the mask, and one color. Speckles grow with the
    wavelength and fade with its square. If the mean wavelengths of two stars in the
    band differ by 3 percent, a speckle of theirs differs by 6 percent in light and at
    5 lambda/D by 0.15 lambda/D in place. The picture is that of the first star.

    **It is light and not field.** A static wavefront error that the optics do not hold
    also interferes with the drift, and the law does not know that part.
    :func:`~coronagraphoto.near.law_near` follows the field, beside one planet and for
    errors that are stated.

    **It stands for errors of many shapes**, more than there are pixels under a planet.
    An error of a few shapes moves the whole pattern together, and this takes only near
    pixels to go together. For 5 nm in each of three modes real errors of a planet were
    2.5 times the quoted ones with rolls 40 degrees apart, and 2.9 times with 10 degrees
    (200 visits each, with ``alike=None``). **No mark says so**: 7 percent of these
    visits had one. State such an error by its shapes, as modes of ``Telescope.drift``
    with ``tau_s=jnp.inf``, and give :func:`~coronagraphoto.visit.law`
    ``squares=True``. The ratio was then 0.96 and 0.92. A
    :class:`~coronagraphoto.visit.Shared` value of the optics gave 1.03 and 1.00. It is
    taken as a straight line, so it is right only beside a larger error that is known:
    without one, at 10 nm, its ratio was 26, and that of the drift 1.12.

    **A speckle is as wide as a planet.** Where no part links near pixels each has a
    value for itself, and then this light cannot say how much of a planet is a speckle:
    another roll or a reference star has to. With many independent speckles, a planet
    that one roll sees had real errors of 1.8 times the quoted ones on pixels of half a
    lambda/D, and 3.3 times on pixels half as wide. With a second roll that moves it by
    0.5 lambda/D they were 1.10 and 1.9 times, by 1 lambda/D 1.04 and 1.4. A score of
    one roll without any link carries ``MISFIT_LEFT_OUT``.

    **Its photons** are not in the noise at the charge of the model. Where the leftover
    is brighter than the modeled light, give the law a ``noise_charge`` that holds the
    light that was seen, or errors come out too small.

    **It is light, so it lies on the** ``charge_grid`` **of the detector**, which has a
    rim around the recorded pixels where charge leaks in from outside of a window. It
    reaches the record through the coupling of the detector, also where the exposures
    state a noise of their own that has none.

    Attributes:
        exposures: Identities of all exposures that share it.
        parts: What it is made of, one part or several.
        common: Correlation of the patterns of two targets. It has to be said where the
            exposures have more than one: 1 is one pattern for all, 0 shares nothing.
            A number of Python, since it says how many patterns there are.
        follows: What grows with a number of the exposure: ``"pointing"``, a
            :class:`Follows`, or several. The pointing is followed unless you say
            otherwise, and counts for nothing where the star stands at one place behind
            the mask, as in two rolls about it. Without that, errors beside a dither of
            0.08 lambda/D came out 10 times too small. ``()`` says that nothing changes.
        smooth_px: Standard deviation, in pixels, of the smoothing that gives the light
            around a pixel. The numbers of the parts hold for this one only. The
            resolution of the camera is a good width.
        learned_from: Identities of the exposures whose frames gave the numbers.
        left_out: Places that did not count in that, as ``(east, north, radius)`` from
            the star in arcsec. A law refuses a planet of the same exposures elsewhere,
            because its light would be in the numbers that are to judge it.
        max_bytes: Most memory that a law may take for the links between pixels, or None
            for any.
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
        static=True, default=(), converter=lambda all_: tuple(map(_as_place, all_))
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
        return any(part.alike is not None for part in self.parts)


class LeftoverLight(eqx.Module):
    """What a law takes a leftover from, for the exposures of one group of pixels.

    Attributes:
        leftover: The leftover, as it stands in the law.
        starlight: Modeled electrons of the star before pixels are coupled,
            ``(E, ny, nx)`` on ``detector.charge_grid``.
        starlight_e: Electrons that the star gives at the pupil, ``(E,)``.
        adds: What an electron adds to the record, ``(E, 1, 1)`` or for each pixel.
        distance_arcsec: Distance of each pixel from the star, on the sky.
        place_arcsec: Where the star is on the detector ``(E, 2)``, on the sky.
        live_time_s: Time in which each exposure collects light, ``(E,)``. Zero for one
            of which nothing was recorded.
        grains: How near pixels go together in each light of each part, or None.
        stars: For each exposure the number of its star, or -1 for one that the leftover
            does not name.
        lod_arcsec: The wavelength over the diameter of the mirror, on the sky.
        still: Whether every star is known to stand at one place behind the mask.
        coupled: Whether neighboring pixels are coupled in the law.
        limit_scale: Factor on the limit of light that follows the pointing.
    """

    leftover: Leftover
    starlight: Array
    starlight_e: Array
    adds: Array
    distance_arcsec: Array
    place_arcsec: Array
    live_time_s: Array
    grains: tuple[AbstractGrain | None, ...]
    names: tuple[str, ...] = eqx.field(static=True)
    stars: tuple[int, ...] = eqx.field(static=True)
    lod_arcsec: Array = eqx.field(default=1.0, converter=as_float_leaf)
    still: bool = eqx.field(static=True, default=False)
    coupled: bool = eqx.field(static=True, default=False)
    limit_scale: Array = eqx.field(default=1.0, converter=as_float_leaf)

    @property
    def around(self) -> Array:
        """The smoothed light of the star around each pixel, ``(E, ny, nx)``."""
        return _smooth(self.starlight, self.leftover.smooth_px)

    @property
    def slope_squared(self) -> Array:
        """How steep the light of the star is, in electrons per pixel, squared."""
        return sum(_slope(self.starlight, axis) ** 2 for axis in (1, 2))

    def of_one_pattern(self) -> "LeftoverLight":
        """Return the light with the same image of a star in all of its exposures.

        They share one pattern, which has one image of the star to stand beside: that
        of their light together. In each exposure it is as bright as the smoothed light
        of that exposure. A pixel in which two exposures differ more than their
        neighborhoods says nothing on how the pattern differs there.
        """
        stars = jnp.array(self.stars)
        same = (stars[:, None] == stars) & (self.live_time_s > 0)
        # Where no exposure of a star has data, all of them say how bright it would be.
        same = jnp.where(
            jnp.any(same, axis=1, keepdims=True), same, stars == stars[:, None]
        )
        whole = jnp.einsum("ef,fyx->eyx", 1 * same, self.starlight)
        around = _smooth(whole, self.leftover.smooth_px)
        lit = around > 0
        ratio = jnp.where(lit, self.around / jnp.where(lit, around, 1.0), 0.0)
        return replace(self, starlight=whole * ratio)

    def patterns(self) -> Patterns:
        """Return the unknown patterns of these exposures."""
        one, frame = self.leftover, self.starlight.shape
        sees = jnp.array(self.stars)[:, None, None] >= 0
        light = self.of_one_pattern()
        sizes = [size for part in one.parts for size in part.sizes(light)]
        each = jnp.stack([jnp.broadcast_to(size, frame) for size in sizes])
        power = jnp.where(sees, each, 0.0) ** 2
        size = safe_sqrt(jnp.sum(power, axis=0)) * self.adds
        parts = ()
        if one.linked:
            # One pattern serves all exposures, so its links are those of their mean.
            sizes = safe_sqrt(jnp.sum(power, axis=1))
            parts = tuple(map(Part, sizes, self.grains))
        loads, free, limits = self._tables()
        patterns = Patterns(size, loads, free, parts, max_bytes=one.max_bytes)
        if limits is None:
            return patterns
        most = patterns.most() * size
        limits = limits[:, :, None, None] * most[:, None]
        return replace(patterns, limits=limits)

    def recorded(self, seen) -> "LeftoverLight":
        """Return the light where some exposures show nothing.

        Args:
            seen: Whether a pixel of each exposure is good, ``(E,)``.
        """
        return replace(self, live_time_s=jnp.where(seen, self.live_time_s, 0.0))

    def _tables(self) -> tuple[Array | None, Array | None, Array | None]:
        """Return the exposures by patterns: with a size, without, and limits."""
        one, count = self.leftover, max(self.stars) + 1
        stars = jnp.array(self.stars)
        # An exposure that sees nothing of it has a size of zero, and any load will do.
        if count == 1 or one.common == 1:
            loads = [jnp.ones((len(stars), 1))]
        else:
            both = jnp.full((count, count), one.common)
            root = jnp.linalg.cholesky(jnp.fill_diagonal(both, 1.0, inplace=False))
            loads = [root[stars]]
        free, limits = [], []
        for each in one.follows:
            pointing, width, into = isinstance(each.what, str), each.width, loads
            if pointing and self.still:
                continue
            number, power = self._numbers(each.what)
            columns = 1.0 * (stars[:, None] == jnp.arange(count))
            columns = (columns[:, :, None] * number[:, None, :]).reshape(len(stars), -1)
            if width is None and pointing:
                width = _PER_LOD / self.lod_arcsec
                columns = self.limit_scale * columns
                # Coupled pixels are in one matrix anyway, and cannot leave before it.
                if not self.coupled:
                    into = limits
            elif width is None or math.isinf(width):
                width, into = 1.0, free
            into.append(jnp.tile(width**power, count) * columns)
        if loads[0].shape[1] == len(loads) == 1:
            loads = []
        return tuple(
            jnp.concatenate(each, axis=1) if each else None
            for each in (loads, free, limits)
        )

    def _numbers(self, what) -> tuple[Array, np.ndarray]:
        """Return what a leftover follows, ``(E, k)``, and the power of its width."""
        if isinstance(what, str):
            x, y = self._from_mean(self.place_arcsec).T
            products = self._from_mean(jnp.stack((x * x, x * y, y * y), axis=-1))
            steps = jnp.stack((x, y), axis=-1)
            return jnp.concatenate((steps, products), axis=1), np.array([1, 1, 2, 2, 2])
        mine = [
            name for name, star in zip(self.names, self.stars, strict=True) if star >= 0
        ]
        missing = [name for name in mine if name not in what]
        if missing:
            raise ValueError(f"leftover light follows a number that {missing} lack")
        some = jnp.ravel(what[mine[0]])
        number = jnp.stack(
            [jnp.ravel(what[name]) if name in mine else 0 * some for name in self.names]
        )
        return self._from_mean(number), np.ones(some.size)

    def _from_mean(self, number: Array) -> Array:
        """Return numbers ``(E, k)`` from their mean over the time on each star.

        So an exposure says the same as its parts.
        """
        stars = jnp.array(self.stars)
        of_star = stars[:, None] == jnp.arange(max(self.stars) + 1)
        time_s = self.live_time_s[:, None] * of_star
        all_s = jnp.sum(time_s, axis=0)[:, None]
        mean = (time_s.T @ number / jnp.where(all_s > 0, all_s, 1.0))[stars]
        # Equal numbers have a rounded mean. A pattern of no known size would take the
        # rest for a change, and with it all that the exposures share.
        size = jnp.maximum(jnp.abs(number), jnp.abs(mean))
        rounded = roundoff(size, n_ops=2 * len(stars))
        return jnp.where(jnp.abs(number - mean) > rounded, number - mean, 0.0)


def _smooth(images: Array, smooth_px: float) -> Array:
    """Return images smoothed by a normal curve of some pixels."""
    reach = math.ceil(_REACH * smooth_px)
    steps = np.arange(-reach, reach + 1) / (smooth_px or 1.0)
    taps = np.exp(-0.5 * steps**2) / np.sum(np.exp(-0.5 * steps**2))
    return jax.vmap(lambda image: correlate_separable(image, taps, taps, mode="edge"))(
        images
    )


def _slope(images: Array, axis: int) -> Array:
    """Return the change of images from pixel to pixel along an axis.

    It is that of their Fourier series, continued as in a mirror at the edges.
    """
    size = images.shape[axis]
    both = jnp.concatenate((images, jnp.flip(images, axis)), axis)
    waves = 2j * np.pi * np.fft.rfftfreq(2 * size)
    waves[-1] = 0.0  # the shortest wave has no slope at a pixel
    waves = jnp.expand_dims(waves, tuple(range(1, images.ndim - axis)))
    slope = jnp.fft.irfft(jnp.fft.rfft(both, axis=axis) * waves, 2 * size, axis)
    return jax.lax.slice_in_dim(slope, 0, size, axis=axis)


def limit_moments(pixels, good) -> tuple[Array | float, Array | float]:
    """Return what the limit on light in a law adds to the mean of its chi square.

    Neighbors count as independent, so the sum has one small matrix for each pixel.

    Args:
        pixels: The ``SetLaw`` of one group of exposures.
        good: Which pixels are data, ``(E, ny, nx)``.

    Returns:
        The trace of the matrix that the limit has in units of the whole covariance,
        and that of its square.
    """
    image = pixels.image
    if image is None or image.limits is None:
        return 0.0, 0.0
    variance = pixels.noise.variance
    noise = GridNoise(jnp.zeros_like(variance), variance)
    root = pixel_root(noise, replace(image, parts=()), good)
    white = root.whiten(jnp.stack(image.columns()[2], axis=-1))
    gram = jnp.einsum("eyxm,eyxn->mnyx", white, white)
    return jnp.einsum("mmyx->", gram), jnp.sum(gram**2)


def _lod_arcsec(ready) -> Array | float:
    """Return one wavelength over the diameter of the mirror, in arcsec on the sky."""
    instrument, telescope = ready.instrument, ready.telescope
    diameter = telescope.diameter_m
    if diameter is None:
        diameter = instrument.optics.diameter_m
    if diameter is None:
        diameter = 2 * jnp.sqrt(instrument.collecting_area_m2(telescope) / jnp.pi)
    return lambda_d_to_arcsec(1.0, instrument.rule.band.center_nm, diameter)


def light_of(
    leftover, exposures, prepared, starlight, starlight_e, adds, *, coupled=False
) -> LeftoverLight:
    """Return what one group of exposures says about its leftover.

    Args:
        leftover: The leftover, which names some of the exposures.
        exposures: The exposures of the group.
        prepared: The same as numbers.
        starlight: As :class:`LeftoverLight` has it.
        starlight_e: As there.
        adds: As there.
        coupled: Whether neighboring pixels are coupled in the law that takes it.
    """
    targets, stars = [], []
    for each in exposures:
        if each.identity not in leftover.exposures:
            stars.append(-1)
            continue
        if each.target not in targets:
            targets.append(each.target)
        stars.append(targets.index(each.target))
    if len(targets) > 1:
        if leftover.common is None:
            raise ValueError(
                f"the targets {targets} are in one leftover. Say how far their "
                "patterns go together: common=1 for one pattern, common=0 for one of "
                "each"
            )
        least = -1 / (len(targets) - 1)
        if not least < leftover.common <= 1:
            raise ValueError(
                f"common is a correlation of {len(targets)} patterns, above "
                f"{least:.2g} and up to 1, got {leftover.common}"
            )
    grid = prepared[0].detector.charge_grid
    x, y = grid.coordinates()
    places, distances, middles = [], [], []
    for each, one in zip(exposures, prepared, strict=True):
        where = _offsets(one)
        here = jnp.stack(one.pointing.at(0.5).detector_offsets_arcsec(*where[0], -1))
        if each.identity in leftover.exposures:
            starlight_e = _refuse_own(leftover, each, one, where, starlight_e)
        drawn = one.magnified(here)
        if one.instrument.pose is not None:
            drawn = drawn + one.instrument.pose.shift_arcsec
        # The star may stand on the middle of a pixel, where a root has no slope.
        far = safe_hypot(x - drawn[0], y - drawn[1]) / one.magnified(1.0)
        places.append(here)
        distances.append(far)
        middles.append(drawn)
    names = tuple(each.identity for each in exposures)
    # A place that nobody stated is the axis, also where no number is known yet.
    mine = [each for each, star in zip(exposures, stars, strict=True) if star >= 0]
    on_axis = all(each.pointing.offset_mas is None for each in mine)
    named = [i for i, star in enumerate(stars) if star >= 0]
    middle = sum(middles[i] for i in named) / len(named)
    light = LeftoverLight(
        leftover,
        starlight,
        starlight_e,
        adds,
        jnp.stack(distances),
        jnp.stack(places),
        jnp.stack([one.plan.live_time_s for one in prepared]),
        _grains_of(leftover, prepared[named[0]], middle),
        names,
        tuple(stars),
        _lod_arcsec(prepared[0]),
        still=on_axis and len({each.settings for each in mine}) == 1,
        coupled=coupled,
    )
    moved = light._from_mean(light.place_arcsec)
    if is_concrete(moved):
        light = replace(light, still=not np.any(moved))
    return light


def _grains_of(leftover, ready, star_arcsec) -> tuple[AbstractGrain | None, ...]:
    """Return how near pixels go together in each light, as the optics have it.

    Args:
        leftover: The leftover.
        ready: One of its exposures.
        star_arcsec: Where the star is on the detector.
    """
    alikes = [alike for part in leftover.parts for alike in part.likenesses]
    asked = {alike for alike in alikes if isinstance(alike, str)}
    if not asked:
        return tuple(alikes)
    instrument, grid = ready.instrument, ready.detector.charge_grid
    if instrument.camera is not None:
        raise ValueError(
            "a spectrograph shows no picture of a point source on its detector: give "
            "each part of the leftover light a grain, or alike=None"
        )
    if "optics" in asked:
        asked.add("field" if _carries_errors(instrument.optics) else "picture")
    if asked & {"field", "drawn out"}:
        _admit_table(grid.shape, leftover.max_bytes)
    table, lost, far, light = _picture(ready, star_arcsec)
    table = refuse_if(
        lost > 0,
        table,
        "these optics show no point source halfway between the star and the corners of "
        "the frame, so they cannot say how the pixels of a speckle go together. Give "
        "the parts of the leftover light a grain of your own as alike",
    )
    made = {"picture": Grain(table)}
    nodes_nm = tuple(map(float, instrument.rule.nodes_nm))
    if "drawn out" in asked:
        star_px = grid.unit_to_pixel(*star_arcsec)
        made["drawn out"] = TabulatedGrain(_drawn_out(table, nodes_nm, light, star_px))
    if "field" in asked:
        light = refuse_if(
            far,
            light,
            "the frame reaches farther from a point halfway to its corners than these "
            "optics show an image, so they give no field for the speckles. Cut a "
            "window out of the frames, sample the pupil finer, or take "
            'Speckles(..., alike="picture")',
        )
        made["field"] = TabulatedGrain(
            _beside_star(ready, nodes_nm, light, star_arcsec)
        )
    made["optics"] = made.get("field", made["picture"])
    return tuple(made[x] if isinstance(x, str) else x for x in alikes)


def _carries_errors(optics) -> bool:
    """Say whether an optic carries an error of its pupil to the image."""
    try:
        optics.pupil_axes_m()
    except NotImplementedError:
        return False
    return True


def _admit_table(frame, max_bytes) -> None:
    """Refuse a table of all pixels by all pixels before it takes the memory."""
    pixels = math.prod(frame)
    needs = 3 * 8 * pixels**2
    if max_bytes is not None and needs > max_bytes:
        raise MemoryLimit(
            f"speckles beside the field of the star link all {pixels} pixels by a "
            f"table, which takes {needs / 2**30:.3g} GiB with the matrices of a score, "
            f"more than max_bytes = {max_bytes / 2**30:.3g} GiB. Cut a window out of "
            'the frames, raise max_bytes, or take Speckles(..., alike="picture"), '
            "which needs two thirds of it"
        )


def _halfway(grid, star_arcsec) -> tuple[Array, Array, Array]:
    """Return four places halfway from the star to the corners of a frame.

    Each is on the middle of a pixel: the places ``(4, 2)``, their rows and columns.
    """
    (ny, nx), corners = grid.shape, grid.corners().T
    columns, rows = (
        jnp.clip(jnp.round((edge + star) / 2), 0, size - 1).astype(int)
        for edge, star, size in zip(
            grid.unit_to_pixel(*corners),
            grid.unit_to_pixel(*star_arcsec),
            (nx, ny),
            strict=True,
        )
    )
    return jnp.stack(grid.pixel_to_unit(columns, rows), axis=-1), rows, columns


def _by_step(images, known, rows, columns) -> Array:
    """Return the mean of images by the step from a pixel, ``(2 ny - 1, 2 nx - 1)``.

    The frame cuts off other wings of each. So the image at a step from its point is the
    mean of those that reach as far, and where the optics know it.
    """
    _, ny, nx = images.shape

    def from_point(image, row, column):
        wide = jnp.pad(image, ((ny - 1, ny - 1), (nx - 1, nx - 1)))
        return jax.lax.dynamic_slice(wide, (row, column), (2 * ny - 1, 2 * nx - 1))

    images = jnp.where(known, images, 0.0)
    seen = jnp.sum(jax.vmap(from_point)(images, rows, columns), axis=0)
    counts = 1 * jnp.broadcast_to(known, images.shape)
    reached = jnp.sum(jax.vmap(from_point)(counts, rows, columns), axis=0)
    return seen / jnp.maximum(reached, 1)


def _around_zero(table, grid) -> Array:
    """Return a table by the step as a Fourier transform takes it, on a wider grid."""
    ends = [(0, n - size) for n, size in zip(grid, table.shape, strict=True)]
    return jnp.roll(jnp.pad(table, ends), [-(n // 2) for n in table.shape], (0, 1))


@eqx.filter_jit
def _picture(ready, star_arcsec) -> tuple[Array, Array, Array, Array]:
    """Return how the light of two pixels goes together in the picture of a point.

    Returns:
        The correlation by the step between two pixels ``(2 ny - 1, 2 nx - 1)``, the
        light that the optics could not place, whether the frame reaches farther than
        an image, and the light of the star at each node.
    """
    instrument, detector, scene = ready.instrument, ready.detector, ready.scene
    window = ready.start_s, ready.stop_s, ready.telescope.observer
    flux = sources(scene, ready.passband, *window).flux[0]
    light = flux * instrument.response(ready.telescope, detector)
    light = light * instrument.rule.weights_nm
    nodes = jnp.asarray(instrument.rule.nodes_nm), light
    rest = detector.cells(), _wavefront(ready, None), instrument.pose
    ny, nx = detector.charge_grid.shape
    places, rows, columns = _halfway(detector.charge_grid, star_arcsec)
    if instrument.pose is not None:
        places = places - instrument.pose.shift_arcsec

    def picture(place):
        draw, _ = instrument.optics.drawing(place, None, *rest)

        def at_node(node):
            return _draw(draw, node[0][None], node[1][None], 0.0)

        image, lost = _sum(at_node, nodes)
        image = detector.gather(image)
        return image.data, ~is_unknown(image.status), lost

    seen, known, lost = jax.lax.map(picture, places)
    table = _around_zero(_by_step(seen, known, rows, columns), (2 * ny, 2 * nx))
    # A field without the phases that the optics add has the same light at two opposite
    # steps, and so has a correlation. Those phases are in the transform of a picture.
    power = jnp.abs(jnp.fft.rfft2(table))
    # A picture is light that a pixel has summed once. In the covariance of two pixels
    # both of them sum.
    box = np.sinc(np.fft.fftfreq(2 * ny))[:, None] * np.sinc(np.fft.rfftfreq(2 * nx))
    table = jnp.fft.irfft2(power * box, (2 * ny, 2 * nx))
    steps = np.ix_(*(np.arange(1 - n, n) % (2 * n) for n in (ny, nx)))
    return table[steps] / table[0, 0], jnp.sum(lost), ~jnp.all(known), light


@eqx.filter_jit
def _drawn_out(table: Array, nodes_nm: tuple[float, ...], light, star_px) -> Array:
    """Return how pixels go together where the light of a band is drawn out.

    At the mean wavelength the light is a pattern ``s`` whose pixels go together by a
    table. At another it is the same pattern, as much larger as the wavelength is
    longer, about the star. So a pixel sums ``w_v s(p c_v)`` as :func:`_sum_waves` has
    it, and the power of the waves is that of ``s``.

    Args:
        table: Correlation by the step between two pixels ``(2 ny - 1, 2 nx - 1)``.
        nodes_nm: Wavelengths of the band.
        light: Light of the star at each of them.
        star_px: Column and row of the star in the frame.

    Returns:
        The correlation ``(ny * nx, ny * nx)``.
    """
    frame = [(size + 1) // 2 for size in table.shape]
    shrink, wide = _over_band(nodes_nm, light, frame)
    power = jnp.maximum(jnp.fft.rfft2(_around_zero(table, wide)).real, 0.0)
    twice = np.full(power.shape[1], 2.0)  # a wave and the one the other way
    twice[[0, -1]] = 1.0
    waves = np.fft.fftfreq(wide[0]), np.fft.rfftfreq(wide[1])
    weights = jnp.broadcast_to(light[:, None, None], (len(light), *frame))
    return _sum_waves(power * twice, waves, weights, shrink, star_px, frame)


@eqx.filter_jit
def _beside_star(ready, nodes_nm: tuple[float, ...], light, star_arcsec) -> Array:
    """Return how light goes together that a wrong field makes with that of the star.

    A path error that is different at each place of the pupil makes a field ``e``, whose
    waves have the power of those in the field of a point source. Beside the field ``E``
    of the star it adds the light ``2 Re(conj(E) e)``. At another wavelength of the band
    ``e`` is the same field, as much larger as the wavelength is longer, and fainter. So
    a pixel sums as :func:`_sum_waves` has it, with the field of the star for a weight.
    Light at four places stands for all of a pixel.

    Args:
        ready: An exposure, whose optics give the field behind an image.
        nodes_nm: Wavelengths of the band.
        light: Light of the star at each of them.
        star_arcsec: Where the star is on the detector.

    Returns:
        The correlation ``(ny * nx, ny * nx)``.
    """
    instrument, grid = ready.instrument, ready.detector.charge_grid
    pose, wavefront = instrument.pose, _wavefront(ready, None)
    if wavefront is not None:
        wavefront = replace(wavefront, spread_nm=None)
    moved = 0.0 if pose is None else pose.shift_arcsec

    def field(place, nm, on):
        return instrument.optics.fields(place - moved, None, nm, on, wavefront, pose)

    nodes = jnp.array(nodes_nm)
    shrink, wide = _over_band(nodes_nm, light, grid.shape)
    fine = replace(
        grid,
        shape=tuple(2 * size for size in grid.shape),
        center_x=2 * grid.center_x + 0.5,
        center_y=2 * grid.center_y + 0.5,
        basis=tuple(tuple(x / 2 for x in row) for row in grid.basis),
    )
    star = field(star_arcsec, nodes, fine)  # by wavelength and polarization
    # A field in the image, and what a path does to it, go as one over the wavelength.
    weights = (light * shrink**2)[:, None, None, None] * jnp.conj(star)
    places, rows, columns = _halfway(grid, star_arcsec)

    def from_point(at):
        place, row, column = at
        seen = field(place, nodes[:1] * shrink[0], grid)[0, 0]
        return seen * jnp.exp(-1j * jnp.angle(seen[row, column]))

    seen = jax.lax.map(from_point, (places, rows, columns))
    table = _around_zero(_by_step(seen, True, rows, columns), wide)
    power = jnp.abs(jnp.fft.fft2(table)) ** 2
    power = jnp.where(power < _FAINT * jnp.max(power), 0.0, power)
    return _sum_waves(
        power,
        [np.fft.fftfreq(size) for size in wide],
        weights.reshape(-1, *fine.shape),
        jnp.repeat(shrink, star.shape[1]),
        grid.unit_to_pixel(*star_arcsec),
        grid.shape,
    )


def _over_band(nodes_nm, light, frame) -> tuple[Array, list[int]]:
    """Return the mean wavelength over each, and a grid that no step wraps around."""
    nodes = np.array(nodes_nm)
    shrink = (light @ nodes / jnp.sum(light)) / nodes
    widest = nodes.max() / nodes.min()
    return shrink, [2 * math.ceil(size * widest) for size in frame]


def _sum_waves(power, waves, weights, shrink, star_px, frame) -> Array:
    """Return the correlation of two pixels of light that is a sum over waves.

    A pixel at ``p`` from the star sums over the wavelengths ``v``, and over the places
    in it. With independent waves ``f`` of some power two pixels have the covariance::

        Re sum_f power(f) a_f(p) conj(a_f(q))
        a_f(p) = sum_v w_v(p) exp(2 pi i f . p c_v)

    Args:
        power: Of the waves, ``(rows, columns)``.
        waves: Their cycles per pixel along the rows and along the columns.
        weights: ``w_v`` at ``k`` by ``k`` places in each pixel, ``(v, k ny, k nx)``.
        shrink: ``c_v``, the mean wavelength over that of ``v``.
        star_px: Column and row of the star in the frame.
        frame: Its shape ``(ny, nx)``.

    Returns:
        The correlation ``(ny * nx, ny * nx)``.
    """
    ny, nx = frame
    parts, count = weights.shape[1] // ny, ny * nx

    def turn(size, middle, steps):
        """Return a wave in each place along an axis, ``(wavelength, place, wave)``."""
        places = (jnp.arange(parts * size) + 0.5) / parts - 0.5 - middle
        at = shrink[:, None] * places
        return jnp.exp(2j * np.pi * at[:, :, None] * steps)

    rows, columns = turn(ny, star_px[1], waves[0]), turn(nx, star_px[0], waves[1])

    @jax.checkpoint
    def add(total, wave):
        row, size = wave
        seen = jnp.einsum("vyx,vxf->yxf", weights * row[:, :, None], columns)
        seen = seen.reshape(ny, parts, nx, parts, -1).sum((1, 3))
        seen = seen.reshape(count, -1) * safe_sqrt(size)
        return total + seen.real @ seen.real.T + seen.imag @ seen.imag.T

    def add_lit(total, wave):
        return jax.lax.cond(
            jnp.any(wave[1] > 0), add, lambda x, _: x, total, wave
        ), None

    zero = jnp.zeros((count, count), power.dtype)
    total, _ = jax.lax.scan(add_lit, zero, (jnp.moveaxis(rows, -1, 0), power))
    size = jnp.diag(total)
    root = jnp.where(size > 0, jnp.where(size > 0, size, 1.0) ** -0.5, 0.0)
    return total * root[:, None] * root


def _offsets(ready) -> Array:
    """Return where the star and each planet are on the sky, the star first."""
    seen = sources(
        ready.scene,
        ready.passband,
        ready.start_s,
        ready.stop_s,
        ready.telescope.observer,
    )
    return seen.offset_arcsec[: 1 + ready.scene.n_planets]


def _refuse_own(leftover, exposure, ready, where, value):
    """Refuse a planet whose own light was in what is to judge it."""
    if exposure.identity not in leftover.learned_from:
        return value
    here = where[1:] - where[0]
    for i in range(ready.scene.n_planets):
        away = [
            jnp.hypot(here[i, 0] - e, here[i, 1] - n) > r
            for e, n, r in leftover.left_out
        ]
        outside = jnp.all(jnp.array(away)) if away else jnp.array(True)
        value = refuse_if(
            ready.scene.valid[i] & outside,
            value,
            f"the numbers of the leftover light were learned from the exposure "
            f"{exposure.identity!r} at the place where planet {i} of "
            f"{exposure.target!r} is asked about, so its light is in what "
            "is to judge it. Learn from another star, or give learn_leftover the place "
            "in without",
        )
    return value


def learn_leftover(
    joint,
    frames: Iterable,
    without: Iterable[tuple[float, float, float]] = (),
    *,
    turns: int = 40,
) -> tuple[Leftover, tuple[Array, ...]]:
    """Learn from frames how large each part of the leftover light is.

    The law says what else there is: noise, and the values that a fit would find. Give
    it all values of the star and of the optics as
    :class:`~coronagraphoto.visit.Shared` ones. Those of a fit take up a part of the
    leftover light, and what is left at the end of the fit holds less of it than a
    planet meets.

    It climbs to the numbers that make the frames most likely, from those of the law. A
    turn takes the slopes of the log density in the logarithm of each number, and the
    curvature that the frames have in the mean. It ends where another turn would win
    less than 0.01.

    **Whose frames.** The star's own say how large its leftover light is. Name the
    places of its known planets and of the one that is asked about in ``without``: their
    light must not be in the numbers that are to judge them. A law refuses a planet
    elsewhere in the same exposures. The pixels near such a place do not count. Side
    lights of a planet reach farther, so a point there also gets any brightness, with
    the colors of the star, and any small step from the place.

    **A number that the frames do not need** falls until it changes nothing. Its error
    is then far above one, since it can be anything below.

    **What the numbers do not hold.** The light of a real star is no normal noise, and
    a planet beside it may still scatter by more than its error. Ask places where there
    is no planet.

    Args:
        joint: :class:`~coronagraphoto.visit.FrameLaw` of the exposures of one
            instrument, with a leftover to start from.
        frames: One record of every exposure of the law.
        without: Places ``(east, north, radius)`` in arcsec from the star whose light
            does not count, such as those of known planets, and of the one to be judged.
        turns: Most turns. A warning says if they were too few.

    Returns:
        told: The leftover of the law with the numbers that were learned.
        errors: For each part, the standard deviation of the natural logarithm of each
            of its numbers, about its relative error.
    """
    if len(joint.leftover) != 1:
        raise ValueError(
            f"this law has {len(joint.leftover)} groups of pixels. Learn from one "
            "detector and one leftover at a time"
        )
    if joint.leftover[0] is None:
        raise ValueError(
            "learning starts from a leftover with parts: give one to the law, such as "
            "Leftover(names, Speckles(0.01))"
        )
    data, status = joint.ordered(frames)
    places = tuple(map(_as_place, without))
    if places:
        status = status | joint.near(places) * PIXEL_UNKNOWN
        joint = _with_free_points(joint, places)
    joint = joint.for_status(status)
    (light,) = joint.leftover
    factors, errors = _climb(joint.pixels, _with_free_limit(light), data, status, turns)
    one = light.leftover
    told = replace(
        one,
        parts=_scaled_parts(one.parts, factors),
        learned_from=one.exposures,
        left_out=places,
    )
    return told, tuple(jnp.split(jnp.array(errors), _ends(one.parts)))


def _with_free_points(joint, places):
    """Return a law in which a point at each place has any brightness.

    Its unknowns are the brightness and what a step to the east and to the north adds.
    One of them is the light of the star, and that times a step of the radius. So the
    prior says nothing.
    """

    def columns(case):
        ready = case.ready(case.here())
        window = ready.start_s, ready.stop_s, ready.telescope.observer
        light = sources(ready.scene, ready.passband, *window).flux[0]

        def seen(place):
            image, _ = _response(ready, place, None, None, (), False)
            return image.weigh("node", light).data

        for *place, radius in places:
            place = jnp.array(place)
            yield seen(place)[..., None]
            yield radius * jax.jacfwd(seen)(place)

    each = [jnp.concatenate([*columns(case)], axis=-1) for case in joint.camera.cases]
    more, pixels, before = joint.arrange(each), joint.pixels, joint.pixels.belief
    count, known = more.shape[-1], len(before.names)
    belief = Gaussian(
        before.names + tuple(f"left out:{i}" for i in range(count)),
        jnp.concatenate((before.mean, jnp.zeros(count))),
        jax.scipy.linalg.block_diag(before.root, jnp.eye(count)),
    )
    added = tuple(range(known, known + count))
    pixels = replace(
        pixels,
        response=jnp.concatenate((pixels.response, more), axis=-1),
        belief=belief,
        reads=tuple(at + added for at in pixels.reads),
    )
    return replace(joint, pixels=pixels)


def _ends(parts) -> list[int]:
    """Return where the numbers of each part but the last end among all numbers."""
    return np.cumsum([part.count for part in parts])[:-1].tolist()


def _scaled_parts(parts, factors) -> tuple[AbstractPart, ...]:
    """Return parts with each number times its factor."""
    each = jnp.split(jnp.asarray(factors), _ends(parts))
    return tuple(part.scaled(mine) for part, mine in zip(parts, each, strict=True))


def _with_free_limit(light: LeftoverLight) -> LeftoverLight:
    """Return light whose limit cannot make a size likely, where pixels are alone.

    A limit is no size. It grows with the leftover, so a small one would look likely.
    """
    one = light.leftover
    if light.coupled or light.still:
        return light
    free = replace(_POINTING, width=math.inf)
    limited = [each.what == "pointing" and each.width is None for each in one.follows]
    pairs = zip(one.follows, limited, strict=True)
    follows = tuple(free if held else each for each, held in pairs)
    return replace(light, leftover=replace(one, follows=follows))


def _climb(pixels, light, data, status, turns) -> tuple[np.ndarray, np.ndarray]:
    """Return the factor on each number at the most likely ones, and the errors."""
    count = sum(part.count for part in light.leftover.parts)
    at = np.zeros(count)

    def look(at):
        value, slope, curve, words = _look(pixels, light, data, status, jnp.array(at))
        return float(value), np.asarray(slope), np.asarray(curve), int(words)

    value, slope, curve, words = look(at)
    if not np.isfinite(value):
        raise ValueError(
            f"the law refuses these frames at the numbers to start from: "
            f"{', '.join(status_names(words)) or value}"
        )
    settled = False
    for _ in range(turns):
        sizes, ways = np.linalg.eigh(curve)
        sizes = np.maximum(sizes, 1.0)  # frames that say little move a number little
        along = ways.T @ slope
        settled = np.sum(along**2 / sizes) < 2 * _GAIN
        if settled:
            break
        step = ways @ (along / sizes)
        step *= min(1.0, _STRIDE / np.max(np.abs(step)))
        for _ in range(8):
            new = look(at + step)
            if new[0] > value:
                break
            step /= 3
        else:  # rounding hides what is left to win
            break
        at, (value, slope, curve, _) = at + step, new
    if not settled:
        warnings.warn(
            "the numbers of the leftover light have not settled: the log density still "
            f"rises. Start again from the ones returned, with more than {turns} turns, "
            "or in 64 bits",
            stacklevel=3,
        )
    sizes, ways = np.linalg.eigh(curve)
    return np.exp(at), np.sqrt(ways**2 @ (1 / np.maximum(sizes, 1e-6)))


@eqx.filter_jit
def _look(pixels, light, data, status, at) -> tuple[Array, Array, Array, Array]:
    """Return the log density, its slopes in the logs of the numbers and the curvature.

    The curvature is the mean of what the frames have and what the law expects of them,
    half of ``(dS a) . P (dS a)`` with ``P`` the inverse covariance of the data and
    ``a = P (data - mean)``. It needs no more than one solve for each number.
    """

    def law(at):
        one = light.leftover
        there = replace(one, parts=_scaled_parts(one.parts, jnp.exp(at)))
        there = replace(light, leftover=there)
        if light.coupled and not light.still:
            # The limit stays as it is at the start, or a small size would look likely.
            sizes = [jnp.sum(x.patterns().size ** 2) for x in (light, there)]
            there = replace(there, limit_scale=jnp.sqrt(sizes[0] / sizes[1]))
        return replace(pixels, image=there.patterns())

    def score(at):
        scored = law(at).given(data, status)
        return scored.log_prob, scored

    (value, scored), slope = jax.value_and_grad(score, has_aux=True)(at)
    known = ~is_unknown(status | pixels.status)
    miss = jnp.where(known, data - pixels.center, 0.0)[..., None]
    solved = scored.solve(miss)
    moves = jax.jacfwd(lambda at: law(at).covary_image(solved)[..., 0])(at)
    moves = jnp.where(known[..., None], moves, 0.0)
    curve = 0.5 * jnp.einsum("eyxi,eyxj->ij", moves, scored.solve(moves))
    return value, slope, curve, scored.status
