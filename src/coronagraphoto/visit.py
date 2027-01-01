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
- ``i`` is the unknown pattern of a :class:`~coronagraphoto.leftover.Leftover`, one
  value per pixel, ``s`` how large it is in the exposure, and ``K`` couples neighboring
  pixels.

**Where it fails.** The record is a straight line in the unknowns, and light is not. For
a drift ``d`` of a mode the line misses ``c * (d**2 - var(d))``, with the leak ``c`` of
that mode per nm squared. That averages to zero and adds scatter that the law does not
quote. The size of it does not depend on the noise, so the more precise the data, the
smaller the drift at which it matters. Two cameras that expose together miss the same,
and the law calls them independent: in a window ``T`` much shorter than the memory
``tau``, the drift inside it alone moves both by ``0.3 * c * var(d) * T / tau``.
What the frames say about it is in :attr:`FrameScore.misfit` and
:attr:`FrameScore.shift`, and ``MISFIT_LEFT_OUT`` in its status says that a quoted error
does not hold.

It is the same with a shared value that the light is not a line in, such as the place of
a planet or the errors of the mirror (``Telescope.wavefront_error``). The line is right
near the values that stand in the model. So the camera is asked again at those that were
found, and what it says beyond the line is in ``shift`` too. The cure is a law about the
values that were found, which is what a fit ends with.

**With** ``squares=True`` it does not fail there. The mean of each product of two modes
over a window, less what is expected of it, is then one more unknown, with the images
that go with it. Its covariance between windows follows from the drift, also where modes
share a piece or a noise, and it has none with the modes themselves. So the mean and the
covariance of the records are exact for light that is quadratic in the drift. The
products are not normal, and so an error has the right size while large ones are more
common than a normal law says. Light behind a live optic has terms of higher order too.
They count once the light of the drift is some hundred times the noise of a pixel, and
the same two numbers say so.

**Several cameras and several stars.** Exposures of any instruments may be scored in
one call. Those on one detector follow each other, and those on two may run at the same
time: one drift runs through all. Each detector, and each leftover, has its own pixels
and its own unknown per pixel. Such a group shares nothing with the others but the
values and the drift, so ``pixels`` of the law is then a ``priorities.GroupedLaw``.

**An answer to the roll** (``Telescope.attitude_response``) is a drift that never
forgets. Its numbers are unknowns with one value for all exposures, and the roll of an
exposure says how much of each the camera sees. So returns to a roll do not average it,
and ``squares`` holds its products too, with those of the drift.

**A known history** of the wavefront (``Telescope.history``) is no unknown. It moves
``m``, and ``J`` with it, and ``w`` is what is left: the drift about the history. No law
here holds the product of the two inside an exposure, of how far the history is from its
mean there and how far the drift is. It counts where a history crosses the wavefront at
which a bright star is dark. The light has no slope there, and it has one before and
after. :attr:`FrameScore.moving` says how much that can be. No frames are needed for it,
so it holds for a forecast too.

A sequence may be scored in parts. A :class:`State` carries over what is needed, and
then two calls give what one gives::

    state = settled(sky, observatory, shared)
    scored, state = law(sky, observatory, first, state).given(frames)
    scored, state = law(sky, observatory, second, state).given(more_frames)
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.epoch import Epoch
from hwoutils.leaves import as_float_leaf, is_concrete, optional, refuse_if
from hwoutils.linalg import eigh
from hwoutils.numerics import roundoff
from hwoutils.precision import float_dtype
from hwoutils.status import MISFIT_LEFT_OUT, is_unknown, status_names
from jax import Array
from jax.scipy.linalg import block_diag
from jax.typing import ArrayLike
from optixstuff.history import WavefrontHistory
from optixstuff.light import Image, Wavefront
from priorities import (
    Gaussian,
    GridNoise,
    GroupedLaw,
    Process,
    Scored,
    SetLaw,
    chi_square_sd,
)
from skyscapes.scene import Scene

from coronagraphoto._leftover_light import (
    LeftoverLight,
    fills,
    light_of,
    limit_moments,
    pixels_in_lod,
    reach_lod,
    refuse_own,
)
from coronagraphoto.exposure import (
    Exposure,
    Frame,
    PreparedExposure,
    _detectors_of,
    _in_order,
    _over_window,
    _slack_s,
    _times_are_known,
    for_each,
    prepare,
    prepare_all,
)
from coronagraphoto.leftover import Leftover
from coronagraphoto.observation import (
    COMPONENTS,
    _seen_through_camera,
    collect,
    detector_places,
    read,
)
from coronagraphoto.observatory import Observatory

__all__ = [
    "MISFIT_LIMIT",
    "SHIFT_LIMIT",
    "Backdrop",
    "FrameLaw",
    "FrameScore",
    "Shared",
    "State",
    "law",
    "settled",
]

MISFIT_LIMIT = 5.0  # tol: statistical, standard deviations
"""``FrameScore.misfit`` above which the quoted errors do not hold.

By noise alone that comes once in 3.5 million visits. What passes below it is not
small. A source that the law lacks reads 5 where its own S/N is 15 for 1,000 pixels, 27
for 10,000 and 47 for 100,000, and a map for one more source shows it at an S/N of 5.
"""

SHIFT_LIMIT = 1.0  # tol: statistical, quoted errors
"""``FrameScore.shift`` or ``moving`` above which a quoted error does not hold."""

_ONE_VIEW = 1e-6  # tol: algorithm, two rolls that are one but for rounding
_ENOUGH = 1.2  # tol: statistical, real error over the quoted one, with other exposures
_ROUNDED = 1e-9  # tol: algorithm, a relative difference that only rounding makes
_TOGETHER = 32  # tol: algorithm, images of slopes that are drawn side by side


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
        predicted: The drifting states at that time (``Process.states``) as they were
            predicted **without any data**, in nm. A law is expanded about its mean,
            and averages over its width, unless told otherwise.
        belief: What is known now, data included: the shared values and the drifting
            modes, as values and not as departures from a point.
        shared: The shared values.
        drift: The drift that it was made with. A law refuses a state of another one:
            what data have said about one drift is not true of the next.
        history: The known history that the drift is a departure from.
        learned: Whether frames have been scored. From then on a law refuses another
            history. Before that a fit may move it, with one state for all trials.
    """

    clock_s: Array | None = eqx.field(converter=optional(as_float_leaf))
    epoch: Epoch | None = eqx.field(static=True)
    predicted: Gaussian = eqx.field(converter=_as_square)
    belief: Gaussian = eqx.field(converter=_as_square)
    shared: tuple[Shared, ...]
    drift: Process
    history: WavefrontHistory | None
    learned: Array


def _same(value, other, why):
    """Return a value that must equal another one, and refuse it if it does not."""
    with jax.ensure_compile_time_eval():
        differ = jnp.logical_not(eqx.tree_equal(value, other))
    return refuse_if(differ, value, why)


def _values(sky, observatory, shared) -> list[Array]:
    """Return the present value of each shared array, in 64 bits."""
    values = []
    for one in shared:
        value = one.where(sky, observatory)
        if not jnp.issubdtype(jnp.result_type(value), jnp.floating):
            raise TypeError(f"{one.name!r} must pick one array of real numbers")
        if not jnp.size(value):
            raise ValueError(f"{one.name!r} picks an array without entries")
        values.append(as_float_leaf(value).astype(float_dtype()))
    return values


def _drift_of(telescope) -> Process:
    """Return the drift, without any modes for a telescope that holds still.

    What answers to the roll is in it, as modes that never forget.
    """
    return telescope.process or Process((), jnp.zeros(0), jnp.zeros(0))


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
    calls this once before it starts, and passes the same state with every trial. That
    holds as long as the drift is not what it tries, because a state belongs to one
    drift. A fit of the drift makes a state for each trial, from the first sky and
    observatory with the drift of the trial.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory.
        shared: Values that are known to some width only.
        clock_s: A time before the first exposure, in seconds from the scenes' epoch, or
            None for the start of that exposure.
    """
    shared, drift = tuple(shared), _drift_of(observatory.telescope)
    values, still = _values(sky, observatory, shared), drift.stationary()
    names = _names_of(shared, values)
    widths = [
        jnp.broadcast_to(one.sd, value.shape).ravel()
        for one, value in zip(shared, values, strict=True)
    ]
    widths = jnp.concatenate((jnp.zeros(0), *widths))
    widths = refuse_if(
        ~(jnp.isfinite(widths) & (widths >= 0)),
        widths,
        f"each of {names} needs a standard deviation that is finite and not negative",
    )
    belief = Gaussian(
        (*names, *drift.states),
        jnp.concatenate((*(value.ravel() for value in values), still.mean)),
        block_diag(jnp.diag(widths), still.root),
    )
    past = observatory.telescope.history
    return State(clock_s, None, still, belief, shared, drift, past, jnp.array(False))


class FrameScore(eqx.Module):
    """What some frames say under a law, and whether its quoted errors hold.

    The law takes light as a line in the drift, about a point that was chosen before the
    frames. Two numbers say whether that was good enough, and neither does it alone.
    ``shift`` needs a drift that the frames can find. Behind perfect optics the line has
    no slope, and ``misfit`` alone tells. For a history of the wavefront that moves
    inside an exposure a third one, ``moving``, says what the frames may not show.

    **What the marks cost and miss.** Four exposures behind a live vortex, with three
    drifting modes and a planet of S/N 23, 200 visits for each size of the drift:

    ============================== ====== ===== ===== ===== ===== =====
    drift in each mode, nm         0.003  0.01  0.02  0.03  0.05  0.15
    real over quoted error         1.09   1.04  1.04  1.08  1.42  9.0
    share of the visits marked     0      0     0     0.04  0.35  1
    the same ratio in the others   1.09   1.04  1.04  1.08  1.01  none
    ============================== ====== ===== ===== ===== ===== =====

    Each ratio is uncertain by 0.05. With ``squares`` in the law the ratio was 1.03 at
    0.02 nm and 1.00 at 0.15 nm, for a vortex whose light is quadratic. A real optic has
    light beyond the squares, and a drift can be too large for that law as well. On a
    toy with two modes and a bright star, 40 visits for each size, the ratio was 0.88,
    1.07 and 1.69 at 1, 2 and 3 nm, with a mark on 0, 0.30 and 0.78 of the visits. On
    another one, 200 visits, it was 1.40 in the 46 with a mark and 0.89 in the rest. The
    ``shift`` is then no repair: its size is a warning, and to add it made it worse.

    Where the optics have no error of their own the misfit sees the light of the drift
    before it matters: at 0.01 nm 0.36 of the visits had a mark, and the ratio was 1.07.

    Attributes:
        log_prob: Log density of the frames, as ``priorities.Scored`` has it.
        status: Why the score is refused, as there. ``MISFIT_LEFT_OUT`` if ``misfit`` is
            above :data:`MISFIT_LIMIT`, a ``shift`` beyond :data:`SHIFT_LIMIT`, or if
            one roll alone sees leftover light that links no pixels. :attr:`reason`
            says which.
        belief: The unknowns after the frames. The mean of a mode in a window is called
            ``"identity:mode"``.
        error: As in ``priorities.Scored``.
        chi_square: Chi square of the frames. It is that of the law before the frames,
            with all its unknowns.
        chi_square_mean: What it is expected to be. It counts the photon noise of the
            light that was found and not of the light that was expected, so a visit that
            is brighter because of its drift is no misfit. It counts no light for the
            limit on what follows the pointing, but where neighbors are coupled.
        chi_square_variance: Its variance, the skew of photon counts included.
        shift: How far each value that goes on from these exposures would move if the
            light was expanded where the shared values and the drift were found, in its
            quoted errors: the shared ones and the modes at the end, by name. With
            ``squares`` in the law it is what the light beyond them would do. Infinite
            where the camera has no light there. The means of the modes in each window
            move by more, and are not here.
        moving: The scatter that each of these values has beside its quoted error,
            because the history of the wavefront moves inside an exposure and multiplies
            the drift there. In quoted errors and by name, as ``shift``. It is the most
            that it can be for modes that share no noise. A history that moves steadily
            in an exposure much shorter than the memory adds 0.8 of it. Zero without a
            history. Beyond :data:`SHIFT_LIMIT` it is in ``status`` as well.
        left_out: What the line leaves out: the mean record at the shared values and the
            drift that were found, averaged over what is not known of the drift, less
            the line there. Zero where there is no data. As ``FrameLaw.pixels`` takes
            data.
        one_view: Whether one roll alone sees leftover light that links no pixels, or
            sees it so much deeper than the others that they add little, in a law that
            has no error of the mirror as an unknown (``FrameLaw.turned_of``). An
            exposure without a good pixel sees nothing. An unknown error of only a few
            shapes spoils an error as much, with any rolls, and nothing here sees it:
            see :class:`~coronagraphoto.leftover.Leftover`.
        squares: Whether the law held the squares of the drift.
    """

    log_prob: Array
    status: Array
    belief: Gaussian
    error: Array
    chi_square: Array
    chi_square_mean: Array
    chi_square_variance: Array
    shift: dict[str, Array]
    moving: dict[str, Array]
    left_out: Array | tuple[Array, ...]
    one_view: Array
    squares: bool = eqx.field(static=True)
    _scored: Scored

    def solve(self, x):
        """Apply the inverse covariance of the data, as ``priorities.Scored.solve``."""
        return self._scored.solve(x)

    @property
    def misfit(self) -> Array:
        """How rare the chi square of the frames is, in standard deviations.

        A 5 means the same for a few pixels as for a million, and frames as the law has
        them scatter by one about zero: see ``priorities.chi_square_sd``.
        """
        return chi_square_sd(
            self.chi_square, self.chi_square_mean, self.chi_square_variance
        )

    @property
    def reason(self) -> str:
        """Explain the fit and name any other warnings from the frames or model."""
        if is_unknown(self.status):
            return f"the score is refused: {', '.join(status_names(self.status))}"
        why = []
        moved = {k: float(x) for k, x in self.shift.items() if not _is_small(x)}
        if moved:
            far = max(moved, key=lambda name: abs(moved[name]))
            why.append(
                f"{far!r} would move by {moved[far]:.2g} of its quoted errors "
                + (
                    "with the light that a drift of this size adds beyond its squares. "
                    "No law here holds that: take the error from visits that "
                    "frames.simulate draws"
                    if self.squares
                    else "if the light was expanded at the values and the drift that "
                    "were found. For values such as the errors of the mirror, fit "
                    "them, and take the law about the end of the fit. For a drift make "
                    "the law with squares=True, or again with about=belief of this "
                    "score until it stays"
                )
            )
        added = {k: float(x) for k, x in self.moving.items() if not _is_small(x)}
        if added:
            far = max(added, key=lambda name: added[name])
            why.append(
                "the history moves inside an exposure, and with the drift that adds "
                f"up to {added[far]:.2g} of its quoted errors to the scatter of "
                f"{far!r}. No law here holds that: divide the exposures into shorter "
                "ones, or take the error from visits that frames.simulate draws"
            )
        if not self.misfit <= MISFIT_LIMIT:
            why.append(
                "the chi square of the frames is too large, by "
                f"{float(self.misfit):.2g} standard deviations: they hold light that "
                "the law does not know, such as that of a source that the sky lacks, "
                "or of a drift that is not small in a law without squares=True"
            )
        if self.one_view:
            why.append(
                "one roll alone sees leftover light, which cannot tell a planet from a "
                "speckle as wide as it, or the others are too short to tell. Add a "
                "roll or a reference star that is about as deep, or say how near "
                "pixels go together: with Speckles as a part of the leftover, "
                "with unknown errors of the mirror whose ripples reach the edge of the "
                "window, learned from these frames, or with near.law_near. An error of "
                "a few known shapes is no leftover: make them modes of the drift with "
                "tau_s=inf, in a law with squares=True"
            )
        warnings = int(self.status) & ~MISFIT_LEFT_OUT if why else int(self.status)
        if warnings:
            why.append("the score carries " + ", ".join(status_names(warnings)))
        return ". And ".join(why) or "nothing says that the quoted errors do not hold"


def _is_small(shift):
    """Say whether a value keeps its place well enough, which NaN does not."""
    return abs(shift) <= SHIFT_LIMIT


class FrameLaw(eqx.Module):
    """The joint law of the records of some exposures.

    Attributes:
        pixels: The law of the data ``(exposure, y, x)``. Its unknowns are values: the
            shared ones, the drifting states at the end, and the mean of each state in
            the window of exposure ``i`` by its place in the call, called ``"i:mode"``
            or ``"i:mode:lead"``. With ``squares`` the products of two modes follow,
            called ``"i:mode*mode"``. So its
            ``mean`` is the line continued to where all of them are zero. What the law
            expects is ``pixels.center``. With more than one group of pixels it is a
            ``priorities.GroupedLaw``, and its data, draws, ``center`` and images are
            tuples with one stack for each group: see :meth:`arrange`.
        charge: Mean charge of each exposure on ``detector.charge_grid``, without the
            dark charge. Pass it to the next :func:`law` to hold the noise there. One
            image per exposure, keyed by exposure identity.
        exposures: Identities of the exposures.
        groups: For each group of pixels, the places of its exposures in the call. A
            group is one detector and one leftover.
        names: The unknowns of ``pixels`` with the identity of the exposure in place of
            ``i``, as they are called in a belief that leaves this law.
        before: The state that came in.
        after: The state at the end if nothing is learned from the records: the clock
            and the slews have gone on.
        views: For each leftover what one of its exposures says about the pattern that
            another one stands on, or an empty tuple.
        leftover: For each group what its leftover is made of, or None.
        camera: What draws the exposures again at another drift.
    """

    pixels: SetLaw | GroupedLaw
    charge: dict[str, Array]
    exposures: tuple[str, ...] = eqx.field(static=True)
    groups: tuple[tuple[int, ...], ...] = eqx.field(static=True)
    names: tuple[str, ...] = eqx.field(static=True)
    before: State
    after: State
    views: tuple["_Views", ...]
    leftover: tuple[LeftoverLight | None, ...]
    camera: "_Camera"

    def backdrop(self) -> "tuple[Backdrop, ...]":
        """Draw all light but that of the planets once, for many laws beside this one.

        A fit of an orbit makes a law for each trial, and only the planets differ. The
        image of a star under a drift is most of the work, and it is the same in all::

            behind = law(sky, observatory, exposures).backdrop()
            for trial in skies:
                law(trial, observatory, exposures, backdrop=behind)

        Returns:
            One named backdrop per exposure. The next law accepts them in any order.
        """
        camera = self.camera
        sizes = [case.here().size for case in camera.cases]
        rules = max(sizes, default=0), camera.squares, dict(camera.options)
        drawn, row = _on_each_detector(_behind, camera.cases, camera.detectors, *rules)
        behind = []
        for exposure, name, i, size in zip(
            self.exposures, camera.detectors, row, sizes, strict=True
        ):
            one = jax.tree.map(lambda x, i=i: x[i], drawn[name])
            here, *there = one.point
            shared = one.shared[..., :size]
            behind.append(
                replace(
                    one, exposure=exposure, point=(here[:size], *there), shared=shared
                )
            )
        return tuple(behind)

    def _state(self, belief: Gaussian) -> State:
        """Return the state at the end for a belief about the unknowns of ``pixels``."""
        belief = belief.select(self.after.belief.names)
        return replace(self.after, belief=belief, learned=jnp.array(True))

    @property
    def turned(self) -> Array:
        """:meth:`turned_of` all exposures: the star with the best view counts."""
        return self.turned_of()

    def turned_of(self, exposures: Iterable[str] | None = None, seen=None) -> Array:
        """How far other exposures move a planet over the leftover light it stands on.

        Over its distance from the star, and the least of all leftovers. A leftover may
        link no pixels, as errors of single pixels do. Then a law takes a speckle for
        smaller than it is, and only another view of the same light tells: another roll,
        or a reference star that shows the whole pattern (``common=1``), for which this
        is infinite. It is zero for a single view.

        **A short exposure is no full view.** What another one adds is limited by its
        noise. So this is the turn from which on the other exposures hold enough light
        together: were all light that links no pixels in speckles, the real error of a
        planet would be up to 1.2 times the quoted one.

        It is infinite too where the law tells light as wide as a speckle from errors of
        single pixels, so that one roll is enough. Parts of a leftover that link near
        pixels do that, and so do unknown errors of the mirror
        (``Telescope.wavefront_error``) with ripples up to the edge of the window. Being
        there is not enough: such light has to be at least as strong as what links no
        pixels, or its size has to come from frames, which know the two apart.

        Args:
            exposures: Those that see the planet, all of one star. None for all of the
                law: of several stars that with the best view counts.
            seen: Which exposures of the law have a good pixel, or None for all.
        """
        asked = self.exposures if exposures is None else tuple(exposures)
        asked = np.array([name in asked for name in self.exposures], bool)
        seen = np.ones(len(self.exposures), bool) if seen is None else seen
        each = [view.turned(asked, seen) for view in self.views]
        return jnp.min(jnp.stack(each)) if each else jnp.array(jnp.inf, float_dtype())

    @property
    def belief(self) -> Gaussian:
        """What is believed before these records, the window means included."""
        return replace(self.pixels.belief, names=self.names)

    @property
    def learned_without(self) -> tuple[tuple[float, float, float], ...] | None:
        """Places whose light is not in the numbers that these very frames gave.

        ``(east, north, radius)`` from the star in arcsec, for numbers of the leftover
        or of the errors of the mirror that were learned from an exposure of this law.
        A planet elsewhere is in what is to judge it. None where no number was.
        """
        errors = [light.leftover for light in self.leftover if light is not None]
        errors += [case.parts[1].wavefront_error for case in self.camera.cases]
        left_out = [
            set(one.left_out)
            for one in errors
            if one is not None and set(one.learned_from) & set(self.exposures)
        ]
        return tuple(sorted(set.intersection(*left_out))) if left_out else None

    def arrange(self, images):
        """Stack one image per exposure as ``pixels`` takes them.

        Args:
            images: One array per exposure in the order of ``self.exposures``. They may
                have more axes after ``(y, x)``, such as that of ``solve``.

        Returns:
            One stack ``(exposure, y, x)``, or a tuple with one for each group.
        """
        if len(images) != len(self.exposures):
            raise ValueError(f"expected one image for each of {list(self.exposures)}")
        stacks = tuple(jnp.stack([images[i] for i in group]) for group in self.groups)
        return stacks if isinstance(self.pixels, GroupedLaw) else stacks[0]

    def by_exposure(self, stacks) -> list[Array]:
        """Undo :meth:`arrange`: return one array per exposure, in the order of a call.

        Args:
            stacks: As ``pixels`` takes and gives them.
        """
        if not isinstance(self.pixels, GroupedLaw):
            stacks = (stacks,)
        images = {
            i: image
            for group, stack in zip(self.groups, stacks, strict=True)
            for i, image in zip(group, stack, strict=True)
        }
        return [images[i] for i in range(len(self.exposures))]

    def ordered(self, frames: Iterable[Frame]):
        """Return the data and status words of some frames as ``pixels`` takes them.

        Args:
            frames: One record of every exposure, in any order.
        """
        ordered = _in_order(frames, self.exposures)
        return tuple(
            self.arrange([getattr(frame, field) for frame in ordered])
            for field in ("data", "status")
        )

    def for_status(self, status) -> "FrameLaw":
        """Return this law as it is for records with these status words.

        An exposure of which no pixel is good says nothing. So its light is left out of
        the light together that leftover light stands beside, and its number out of the
        mean from which that follows the pointing, or whatever it follows. :meth:`given`
        does so by itself. Do it before ``pixels.given``.

        Args:
            status: Status words of the records, as :meth:`ordered` returns them.
        """
        several = isinstance(self.pixels, GroupedLaw)
        laws = list(self.pixels.groups if several else (self.pixels,))
        lights = list(self.leftover)
        for k, words in enumerate(status if several else (status,)):
            if lights[k] is None:
                continue
            seen = jnp.any(~is_unknown(laws[k].status | words), axis=(1, 2))
            if is_concrete(seen) and np.all(seen):
                continue
            lights[k] = lights[k].recorded(seen)
            laws[k] = replace(laws[k], image=lights[k].patterns())
        pixels = GroupedLaw(laws, self.pixels.belief) if several else laws[0]
        return replace(self, pixels=pixels, leftover=tuple(lights))

    def near(self, places: Iterable[tuple[float, float, float]]):
        """Say which recorded pixels lie near some places on the sky.

        Behind a camera that disperses these are the spectra of the light near them: the
        pixels to which such a place gives more of an even light than the rest of the
        sky does.

        Args:
            places: ``(east, north, radius)`` from the star of each exposure, in arcsec.

        Returns:
            Booleans, arranged as the data.
        """
        places = tuple(places)
        masks = []
        for case in self.camera.cases:
            ready = case.ready(case.here())
            camera = ready.instrument.camera
            grid = ready.detector.grid if camera is None else camera.cells()
            x, y = grid.coordinates()
            if ready.instrument.pose is not None:
                shift = ready.instrument.pose.shift_arcsec
                x, y = x - shift[0], y - shift[1]
            mask = jnp.zeros(x.shape, bool)
            for east, north, radius in places:
                for at in detector_places(ready, jnp.array([east, north])):
                    far = jnp.hypot(x - at[0], y - at[1])
                    mask = mask | (far <= ready.magnified(radius))
            if camera is not None:
                mask = _seen_through_camera(ready, mask)
            masks.append(mask)
        return self.arrange(masks)

    def sample(self, key: Array) -> tuple[tuple[Frame, ...], State]:
        """Draw one record of every exposure, from the law and not from the camera.

        Args:
            key: PRNG key.

        Returns:
            The records, and the state in which the shared values and the drift are
            known to be the ones drawn. The next law draws on from there.
        """
        data, known = _draw(self.pixels, key)
        data, status = map(self.by_exposure, (data, self.pixels.status))
        frames = map(Frame, self.exposures, data, status)
        return tuple(frames), self._state(known)

    def given(self, frames: Iterable[Frame]) -> tuple[FrameScore, State]:
        """Score one record of every exposure, and learn from them.

        **Whether the errors hold** is in ``status`` of the score, and in its ``reason``
        in words. With anything unknown that takes one more image of every exposure,
        about a third of the time that a law without ``squares`` takes. A study that
        draws many visits from one law gets the bare algebra from
        ``pixels.given(arrange(data), status)``, after :meth:`for_status` where an
        exposure can have no good pixel.

        **A refused score** is minus infinity, or NaN, and changes nothing: the state is
        the one that came in, and ``status`` says why. A fit adds it to its sum
        like any other, because that is what rejects the trial. A sum without the
        refused calls grows by leaving them out. Outside of a fit a later exposure can
        be scored from the state. If a slew of the refused exposures still matters, go
        on from ``after``.

        Args:
            frames: The records, in any order.

        Returns:
            The score, and the state after these data.
        """
        data, status = self.ordered(frames)
        return self.for_status(status)._given(data, status)

    def _given(self, data, status) -> tuple[FrameScore, State]:
        scored = _score(self.pixels, data, status)
        refused = is_unknown(scored.status)

        def unless_refused(old, new):
            return jax.tree.map(lambda x, y: jnp.where(refused, x, y), old, new)

        state = unless_refused(self.before, self._state(scored.belief))
        again = self._look_again(unless_refused(self.pixels.belief, scored.belief))
        words = map(self.by_exposure, (status, self.pixels.status))
        good = [~is_unknown(own | known) for own, known in zip(*words, strict=True)]
        seen = jnp.stack([jnp.any(x) for x in good])
        one_view = self.turned_of(seen=seen) < _ONE_VIEW
        camera, onward = self.camera, state.belief.names
        past = camera.cases[0].parts[1].history
        ask = 0 if past is None or not self.before.drift.names else len(onward)
        chi_square, shift, left_out, weights = _judge(
            self.pixels, scored, data, status, again, camera.gain, ask
        )
        moving = self._moving(weights, scored) if ask else jnp.zeros(len(onward))
        shift, moving = (dict(zip(onward, x, strict=False)) for x in (shift, moving))
        holds = chi_square_sd(*chi_square) <= MISFIT_LIMIT
        for each in (*shift.values(), *moving.values()):
            holds = holds & _is_small(each)
        mark = jnp.where(refused | (holds & ~one_view), 0, MISFIT_LEFT_OUT)
        judged = FrameScore(
            log_prob=scored.log_prob,
            status=scored.status | mark,
            belief=replace(scored.belief, names=self.names),
            error=scored.error,
            chi_square=chi_square[0],
            chi_square_mean=chi_square[1],
            chi_square_variance=chi_square[2],
            shift=shift,
            moving=moving,
            left_out=left_out,
            one_view=one_view,
            squares=camera.squares,
            _scored=scored,
        )
        return judged, state

    def _moving(self, weights, scored) -> Array:
        """Return what a moving history adds to some values, in their quoted errors.

        ``weights`` are what each of them takes from the record, on the last axis.
        """
        camera = self.camera
        items = list(zip(camera.cases, self.by_exposure(weights), strict=True))
        added, _ = _on_each_detector(
            _cross, items, camera.detectors, dict(camera.options)
        )
        variance = sum(jnp.sum(x, axis=0) for x in added.values())
        width = jnp.linalg.norm(scored.belief.root[: variance.size], axis=1)
        return jnp.sqrt(variance) / jnp.where(width > 0, width, 1.0)

    def _look_again(self, found: Gaussian):
        """Return the mean records at what was found, and their status.

        The third output is the unknowns there. None for a law without any.
        """
        camera, drift = self.camera, self.before.drift
        if not found.mean.size:
            return None
        size = len(camera.cases) * len(_pairs(len(drift.names))[0]) * camera.squares
        first = found.mean.size - size
        products = found.mean[first:].reshape(len(camera.cases), -1)
        several = isinstance(self.pixels, GroupedLaw)
        laws = self.pixels.groups if several else (self.pixels,)
        reads = {
            i: row
            for places, one in zip(self.groups, laws, strict=True)
            for i, row in zip(places, one.reads, strict=True)
        }
        items = []
        for i, (case, own) in enumerate(zip(camera.cases, products, strict=True)):
            # Only what is said about this exposure, or a program knows their number.
            mine = [f"{i}:{x}" for x in drift.states]
            values = found.mean[np.array(reads[i][: case.here().size], dtype=int)]
            window = _rename(found.select(mine), mine, drift.states)
            items.append((case, values, window, own))
        seen, row = _on_each_detector(
            _look, items, camera.detectors, drift, camera.squares, dict(camera.options)
        )
        places = list(zip(camera.detectors, row, strict=True))
        data, status, products = (
            [seen[name][k][i] for name, i in places] for k in range(3)
        )
        there = found.mean.at[first:].set(jnp.concatenate(products))
        return self.arrange(data), self.arrange(status), there


@eqx.filter_jit
def _score(pixels: SetLaw | GroupedLaw, data, status) -> Scored:
    return pixels.given(data, status)


@eqx.filter_jit
def _judge(pixels, scored, data, status, again, gain, ask=0) -> tuple:
    """Compare frames with their law, and the camera with the line of the law.

    Args:
        pixels: The law.
        scored: Its score of the data.
        data: The data.
        status: Their status words.
        again: The mean records at the unknowns that were found and their status, both
            as the data, and the unknowns there. None for a law without any.
        gain: What an electron adds to the record of each exposure.
        ask: For how many of the first unknowns the weights are wanted.

    Returns:
        The chi square with its mean and variance, the shift of each unknown and what
        the line leaves out, as in :class:`FrameScore`. Then the weight of each pixel in
        the unknowns asked for, on the last axis.
    """
    several = isinstance(pixels, GroupedLaw)
    laws = pixels.groups if several else (pixels,)
    belief = pixels.belief
    stacks = [x if several else (x,) for x in (data, status, pixels.center)]
    lines = None
    if again is not None:
        lines = again[:2] if several else tuple((x,) for x in again[:2])
        there = again[2]
    known, rest, missed, lost = [], [], [], []
    for k, (each, x, words, center) in enumerate(zip(laws, *stacks, strict=True)):
        good = ~is_unknown(each.status | words)
        known.append(good)
        rest.append(jnp.where(good, x - center, 0.0))
        if lines is None:
            missed.append(jnp.zeros_like(rest[k]))
            continue
        reads = jnp.array(each.reads, dtype=jnp.int32)
        line = each.mean + jnp.einsum("eyxk,ek->eyx", each.response, there[reads])
        seen = good & ~is_unknown(lines[1][k])
        missed.append(jnp.where(seen, lines[0][k] - line, 0.0))
        lost.append(good.any(axis=(1, 2)) & ~seen.any(axis=(1, 2)))
    both = [jnp.stack(x, axis=-1) for x in zip(rest, missed, strict=True)]
    prior = belief.root @ belief.root[:ask].T
    for k, each in enumerate(laws):
        along = prior[jnp.array(each.reads, dtype=jnp.int32)]
        wants = jnp.einsum("eyxk,ekv->eyxv", each.response, along)
        wants = jnp.where(known[k][..., None], wants, 0.0)
        both[k] = jnp.concatenate((both[k], wants), axis=-1)
    solved = scored.solve(tuple(both) if several else both[0])
    solved = solved if several else (solved,)

    chi = count = spread = 0.0
    moved = jnp.zeros(len(belief.names))
    for k, (each, own) in enumerate(zip(laws, solved, strict=True)):
        chi += jnp.vdot(rest[k], own[..., 0])
        reads = jnp.array(each.reads, dtype=jnp.int32)
        response = jnp.where(known[k][..., None], each.response, 0.0)
        # The light that was found beside that expected, and the noise that it brings.
        learned = (scored.belief.mean - belief.mean)[reads]
        more = jnp.einsum("eyxk,ek->eyx", response, learned) + missed[k]
        each_e = gain[k][:, None, None]
        variance = jnp.where(known[k], each.noise.variance, 1.0)
        light = jnp.where(known[k], variance - each.noise.after, 0.0)
        noise = jnp.maximum(light + each_e * more, 0.0) - light + variance
        share = jnp.where(known[k], noise / variance, 0.0)
        # Patterns of unknown size take some of the values with them.
        kept = scored.counts[k] / jnp.maximum(jnp.sum(known[k]), 1)
        count += kept * jnp.sum(share)
        # A photon count has a fourth moment above that of a normal law.
        spread += kept * jnp.sum(2 * share**2 + each_e**2 * light / variance**2)
        # A limit on light is no light that is there: what the law leaves to it is not
        # expected, as with a pattern of unknown size.
        held, squares = limit_moments(each, known[k])
        count -= held
        spread += 2 * squares - 4 * held
        along = jnp.einsum("eyxk,eyx->ek", response, own[..., 1])
        moved = moved.at[reads].add(along)
    width = jnp.sqrt(jnp.sum(scored.belief.root**2, axis=1))
    away = -(belief.root @ (belief.root.T @ moved)) / jnp.where(width > 0, width, 1.0)
    if lost:
        away = jnp.where(jnp.any(jnp.concatenate(lost)), jnp.inf, away)
    weights = tuple(own[..., 2:] for own in solved)
    missed, weights = (tuple(x) if several else x[0] for x in (missed, weights))
    return (chi, count, spread), away, missed, weights


@eqx.filter_jit
def _draw(pixels: SetLaw | GroupedLaw, key) -> tuple:
    """Draw data, and return the unknowns that they were drawn with as a known value."""
    first, second = jax.random.split(key)
    drawn = pixels.belief.sample(first)
    known = Gaussian(pixels.belief.names, drawn, jnp.zeros((drawn.size, 0)))
    return eqx.tree_at(lambda p: p.belief, pixels, known).sample(second), known


class _Cluster(NamedTuple):
    """Exposures whose windows overlap, or one that stands alone.

    It names exposures by their places in the call, and holds no time, so that a program
    serves every timing with the same order of starts and stops.
    """

    members: tuple[int, ...]  # by their starts
    cuts: tuple[tuple[int, int], ...]  # (exposure, 0 its start or 1 its stop), in time
    spans: tuple[tuple[int, int], ...]  # the cuts at which each member starts and stops


def _timeline(exposures, prepared, detectors) -> tuple[tuple, list[Gaussian | None]]:
    """Sort exposures into clusters in time, and cut each at all starts and stops.

    Rounded starts decide what overlaps and what starts together, and no more: every
    window keeps its own length.

    Returns:
        The clusters, and the kick of the slew before each one, or None.
    """
    places = range(len(prepared))
    if _times_are_known(prepared):
        with jax.ensure_compile_time_eval():
            times = [(float(one.start_s), float(one.stop_s)) for one in prepared]
            slack = [float(_slack_s(exposures[i], prepared[i])) for i in places]
    else:  # they are in order, and prepare_all has refused any overlap
        times, slack = [(2.0 * i, 2.0 * i + 1) for i in places], [0.0 for _ in places]

    def overlap(i, j):
        return times[j][1] - times[i][0] > slack[i] + slack[j]

    def together(i, others):
        """Say whether an exposure starts with the first of the others."""
        late_s = times[i][0] - times[others[0]][0]
        free = detectors[i] not in [detectors[j] for j in others]
        return free and late_s <= slack[i] + slack[others[0]]

    groups = []
    for i in sorted(places, key=lambda i: times[i]):
        # Who comes after all of a cluster comes after all earlier ones too.
        if groups and (
            together(i, groups[-1]) or any(overlap(i, j) for j in groups[-1])
        ):
            groups[-1].append(i)
        else:
            groups.append([i])

    clusters, slews = [], []
    for members in groups:
        cuts, at, last_s = [], {}, -np.inf
        for time_s, side, i in sorted(
            (times[i][side], side, i) for i in members for side in (0, 1)
        ):
            if time_s - last_s > 4 * np.spacing(abs(time_s)):  # else it is roundoff
                cuts.append((i, side))
                last_s = time_s
            at[i, side] = len(cuts) - 1
        spans = tuple((at[i, 0], at[i, 1]) for i in members)
        clusters.append(_Cluster(tuple(members), tuple(cuts), spans))
        slew = None
        for k, i in enumerate(members):
            name, kick = exposures[i].identity, prepared[i].slew_kick_nm
            if kick is None:
                continue
            if k > 0 and not together(i, members[:k]):
                raise ValueError(
                    f"the exposure {name!r} starts while another one is running, so no "
                    "slew can come before it. Give a kick to exposures that start "
                    "together"
                )
            if slew is None:
                slew, first = kick, name
                continue
            why = f"the exposures {first!r} and {name!r} start together after one slew"
            slew = _same(slew, kick, why + ", and have two different kicks")
        slews.append(slew)
    return tuple(clusters), slews


def _through(drift: Process, state, edges_s, cluster) -> Gaussian:
    """Carry a belief through the windows of a cluster, which starts at its state.

    The drift is carried from cut to cut. The mean over a window is then the sum of the
    means over its pieces, weighted by their lengths, and the pieces are dropped.

    Returns:
        The belief at the last cut, with the mean of each mode in the window of member
        ``i`` appended as ``"i:mode"``.
    """
    lengths_s, size = jnp.diff(edges_s), len(state.names)
    names = [f"{i}:{name}" for i in cluster.members for name in drift.states]
    ahead = state
    for k, length_s in enumerate(lengths_s):
        ahead = drift.advance(ahead, 0.0, length_s, f"piece {k}")
    covers = [[a <= k < b for k in range(len(lengths_s))] for a, b in cluster.spans]
    weight = np.array(covers) * lengths_s
    weight = weight / weight.sum(axis=1, keepdims=True)
    average = jnp.kron(weight, jnp.eye(len(drift.states)))
    mean, root = (
        jnp.concatenate((x[:size], average @ x[size:]))
        for x in (ahead.mean, ahead.root)
    )
    return Gaussian((*state.names, *names), mean, root)


@eqx.filter_jit
def _forecast(
    drift: Process, clock_s, predicted, belief, windows, slews, about, timeline
) -> tuple:
    """Carry the drift through the windows, once without data and once as believed.

    Each window is a start and a stop. Each slew is the kick before a cluster, or None.

    Returns:
        The wavefront of each window for the camera: the point of expansion, and a root
        of the scatter about it. With each a root of the scatter that the drift has
        about its own mean there. Then the modes at the end without data, the belief
        about the shared values, the modes and the window means, and the end.
    """
    states, kept = drift.states, belief.names
    wavefronts = {}

    def wait(state, gap_s, kick):
        waited = drift.advance(state, gap_s, 0.0, "wait")
        rows = np.s_[: len(state.names)]
        state = Gaussian(state.names, waited.mean[rows], waited.root[rows])
        return state if kick is None else drift.kick(state, kick)

    for cluster, kick in zip(timeline, slews, strict=True):
        edges_s = jnp.stack([windows[i][side] for i, side in cluster.cuts])
        gap_s = edges_s[0] - clock_s
        gap_s = jnp.where(gap_s > 0, gap_s, 0.0)
        start, belief = (wait(x, gap_s, kick) for x in (predicted, belief))
        ahead, belief = (_through(drift, x, edges_s, cluster) for x in (start, belief))
        # Rounded starts may leave an earlier stop last.
        predicted, clock_s = ahead.select(states), jnp.maximum(clock_s, edges_s[-1])
        point = ahead if about is None else about
        for i, (opens, _) in zip(cluster.members, cluster.spans, strict=True):
            start_s, stop_s = windows[i]
            here = first = _rename(point, [f"{i}:{name}" for name in states], states)
            if about is None:
                first = start if opens == 0 else wait(start, start_s - edges_s[0], None)
            length_s = stop_s - start_s
            wavefronts[i] = (
                _over_window(drift, here, first, length_s),
                drift.spread(first, length_s),
            )
    places = range(len(windows))
    means = tuple(f"{i}:{name}" for i in places for name in states)
    belief = belief.select((*kept, *means))
    return [wavefronts[i] for i in places], predicted, belief, clock_s


class _Case(eqx.Module):
    """One exposure as numbers, and what the law adds to it."""

    parts: tuple  # scene, telescope, detector, instrument
    exposure: Exposure  # without names
    drift: Wavefront | None
    inside_nm: Array | None  # a root of the scatter of the drift within the window
    moved: tuple[int, ...] = eqx.field(static=True)  # the shared leaves of parts

    def here(self) -> Array:
        """Return the shared values that stand in the model."""
        leaves = jax.tree.leaves(self.parts)
        return jnp.concatenate((jnp.zeros(0), *(leaves[i].ravel() for i in self.moved)))

    def ripples(self) -> range | None:
        """Return which shared values are the errors of the mirror, if any are."""
        leaves, first = jax.tree.leaves(self.parts), 0
        errors = self.parts[1].wavefront_error
        for i in self.moved:
            if errors is not None and leaves[i] is errors.ripples:
                return range(first, first + leaves[i].size)
            first += leaves[i].size
        return None

    def ready(self, values) -> PreparedExposure:
        """Return the exposure with other shared values."""
        leaves, structure = jax.tree.flatten(self.parts)
        for i in self.moved:
            value, values = jnp.split(values, [leaves[i].size])
            leaves[i] = value.reshape(leaves[i].shape)
        scene, telescope, detector, instrument = structure.unflatten(leaves)
        observatory = Observatory(telescope, {"": detector}, {"": instrument})
        return prepare({"": scene}, observatory, self.exposure)


class _Camera(eqx.Module):
    """The exposures of a law, to draw them at another drift.

    Attributes:
        cases: The exposures.
        detectors: The name of the detector of each.
        options: What ``collect`` was told, by name.
        gain: What an electron adds to the record of each exposure, one array for each
            group of pixels.
        squares: Whether the law holds the squares of the drift.
    """

    cases: tuple[_Case, ...]
    detectors: tuple[str, ...] = eqx.field(static=True)
    options: tuple[tuple[str, int | None], ...] = eqx.field(static=True)
    gain: tuple[Array, ...]
    squares: bool = eqx.field(static=True)


def _look(item, drift: Process, squares: bool, options: dict):
    """Return the mean record of an exposure at shared values and a drift, and marks.

    With ``squares`` the third output is the products of two modes for which the camera
    was asked, less those expected. They are the ones that were found, but for a scatter
    within the window that would be below zero.
    """
    case, values, found, products = item
    ready = case.ready(values)
    if not drift.names:
        window = None
    elif squares:
        i, j = _pairs(len(drift.names))
        mean, expected = found.mean[: len(drift.names)], case.drift.spread_nm
        expected = expected @ expected.T
        whole = expected.at[i, j].add(products).at[j, i].set(expected[i, j] + products)
        line = jnp.outer(mean, mean)
        values, vectors = eigh(whole - line)
        root = vectors * jnp.sqrt(jnp.clip(values, 0.0))
        products = (line + root @ root.T - expected)[i, j]
        window = Wavefront(drift.names, mean, root)
    else:
        window = _over_window(drift, found, found, ready.stop_s - ready.start_s)
    record = read(ready, collect(ready, window, **options).total())
    return record.data, record.status, products


def _cross(item, options: dict) -> Array:
    """Bound the variance that history and drift together add to sums of a record.

    With the departures ``h`` and ``d`` of the two from their means over the window,
    starlight holds the mean of ``2 h(t) Q d(t)``. For roots ``H`` and ``D`` of their
    scatter in the window its variance is at most the sum of the squares of
    ``2 H' Q D``, if each mode of the drift has a path of its own.
    """
    case, weights = item
    ready = case.ready(case.here())
    past, drift = ready.known_wavefront(), case.drift
    steady = replace(ready.telescope, history=None)

    def sums(past_nm, drift_nm):
        still = replace(ready, telescope=steady, command=Wavefront(past.names, past_nm))
        moved = Wavefront(drift.names, drift_nm)
        light = collect(still, moved, components=("star",), **options)
        return jnp.einsum("yx,yxv->v", read(still, light.total()).data, weights)

    def bend(h, d):
        def slope(nm):
            return jax.jvp(lambda x: sums(x, nm), (past.mean_nm,), (h,))[1]

        return jax.jvp(slope, (drift.mean_nm,), (d,))[1]

    def along(h):
        return jax.vmap(lambda d: bend(h, d))(case.inside_nm.T)

    return jnp.sum(jax.lax.map(along, past.spread_nm.T) ** 2, axis=(0, 1))


def _pairs(count: int) -> tuple[np.ndarray, np.ndarray]:
    """Return the two places of each product of two of some modes."""
    return np.triu_indices(count)


def _slopes(function, point):
    """Return values, slopes along the last axis, and the rest of the output."""

    def along(tangent):
        value, slope, rest = jax.jvp(function, (point,), (tangent,), has_aux=True)
        return value, slope, rest

    axes = (None, -1, None)  # the values are the same along every tangent
    unit = jnp.eye(point.size)
    value, some, rest = jax.vmap(along, out_axes=axes)(unit[:_TOGETHER])
    if point.size > _TOGETHER:  # such as the errors of a mirror
        others = jax.lax.map(
            lambda one: along(one)[1], unit[_TOGETHER:], batch_size=_TOGETHER
        )
        some = jnp.concatenate((some, jnp.moveaxis(others, 0, -1)), axis=-1)
    return value, some, rest


def _bends(function, point) -> Array:
    """Return what each product of two unknowns adds to an image, on the last axis."""
    i, j = _pairs(point.size)

    def bend(pair):
        """Return the second derivative along two unknowns."""
        one, other = pair

        def slope(x):
            return jax.jvp(function, (x,), (one,))[1]

        return jax.jvp(slope, (point,), (other,))[1]

    unit = jnp.eye(point.size)
    bends = jax.lax.map(bend, (unit[i], unit[j]))
    return jnp.moveaxis(bends, 0, -1) * np.where(i == j, 0.5, 1.0)


class Backdrop(eqx.Module):
    """All light of an exposure but that of the planets, near the point of its law.

    :meth:`FrameLaw.backdrop` draws it. A law that is given it draws the planets alone
    and has the same numbers.

    Attributes:
        point: Where it was drawn: the shared values, and with a drift the mean
            wavefront of the window and the covariance of its scatter.
        charge: Mean charge, ``(ny, nx)``.
        status: Its status words.
        still: The charge without the scatter of the drift.
        shared: Slopes of the charge in the shared values, ``(ny, nx, S)``.
        modes: Slopes of ``still`` in the modes, ``(ny, nx, M)``.
        products: What each product of two modes adds to it, for a law with squares.
        star: Charge of the star alone, and its electrons in all, for leftover light.
        exposure: Identity of the exposure whose light was drawn.
    """

    point: tuple[Array, ...]
    charge: Array
    status: Array
    still: Array
    shared: Array
    modes: Array
    products: Array | None
    star: tuple[Array, Array]
    exposure: str = eqx.field(static=True)

    def beside(self, planets: Image, values, mean_nm, scatter: bool) -> Image:
        """Return the charge of all light, near the point.

        Args:
            planets: Charge of the planets.
            values: The shared values.
            mean_nm: Mean wavefront of the window.
            scatter: Whether the wavefront scatters in the window.
        """
        if scatter:
            charge = self.charge + self.shared @ (values - self.point[0])
        else:
            away = mean_nm - self.point[1]
            charge = self.still + self.modes @ away
            if self.products is not None:
                i, j = _pairs(away.size)
                charge = charge + self.products @ (away[i] * away[j])
        words = planets.status | self.status
        return replace(planets, data=planets.data + charge, status=words)


def _point(case: _Case) -> tuple[Array, ...]:
    """Return where the light of an exposure is drawn, as in :class:`Backdrop`."""
    if case.drift is None:
        return (case.here(),)
    spread = case.drift.spread_nm
    return case.here(), case.drift.mean_nm, spread @ spread.T


def _behind(case: _Case, width: int, squares: bool, options: dict) -> Backdrop:
    """Draw all light of an exposure but that of the planets.

    What belongs to the shared values is filled up to ``width`` of them.
    """
    drift, here = case.drift, case.here()
    fill = (0, width - here.size)
    point = jnp.pad(here, fill), *_point(case)[1:]
    names = tuple(name for name in COMPONENTS if name != "planets")

    def draw(values, mean_nm, spread_nm):
        wavefront = None
        if drift is not None:
            wavefront = Wavefront(drift.names, mean_nm, spread_nm)
        light = collect(case.ready(values), wavefront, components=names, **options)
        star = light.charge.data[COMPONENTS.index("star")], light.starlight_e
        charge = light.total()
        return charge.data, (charge.status, star)

    if drift is None:
        charge, shared, (status, star) = _slopes(lambda x: draw(x, None, None), here)
        shared = jnp.pad(shared, ((0, 0), (0, 0), fill))
        none = jnp.zeros((*charge.shape, 0))
        return Backdrop(point, charge, status, charge, shared, none, None, star, "")
    there, spread = drift.mean_nm, drift.spread_nm
    charge, shared, rest = _slopes(lambda x: draw(x, there, spread), here)
    shared = jnp.pad(shared, ((0, 0), (0, 0), fill))
    still, modes, _ = _slopes(lambda nm: draw(here, nm, None), there)
    products = _bends(lambda nm: draw(here, nm, None)[0], there) if squares else None
    status, star = rest
    return Backdrop(point, charge, status, still, shared, modes, products, star, "")


def _expand(item, width: int, slopes: bool, squares: bool, options: dict):
    """Return the line that stands for the record of an exposure, and its light.

    The line is its value where all unknowns are zero, and its slopes: first those in
    the shared values, filled up to ``width`` columns, then those in the modes. Without
    ``slopes`` it stays at the predicted modes, and has no columns for them. With
    ``squares`` those in the products of two modes follow.

    An item is the exposure, and its :class:`Backdrop` or None.
    """
    case, behind = item
    drift, here = case.drift, case.here()
    there = jnp.zeros(0) if drift is None else drift.mean_nm
    names = COMPONENTS if behind is None else ("planets",)

    def predict(values, mean_nm, spread_nm):
        wavefront = None
        if drift is not None:
            wavefront = Wavefront(drift.names, mean_nm, spread_nm)
        ready = case.ready(values)
        light = collect(ready, wavefront, components=names, **options)
        charge = light.total()
        starlight = light.charge.data[COMPONENTS.index("star")], light.starlight_e
        if behind is not None:
            scatter, starlight = drift is None or spread_nm is not None, behind.star
            charge = behind.beside(charge, values, mean_nm, scatter)
        record = read(ready, charge)
        # The law couples leftover light itself.
        adds = ready.detector.response_per_electron(charge.data, ready.plan)
        rest = record.status, charge.data, (*starlight, adds), jnp.max(adds)
        return record.data, rest

    spread = None if drift is None else drift.spread_nm
    mean, shared, rest = _slopes(lambda values: predict(values, there, spread), here)
    # The scatter is of second order already. It changes a slope at third order, and
    # would make each of these images as dear as the mean.
    modes = jnp.zeros((*mean.shape, 0))
    if slopes:
        _, modes, _ = _slopes(lambda nm: predict(here, nm, None), there)
        mean = mean - modes @ there
    mean = mean - shared @ here
    idle = jnp.zeros((*mean.shape, width - here.size))
    products = jnp.zeros((*mean.shape, 0))
    if squares:
        products = _bends(lambda nm: predict(here, nm, None)[0], there)
    response = jnp.concatenate((shared, idle, modes, products), axis=-1)
    return mean, response, *rest


def _require_drawn_here(backdrop, cases) -> tuple:
    """Check the expansion points of backdrops already in exposure order."""
    if backdrop is None:
        return (None,) * len(cases)
    known = []
    for one, case in zip(backdrop, cases, strict=True):
        same = eqx.tree_equal(one.point, _point(case), rtol=_ROUNDED, atol=_ROUNDED)
        charge = eqx.error_if(
            one.charge,
            ~jnp.asarray(same),
            "the backdrop was drawn at other shared values, or about another drift, "
            "than this law stands at. Draw it anew",
        )
        # Like the cases, omit names inside the per-detector batch.
        known.append(replace(one, charge=charge, exposure=""))
    return tuple(known)


@eqx.filter_jit
def _believe_products(names, drift: Process, starts_s, stops_s) -> Gaussian:
    """Return the belief about the products of two modes in some windows.

    A product is the mean of ``x * y`` over a window, less what is expected of it, for
    two modes of a drift that has settled. ``names`` has those of each exposure
    together.
    """
    covariance = drift.product_covariance(starts_s, stops_s)
    covariance = covariance.reshape(len(names), len(names))
    return Gaussian.from_covariance(names, jnp.zeros(len(names)), covariance)


def _require_settled(state: State, drift: Process) -> Process:
    """Return the drift, and refuse a state in which it is not as nobody has seen it.

    A score can tell the square of a mode and leave its mean and width as they were, so
    the moments alone do not say whether there was one.
    """
    with jax.ensure_compile_time_eval():
        modes = state.belief.select(drift.names)
        width = jnp.linalg.norm(modes.root, axis=1)
        settled = jnp.isclose(width, drift.sigma, rtol=_ROUNDED, atol=0)
        settled = settled & (modes.mean == 0) & ~state.learned
    return refuse_if(
        ~settled,
        drift,
        "this law takes a settled drift, and the state has seen frames. Score all "
        "exposures in one call",
    )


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
    telescope = model[1].telescope
    drift = jax.tree.leaves(telescope.drift)
    if telescope.attitude_response is not None:
        drift.append(telescope.attitude_response.sigma_nm)
    for one, copy in zip(shared, copies, strict=True):
        if one.where(*model) is not copy:
            raise ValueError(f"{one.name!r} picks an array that is shared twice")
        if any(leaf is copy for leaf in drift):
            raise ValueError(
                f"{one.name!r} belongs to the law of the drift itself, and a record is "
                "not linear in it. Fit it as a free value, with a state for each trial"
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
    image: Leftover | Iterable[Leftover] | None = None,
    about: Gaussian | None = None,
    noise_charge: Mapping[str, ArrayLike] | None = None,
    nodes: int | None = None,
    time_bins: int = 1,
    drift_slopes: bool = True,
    squares: bool = False,
    backdrop: "Iterable[Backdrop] | None" = None,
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

    **A detector that counts photons** (``chargedup.counting``) gets a normal law with
    the exact mean and variance of its counts at the charge of the model. At that charge
    real errors were 0.98 to 1.06 times the quoted ones, for 400 visits each at S/N
    5 and 30 with 0.01 to 1.5 electrons in the brightest pixel of a planet in one
    frame, also with a drift of 3 nm. The record bends: a law expanded without a planet
    of ``x`` electrons per frame reads it low by about ``x / 5``, so a fit expands again
    where it ends. Much fuller frames, and the binomial tails of a few counts, were not
    tried.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its telescope says how the wavefront drifts.
        exposures: Exposures of any instruments, in any order. Two on one detector
            do not overlap by more than the rounding of their starts. Times that are
            traced have to come in order, without any overlap.
        state: The state in which they find the observatory, or None for one that has
            settled and has no shared values. It has to come from the same drift.
        image: Starlight that the optics do not predict and that some of the exposures
            share, or several such, or None.
        about: Belief about the mean of each drifting state in each window,
            ``"identity:state"`` in nm, from a score of these exposures or of more, or
            None.
        noise_charge: Charge by exposure identity, as in ``FrameLaw.charge``.
        nodes: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As there.
        drift_slopes: False leaves out how the records answer to the drift, each mode of
            which costs an image. Then this is no law of the records, but the part of
            one that holds the drift itself, such as
            :func:`~coronagraphoto.near.law_near`.
        squares: True holds light that is quadratic in the drift, for a drift that is
            not small. The score says when terms beyond that count. ``M`` modes take
            ``M (M + 1) / 2`` more images of each exposure, which stay in memory, and as
            many unknowns. The drift has to be settled: no slews, no state that has seen
            frames, and no ``about``.
        backdrop: What :meth:`FrameLaw.backdrop` of the law of another sky returned,
            one per exposure identity in any order, or None to draw all light here.
            With it only the planets are drawn, saving the image of the star,
            most of the work under a drift. **Planets are
            the only light that may differ between the two skies.** A backdrop of
            another drift, of other shared values or for other identities is
            refused. That the star, the dust and the background are the same is not
            checked, and nor are ``nodes`` and ``time_bins``: other ones give a wrong
            law in silence.
    """
    exposures = tuple(exposures)
    names = tuple(exposure.identity for exposure in exposures)
    if backdrop is not None:
        backdrop = _in_order(backdrop, names, "backdrop")
        if squares and any(one.products is None for one in backdrop):
            raise ValueError("the backdrop was drawn for a law without squares")
    if noise_charge is not None and (
        not isinstance(noise_charge, Mapping) or set(noise_charge) != set(names)
    ):
        raise ValueError(f"noise_charge needs one image for each of {list(names)}")
    shared = () if state is None else state.shared
    sky, observatory, copies = _copy_shared(sky, observatory, shared)
    prepared = prepare_all(sky, observatory, exposures)
    if state is None:
        state = settled(sky, observatory)
    drift = _same(
        _drift_of(observatory.telescope),
        state.drift,
        "the state was made with another drift than that of this telescope. Make it "
        "anew with settled, and score all exposures again",
    )
    modes, states = drift.names, drift.states
    kept = (*_names_of(shared, copies), *states)
    images = _images_of(image, exposures)
    _check_call(prepared, state)
    detectors = _detectors_of(observatory, exposures)
    timeline, slews = _timeline(exposures, prepared, detectors)
    if squares:
        if about is not None or any(slew is not None for slew in slews):
            raise ValueError(
                "squares take a drift that has settled, about its own mean: leave out "
                "about, and score exposures after a slew without squares"
            )
        drift = _require_settled(state, drift)
    head = timeline[0].members[0]
    first_s = prepared[head].start_s
    clock_s = first_s if state.clock_s is None else state.clock_s
    # The exposure before may have had a start that was rounded to the same step.
    slack_s = exposures[head].start_rounded_to_s + roundoff(jnp.abs(clock_s), n_ops=4)
    clock_s = eqx.error_if(
        clock_s,
        first_s < clock_s - slack_s,
        "the state holds for a later time. Exposures that overlap, on any detectors, "
        "are scored in one call",
    )
    past = observatory.telescope.history
    with jax.ensure_compile_time_eval():
        differ = jnp.logical_not(eqx.tree_equal(state.history, past))
        differ = state.learned & differ
    clock_s = refuse_if(
        differ,
        clock_s,
        "the state has learned from frames about the drift around another history than "
        "that of this telescope. Make it anew with settled, and score all exposures "
        "again",
    )
    for exposure, one in zip(exposures, prepared, strict=True):
        if (errors := one.telescope.wavefront_error) is not None:
            clock_s = refuse_own(errors, exposure, one, clock_s)
    if prepared[0].powers is not None and state.epoch is not None:
        raise ValueError(
            "the wavefront answers to the roll with a lag, and the state does not say "
            "where the telescope was before. Score all exposures in one call"
        )
    epoch = prepared[0].scene.epoch
    before = replace(state, clock_s=clock_s, epoch=epoch, history=past)

    windows = [(one.start_s, one.stop_s) for one in prepared]
    means = [f"{name}:{state}" for name in names for state in states]
    if about is not None:
        # A program must not know identities, or each new one compiles another.
        places = [f"{i}:{state}" for i in range(len(exposures)) for state in states]
        about = _rename(about, means, places)
    wavefronts, predicted, belief, end_s = _forecast(
        drift,
        clock_s,
        state.predicted,
        state.belief.select(kept),
        windows,
        slews,
        about,
        timeline,
    )

    # Where the entries of each shared array are in the belief. The modes follow, and
    # then the window means, exposure by exposure.
    ends = np.cumsum([0, *(value.size for value in copies)])
    everything = [_parts(one, copies) for one in prepared]
    reads = [
        [n for _, k in found for n in range(ends[k], ends[k + 1])]
        for _, found in everything
    ]
    widest = tuple(max(reads, key=len))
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
        window = wavefronts[i] if modes else (None, None)
        cases.append(_Case(parts, numbers, *window, tuple(at for at, _ in found)))
        idle = widest[len(reads[i]) :]  # their columns are zero
        first = len(kept) + i * len(states)
        own = range(first, first + len(modes))  # the camera sees no lead of a drive
        count = len(_pairs(len(modes))[0]) if squares else 0
        first = len(kept) + len(means) + i * count
        products = range(first, first + count)
        reads[i] += [*idle, *(own if drift_slopes else ()), *products]

    options = dict(nodes=nodes, time_bins=time_bins)
    behind = _require_drawn_here(backdrop, cases)
    items = list(zip(cases, behind, strict=True))
    lines, row = _on_each_detector(
        _expand, items, detectors, len(widest), drift_slopes, squares, options
    )
    after = replace(
        before, clock_s=end_s, predicted=predicted, belief=belief.select(kept)
    )
    if squares:
        pairs = [
            f"{modes[i]}*{modes[j]}" for i, j in zip(*_pairs(len(modes)), strict=True)
        ]
        places = tuple(f"{i}:{pair}" for i in range(len(exposures)) for pair in pairs)
        means += [f"{name}:{pair}" for name in names for pair in pairs]
        products = _believe_products(
            places, drift, *(jnp.stack(x) for x in zip(*windows, strict=True))
        )
        belief = Gaussian(
            (*belief.names, *places),
            jnp.concatenate((belief.mean, products.mean)),
            block_diag(belief.root, products.root),
        )
    charges = {
        name: lines[detector][3][k]
        for name, detector, k in zip(names, detectors, row, strict=True)
    }
    held = charges
    if noise_charge is not None:
        held = {name: as_float_leaf(noise_charge[name]) for name in names}
        for name, charge in held.items():
            if charge.shape != charges[name].shape:
                raise ValueError(
                    f"noise_charge for {name!r} needs shape {charges[name].shape}"
                )

    groups = _groups_of(names, detectors, images)
    laws, gains, lights, views = [], [], [], []
    for places, one in groups:
        line = lines[detectors[places[0]]]
        if len(places) < len(line[0]):  # the detector has other groups too
            at = np.array([row[i] for i in places])
            line = jax.tree.map(lambda x, at=at: x[at], line)
        mean, response, words, _, starlight, gain = line
        gains.append(gain)
        noise = _join_noise(
            [prepared[i] for i in places], [held[names[i]] for i in places]
        )
        # Starlight that changes between exposures and is smooth in space belongs here,
        # as a term of the noise before the coupling. Its mean is in the mean already.
        light = None
        if one is not None:
            noise = prepared[places[0]].detector.on_charge(noise)
            some = [exposures[i] for i in places], [prepared[i] for i in places]
            coupled = noise.kernel is not None
            light = light_of(one, *some, *starlight, coupled=coupled)
        lights.append(light)
        unknown = None if light is None else light.patterns()
        mine = [reads[i] for i in places]
        if one is not None:
            seen = [(cases[i], prepared[i]) for i in places]
            tells = _tells_speckles(light, seen, response, mine, belief)
            depth = jnp.where(tells, 0.0, _depth(light, noise))
            views.append(_views(one, exposures, prepared, tells, depth, places))
        laws.append(SetLaw(mean, words, noise, unknown, response, belief, mine))
    pixels = laws[0] if len(laws) == 1 else GroupedLaw(laws, belief)
    return FrameLaw(
        pixels,
        charges,
        names,
        tuple(places for places, _ in groups),
        (*kept, *means),
        before,
        after,
        tuple(views),
        tuple(lights),
        _Camera(
            tuple(cases),
            tuple(detectors),
            tuple(options.items()),
            tuple(gains),
            squares,
        ),
    )


def _tells_speckles(light, seen, response, reads, belief) -> Array:
    """Say whether a law knows light as wide as a speckle from errors of single pixels.

    Args:
        light: The leftover of some exposures.
        seen: Each of these exposures, as :class:`_Case` and as numbers.
        response: Their slopes in the unknowns that they read, ``(E, ny, nx, K)``.
        reads: Which unknowns those are.
        belief: What is believed of all unknowns.
    """
    power = light.power * light.response_per_electron**2
    links = np.array([part.correlation is not None for part in light.leftover.parts])
    linked, alone = jnp.sum(power[links]), jnp.sum(power[~links])
    known = bool(light.leftover.learned_from)
    tells = links.any() & (known | (linked >= alone))
    power, whole, known = 0.0, True, True
    for i, (case, ready) in enumerate(seen):
        if light.stars[i] < 0:
            continue
        if (at := case.ripples()) is None:
            return tells
        errors = case.parts[1].wavefront_error
        widths = jnp.linalg.norm(belief.root[np.array(reads[i])[at]], axis=1)
        power += jnp.sum(response[i, ..., at.start : at.stop] ** 2 @ widths**2)
        sizes = widths.reshape(errors.ripples.shape) * errors.deviations[:, None]
        whole = whole & fills(errors, sizes, reach_lod(ready))
        known = known and bool(errors.learned_from)
    return tells | (whole & (known | (power >= alone)))


def _depth(light, noise) -> Array:
    """Return how far light that links no pixels stands above the noise, ``(E,)``.

    As a ratio of variances, in the middle one of the pixels that have such light.
    """
    links = np.array([part.correlation is not None for part in light.leftover.parts])
    power = jnp.sum(light.power[~links], axis=0) * light.response_per_electron**2
    variance = noise.variance
    # Light falls on a rim around the record too, where pixels are coupled.
    rim = (power.shape[-1] - variance.shape[-1]) // 2
    power = power[:, rim : power.shape[1] - rim, rim : power.shape[2] - rim]
    lit = (power > 0) & (variance > 0)
    depth = jnp.where(lit, power / jnp.where(lit, variance, 1.0), jnp.nan)
    return jnp.nan_to_num(jnp.nanmedian(depth, axis=(1, 2)))


class _Views(eqx.Module):
    """What the exposures of one leftover say about the light under each other.

    Attributes:
        apart: How far a place on the detector moves between two exposures, over its
            distance from the star, ``(E, E)``. Infinite between two stars that show the
            whole pattern, zero between others, and minus infinity for an exposure that
            the leftover does not have.
        depth: Variance of the light that links no pixels over that of the noise,
            ``(E,)``. Zero where the law tells such light from speckles.
        crowd: Pixels in a square of one lambda/D, or 1 if they are larger.
        targets: The star of each exposure.
    """

    apart: Array = eqx.field(converter=as_float_leaf)
    depth: Array = eqx.field(converter=as_float_leaf)
    crowd: Array = eqx.field(converter=as_float_leaf)
    targets: tuple[str, ...] = eqx.field(static=True)

    def turned(self, asked, seen) -> Array:
        """Return :meth:`FrameLaw.turned_of` for this leftover."""
        pairs = jnp.where(seen[:, None] & seen, self.apart, -jnp.inf)
        order = jnp.argsort(-pairs, axis=1)
        far = jnp.take_along_axis(pairs, order, axis=1)
        others = jnp.cumsum(jnp.where(far > _ONE_VIEW, self.depth[order], 0.0), axis=1)
        # The others tell the pattern to 1 / (1 + others) of its variance. That rest is
        # in single pixels for the law, and may be in speckles.
        depth = self.depth[:, None]
        quoted = 1 + depth / (1 + others)
        real = 1 + depth * (others + self.crowd) / (1 + others) ** 2
        enough = (far > _ONE_VIEW) & (real <= _ENOUGH**2 * quoted)
        best = jnp.max(jnp.where(enough, far, 0.0), axis=1)
        mine = asked & seen & (jnp.diagonal(pairs) > -jnp.inf)
        found = []
        for star in dict.fromkeys(self.targets):
            here = mine & np.array([target == star for target in self.targets])
            # The deep exposures of a star carry its planet.
            deep = here & (self.depth >= jnp.max(self.depth, where=here, initial=0) / 2)
            worst = jnp.min(best, where=deep, initial=jnp.inf)
            found.append(jnp.where(jnp.any(here), worst, -jnp.inf))
        found = jnp.max(jnp.stack(found))
        return jnp.where(found == -jnp.inf, jnp.inf, found)


def _views(one, exposures, prepared, tells, depth, places) -> _Views:
    """Return what the exposures of a call say about the light of one leftover.

    ``depth`` is that of the exposures at some places of the call.
    """
    targets = np.array([e.target for e in exposures])
    alike = targets[:, None] == targets
    rolls = jnp.stack([one.pointing.at(0.5).roll_deg for one in prepared])
    moved = 2 * jnp.abs(jnp.sin(jnp.radians(rolls[:, None] - rolls) / 2))
    mine = np.array([e.identity in one.exposures for e in exposures])
    # A reference star with a pattern of its own is no other view of the target.
    other = jnp.inf if one.common == 1 else 0.0
    both = jnp.where(tells, jnp.inf, jnp.where(alike, moved, other))
    both = jnp.where(mine[:, None] & mine, both, -jnp.inf)
    depth = jnp.zeros(len(targets)).at[np.array(places)].set(depth)
    crowd = pixels_in_lod(prepared[places[0]])
    return jax.lax.stop_gradient(_Views(both, depth, crowd, tuple(targets.tolist())))


def _images_of(image, exposures) -> tuple[Leftover, ...]:
    """Return the leftovers of a call, and refuse those that cannot be of it."""
    images = (image,) if isinstance(image, Leftover) else tuple(image or ())
    instrument = {e.identity: e.instrument for e in exposures}
    shared = [name for one in images for name in one.exposures]
    if len(shared) != len(set(shared)):
        raise ValueError(f"an exposure can be in one leftover only, got {shared}")
    missing = [name for name in shared if name not in instrument]
    if missing:
        raise ValueError(
            f"{missing} share leftover light, and are not in this call: all exposures "
            "that share it have to be scored together"
        )
    for one in images:
        used = sorted({instrument[name] for name in one.exposures})
        if len(used) > 1:
            raise ValueError(
                f"leftover light has one pattern of one color, and is named by the "
                f"instruments {used}"
            )
    return images


def _on_each_detector(function, items, detectors, *args) -> tuple[dict, list[int]]:
    """Run ``for_each`` on the items of each detector, whose results have one shape.

    Returns:
        The stacked results of each detector, and the row of each item in its stack.
    """
    places = {}
    for i, name in enumerate(detectors):
        places.setdefault(name, []).append(i)
    results = {
        name: for_each(function, [items[i] for i in at], *args)
        for name, at in places.items()
    }
    return results, [places[name].index(i) for i, name in enumerate(detectors)]


def _groups_of(names, detectors, images) -> list[tuple[tuple[int, ...], object]]:
    """Sort exposures into sets that share one unknown per pixel.

    A set is the places of its exposures and its leftover. Exposures of a detector that
    share none go with the set of its first named exposure in sorted order,
    so that reordering the visit preserves group membership.
    """
    of = {name: image for image in images for name in image.exposures}
    seen = {}
    for name, detector in sorted(zip(names, detectors, strict=True)):
        if name in of:
            seen.setdefault(detector, of[name])
    groups = {}
    for i, (name, detector) in enumerate(zip(names, detectors, strict=True)):
        image = of.get(name, seen.get(detector))
        groups.setdefault((detector, id(image)), ([], image))[0].append(i)
    return [(tuple(places), image) for places, image in groups.values()]


def _check_call(prepared, state) -> None:
    """Refuse a call whose parts do not belong together."""
    epoch = prepared[0].scene.epoch
    if state.epoch not in (None, epoch):
        raise ValueError(
            f"the state counts time from {state.epoch}, and these scenes from {epoch}"
        )
