"""The law of a visit on the few pixels around a planet, with all of the starlight.

:func:`~coronagraphoto.visit.law` follows whole frames. What it leaves out is starlight
that nobody predicts, and light that is quadratic in a drift unless it is told
``squares=True``. Both vary together over the width of a speckle and with signs of their
own, so they need a covariance between pixels. A planet is measured in a few of them,
and there the covariance is a small dense matrix, made from the facts that the telescope
and its optics already state::

    near = law_near(sky, observatory, exposures, place_arcsec, state)
    belief, log_prob = near.given(frames)          # the planet's light and its error
    near.width("planet[0]")                        # that error, before any frame
    near.visit_time_s("planet[0]", 5e-3)           # the time that reaches one of 5e-3

The error of a measurement and the time that it takes are one calculation.

**Which law.** This one is for errors that nobody names, and for the time of a visit.
For a drift in named modes the law of whole frames with ``squares=True`` holds the same
light at every place at once, and maps are made from it.

**What it asks of an optic** is the field of the star (``fields``) and the axes on which
it takes points (``clock_rad``). The pupil is asked for only where an instrument names
an unknown error. So a ``DeliveredStar`` will do for errors that are modes with names.
"""

from collections.abc import Iterable, Mapping
from dataclasses import replace

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.leaves import as_float_leaf, is_concrete
from hwoutils.status import is_unknown
from jax import Array
from jax.scipy.linalg import block_diag, solve_triangular
from jax.typing import ArrayLike
from optixstuff.light import Lattice, Wavefront
from optixstuff.starlight import Ripples, Starlight, spread_power, wave_axis
from priorities import Factor, Gaussian, Process, product_correlation
from skyscapes.light import sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, Frame, _in_order, prepare_all
from coronagraphoto.observation import positive_light
from coronagraphoto.observatory import Observatory
from coronagraphoto.visit import (
    _ROUNDED,
    State,
    _drift_of,
    _join_noise,
    _require_settled,
    _values,
    law,
    settled,
)

__all__ = ["NearLaw", "law_near"]

_DARK = 1e-6  # tol: physical, share of the light of a star that a copy may leave out


class NearLaw(eqx.Module):
    """The joint normal law of some pixels in all exposures of a visit.

    The ``N`` records stand in one line: the pixels of the first exposure, then those of
    the second. Two cameras have different pixels, and :meth:`cut` takes them out of
    their images.

    **A longer visit.** ``stretch`` is a factor on the visit as a whole: every exposure
    takes that many more frames of the same length, and the gaps grow with them. So the
    noise of the reads grows like that of the light. Less than one frame is refused.

    Attributes:
        mean: Expected records at the values that stand in the model, ``(N,)``.
        status: Their status words.
        response: Their slopes in each shared value, shape ``(N, K)``.
        point: The shared values that stand in the model, shape ``(K,)``.
        belief: What is believed about them before the frames.
        noise: Covariance of the noise between the pixels of each exposure.
        memories_s: Memories of the one or two histories that each part of the starlight
            varies with, shape ``(T, 2)``, infinite where there is no second one. They
            are those of the pieces of the drift and of the unknown errors.
        settle_s: Their settling times, in the same way, zero for a history that
            follows at once. None where all of them do.
        parts: The parts between the pixels of two views of the star, in squared records
            per second, ``(T, P, P')`` for each pair of views ``i <= j``.
        view: For each exposure, which view of the star it has.
        start_s, stop_s: Window of each exposure, shape ``(E,)``.
        live_s: Time in which each collects light, shape ``(E,)``.
        n_frames: Frames that each takes, shape ``(E,)``.
        pixels: Rows and columns of the pixels of each exposure on its detector.
        exposures: Identities of the exposures.
    """

    mean: Array
    status: Array
    response: Array
    point: Array
    belief: Gaussian
    noise: tuple[Array, ...]
    memories_s: Array
    settle_s: Array | None
    parts: dict[tuple[int, int], Array]
    view: tuple[int, ...] = eqx.field(static=True)
    start_s: Array
    stop_s: Array
    live_s: Array
    n_frames: Array
    pixels: tuple[tuple[Array, Array], ...]
    exposures: tuple[str, ...] = eqx.field(static=True)

    def _bare(self) -> "NearLaw":
        """Leave out the names, so that one program serves all visits of one shape."""
        return replace(self, pixels=(), exposures=())

    def _checked(self, stretch) -> Array:
        stretch = as_float_leaf(stretch)
        return eqx.error_if(
            stretch,
            stretch * jnp.min(self.n_frames) < 1 - _ROUNDED,
            "an exposure cannot be shorter than one of its frames",
        )

    def cut(self, images: Iterable[Array]) -> Array:
        """Take the ``N`` records out of one image per exposure, in the law's order."""
        pairs = zip(images, self.pixels, strict=True)
        return jnp.concatenate([image[at] for image, at in pairs])

    def starlight(self, stretch: ArrayLike = 1.0) -> Array:
        """Return the covariance of the starlight alone, ``(N, N)``."""
        return _starlight(self._bare(), self._checked(stretch))

    def covariance(self, stretch: ArrayLike = 1.0) -> Array:
        """Return the covariance of the records at fixed shared values, ``(N, N)``."""
        return _covariance(self._bare(), self._checked(stretch))

    def given(self, frames: Iterable[Frame]) -> tuple[Gaussian, Array]:
        """Return what one record of every exposure says about the shared values.

        Args:
            frames: The records, in any order. Pixels that they call unknown are left
                out, so two laws are compared on the same records only.

        Returns:
            The updated belief, and the log density of the records. That is minus
            infinity if the law does not predict a pixel that is recorded, or a model
            could win by predicting less. The belief is then that of the others.
        """
        ordered = _in_order(frames, self.exposures)
        return self.score(
            self.cut([frame.data for frame in ordered]),
            self.cut([frame.status for frame in ordered]),
        )

    def score(self, data: Array, status: ArrayLike = 0) -> tuple[Gaussian, Array]:
        """Do the same for records that :meth:`cut` has taken out, shape ``(N,)``."""
        status = jnp.broadcast_to(jnp.asarray(status), data.shape)
        return _score(self._bare(), data, status)

    def width(self, name: str, stretch: ArrayLike = 1.0) -> Array:
        """Return the error with which this visit measures one shared value.

        Nothing is assumed about that value. The others keep their belief. It can be
        differentiated in what the telescope and its optics state.

        Args:
            name: Its name in ``belief``.
            stretch: Factor on the visit.
        """
        names = self.belief.names
        if name not in names:
            raise ValueError(f"{name!r} is no shared value of this visit; have {names}")
        return _width(self._bare(), names.index(name), self._checked(stretch))

    def visit_time_s(self, name: str, width: float, longest: float = 1e3) -> Array:
        """Return the first time on the sky that measures a shared value to some width.

        Starlight that stays and starlight that changes follow with their memories. A
        longer visit can be worse, because more of the light has changed, so the curve
        is searched from the short end: one frame in the shortest exposure.

        Args:
            name: Name of the value in ``belief``.
            width: Error wanted, in the unit of the value.
            longest: Largest factor on this visit that is tried.

        Returns:
            From the first start to the last stop, in seconds. Infinite where no factor
            up to ``longest`` is enough. It tries 25 of them, so a width within about 2
            percent of the best that any time gives may be missed.
        """
        stretches = np.geomspace(1 / float(jnp.min(self.n_frames)), longest, 25)
        enough = [bool(self.width(name, x) <= width) for x in stretches]
        if not any(enough):
            return jnp.array(jnp.inf)
        first = enough.index(True)
        low, high = np.log(stretches[max(first - 1, 0)]), np.log(stretches[first])
        for _ in range(20 if first else 0):
            middle = (low + high) / 2
            reached = self.width(name, np.exp(middle)) <= width
            low, high = (low, middle) if reached else (middle, high)
        return np.exp(high) * (jnp.max(self.stop_s) - jnp.min(self.start_s))


@eqx.filter_jit
def _starlight(near: NearLaw, stretch) -> Array:
    ends = np.cumsum([0, *(len(noise) for noise in near.noise)])

    # A longer visit is a shorter memory and settling time.
    settle_s = None if near.settle_s is None else near.settle_s / stretch
    alike = product_correlation(
        near.memories_s / stretch, settle_s, near.start_s, near.stop_s
    )
    alike = alike * stretch**2 * jnp.outer(near.live_s, near.live_s)
    total = jnp.zeros((ends[-1], ends[-1]))
    for (i, j), parts in near.parts.items():
        here, there = (np.flatnonzero(np.array(near.view) == v) for v in (i, j))
        block = jnp.einsum("tab,tpq->apbq", alike[:, here][:, :, there], parts)
        rows = ends[here][:, None] + np.arange(parts.shape[1])
        columns = ends[there][:, None] + np.arange(parts.shape[2])
        total = total.at[rows[:, :, None, None], columns].set(block)
        across = jnp.transpose(block, (2, 3, 0, 1))
        total = total.at[columns[:, :, None, None], rows].set(across)
    return total


@eqx.filter_jit
def _covariance(near: NearLaw, stretch) -> Array:
    return _starlight(near, stretch) + stretch * block_diag(*near.noise)


def _whiten(near, data, status, stretch):
    """Return the shared values' response and the misfit in units of the noise."""
    known = ~(is_unknown(near.status) | is_unknown(status))
    covariance = _covariance(near, stretch)
    covariance = jnp.where(known[:, None] & known, covariance, jnp.eye(len(known)))
    root = jnp.linalg.cholesky(covariance)
    # A bad pixel may hold anything, and a derivative reads both sides of a choice.
    misfit = jnp.where(known, data, 0.0) - jnp.where(known, near.mean, 0.0)
    slopes = stretch * jnp.where(known[:, None], near.response, 0.0)
    columns = solve_triangular(root, jnp.column_stack((slopes, misfit)), lower=True)
    volume = jnp.sum(jnp.log(jnp.diag(root)))
    constant = -volume - 0.5 * jnp.sum(known) * jnp.log(2 * jnp.pi)
    return columns[:, :-1], columns[:, -1], constant


@eqx.filter_jit
def _score(near: NearLaw, data, status) -> tuple[Gaussian, Array]:
    rows, misfit, constant = _whiten(near, data, status, 1.0)
    factor = Factor(near.belief.names, near.point, rows, misfit, constant)
    belief, log_prob = near.belief.given(factor)
    lost = jnp.any(is_unknown(near.status) & ~is_unknown(status))
    return belief, jnp.where(lost, -jnp.inf, log_prob)


@eqx.filter_jit
def _width(near: NearLaw, at: int, stretch) -> Array:
    rows, _, _ = _whiten(near, near.mean, near.status, stretch)
    others = np.delete(np.arange(len(near.belief.names)), at)
    priors = rows[:, others] @ near.belief.root[others]
    inside = jnp.eye(priors.shape[1]) + priors.T @ priors
    mixed = priors.T @ rows[:, at]
    fitted = jnp.linalg.solve(inside, mixed)
    residual = rows[:, at] - priors @ fitted
    information = residual @ residual + fitted @ fitted
    return information**-0.5


class _Patch(eqx.Module):
    """The pixels of one detector near the planet, and the points that see them.

    Attributes:
        rows, columns: The pixels whose records are used, ``P`` of them.
        from_y, from_x: The ``C`` pixels whose charge these hold.
        coupling: Share of the charge of each that each records, ``(P, C)``.
        flat: Sensitivity of the ``C`` pixels.
        lattices: The points in which the field is held, ``J`` in all of them.
        read: Reads them at four places in each of the ``C`` pixels, ``(4, C, J)``.
    """

    rows: Array
    columns: Array
    from_y: Array
    from_x: Array
    coupling: Array
    flat: Array
    lattices: tuple[Lattice, ...]
    read: Array

    def on(self, function, axis=-1) -> Array:
        """Join what a function of a grid, rows and columns gives in all the points.

        An optic wants a grid that is fine enough for an image, and a field needs half
        of that. So it gets one with a point between every two, which are left out.
        """
        seen = []
        for lattice in self.lattices:
            (ny, nx), grid = lattice.grid.shape, lattice.grid
            finer = replace(
                grid,
                shape=(2 * ny - 1, 2 * nx - 1),
                center_x=2 * grid.center_x,
                center_y=2 * grid.center_y,
                basis=tuple(tuple(x / 2 for x in row) for row in grid.basis),
            )
            rows, columns = (2 * part.ravel() for part in np.indices((ny, nx)))
            seen.append(function(finer, rows, columns))
        return jnp.concatenate(seen, axis=axis)


def _lay_patch(ready, kernel, place_arcsec, reach_lod) -> _Patch:
    """Pick the pixels of one detector that a planet reaches at any roll of a visit."""
    detector, grid = ready[0].detector, ready[0].detector.grid
    x, y = (np.asarray(part) for part in grid.coordinates())
    near, bluest, centers = np.zeros(x.shape, bool), np.inf, []
    for one in ready:
        optics, nodes = one.instrument.optics, np.asarray(one.instrument.rule.nodes_nm)
        width, blue = (
            float(lambda_d_to_arcsec(1.0, nm, optics.diameter_m))
            for nm in (nodes.mean(), nodes.min())
        )
        bluest = min(bluest, blue)
        at = one.pointing.at(0.5).detector_offsets_arcsec(*place_arcsec, parity=-1)
        at = one.magnified(jnp.stack(at))
        if one.instrument.pose is not None:
            at = at + one.instrument.pose.shift_arcsec
        near |= np.hypot(x - float(at[0]), y - float(at[1])) < reach_lod * width
        centers.append(np.round(np.asarray(at, float) / width, 6) * width)
    rows, columns = np.nonzero(near)
    if not rows.size:
        raise ValueError("no pixel of the detector lies near this place")
    from_y, from_x, coupling = _couple(kernel, rows, columns, detector)
    flat = jnp.ones(len(from_y))
    # Light at the four places of Gauss integrates over a pixel. With pixels of 0.45
    # lambda/D it is right to 2e-4 of the peak.
    side = 1 / 12**0.5
    inside = np.array([(a, b) for b in (-side, side) for a in (-side, side)])
    # Charge may come from pixels beside a window.
    middle = np.stack(grid.pixel_to_unit(from_x, from_y), axis=-1)
    places = middle + (inside @ np.asarray(grid.basis).T)[:, None]
    clock = float(ready[0].instrument.optics.clock_rad)
    lattices, read = _lay_lattices(places, np.unique(centers, axis=0), bluest, clock)
    used = map(jnp.asarray, (rows, columns, from_y, from_x))
    return _Patch(*used, coupling, flat, lattices, read)


def _lay_lattices(places, centers, width_arcsec, clock_rad):
    """Lay points around the planet at every roll, and find how the places read them.

    Two rolls that lie close to each other share points, where that takes fewer.
    """

    def lay(at):
        step = 0.5 * width_arcsec
        return Lattice.around(at, 0.5 / width_arcsec, step, clock_rad=clock_rad)

    size = lambda lattice: np.prod(lattice.grid.shape)  # noqa: E731
    middles = places.mean(axis=0)
    apart = np.hypot(*np.moveaxis(middles[:, None] - centers, -1, 0))
    nearest = np.argmin(apart, axis=1)
    groups = []
    for k in np.unique(nearest):
        mine = nearest == k
        for i, (other, lattice) in enumerate(groups):
            both = lay(places[:, mine | other].reshape(-1, 2))
            if size(both) <= size(lattice) + size(lay(places[:, mine].reshape(-1, 2))):
                groups[i] = mine | other, both
                break
        else:
            groups.append((mine, lay(places[:, mine].reshape(-1, 2))))
    blocks = []
    for mine, lattice in groups:
        weights, _ = lattice.weights(places[:, mine].reshape(-1, 2))
        block = jnp.zeros((*places.shape[:2], weights.shape[-1]))
        weights = weights.reshape(len(places), -1, weights.shape[-1])
        blocks.append(block.at[:, np.flatnonzero(mine)].set(weights))
    return tuple(lattice for _, lattice in groups), jnp.concatenate(blocks, axis=-1)


def _couple(kernel, rows, columns, detector):
    """Return the pixels whose charge is recorded in some pixels, and their shares.

    Charge comes from pixels of the array only, also where a window ends inside it.
    """
    if kernel is None:
        return rows, columns, jnp.eye(len(rows))
    ky, kx = kernel.shape
    dy, dx = (part.ravel() for part in np.mgrid[:ky, :kx])
    places = np.stack((rows[:, None] - dy + ky // 2, columns[:, None] - dx + kx // 2))
    feeding, at = np.unique(places.reshape(2, -1), axis=1, return_inverse=True)
    share = jnp.zeros((len(rows), feeding.shape[1]))
    record = np.repeat(np.arange(len(rows)), dy.size)
    share = share.at[record, at.ravel()].add(jnp.tile(kernel[dy, dx], len(rows)))
    first, size = (
        np.array(pair)[:, None]
        for pair in (detector.origin_yx, detector.hardware.shape)
    )
    real = np.all((feeding + first >= 0) & (feeding + first < size), axis=0)
    return *feeding[:, real], share[:, real]


@eqx.filter_jit
def _find_star(scene, passband, start_s, stop_s, observer, pointing):
    """Return the place of the star on the detector, its diameter, and its fluxes."""
    light = sources(scene, passband, start_s, stop_s, observer)
    place = pointing.at(0.5).detector_offsets_arcsec(*light.offset_arcsec[0], parity=-1)
    return jnp.stack(place), light.diameter_arcsec[0], light.flux[0]


@eqx.filter_jit
def _look(optics, nodes_nm, wavefronts, pose, star, drift, errors, axis, patch, size):
    """Return the star's light in one patch, as one kind of exposure sees it.

    Args:
        optics: The optic.
        nodes_nm: Wavelength of each node.
        wavefronts: Names of the drifting modes, and the command or None.
        pose: Where the detector sits, or None.
        star: Its place and diameter, and the electrons per second at each node that one
            of the four places in a pixel stands for, for a field of one per arcsecond.
        drift: The pieces of the drift: how far each moves each mode, its memory and its
            settling time, the last None for pieces that follow at once.
        errors: The unknown errors of the visit, each with whether it reaches here.
        axis: Cycles per meter of the ripples along each axis, or None without errors.
        patch: The pixels.
        size: Magnification of the pupil, or None.
    """
    (names, command), (place, diameter, electrons), (gain_nm, tau_s, settle_s) = (
        wavefronts,
        star,
        drift,
    )

    def field(nm):
        wavefront = command
        if names:
            wavefront = Wavefront(names, nm)
            wavefront = wavefront if command is None else wavefront + command

        def at_points(grid, rows, columns):
            seen = optics.fields(place, diameter, nodes_nm, grid, wavefront, pose)
            return seen[..., rows, columns]

        seen = patch.on(at_points)
        return seen.reshape(-1, seen.shape[-1])

    still = jnp.zeros(len(names))
    known = field(still)
    slopes = jax.jacfwd(field)(still) if names else jnp.zeros((*known.shape, 0))
    if errors:
        pupil = optics.pupil_axes_m()
        if size is not None:
            pupil = tuple(size * jnp.asarray(places) for places in pupil)
        answer = patch.on(
            lambda *points: optics.pupil_response(
                nodes_nm, *points, command, pose, place
            ),
            axis=2,
        )
        powers = [
            one * spread_power(lambda f, e=error: jnp.stack(e.at(f)), axis)
            for error, one in errors
        ]
        powers = jnp.stack(powers, axis=1)
        ripples = Ripples.across(answer, pupil, axis)
    else:
        ripples, powers = Ripples.none(*known.shape), jnp.zeros((2, 0, 1, 1))
    copies = len(known) // len(nodes_nm)  # polarizations, which add as light
    root = jnp.sqrt(jnp.repeat(electrons, copies))[:, None]
    settle = None
    if settle_s is not None or any(e.settle_s is not None for e, _ in errors):
        modes_s = jnp.zeros_like(tau_s) if settle_s is None else settle_s
        errors_s = (0.0 if e.settle_s is None else e.settle_s for e, _ in errors)
        settle = jnp.concatenate((modes_s, *map(jnp.atleast_1d, errors_s)))
    return Starlight(
        root * known,
        root * jnp.moveaxis(slopes @ gain_nm, -1, 0),
        replace(ripples, answer=root[..., None, None] * ripples.answer),
        *powers,
        jnp.repeat(nodes_nm, copies),
        patch.read,
        jnp.concatenate((tau_s, *(jnp.atleast_1d(e.tau_s) for e, _ in errors))),
        settle,
    )


def _fold(view: Starlight, nodes: int) -> Starlight:
    """Return a view with fewer copies of the star and the same light.

    The points on a star do not interfere, so each is a copy of its field. Light is the
    sum of their squares, and any rotation among them leaves it as it is. The points on
    a small star see nearly one field and its slopes. Turned so that each copy is as
    bright as it can be after those before it, most of them are dark, and are left out.
    """
    samples, points = view.known.shape
    copies = samples // nodes
    if copies == 1 or len(view.path_nm2) or not is_concrete(view):
        return view
    fields = np.concatenate((view.known[None], view.modes))
    each = np.moveaxis(fields.reshape(-1, nodes, copies, points), 0, 2)
    _, size, rows = np.linalg.svd(each.reshape(nodes, copies, -1), full_matrices=False)
    light = size**2
    bright = light > _DARK * light.sum(axis=1, keepdims=True)
    kept = max(1, int(bright.sum(axis=1).max()))
    turned = (size[..., None] * rows)[:, :kept].reshape(nodes, kept, -1, points)
    turned = np.moveaxis(turned, 2, 0).reshape(-1, nodes * kept, points)
    return replace(
        view,
        known=turned[0],
        modes=turned[1:],
        ripples=Ripples.none(nodes * kept, points),
        wavelength_nm=np.repeat(np.asarray(view.wavelength_nm)[::copies], kept),
    )


@eqx.filter_jit
def _shine(view):
    """Return the mean light of all unknown errors in each pixel of a view."""
    return jnp.sum(view.unknown(), axis=0)


@eqx.filter_jit
def _relate(here, there, shares):
    """Return the times and the parts of the covariance between two views."""
    memories_s, settle_s, parts = here.covariance(there)
    parts = jnp.einsum("pc,tcd,qd->tpq", shares[0], parts, shares[1])
    return memories_s, settle_s, parts


def _tell_apart(tree):
    """Return what two equal sets of numbers have in common, or None if traced."""
    if not is_concrete(tree):
        return None
    leaves, structure = jax.tree.flatten(tree)
    return structure, tuple(np.asarray(x, np.float32).tobytes() for x in leaves)


def _view_stars(exposures, ready, patches, drift):
    """Return the views of the star in a visit, and which of them each exposure has.

    Exposures of one star through one instrument at one command share a view.
    """
    unknown = {}
    for one in ready:
        for name in one.instrument.unknown:
            unknown.setdefault(name, one.telescope.unknown[name])
    # The pupil is asked for where an error lies anywhere on it, and not otherwise.
    axis = None
    if unknown:
        axis = jnp.asarray(wave_axis([one.pupil_axes_m() for one in ready]))
    keys, views, view = [], [], []
    for i, (exposure, one, patch) in enumerate(
        zip(exposures, ready, patches, strict=True)
    ):
        instrument = one.instrument
        optics, nodes_nm = one.optics, jnp.asarray(instrument.rule.nodes_nm)
        where = one.telescope.observer, one.pointing
        place, diameter, flux = _find_star(
            one.scene, one.passband, one.start_s, one.stop_s, *where
        )
        place, diameter = one.magnified(place), one.magnified(diameter)
        # Another roll may round the place of a star on the axis in another way.
        width = lambda_d_to_arcsec(1.0, nodes_nm[0], optics.diameter_m)
        rounded = jnp.round(place / width, 9) * width + 0.0
        # Errors on the pupil are carried from the middle of the star alone.
        diameter = None if unknown else diameter
        numbers = _tell_apart((rounded, diameter, flux, one.command))
        numbers = i if numbers is None else numbers
        key = exposure.instrument, exposure.settings, numbers
        if key not in keys:
            electrons = flux * instrument.response(one.telescope, one.detector)
            area = one.detector.grid.pixel_area / len(patch.read)
            electrons = positive_light(electrons * instrument.rule.weights_nm)
            star = place, diameter, electrons * area
            errors = [
                (one.telescope.unknown[name], float(name in instrument.unknown))
                for name in unknown
            ]
            keys.append(key)
            seen = _look(
                optics,
                nodes_nm,
                (drift.names, one.command),
                instrument.pose,
                star,
                (drift.gain, drift.tau_s, drift.settle_s),
                errors,
                axis,
                patch,
                one.magnification,
            )
            views.append(_fold(seen, len(nodes_nm)))
        view.append(keys.index(key))
    return views, view


def _check(exposures, ready, state, drift) -> Process:
    """Refuse what this law does not hold, and return the drift."""
    for one, exposure in zip(ready, exposures, strict=True):
        if one.instrument.unknown is None:
            raise ValueError(
                f"say what the instrument {exposure.instrument!r} does not know: name "
                "errors of Telescope.unknown, or an empty tuple for exact optics"
            )
        if one.slew_kick_nm is not None:
            raise ValueError("light that a slew adds is not in this law")
        if one.telescope.history is not None:
            raise ValueError(
                "this law takes one wavefront for each exposure, and the telescope has "
                "a history that moves inside it. Score whole frames with visit.law, "
                "which follows it. Or, where it hardly moves inside an exposure, take "
                "it off the telescope and put its mean into Exposure.command, from "
                "history.over(start_s, stop_s).mean_nm"
            )
        if one.telescope.attitude_response is not None:
            raise ValueError(
                "this law takes one wavefront for all rolls, and the telescope answers "
                "to its roll. Score whole frames with visit.law"
            )
        if one.instrument.camera is not None:
            raise ValueError("this law holds images, and not spectra")
        if not one.detector.gaussian_reads:
            raise ValueError("the record of this detector is not linear in the light")
    if drift.stir is not None:
        raise ValueError(
            "this law takes a drift whose pieces are pushed apart from each other, and "
            "the drift of this telescope has noise that they share (Process.stir)"
        )
    return _require_settled(state, drift)


def law_near(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposures: Iterable[Exposure],
    place_arcsec: ArrayLike,
    state: State | None = None,
    *,
    reach_lod: float = 2.5,
    noise_charge: Mapping[str, ArrayLike] | None = None,
    nodes: int | None = None,
    time_bins: int = 1,
) -> NearLaw:
    """Return the law of the pixels around one place in the sky, starlight included.

    The errors of the wavefront are those that each instrument names in ``unknown``. All
    exposures see one pattern of each, whatever their star, color, command or camera.
    With such errors the star counts as a point, and otherwise it has its diameter.

    **Normal approximation.** The mean and the covariance are exact while the fields are
    linear in the errors. Starlight itself is not normal: a few errors that nobody
    predicts leave long tails, so a width is right and the chance of a large error is
    not. The planet's own image moves a little with the drift too. That is left out.

    **The covariance holds the light that goes with the square of the errors.** It is
    needed: a coronagraph takes away most of the star's own wave, and then the light of
    the error alone is not small beside the part that is linear in it. For 3 nm of
    errors that nobody knows behind a round mask, the linear part alone quoted errors of
    a planet that were 2.5 times too small, and far more so for smooth ripples.

    A second planet or dust in these pixels has to be in the sky, or the planet gets its
    light.

    Args:
        sky: The scene of each target, by name.
        observatory: The observatory. Its telescope says how the wavefront drifts, and
            what is not known of it.
        exposures: Exposures of any cameras that take images, as for
            :func:`~coronagraphoto.visit.law`. Two cameras may expose at one time.
        place_arcsec: Place (east, north) of the planet from the star.
        state: Shared values and what is believed about them, from
            :func:`~coronagraphoto.visit.settled`.
        reach_lod: Pixels within this distance of the place at any roll are used, in
            resolution elements at the middle of the band.
        noise_charge: Charge at which the noise is formed, the unknown light included,
            keyed by exposure identity, or None for that of the model.
        nodes: As for :func:`~coronagraphoto.observation.collect`.
        time_bins: As there.
    """
    exposures = tuple(exposures)
    if state is None:
        state = settled(sky, observatory)
    ready = prepare_all(sky, observatory, exposures)
    drift = _check(exposures, ready, state, _drift_of(observatory.telescope))
    joint = law(
        sky, observatory, exposures, state,
        nodes=nodes, time_bins=time_bins, drift_slopes=False, noise_charge=noise_charge,
    )  # fmt: skip
    one_group = len(joint.groups) == 1
    laws = (joint.pixels,) if one_group else joint.pixels.groups
    patches = [None] * len(ready)
    for group, pixels in zip(joint.groups, laws, strict=True):
        if pixels.noise.offsets is not None:
            raise ValueError("offsets of whole lines are not in this law")
        members = [ready[i] for i in group]
        kernel = members[0].detector.on_charge(pixels.noise).kernel
        # Known numbers say which pixels these are, also in a compiled function.
        with jax.ensure_compile_time_eval():
            patch = _lay_patch(members, kernel, place_arcsec, reach_lod)
        for i in group:
            detector = ready[i].detector
            flat = detector.hardware.flat
            if flat is None:
                patches[i] = patch
            else:
                row, column = detector.origin_yx
                gains = flat[patch.from_y + row, patch.from_x + column]
                patches[i] = replace(patch, flat=gains)
    views, view = _view_stars(exposures, ready, patches, drift)
    shine = [_shine(one) for one in views]

    values = _values(sky, observatory, state.shared)
    point = jnp.concatenate((jnp.zeros(0), *(value.ravel() for value in values)))
    records, shares = [None] * len(ready), {}
    for group, pixels in zip(joint.groups, laws, strict=True):
        members = [ready[i] for i in group]
        lights = [shine[view[i]] for i in group]
        if noise_charge is None:
            charges = [joint.charge[joint.exposures[i]] for i in group]
            for k, (i, one) in enumerate(zip(group, members, strict=True)):
                patch, electrons = patches[i], lights[k] * one.plan.live_time_s
                rim = (charges[k].shape[0] - one.detector.grid.shape[0]) // 2
                charges[k] = (
                    charges[k]
                    .at[patch.from_y + rim, patch.from_x + rim]
                    .add(patch.flat * electrons)
                )
            noise = _join_noise(members, charges)
        else:
            charges = [as_float_leaf(noise_charge[joint.exposures[i]]) for i in group]
            noise = pixels.noise
        noise = members[0].detector.on_charge(noise)
        for k, (i, one) in enumerate(zip(group, members, strict=True)):
            patch, detector = patches[i], one.detector
            at = patch.rows, patch.columns
            edge = (noise.before.shape[1] - detector.grid.shape[0]) // 2
            before = noise.before[k][patch.from_y + edge, patch.from_x + edge]
            # A full pixel has no variance. ``status`` marks the records that hold it.
            before = jnp.where(jnp.isfinite(before), before, 0.0)
            blurred = (patch.coupling * before) @ patch.coupling.T
            adds = detector.response_per_electron(charges[k], one.plan)
            share = jnp.max(adds) * patch.coupling * patch.flat
            shares.setdefault(view[i], share)
            slopes = jnp.zeros((len(patch.rows), point.size))
            slopes = slopes.at[:, np.array(pixels.reads[k], int)].add(
                pixels.response[k][at]
            )
            mean = pixels.mean[k][at] + slopes @ point
            records[i] = (
                mean + share @ lights[k] * one.plan.live_time_s,
                pixels.status[k][at],
                slopes,
                blurred + jnp.diag(noise.after[k][at]),
            )
    mean, status, response, noise = zip(*records, strict=True)
    pairs = {
        (i, j): _relate(views[i], views[j], (shares[i], shares[j]))
        for i in range(len(views))
        for j in range(i, len(views))
    }
    return NearLaw(
        mean=jnp.concatenate(mean),
        status=jnp.concatenate(status),
        response=jnp.concatenate(response),
        point=point,
        belief=joint.belief.select(joint.belief.names[: point.size]),
        noise=noise,
        memories_s=pairs[0, 0][0],
        settle_s=None if views[0].settle_s is None else pairs[0, 0][1],
        parts={pair: parts for pair, (*_, parts) in pairs.items()},
        view=tuple(view),
        start_s=jnp.stack([one.start_s for one in ready]),
        stop_s=jnp.stack([one.stop_s for one in ready]),
        live_s=jnp.stack([one.plan.live_time_s for one in ready]),
        n_frames=jnp.stack([as_float_leaf(one.plan.n_frames) for one in ready]),
        pixels=tuple((patch.rows, patch.columns) for patch in patches),
        exposures=joint.exposures,
    )
