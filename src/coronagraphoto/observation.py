"""Mean coadded images and the light beyond an optic's reach."""

from collections.abc import Mapping
from functools import partial
from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
from hwoutils.leaves import as_float_leaf, require_range
from hwoutils.status import NONFINITE, is_unknown
from jax import Array
from optixstuff import Pointing
from optixstuff.grids import PixelGrid
from optixstuff.light import SOURCE_LEFT_OUT, BandRule, Image, Wavefront
from optixstuff.spectral import gauss_legendre_cells
from skyscapes.light import background, cell_flux, sources
from skyscapes.scene import Scene

from coronagraphoto.exposure import Exposure, PreparedExposure, prepare
from coronagraphoto.observatory import Observatory

COMPONENTS = ("star", "planets", "disk", "local_sky", "detector")


class MissingLight(NamedTuple):
    """Exposure and estimates of light it misses, on the full wavelength rule.

    source_e estimates missing point and stellar wings per recorded pixel.
    It is infinite on unknown source pixels or without a usable estimate.
    noise_e is the marginal standard deviation including the predicted light,
    dark and read noise. source_sigma compares the two, without a threshold.
    disk_rim_e is the response-weighted input in the first ring of cells
    outside the optic, before masks, flat or coupling. It does not bound the
    remaining disk. The disk status also reports omissions inside the grid.
    """

    image: Image
    source_e: Array
    noise_e: Array
    source_sigma: Array
    disk_rim_e: Array


class _PointedCells(NamedTuple):
    """View the optic's fixed cells relative to the moving star."""

    grid: PixelGrid
    offset_arcsec: Array

    def pixel_to_unit(self, x, y):
        """Keep the detector axes. The sky reader applies the roll."""
        u, v = self.grid.pixel_to_unit(x, y)
        return u - self.offset_arcsec[0], v - self.offset_arcsec[1]

    def __getattr__(self, name):
        return getattr(self.grid, name)


def _sum_images(function, inputs):
    """Accumulate images and omitted flux without a stack of focal planes."""
    sample = jax.tree.map(lambda x: x[0], inputs)
    layout = jax.eval_shape(function, sample)
    zero = jax.tree.map(lambda x: jnp.zeros(x.shape, x.dtype), layout)

    @partial(jax.checkpoint, prevent_cse=False)
    def step(carry, item):
        image, flux = function(item)
        return (carry[0] + image, carry[1] + flux), None

    return jax.lax.scan(step, zero, inputs)[0]


def _light(ready, wavefront, nodes, time_bins, roll_stop_deg):
    scene, instrument = ready.scene, ready.instrument
    optics, pose = instrument.optics, instrument.pose
    grid = ready.detector.cells()
    if ready.command is not None:
        if wavefront is None:
            wavefront = ready.command
        else:
            command = ready.command.match(wavefront.names)
            wavefront = Wavefront(
                wavefront.names,
                wavefront.mean_nm + command.mean_nm,
                wavefront.spread_nm,
            )

    rule = instrument.rule
    response = instrument.response(ready.telescope, ready.detector)
    if scene.spectral_reads():
        # Spectral tables need concrete nodes to build their integration
        # operators. The static piece layout specifies these nodes exactly.
        if rule.pieces is None:
            raise ValueError("tabulated spectra need BandRule.from_band")
        with jax.ensure_compile_time_eval():
            pieces = [gauss_legendre_cells((a, b), n) for a, b, n in rule.pieces]
            nm, weights = zip(*pieces, strict=True)
            fixed = BandRule(
                jnp.concatenate(nm), jnp.concatenate(weights), rule.band, rule.pieces
            )
        response = eqx.error_if(
            response,
            jnp.any(rule.nodes_nm != fixed.nodes_nm)
            | jnp.any(rule.weights_nm != fixed.weights_nm),
            "the tabulated spectrum needs the original nodes and weights",
        )
        rule = fixed
    reduced = rule if nodes is None else optics.coarse(rule, nodes)
    duration_s = ready.plan.live_time_s / time_bins

    def electrons(flux):
        # Condense the product, including spectral losses, before the expensive
        # optics. The integration weights are already in response.
        if nodes is None:
            return (flux * response) * duration_s
        weight = rule.weights_nm
        factor = response / jnp.where(weight > 0, weight, 1)
        return (
            reduced.condense(flux * factor, axis=-1) * reduced.weights_nm * duration_s
        )

    def source(offset, diameter, counts):
        def at_node(node):
            nm, value = node
            image = optics.columns(offset, diameter, nm[None], grid, wavefront, pose)
            missing = jnp.any(image.status & SOURCE_LEFT_OUT)
            return image.weigh("node", value[None]), jnp.where(missing, abs(value), 0)

        return _sum_images(at_node, (reduced.nodes_nm, counts))

    def window(i):
        start, stop = ready.start_s, ready.stop_s
        if time_bins > 1:
            # Split live time, skipping dead time at the boundaries. With an
            # integral number of bins per frame no bin spans a read.
            frames = ready.plan.n_frames
            gap = (stop - start - ready.plan.live_time_s) / jnp.maximum(frames - 1, 1)
            left = jnp.floor(i * frames / time_bins)
            right = jnp.ceil((i + 1) * frames / time_bins) - 1
            stop = start + (i + 1) * duration_s + right * gap
            start = start + i * duration_s + left * gap
        mid = (start + stop) / 2
        pointing = ready.pointing
        if roll_stop_deg is not None:
            f = (mid - ready.start_s) / (ready.stop_s - ready.start_s)
            roll = pointing.roll_deg + f * (roll_stop_deg - pointing.roll_deg)
            pointing = Pointing(roll, pointing.offset_mas)

        sky = sources(scene, rule, start, stop)
        offsets = jnp.stack(
            pointing.detector_offsets_arcsec(*sky.offset_arcsec.T, parity=-1), axis=-1
        )
        counts = electrons(sky.flux)
        diameter = sky.diameter_arcsec[0]
        star, omitted = jax.lax.cond(
            diameter == 0,
            lambda: source(offsets[0], None, counts[0]),
            lambda: source(offsets[0], diameter, counts[0]),
        )
        empty = jax.tree.map(jnp.zeros_like, star)

        def planet(item):
            present, offset, light = item
            image, lost = source(offset, None, light)
            image = jax.tree.map(lambda x: jnp.where(present, x, 0), image)
            return image, jnp.where(present, lost, 0)

        planets = empty
        if len(sky.present) > 1:
            planets, lost = _sum_images(
                planet, (sky.present[1:], offsets[1:], counts[1:])
            )
            omitted = omitted + lost

        disk, local = empty, empty
        rim = jnp.zeros(())
        args = reduced.nodes_nm, grid, wavefront, pose
        if scene.disk is not None:
            cells = _PointedCells(
                optics.cells(grid).padded(1), pointing.offset_xy_arcsec
            )
            flux = cell_flux(scene, rule, mid, cells, pointing.roll_deg)
            dust = jnp.moveaxis(electrons(jnp.moveaxis(flux, 0, -1)), -1, 0)
            rim = jnp.sum(jnp.abs(dust.at[:, 1:-1, 1:-1].set(0)))
            disk = optics.apply(dust[:, 1:-1, 1:-1], *args)
            word = jnp.where(rim != 0, SOURCE_LEFT_OUT, 0).astype(jnp.int32)
            word = word | jnp.where(jnp.isfinite(rim), 0, NONFINITE).astype(jnp.int32)
            disk = eqx.tree_at(lambda x: x.status, disk, disk.status | word)
        if scene.local_zodi is not None:
            local = optics.uniform(electrons(background(scene, rule, mid)), *args)

        parts = star, planets, disk, local
        image = Image(
            jnp.stack([part.data for part in parts]),
            jnp.stack([part.status for part in parts]),
            grid,
            ("component",),
            "density",
            max(part.cutoff for part in parts),
        )
        return image, jnp.stack((omitted, rim))

    if time_bins == 1:
        return window(0)
    return _sum_images(window, jnp.arange(time_bins))


@eqx.filter_jit
def _render(
    ready: PreparedExposure, wavefront, nodes, time_bins, roll_stop_deg, report
):
    light, (lost, rim) = _light(ready, wavefront, nodes, time_bins, roll_stop_deg)
    detector, plan = ready.detector, ready.plan
    if report:
        # Integrate a uniform wing envelope with the same flat and coupling.
        light = Image(
            jnp.concatenate((light.data, jnp.ones_like(light.data[:1]))),
            jnp.concatenate((light.status, jnp.zeros_like(light.status[:1]))),
            light.grid,
            light.axes,
            light.measure,
            light.cutoff,
        )
    charge = detector.gather(light)
    ny, nx = detector.grid.shape
    y, x = charge.grid.shape
    y, x = (y - ny) // 2, (x - nx) // 2
    crop = (..., slice(y, y + ny), slice(x, x + nx))

    # The integrating read is affine. Its value at zero is the detector
    # component. Its derivative transports even the faintest signal without
    # subtracting two readings dominated by the electronic offset.
    baseline, record = jax.linearize(
        lambda q: detector.read_out(q, plan), jnp.zeros_like(charge.data[0])
    )
    recorded = jax.vmap(record)(charge.data)
    signals = len(COMPONENTS) - 1
    data = jnp.concatenate((recorded[:signals], baseline[None]))
    status = jnp.concatenate(
        (charge.status[:signals][crop], jnp.zeros_like(baseline[None], dtype=jnp.int32))
    )
    image = Image(data, status, detector.grid, ("component",), "total")
    if not report:
        return image

    total = charge.data[:signals].sum(axis=0)
    ipc = detector.hardware.ipc
    if ipc is None:
        variance = detector.noise(total, plan).variance
    else:
        before = detector.charge_variance(total, plan)
        variance = ipc.couple_variance(before)[crop] + detector.read_variance(plan)
    noise = jnp.sqrt(variance)
    support = ready.instrument.optics.support
    unknown = jnp.any(is_unknown(image.status[:2]), axis=0)
    if support is None:
        estimate = jnp.where(lost == 0, 0, jnp.inf)
    else:
        leak = support.leak_estimate_per_arcsec2
        estimate = lost * jnp.where(lost == 0, 0, leak) * recorded[-1]
    estimate = jnp.where(unknown, jnp.inf, estimate)
    ratio = jnp.where(
        noise > 0,
        estimate / jnp.where(noise > 0, noise, 1),
        jnp.where(estimate == 0, 0, jnp.inf),
    )
    return MissingLight(image, estimate, noise, ratio, rim)


def _observe(ready, wavefront, nodes, time_bins, roll_stop_deg, report):
    if not ready.instrument.makes_images:
        raise TypeError("an aperture table cannot make an image")
    if type(time_bins) is not int or time_bins < 1:
        raise ValueError("time_bins must be a positive integer")
    if roll_stop_deg is not None:
        if time_bins == 1:
            raise ValueError("a changing roll needs at least two time_bins")
        roll_stop_deg = as_float_leaf(roll_stop_deg)
        if roll_stop_deg.shape:
            raise ValueError("roll_stop_deg must be a scalar")
        require_range("roll_stop_deg", roll_stop_deg)
    if ready.instrument.rule.shares is not None:
        raise ValueError("supply the full rule and use nodes for a coarse prediction")
    return _render(ready, wavefront, nodes, time_bins, roll_stop_deg, report)


def expected(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    wavefront: Wavefront | None = None,
    *,
    nodes: int | None = None,
    time_bins: int = 1,
    roll_stop_deg: Array | None = None,
) -> Image:
    """Return mean coadded electrons before conversion to data numbers.

    Sum the component axis in COMPONENTS order for the recorded mean.
    The last component holds the detector's dark, clock charge and offset.
    Supply the wavefront of the window before the known mirror command.
    No drift or slew history is inferred here.

    Use one flux centroid per planet unless motion blurs the image. Increase
    time_bins until the image converges. For gaps choose a multiple of the
    frame count to exclude reads. A linear roll ends at the unwrapped
    roll_stop_deg. Pass nodes only for a solver preconditioner, never for
    reported values. Tabulated spectra require a fixed BandRule.from_band.
    """
    return _observe(
        prepare(sky, observatory, exposure),
        wavefront,
        nodes,
        time_bins,
        roll_stop_deg,
        False,
    )


def missing_light(
    sky: Mapping[str, Scene],
    observatory: Observatory,
    exposure: Exposure,
    wavefront: Wavefront | None = None,
    *,
    time_bins: int = 1,
    roll_stop_deg: Array | None = None,
) -> MissingLight:
    """Return the full image together with its missing-light diagnostics."""
    return _observe(
        prepare(sky, observatory, exposure),
        wavefront,
        None,
        time_bins,
        roll_stop_deg,
        True,
    )
