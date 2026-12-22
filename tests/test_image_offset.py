"""A hardware image offset moves the rendered image on the detector.

The offset is a displacement of the finished image in detector pixels, so it
does not turn with the roll and one value serves every product and node.
"""

from functools import partial

import chargedup as cu
import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    GaussianCoronagraph,
    IntegratedGaussianCoronagraph,
    exposure_for,
    gaussian_pixels,
    make_path,
    make_system,
    with_instrument,
    with_registration,
    with_zodi,
)
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from optixstuff import AbstractSpeckleField, FramePlan, Rates, SpeckleRealization
from optixstuff.grids import Image, Measure
from optixstuff.spectral import Band, Quadrature
from skyscapes import PrecomputedZodi
from skyscapes.disk import AYOExozodi

import coronagraphoto as cp
from coronagraphoto import simulation

N = 40
STEP_LOD = 0.25


def _setup(**fields):
    path = make_path(n=N, step=STEP_LOD)
    scene = make_system(smooth_planet=True, contrast=1e-10)
    exposure, sampling = exposure_for(
        scene, Quadrature.monochromatic(550.0), observatory=path
    )
    return scene, path, exposure, sampling, fields


def _pixel_mas(path):
    return 1e3 * path.instruments[0].detector.pixel_scale_arcsec


def _planet(scene, path, exposure, sampling):
    rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
    return rates.planet[0, 0]


def _with_offset(path, offset_mas):
    return with_registration(path, offset_mas)


@vv.seam("optixstuff", "coronagraphoto")
@pytest.mark.parametrize("roll_deg", [0.0, 40.0])
def test_registration_rolls_the_planet_by_whole_pixels(roll_deg, monkeypatch):
    """Fails on a wrong sign, unit or axis, or an offset that turns with the roll.

    Truth: np.roll of the planet rendered at the same roll without the offset.
    A detector registration of (+3, -2) detector pixels (given in mas) puts the planet
    three columns toward +x and two rows toward -y at roll 0 and at roll 40
    degrees alike: a roll turns the sky, not the detector. The support moves
    with the offset, so the comparison needs no mask exception; the rows and
    columns np.roll wraps around are excluded. The planet is 10 pixels off
    axis, well inside the stamp. Tolerance: 64 operations of round-off at the
    peak (the piecewise-constant stamp collects whole cells at a whole-pixel
    shift; the offset converts through the pixel scale, 1 ulp). ``observe``
    refuses the registration without rendering.
    """
    scene = make_system(smooth_planet=True, contrast=1e-10)
    path = make_path(n=N, step=STEP_LOD)
    exposure, sampling = exposure_for(
        scene,
        Quadrature.monochromatic(550.0),
        roll_deg=roll_deg,
        plan=FramePlan(1.0, 1),
        observatory=path,
    )
    base = np.asarray(_planet(scene, path, exposure, sampling))
    pixel_mas = _pixel_mas(path)
    moved_path = _with_offset(path, jnp.array([3.0, -2.0]) * pixel_mas)
    moved = np.asarray(_planet(scene, moved_path, exposure, sampling))
    atol = roundoff(base.max(), n_ops=64, dtype=base.dtype)
    rolled = np.roll(base, (-2, 3), axis=(0, 1))
    inner = (slice(0, -2), slice(3, None))  # the wrapped rows and columns excluded
    np.testing.assert_allclose(moved[inner], rolled[inner], rtol=0, atol=atol)
    assert np.abs(moved - base).max() > 0.1 * base.max()
    monkeypatch.setattr(
        simulation, "_read", lambda *_, **__: pytest.fail("rendered before refusing")
    )
    with pytest.raises(NotImplementedError, match="registration_mas"):
        cp.observe(jax.random.key(0), scene, moved_path, exposure, sampling=sampling)


def test_offset_compiles_once_and_is_differentiable(precision):
    """Fails if a new offset value retraces or the offset gradient is wrong.

    Truth: a trace counter (three offsets, one trace); in float64 a central
    difference of the weighted planet image, step 1e-3 pixel, exact between
    cell edges (the read is piecewise linear in the offset), tolerance 1e-8.
    """
    scene, path, exposure, sampling, _ = _setup()
    pixel_mas = _pixel_mas(path)
    path = _with_offset(path, jnp.zeros(2))
    weights = jnp.asarray(np.random.default_rng(7).normal(size=(N, N)))

    def planet(offset_mas):
        edited = eqx.tree_at(
            lambda p: p.instruments[0].detector.registration_mas,
            path,
            offset_mas,
        )
        return _planet(scene, edited, exposure, sampling)

    @eqx.filter_jit
    @eqx.debug.assert_max_traces(max_traces=1)
    def total(offset_mas):
        return jnp.sum(weights * planet(offset_mas))

    for fraction in ((0.0, 0.0), (0.3, -0.2), (-1.4, 2.6)):
        total(jnp.asarray(fraction) * pixel_mas)
    if precision == np.float64:
        offset = jnp.array([0.3, 0.2]) * pixel_mas
        h = 1e-3 * pixel_mas
        gradient = jax.jit(jax.grad(total))(offset)
        for axis in range(2):
            step = jnp.zeros(2).at[axis].set(h)
            fd = (total(offset + step) - total(offset - step)) / (2 * h)
            np.testing.assert_allclose(gradient[axis], fd, rtol=1e-8)


class _Lobed(GaussianCoronagraph):
    """The Gaussian tables with a lobed star and a sloping sky transmission."""

    def __init__(self, n=N, step=STEP_LOD):
        """Build the tables; the stellar lobe and the sky ramp are not uniform."""
        super().__init__(n, step)
        x, _ = self.grid.coordinates()
        self.sky_trans = Image(
            0.3 * (1 + 0.04 * x),
            self.grid,
            (),
            Measure.intensive(),
            "transmission",
        )

    def _native_stellar_map(self, stellar_diameter_lod):
        """A leakage lobe off axis, so no symmetry hides a misplaced shift."""
        x, y = self.grid.coordinates(dtype=stellar_diameter_lod.dtype)
        lobe = 1 + 3 * jnp.exp(-((x - 1.5) ** 2 + (y + 1.0) ** 2) / (2 * 1.2**2))
        return Image(
            1e-9 * self.grid.pixel_area * (1 + stellar_diameter_lod**2) * lobe,
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
        )


class _Speckle(AbstractSpeckleField):
    """A linear-read excess on the detector's own pixels, with a data edge."""

    grid: object = eqx.field(static=True)
    data: jax.Array
    epoch: Epoch = eqx.field(static=True, default=Epoch(2451545.0))
    epoch_d: float = eqx.field(static=True, converter=float, default=0.0)

    def spectral_breaks_nm(self):
        """The excess is achromatic."""
        return np.empty(0)

    def realize(self, *, wavelength_nm, elapsed_s=0.0):
        """The same cell integrals at every node and time."""
        image = Image(
            self.data,
            self.grid,
            (),
            Measure.integral(),
            "stellar_flux_fraction",
            "linear",
        )
        return SpeckleRealization(image, 0)


def _full_render(path):
    """Photon rates of the lobed star, a planet, a speckle excess and local zodi."""
    coro = _Lobed()
    x, y = coro.grid.coordinates()
    speckle = _Speckle(
        coro.grid,
        5e-9 * coro.grid.pixel_area * (1 + 0.5 * jnp.cos(0.7 * x) * jnp.cos(0.5 * y)),
    )
    path = with_instrument(path, coronagraph=coro, speckle=speckle)
    sky = PrecomputedZodi(jnp.array([500.0, 600.0]), jnp.full(2, 1e12))
    system = make_system(smooth_planet=True, contrast=1e-10)
    quadrature = Quadrature.build(
        (Band(549.5, 550.5),), system, path.select("imager"), speckle, order=1
    )
    scene = with_zodi(system, sky)
    exposure, sampling = exposure_for(scene, quadrature, observatory=path)
    return scene, path, exposure, sampling


def test_three_pixel_shift_moves_star_planet_speckle_and_zodi_together():
    """Fails if any component ignores the shift, or the support does not follow it.

    Truth: np.roll by three columns of the same render without the offset,
    inside the shifted support, for the lobed star leakage, the planet, the
    local zodi (a sloping sky transmission) and the speckle excess (a linear
    read with its own data edge); the sky-ramp and lobe are not symmetric, so a
    component read at the wrong place disagrees. The support (with an
    unsupported edge ring from the speckle's linear read) is the rolled support
    for the columns that remain and False in the three columns that enter, and
    the shifted image is zero outside it. The star leakage inside the support
    is the rolled leakage to round-off (64 operations at the
    peak), and the three columns that leave carry the only change of its sum.
    """
    scene, path, exposure, sampling = _full_render(make_path(n=N, step=STEP_LOD))
    base = cp.photon_rates(scene, path, exposure, sampling=sampling)
    pixel_mas = _pixel_mas(path)
    moved_path = _with_offset(path, jnp.array([3.0, 0.0]) * pixel_mas)
    moved = cp.photon_rates(scene, moved_path, exposure, sampling=sampling)

    support = np.asarray(base.supported)[0]
    shifted = np.asarray(moved.supported)[0]
    assert support[1:-1, 1:-1].all() and not support.all()
    np.testing.assert_array_equal(shifted[:, 3:], support[:, :-3])
    assert not shifted[:, :3].any()
    assert not shifted[:, 3:].all() and shifted.any()
    for name in ("star_leakage", "planet", "local_zodi"):
        before = np.asarray(getattr(base, name))[0, 0]
        after = np.asarray(getattr(moved, name))[0, 0]
        assert np.abs(before).max() > 0
        atol = roundoff(before.max(), n_ops=64, dtype=before.dtype)
        np.testing.assert_allclose(
            after[:, 3:], before[:, :-3], rtol=0, atol=atol, err_msg=name
        )
        np.testing.assert_array_equal(after[~shifted], 0.0, err_msg=name)
        assert np.abs(after - before).max() > 0.05 * before.max(), name
    star_before = np.asarray(base.star_leakage)[0, 0]
    star_after = np.asarray(moved.star_leakage)[0, 0]
    np.testing.assert_allclose(
        star_after.sum(),
        star_before[:, :-3].sum(),
        rtol=roundoff(1.0, n_ops=2 * N * N, dtype=star_after.dtype),
    )


class _ShiftableGaussian(IntegratedGaussianCoronagraph):
    """The two-lobe star and Gaussian planet, honoring a pixel shift exactly."""

    @staticmethod
    def _moved(grid, shift_pix):
        """Centre offsets (lod) of an image displaced by ``shift_pix`` pixels."""
        if shift_pix is None:
            return 0.0, 0.0
        (a, b), (c, d) = grid.basis
        return a * shift_pix[0] + b * shift_pix[1], c * shift_pix[0] + d * shift_pix[1]

    def stellar_map(
        self, wavelength_nm, stellar_diameter_lod, *, grid=None, shift_pix=None
    ):
        """Leakage lobes evaluated at the displaced pixel centres."""
        grid = self.grid if grid is None else grid
        sx, sy = self._moved(grid, shift_pix)
        width = stellar_diameter_lod / 2
        data = self._gaussian(grid, -0.6 + sx, 0.45 + sy, jnp.hypot(0.28, width))
        data += 0.6 * self._gaussian(grid, 0.8 + sx, -0.35 + sy, jnp.hypot(0.42, width))
        return Image(1e-8 * data, grid, (), Measure.integral(), "stellar_flux_fraction")

    def source_psfs(self, wavelength_nm, x_lod, y_lod, *, grid=None, shift_pix=None):
        """One off-axis Gaussian per source at the displaced pixel centres."""
        grid = self.grid if grid is None else grid
        sx, sy = self._moved(grid, shift_pix)
        result = super().source_psfs(wavelength_nm, x_lod + sx, y_lod + sy, grid=grid)
        return result

    def uniform_sky_map(self, wavelength_nm, *, grid, shift_pix=None):
        """Constant transmission: a shift moves nothing."""
        return super().uniform_sky_map(wavelength_nm, grid=grid)


@pytest.mark.parametrize(
    "band_averaged", [True, False], ids=["band_center", "per_node"]
)
def test_band_product_shift_lands_at_the_commanded_pixel_at_every_node(
    gaussian_observation, band_averaged
):
    """Fails if a node's star lobes or planet land off the commanded pixel offset.

    The band 520-560 nm is read at nodes whose wavelengths differ from the
    band centre (540 nm) at which a band-averaged product sizes its lambda/D
    pixels, and the star is a two-lobe, off-axis pattern. A fixed offset of
    (+3, -2) detector pixels (in mas) must move the pattern by exactly that
    many pixels at every node, with no wavelength ratio anywhere in
    coronagraphoto. Truth: np.roll of the same render without the offset at the
    same node, on the interior, 64 operations of round-off at the peak; the
    double evaluates its closed form at the displaced pixel centres, so a
    pixel shift scaled by a wavelength ratio would land a fraction of a pixel
    away and fail (the lobes are 0.3 lambda/D wide, about one pixel).
    """
    coro = _ShiftableGaussian(Band(480, 720), band_averaged, (543.0,))
    scene, observatory, exposure, sampling = gaussian_observation(
        band_averaged, coro=coro
    )
    base = cp.photon_rates(scene, observatory, exposure, sampling=sampling)
    (instrument,) = observatory.instruments
    pixel_mas = 1e3 * instrument.detector.pixel_scale_arcsec
    moved_observatory = with_registration(
        observatory, jnp.array([3.0, -2.0]) * pixel_mas
    )
    moved = cp.photon_rates(scene, moved_observatory, exposure, sampling=sampling)
    nodes = np.asarray(sampling.quadrature.nodes_nm[0])
    assert nodes.size > 1
    assert np.all(nodes != 540.0)
    inner = (slice(None), slice(0, -2), slice(3, None))
    for name in ("star_leakage", "planet"):
        before = np.asarray(getattr(base, name))[0]
        after = np.asarray(getattr(moved, name))[0]
        rolled = np.roll(before, (-2, 3), axis=(1, 2))
        atol = roundoff(before.max(), n_ops=64, dtype=before.dtype)
        np.testing.assert_allclose(
            after[inner], rolled[inner], rtol=0, atol=atol, err_msg=name
        )
        assert np.abs(after - before).max() > 0.1 * before.max(), name


def test_diffusion_broadens_the_integrated_planet_once(gaussian_observation):
    """Independent Gaussian widths add in quadrature before the pixel integral.

    At 540 nm the PSF width is 0.35 lambda/D. A diffusion sigma of 0.4 pixels
    broadens both axes. The second moment grows by 0.16 pixel squared per axis
    up to finite stamp loss, so compare the entire truncated Gaussian instead.
    A disk is refused with and without a registration, compiled too, because its
    scene render returns light already integrated over pixels. The displaced
    renders are summed, not stored: the program needs under a fifth of the memory
    that holding all of them takes (measured 0.02, and 1.0 when stored).
    """
    coro = _ShiftableGaussian(Band(480, 720), True)
    scene, obs, event, _ = gaussian_observation(coro=coro)
    detector = cu.IntegratingDetector(
        pixel_scale_arcsec=0.008,
        shape=(12, 12),
        response=cu.ChargeResponse(4.0),
        pixel_pitch_um=(10.0, 10.0),
    )
    obs = with_instrument(obs, detector=detector)
    sampling = cp.build_sampling(obs, event, scene=scene, order=1, field_lod=0.0)
    with pytest.raises(NotImplementedError, match="diffusion"):
        cp.aperture_response(obs.select("imager"), sampling.quadrature)
    actual = cp.expected(scene, obs, event, sampling=sampling).planet[0]
    grid = detector.grid.to_lod(540.0, coro.frame)
    east, north = scene.positions(jnp.zeros(1))[:, 0, 0]
    x, y = event.pointing.detector_offsets_arcsec(east, north, -1)
    scale = coro.frame.lod_to_arcsec(540.0)
    sigma = jnp.hypot(0.35, 0.4 * grid.step)
    expected = gaussian_pixels(detector, coro.frame, 540.0, x / scale, y / scale, sigma)
    # Ten Gaussian nodes per axis resolve pixel flux fractions to 1e-8.
    np.testing.assert_allclose(
        actual / actual.sum(), expected / expected.sum(), rtol=0, atol=1e-8
    )

    # Storing the displaced renders would need one image per component and node.
    arrays, static = eqx.partition(scene, eqx.is_array)

    def total(hardware, leaves):
        sky = eqx.combine(leaves, static)
        return cp.expected(sky, hardware, event, sampling=sampling).total()

    sharp = with_instrument(
        obs, detector=eqx.tree_at(lambda d: d.response, detector, None)
    )
    blurred_bytes, sharp_bytes = (
        jax.jit(partial(total, hardware))
        .lower(arrays)
        .compile()
        .memory_analysis()
        .temp_size_in_bytes
        for hardware in (obs, sharp)
    )
    extra = blurred_bytes - sharp_bytes
    stored = 100 * len(Rates.component_names()) * actual.nbytes
    assert extra < 0.2 * stored, extra / stored

    dusty = make_system(smooth_planet=True, disk=AYOExozodi(level_zodis=3.0))
    path = with_instrument(make_path(n=N, step=STEP_LOD, cube=True), detector=detector)
    for hardware in (path, with_registration(path, [4.0, 0.0])):
        event, sampling = exposure_for(
            dusty, Quadrature.monochromatic(550.0), observatory=hardware
        )
        for read in (cp.expected, eqx.filter_jit(cp.photon_rates)):
            with pytest.raises(NotImplementedError, match=r"diffusion.*disk"):
                read(dusty, hardware, event, sampling=sampling)
