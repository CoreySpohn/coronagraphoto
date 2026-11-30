"""Field point sources through the image renderer.

A field source is a planet without orbit: its image is one more source image
read by the same call, and its light lands in ``Rates.field_sources``. Scenes
carry one massless planet at a fixed separation, so the star's reflex is zero.
"""

import dataclasses

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    FlatContrast,
    GaussianCoronagraph,
    make_path,
    with_instrument,
)
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from optixstuff import ConstantThroughput, SourcePSFs
from optixstuff.spectral import Band
from orbix.observatory import GeocentricObserver, PrecomputedObserver
from orbix.testing import FixedObserver
from skyscapes.scene import FieldSources, FlatStar, Planet, Scene

import coronagraphoto as cp

STAR_FLUX = 1e6
CONTRAST = 1e-10
PLANET_FLUX = STAR_FLUX * CONTRAST
HOST_PARALLAX_MAS = 100.0
J2000 = Epoch(2451545.0)
GEO = GeocentricObserver()


def _scene(field=None, *, star_scale=1.0, host_pm=(0.0, 0.0)):
    """Host at 10 pc with one massless planet at 0.05 arcsec; field sources optional."""
    return Scene.from_classical(
        FlatStar(STAR_FLUX, flux_scale=star_scale),
        Planet(jnp.ones(1), FlatContrast(jnp.asarray(CONTRAST))),
        star_mass_Msun=1.0,
        planet_mass_Msun=0.0,
        dist_pc=10.0,
        a_AU=0.5,
        e=0.0,
        i_rad=0.0,
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        epoch=J2000,
        ra_deg=100.0,
        dec_deg=-20.0,
        pm_east_mas_per_yr=host_pm[0],
        pm_north_mas_per_yr=host_pm[1],
        field_sources=field,
    )


def _field(east, north, flux, *, capacity=None):
    n = len(east)
    return FieldSources.from_sources(
        east_arcsec=east,
        north_arcsec=north,
        parallax_mas=[HOST_PARALLAX_MAS] * n,
        spectra=[FlatStar(f) for f in flux],
        capacity=capacity,
    )


def _setup(roll_deg=0.0):
    path = make_path(n=40, observer=GEO)
    scene = _scene()
    exposure = cp.build_exposure(
        (Band(500.0, 600.0),),
        epoch=scene.epoch,
        instrument="imager",
        time_d=0.0,
        roll_deg=roll_deg,
    )
    sampling = cp.build_sampling(path, exposure, scene=scene)
    return path, exposure, sampling


def _planet_position():
    return np.asarray(_scene().positions(jnp.zeros(1))[:, 0, 0])


@vv.seam("skyscapes", "coronagraphoto")
@vv.case("field-sources", "code-verification", srq="planet and field path identity")
def test_a_field_source_renders_as_a_planet_at_the_same_offset():
    """Fails if the field path differs from the planet path in offset, roll or scale.

    Truth: the same scene renders a planet and a field source whose node flux
    (``star * contrast``) and offset (the planet's own, host motion and
    parallax difference zero) agree. The two images must match; both are
    products of one source-image read, so the tolerance is 32 rounding
    operations on the peak (the contraction, the scale products and the
    flux density product being rounded differently).
    """
    path, exposure, sampling = _setup(roll_deg=23.0)
    east, north = _planet_position()
    scene = _scene(_field([east], [north], [PLANET_FLUX]))
    rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
    peak = float(jnp.max(jnp.abs(rates.planet)))
    assert peak > 0
    np.testing.assert_allclose(
        np.asarray(rates.field_sources),
        np.asarray(rates.planet),
        rtol=0,
        atol=roundoff(peak, n_ops=32, dtype=rates.planet.dtype),
    )


@vv.seam("skyscapes", "coronagraphoto")
@vv.case("field-sources", "code-verification", srq="field source count rate")
def test_field_rate_is_flux_times_area_bandwidth_and_source_fraction():
    """Fails if the field rate misses a factor, or the host scale reaches it.

    Truth: a flat field source of f ph s^-1 m^-2 nm^-1 in a 100 nm band read by
    a band-averaged Gaussian product (flux fraction 0.3 summed over the
    detector, well inside it, so the Gaussian sums to 0.3 to 1e-17) through a
    40 m^2 aperture of 0.4 optical throughput: the node-weighted detector sum
    is f * 16 * 100 * 0.3 photons per second. The band-averaged product places
    the pixel grid at the band centre, so the detector is the native grid.
    Tolerance 64 rounding operations on the value. Doubling the field source's
    flux_scale doubles the rate to 2 rounding operations (with a 1e-30 peak
    floor, where Gaussian tails underflow differently); doubling the host's
    scale leaves it bitwise unchanged while the star leakage doubles.
    """
    band = Band(500.0, 600.0)
    path = make_path(n=40, observer=GEO)
    path = with_instrument(
        path,
        coronagraph=GaussianCoronagraph(40, 0.25, bandpass=band, band_averaged=True),
    )
    exposure = cp.build_exposure((band,), epoch=J2000, instrument="imager", time_d=0.0)
    flux = 3e-3
    field = _field([0.03], [0.01], [flux])
    scene = _scene(field)
    sampling = cp.build_sampling(path, exposure, scene=scene)
    rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
    weights = sampling.quadrature.weights_nm[..., None, None]
    total = float(jnp.sum(weights * rates.field_sources))
    truth = flux * 40.0 * 0.4 * 100.0 * 0.3
    assert total == pytest.approx(
        truth, rel=float(roundoff(1, n_ops=64, dtype=rates.field_sources.dtype))
    )
    doubled = eqx.tree_at(
        lambda s: s.field_sources.spectrum.flux_scale, scene, jnp.asarray([2.0])
    )
    twice = cp.photon_rates(doubled, path, exposure, sampling=sampling)
    peak = float(jnp.max(rates.field_sources))
    np.testing.assert_allclose(
        twice.field_sources,
        2 * rates.field_sources,
        rtol=roundoff(1, n_ops=2, dtype=rates.field_sources.dtype),
        atol=1e-30 * peak,
    )
    host = cp.photon_rates(
        _scene(field, star_scale=2.0), path, exposure, sampling=sampling
    )
    np.testing.assert_array_equal(host.field_sources, rates.field_sources)
    np.testing.assert_allclose(
        host.star_leakage,
        2 * rates.star_leakage,
        rtol=roundoff(1, n_ops=4, dtype=rates.star_leakage.dtype),
        atol=0,
    )


def test_unused_field_slots_leave_every_other_term_unchanged():
    """Fails if padded or absent field sources alter an existing component.

    Truth: the same scene with no field sources. A scene whose only field slot
    is invalid reads the same planet, star, zodi, disk and thermal images
    bitwise, and a zero field-source term.
    """
    path, exposure, sampling = _setup()
    bare = cp.photon_rates(_scene(), path, exposure, sampling=sampling)
    padded = _field([0.0], [0.0], [1.0])
    padded = eqx.tree_at(lambda f: f.valid, padded, jnp.zeros(1, bool))
    other = cp.photon_rates(_scene(padded), path, exposure, sampling=sampling)
    for name in ("planet", "star_leakage", "local_zodi", "exozodi", "thermal"):
        np.testing.assert_array_equal(getattr(other, name), getattr(bare, name))
    np.testing.assert_array_equal(bare.field_sources, 0.0)
    np.testing.assert_array_equal(other.field_sources, 0.0)


def test_field_values_do_not_retrace():
    """Fails if an offset, a flux or the valid mask is static to the renderer."""
    path, exposure, sampling = _setup()
    scene = _scene(_field([0.02, -0.01], [0.01, 0.03], [1e-3, 2e-3], capacity=4))
    calls = []

    @eqx.filter_jit
    def total(s):
        calls.append(1)
        return jnp.sum(
            cp.photon_rates(s, path, exposure, sampling=sampling).field_sources
        )

    first = total(scene)
    varied = eqx.tree_at(
        lambda s: (
            s.field_sources.east_arcsec,
            s.field_sources.spectrum.flux_scale,
            s.field_sources.valid,
        ),
        scene,
        (
            scene.field_sources.east_arcsec + 0.005,
            scene.field_sources.spectrum.flux_scale * 3.0,
            jnp.array([True, False, False, False]),
        ),
    )
    second = total(varied)
    assert len(calls) == 1
    assert float(first) > 0 and float(second) > 0 and float(first) != float(second)


@pytest.mark.float64_only(reason="central difference needs float64 round-off")
@vv.case("field-sources", "code-verification", srq="image gradient")
def test_image_gradient_in_field_offset_and_flux():
    """Fails if the offset or the flux of a field source has no live gradient.

    Truth: the gradient of a fixed weighted sum of the image. The image is
    linear in the flux, so d/dflux is the weighted sum divided by the scale
    (tolerance 4 rounding operations of the reduction). For the offset, a
    central difference with h = 1e-5 arcsec (h over the Gaussian width of 6.6
    mas is 1.5e-3, so the h^2/6 truncation is below 1e-6 of the slope) is
    matched to 1e-5 relative.
    """
    path, exposure, sampling = _setup()
    base = _scene(_field([0.03], [0.012], [2e-3]))
    ny, nx = path.instruments[0].detector.shape
    weights = jnp.sin(jnp.arange(ny * nx, dtype=float).reshape(ny, nx) / 37.0)

    def weighted(east, scale):
        varied = eqx.tree_at(
            lambda s: (
                s.field_sources.east_arcsec,
                s.field_sources.spectrum.flux_scale,
            ),
            base,
            (east, scale),
        )
        rates = cp.photon_rates(varied, path, exposure, sampling=sampling)
        return jnp.sum(weights * rates.field_sources)

    east, scale = jnp.asarray([0.03]), jnp.asarray([1.0])
    d_east, d_scale = jax.grad(weighted, argnums=(0, 1))(east, scale)
    value = weighted(east, scale)
    assert float(value) != 0.0
    np.testing.assert_allclose(
        d_scale[0], value, rtol=roundoff(1, n_ops=4, dtype=value.dtype), atol=0
    )
    h = 1e-5
    slope = (weighted(east + h, scale) - weighted(east - h, scale)) / (2 * h)
    assert abs(float(slope)) > 0
    np.testing.assert_allclose(d_east[0], slope, rtol=1e-5, atol=0)


def test_field_source_moves_with_the_exposure_time():
    """Fails if the renderer reads the field offsets at zero time, or the sign is lost.

    Truth: a host with proper motion (+500, 0) mas/yr and a source at rest with
    the host's parallax (so the parallax term is zero), starting 0.25 arcsec from
    the host along the east axis. After one Julian year (365.25 d) the source is
    0.5 arcsec further along minus east, by the definition of the unit, so the
    rendered centroid moves by 0.5 arcsec against the sign of its start offset.
    The centroid is the flux-weighted detector position of the field rate;
    tolerance 2e-3 arcsec, 0.2 detector pixel: the centroid estimate of a
    sampled Gaussian read through the wavelength-scaled tables (measured error
    0.09 pixel), far below the 0.5 arcsec that a time-blind or sign-flipped
    renderer would miss by.
    """
    path = make_path(n=64, step=0.5, observer=GEO)
    scale = float(path.instruments[0].detector.pixel_scale_arcsec)
    x = (jnp.arange(64) - 31.5) * scale
    scene = _scene(_field([0.25], [0.0], [1e-3]), host_pm=(500.0, 0.0))
    centroids = []
    for time_d in (0.0, 365.25):
        exposure = cp.build_exposure(
            (Band(500.0, 600.0),),
            epoch=J2000,
            instrument="imager",
            time_d=time_d,
        )
        sampling = cp.build_sampling(path, exposure, scene=scene)
        rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
        image = np.asarray(
            jnp.sum(
                sampling.quadrature.weights_nm[..., None, None] * rates.field_sources,
                axis=(0, 1),
            )
        )
        centroids.append(float(np.sum(image * np.asarray(x)[None, :]) / np.sum(image)))
    start, end = centroids
    assert abs(abs(start) - 0.25) < 2e-3
    np.testing.assert_allclose(end - start, -np.sign(start) * 0.5, rtol=0, atol=2e-3)


def _sky_centroid(image, path):
    """Flux-weighted (east, north) of a detector image [arcsec], roll zero.

    East is detector -x and north +y (the orientation of
    ``test_detector_orientation``), about the geometric centre of the grid.
    """
    detector = path.instruments[0].detector
    scale = float(detector.pixel_scale_arcsec)
    rows, cols = np.indices(image.shape)
    centre = (np.asarray(image.shape) - 1) / 2
    total = image.sum()
    x = (np.sum(cols * image) / total - centre[1]) * scale
    y = (np.sum(rows * image) / total - centre[0]) * scale
    return np.array([-x, y])


@vv.seam("orbix", "coronagraphoto")
@vv.case("field-sources", "code-verification", srq="observer seam")
def test_the_field_source_is_placed_as_seen_from_the_observatory():
    """Fails if the renderer places field sources from another observer, or needs none.

    Truth: a zero-parallax source behind the 10 pc host (parallax difference
    -100 mas), rendered through observatories that differ only in their
    observer, the geocentric one and one held 0.22 AU from the Earth, with
    the source seen near (0.02, 0.02) arcsec. The rendered centroid sits at
    ``scene.field_offsets(t, observatory.observer)`` to 5e-4 arcsec (0.1
    pixel; the centroid of a sampled Gaussian through the wavelength-scaled
    tables, measured 5e-5 arcsec), and moves between the two renders by the
    difference of those reads, 16 mas (3.5 pixels), to 2e-4 arcsec: the
    centroid bias is common to the two renders (measured 3e-5 arcsec). An
    observatory with no observer refuses a scene with field sources, naming
    the remedy, and renders a planet-only scene; the remedy applied (the
    geocentric observer set by ``dataclasses.replace``) gives the geocentric
    render exactly (same inputs, same program).
    """
    time_d = 100.0
    exposure = cp.build_exposure(
        (Band(500.0, 600.0),), epoch=J2000, instrument="imager", time_d=time_d
    )
    times = jnp.atleast_1d(time_d)

    def source_at(east, north):
        return _scene(
            FieldSources.from_sources(
                east_arcsec=[east],
                north_arcsec=[north],
                parallax_mas=[0.0],
                spectra=[FlatStar(1e-3)],
            )
        )

    # Store the offset that the Earth sees at (0.02, 0.02) arcsec, so both
    # renders stay well inside the 0.19 arcsec field after the ~0.1 arcsec
    # parallax of the host.
    shift = np.asarray(source_at(0.0, 0.0).field_offsets(times, GEO))[:, 0, 0]
    scene = source_at(*(np.array([0.02, 0.02]) - shift))
    earth = GEO.position_AU(J2000, times)[0]
    displaced = FixedObserver(earth + jnp.array([0.05, 0.2, 0.08]))
    seen, predicted, field_light = [], [], []
    for observer in (GEO, displaced):
        path = make_path(n=40, observer=observer)
        sampling = cp.build_sampling(path, exposure, scene=scene)
        rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
        field_light.append(rates.field_sources)
        weights = sampling.quadrature.weights_nm[..., None, None]
        image = np.asarray(jnp.sum(weights * rates.field_sources, axis=(0, 1)))
        seen.append(_sky_centroid(image, path))
        predicted.append(np.asarray(scene.field_offsets(times, observer))[:, 0, 0])
    for got, want in zip(seen, predicted, strict=True):
        np.testing.assert_allclose(got, want, rtol=0, atol=5e-4)
    moved = predicted[1] - predicted[0]
    assert np.hypot(*moved) > 0.01
    np.testing.assert_allclose(seen[1] - seen[0], moved, rtol=0, atol=2e-4)
    unstated = make_path(n=40)
    with pytest.raises(ValueError, match=r"dataclasses\.replace\(observatory, "):
        cp.photon_rates(scene, unstated, exposure, sampling=sampling)
    remedied = dataclasses.replace(unstated, observer=GEO)
    rates = cp.photon_rates(
        scene,
        remedied,
        exposure,
        sampling=cp.build_sampling(remedied, exposure, scene=scene),
    )
    np.testing.assert_array_equal(rates.field_sources, field_light[0])
    planet_only = _scene()
    rates = cp.photon_rates(
        planet_only,
        unstated,
        exposure,
        sampling=cp.build_sampling(unstated, exposure, scene=planet_only),
    )
    assert float(jnp.max(rates.planet)) > 0


def test_an_event_outside_the_observer_table_is_refused():
    """Fails if an event the observer's table misses renders NaN field light.

    Truth: an observer tabulated on days 100 to 500 from the scene epoch has no
    position at day 0, so the rates, the expected image and the support of a
    field scene at day 0 are refused before any render, naming the table's span.
    A refusal, no tolerance.
    """
    nodes = jnp.arange(100.0, 501.0, 5.0)
    table = PrecomputedObserver(nodes, GEO.position_AU(J2000, nodes), epoch=J2000)
    path = make_path(n=40, observer=table)
    scene = _scene(_field([0.02], [0.02], [1e-3]))
    exposure = cp.build_exposure(
        (Band(500.0, 600.0),), epoch=J2000, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(path, exposure, scene=scene)
    for read in (cp.photon_rates, cp.expected, cp.field_source_support):
        with pytest.raises(ValueError, match="covers days 100 to 500"):
            read(scene, path, exposure, sampling=sampling)


def test_a_traced_observer_table_renders_a_concrete_event():
    """Fails if a traced observer table reaches the host coverage check.

    Truth: under ``eqx.filter_jit`` with the observatory as the argument and the
    exposure closed over, the observer's table is traced while the event time
    stays concrete. The table cannot be read on the host, so the coverage check
    is skipped (as for a traced time) and the render matches the eager one, to
    32 rounding operations on the field peak (the compiled and eager reductions
    are ordered differently).
    """
    nodes = jnp.arange(-100.0, 101.0, 5.0)
    table = PrecomputedObserver(nodes, GEO.position_AU(J2000, nodes), epoch=J2000)
    path = make_path(n=40, observer=table)
    scene = _scene(_field([0.02], [0.02], [1e-3]))
    exposure = cp.build_exposure(
        (Band(500.0, 600.0),), epoch=J2000, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(path, exposure, scene=scene)

    def field(observatory):
        return cp.photon_rates(
            scene, observatory, exposure, sampling=sampling
        ).field_sources

    eager = field(path)
    peak = float(jnp.max(jnp.abs(eager)))
    assert peak > 0
    np.testing.assert_allclose(
        np.asarray(eqx.filter_jit(field)(path)),
        np.asarray(eager),
        rtol=0,
        atol=roundoff(peak, n_ops=32, dtype=eager.dtype),
    )


def test_a_hardware_image_offset_moves_a_field_source_with_the_planet():
    """Fails if field sources miss the shift the planets receive.

    Truth: with a hardware offset of (+3, -2) detector pixels the field source
    still equals the planet it duplicates (same source-image read, 32 rounding
    operations on the peak), and the shifted planet is np.roll of the unshifted
    one by those pixels away from the wrapped rows and columns, to 64 rounding
    operations on the peak.
    """
    path, exposure, sampling = _setup()
    east, north = _planet_position()
    scene = _scene(_field([east], [north], [PLANET_FLUX]))
    base = cp.photon_rates(scene, path, exposure, sampling=sampling)
    pixel_mas = 1e3 * path.instruments[0].detector.pixel_scale_arcsec
    moved_path = with_instrument(
        path,
        attenuating_elements=(
            ConstantThroughput(
                0.4, image_offset_mas=jnp.array([3.0, -2.0]) * pixel_mas
            ),
        ),
    )
    moved = cp.photon_rates(scene, moved_path, exposure, sampling=sampling)
    peak = float(jnp.max(jnp.abs(moved.planet)))
    assert peak > 0
    np.testing.assert_allclose(
        np.asarray(moved.field_sources),
        np.asarray(moved.planet),
        rtol=0,
        atol=roundoff(peak, n_ops=32, dtype=moved.planet.dtype),
    )
    before = np.asarray(base.field_sources)[0, 0]
    after = np.asarray(moved.field_sources)[0, 0]
    rolled = np.roll(before, (-2, 3), axis=(0, 1))
    inner = (slice(0, -2), slice(3, None))
    np.testing.assert_allclose(
        after[inner],
        rolled[inner],
        rtol=0,
        atol=roundoff(before.max(), n_ops=64, dtype=before.dtype),
    )
    assert np.abs(after - before).max() > 0.1 * before.max()


class _BoundedGaussian(GaussianCoronagraph):
    """Gaussian PSFs whose source domain is the native square grid."""

    def _native_source_psfs(self, x_lod, y_lod):
        psfs = super()._native_source_psfs(x_lod, y_lod)
        half = self.grid.shape[0] * self.grid.step / 2
        return SourcePSFs(
            psfs.image, (jnp.abs(x_lod) <= half) & (jnp.abs(y_lod) <= half)
        )


@vv.case("field-sources", "code-verification")
def test_field_source_support_reports_slots_outside_the_source_domain():
    """Fails if a field source outside the source domain is not reported.

    Truth: the bounded Gaussian tables admit sources within +-5 lambda/D (40
    cells of 0.25), about +-0.095 arcsec at 550 nm for the 6 m pupil. A slot
    on the planet's offset reads the planet's own flag (True), a slot 0.5
    arcsec out reads False and renders no light, and a padded slot reads
    False. A scene without field
    sources gives F = 0. Boolean flags and an exact zero; no tolerance.
    """
    path, exposure, sampling = _setup(roll_deg=23.0)
    path = with_instrument(path, coronagraph=_BoundedGaussian(40, 0.25))
    east, north = _planet_position()
    field = _field([east, 0.5], [north, 0.0], [PLANET_FLUX] * 2, capacity=3)
    scene = _scene(field)
    support = cp.field_source_support(scene, path, exposure, sampling=sampling)
    planet = cp.planet_source_support(scene, path, exposure, sampling=sampling)
    assert support.shape == (1, 3, 1) and support.dtype == bool
    np.testing.assert_array_equal(support[:, 0], planet[:, 0])
    np.testing.assert_array_equal(support[0, :, 0], [True, False, False])
    outside = _scene(_field([0.5], [0.0], [PLANET_FLUX]))
    rates = cp.photon_rates(outside, path, exposure, sampling=sampling)
    np.testing.assert_array_equal(rates.field_sources, 0.0)
    bare = cp.field_source_support(_scene(), path, exposure, sampling=sampling)
    assert bare.shape == (1, 0, 1)


def test_aperture_route_refuses_lit_field_sources_and_reads_padded_ones():
    """Fails if the aperture record or its scene read drops field light silently.

    Truth: the record and ``scene_aperture_rates`` do not model field light, so
    a lit field source is refused by both, naming the component. A field whose
    only slot is padded carries no light: its record equals the record of the
    scene without field sources, bitwise, and the scene read runs. No
    tolerance.
    """
    path, exposure, sampling = _setup()
    response = cp.aperture_response(
        path.select("imager"),
        sampling.quadrature,
        n_separations=3,
        n_angles=2,
        max_separation_arcsec=0.06,
    )
    lit = _scene(_field([0.03], [0.01], [PLANET_FLUX]))
    with pytest.raises(NotImplementedError, match=r"aperture_record.*field_sources"):
        cp.aperture_record(lit, path, exposure, response, sampling=sampling)
    bare = cp.aperture_record(_scene(), path, exposure, response, sampling=sampling)
    with pytest.raises(NotImplementedError, match=r"scene_aperture_rates.*field_sour"):
        cp.scene_aperture_rates(bare, lit, jnp.zeros(1))
    padded = _field([0.03], [0.01], [PLANET_FLUX])
    padded = _scene(eqx.tree_at(lambda f: f.valid, padded, jnp.zeros(1, bool)))
    record = cp.aperture_record(padded, path, exposure, response, sampling=sampling)
    for name in ("planet_response", "star_leakage", "uniform_sky", "exozodi"):
        np.testing.assert_array_equal(getattr(record, name), getattr(bare, name))
    cp.scene_aperture_rates(record, padded, jnp.zeros(1))


def test_a_traced_field_mask_counts_as_lit_on_the_aperture_route():
    """Fails if a field mask traced under jit is read as padded, or concretized.

    Truth: under ``jax.jit`` the slot mask is a tracer, so the aperture record cannot
    know the slot is padded and must refuse it as lit (NotImplementedError naming
    the component), not raise a concretization error. No tolerance.
    """
    path, exposure, sampling = _setup()
    response = cp.aperture_response(
        path.select("imager"),
        sampling.quadrature,
        n_separations=3,
        n_angles=2,
        max_separation_arcsec=0.06,
    )
    scene = _scene(_field([0.03], [0.01], [PLANET_FLUX]))

    @jax.jit
    def build(valid):
        traced = eqx.tree_at(lambda s: s.field_sources.valid, scene, valid)
        return cp.aperture_record(
            traced, path, exposure, response, sampling=sampling
        ).star_leakage

    with pytest.raises(NotImplementedError, match="field_sources"):
        build(jnp.zeros(1, bool))
