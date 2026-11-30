"""Resolved field galaxies through the image renderer.

A galaxy takes the disk's path (a profile sampled on cells finer than the scene
cells, summed to scene cells, sent through the scene operator) and lands in
``Rates.field_sources`` beside point sources. Scenes carry one massless planet
at a fixed separation, so the star's reflex is zero. The detector is the
native grid of the Gaussian scene operator (0.25 lambda/D steps).
"""

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import FlatContrast, make_path, with_instrument
from hwoutils.epoch import Epoch
from hwoutils.numerics import roundoff
from optixstuff import ConstantThroughput
from optixstuff.spectral import Band
from orbix.observatory import GeocentricObserver
from orbix.testing import FixedObserver
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar, Planet, Scene

import coronagraphoto as cp

STAR_FLUX = 1e6
HOST_PARALLAX_MAS = 100.0
J2000 = Epoch(2451545.0)
GEO = GeocentricObserver()
BAND = Band(500.0, 600.0)
# lambda/D at 550 nm over the 6 m circumscribed pupil, arcsec, and the 0.25
# lambda/D detector step of ``make_path``.
PIXEL = 0.25 * 550e-9 / 6.0 * 206264.80624709636


def _scene(galaxies=None, *, field=None, star_scale=1.0, pm=(0.0, 0.0)):
    return Scene.from_classical(
        FlatStar(STAR_FLUX, flux_scale=star_scale),
        Planet(jnp.ones(1), FlatContrast(jnp.asarray(1e-10))),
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
        pm_east_mas_per_yr=pm[0],
        pm_north_mas_per_yr=pm[1],
        field_sources=field,
        field_galaxies=galaxies,
    )


def _galaxies(east, north, flux, *, radius, n=1.0, q=1.0, pa=0.0, capacity=None):
    count = len(east)
    return FieldGalaxies.from_galaxies(
        east_arcsec=east,
        north_arcsec=north,
        half_light_radius_arcsec=radius,
        sersic_index=n,
        axis_ratio=q,
        position_angle_deg=pa,
        parallax_mas=[HOST_PARALLAX_MAS] * count,
        spectra=[FlatStar(f) for f in flux],
        capacity=capacity,
    )


def _points(east, north, flux):
    return FieldSources.from_sources(
        east_arcsec=east,
        north_arcsec=north,
        parallax_mas=[HOST_PARALLAX_MAS] * len(east),
        spectra=[FlatStar(f) for f in flux],
    )


def _setup(roll_deg=0.0, time_d=0.0):
    path = make_path(n=40, cube=True, observer=GEO)
    exposure = cp.build_exposure(
        (BAND,),
        epoch=J2000,
        instrument="imager",
        time_d=time_d,
        roll_deg=roll_deg,
    )
    sampling = cp.build_sampling(path, exposure, scene=_scene())
    return path, exposure, sampling


def _field_image(scene, path, exposure, sampling):
    rates = cp.photon_rates(scene, path, exposure, sampling=sampling)
    weights = sampling.quadrature.weights_nm[..., None, None]
    return np.asarray(jnp.sum(weights * rates.field_sources, axis=(0, 1))), rates


def _moments(image):
    """Centroid and variance along (rows, columns) of a nonnegative image."""
    total = image.sum()
    rows, cols = np.indices(image.shape)
    centre = np.array([(rows * image).sum(), (cols * image).sum()]) / total
    var = np.array(
        [
            (((rows - centre[0]) ** 2) * image).sum(),
            (((cols - centre[1]) ** 2) * image).sum(),
        ]
    )
    return centre, var / total


def _cross_moment(image):
    """Covariance of the row and column coordinates of a nonnegative image."""
    rows, cols = np.indices(image.shape)
    total = image.sum()
    r0, c0 = (rows * image).sum() / total, (cols * image).sum() / total
    return float(((rows - r0) * (cols - c0) * image).sum() / total)


def _north_axis(path, exposure, sampling):
    """Detector axis (0 rows, 1 columns) and sign that north displaces along."""
    point = _scene(field=_points([0.0], [0.04], [1e-3]))
    centre, _ = _moments(_field_image(point, path, exposure, sampling)[0])
    offset = centre - (np.asarray(path.instruments[0].detector.shape) - 1) / 2
    return int(np.argmax(np.abs(offset)))


@vv.seam("skyscapes", "coronagraphoto")
@vv.case("field-galaxies", "code-verification", srq="galaxy flux and field-source slot")
def test_galaxy_rate_is_flux_times_area_bandwidth_and_source_fraction():
    """Fails if the galaxy rate misses a factor or lands outside field_sources.

    Truth: a round exponential galaxy (R_e = 0.015 arcsec, 3.2 detector pixels)
    of flat flux f at the field centre, read through the 0.3-fraction Gaussian
    operator and a 40 m^2, 0.4 throughput aperture, adds f * 16 * 0.3 photons
    per second per nm summed over the detector, times the enclosed fraction
    inside the field: the analytic fraction inside 0.095 arcsec, the distance
    to the field edge (6.3 R_e), is 1 - 1.2e-4. The profile is point-sampled at
    the centres of cells a quarter of the detector pixel wide, which
    undersamples the exponential cusp; the measured total is 0.09 percent
    below the truth, and 0.04 percent at the monochromatic centre. Tolerance
    3e-3 (a missing factor of n, q, R_e^2 or Gamma(2n) is a factor of order
    one). A point source reads 0.9 percent above the truth over this band in
    this fixture (its chromatic pixel sampling), so it is not the reference.
    The exozodi term stays zero,
    doubling the flux scale doubles the rate to 2 rounding operations, and the
    host's scale leaves it bitwise unchanged.
    """
    path, exposure, sampling = _setup()
    flux = 3e-3
    scene = _scene(_galaxies([0.0], [0.0], [flux], radius=0.015))
    image, rates = _field_image(scene, path, exposure, sampling)
    bandwidth = float(jnp.sum(sampling.quadrature.weights_nm))
    truth = flux * 40.0 * 0.4 * 0.3 * bandwidth
    assert image.sum() == pytest.approx(truth, rel=3e-3)
    np.testing.assert_array_equal(rates.exozodi, 0.0)
    doubled = eqx.tree_at(
        lambda s: s.field_galaxies.spectrum.flux_scale, scene, jnp.asarray([2.0])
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
        _scene(scene.field_galaxies, star_scale=2.0), path, exposure, sampling=sampling
    )
    np.testing.assert_array_equal(host.field_sources, rates.field_sources)
    np.testing.assert_allclose(
        host.star_leakage,
        2 * rates.star_leakage,
        rtol=roundoff(1, n_ops=4, dtype=rates.star_leakage.dtype),
        atol=0,
    )


@vv.seam("skyscapes", "coronagraphoto")
@vv.case("field-galaxies", "code-verification", srq="orientation on the detector")
def test_position_angle_zero_is_elongated_along_the_north_detector_axis():
    """Fails if the galaxy orientation differs from the point-source sky frame.

    Truth: the axis along which a point source displaced north moves its
    centroid is the detector's north axis at that roll. A galaxy of position
    angle 0 and axis ratio 0.35 centred on the host axis has its larger image
    variance along that axis; position angle 90 along the other; a roll of
    90 degrees swaps them; and the covariance of position angle +45 has the
    sign of a point source's displacement toward (+east, +north), and
    position angle -45 the opposite. The variances differ by a factor of at least 1.5
    for the elongated axis against the compact one (axis ratio 0.35 with
    R_e = 0.03 arcsec and a Gaussian beam of 0.007 arcsec; the factor is about
    4 before beam blur and the bound is far from it).
    """
    shape = dict(radius=0.03, q=0.35, n=1.0)
    north_axes = []
    for roll in (0.0, 90.0):
        path, exposure, sampling = _setup(roll_deg=roll)
        north = _north_axis(path, exposure, sampling)
        north_axes.append(north)
        for pa, along in ((0.0, north), (90.0, 1 - north)):
            scene = _scene(_galaxies([0.0], [0.0], [1e-3], pa=pa, **shape))
            _, var = _moments(_field_image(scene, path, exposure, sampling)[0])
            assert var[along] > 1.5 * var[1 - along], (roll, pa, var)
    assert north_axes[0] != north_axes[1]
    # The sign of the angle: a galaxy at position angle +45 degrees is elongated
    # toward the point (east, north) = (+1, +1), so the sign of its image's
    # row-column covariance is that of the displacement of a point source there
    # (mirrored, at position angle -45, it is the opposite sign).
    path, exposure, sampling = _setup()
    point = _scene(field=_points([0.03], [0.03], [1e-3]))
    centre, _ = _moments(_field_image(point, path, exposure, sampling)[0])
    middle = (np.asarray(path.instruments[0].detector.shape) - 1) / 2
    expected = np.sign(np.prod(centre - middle))
    assert expected != 0
    for pa, sign in ((45.0, 1), (-45.0, -1)):
        scene = _scene(_galaxies([0.0], [0.0], [1e-3], pa=pa, **shape))
        cov = _cross_moment(_field_image(scene, path, exposure, sampling)[0])
        assert np.sign(cov) == sign * expected, (pa, cov)


def test_centre_moves_like_a_point_source_across_two_epochs():
    """Fails if a galaxy centre uses different motion than a field point source.

    Truth: host proper motion (+30, -15) mas/yr moves a source at rest (host
    parallax matched) by (-0.030, +0.015) arcsec per year. The centroid
    displacement of a round galaxy (R_e = 0.015 arcsec) between two epochs one
    year apart equals that of a point source with the same leaves, to 0.06
    detector pixel (the undersampled cusp of a profile point-sampled on cells
    a quarter pixel wide shifts the centroid by up to 0.05 pixel with the
    sub-cell phase; the shift itself is 7.1 pixels), and the point source's
    displacement equals the motion in pixels to 1 percent.
    """
    pm = (30.0, -15.0)
    shifts = []
    for kind in ("galaxy", "point"):
        centres = []
        for time_d in (0.0, 365.25):
            path, exposure, sampling = _setup(time_d=time_d)
            if kind == "galaxy":
                scene = _scene(_galaxies([0.015], [0.0], [1e-3], radius=0.015), pm=pm)
            else:
                scene = _scene(field=_points([0.015], [0.0], [1e-3]), pm=pm)
            centre, _ = _moments(_field_image(scene, path, exposure, sampling)[0])
            centres.append(centre)
        shifts.append(centres[1] - centres[0])
    np.testing.assert_allclose(shifts[0], shifts[1], rtol=0, atol=0.06)
    assert np.hypot(*shifts[1]) == pytest.approx(
        np.hypot(0.030, 0.015) / PIXEL, rel=1e-2
    )


def test_galaxy_centres_are_seen_from_the_observatory_observer():
    """Fails if the galaxy route places its centres from another observer.

    Truth: a round zero-parallax galaxy (R_e = 0.015 arcsec) behind the 10 pc
    host, rendered through observatories that differ only in their observer,
    the geocentric one and one held 0.22 AU from the Earth. Its centroid moves
    by ``scene.field_galaxy_offsets`` seen from each, a 16 mas (3.4 pixel)
    displacement, to 0.12 pixel: twice the sub-cell phase error of the
    undersampled cusp (see the two-epoch test); measured 0.014 pixel.
    """
    time_d = 100.0
    exposure = cp.build_exposure(
        (BAND,), epoch=J2000, instrument="imager", time_d=time_d
    )
    times = jnp.atleast_1d(time_d)

    def galaxy_at(east, north):
        return _scene(
            FieldGalaxies.from_galaxies(
                east_arcsec=[east],
                north_arcsec=[north],
                half_light_radius_arcsec=0.015,
                parallax_mas=[0.0],
                spectra=[FlatStar(1e-3)],
            )
        )

    # Seen by the Earth at (0.015, 0) arcsec, inside the field after the host's
    # ~0.1 arcsec parallax.
    shift = np.asarray(galaxy_at(0.0, 0.0).field_galaxy_offsets(times, GEO))
    scene = galaxy_at(*(np.array([0.015, 0.0]) - shift[:, 0, 0]))
    earth = GEO.position_AU(J2000, times)[0]
    displaced = FixedObserver(earth + jnp.array([0.05, 0.2, 0.08]))
    centres, predicted = [], []
    for observer in (GEO, displaced):
        path = make_path(n=40, cube=True, observer=observer)
        sampling = cp.build_sampling(path, exposure, scene=scene)
        centre, _ = _moments(_field_image(scene, path, exposure, sampling)[0])
        centres.append(centre)
        predicted.append(
            np.asarray(scene.field_galaxy_offsets(times, observer))[:, 0, 0]
        )
    east, north = predicted[1] - predicted[0]
    # Rows run north and columns west at roll zero.
    moved = np.array([north, -east]) / PIXEL
    assert np.hypot(*moved) > 3.0
    np.testing.assert_allclose(centres[1] - centres[0], moved, rtol=0, atol=0.12)


def test_absent_or_padded_galaxies_leave_every_other_term_unchanged():
    """Fails if padded or absent galaxies alter an existing component.

    Truth: the same scene without galaxies. A scene whose only galaxy slot is
    invalid reads the same planet, star, zodi, disk, thermal and point-source
    images bitwise, and a scene with real galaxies leaves all of those but
    the field term bitwise unchanged; a scene with both point sources and
    galaxies has a field term equal to their sum to 8 rounding operations.
    """
    path, exposure, sampling = _setup()
    points = _points([0.03], [0.02], [2e-3])
    bare = cp.photon_rates(_scene(field=points), path, exposure, sampling=sampling)
    galaxy = _galaxies([-0.03], [0.0], [1e-3], radius=0.01)
    padded = eqx.tree_at(lambda g: g.valid, galaxy, jnp.zeros(1, bool))
    others = ("planet", "star_leakage", "local_zodi", "exozodi", "thermal")
    for variant in (padded, galaxy):
        rates = cp.photon_rates(
            _scene(variant, field=points), path, exposure, sampling=sampling
        )
        for name in others:
            np.testing.assert_array_equal(getattr(rates, name), getattr(bare, name))
    only_padded = cp.photon_rates(
        _scene(padded, field=points), path, exposure, sampling=sampling
    )
    np.testing.assert_array_equal(only_padded.field_sources, bare.field_sources)
    alone = cp.photon_rates(_scene(galaxy), path, exposure, sampling=sampling)
    both = cp.photon_rates(
        _scene(galaxy, field=points), path, exposure, sampling=sampling
    )
    peak = float(jnp.max(both.field_sources))
    np.testing.assert_allclose(
        both.field_sources,
        bare.field_sources + alone.field_sources,
        rtol=0,
        atol=roundoff(peak, n_ops=8, dtype=both.field_sources.dtype),
    )
    assert float(jnp.max(alone.field_sources)) > 0


def test_galaxy_values_do_not_retrace():
    """Fails if a galaxy radius, index, shape, angle, centre or flux is static."""
    path, exposure, sampling = _setup()
    scene = _scene(
        _galaxies(
            [0.02, -0.01],
            [0.01, 0.03],
            [1e-3, 2e-3],
            radius=0.01,
            q=0.7,
            capacity=4,
        )
    )
    calls = []

    @eqx.filter_jit
    def total(s):
        calls.append(1)
        return jnp.sum(
            cp.photon_rates(s, path, exposure, sampling=sampling).field_sources
        )

    first = total(scene)
    g = scene.field_galaxies
    varied = eqx.tree_at(
        lambda s: (
            s.field_galaxies.half_light_radius_arcsec,
            s.field_galaxies.sersic_index,
            s.field_galaxies.axis_ratio,
            s.field_galaxies.position_angle_deg,
            s.field_galaxies.east_arcsec,
            s.field_galaxies.spectrum.flux_scale,
            s.field_galaxies.valid,
        ),
        scene,
        (
            g.half_light_radius_arcsec * 1.5,
            g.sersic_index + 1.0,
            g.axis_ratio * 0.7,
            g.position_angle_deg + 30.0,
            g.east_arcsec + 0.005,
            g.spectrum.flux_scale * 3.0,
            jnp.array([True, False, False, False]),
        ),
    )
    second = total(varied)
    assert len(calls) == 1
    assert float(first) > 0 and float(second) > 0 and float(first) != float(second)


def test_galaxies_need_a_scene_operator_and_the_aperture_reader_refuses_them():
    """Fails if a galaxy is silently dropped by a path that cannot render it.

    Truth: an imaging-only coronagraph has no scene render, so the image path
    raises TypeError; the aperture record and its scene read do not model
    galaxy light, so both raise NotImplementedError naming the galaxies.
    """
    path = make_path(n=40, cube=False, observer=GEO)
    exposure = cp.build_exposure((BAND,), epoch=J2000, instrument="imager", time_d=0.0)
    scene = _scene(_galaxies([0.0], [0.0], [1e-3], radius=0.01))
    sampling = cp.build_sampling(path, exposure, scene=scene)
    with pytest.raises(TypeError, match="AbstractSceneCoronagraph"):
        cp.photon_rates(scene, path, exposure, sampling=sampling)
    response = cp.aperture_response(
        path.select("imager"),
        sampling.quadrature,
        n_separations=3,
        n_angles=2,
        max_separation_arcsec=0.06,
    )
    with pytest.raises(NotImplementedError, match=r"aperture_record.*field_galaxies"):
        cp.aperture_record(scene, path, exposure, response, sampling=sampling)
    record = cp.aperture_record(_scene(), path, exposure, response, sampling=sampling)
    with pytest.raises(NotImplementedError, match="field_galaxies"):
        cp.scene_aperture_rates(record, scene, jnp.zeros(1))


def test_galaxies_with_a_hardware_image_offset_are_refused():
    """Fails if a galaxy is rendered unshifted beside shifted point sources.

    The scene render takes no image shift yet, as for the disk, so a hardware
    offset with resolved galaxies raises NotImplementedError naming the
    galaxies; the same scene without the offset renders.
    """
    path, exposure, sampling = _setup()
    scene = _scene(_galaxies([0.0], [0.0], [1e-3], radius=0.01))
    cp.photon_rates(scene, path, exposure, sampling=sampling)
    moved = with_instrument(
        path,
        attenuating_elements=(
            ConstantThroughput(0.4, image_offset_mas=jnp.array([1.0, 0.0])),
        ),
    )
    with pytest.raises(NotImplementedError, match=r"field galaxies.*image offset"):
        cp.photon_rates(scene, moved, exposure, sampling=sampling)


@pytest.mark.float64_only(reason="central difference needs float64 round-off")
@vv.case("field-galaxies", "code-verification", srq="image gradient")
def test_image_gradient_in_effective_radius_and_flux():
    """Fails if the radius or the flux of a galaxy has no live image gradient.

    Truth: the gradient of a fixed weighted sum of the image. The image is
    linear in the flux, so d/dflux is the weighted sum over the scale
    (16 rounding operations of the reduction). For the radius, a central
    difference with h = 1e-6 arcsec (relative step 1e-4 of R_e = 0.01; the
    image is smooth in R_e, so the h^2 truncation is below 1e-7 relative)
    matched to 1e-4 relative, the bound of that difference's own round-off.
    """
    path, exposure, sampling = _setup()
    base = _scene(_galaxies([0.01], [0.02], [2e-3], radius=0.01, n=2.0, q=0.7))
    ny, nx = path.instruments[0].detector.shape
    weights = jnp.sin(jnp.arange(ny * nx, dtype=float).reshape(ny, nx) / 37.0)

    def weighted(radius, scale):
        varied = eqx.tree_at(
            lambda s: (
                s.field_galaxies.half_light_radius_arcsec,
                s.field_galaxies.spectrum.flux_scale,
            ),
            base,
            (radius, scale),
        )
        rates = cp.photon_rates(varied, path, exposure, sampling=sampling)
        return jnp.sum(weights * rates.field_sources)

    radius, scale = jnp.asarray([0.01]), jnp.asarray([1.0])
    d_radius, d_scale = jax.grad(weighted, argnums=(0, 1))(radius, scale)
    value = weighted(radius, scale)
    assert float(value) != 0.0
    np.testing.assert_allclose(
        d_scale[0], value, rtol=roundoff(1, n_ops=16, dtype=value.dtype), atol=0
    )
    h = 1e-6
    slope = (weighted(radius + h, scale) - weighted(radius - h, scale)) / (2 * h)
    assert abs(float(slope)) > 0
    np.testing.assert_allclose(d_radius[0], slope, rtol=1e-4, atol=0)


@pytest.mark.medium(reason="two renders, one at 16 times the shipped refinement")
@pytest.mark.parametrize(("n", "radius"), [(1.0, 0.0047), (4.0, 0.0094)])
def test_the_profile_refinement_resolves_the_core(monkeypatch, n, radius):
    """Fails if the galaxy path samples its profile on too coarse a grid.

    Truth: the same galaxy rendered with the profile sampled 16 times finer
    per source cell side. The maximum difference of the field image, over the
    reference peak, is 0.21 percent (n = 1, R_e = one source cell) and 0.11
    percent (n = 4, R_e = two cells) at the shipped refinement of 4; at
    refinement 2 it is 0.67 and 4.0 percent and at refinement 1 it is 3.9 and
    2.2 percent. The tolerance is 0.5 percent, so a refinement below 4 fails.
    The total flux is conserved at every refinement and is not what this pins.
    """
    import coronagraphoto.simulation as simulation

    path, exposure, sampling = _setup()
    scene = _scene(
        _galaxies([0.013], [0.007], [1e-3], radius=radius, n=n, q=0.6, pa=30.0)
    )
    jax.clear_caches()
    shipped = _field_image(scene, path, exposure, sampling)[0]
    monkeypatch.setattr(simulation, "_DISK_SUBSAMPLE", 16)
    jax.clear_caches()
    reference = _field_image(scene, path, exposure, sampling)[0]
    monkeypatch.undo()
    jax.clear_caches()
    assert np.max(np.abs(shipped - reference)) / np.max(reference) < 5e-3
