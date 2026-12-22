"""Instruments that share one telescope surface through relay coronagraphs.

The toy observatory has two filters behind one telescope. Each filter holds a
relay (a Lyot stop) calibrated on its own band; the telescope holds the one
pupil and the one wavefront surface (four Zernike coefficients).
"""

import functools
import importlib

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import make_system, with_zodi
from hwoutils.numerics import eps
from hwoutils.provenance import bind_reads
from optixstuff import Detector, Instrument, Observatory, SimplePupil, Telescope
from optixstuff.grids import PixelGrid
from optixstuff.spectral import Band, Quadrature
from skyscapes import LeinertZodi
from skyscapes.scene import FlatStar

import coronagraphoto as cp
from coronagraphoto.aperture import _frozen_reads, _units

NPUP = 32
PUPIL = SimplePupil(
    circumscribed_diameter_m=6.0,
    collecting_area_m2=np.pi * 6.0**2 / 4,
)
NOMINAL_NM = (0.0, 30.0, -20.0, 40.0)
pytestmark = pytest.mark.medium(
    reason="two relay calibrations and staged renders with gradients"
)
FILTERS = {"f1": (Band(540.0, 660.0), 600.0), "f2": (Band(720.0, 880.0), 800.0)}


def _po(name):
    return importlib.import_module(f"physicaloptix.{name}")


def _surface(coeffs):
    """A pupil-plane Zernike OPD screen (nm) with the given coefficients."""
    grid = PixelGrid.pupil(NPUP)
    basis = _po("elements.modes").zernike_basis(grid, len(coeffs))
    basis = eqx.tree_at(lambda b: b.coeffs, basis, jnp.asarray(coeffs))
    return _po("elements").PhaseScreen(basis, grid, wavelength_nm=600.0)


def _lyot():
    grid = PixelGrid.pupil(NPUP)
    x = (np.arange(NPUP) - (NPUP - 1) / 2) / NPUP
    inside = (x[None, :] ** 2 + x[:, None] ** 2) <= 0.45**2
    elements = _po("elements")
    return elements.SampledOptic(
        transmission=jnp.asarray(inside, dtype=float),
        grid=grid,
        plane=_po("core").PlaneKind.PUPIL,
    )


def _scale(reference_nm):
    return float(PUPIL.frame(reference_nm).lod_to_arcsec(reference_nm))


@functools.cache
def toy_observatory(coeffs=NOMINAL_NM):
    """Two filters on one telescope; each relay is calibrated on that telescope."""
    telescope = Telescope(PUPIL, surface=_surface(coeffs))
    path = _po("path")
    relay_path = path.OpticalPath((path.Stage("lyot", _lyot()),))
    instruments = []
    for name, (band, reference_nm) in FILTERS.items():
        relay = _po("interop").RelayCoronagraph.from_relay(
            relay_path,
            telescope,
            pupil_grid=PixelGrid.pupil(NPUP),
            spectrum=Quadrature.build((band,), order=3),
            reference_wavelength_nm=reference_nm,
            max_separation_lod=2.0,
            pixel_scale_lod=0.4,
            fov_margin_lod=1.0,
            n_sky_screens=2,
            seed=1,
        )
        detector = Detector(
            pixel_scale_arcsec=0.4 * _scale(reference_nm),
            shape=(8, 8),
            qe_curve=([400.0, 1000.0], [0.9, 0.9]),
        )
        instruments.append(Instrument(name, coronagraph=relay, detector=detector))
    return Observatory(telescope, tuple(instruments))


@functools.cache
def toy_scene():
    """A flat star and a smooth planet, tabulated through both bands."""
    return make_system(
        star=FlatStar(flux_phot_per_nm_m2=1e6),
        separation_arcsec=0.5 * _scale(600.0),
        smooth_planet=True,
        wavelengths_nm=(400.0, 600.0, 900.0, 1000.0),
    )


def _event(scene, observatory, name):
    band = FILTERS[name][0]
    exposure = cp.build_exposure(
        (band,), epoch=scene.epoch, instrument=name, time_d=0.0
    )
    sampling = cp.build_sampling(observatory, exposure, scene=scene, order=2)
    return exposure, sampling


def _with_coeffs(observatory, coeffs):
    return eqx.tree_at(lambda o: o.telescope.surface.basis.coeffs, observatory, coeffs)


def _loss_of(scene, observatory, names):
    """Summed expected rates of the named filters as a function of coefficients."""
    events = {name: _event(scene, observatory, name) for name in names}

    def loss(coeffs):
        tuned = _with_coeffs(observatory, coeffs)
        return sum(
            jnp.sum(cp.expected(scene, tuned, exposure, sampling=sampling).total())
            for exposure, sampling in events.values()
        )

    return loss


def test_a_missing_telescope_root_fails_loudly_and_the_record_builder_binds_it():
    """Fails if a missing telescope root is silent, or the builder cannot bind it.

    Truth: exact. The relay's cached reads are owner-qualified onto the
    ``telescope`` owner; binding them with the coronagraph root alone must raise a
    ValueError naming the unknown owner and the known ones (no silent drop or
    wrong path). The record builder binds the telescope root. Its sky map is a live
    read of the relay, so the pupil is not among the frozen reads for its sake.
    """
    observatory = toy_observatory()
    sel = observatory.select("f1")
    assert sel.coronagraph.frozen_reads("uniform_sky_map") == ()
    reads = sel.coronagraph.frozen_reads("uniform_sky_profile")
    assert any(read.startswith("telescope.") for read in reads)
    with pytest.raises(
        ValueError, match=r"unknown read owner 'telescope'.*coronagraph"
    ):
        bind_reads(reads, {"coronagraph": "instruments[f1].coronagraph"})
    bound = bind_reads(
        reads,
        {"coronagraph": "instruments[f1].coronagraph", "telescope": "telescope"},
    )
    assert "telescope.pupil" in bound
    assert "telescope.surface" not in bound
    with pytest.raises(ValueError, match=r"instruments\[f1\].*owner 'telescope'"):
        _frozen_reads(
            _units(
                sel, sel.coronagraph, Quadrature.build((FILTERS["f1"][0],), order=2)
            ),
            ("uniform_sky_profile",),
            None,
        )
    scene = with_zodi(toy_scene(), LeinertZodi())
    exposure, sampling = _event(scene, observatory, "f1")
    response = cp.aperture_response(
        sel,
        sampling.quadrature,
        n_separations=2,
        n_angles=1,
        max_separation_arcsec=0.5 * _scale(600.0),
    )
    record = cp.aperture_record(
        scene, observatory, exposure, response, sampling=sampling
    )
    assert "observatory.telescope.surface" in record.reads
    assert "observatory.telescope.pupil" in record.reads


@pytest.mark.float64_only(reason="finite difference needs float64")
def test_the_surface_gradient_through_two_filters_is_the_sum_and_matches_differences():
    """Fails if a filter drops out of the surface gradient or the gradient is wrong.

    Truth: (a) linearity, grad of the two-filter loss equals the sum of the two
    one-filter gradients, an identity of reverse mode up to accumulation order
    (tolerance 64 eps of the largest component); (b) a central finite difference
    of the same loss in float64, step 0.05 nm per coefficient, whose truncation
    error scales as step^2 times the third derivative and whose roundoff scales
    as eps over step; the tolerance is 1e-6 of the largest component; the
    measured error is 1.5e-8, so the margin is a factor of about seventy. Piston
    has a zero gradient and is covered by the absolute floor.
    """
    scene = toy_scene()
    observatory = toy_observatory()
    c0 = observatory.telescope.surface.basis.coeffs
    both = jax.grad(_loss_of(scene, observatory, ("f1", "f2")))(c0)
    first = jax.grad(_loss_of(scene, observatory, ("f1",)))(c0)
    second = jax.grad(_loss_of(scene, observatory, ("f2",)))(c0)
    scale = float(jnp.max(jnp.abs(both)))
    assert float(jnp.max(jnp.abs(first))) > 0.01 * scale
    assert float(jnp.max(jnp.abs(second))) > 0.01 * scale
    assert not np.allclose(first, second, rtol=1e-3, atol=0.0)
    np.testing.assert_allclose(
        both, first + second, rtol=0, atol=64 * eps(c0.dtype) * scale
    )
    loss = _loss_of(scene, observatory, ("f1", "f2"))
    step = 0.05
    difference = jnp.stack(
        [
            (loss(c0.at[i].add(step)) - loss(c0.at[i].add(-step))) / (2 * step)
            for i in range(c0.size)
        ]
    )
    np.testing.assert_allclose(both, difference, rtol=0, atol=1e-6 * scale)


@pytest.mark.parametrize("variant", ["filter_jit", "grad"])
def test_a_jitted_render_does_not_retrace_when_only_the_surface_values_change(
    variant, caplog
):
    """Fails if a new surface value recompiles the render of either filter.

    Truth: exact counts. The Python body of the staged function runs once and
    the compile log shows one compile of it across three coefficient vectors,
    and the outputs differ (the surface reaches the image).
    """
    scene = toy_scene()
    observatory = toy_observatory()
    loss = _loss_of(scene, observatory, ("f1", "f2"))

    @eqx.debug.assert_max_traces(max_traces=1)
    def surface_render(coeffs):
        return jax.value_and_grad(loss)(coeffs) if variant == "grad" else loss(coeffs)

    staged = eqx.filter_jit(surface_render)
    c0 = observatory.telescope.surface.basis.coeffs
    jax.clear_caches()
    with jax.log_compiles(True), caplog.at_level("WARNING"):
        outputs = [
            jax.block_until_ready(staged(c0 + delta)) for delta in (0.0, 1.0, 2.5)
        ]
    compiles = sum(
        "Compiling" in r.message and "surface_render" in r.message
        for r in caplog.records
    )
    assert compiles == 1
    values = [float(o[0] if variant == "grad" else o) for o in outputs]
    assert len(set(values)) == 3


def test_a_shifted_surface_is_served_by_both_readers_without_refusal():
    """Fails if a surface change refuses either reader or leaves the render unmoved.

    Truth: exact for the refusal (neither ``expected`` nor ``aperture_record``
    raises, because the relay's calibration stamps leave the surface out by
    design) and a strict inequality for the render, which uses the live surface:
    a 1 nm coefficient shift changes the summed rate by far more than roundoff.
    The record's cached sky map is the build-surface one (its sensitivity is
    pinned in physicaloptix); the record lists the live surface among its reads.
    A response measured on the old surface is refused for the new one even
    when the relay is closed over in a trace. This requires a live probe.
    """
    scene = with_zodi(toy_scene(), LeinertZodi())
    observatory = toy_observatory()
    shifted = _with_coeffs(
        observatory, observatory.telescope.surface.basis.coeffs + 1.0
    )
    exposure, sampling = _event(scene, observatory, "f1")
    rates = [
        float(jnp.sum(cp.expected(scene, o, exposure, sampling=sampling).total()))
        for o in (observatory, shifted)
    ]
    assert abs(rates[0] - rates[1]) > 1e3 * eps(jnp.asarray(rates[0]).dtype) * rates[0]

    def response_on(view):
        return cp.aperture_response(
            view.select("f1"),
            sampling.quadrature,
            n_separations=2,
            n_angles=1,
            max_separation_arcsec=0.5 * _scale(600.0),
        )

    record = cp.aperture_record(
        scene, shifted, exposure, response_on(shifted), sampling=sampling
    )
    assert "observatory.telescope.surface" in record.reads
    stale = response_on(observatory)

    def build():
        return cp.aperture_record(scene, shifted, exposure, stale, sampling=sampling)

    with pytest.raises(ValueError, match="built for another coronagraph"):
        build()
    with pytest.raises(ValueError, match="built for another coronagraph"):
        jax.eval_shape(build)
