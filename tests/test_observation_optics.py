"""Optical interfaces on the same detector, band and sky."""

from typing import ClassVar

import equinox as eqx
import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import physicaloptix as po
import pytest
from chargedup.integration import IntegratingDetector
from conftest import observatory_for
from hwoutils.testing import ulps
from optixstuff import ConstantThroughput, SimplePupil
from optixstuff.coronagraph import (
    AbstractSceneCoronagraph,
    ProductGrids,
    SceneRender,
    SourcePSFs,
)
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.spectral import Band
from optixstuff.toy_optics import ToyCoronagraph
from physicaloptix.live import LiveOptics
from skyscapes.light import _cells_in_room

import coronagraphoto as cp
from coronagraphoto.observation import expected
from tests.test_observation import BAND, PLAN, camera, system, visit

pytestmark = pytest.mark.float64_only(reason="matched pupil and detector integrations")


class Products(AbstractSceneCoronagraph):
    """Give the rate camera the toy's integrated images at each wavelength."""

    toy: ToyCoronagraph
    chip: IntegratingDetector
    frame: ClassVar[Frame] = Frame(3305.0, 6.5, "circumscribed")
    bandpass: ClassVar[Band] = BAND
    band_averaged: ClassVar[bool] = False

    def scale_wavelength_nm(self, wavelength_nm, band_center_nm):
        """A fixed angular grid even as the PSF varies across the band."""
        return self.frame.reference_wavelength_nm

    def at_wavelength(self, wavelength_nm):
        """The product footprint covers the instrument."""
        grid = PixelGrid.focal(24, 0.4, self.frame)
        return ProductGrids(grid, grid, grid)

    @property
    def scene_grid(self):
        """Use the same incident directions for both reads."""
        cells = _cells_in_room(self.toy.lattice(self.chip.cells()))
        return cells.to_lod(3305.0, self.frame)

    def _point(self, nm, x, y, diameter):
        scale = self.frame.lod_to_arcsec(3305.0)
        angular = None if diameter is None else diameter * scale
        image = self.toy.columns(
            jnp.array([x, y]) * scale, angular, nm[None], self.chip.cells()
        )
        return self.chip.gather(image).data[0]

    def stellar_map(self, wavelength_nm, stellar_diameter_lod, *, grid):
        """Integrate the finite star."""
        values = self._point(wavelength_nm, 0, 0, stellar_diameter_lod)
        return Image(values, grid, (), Measure.integral(), "stellar_flux_fraction")

    def source_psfs(self, wavelength_nm, x_lod, y_lod, *, grid):
        """Integrate every planet separately."""
        values = jax.vmap(lambda x, y: self._point(wavelength_nm, x, y, None))(
            x_lod, y_lod
        )
        image = Image(
            values, grid, ("source",), Measure.integral(), "stellar_flux_fraction"
        )
        return SourcePSFs(image, jnp.ones(len(values), bool))

    def uniform_sky_map(self, wavelength_nm, *, grid):
        """Transmission relative to one steradian of uniform sky."""
        sky = self.toy.uniform(jnp.ones(1), wavelength_nm[None], self.chip.cells())
        values = self.chip.gather(sky).data / self.chip.grid.cell_area("sr")
        return Image(values, grid, (), Measure.intensive(), "transmission")

    def render_scene(self, scene, wavelength_nm, *, grid):
        """Project cell integrals before the camera applies yield."""
        lattice = self.toy.lattice(self.chip.cells())
        points = lattice.deposit_cells(scene.data, _cells_in_room(lattice))
        light = self.toy.apply(points[None], wavelength_nm[None], self.chip.cells())
        values = self.chip.gather(light).data
        return SceneRender(
            Image(values, grid, (), Measure.integral(), scene.quantity), jnp.array(True)
        )


@vv.case("image-radiometry", "code-verification")
@pytest.mark.medium(
    reason="two camera integrations through finite stellar and disk images"
)
def test_rate_camera():
    """The instantaneous limit matches for constant spectra.

    The scene has no dust, because the rate camera takes it from the points alone.
    Allow 2e-10 of peak for finite-star cancellation near a mask null and
    the different ordering of the Fourier integrals and spectral sums.
    """
    scene = system(dust=True)
    scene = eqx.tree_at(lambda s: s.disk, scene, None)
    toy = ToyCoronagraph(BAND, 6.5, 1.4, stop=0.6, order=24)
    obs = camera(toy, shape=(9, 9), pitch=0.03)
    detector = obs.detectors["array"]
    old = observatory_for(
        SimplePupil(circumscribed_diameter_m=6.5, collecting_area_m2=25.4),
        (ConstantThroughput(0.5),),
        Products(toy, detector),
        detector.hardware,
    )
    exp = cp.build_exposure(
        (BAND,),
        epoch=scene.epoch,
        instrument="imager",
        time_d=0.0,
        roll_deg=53.0,
        plan=PLAN,
    )
    sampling = cp.build_sampling(old, exp, scene=scene, order=2, field_lod=0.0)
    rates = cp.expected(scene, old, exp, sampling=sampling)
    assert jnp.all(rates.supported)
    image, collected = expected({"a": scene}, obs, visit(53.0))
    light = collected.charge.data
    for i, name in ((0, "star_leakage"), (1, "planet"), (3, "local_zodi")):
        truth = getattr(rates, name)[0] * 20
        assert truth.max() > 0
        np.testing.assert_allclose(
            light[i], truth, rtol=0, atol=2e-10 * float(truth.max())
        )
    mean, _ = detector.hardware.mean_and_variance(rates, PLAN)
    np.testing.assert_allclose(image.data, mean[0] + 3, rtol=2e-10)


@vv.case("image-geometry", "code-verification")
@pytest.mark.medium(reason="propagate a pupil through four sky components")
def test_live_and_settings():
    """Halving field amplitude quarters every light term."""
    grid = PixelGrid.pupil(16)
    x, y = grid.coordinates()
    pupil = po.Field((x * x + y * y < 0.25) * 1.0, grid, po.PlaneKind.PUPIL)
    stop = po.SampledOptic(jnp.ones(grid.shape), grid, po.PlaneKind.PUPIL)
    live = LiveOptics(pupil, po.OpticalPath((po.Stage("stop", stop),)), BAND, 6.5)
    obs = camera(live, shape=(11, 11), pitch=0.03, area=live.open_area_m2())

    def transmission(o):
        return o.instruments["band"].optics.path.stages[0].op.transmission

    obs = obs.with_setting("full", transmission, transmission(obs))
    obs = obs.with_setting("half", transmission, 0.5 * transmission(obs))
    sky = {"a": system(dust=True)}

    def render(name, roll):
        return expected(sky, obs, visit(roll, settings=(name,)))[1].charge

    full, half = render("full", 30.0), render("half", 30.0)
    assert jnp.all(full.data[:4].sum((1, 2)) > 0)  # nothing here is warm
    np.testing.assert_allclose(half.data, 0.25 * full.data, rtol=float(ulps(64, 1.0)))
    # Due north at 0.10 arcsec, rolled 30 degrees toward the east.
    assert np.unravel_index(full.data[1].argmax(), (11, 11)) == (8, 7)
    assert np.unravel_index(render("full", -30.0).data[1].argmax(), (11, 11)) == (8, 3)
