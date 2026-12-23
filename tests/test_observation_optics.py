"""A live optic between the sky and the detector."""

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import physicaloptix as po
import pytest
from hwoutils.testing import ulps
from optixstuff.grids import PixelGrid
from physicaloptix.live import LiveOptics

from coronagraphoto.observation import expected
from tests.test_observation import BAND, camera, system, visit

pytestmark = pytest.mark.float64_only(reason="matched pupil and detector integrations")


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
