"""A survey: 300 stars, one telescope, one program for all of them."""

import equinox as eqx
import jax
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.testing_optics import ToyCoronagraph
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures, stack
from coronagraphoto.observatory import Instrument, Observatory, Telescope

DAY_S = 86400.0
VISIBLE = Band(500.0, 550.0)

imager = Instrument(
    optics=ToyCoronagraph(VISIBLE, diameter_m=7.2, period_arcsec=0.3, stop=0.8),
    detector=IntegratingDetector(
        Hardware(pixel_scale_arcsec=0.007, shape=(100, 100), qe=0.9)
    ),
    rule=BandRule.from_band(VISIBLE),
    gain=Transmission([500.0, 550.0], [0.42, 0.45]),
)
observatory = Observatory(Telescope(area_m2=36.0), {"imager": imager})

sky = {
    f"star {i}": lone_star(1e6 / (1 + i / 100), dist_pc=5 + i / 20) for i in range(300)
}
visits = [
    Exposure(
        f"visit {i}",
        target=target,
        instrument="imager",
        start_s=i * 2 * DAY_S,
        roll_deg=0.0,
        plan=FramePlan(frame_time_s=100.0, n_frames=360 + i),
    )
    for i, target in enumerate(sky)
]
check_exposures(visits, observatory, sky)


@eqx.filter_jit
def starlight(observatory, flux, visit):
    """Electrons from the star in one visit, before the coronagraph."""
    telescope, instrument = observatory.configured(visit)
    per_second = instrument.response(telescope) @ flux
    return per_second * visit.plan.live_time_s


flux = jax.numpy.stack(
    [
        s.star.photon_flux_density(imager.rule.nodes_nm, 0.0, dist_pc=s.dist_pc)
        for s in sky.values()
    ]
)
electrons = jax.vmap(starlight, in_axes=(None, 0, 0))(observatory, flux, stack(visits))

print(observatory)
print(visits[0], visits[299], sep="\n")
print(f"{electrons.shape[0]} stars, {electrons.min():.2g} to {electrons.max():.2g} e")
