"""A survey: 300 stars, one telescope, one program for all of them."""

import equinox as eqx
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import d2s
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.light import sources
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope

enable_x64()

VISIBLE = Band(500.0, 550.0)

observatory = Observatory(
    Telescope(area_m2=36.0),
    detectors={
        "visible": IntegratingDetector(
            DetectorHardware(pixel_scale_arcsec=0.007, shape=(100, 100), qe=0.9)
        )
    },
    instruments={
        "imager": Instrument(
            # An order of 136 reaches the edges of the array.
            optics=ToyCoronagraph(
                VISIBLE, diameter_m=7.2, period_arcsec=0.3, order=136
            ),
            detector="visible",
            rule=BandRule.from_band(VISIBLE),
            gain=Transmission([500.0, 550.0], [0.42, 0.45]),  # mirrors and filter
        )
    },
)

sky = {
    f"star {i}": lone_star(1e6 / (1 + i / 100), dist_pc=5 + i / 20) for i in range(300)
}
visits = [
    Exposure(
        f"visit to {target}",
        target=target,
        instrument="imager",
        start_s=2 * i * d2s,
        pointing=Pointing(roll_deg=0.0),
        plan=FramePlan(frame_time_s=100.0, n_frames=360 + i),
    )
    for i, target in enumerate(sky)
]
check_exposures(sky, observatory, visits)


@eqx.filter_jit
def starlight_e(visit):
    """Electrons from the star in one visit, if the coronagraph let all of it pass."""
    passband = visit.passband
    flux = sources(visit.scene, passband, visit.start_s, visit.stop_s).flux[0]
    response = visit.instrument.response(visit.telescope, visit.detector)
    return passband.weights_nm @ (response * flux) * visit.plan.live_time_s


electrons = {
    visit.identity: starlight_e(prepare(sky, observatory, visit)) for visit in visits
}

print(observatory)
print(visits[0], visits[299], sep="\n")
for name in ("visit to star 0", "visit to star 299"):
    print(f"{name}: {electrons[name]:.3g} electrons")
