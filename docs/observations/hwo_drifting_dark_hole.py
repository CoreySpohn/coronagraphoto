"""HWO: 24 hours on one star while the dark hole drifts, with one correction."""

from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Transmission
from optixstuff.testing_optics import ToyCoronagraph
from priorities import Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope

HOUR_S = 3600.0
VISIBLE = Band(500.0, 550.0)

telescope = Telescope(
    area_m2=36.0,
    drift=Process(
        names=("tip", "defocus", "astigmatism"),
        sigma=[0.02, 0.01, 0.01],  # nm
        tau_s=[1e4, 4e5, 4e5],
    ),
)
imager = Instrument(
    optics=ToyCoronagraph(VISIBLE, diameter_m=7.2, period_arcsec=0.3, stop=0.8),
    detector=IntegratingDetector(
        Hardware(
            pixel_scale_arcsec=0.007,
            shape=(100, 100),
            qe=0.9,
            dark_current_e_per_pixel_s=3e-5,
            read_noise_e_rms=0.1,
        )
    ),
    rule=BandRule.from_band(VISIBLE),
    gain=Transmission([500.0, 550.0], [0.42, 0.45]),  # mirrors and filter
)
observatory = Observatory(telescope, {"imager": imager})

sky = {"HD 1": lone_star(1e6, dist_pc=10.0)}

# The deformable mirror is moved once, after 12 hours, and then holds.
correction = Wavefront(["defocus", "astigmatism"], [0.008, -0.005])
exposures = [
    Exposure(
        f"hour {hour}",
        target="HD 1",
        instrument="imager",
        start_s=hour * HOUR_S,
        stop_s=(hour + 1) * HOUR_S,
        roll_deg=0.0 if hour < 12 else 26.0,
        plan=FramePlan(frame_time_s=100.0, n_frames=35),
        command=correction if hour >= 12 else None,
    )
    for hour in range(24)
]
check_exposures(exposures, observatory, sky)

print(observatory)
print(exposures[0], exposures[12], sep="\n")
