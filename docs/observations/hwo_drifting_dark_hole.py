"""HWO: 24 hours on one star while the dark hole drifts, with one correction."""

from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope

enable_x64()

HOUR_S = 3600.0
VISIBLE = Band(500.0, 550.0)

observatory = Observatory(
    Telescope(
        area_m2=36.0,
        drift=Process(
            names=("tip", "defocus", "astigmatism"),
            sigma=[0.02, 0.01, 0.01],  # nm
            tau_s=[1e4, 4e5, 4e5],
        ),
    ),
    detectors={
        "visible": IntegratingDetector(
            DetectorHardware(
                pixel_scale_arcsec=0.007,
                shape=(100, 100),
                qe=0.9,
                dark_current_e_per_pixel_s=3e-5,
                read_noise_e_rms=0.1,
                overlaps_read=True,  # a frame is read while the next one collects
            )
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

sky = {"HD 1": lone_star(1e6, dist_pc=10.0)}

# After 12 hours the deformable mirror moves once and stays there. Each exposure states
# the shape that the mirror holds during it, so repeating it does not move it again.
corrected = Wavefront(["defocus", "astigmatism"], [0.008, -0.005])
exposures = [
    Exposure(
        f"hour {hour}",
        target="HD 1",
        instrument="imager",
        start_s=hour * HOUR_S,
        pointing=Pointing(roll_deg=0.0 if hour < 12 else 26.0),
        plan=FramePlan(frame_time_s=100.0, n_frames=36),
        command=corrected if hour >= 12 else None,
    )
    for hour in range(24)
]
check_exposures(sky, observatory, exposures)

print(observatory)
print(exposures[0], exposures[12], sep="\n")
