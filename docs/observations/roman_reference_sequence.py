"""Roman: a bright reference star, the target, and the reference again."""

from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope

enable_x64()

BAND_1 = Band(546.0, 604.0)

observatory = Observatory(
    Telescope(area_m2=3.6, drift=Process(["defocus"], sigma=[0.1], tau_s=[3e4])),
    detectors={
        "camera": IntegratingDetector(
            DetectorHardware(
                pixel_scale_arcsec=0.0218,
                shape=(100, 100),
                qe=0.85,
                # With electron gain: hardly any read noise, twice the shot variance.
                read_noise_e_rms=0.02,
                excess_noise_factor_sq=2.0,
                overlaps_read=True,
            )
        )
    },
    instruments={
        "band 1": Instrument(
            # An order of 128 reaches the edges of the array.
            optics=ToyCoronagraph(
                BAND_1, diameter_m=2.36, period_arcsec=0.8, order=128
            ),
            detector="camera",
            rule=BandRule.from_band(BAND_1),
            gain=Transmission([546.0, 604.0], [0.38, 0.40]),  # mirrors and filter
        )
    },
).with_setting(
    "without electron gain",
    lambda o: (
        o.detectors["camera"].hardware.read_noise_e_rms,
        o.detectors["camera"].hardware.excess_noise_factor_sq,
    ),
    (100.0, 1.0),
)

sky = {
    "reference star": lone_star(2e7, dist_pc=80.0),
    "47 UMa": lone_star(9e5, dist_pc=13.8),
}

exposures = [
    Exposure(
        "reference before",
        target="reference star",
        instrument="band 1",
        start_s=0.0,
        pointing=Pointing(roll_deg=13.0),
        plan=FramePlan(frame_time_s=2.0, n_frames=900),
        settings=["without electron gain"],
    ),
    Exposure(
        "target",
        target="47 UMa",
        instrument="band 1",
        start_s=3000.0,
        pointing=Pointing(roll_deg=13.0),
        plan=FramePlan(frame_time_s=60.0, n_frames=400),
    ),
    Exposure(
        "reference after",
        target="reference star",
        instrument="band 1",
        start_s=28000.0,
        pointing=Pointing(roll_deg=13.0),
        plan=FramePlan(frame_time_s=2.0, n_frames=900),
        settings=["without electron gain"],
    ),
]
check_exposures(sky, observatory, exposures)

print(observatory)
print(*exposures, sep="\n")
