"""NIRCam: a calibration star, then a science star at two rolls.

The optic is a small model coronagraph that stands in for the real relay.
"""

from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Transmission
from optixstuff.testing_optics import ToyCoronagraph
from priorities import Gaussian, Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures, read_date, seconds_since
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint

F335M = Band(3180.0, 3540.0)

telescope = Telescope(
    area_m2=25.4,
    drift=Process(
        names=("tip", "defocus", "astigmatism"),
        sigma=[2.0, 5.0, 3.0],  # nm
        tau_s=[3e4, 2e5, 2e5],
    ),
)
camera = Instrument(
    optics=ToyCoronagraph(F335M, diameter_m=6.5, period_arcsec=2.0, stop=0.8),
    detector=IntegratingDetector(
        Hardware(pixel_scale_arcsec=0.063, shape=(320, 320), read_noise_e_rms=10.0),
        origin_yx=(128, 128),  # only the window around the star is kept
        shape=(64, 64),
        offset_e=25.0,
    ),
    rule=BandRule.from_band(F335M),
    # Measured on a star far from the mask but behind the stop, so the stop's loss is
    # inside the measured rate. The optics count that loss too.
    gain=ZeroPoint(
        electrons_per_s_per_jy=9.2e6,
        relative_response=Transmission([3180.0, 3350.0, 3540.0], [0.9, 1.0, 0.95]),
        passed_by_optics=0.64,
    ),
    pose=Pose([0.0, 0.0]),
)
observatory = Observatory(telescope, {"F335M": camera}).with_setting(
    "second acquisition",
    lambda o: o.instruments["F335M"].pose.shift_arcsec,
    [0.004, -0.002],
)

epoch = read_date("2023-11-04", scale="utc")
sky = {
    "calibration star": lone_star(4e4, dist_pc=30.0, epoch=epoch),
    "science star": lone_star(3e4, dist_pc=100.0, epoch=epoch),
}

plan = FramePlan(frame_time_s=120.0, n_frames=20)
exposures = [
    Exposure(
        "calibration",
        target="calibration star",
        instrument="F335M",
        start_s=seconds_since(epoch, "2023-11-04T03:12:00"),
        roll_deg=71.0,
        plan=plan,
    ),
    Exposure(
        "science, roll 1",
        target="science star",
        instrument="F335M",
        start_s=seconds_since(epoch, "2023-11-04T05:40:00"),
        roll_deg=71.0,
        plan=plan,
        # Moving to the next star shakes the telescope by an unknown amount.
        slew=Gaussian(names=("tip",), mean=[0.0], root=[[3.0]]),
    ),
    Exposure(
        "science, roll 2",
        target="science star",
        instrument="F335M",
        start_s=seconds_since(epoch, mjd=60252.28125),
        roll_deg=81.0,
        plan=plan,
        settings=["second acquisition"],
    ),
]
check_exposures(exposures, observatory, sky)

print(observatory)
print(*exposures, sep="\n")
