"""NIRCam: a calibration star, then a science star at two rolls, in three filters.

F210M has its own detector and runs at the same time as F335M. F335M and F444W share
the long-wavelength detector, so they take turns. The optics are a small model that
stands in for the real relay.
"""

from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.epoch import Epoch
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule, Pose
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from priorities import Gaussian, Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope, ZeroPoint

enable_x64()


def camera(low_nm, high_nm, detector, electrons_per_s_per_jy):
    """One filter, calibrated on a star far from the mask but behind the stop."""
    # Relative electrons per photon: mirrors, filter and detector together.
    curve = Transmission([low_nm, high_nm], [0.95, 1.0])
    return Instrument(
        # An order of 160 reaches the edges of the arrays in every filter.
        optics=ToyCoronagraph(
            Band(low_nm, high_nm), diameter_m=6.5, period_arcsec=2.0, order=160
        ),
        detector=detector,
        rule=BandRule.from_band(Band(low_nm, high_nm), curve),
        gain=ZeroPoint(electrons_per_s_per_jy, curve, stop_at_calibration=0.64),
        pose=Pose([0.0, 0.0]),  # where a calibration finds the detector
    )


observatory = Observatory(
    Telescope(
        area_m2=25.4,
        drift=Process(
            names=("tip", "defocus", "astigmatism"),
            sigma=[2.0, 5.0, 3.0],  # nm
            tau_s=[3e4, 2e5, 2e5],
        ),
    ),
    detectors={
        "short wave": IntegratingDetector(
            DetectorHardware(
                pixel_scale_arcsec=0.031, shape=(128, 128), read_noise_e_rms=12.0
            )
        ),
        "long wave": IntegratingDetector(
            DetectorHardware(
                pixel_scale_arcsec=0.063, shape=(64, 64), read_noise_e_rms=10.0
            ),
            oversample=2,  # a pixel is wider than half of lambda/D in F335M
        ),
    },
    instruments={
        "F210M": camera(1990.0, 2200.0, "short wave", 7.5e6),
        "F335M": camera(3180.0, 3540.0, "long wave", 9.2e6),
        "F444W": camera(3880.0, 5000.0, "long wave", 2.1e7),
    },
)
# Each time a star is placed behind the mask it lands a little off, by an unknown amount
# that the next exposures share. A fit frees one value for each placement, from zero.
for placement in ("calibration", "roll 1", "roll 2"):
    observatory = observatory.with_setting(
        f"placement for {placement}", lambda o: o.telescope.pointing_error_mas, [0, 0]
    )

epoch = Epoch(2460252.5, scale="tdb")  # 2023-11-04
sky = {
    "bright star": lone_star(4e4, dist_pc=30.0, epoch=epoch),
    "science star": lone_star(3e4, dist_pc=100.0, epoch=epoch),
}

# Moving to a star shakes the telescope by an amount that nobody knows.
kick_nm = Gaussian(names=["tip"], mean=[0.0], root=[[3.0]])
exposures = [
    Exposure(
        f"{visit}, {name}",
        target=target,
        instrument=name,
        start=start,
        pointing=Pointing(roll_deg=roll_deg, offset_mas=[0.0, 0.0]),
        plan=FramePlan(frame_time_s=120.0, n_frames=20),  # 20 ramps
        settings=[f"placement for {visit}"],
        slew_kick_nm=kick_nm if just_moved else None,
    )
    for visit, target, roll_deg, name, start, just_moved in [
        ("calibration", "bright star", 71.0, "F210M", "2023-11-04T03:12:00Z", True),
        ("calibration", "bright star", 71.0, "F335M", "2023-11-04T03:12:00Z", True),
        ("calibration", "bright star", 71.0, "F444W", "2023-11-04T03:55:00Z", False),
        ("roll 1", "science star", 71.0, "F210M", "2023-11-04T05:40:00Z", True),
        ("roll 1", "science star", 71.0, "F335M", "2023-11-04T05:40:00Z", True),
        ("roll 1", "science star", 71.0, "F444W", "2023-11-04T06:22:00Z", False),
        ("roll 2", "science star", 81.0, "F210M", "2023-11-04T07:30:00Z", True),
        ("roll 2", "science star", 81.0, "F335M", "2023-11-04T07:30:00Z", True),
        ("roll 2", "science star", 81.0, "F444W", "2023-11-04T08:12:00Z", False),
    ]
]
check_exposures(sky, observatory, exposures)

print(observatory)
print(*exposures, sep="\n")
