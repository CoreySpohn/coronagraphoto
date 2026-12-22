"""Roman: a bright reference star, the target, and the reference again."""

from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from optixstuff import Band, FramePlan
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.testing_optics import ToyCoronagraph
from priorities import Process
from stars import lone_star

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope

BAND_1 = Band(546.0, 604.0)

cgi = Instrument(
    optics=ToyCoronagraph(BAND_1, diameter_m=2.36, period_arcsec=0.8, stop=0.8),
    detector=IntegratingDetector(
        Hardware(
            pixel_scale_arcsec=0.0218,
            shape=(100, 100),
            qe=0.85,
            read_noise_e_rms=0.02,  # after the electron gain
            excess_noise_factor_sq=2.0,
        )
    ),
    rule=BandRule.from_band(BAND_1),
    gain=Transmission([546.0, 604.0], [0.38, 0.40]),
)
telescope = Telescope(area_m2=3.6, drift=Process(["defocus"], [0.1], [3e4]))
observatory = Observatory(telescope, {"band 1": cgi}).with_setting(
    # The reference is bright, so it is read without the electron gain.
    "no electron gain",
    lambda o: (
        o.instruments["band 1"].detector.hardware.read_noise_e_rms,
        o.instruments["band 1"].detector.hardware.excess_noise_factor_sq,
    ),
    (100.0, 1.0),
)

sky = {
    "reference": lone_star(2e7, dist_pc=80.0),
    "47 UMa": lone_star(9e5, dist_pc=13.8),
}

reference_plan = FramePlan(frame_time_s=2.0, n_frames=900)
target_plan = FramePlan(frame_time_s=60.0, n_frames=400)
exposures = [
    Exposure(
        "reference before",
        target="reference",
        instrument="band 1",
        start_s=0.0,
        roll_deg=13.0,
        plan=reference_plan,
        settings=["no electron gain"],
    ),
    Exposure(
        "target",
        target="47 UMa",
        instrument="band 1",
        start_s=3000.0,
        roll_deg=13.0,
        plan=target_plan,
    ),
    Exposure(
        "reference after",
        target="reference",
        instrument="band 1",
        start_s=28000.0,
        roll_deg=13.0,
        plan=reference_plan,
        settings=["no electron gain"],
    ),
]
check_exposures(exposures, observatory, sky)

print(observatory)
print(*exposures, sep="\n")
