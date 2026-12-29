"""HWO: an Earth twin in eight channels, visited three times along its orbit.

These are the records of the exposures. Spreading the light over a spectrograph's
detector and extracting the channels again is not part of them.
"""

import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, d2s
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from coronagraphoto.exposure import Exposure, check_exposures
from coronagraphoto.observatory import Instrument, Observatory, Telescope

enable_x64()

OXYGEN = Band(740.0, 780.0)
edges_nm = np.linspace(740.0, 780.0, 9)

# Planet over star, against wavelength and phase angle, with the oxygen line at 760 nm.
# One mean for each of the eight bins: nine numbers at the edges would be points of a
# curve, and a channel would read the line a quarter too shallow and one channel wider.
line = np.array([1, 1, 1, 1, 0.6, 0.8, 1, 1])
contrast = 1e-10 * np.outer(line, [3.0, 1.0, 0.0])
grid = GridPhysicalModel(edges_nm, [0.0, 90.0, 180.0], contrast[None], held="bins")
earth = Planet([1.0], grid)
sky = {
    "Sun twin": Scene.from_classical(
        FlatStar(1e6),
        earth,
        dist_pc=10.0,
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        a_AU=1.0,
        e=0.0,
        i_rad=np.radians(60.0),
        W_rad=0.0,
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,  # the planet's own spectrum: no exozodi and no local zodi
    )
}

observatory = Observatory(
    Telescope(area_m2=36.0),
    detectors={
        "red": IntegratingDetector(
            DetectorHardware(
                pixel_scale_arcsec=0.01, shape=(48, 48), qe=0.9, read_time_s=2.0
            )
        )
    },
    instruments={
        "oxygen": Instrument(
            # An order of 88 reaches the edges of the array.
            optics=ToyCoronagraph(OXYGEN, diameter_m=7.2, period_arcsec=0.4, order=88),
            detector="red",
            rule=BandRule.from_band(OXYGEN, breaks_nm=edges_nm),
            gain=Transmission([740.0, 780.0], [0.35, 0.35]),
        )
    },
)

exposures = [
    Exposure(
        f"day {day}",
        target="Sun twin",
        instrument="oxygen",
        start_s=day * d2s,
        pointing=Pointing(roll_deg=roll_deg),
        plan=FramePlan(frame_time_s=100.0, n_frames=360),
    )
    for day, roll_deg in ((0, 0.0), (30, 26.0), (90, 0.0))
]
check_exposures(sky, observatory, exposures)

print(observatory)
print(*exposures, sep="\n")
