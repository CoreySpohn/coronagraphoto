"""HWO at 1.8 micron: the time for a faint planet, with a warm telescope and without.

Three mirrors of 270 K, each with an emissivity of 0.03, shine into the beam like an
even sky. With them a signal to noise ratio of 5 takes 31 h, and without them 24 h.
What is warm is stated on the telescope, and nothing else about the observation
changes.
"""

from dataclasses import replace

import numpy as np
from chargedup import DetectorHardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, arcsec2rad
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.precision import enable_x64
from optixstuff import Band, FramePlan, Pointing
from optixstuff.apertures import Circular
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from optixstuff.toy_optics import ToyCoronagraph
from optixstuff.warm_surface import WarmSurface
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, PrecomputedZodi, Scene

from coronagraphoto.aperture_counts import (
    Subtraction,
    collect_background,
    reduce_to_apertures,
)
from coronagraphoto.exposure import Exposure, prepare
from coronagraphoto.observatory import Instrument, Observatory, Telescope

enable_x64()

BAND = Band(1750.0, 1850.0)
DIAMETER_M = 6.5
LOD = float(lambda_d_to_arcsec(1.0, 1800.0, DIAMETER_M))

earth = Planet(
    [1.0],
    GridPhysicalModel(
        [1750.0, 1850.0], [0.0, 180.0], np.full((1, 2, 2), 1e-10), held="linear"
    ),
)
sky = {
    "nearby sun": Scene.from_classical(
        FlatStar(3e5),  # a sun at 10 pc near 1.8 micron
        earth,
        dist_pc=10.0,
        star_mass_Msun=1.0,
        planet_mass_Msun=Mearth2kg / Msun2kg,
        a_AU=2.0,
        e=0.0,
        i_rad=0.0,
        W_rad=np.pi / 2,  # east of the star, where this mask passes light
        w_rad=0.0,
        M0_rad=0.0,
        dust_free=True,  # no exozodi around this star
        local_zodi=PrecomputedZodi(
            [1750.0, 1850.0], np.full(2, 3e-4 / arcsec2rad**2), held="linear"
        ),
    )
}

camera = Instrument(
    ToyCoronagraph(BAND, diameter_m=DIAMETER_M, period_arcsec=0.6, order=64),
    "infrared",
    BandRule.from_band(BAND),
    Transmission([1750.0, 1850.0], [0.3, 0.3]),
)
detector = IntegratingDetector(
    DetectorHardware(
        pixel_scale_arcsec=0.48 * LOD,  # fine enough at 1750 nm too
        shape=(19, 19),
        qe=0.9,
        dark_current_e_per_pixel_s=1e-3,
        read_noise_e_rms=1.0,
    )
)
MIRRORS = {
    name: WarmSurface(270.0, 0.03) for name in ("primary", "secondary", "tertiary")
}
observatory = Observatory(
    Telescope(area_m2=30.0, warm_surfaces=MIRRORS),
    {"infrared": detector},
    {"H": camera},
)

exposure = Exposure(
    "one",
    target="nearby sun",
    instrument="H",
    start_s=0.0,
    pointing=Pointing(0.0),
    plan=FramePlan(100.0, 36),
)
places = PixelGrid.regular(
    (33, 33), LOD / 8, "arcsec", frame=Frame(1800.0, DIAMETER_M, "circumscribed")
)
# No light that stays after the subtraction: this is the time that photons set.
photons_only = Subtraction(
    star_residual=0.0,
    disk_residual=0.0,
    rolls=1,
    reference_share=0.0,
    basis="nothing stays",
)
# The planet starts 0.2 arcsec east of the star, which the detector sees toward -x.
seen = prepare(sky, observatory, exposure)
table = reduce_to_apertures(
    seen,
    Circular(0.7),
    replace(places, center_x=places.center_x + round(0.2 / (LOD / 8))),
)

hours = {}
for name, mirrors in (("cold", {}), ("warm", MIRRORS)):
    telescope = replace(observatory.telescope, warm_surfaces=mirrors)
    one = prepare(sky, replace(observatory, telescope=telescope), exposure)
    around = collect_background(one, 0)
    counts = around.counts(table, around.offset_arcsec, photons_only)
    hours[name] = float(counts.visit_time_s(around.flux, 5.0)) / 3600

print(observatory)
print(f"cold telescope: {hours['cold']:.3g} h, warm: {hours['warm']:.3g} h")
