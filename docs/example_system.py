"""The system that the first tutorial builds, for the pages after it.

A Sun-like star at 10 pc with an Earth-like planet and dust, behind a public vortex
coronagraph on a telescope 7.2 m wide.
"""

import logging

import eyepiece as ep
import hwostyle
import jax
import matplotlib
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.constants import Mearth2kg, Msun2kg, d2s
from optixstuff import Band, FramePlan, Pointing
from optixstuff.light import BandRule
from optixstuff.spectral import Transmission
from skyscapes import AYOZodi, Scene
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import LambertianPhysicalModel
from skyscapes.scene import BlackbodyStar, Planet
from yippy import fetch_yip, open_yip
from yippy.table import TableOptics

from coronagraphoto import Exposure, Instrument, Observatory, Telescope

jax.config.update("jax_enable_x64", True)
logging.getLogger("yippy").setLevel(logging.ERROR)

scene = Scene.from_classical(
    BlackbodyStar(teff_K=5772.0, radius_m=6.957e8),
    Planet([1.0], LambertianPhysicalModel(Ag=[0.3])),
    star_mass_Msun=1.0,
    planet_mass_Msun=Mearth2kg / Msun2kg,
    dist_pc=10.0,
    a_AU=1.0,
    e=0.0167,
    i_rad=np.radians(60.0),
    W_rad=0.0,
    w_rad=0.0,
    M0_rad=0.0,
    disk=AYOExozodi(3.0),
    local_zodi=AYOZodi(),
    ra_deg=100.0,
    dec_deg=-20.0,
)
sky = {"Sun twin": scene}

band = Band(525.0, 575.0)
package = open_yip(fetch_yip("eac1_aavc_2d")).prepare()
coronagraph = TableOptics(package, band=band)
chip = Hardware(
    pixel_scale_arcsec=0.007,
    shape=(64, 64),
    qe=0.9,
    dark_current_e_per_pixel_s=3e-5,
    clock_induced_charge_e_per_pixel_frame=1e-3,
)
imager = Instrument(
    optics=coronagraph,
    detector="visible",
    rule=BandRule.from_band(band),
    gain=Transmission([525.0, 575.0], [0.4, 0.4]),
)
observatory = Observatory(
    Telescope(diameter_m=7.2),
    detectors={"visible": IntegratingDetector(chip)},
    instruments={"imager": imager},
)
look = Exposure(
    "first look",
    target="Sun twin",
    instrument="imager",
    start_s=40.6 * d2s,
    pointing=Pointing(roll_deg=0.0),
    plan=FramePlan(frame_time_s=100.0, n_frames=36),
)

# How the figures look: one color for one kind of light.
hwostyle.use("light")
matplotlib.rcParams["font.sans-serif"] += ["DejaVu Sans"]
cmap = hwostyle.colormaps.Colormaps("light").readouts
side = 64 * 0.007 / 2
extent = (side, -side, -side, side)  # east to the left, north up, at roll zero
_kinds = ["planet", "star leakage", "local zodi", "exozodi", "detector"]
_styles = ep.style.SourceStyles(_kinds)
color = {kind: _styles[kind]["color"] for kind in _kinds}
