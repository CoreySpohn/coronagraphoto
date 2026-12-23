"""A live coronagraph with a dug dark hole, and what somebody would deliver of it.

The live optic stands for a model of a whole observatory. :func:`write_delivery` puts
its star into a file, as the field, the slopes and a table of modes, and
:func:`read_delivery` makes the optic of that file. The hole has a contrast of 3e-10,
and an optic without any errors, whose starlight is 40 times fainter there, gives all
other light.
"""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff import FramePlan, Pointing
from optixstuff.delivered_star import DeliveredStar
from optixstuff.grids import Frame, PixelGrid
from optixstuff.history import WavefrontHistory
from optixstuff.light import BandRule, Wavefront
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    ModeBasis,
    MultiScaleVortex,
    SampledOptic,
    fourier_dm_basis,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import FullBandFraunhofer
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

from coronagraphoto.exposure import Exposure
from coronagraphoto.observatory import Instrument, Observatory, Telescope

BAND, D, N = Band(525.0, 575.0), 6.0, 32
LOD = float(lambda_d_to_arcsec(1.0, BAND.center_nm, D))
PUPIL = PixelGrid.pupil(N)
FOCAL = PixelGrid.focal(72, 0.25, Frame(BAND.center_nm, D, "circumscribed"))
MIRROR = fourier_dm_basis(PUPIL, n_actuators=14, k_min=2.0, k_max=6.9)
DM = tuple(f"dm{i}" for i in range(MIRROR.n_modes))
DRIFT = ("tip", "focus", *(f"ripple{i}" for i in range(6)))
NAMES = (*DM, *DRIFT, "figure")
WAVES = (
    (4.1, 1.2, 0.3),
    (3.2, -2.9, 1.0),
    (4.4, 2.6, 2.0),
    (5.2, 0.5, 0.9),
    (3.6, -1.4, 2.2),
    (2.8, 3.1, 0.1),
)
"""Cycles across the pupil along x and y, and the phase, of what drifts."""


def _maps():
    """The mirror, the modes that drift and a fixed figure, 1 nm rms each."""
    x, y = map(np.asarray, PUPIL.coordinates())
    r = np.hypot(x, y)

    def wave(a, b, c):
        return np.cos(2 * np.pi * (a * x + b * y) + c)

    rng = np.random.default_rng(1)
    ripples = [(*rng.uniform(-7, 7, 2), rng.uniform(0, 6)) for _ in range(40)]
    maps = [x, 8 * r**2 - 1, *(wave(*w) for w in WAVES)]
    maps = np.stack([*maps, sum(wave(*w) for w in ripples)])
    inside = r < 0.47
    maps = maps - maps[:, inside].mean(axis=1)[:, None, None]
    size = np.sqrt(np.mean(maps[:, inside] ** 2, axis=1))
    return jnp.concatenate([MIRROR.B, jnp.asarray(maps / size[:, None, None])])


def optic(own_nm=None, charge=None):
    """A Lyot coronagraph, or a vortex of a charge, with a wavefront of its own."""
    r = np.hypot(*map(np.asarray, PUPIL.coordinates()))
    entrance, stop = (
        jax.nn.sigmoid(200 * (edge - r)) * (r < 0.5) for edge in (0.47, 0.31)
    )
    lens = FullBandFraunhofer(PUPIL, Frame(BAND.low_nm, D, "circumscribed"), 2)
    mask = AngularMask(BandLimitedRoundMask(25.0), lens)
    if charge is not None:
        mask = MultiScaleVortex.build(charge, N, q=8, window_size=4)
    stop = Stage("stop", SampledOptic(stop, PUPIL, PlaneKind.PUPIL))
    own_nm = jnp.zeros(len(NAMES)) if own_nm is None else own_nm
    return LiveOptics(
        Field(entrance, PUPIL, PlaneKind.PUPIL),
        OpticalPath((Stage("mask", mask), stop)),
        BAND,
        D,
        ModeBasis(_maps(), own_nm, names=NAMES),
        batch_size=8,
    )


def star_at(live, names, nm):
    """The star's field on the delivered grid, per lambda/D, for some modes."""
    grid, lod_arcsec = FOCAL.to_arcsec(float(nm)), FOCAL.frame.lod_to_arcsec(float(nm))

    @jax.jit
    def field(coefficients_nm):
        wavefront = Wavefront(names, coefficients_nm)
        seen = live.fields(jnp.zeros(2), None, jnp.array([nm]), grid, wavefront)
        return seen[0] * lod_arcsec

    return field


def dig(figure_nm=3.0, steps=5):
    """Return the optic whose mirror makes the hole dark at three wavelengths."""
    x, y = map(np.asarray, FOCAL.coordinates())
    hole = (np.hypot(x, y) > 3.0) & (np.hypot(x, y) < 5.8)
    own, plain = np.zeros(len(NAMES)), optic()
    own[-1] = figure_nm
    fields = [star_at(plain, NAMES, nm) for nm in (530.0, 550.0, 570.0)]
    slopes = [jax.jit(jax.jacfwd(field)) for field in fields]
    for _ in range(steps):
        e, j = (
            np.concatenate([np.asarray(f(jnp.asarray(own)))[0][hole] for f in some])
            for some in (fields, slopes)
        )
        j, e = (np.concatenate((x.real, x.imag)) for x in (j[:, : len(DM)], e))
        ridge = 1e-5 * np.trace(j.T @ j) / len(DM) * np.eye(len(DM))
        own[: len(DM)] -= np.linalg.solve(j.T @ j + ridge, j.T @ e)
    return optic(jnp.asarray(own))


def write_delivery(
    path, live, times_s, table_nm, nms=(525.0, 537.5, 550.0, 562.5, 575.0)
):
    """Write the star of a live optic and the modes that it went through."""
    still, field, response = jnp.zeros(len(DRIFT)), [], []
    for nm in nms:
        at, line = jax.linearize(star_at(live, DRIFT, nm), still)
        field.append(at)
        response.append(jax.lax.map(line, jnp.eye(len(DRIFT))))
    np.savez(
        path,
        wavelengths_nm=nms,
        field=np.stack(field),
        response=np.stack(response, axis=1),
        times_s=times_s,
        nm=table_nm,
    )


def read_delivery(path, rest, reach_nm=0.1):
    """Return the optic and the history of a delivery."""
    with np.load(path) as file:
        star = DeliveredStar(
            rest,
            grid=FOCAL,
            wavelengths_nm=file["wavelengths_nm"],
            names=DRIFT,
            field=file["field"],
            response=file["response"],
            reach_nm=reach_nm,
            diameter_arcsec=0.0,
        )
        return star, WavefrontHistory(DRIFT, file["times_s"], file["nm"], "linear")


def turns(size_nm, times_s, seed=2):
    """Modes that go through a part of a turn in an hour or two, by their rms."""
    rng = np.random.default_rng(seed)
    pace, phase = rng.uniform(0.2, 1.0, len(DRIFT)), rng.uniform(0, 6.28, len(DRIFT))
    turn = 2 * np.pi * pace * np.asarray(times_s)[:, None] / 9000.0
    return size_nm * 2**0.5 * np.sin(turn + phase)


def sky(planet=1e-8, star=1e6):
    """A star of the fifth magnitude, a point, and a planet at 4.5 lambda/D."""
    model = GridPhysicalModel(
        jnp.linspace(500, 600, 4),
        jnp.array([0.0, 90, 180]),
        jnp.full((1, 4, 3), planet),
        held="linear",
    )
    return {
        "a": Scene.from_classical(
            FlatStar(star, 0.0),
            Planet(jnp.ones(1), model),
            star_mass_Msun=1.0,
            planet_mass_Msun=0.0,
            dist_pc=10.0,
            a_AU=jnp.array([4.5 * LOD * 10.0]),
            e=0.0,
            i_rad=0.0,
            W_rad=0.0,
            w_rad=0.0,
            M0_rad=0.0,
            dust_free=True,
        )
    }


def observatory(optics, history=None, drift=None, order=3):
    """A telescope with a camera behind these optics."""
    chip = Hardware(
        shape=(27, 27),
        pixel_scale_arcsec=0.45 * LOD,
        qe=0.9,
        dark_current_e_per_pixel_s=1e-4,
        read_noise_e_rms=0.5,
    )
    gain = Transmission([BAND.low_nm, BAND.high_nm], [0.3, 0.3])
    camera = Instrument(optics, "chip", BandRule.from_band(BAND, order=order), gain)
    telescope = Telescope(25.0, drift, history=history)
    return Observatory(
        telescope, {"chip": IntegratingDetector(chip)}, {"camera": camera}
    )


def visit(name, start_s, roll_deg=0.0, seconds=3000.0, **parts):
    """One frame."""
    exposure = Exposure(
        name,
        target="a",
        instrument="camera",
        start_s=start_s,
        pointing=Pointing(float(roll_deg)),
        plan=FramePlan(seconds, 1),
    )
    return replace(exposure, **parts)


def in_the_hole():
    """Which pixels of the detector look into the hole."""
    x, y = observatory(optic()).detectors["chip"].grid.coordinates()
    r = np.hypot(np.asarray(x), np.asarray(y)) / LOD
    return (r > 3.0) & (r < 5.8)
