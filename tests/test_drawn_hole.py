"""A dark hole that boils as a stated process says, seen by the camera."""

import ineedvalidation as vv
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from chargedup import IntegratingDetector as Hardware
from chargedup.integration import IntegratingDetector
from hwoutils.status import is_unknown
from optixstuff.delivered_star import star_of
from optixstuff.history import WavefrontHistory
from optixstuff.light import BandRule
from optixstuff.spectral import Band, Transmission
from physicaloptix.core import Field
from physicaloptix.elements import ModeBasis
from physicaloptix.linearize import linearize
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import Fraunhofer
from priorities import product_correlation

from coronagraphoto.exposure import prepare
from coronagraphoto.observation import collect
from coronagraphoto.observatory import Instrument, Observatory, Telescope
from tests.live_hole import (
    BAND,
    DRIFT,
    FOCAL,
    LOD,
    NAMES,
    PUPIL,
    dig,
    optic,
    sky,
    visit,
)

pytestmark = pytest.mark.float64_only(reason="starlight at 3e-10 of the star")
NM, MEMORY_S, STEP = BAND.center_nm, 1000.0, 0.125
LINE, STAR = Band(BAND.center_nm - 1, BAND.center_nm + 1), 1e6
SKY = sky(star=STAR)


@pytest.fixture(scope="module")
def process():
    """The drift of a dug dark hole, 0.003 nm rms in each of eight modes."""
    live = dig()
    phase = 2j * np.pi * live.modes.opd() / NM
    entrance = Field(live.entrance.data * jnp.exp(phase), PUPIL, live.entrance.plane)
    focus = Stage("focus", Fraunhofer(PUPIL, FOCAL))
    path = OpticalPath((*live.path.stages, focus)).at_wavelength(NM)
    rows = jnp.array([NAMES.index(name) for name in DRIFT])
    basis = ModeBasis(live.modes.B[rows], jnp.zeros(len(DRIFT)), names=DRIFT)
    model = linearize(path, entrance, basis, wavelength_nm=NM)
    return model.to_speckle_process(
        per_mode_rms=0.003, knee_hz=1 / (2 * np.pi * MEMORY_S)
    )


def images(process, exposure, times_s, count):
    """Charge of drawn histories over that of the still star, in the middle of the chip.

    The pixels are an eighth of a lambda/D wide, so each holds the light at its middle
    to 1 percent. Every second one lies on a sample of the linearized path.
    """
    chip = Hardware(shape=(89, 89), pixel_scale_arcsec=STEP * LOD, qe=0.9)
    gain = Transmission([LINE.low_nm, LINE.high_nm], [0.3, 0.3])
    star = star_of(process.response, optic(), reach_nm=0.5, band=LINE)
    rule = BandRule.from_band(LINE, order=1)
    camera = Instrument(star, "chip", rule, gain)

    def charge(nm):
        history = WavefrontHistory(DRIFT, times_s, nm, held="linear")
        here = Observatory(
            Telescope(25.0, history=history),
            {"chip": IntegratingDetector(chip)},
            {"camera": camera},
        )
        seen = collect(prepare(SKY, here, exposure)).total()
        return jnp.where(is_unknown(seen.status), jnp.nan, seen.data)[1::2, 1::2]

    still = charge(jnp.zeros((len(times_s), len(DRIFT))))

    @jax.jit
    def change(key):
        return charge(process.draw(key, times_s).nm) - still

    keys = jax.random.split(jax.random.PRNGKey(0), count)
    return np.asarray(jax.lax.map(change, keys))


@vv.case("delivered-starlight", "code-verification", basis="monte-carlo")
@pytest.mark.medium(reason="800 exposures behind a dug hole")
@pytest.mark.parametrize("memories", [0.01, 10.0])
def test_exposures_have_the_moments_that_the_process_states(process, memories):
    """Fails if the camera sees another mean or variance than the process states.

    Exposures of a hundredth of a memory, which is an instant, and of ten memories, with
    20 samples in each. The charge is that of a star of 1e6 photons, in absolute
    numbers. The mean over the hole is right within 3 of its errors, 2.2 percent for the
    instant and 0.7 for the long exposure, and so is the variance of a pixel, 4.9 and
    2.4 percent. The interference with the still light is 36 percent of the variance at
    an instant. In the long exposure the variance is 8 times smaller: the interference
    falls as the variance of the mean of a mode does, and the halo by the same average
    of the square of the correlation.
    """
    seconds, draws = memories * MEMORY_S, 800
    exposure = visit("one", 500.0, seconds=seconds)
    steps = max(1, round(20 * memories))
    times_s = 500.0 + np.linspace(0.0, seconds, steps + 1)
    seen = images(process, exposure, times_s, draws)
    moments, middle = process.moments(), slice(14, 58)
    radius = np.hypot(*map(np.asarray, FOCAL.coordinates()))[middle, middle]
    hole = (radius > 3.0) & (radius < 5.2)
    # Photons of the star in the exposure, and the share of a pixel of the chip.
    photons = STAR * 25.0 * LINE.width_nm * 0.3 * 0.9 * seconds
    scale = photons * (STEP / FOCAL.step) ** 2
    mean = scale * np.asarray(moments.mean_map)[middle, middle]
    # The interference is linear in the modes, and the halo is their square.
    halo = moments.gamma_pixel_map**2 + jnp.abs(moments.p_pixel_map) ** 2
    halo = halo / process.response.input_energy[0] ** 2
    over, memory_s = ([0.0], [seconds]), process.drift.tau_s[0]
    beat = process.drift.covariance(*over)[0, 0, 0, 0] / process.drift.sigma[0] ** 2
    square = product_correlation(jnp.array([memory_s, memory_s]), None, *over)[0, 0]
    var = beat * (moments.var_map - halo) + square * halo
    var = scale**2 * np.asarray(var)[middle, middle]
    off = (seen - seen.mean(axis=0)) ** 2
    for each, stated, limit in ((seen, mean, 0.025), (off, var, 0.07)):
        own, stated = each[:, hole].mean(axis=1), stated[hole].mean()
        error = own.std() / np.sqrt(draws)
        assert abs(own.mean() - stated) < 3 * error
        assert error < limit * stated
