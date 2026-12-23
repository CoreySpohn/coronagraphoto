"""A made-up observatory, and the files that its makers would send.

A small Lyot coronagraph with a fixed error of 0.05 nm drifts in six modes by 0.03 nm
for four hours. :func:`write_package` and :func:`write_series` put into a folder

- ``package/``, a yield input package of images,
- ``run.npz``, the star's field, its slopes and a table of modes against time,
- ``fields.npz``, the star's field every ten minutes, without any modes,
- ``video.npz``, the star's light in frames of ten minutes.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from hwoutils.conversions import lambda_d_to_arcsec
from optixstuff.grids import Frame, PixelGrid
from optixstuff.light import Wavefront
from optixstuff.spectral import Band
from physicaloptix.core import Field, PlaneKind
from physicaloptix.elements import (
    AngularMask,
    BandLimitedRoundMask,
    ModeBasis,
    SampledOptic,
)
from physicaloptix.live import LiveOptics
from physicaloptix.path import OpticalPath, Stage
from physicaloptix.transforms import FullBandFraunhofer
from yippy.from_optics import write_optics

band = Band(525.0, 575.0)
diameter_m = 6.0
lod_arcsec = float(lambda_d_to_arcsec(1.0, band.center_nm, diameter_m))
star_arcsec = 0.00093  # the Sun at 10 pc
modes = ("sag", "twist", "ripple 1", "ripple 2", "ripple 3", "ripple 4")
wavelengths_nm = np.array([525.0, 550.0, 575.0])
samples = PixelGrid.focal(64, 0.25, Frame(band.center_nm, diameter_m, "circumscribed"))


def optic():
    """The coronagraph of the made-up observatory, as only its makers have it."""
    pupil = PixelGrid.pupil(32)
    x, y = map(np.asarray, pupil.coordinates())
    r = np.hypot(x, y)

    def waves(rng, count):
        cycles, phases = rng.uniform(-6, 6, (count, 2)), rng.uniform(0, 6, count)
        parts = zip(cycles, phases, strict=True)
        return sum(np.cos(2 * np.pi * (a * x + b * y) + c) for (a, b), c in parts)

    rng = np.random.default_rng(7)
    maps = [8 * r**2 - 1, 8 * x * y, *(waves(rng, 3) for _ in range(4)), waves(rng, 40)]
    maps = np.stack([one / np.sqrt(np.mean(one[r < 0.47] ** 2)) for one in maps])
    own_nm = jnp.zeros(7).at[-1].set(0.05)
    entrance, stop = (jax.nn.sigmoid(200 * (e - r)) * (r < 0.5) for e in (0.47, 0.31))
    lens = FullBandFraunhofer(pupil, Frame(band.low_nm, diameter_m, "circumscribed"), 2)
    path = (
        Stage("mask", AngularMask(BandLimitedRoundMask(25.0), lens)),
        Stage("stop", SampledOptic(stop, pupil, PlaneKind.PUPIL)),
    )
    return LiveOptics(
        Field(entrance, pupil, PlaneKind.PUPIL),
        OpticalPath(path),
        band,
        diameter_m,
        ModeBasis(maps, own_nm, names=(*modes, "figure")),
        batch_size=8,
    )


def star_at(live, nm):
    """The field of points on the star per lambda/D, for the six modes in nm."""
    grid, scale = samples.to_arcsec(nm), samples.frame.lod_to_arcsec(nm)

    def field(modes_nm):
        wavefront = Wavefront(modes, modes_nm)
        nodes = jnp.array([nm])
        seen = live.fields(jnp.zeros(2), star_arcsec, nodes, grid, wavefront)
        return seen[0] * scale

    return field


def modes_nm(times_s):
    """What the modes did: 0.03 nm rms, through a part of a turn in four hours."""
    rng = np.random.default_rng(3)
    pace, phase = rng.uniform(0.3, 1.2, 6), rng.uniform(0, 6.28, 6)
    turn = 2 * np.pi * pace * np.asarray(times_s)[:, None] / 14400.0
    return 0.03 * 2**0.5 * np.sin(turn + phase)


def write_package(folder="made_up_run"):
    """Write the package of images, and return the folder."""
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    if not (folder / "package" / "offax_psf.fits").exists():
        write_optics(
            folder / "package", optic(), band, 5.0, 2 * star_arcsec, error=0.05
        )
    return folder


def write_series(folder="made_up_run"):
    """Write what moves in time, and return the folder."""
    folder, live = Path(folder), optic()
    folder.mkdir(exist_ok=True)
    times_s = np.arange(0.0, 14401.0, 300.0)
    lines = [jax.linearize(star_at(live, nm), jnp.zeros(6)) for nm in wavelengths_nm]
    np.savez(
        folder / "run.npz",
        field=np.stack([field for field, _ in lines]),
        response=np.stack([jax.vmap(line)(jnp.eye(6)) for _, line in lines], axis=1),
        times_s=times_s,
        modes_nm=modes_nm(times_s),
    )
    edges_s = np.arange(0.0, 14401.0, 600.0)
    middles_s = (edges_s[1:] + edges_s[:-1]) / 2

    def series(times_s):
        path = jnp.asarray(modes_nm(times_s))
        fields = [jax.lax.map(star_at(live, nm), path) for nm in wavelengths_nm]
        return np.stack(fields, axis=1)

    np.savez(folder / "fields.npz", times_s=edges_s, fields=series(edges_s))
    light = np.sum(np.abs(series(middles_s)) ** 2, axis=2)
    np.savez(folder / "video.npz", edges_s=edges_s, images=light)
    return folder
