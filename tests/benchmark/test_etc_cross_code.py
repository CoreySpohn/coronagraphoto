"""Cross-code benchmark of the calculator's count rates against AYO and pyEDITH.

The scored cells are the rows of ``data/etc_cross_code_cases.csv``. Each row
holds a frozen reference value, the code and cell or commit it came from, the
cap and the basis of the cap. The inputs of each star (workbook cells, catalog
values and the pyEDITH sampling choices) are frozen in
``data/etc_cross_code_inputs.csv``; neither code is imported and no workbook is
read.

Three row families score three apertures of one yield package:

* ``native``: the AYO workbook's own geometry, a 128 by 128 detector at 0.5
  lambda/D pixels, the exozodi disk and a circle of 0.7 lambda/D of the
  inscribed diameter about the planet, against workbook cells D52 to D56.
* ``truncation``: pyEDITH's matched geometry, a 256 by 256 detector at the
  package pitch, with the planet at pyEDITH's read separation and a truncation
  core, against pyEDITH's frozen terms.
* ``circle``: the same geometry with the AYO circle in place of the truncation
  core, against pyEDITH run with that circle.

The package frame is the 8 m of the yield package; the workbook's lambda/D is
at 7.87 m. Positions, pixel pitch and stellar diameter are therefore stated in
lambda/D and rendered at the package's own lambda/D, and the zodi radiances are
rescaled by the ratio of the two squared scales, so that photons per lambda/D
squared match the workbook.
"""

import csv
from functools import cache
from pathlib import Path

import ineedvalidation as vv
import jax.numpy as jnp
import numpy as np
import pytest
import yippy
from hwoutils.constants import Rsun2m, arcsec2rad, pc2m, rad2arcsec
from hwoutils.conversions import lambda_d_to_arcsec
from hwoutils.epoch import Epoch
from hwoutils.testing import ulps
from optixstuff import (
    ConstantThroughput,
    Detector,
    Instrument,
    Observatory,
    SimplePupil,
    Telescope,
)
from optixstuff.performance import (
    azimuthal_mean_profile,
    circular_aperture,
    core_window_half_width_pix,
    profile_radii,
    truncation_core,
)
from optixstuff.spectral import Band
from skyscapes import PrecomputedZodi
from skyscapes.disk import AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

import coronagraphoto as cp

DATA = Path(__file__).parent / "data"
YIP = "usort_offaxis_ovc"
TERMS_OF = {"native": ("CR_p", "CR_bs", "CR_bz", "CR_bez", "CR_bd")}
MATCHED_TERMS = ("T_core", "omega_core", "CR_p", "CR_bs", "zodi_per_sb")

NATIVE_N, NATIVE_PITCH_LOD = 128, 0.5
MATCHED_N, MATCHED_PITCH_LOD = 256, 0.25
# The workbook's circle: 0.7 lambda/D of the 6.5 m inscribed diameter, at the
# workbook's 7.87 m lambda/D.
CIRCLE_RADIUS_INSCRIBED_LOD = 0.7
INSCRIBED_DIAMETER_M = 6.5
# The planet sits at +x on the detector for position angle 270 degrees at roll 0.
PLANET_PA_DEG = 270.0
ZODI_KNOTS_NM = (400.0, 700.0)
BAND_WIDTH_NM = 1.0

pytestmark = [
    pytest.mark.slow(
        reason="ten renders of a 256 square scene operator, about a minute"
    ),
    pytest.mark.float64_only(reason="cross-code reference values at 0.1 percent"),
]


def _read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@cache
def _inputs(star):
    """The frozen inputs of one star, by quantity."""
    return {
        r["quantity"]: float(r["value"])
        for r in _read("etc_cross_code_inputs.csv")
        if r["star"] == star
    }


@cache
def _coronagraph():
    return yippy.open_yip(YIP).prepare().with_scene_operator()


def _scene(w, scale, lod_wb, separation_lod, *, disk, diameter_lod):
    """Workbook-flux star, planet, zodi and (optionally) exozodi at a separation."""
    dist = w["hpic_dist_pc"]
    sep_arcsec = separation_lod * scale
    rescale = (lod_wb / scale) ** 2
    star = FlatStar(
        flux_phot_per_nm_m2=w["F_star"] * 1e4,
        fixed_diameter_arcsec=diameter_lod * scale,
    )
    contrast = w["F_p"] / w["F_star"]
    planet = Planet(
        jnp.ones(1),
        GridPhysicalModel(
            jnp.asarray(ZODI_KNOTS_NM),
            jnp.array([0.0, 90.0, 180.0]),
            jnp.full((1, 2, 3), contrast),
        ),
    )
    zodi = PrecomputedZodi(
        jnp.asarray(ZODI_KNOTS_NM),
        jnp.full(2, w["F_zodi"] * 1e4 / arcsec2rad**2 * rescale),
    )
    exozodi = None
    if disk:
        unit = AYOExozodi(level_zodis=w["nzodis"])
        base = unit.photon_radiance_at(
            jnp.array([w["lambda_nm"]]),
            0.0,
            jnp.asarray(-sep_arcsec),
            jnp.asarray(0.0),
            star=star,
            dist_pc=dist,
            inclination_deg=0.0,
            position_angle_deg=0.0,
        ).ravel()[0]
        target = w["F_exozodi"] * 1e4 / arcsec2rad**2 * rescale
        exozodi = AYOExozodi(level_zodis=w["nzodis"], flux_scale=target / base)
    return Scene.from_classical(
        star,
        (planet,),
        star_mass_Msun=w["hpic_mass_Msun"],
        planet_mass_Msun=3e-6,
        dist_pc=dist,
        epoch=Epoch(2451545.0),
        ra_deg=100.0,
        dec_deg=-20.0,
        a_AU=jnp.array([sep_arcsec * dist]),
        e=jnp.zeros(1),
        W_rad=jnp.deg2rad(PLANET_PA_DEG),
        i_rad=jnp.zeros(1),
        w_rad=jnp.zeros(1),
        M0_rad=jnp.zeros(1),
        epoch_d=0.0,
        disk=exozodi,
        local_zodi=zodi,
    )


def _render(w, scene, coro, pitch_lod, n):
    """Electrons per second per pixel of each source, on one band."""
    scale = float(coro.frame.lod_to_arcsec(w["lambda_nm"]))
    detector = Detector(
        pixel_scale_arcsec=pitch_lod * scale, shape=(n, n), qe=w["QE"] * w["dQE"]
    )
    observatory = Observatory(
        Telescope(
            SimplePupil(
                circumscribed_diameter_m=float(coro.frame.diameter_m),
                collecting_area_m2=w["A"] / 1e4,
            )
        ),
        (
            Instrument(
                "imager",
                attenuating_elements=(ConstantThroughput(w["T_optical"]),),
                coronagraph=coro,
                detector=detector,
            ),
        ),
        None,
    )
    # Both codes evaluate at the band centre and multiply by the bandwidth, so the
    # render is a narrow band about the centre and the rates are scaled by
    # the workbook bandwidth over the rendered width.
    band = Band(w["lambda_nm"] - BAND_WIDTH_NM / 2, w["lambda_nm"] + BAND_WIDTH_NM / 2)
    exposure = cp.build_exposure(
        (band,),
        epoch=scene.epoch,
        instrument="imager",
        time_d=0.0,
        roll_deg=0.0,
    )
    sampling = cp.build_sampling(
        observatory, exposure, scene=scene, order=2, field_lod=0.0
    )
    images = cp.expected(scene, observatory, exposure, sampling=sampling)
    to_workbook_band = w["dlambda_nm"] / BAND_WIDTH_NM
    return {
        name: to_workbook_band * np.asarray(getattr(images, field))[0]
        for name, field in (
            ("planet", "planet"),
            ("star", "star_leakage"),
            ("zodi", "local_zodi"),
            ("exozodi", "exozodi"),
        )
    }


def _chain(w):
    """Electrons per second per unit flux density (photons/cm2/nm/s) at the primary."""
    return w["dlambda_nm"] * w["A"] * w["T_optical"] * w["QE"] * w["dQE"]


def _geometry(star):
    w = _inputs(star)
    coro = _coronagraph()
    scale = float(coro.frame.lod_to_arcsec(w["lambda_nm"]))
    lod_wb = float(lambda_d_to_arcsec(1.0, w["lambda_nm"], w["D"]))
    return w, coro, scale, lod_wb


def _circle_radius_lod(w):
    return CIRCLE_RADIUS_INSCRIBED_LOD * w["D"] / INSCRIBED_DIAMETER_M


@cache
def _native(star):
    """AYO's geometry: circle about the planet centroid on the 0.5 lambda/D grid."""
    w, coro, scale, lod_wb = _geometry(star)
    diameter_lod = (
        2.0
        * w["hpic_R_sun"]
        * Rsun2m
        / (w["hpic_dist_pc"] * pc2m)
        * rad2arcsec
        / lod_wb
    )
    scene = _scene(w, scale, lod_wb, w["sp"], disk=True, diameter_lod=diameter_lod)
    maps = _render(w, scene, coro, NATIVE_PITCH_LOD, NATIVE_N)
    planet = maps["planet"]
    row, col = np.unravel_index(np.argmax(planet), planet.shape)
    box = planet[row - 2 : row + 3, col - 2 : col + 3]
    rows, cols = np.mgrid[row - 2 : row + 3, col - 2 : col + 3]
    centre = (
        float((rows * box).sum() / box.sum()),
        float((cols * box).sum() / box.sum()),
    )
    radius_pix = _circle_radius_lod(w) / NATIVE_PITCH_LOD
    out = {}
    for term, name in (
        ("CR_p", "planet"),
        ("CR_bs", "star"),
        ("CR_bz", "zodi"),
        ("CR_bez", "exozodi"),
    ):
        flux, _, _ = circular_aperture(
            jnp.asarray(maps[name]),
            radius_pix,
            NATIVE_PITCH_LOD,
            fixed_center=centre,
        )
        out[term] = float(flux)
    yy, xx = np.mgrid[0:NATIVE_N, 0:NATIVE_N]
    n_pix = int((np.hypot(xx - centre[1], yy - centre[0]) <= radius_pix).sum())
    out["CR_bd"] = n_pix * (
        w["det_DC"]
        + w["det_RN"] ** 2 / w["det_tread"]
        + w["det_CIC"] / w["t_photon_count"]
    )
    out["n_pix"] = n_pix
    return out


@cache
def _matched(star):
    """The reference code's geometry: read separation, no disk, 256 square."""
    w, coro, scale, lod_wb = _geometry(star)
    s = w["pyedith_s_read_lod"]
    scene = _scene(
        w, scale, lod_wb, s, disk=False, diameter_lod=w["pyedith_stellar_diameter_lod"]
    )
    maps = _render(w, scene, coro, MATCHED_PITCH_LOD, MATCHED_N)
    chain = _chain(w)
    pitch = MATCHED_PITCH_LOD
    centre = (MATCHED_N - 1) / 2.0
    half_width = core_window_half_width_pix(pitch)

    # Truncation core of the planet's own image.
    psf = maps["planet"] / (w["F_p"] * chain)
    t_core, omega = truncation_core(
        jnp.asarray(psf),
        w["psf_trunc_ratio"],
        pitch,
        half_width_pix=half_width,
    )
    # Circle of AYO's radius about the planet.
    radius_lod = _circle_radius_lod(w)
    flux, _, _ = circular_aperture(
        jnp.asarray(psf),
        radius_lod / pitch,
        pitch,
        half_width_pix=half_width,
        fixed_center=(centre, centre + s / pitch),
    )
    t_circle, omega_circle = float(flux), float(np.pi * radius_lod**2)

    # Stellar intensity: azimuthal mean about the optical axis at the separation.
    star_fraction = maps["star"] / (w["F_star"] * chain)
    radii = profile_radii(star_fraction.shape, (centre, centre))
    profile = np.asarray(
        azimuthal_mean_profile(jnp.asarray(star_fraction), (centre, centre), radii)
    )
    i_star = float(np.interp(s / pitch, radii, profile)) / pitch**2

    # Zodi sky transmission at the read pixel, per unit workbook surface brightness.
    row = MATCHED_N // 2
    col = int(np.floor(MATCHED_N // 2 + s / pitch))
    zodi_pixel = float(maps["zodi"][row, col])

    def terms(throughput, omega_lod2):
        return {
            "T_core": float(throughput),
            "omega_core": float(omega_lod2),
            "CR_p": w["F_p"] * chain * float(throughput),
            "CR_bs": w["F_star"] * chain * i_star * float(omega_lod2),
            "zodi_per_sb": float(omega_lod2) * zodi_pixel / (w["F_zodi"] * pitch**2),
        }

    return {
        "truncation": terms(t_core, omega),
        "circle": terms(t_circle, omega_circle),
    }


def _measured(case, star, term):
    if case == "native":
        return _native(star)[term]
    return _matched(star)[case][term]


def _row_id(row):
    return f"{row['case']}-{row['star'].replace(' ', '')}-{row['term']}"


def score_row(row):
    """Measure one case-table row and compare it with its reference.

    Returns the measured value, the reference it is held to (the frozen value times
    the registered expected ratio), the relative deviation and whether it is
    within the cap. The detector row is the workbook's formula on the rendered
    circle's pixel count, held to the cap in ULPs; the count itself may differ
    from the registered one by a pixel, because a circle of 9 pixels' area has a
    boundary pixel whose centre sits on its edge.
    """
    star, case, term = row["star"], row["case"], row["term"]
    reference = float(row["reference_value"])
    ratio = float(row["expected_ratio"])
    cap = float(row["cap"])
    measured = _measured(case, star, term)
    if term == "CR_bd":
        det_npix = _inputs(star)["det_npix"]
        n_pix = _native(star)["n_pix"]
        expected = reference * n_pix / det_npix
        within = abs(n_pix - round(det_npix * ratio)) <= 1 and abs(
            measured - expected
        ) <= float(ulps(int(cap), expected))
        return measured, expected, measured / expected - 1.0, within
    expected = reference * ratio
    deviation = measured / expected - 1.0
    return measured, expected, deviation, abs(deviation) <= cap


def _rows():
    params = []
    for row in _read("etc_cross_code_cases.csv"):
        marks = [
            vv.case(
                "image-radiometry",
                "cross-code-benchmark",
                reference_code=row["reference_code"],
            )
        ]
        if row["known_miss"]:
            marks.append(pytest.mark.xfail(strict=True, reason=row["known_miss"]))
        params.append(pytest.param(row, id=_row_id(row), marks=marks))
    return params


@pytest.mark.parametrize("row", _rows())
def test_cross_code(row):
    """Each count-rate term agrees with its frozen reference within its cap.

    Fails if the radiometric chain from scene photons to electrons in an aperture
    (flux scale, throughput, quantum efficiency, band, the core or circle
    estimator) departs from AYO's workbook or pyEDITH by more than the row's
    cap. The cap bounds measured over reference times the registered expected
    ratio (1 for the pyEDITH rows). Caps are never widened to pass; a row that
    misses for an explained reason is a strict xfail naming the explanation.
    """
    measured, expected, deviation, within = score_row(row)
    assert within, (
        f"{_row_id(row)}: measured {measured:.6g}, held to {expected:.6g}, "
        f"deviation {deviation:+.4%} against cap {float(row['cap']):g}"
    )
