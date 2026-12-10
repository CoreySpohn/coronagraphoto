"""Cross-code benchmark of the calculator against AYO, EBS, EXOSIMS and pyEDITH.

The scored cells are the rows of ``data/etc_cross_code_cases.csv``. Each row
holds a frozen reference value, the code and cell or commit it came from, its
kind, the cap and the basis of the cap. The inputs of each star (workbook cells,
catalog values and the zodi flux pyEDITH computed) are frozen in
``data/etc_cross_code_inputs.csv``; neither code is imported and no workbook is
read.

The workbook (``ETC_cal_detect.xlsx``, in pyEDITH's tests/validation_tests_battery
at commit 37bc263) holds five stars at two bands (500 nm, 100 nm wide, and 1000 nm,
200 nm wide), each with an AYO, an EBS and an EXOSIMS column. Four families score one
yield package:

* ``ayo``: the AYO workbook's geometry, the exozodi disk and a circle of 0.7
  lambda/D of the inscribed diameter about the planet, against workbook cells
  D52 to D55. The calculator's aperture route (``aperture_response``,
  ``aperture_record``, ``aperture_rates``) integrates each source over the
  circle with exact pixel overlaps; it never forms a detector image, because
  point-sample estimators must not read pixel-integrated images.
* ``ebs`` and ``exosims``: the same aperture route fed that column's own inputs
  (flux, planet contrast, zodi, exozodi surface brightness at the planet, separation,
  hardware), against that column's cells. The exozodi is the column's printed surface
  brightness as a flat disk. The AYO, EBS and EXOSIMS apertures differ, so these rows
  measure the spread of the codes' conventions as well as this calculator.
* ``ayo``, ``ebs`` and ``exosims`` also score the detector rate (dark and clock-induced
  charge over the circle's detector pixels at the printed frame time), the speckle
  floor (0.029 of the leakage), the frame time (one over 6.73 times the aperture
  electron rate per pixel, pyEDITH's convention) and the exposure time. The time is
  ``optixstuff.exposure_time`` for AYO (planet and twice the background variance) and
  the EXOSIMS detection equation for EBS and EXOSIMS (background variance only), from
  the route's rates; the workbook's printed companion stray-light rate is added as a
  background and is not scored.
* ``truncation``: pyEDITH's geometry, a 256 by 256 detector at 0.25 lambda/D
  pixels, the planet at the pixel pyEDITH reads for each of two offset nodes of
  the coronagraph package, the truncation core of the detector image, against
  pyEDITH's frozen terms at that pixel.
* ``circle``: the same geometry with the AYO circle in place of the truncation
  core. Its core throughput is held to a direct integral of the same package
  data (code verification, not cross-code); its starlight and zodi are held to
  pyEDITH.

Caps are registered in the case table before a row is scored and are never tuned to
a residual (see the ``cap_basis`` column). The solution-verification tests check the
route against a direct fine-pitch integral at four pitches with the observed order;
the control tests check the disk route against the local zodi for one flat radiance
and the planet's orientation.

The package frame is 8 m; the workbook's lambda/D is at 7.87 m. Positions,
pixel pitch and stellar diameter are therefore stated in lambda/D and rendered at
the package's own lambda/D, and the zodi radiances are rescaled by the ratio of
the two squared scales, so that photons per lambda/D squared match the workbook.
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
from optixstuff import (
    ConstantThroughput,
    Detector,
    Instrument,
    Observatory,
    PostProcessing,
    Rates,
    SimplePupil,
    Telescope,
    exposure_time,
)
from optixstuff.apertures import Circular
from optixstuff.exposure import FramePlan
from optixstuff.grids import Image, Measure
from optixstuff.performance import (
    azimuthal_mean_profile,
    circular_aperture,
    core_window_half_width_pix,
    profile_radii,
    truncation_core,
)
from optixstuff.spectral import Band
from skyscapes import PrecomputedZodi
from skyscapes.disk import AbstractDisk, AYOExozodi
from skyscapes.physical_model import GridPhysicalModel
from skyscapes.scene import FlatStar, Planet, Scene

import coronagraphoto as cp

DATA = Path(__file__).parent / "data"
YIP = "usort_offaxis_ovc"
NATIVE_N, NATIVE_PITCH_LOD = 128, 0.5
# The aperture route's detector: its pixel-limited bias falls as the pitch squared.
ROUTE_N, ROUTE_PITCH_LOD = 256, 0.0625
ROUTE_ANGLES = 16
MATCHED_N, MATCHED_PITCH_LOD = 256, 0.25
# The workbook's circle: 0.7 lambda/D of the 6.5 m inscribed diameter, at the
# workbook's 7.87 m lambda/D.
CIRCLE_RADIUS_INSCRIBED_LOD = 0.7
INSCRIBED_DIAMETER_M = 6.5
# The planet sits at +x on the detector for position angle 270 degrees at roll 0.
PLANET_PA_DEG = 270.0
# Knots of the zodi and planet tables: the band centre minus 100 nm and plus 200 nm.
ZODI_KNOTS_OFFSET_NM = (-100.0, 200.0)
SPECKLE_FRACTION = 0.029  # every workbook column's noise floor over its leakage rate
PHOTON_COUNT_DIVISOR = 6.73  # pyEDITH's frame time: 1 / (6.73 * electrons/s/pixel)
BACKGROUND_FACTOR = 2.0  # AYO's variance factor on the background
BAND_WIDTH_NM = 1.0
EXOZODI_LAW_REL = 1e-5  # ten times the residuals of the five stars, at most 1e-6

pytestmark = [
    pytest.mark.slow(
        reason=(
            "pitch ladders on five stars down to 0.0625 lambda/D compile the "
            "aperture programs at four detector sizes (about 3 GB), and the "
            "mutant rows render each star again: 142 s for the module"
        )
    ),
    pytest.mark.float64_only(reason="cross-code reference values at 0.1 percent"),
]


def _read(name):
    with (DATA / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@cache
def _inputs(star, band=500.0, code="AYO"):
    """The frozen inputs of one workbook column (star, band, code), by quantity.

    Rows with no code are catalog values of the star and apply to every column.
    """
    return {
        r["quantity"]: float(r["value"])
        for r in _read("etc_cross_code_inputs.csv")
        if r["star"] == star
        and (not r["code"] or (float(r["band_nm"]), r["code"]) == (band, code))
    }


@cache
def _coronagraph():
    return yippy.open_yip(YIP).prepare().with_scene_operator()


class _FlatDisk(AbstractDisk):
    """A disk of one constant photon radiance, the control for the exozodi route.

    Attributes:
        radiance: Photons per second per square metre per nm per steradian.
        flux_scale: Dimensionless factor on the radiance.
    """

    radiance: float
    flux_scale: float = 1.0

    def _photon_radiance_at(
        self,
        wavelength_nm,
        time_d,
        east_arcsec,
        north_arcsec,
        *,
        star,
        dist_pc,
        inclination_deg,
        position_angle_deg,
    ):
        wave = jnp.asarray(wavelength_nm)
        sky = jnp.broadcast_shapes(jnp.shape(east_arcsec), jnp.shape(north_arcsec))
        return jnp.full(wave.shape + sky, self.radiance)


def _scene(w, scale, lod_wb, separation_lod, *, disk, diameter_lod):
    """Workbook-flux star, planet, zodi and (optionally) exozodi at a separation.

    ``disk`` is False for none, True for the analytic exozodi scaled to the
    workbook's exozodi flux at the planet, ``"flat"`` for a constant
    radiance equal to the local zodi's, or ``"printed"`` for a constant
    radiance equal to the workbook column's printed exozodi surface brightness.
    """
    dist = w["hpic_dist_pc"]
    sep_arcsec = separation_lod * scale
    rescale = (lod_wb / scale) ** 2
    star = FlatStar(
        flux_phot_per_nm_m2=w["F_star"] * 1e4,
        fixed_diameter_arcsec=diameter_lod * scale,
    )
    contrast = w["F_p"] / w["F_star"]
    knots = jnp.asarray([w["lambda_nm"] + o for o in ZODI_KNOTS_OFFSET_NM])
    planet = Planet(
        jnp.ones(1),
        GridPhysicalModel(
            knots,
            jnp.array([0.0, 90.0, 180.0]),
            jnp.full((1, 2, 3), contrast),
        ),
    )
    zodi = PrecomputedZodi(
        knots,
        jnp.full(2, w["F_zodi"] * 1e4 / arcsec2rad**2 * rescale),
    )
    exozodi = None
    if disk == "flat":
        exozodi = _FlatDisk(w["F_zodi"] * 1e4 / arcsec2rad**2 * rescale)
    elif disk == "printed":
        exozodi = _FlatDisk(w["F_exozodi"] * 1e4 / arcsec2rad**2 * rescale)
    elif disk:
        # The law carries the host star's flux and colour, so the library's own
        # normalisation serves every star; no per-star factor is fitted.
        exozodi = AYOExozodi(level_zodis=w["nzodis"])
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


def _hardware(w, coro, pitch_lod, n):
    """The one-instrument observatory of a star: workbook area, throughput, QE."""
    scale = float(coro.frame.lod_to_arcsec(w["lambda_nm"]))
    detector = Detector(
        pixel_scale_arcsec=pitch_lod * scale, shape=(n, n), qe=w["QE"] * w["dQE"]
    )
    return Observatory(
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


def _event(w, scene, observatory):
    """The exposure and sampling of one narrow band about the band centre.

    Both codes evaluate at the band centre and multiply by the bandwidth, so the
    render is a narrow band about the centre and the rates are scaled by the
    workbook bandwidth over the rendered width.
    """
    band = Band(w["lambda_nm"] - BAND_WIDTH_NM / 2, w["lambda_nm"] + BAND_WIDTH_NM / 2)
    exposure = cp.build_exposure(
        (band,), epoch=scene.epoch, instrument="imager", time_d=0.0, roll_deg=0.0
    )
    sampling = cp.build_sampling(
        observatory, exposure, scene=scene, order=2, field_lod=0.0
    )
    return exposure, sampling


def _render(w, scene, coro, pitch_lod, n):
    """Electrons per second per pixel of each source, on one band."""
    observatory = _hardware(w, coro, pitch_lod, n)
    exposure, sampling = _event(w, scene, observatory)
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


def _geometry(star, band=500.0, code="AYO"):
    w = _inputs(star, band, code)
    coro = _coronagraph()
    scale = float(coro.frame.lod_to_arcsec(w["lambda_nm"]))
    lod_wb = float(lambda_d_to_arcsec(1.0, w["lambda_nm"], w["D"]))
    return w, coro, scale, lod_wb


def _circle_radius_lod(w):
    return CIRCLE_RADIUS_INSCRIBED_LOD * w["D"] / INSCRIBED_DIAMETER_M


def _diameter_lod(w, lod_wb):
    """Stellar diameter in workbook lambda/D, from catalog radius and distance."""
    return (
        2.0
        * w["hpic_R_sun"]
        * Rsun2m
        / (w["hpic_dist_pc"] * pc2m)
        * rad2arcsec
        / lod_wb
    )


MUTANTS = ("shifted_centre", "qe_x2", "throughput_p1", "separation_p1", "zodi_p1")


def _mutated(w, mutant):
    """Inputs of a deliberately wrong calculator setup, and its position offsets.

    ``qe_x2`` doubles the quantum efficiency up to the detector's bound of one
    (a factor of 1.48 for the workbook's 0.675).

    Returns the changed inputs, the factor on the separation (of the scene and
    of the aperture centre) and the offset of the aperture centre from the
    planet, in lambda/D.
    """
    w = dict(w)
    sep_factor, centre_shift = 1.0, 0.0
    if mutant == "qe_x2":
        # The detector bounds QE at one, so the doubled efficiency is capped there.
        w["QE"] = min(1.0 / w["dQE"], 2.0 * w["QE"])
    elif mutant == "throughput_p1":
        w["T_optical"] *= 1.01
    elif mutant == "zodi_p1":
        w["F_zodi"] *= 1.01
        w["nzodis"] *= 1.01
    elif mutant == "separation_p1":
        sep_factor = 1.01
    elif mutant == "shifted_centre":
        centre_shift = 0.5
    elif mutant:
        raise ValueError(mutant)
    return w, sep_factor, centre_shift


@cache
def _route(star, pitch, n, sep_lod, disk=True, mutant="", band=500.0, code="AYO"):
    """Count rates of one star from the aperture route, in electrons per second.

    The route integrates each source over the circle with exact pixel overlaps
    and no detector sampling of the scene operator. The scene has the planet at
    ``sep_lod`` and the aperture is centred on it; ``mutant`` names a deliberate
    defect. Returns the four rates, the pixel count of the circle and the
    planet's throughput (the fraction of the planet's stellar-flux-normalised
    PSF inside the circle).
    """
    w, coro, scale, lod_wb = _geometry(star, band, code)
    w, sep_factor, centre_shift = _mutated(w, mutant)
    scene = _scene(
        w,
        scale,
        lod_wb,
        sep_lod * sep_factor,
        disk=disk,
        diameter_lod=_diameter_lod(w, lod_wb),
    )
    observatory = _hardware(w, coro, pitch, n)
    exposure, sampling = _event(w, scene, observatory)
    read = (sep_lod * sep_factor + centre_shift) * scale
    response = cp.aperture_response(
        observatory.select("imager"),
        sampling.quadrature,
        rule=Circular(_circle_radius_lod(w), centre="source"),
        n_separations=2,
        n_angles=ROUTE_ANGLES,
        max_separation_arcsec=read,
    )
    record = cp.aperture_record(
        scene, observatory, exposure, response, sampling=sampling
    )
    # Position angle 270 deg at roll 0 puts the planet at +x, which is west
    # of the star on the sky: the east offset of the read is negative.
    rates = cp.aperture_rates(
        record,
        -read,
        0.0,
        contrast=w["F_p"] / w["F_star"],
        time_d=0.0,
    )
    weights = np.asarray(sampling.quadrature.weights_nm)
    band = w["dlambda_nm"] / BAND_WIDTH_NM * w["QE"] * w["dQE"]

    def total(rate):
        return float((np.asarray(rate) * weights).sum() * band)

    out = {
        "CR_p": total(rates.planet),
        "CR_bs": total(rates.star_leakage),
        "CR_bz": total(rates.local_zodi),
        "CR_bez": total(rates.exozodi),
        "n_pix": float(np.asarray(rates.n_pix).ravel()[0]),
    }
    out["T_p"] = out["CR_p"] / (w["F_p"] * _chain(w))
    return out


@cache
def _native_image(star):
    """The circle sum on a pixel-integrated detector image at the workbook pitch."""
    w, coro, scale, lod_wb = _geometry(star)
    scene = _scene(
        w, scale, lod_wb, w["sp"], disk=True, diameter_lod=_diameter_lod(w, lod_wb)
    )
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
    return out


def _check_orientation(planet, sep_lod, pitch_lod, n):
    """Fail with a diagnosis if the planet image does not peak where it should.

    The planet is at +x, ``sep_lod`` from the centre of the detector, for
    position angle 270 degrees at roll 0. A sign or orientation change in the
    scene, the sampling or the detector makes it peak elsewhere.
    """
    row, col = np.unravel_index(np.argmax(planet), planet.shape)
    centre = (n - 1) / 2.0
    expected_col = centre + sep_lod / pitch_lod
    assert abs(row - centre) <= 1.0 and abs(col - expected_col) <= 1.5, (
        f"planet peaks at (row {row}, column {col}), expected column "
        f"{expected_col:.1f} on row {centre:.1f}: "
        + (
            "mirrored in x"
            if abs(col - (2 * centre - expected_col)) <= 1.5
            else "moved"
        )
    )


@cache
def _matched(star, sep_lod, mutant=""):
    """The reference code's terms at one separation, on a 256 square at 0.25 lambda/D.

    The sky terms are the rendered image's pixel at the planet times the core
    area, the reference code's reading; the exozodi is the AYO law's disk. The
    detector rate and the exposure time use the reference run's detector pixel
    count and frame time (the workbook's) and its time equation (planet plus
    twice the background variance, noise floor 0.029 of the leakage, no stray
    light).
    """
    w, coro, scale, lod_wb = _geometry(star)
    # pyEDITH computes its own local zodi; its flux is the input of these rows.
    w, sep_factor, centre_shift = _mutated(w | {"F_zodi": w["pyedith_F_zodi"]}, mutant)
    s = sep_lod * sep_factor
    scene = _scene(
        w, scale, lod_wb, s, disk=True, diameter_lod=_diameter_lod(w, lod_wb)
    )
    maps = _render(w, scene, coro, MATCHED_PITCH_LOD, MATCHED_N)
    _check_orientation(maps["planet"], s, MATCHED_PITCH_LOD, MATCHED_N)
    chain = _chain(w)
    pitch = MATCHED_PITCH_LOD
    centre = (MATCHED_N - 1) / 2.0
    half_width = core_window_half_width_pix(pitch)

    psf = maps["planet"] / (w["F_p"] * chain)
    t_core, omega = truncation_core(
        jnp.asarray(psf),
        w["psf_trunc_ratio"],
        pitch,
        half_width_pix=half_width,
    )
    radius_lod = _circle_radius_lod(w)
    flux, _, _ = circular_aperture(
        jnp.asarray(psf),
        radius_lod / pitch,
        pitch,
        half_width_pix=half_width,
        fixed_center=(centre, centre + (s + centre_shift) / pitch),
    )
    t_circle, omega_circle = float(flux), float(np.pi * radius_lod**2)

    star_fraction = maps["star"] / (w["F_star"] * chain)
    radii = profile_radii(star_fraction.shape, (centre, centre))
    profile = np.asarray(
        azimuthal_mean_profile(jnp.asarray(star_fraction), (centre, centre), radii)
    )
    i_star = float(np.interp(s / pitch, radii, profile)) / pitch**2

    row = MATCHED_N // 2
    col = int(np.floor(MATCHED_N // 2 + s / pitch))
    zodi_pixel = float(maps["zodi"][row, col])
    exozodi_pixel = float(maps["exozodi"][row, col])
    detector = _detector(w)
    frame = w["t_photon_count"]

    def terms(throughput, omega_lod2):
        rates = {
            "CR_p": w["F_p"] * chain * float(throughput),
            "CR_bs": w["F_star"] * chain * i_star * float(omega_lod2),
            "CR_bz": float(omega_lod2) * zodi_pixel / pitch**2,
            "CR_bez": float(omega_lod2) * exozodi_pixel / pitch**2,
        }
        record = _rates_record(w, rates, w["det_npix"], 0.0)
        bd = _detector_rate(detector, record, frame)
        return rates | {
            "T_core": float(throughput),
            "omega_core": float(omega_lod2),
            "CR_bd": bd,
            "t_science": _exposure_time_s(
                w, "AYO", record, detector, rates, bd, frame
            ),
        }

    return {
        "truncation": terms(t_core, omega),
        "circle": terms(t_circle, omega_circle),
    }


def _detector(w):
    """The workbook column's detector: dark current, clock-induced charge, read noise.

    The route's rates are electrons already (quantum efficiency applied), so the
    detector's own yield is one.
    """
    return Detector(
        pixel_scale_arcsec=w["det_pixscale"] / 1e3,
        shape=(8, 8),
        qe=1.0,
        dark_current_e_per_pixel_s=w["det_DC"],
        clock_induced_charge_e_per_pixel_frame=w["det_CIC"],
        read_noise_e_rms=w["det_RN"],
    )


def _rates_record(w, rates, n_pix, stray):
    """One aperture's band-integrated electron rates as an optixstuff record."""
    half = w["dlambda_nm"] / 2.0
    bands = (Band(w["lambda_nm"] - half, w["lambda_nm"] + half),)

    def one(value):
        return jnp.asarray([value])

    return Rates(
        bands,
        "electron",
        planet=one(rates["CR_p"]),
        star_leakage=one(rates["CR_bs"]),
        local_zodi=one(rates["CR_bz"]),
        exozodi=one(rates["CR_bez"]),
        field_sources=one(stray),
        n_pix=n_pix,
    )


def _detector_rate(detector, record, frame_time_s):
    """Dark current plus clock-induced charge over the aperture, in electrons/s."""
    quiet = Rates(
        record.bands,
        "electron",
        planet=jnp.zeros(1),
        n_pix=record.n_pix,
    )
    mean, _ = detector.mean_and_variance(quiet, FramePlan(frame_time_s, 1.0))
    return float(mean[0]) / frame_time_s


def _exposure_time_s(w, code, record, detector, rates, bd, frame_time_s):
    """Seconds to the workbook's S/N: the equation of the workbook column's code.

    AYO's column uses planet plus twice the background variance, which
    ``optixstuff.exposure_time`` expresses with a background factor of two. EBS
    and EXOSIMS use the detection equation, background variance only, which the
    calculator does not express, so it is written from the same rates.
    """
    snr = w["SNR"]
    leakage = rates["CR_bs"]
    if code == "AYO":
        result = exposure_time(
            record,
            detector,
            snr,
            frame_time_s=frame_time_s,
            post_processing=PostProcessing(
                speckle_residual_fraction=SPECKLE_FRACTION,
                background_variance_factor=BACKGROUND_FACTOR,
            ),
        )
        return float(result.time_s[0])
    background = (
        leakage + rates["CR_bz"] + rates["CR_bez"] + w.get("CR_bstray", 0.0) + bd
    )
    floor = SPECKLE_FRACTION * leakage
    return snr**2 * background / (rates["CR_p"] ** 2 - (snr * floor) ** 2)


@cache
def _column_terms(star, band, code):
    """Rates, detector rate, floor, frame time and exposure time of one column."""
    w = _inputs(star, band, code)
    disk = True if code == "AYO" else "printed"
    rates = _route(star, ROUTE_PITCH_LOD, ROUTE_N, w["sp"], disk, "", band, code)
    lod_mas = float(lambda_d_to_arcsec(1.0, w["lambda_nm"], w["D"])) * 1e3
    pixel_lod = w["det_pixscale"] / lod_mas
    n_pix = np.pi * _circle_radius_lod(w) ** 2 / pixel_lod**2
    stray = w.get("CR_bstray", 0.0)
    record = _rates_record(w, rates, n_pix, stray)
    total = sum(rates[k] for k in ("CR_p", "CR_bs", "CR_bz", "CR_bez")) + stray
    detector = _detector(w)
    frame = w["t_photon_count"]
    bd = _detector_rate(detector, record, frame)
    return {
        "CR_p": rates["CR_p"],
        "CR_bs": rates["CR_bs"],
        "CR_bz": rates["CR_bz"],
        "CR_bez": rates["CR_bez"],
        "CR_bd": bd,
        "CR_NF": SPECKLE_FRACTION * rates["CR_bs"],
        "t_frame": n_pix / (PHOTON_COUNT_DIVISOR * total),
        "t_science": _exposure_time_s(w, code, record, detector, rates, bd, frame),
    }


def _measured(row, mutant=""):
    case, star, term = row["case"], row["star"], row["term"]
    if case in ("ayo", "ebs", "exosims"):
        code, band = row["reference_code"], float(row["band_nm"] or 500.0)
        if term in ("CR_p", "CR_bs", "CR_bz", "CR_bez") and (band, code) == (
            500.0,
            "AYO",
        ):
            sep = _inputs(star)["sp"]
            return _route(star, ROUTE_PITCH_LOD, ROUTE_N, sep, True, mutant)[term]
        assert not mutant, "mutants are defined for the 500 nm AYO rates only"
        return _column_terms(star, band, code)[term]
    return _matched(star, float(row["sep_lod"]), mutant)[case][term]


def _row_id(row):
    point = f"-{row['point']}" if row["point"] else ""
    band = f"-{row['band_nm']}nm" if row["band_nm"] else ""
    return f"{row['case']}-{row['star'].replace(' ', '')}{point}-{row['term']}{band}"


def score_row(row, mutant=""):
    """Measure one case-table row and compare it with its frozen reference.

    Returns the measured value, the reference, the relative deviation and
    whether it is within the row's cap. ``mutant`` names a deliberate defect of
    the calculator setup (see ``MUTANTS``) to measure instead.
    """
    reference = float(row["reference_value"])
    measured = _measured(row, mutant)
    deviation = measured / reference - 1.0
    return measured, reference, deviation, abs(deviation) <= float(row["cap"])


def _rows(selector=lambda row: True):
    params = []
    for row in _read("etc_cross_code_cases.csv"):
        if not selector(row):
            continue
        if row["kind"] == "cross-code-benchmark":
            mark = vv.case(
                "image-radiometry",
                "cross-code-benchmark",
                reference_code=row["reference_code"],
            )
        else:
            mark = vv.case("image-radiometry", row["kind"])
        marks = [mark]
        if row["known_miss"]:
            marks.append(pytest.mark.xfail(strict=True, reason=row["known_miss"]))
        params.append(pytest.param(row, id=_row_id(row), marks=marks))
    return params


@pytest.mark.parametrize("row", _rows())
def test_cross_code(row):
    """Each count-rate term agrees with its frozen reference within its cap.

    Fails if the radiometric chain from scene photons to electrons in an aperture
    (flux scale, throughput, quantum efficiency, band, the aperture or core
    estimator) departs from the reference by more than the row's cap. The cap
    bounds measured over reference minus one. A row that misses for an
    explained reason is a strict xfail naming the explanation; caps are never
    widened to pass. Rows of kind code-verification hold a term to a
    value computed from the same yippy data and are not cross-code evidence.
    """
    measured, reference, deviation, within = score_row(row)
    assert within, (
        f"{_row_id(row)}: measured {measured:.6g}, reference {reference:.6g}, "
        f"deviation {deviation:+.4%} against cap {float(row['cap']):g}"
    )


def _mutation_rows():
    return _rows(lambda row: row["cap_basis"].startswith("mutation"))


@pytest.mark.parametrize("row", _mutation_rows())
def test_cap_fails_its_mutants(row):
    """A cap labelled mutation fails every mutant named in its row.

    Fails if a deliberately wrong calculator setup (shifted aperture centre,
    doubled quantum efficiency, throughput or zodi flux raised one percent,
    separation raised one percent) stays within the cap the row claims to
    guard with, so the cap would not notice that defect.
    """
    for mutant in row["mutants"].split(";"):
        measured, reference, deviation, within = score_row(row, mutant)
        assert not within, (
            f"{_row_id(row)}: mutant {mutant} gives {measured:.6g} against "
            f"{reference:.6g} ({deviation:+.4%}), inside cap {float(row['cap']):g}"
        )


ROUTE_STARS = tuple(
    dict.fromkeys(r["star"] for r in _read("etc_cross_code_inputs.csv"))
)
LADDER_PITCHES_LOD = (0.5, 0.25, 0.125, 0.0625)
FIELD_LOD = 16.0


def _observed_order(values):
    """Observed convergence order from three levels of halved pitch, or None."""
    d_coarse = values[0] - values[1]
    d_fine = values[1] - values[2]
    if d_coarse * d_fine <= 0.0:
        return None
    return float(np.log2(d_coarse / d_fine))


def _extrapolate(values, order):
    return values[-1] + (values[-1] - values[-2]) / (2.0**order - 1.0)


@cache
def _direct_throughput(star, pitch):
    """Fraction of the planet's PSF inside the circle, by direct sum on a fine grid."""
    w, coro, scale, _ = _geometry(star)
    sep = w["sp"]
    n = round(2.0 * 10.0 / pitch)
    grid = Detector(pixel_scale_arcsec=pitch * scale, shape=(n, n), qe=1.0).grid
    grid = grid.to_lod(w["lambda_nm"], coro.frame)
    image = coro.source_psfs(
        w["lambda_nm"], jnp.array([sep]), jnp.array([0.0]), grid=grid
    ).image
    ones = Image(jnp.ones(grid.shape), grid, (), Measure.integral(), "unit")
    rule = Circular(_circle_radius_lod(w), centre="source")
    weights = np.asarray(rule.weights(ones, (sep, 0.0)))
    return float((np.asarray(image.data)[0] * weights).sum())


@vv.case("image-radiometry", "solution-verification")
@pytest.mark.parametrize("star", ROUTE_STARS)
def test_route_converges_to_the_direct_integral(star):
    """The aperture route converges at second order to the direct integral.

    Fails if the route's throughput stops converging at the order of its
    pixel sampling, or its extrapolated limit leaves the extrapolated limit of
    a direct sum of the planet's PSF over the circle on a fine grid by more than
    0.05 percent; or if the star leakage or the exozodi, held at the finest
    pitch, is more than half a percent from its limit at the observed order
    (order bounded to one and two). The local zodi is smooth and is held to
    change by less than 0.3 percent over the ladder.
    """
    sep = _inputs(star)["sp"]
    ladder = {
        p: _route(star, p, round(FIELD_LOD / p), sep, True) for p in LADDER_PITCHES_LOD
    }
    throughput = [ladder[p]["T_p"] for p in LADDER_PITCHES_LOD]
    orders = [_observed_order(throughput[i : i + 3]) for i in (0, 1)]
    assert all(o is not None and 1.6 <= o <= 2.4 for o in orders), (
        f"route throughput orders {orders}, expected about 2"
    )
    limit = _extrapolate(throughput, orders[-1])
    direct = [_direct_throughput(star, p) for p in (0.25, 0.125, 0.0625)]
    direct_order = _observed_order(direct)
    assert direct_order is not None and 1.6 <= direct_order <= 2.4
    direct_limit = _extrapolate(direct, direct_order)
    assert abs(limit / direct_limit - 1.0) < 5e-4, (
        f"route limit {limit:.6g}, direct limit {direct_limit:.6g}"
    )
    for term in ("CR_bs", "CR_bez"):
        values = [ladder[p][term] for p in LADDER_PITCHES_LOD]
        order = _observed_order(values[1:])
        order = 1.0 if order is None else min(max(order, 1.0), 2.0)
        bias = (values[-1] - values[-2]) / (2.0**order - 1.0) / values[-1]
        assert abs(bias) < 5e-3, f"{term}: finest-pitch bias {bias:+.4%}"
    zodi = np.array([ladder[p]["CR_bz"] for p in LADDER_PITCHES_LOD])
    assert np.ptp(zodi) / zodi[-1] < 3e-3


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("star", ROUTE_STARS)
def test_circle_pixel_count(star):
    """The route's pixel count of the circle is its area over the pixel area.

    Fails if the aperture weights lose or double count a pixel, or the circle
    radius or the pixel pitch is misread: the count times the pixel area must
    equal the circle's area to 0.01 percent.
    """
    w = _inputs(star)
    out = _route(star, ROUTE_PITCH_LOD, ROUTE_N, w["sp"], True)
    area = np.pi * _circle_radius_lod(w) ** 2
    assert abs(out["n_pix"] * ROUTE_PITCH_LOD**2 / area - 1.0) < 1e-4


@vv.case("image-radiometry", "code-verification")
def test_planet_peaks_at_the_expected_pixel():
    """The planet image peaks where the position angle puts it.

    Fails with a diagnosis if a sign or orientation change in the scene, the
    sampling or the detector moves the planet: position angle 270 degrees at
    roll 0 puts it at +x, at the workbook separation from the centre.
    """
    star = ROUTE_STARS[0]
    w, coro, scale, lod_wb = _geometry(star)
    scene = _scene(w, scale, lod_wb, w["sp"], disk=False, diameter_lod=0.0)
    maps = _render(w, scene, coro, NATIVE_PITCH_LOD, NATIVE_N)
    _check_orientation(maps["planet"], w["sp"], NATIVE_PITCH_LOD, NATIVE_N)
    with pytest.raises(AssertionError, match="mirrored in x"):
        _check_orientation(maps["planet"][:, ::-1], w["sp"], NATIVE_PITCH_LOD, NATIVE_N)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.xfail(
    strict=True,
    reason=(
        "a point-sample circle estimator on a pixel-integrated detector image at "
        "0.5 lambda/D pitch reads the planet 3.1 percent below the aperture route "
        "(which integrates with exact overlaps); the estimator contract is that "
        "point-sample estimators must not read pixel-integrated images"
    ),
)
def test_point_sample_estimator_on_pixel_integrated_image():
    """A point-sample estimator on a pixel-integrated image matches the route.

    Fails if the circle sum of the pixel-integrated planet image at the
    workbook's pitch departs from the aperture route by more than 0.5 percent.
    It does, so the row is a strict xfail that documents why the scored rows
    use the route and not detector images.
    """
    star = ROUTE_STARS[0]
    image = _native_image(star)["CR_p"]
    route = _route(star, ROUTE_PITCH_LOD, ROUTE_N, _inputs(star)["sp"], True)["CR_p"]
    assert abs(image / route - 1.0) < 5e-3


_FLAT_REASON = (
    "the disk route reads {gap:.1f} percent below the local-zodi route for the "
    "same flat radiance: the control ratio is {ratio:.3f}, not one"
)
_FLAT_RATIOS = {
    "HIP 32439": 0.9207,
    "HIP 77052": 0.9605,
    "HIP 79672": 0.9218,
    "HIP 26779": 0.9569,
    "HIP 113283": 0.9590,
}


def _flat_params():
    params = []
    for star, ratio in _FLAT_RATIOS.items():
        reason = _FLAT_REASON.format(gap=100.0 * (1.0 - ratio), ratio=ratio)
        params.append(
            pytest.param(star, marks=pytest.mark.xfail(strict=True, reason=reason))
        )
    return params


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("star", _flat_params())
def test_flat_disk_matches_local_zodi(star):
    """A flat disk and the local zodi of equal radiance give equal count rates.

    Fails if the disk route and the local-zodi route differ by more than 0.5
    percent for one constant radiance: both integrate the same sky radiance
    through the same coronagraph over the same aperture, so the ratio of the
    exozodi to the local-zodi rate must be one, the ratio of the radiances.
    Until it is one, a shortfall of the exozodi against a reference cannot be
    attributed to that reference's radial law.
    """
    out = _route(star, ROUTE_PITCH_LOD, ROUTE_N, _inputs(star)["sp"], "flat")
    assert abs(out["CR_bez"] / out["CR_bz"] - 1.0) < 5e-3


def _exozodi_law_over_workbook(star, band=500.0):
    """The analytic law at the planet over the AYO column's exozodi cell, one star."""
    w, _, scale, lod_wb = _geometry(star, band)
    scene = _scene(
        w, scale, lod_wb, w["sp"], disk=True, diameter_lod=_diameter_lod(w, lod_wb)
    )
    law = scene.disk.photon_radiance_at(
        jnp.array([w["lambda_nm"]]),
        0.0,
        jnp.asarray(-w["sp"] * scale),
        jnp.asarray(0.0),
        star=scene.star,
        dist_pc=w["hpic_dist_pc"],
        inclination_deg=0.0,
        position_angle_deg=0.0,
    ).ravel()[0]
    target = w["F_exozodi"] * 1e4 / arcsec2rad**2 * (lod_wb / scale) ** 2
    return float(law / target)


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize("band", (500.0, 1000.0))
@pytest.mark.parametrize("star", ROUTE_STARS)
def test_exozodi_law_reproduces_the_workbook_without_a_fitted_factor(star, band):
    """The analytic law at its library normalisation equals the workbook's exozodi.

    Fails if, with no per-star factor, the law at the planet departs from the
    workbook's exozodi surface brightness by more than EXOZODI_LAW_REL. The
    bound is ten times the residuals of the five stars (rounding of the
    workbook's printed fluxes), so a host-flux or colour error of a thousandth
    of a percent or more fails it.
    """
    assert abs(_exozodi_law_over_workbook(star, band) - 1.0) < EXOZODI_LAW_REL


def _printed(star, band, code):
    """The workbook column's printed values by term, from the case table."""
    return {
        r["term"]: float(r["reference_value"])
        for r in _read("etc_cross_code_cases.csv")
        if r["case"] == code.lower()
        and r["star"] == star
        and float(r["band_nm"] or 500.0) == band
    }


# EXOSIMS columns at 500 nm whose printed time was left stale against the workbook's
# own formula cell: the printed time over that cell.
_STALE_TIME = {
    ("HIP 32439", 500.0, "EXOSIMS"): 1.003324,
    ("HIP 79672", 500.0, "EXOSIMS"): 1.000601,
    ("HIP 26779", 500.0, "EXOSIMS"): 1.004427,
    ("HIP 113283", 500.0, "EXOSIMS"): 0.997950,
}
_TIME_COLUMNS = [
    pytest.param(
        star,
        band,
        code,
        marks=(
            pytest.mark.xfail(
                strict=True,
                reason=(
                    "the printed EXOSIMS time at 500 nm is stale against the "
                    "workbook's own formula cell, by up to 0.4 percent"
                ),
            )
            if (star, band, code) in _STALE_TIME
            else ()
        ),
        id=f"{code}-{star.replace(' ', '')}-{band:g}nm",
    )
    for code in ("AYO", "EBS", "EXOSIMS")
    for band in (500.0, 1000.0)
    for star in ROUTE_STARS
]


@vv.case("image-radiometry", "code-verification")
@pytest.mark.parametrize(("star", "band", "code"), _TIME_COLUMNS)
def test_time_equations_reproduce_the_printed_time_from_printed_rates(star, band, code):
    """Fed the workbook's own printed rates, the time equations return its time.

    Fails if ``_exposure_time_s`` (``optixstuff.exposure_time`` with a background
    factor of two for AYO, the detection equation for EBS and EXOSIMS) departs
    from the printed science time by more than 2e-5 when it is given the
    column's printed rates, printed detector rate and printed stray-light rate.
    The bound is the rounding of seven printed figures through a squared rate.
    This checks the time equations before any rate of the calculator enters.
    """
    w = _inputs(star, band, code)
    printed = _printed(star, band, code)
    rates = {k: printed[k] for k in ("CR_p", "CR_bs", "CR_bz", "CR_bez")}
    bd = printed["CR_bd"]
    detector = Detector(
        pixel_scale_arcsec=1e-3, shape=(8, 8), qe=1.0, dark_current_e_per_pixel_s=bd
    )
    record = _rates_record(w, rates, 1.0, w.get("CR_bstray", 0.0))
    time = _exposure_time_s(w, code, record, detector, rates, bd, w["t_photon_count"])
    assert time == pytest.approx(printed["t_science"], rel=2e-5)
