"""Expected images of a band-averaged product with a scene operator.

The problem is a 256 by 256 detector, a 10 percent band, a star, three planets,
local zodi and an exozodi disk, read through a band-averaged product whose
extended sources go through the scene operator. The stored images were made by
the per-node renderer, which applies the operator once per spectral node.

Regenerate one lane's images by running ``test_expected_images_match_stored``
under that lane with ``CORONAGRAPHOTO_REGEN_GOLDEN=1``.
"""

import warnings
from dataclasses import replace
from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from conftest import (
    GaussianSceneCoronagraph,
    GridPhysicalModel,
    Planet,
    PlateauCoronagraph,
    make_path,
    make_system,
    with_instrument,
    with_zodi,
)
from hwoutils.testing import PeakUlps, stored_reference, ulps
from optixstuff import HEAD_ACCURACY, MultiBandCoronagraph
from optixstuff.coronagraph import SceneRender
from optixstuff.grids import Frame, Image, Measure, PixelGrid
from optixstuff.spectral import Band
from orbix.observatory import GeocentricObserver
from skyscapes import PrecomputedZodi
from skyscapes.disk import AYOExozodi
from skyscapes.scene import FieldGalaxies, FieldSources, FlatStar
from yippy import SceneCoronagraph, open_yip
from yippy.testing import write_synthetic_yip
from yippy.writer import yip_header

import coronagraphoto as cp
from coronagraphoto import _render as render

STORED = Path(__file__).parent / "data" / "band_scene_expected.npz"
COMPONENTS = ("planet", "star_leakage", "local_zodi", "exozodi")
BAND = Band(522.5, 577.5)

# Fraction of a component's peak for two renders made on one machine. Basis: the
# observed maximum difference of the folded render from the per-node render was
# 9.7e-16 (float64) and 4.5e-7 (float32), round-off of a reordered sum of
# twelve nodes; the bound is ten times that.
TOLERANCE = {"float64": 1e-14, "float32": 5e-6}

# Rounding operations allowed against the stored images, as a multiple of the
# component's peak times machine epsilon: 64 epsilon is 1.4e-14 (float64) and
# 7.6e-6 (float32), 15 and 17 times the macOS maxima of 9.67e-16 and 4.45e-7.
STORED_ULPS = 64

# Native table: 128 pixels of 0.25 lambda/D; detector: 256 pixels of 0.125.
_STEP, _N, _REACH, _SIGMA = 0.25, 128, 3, 0.7


def write_band_yip(path, band=BAND):
    """Write a band-averaged Gaussian YIP of one band with 16 off-axis nodes."""
    yy, xx = np.indices((_N, _N))
    xx, yy = (xx - (_N - 1) / 2) * _STEP, (yy - (_N - 1) / 2) * _STEP
    offsets = np.array(
        [(x, y) for x in range(_REACH + 1) for y in range(_REACH + 1)], dtype=float
    )
    psfs = np.array(
        [
            0.3
            * _STEP**2
            / (2 * np.pi * _SIGMA**2)
            * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * _SIGMA**2))
            for x, y in offsets
        ]
    )
    grid = PixelGrid.focal(
        _N, _STEP, Frame(0.5 * (band.low_nm + band.high_nm), 6.0, "circumscribed")
    )
    diameters = np.array([0.0, 0.1, 0.2])
    metadata = dict(
        inscribed_diameter_m=4.7,
        obscured=0.2,
        low_nm=band.low_nm,
        high_nm=band.high_nm,
        n_wavelengths=1,
        n_pointings=3,
    )
    write_synthetic_yip(
        path,
        grid=grid,
        offsets_xy_lod=offsets,
        psfs=psfs,
        stellar=(diameters, np.full((3, _N, _N), 1e-9 * _STEP**2)),
        sky=np.full((_N, _N), 0.3),
        headers=yip_header(grid, **metadata),
    )
    return str(path)


def band_scene_coronagraph(directory, band=BAND):
    """The band-averaged synthetic product of one band with its scene operator."""
    yip = write_band_yip(Path(directory) / f"yip_{band.low_nm:g}", band)
    with warnings.catch_warnings():
        # One stored wavelength under a declared band is the point of the
        # synthetic table: it stands in for a band-averaged delivery.
        warnings.filterwarnings("ignore", message="N_LAM = 1 contradicts")
        return open_yip(yip).prepare().with_scene_operator()


def field_sky():
    """Two Sersic galaxies and one point source inside the detector field."""
    parallax = [100.0, 100.0]
    galaxies = FieldGalaxies.from_galaxies(
        east_arcsec=[0.10, -0.08],
        north_arcsec=[-0.05, 0.12],
        half_light_radius_arcsec=[0.03, 0.02],
        sersic_index=[1.0, 2.0],
        axis_ratio=[1.0, 0.6],
        position_angle_deg=[0.0, 40.0],
        parallax_mas=parallax,
        spectra=[FlatStar(3e-3), FlatStar(2e-3)],
    )
    point = FieldSources.from_sources(
        east_arcsec=[-0.12],
        north_arcsec=[-0.10],
        parallax_mas=[100.0],
        spectra=[FlatStar(5e-3)],
    )
    return dict(
        field_galaxies=galaxies,
        field_sources=point,
        pm_east_mas_per_yr=0.0,
        pm_north_mas_per_yr=0.0,
    )


def band_scene_problem(directory, coronagraph=None, *, bands=(BAND,), field=False):
    """Return ``(scene, observatory, exposure, sampling)`` of the stored problem.

    ``coronagraph`` replaces the scene-operator product (it must share the
    synthetic table's grids). ``bands`` are the observed bands, and ``field``
    adds two Sersic galaxies and a point source to the scene (the host does not move).
    """
    if coronagraph is None:
        coronagraph = band_scene_coronagraph(directory)
    path = with_instrument(
        make_path(
            n=_N,
            step=_STEP,
            detector_n=256,
            detector_step=_STEP / 2,
            observer=GeocentricObserver() if field else None,
        ),
        coronagraph=coronagraph,
    )
    lod = float(coronagraph.frame.lod_to_arcsec(550.0))
    nodes = jnp.array([400.0, 500.0, 600.0, 700.0])
    contrast = jnp.broadcast_to(
        jnp.array([1e-10, 2e-10, 1.5e-10, 1e-10])[None, :, None], (3, 4, 3)
    )
    model = GridPhysicalModel(nodes, jnp.array([0.0, 90.0, 180.0]), contrast)
    scene = make_system(
        separation_arcsec=jnp.array([1.0, 1.8, 2.6]) * lod,
        disk=AYOExozodi(level_zodis=3.0),
        planet_groups=(Planet(jnp.array([1.0, 2.5, 11.0]), model),),
        **(field_sky() if field else {}),
    )
    zodi = PrecomputedZodi(jnp.array([400.0, 700.0]), jnp.full(2, 1e12))
    scene = with_zodi(scene, zodi)
    exposure = cp.build_exposure(
        bands, epoch=scene.epoch, instrument="imager", time_d=0.0
    )
    sampling = cp.build_sampling(path, exposure, order=4, scene=scene)
    return scene, path, exposure, sampling


def _names(problem):
    return (*COMPONENTS, "field_sources") if problem.get("field") else COMPONENTS


def _images(rates, names=COMPONENTS):
    arrays = {name: np.asarray(getattr(rates, name)) for name in names}
    return {k: v[0] if v.shape[0] == 1 else v for k, v in arrays.items()}


def expected_images(directory, coronagraph=None, **problem):
    """The component images of the problem, as host arrays.

    One observed band gives 2-D images; several give a leading band axis.
    """
    scene, path, exposure, sampling = band_scene_problem(
        directory, coronagraph, **problem
    )
    rates = cp.expected(scene, path, exposure, sampling=sampling)
    return _images(rates, _names(problem))


class TiltedSceneCoronagraph(SceneCoronagraph):
    """A scene operator whose response scales with the node wavelength.

    The scale is ``1 + ((wavelength - 550) / 27.5) ** 2``: 1 at the center of
    the band and 2 at its edges. The nodes and weights are symmetric about the
    center, so a linear tilt would average back to its center value; the
    curvature does not.
    """

    scene_operator_achromatic = False

    def render_scene(self, scene, wavelength_nm, *, grid, shift_pix=None):
        """Render through the stored operators, scaled by the quadratic tilt."""
        rendered = super().render_scene(
            scene, wavelength_nm, grid=grid, shift_pix=shift_pix
        )
        image = rendered.image
        scaled = replace(
            image, data=image.data * (1.0 + ((wavelength_nm - 550.0) / 27.5) ** 2)
        )
        return SceneRender(scaled, rendered.valid)


@pytest.mark.medium(reason="one 256 by 256 render of twelve nodes")
def test_expected_images_match_stored(tmp_path, precision):
    """Fails if the band render drifts from the stored per-node render.

    Each component is compared with the image stored from the per-node
    renderer, to ``STORED_ULPS`` rounding operations at that component's peak
    (``hwoutils.testing.stored_reference``). Basis:
    the per-node and the folded render apply one linear operator to the same
    weighted sum, so only round-off of a reordered sum remains, plus the
    platform's own round-off in the stored images. The macOS maxima are 9.67e-16
    (float64) and 4.45e-7 (float32) of peak. Linux CI run 46718314399 passed at
    the earlier bounds of 1e-14 and 5e-6, so the Linux difference is below
    those.
    """
    images = expected_images(tmp_path)
    ratios = stored_reference(
        STORED,
        precision,
        {name: images[name] for name in COMPONENTS},
        PeakUlps(STORED_ULPS),
        "CORONAGRAPHOTO_REGEN_GOLDEN",
    )
    for name, ratio in ratios.items():
        print(f"{np.dtype(precision).name} {name} difference = {ratio:.3e} bounds")


def _per_node_electrons(directory, coronagraph=None, **problem):
    """Electron images from the photon reader, which renders every node.

    ``photon_rates`` keeps the nodes apart, and the detector's own yield turns
    them into electrons, so this reference never takes the band fold.
    """
    scene, path, exposure, sampling = band_scene_problem(
        directory, coronagraph, **problem
    )
    photons = cp.photon_rates(scene, path, exposure, sampling=sampling)
    return _images(path.instruments[0].detector.electrons(photons), _names(problem))


@pytest.fixture
def operator_calls(monkeypatch):
    """Count the once-per-band operator applications of a render."""
    calls = []
    real = render._apply_scene_operator

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(render, "_apply_scene_operator", counted)
    return calls


@pytest.mark.medium(reason="two 256 by 256 renders of twelve nodes")
def test_wavelength_independent_operator_folds_the_band(
    tmp_path, precision, operator_calls
):
    """Fails if the band fold differs from rendering every node.

    The scene operator of a band-averaged product is one fixed linear map, so
    summing the weighted node fluxes before it equals summing the node
    renders; only round-off of the reordered sum remains. The fold is applied
    once for the band.
    """
    images = expected_images(tmp_path)
    assert len(operator_calls) == 1
    reference = _per_node_electrons(tmp_path)
    tolerance = TOLERANCE[np.dtype(precision).name]
    for name in COMPONENTS:
        peak = np.max(np.abs(reference[name]))
        error = np.max(np.abs(images[name] - reference[name]))
        print(f"{name} max |difference| / peak = {error / peak:.3e}")
        assert error <= tolerance * peak, name


@pytest.mark.medium(reason="one 256 by 256 render of twelve nodes")
def test_folded_disk_keeps_the_detector_word(tmp_path, monkeypatch, operator_calls):
    """Fails if the yield of the folded disk flux drops its status word.

    The disk flux of a folded band is converted by the detector apart from
    the node images. A detector double adds HEAD_ACCURACY only to a record
    with no star leakage, which is that conversion, so the bit reaches
    ``expected`` only if the fold keeps the word. The band folds once. Exact.
    """
    scene, path, exposure, sampling = band_scene_problem(tmp_path)
    detector = type(path.instruments[0].detector)
    real = detector.electrons

    def flagged(self, rates):
        out = real(self, rates)
        flag = HEAD_ACCURACY if jnp.ndim(rates.star_leakage) == 0 else 0
        return eqx.tree_at(lambda r: r.status, out, out.status | flag)

    monkeypatch.setattr(detector, "electrons", flagged)
    rates = cp.expected(scene, path, exposure, sampling=sampling)
    assert len(operator_calls) == 1
    assert int(rates.status) == HEAD_ACCURACY


@pytest.mark.medium(reason="three 256 by 256 renders of twelve nodes")
def test_wavelength_dependent_operator_renders_every_node(
    tmp_path, precision, operator_calls
):
    """Fails if an operator that reads the wavelength is folded over the band.

    The response doubles from the center of the band to its edges, so a fold at
    the center wavelength would miss the per-node sum by about a quarter of the
    peak. The render keeps the nodes and equals the photon reader's, to the same
    round-off as the fold, and differs from the flat operator by more than 0.02
    of the peak (measured 0.25, 12 times the margin).
    """
    base = band_scene_coronagraph(tmp_path)
    tilted = TiltedSceneCoronagraph(base, base.operators, base.scene_grid)
    images = expected_images(tmp_path, tilted)
    assert operator_calls == []
    reference = _per_node_electrons(tmp_path, tilted)
    tolerance = TOLERANCE[np.dtype(precision).name]
    peak = np.max(np.abs(reference["exozodi"]))
    error = np.max(np.abs(images["exozodi"] - reference["exozodi"]))
    print(f"tilted exozodi max |difference| / peak = {error / peak:.3e}")
    assert error <= tolerance * peak
    flat = expected_images(tmp_path)["exozodi"]
    change = np.max(np.abs(images["exozodi"] - flat)) / peak
    print(f"tilted - flat exozodi max |difference| / peak = {change:.3e}")
    assert change > 0.02


class UndeclaredSceneCoronagraph(SceneCoronagraph):
    """The flat operator of the stored problem, without the declaration."""

    scene_operator_achromatic = False


@pytest.mark.medium(reason="two 256 by 256 renders of twelve nodes")
def test_undeclared_operator_renders_every_node(tmp_path, precision, operator_calls):
    """Fails if an operator that does not declare itself achromatic is folded.

    The operator here is the flat one, so the per-node render and the fold
    agree; only the declaration differs, and the operator is applied per node.
    """
    base = band_scene_coronagraph(tmp_path)
    undeclared = UndeclaredSceneCoronagraph(base, base.operators, base.scene_grid)
    images = expected_images(tmp_path, undeclared)
    assert operator_calls == []
    reference = expected_images(tmp_path)
    assert len(operator_calls) == 1
    for name in COMPONENTS:
        peak = np.max(np.abs(reference[name]))
        error = np.max(np.abs(images[name] - reference[name]))
        assert error <= TOLERANCE[np.dtype(precision).name] * peak, name


def operator_ignores_wavelength(model, dtype):
    """Whether tracing ``render_scene`` shows no operation reading the wavelength.

    This is the oracle for the ``scene_operator_achromatic`` declaration. A model
    that cannot be traced without a concrete wavelength counts as wavelength
    dependent.
    """
    sources = model.scene_grid

    def render(wavelength_nm, data):
        image = Image(data, sources, (), Measure.integral(), "ph s^-1 nm^-1")
        return model.render_scene(image, wavelength_nm, grid=model.grid)

    try:
        jaxpr = jax.make_jaxpr(render)(
            jax.ShapeDtypeStruct((), dtype), jax.ShapeDtypeStruct(sources.shape, dtype)
        ).jaxpr
    except (TypeError, ValueError, NotImplementedError):
        return False
    wavelength = jaxpr.invars[0]
    return wavelength not in jaxpr.outvars and not any(
        wavelength in eqn.invars for eqn in jaxpr.eqns
    )


def _implementors(tmp_path):
    """One instance of every scene coronagraph the stack and these tests build."""
    base = band_scene_coronagraph(tmp_path)
    operators = (base.operators, base.scene_grid)
    return {
        "yippy.SceneCoronagraph": base,
        "undeclared": UndeclaredSceneCoronagraph(base, *operators),
        "tilted": TiltedSceneCoronagraph(base, *operators),
        "GaussianSceneCoronagraph": GaussianSceneCoronagraph(),
        "PlateauCoronagraph": PlateauCoronagraph(),
    }


@pytest.mark.medium(reason="writes and opens one 128 by 128 product")
def test_every_achromatic_declaration_is_honest(tmp_path, precision):
    """Fails if a model declares its scene operator achromatic and reads the wavelength.

    The declaration lets the simulation sum the scenes of a band before one
    render, which is wrong for an operator that reads the wavelength. A model
    that does not declare it is never checked, since the per-node render is
    correct for any operator.
    """
    dtype = jnp.dtype(precision)
    models = _implementors(tmp_path)
    for name, model in models.items():
        if model.scene_operator_achromatic:
            assert operator_ignores_wavelength(model, dtype), name
    assert models["yippy.SceneCoronagraph"].scene_operator_achromatic
    assert operator_ignores_wavelength(models["undeclared"], dtype)
    assert not operator_ignores_wavelength(models["tilted"], dtype)


@pytest.mark.medium(reason="writes and opens one 128 by 128 product")
def test_oracle_fails_a_wrong_declaration(tmp_path, precision):
    """Fails if the oracle accepts an operator that reads the wavelength.

    The tilted operator scales its image by a function of the wavelength; a
    declaration of True on it is dishonest and the trace must show it.
    """
    base = band_scene_coronagraph(tmp_path)

    class WrongTilt(TiltedSceneCoronagraph):
        scene_operator_achromatic = True

    wrong = WrongTilt(base, base.operators, base.scene_grid)
    assert wrong.scene_operator_achromatic
    assert not operator_ignores_wavelength(wrong, jnp.dtype(precision))


# Two disjoint bands inside the detector's 500 to 600 nm quantum-efficiency table.
BANDS = (Band(505.0, 545.0), Band(555.0, 595.0))


# Rounding operations allowed between two renders on one machine in the
# multi-band and field-source comparisons, which add a second band's nodes and
# the galaxy cells. Basis: the largest observed difference was 5.4e-15
# (float64) and 1.22e-6 (float32) of peak; 256 epsilon is 5.7e-14 and 3.1e-5,
# 10 and 25 times those.
BAND_FOLD_ULPS = 256


def _assert_matches_per_node(images, reference, names=COMPONENTS):
    for name in names:
        peak = np.max(np.abs(reference[name]))
        assert peak > 0, name
        error = np.max(np.abs(images[name] - reference[name]))
        print(f"{name} max |difference| / peak = {error / peak:.3e}")
        assert error <= ulps(BAND_FOLD_ULPS, peak), name


@pytest.mark.medium(reason="two 256 by 256 renders of two bands")
def test_multiband_product_folds_each_band_under_jit(
    tmp_path, precision, operator_calls
):
    """Fails if a multi-band product with a disk cannot fold each band.

    Two band-averaged children, one per observed band, both lit by the star,
    planets, zodi and the exozodi disk. The render is jitted, each band's
    operator is applied once, and both bands equal the per-node reference.
    """
    multiband = MultiBandCoronagraph(
        tuple(band_scene_coronagraph(tmp_path, band) for band in BANDS)
    )
    problem = dict(bands=BANDS)
    images = expected_images(tmp_path, multiband, **problem)
    assert operator_calls == [1, 1]
    reference = _per_node_electrons(tmp_path, multiband, **problem)
    for band in range(2):
        assert np.max(np.abs(reference["exozodi"][band])) > 0
    _assert_matches_per_node(images, reference)


@pytest.mark.medium(reason="two 256 by 256 renders of twelve nodes")
def test_galaxies_and_field_sources_fold_with_the_disk(
    tmp_path, precision, operator_calls, monkeypatch
):
    """Fails if the disk or galaxies bypass grid refinement or fold incorrectly.

    The scene adds two Sersic galaxies and a point source to the stored
    problem. Galaxies and the point source share the field-source image, and
    the disk is the exozodi image; both go through one operator application.
    """
    images = expected_images(tmp_path, field=True)
    assert len(operator_calls) == 1
    refinements, integrated = [], []
    refined = PixelGrid.refined
    integrate = render.integrate_footprints

    def record(grid, factor, margin=0):
        fine = refined(grid, factor, margin)
        refinements.append((factor, margin, id(fine)))
        return fine

    def collect(image, overlap):
        integrated.append(id(image.grid))
        return integrate(image, overlap)

    monkeypatch.setattr(PixelGrid, "refined", record)
    monkeypatch.setattr(render, "integrate_footprints", collect)
    reference = _per_node_electrons(tmp_path, field=True)
    # Both radiances must be integrated on the one refined grid.
    [(factor, margin, grid_id)] = refinements
    assert (factor, margin) == (4, 0)
    assert integrated == [grid_id, grid_id]
    assert np.max(np.abs(reference["field_sources"])) > 0
    _assert_matches_per_node(images, reference, images.keys())


@pytest.mark.medium(reason="three operator calls on the 128 by 128 table")
def test_scene_operator_is_additive_in_flux(tmp_path, precision):
    """Fails if the operator is not linear in the scene flux.

    The fold sums fluxes in front of the operator, so it needs
    ``render(a + b) == render(a) + render(b)``, here for two random Images of
    the scene grid, to round-off of the operator's own sums.
    """
    operator = band_scene_coronagraph(tmp_path)
    grid = operator.scene_grid
    dtype = jnp.zeros(()).dtype
    quantity = "ph s^-1 nm^-1"

    def image(key):
        data = jax.random.uniform(key, grid.shape, dtype)
        return Image(data, grid, (), Measure.integral(), quantity)

    a, b = (image(k) for k in jax.random.split(jax.random.key(0), 2))
    both = replace(a, data=a.data + b.data)

    def render(scene):
        return operator.render_scene(scene, 550.0, grid=operator.grid).image.data

    total = render(both)
    error = jnp.max(jnp.abs(total - render(a) - render(b)))
    assert error <= ulps(64, jnp.max(jnp.abs(total)))
