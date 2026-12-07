"""
Unit tests for cluster_slug: the checks it makes on the library it
reads, and its inference settings.

Uses the committed example cluster library
(examples/clusterlib/clusterlib.h5: 2000 clusters, one photometry entry
each, extincted but no nebular photometry, with a PDFs group), so needs
no data fetched separately. Tests that need a library lacking
something, or with nebular photometry, edit a copy of it in tmp_path.

:copyright: Copyright (c) 2026 Mark Krumholz
"""

import pathlib
import shutil
import sys
from collections.abc import Callable
from typing import cast

import h5py
import numpy as np
import pytest
from astropy import units as u

from slugpy import KDE, Bandwidth, cluster_slug

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
LIBRARY = REPO_ROOT / "examples" / "clusterlib" / "clusterlib.h5"
LIBRARY_SIZE = 2000


def _one(result: KDE | list[KDE]) -> KDE:
    """
    A single-point conditional estimate, narrowed from the batch type.

    Parameters
    ----------
    result : KDE or list of KDE
        What conditional() returned for one point.

    Returns
    -------
    KDE
        result, checked to be a single KDE.
    """
    assert isinstance(result, KDE)
    return result


@pytest.fixture(scope="module")
def lib() -> cluster_slug:
    """
    A cluster_slug on the example library, with default settings.

    Returns
    -------
    cluster_slug
        The cluster_slug.
    """
    return cluster_slug(str(LIBRARY))


def _values(data: object) -> np.ndarray:
    """
    The numerical values of a reader's dataset.

    Parameters
    ----------
    data : astropy.units.Quantity or numpy.ndarray
        The dataset.

    Returns
    -------
    numpy.ndarray
        Its values, without units.
    """
    return np.asarray(cast(u.Quantity, data).value if isinstance(data, u.Quantity) else data)


def _edited_copy(tmp_path: pathlib.Path, edit: Callable[[h5py.File], None]) -> str:
    """
    Copy the example library into tmp_path, and edit the copy.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory to copy into.
    edit : callable
        Function applied to the copy, opened for writing.

    Returns
    -------
    str
        Path to the edited copy.
    """
    path = tmp_path / "library.h5"
    shutil.copy(LIBRARY, path)
    with h5py.File(path, "r+") as f:
        edit(f)
    return str(path)


COV_FAC_MIN = 0.2
COV_FAC_PDF = ('format = "advanced"\nmethod = "stop_nearest"\nnormalized = true\n\n'
               '[segment1]\ntype = "powerlaw"\nweight = 1.0\nmax = 1.0\n'
               f'min = {COV_FAC_MIN}\nslope = 0.0\n')


def _add_cov_fac(f: h5py.File, dataset: bool = True) -> None:
    """
    Make a copy of the example library record a varying covering factor.

    The example library has no nebular emission, so records no covering
    factors and stores no covFac PDF; this adds both, as a library drawn
    with a flat nebular.cov_fac PDF would have them.

    Parameters
    ----------
    f : h5py.File
        The copy, opened for writing.
    dataset : bool, optional
        Whether to add the clusters/cov_fac dataset (default True), as
        well as the covFac PDF.
    """
    pdfs = f["PDFs"]
    clusters = f["clusters"]
    assert isinstance(pdfs, h5py.Group) and isinstance(clusters, h5py.Group)
    pdfs.attrs["covFac"] = COV_FAC_PDF
    if dataset:
        rng = np.random.default_rng(12345)
        clusters.create_dataset("cov_fac", data=rng.uniform(COV_FAC_MIN, 1.0, LIBRARY_SIZE))
        clusters["cov_fac"].attrs["units"] = ""


def test_construction_defaults(lib: cluster_slug) -> None:
    """The example library is accepted, with the documented defaults."""
    assert lib.size == LIBRARY_SIZE
    assert lib.pobs is None and lib.priors is None
    assert len(lib.filtersets) == 0 and len(lib.kdes) == 0
    assert lib.inference_quantities == ["mass", "age", "A_V", "metallicity"]
    assert lib.abstol == 1e-8 and lib.reltol == 1e-2
    assert lib.bw_phot == 0.1 and lib.bw_phys == 0.1 and lib.bw_cov == 0.05
    # The example has extincted, but not nebular, photometry
    assert lib.use_extinct is True and lib.use_nebular is False
    with pytest.raises(AttributeError):
        lib.size = 3  # pyright: ignore[reportAttributeAccessIssue]


def test_rejects_unsuitable_libraries(tmp_path: pathlib.Path) -> None:
    """Libraries missing a group, or with more photometry entries than clusters, are rejected."""
    def drop(name: str) -> Callable[[h5py.File], None]:
        def edit(f: h5py.File) -> None:
            del f[name]
        return edit

    def shorten_phot(f: h5py.File) -> None:
        group = f["cluster_phot"]
        assert isinstance(group, h5py.Group)
        for name in group:
            dset = group[name]
            assert isinstance(dset, h5py.Dataset)
            dset.resize(LIBRARY_SIZE - 1, axis=0)

    for edit, what in [(drop("clusters"), "clusters"), (drop("cluster_phot"), "cluster_phot"),
                       (drop("PDFs"), "PDFs"), (shorten_phot, "different numbers")]:
        with pytest.raises(ValueError, match=what):
            cluster_slug(_edited_copy(tmp_path, edit))


def test_constructor_keywords() -> None:
    """Every setting can be set on construction; filtersets may be one list or a list of lists."""
    pobs = np.full(LIBRARY_SIZE, 0.5)
    priors = np.full(LIBRARY_SIZE, 2.0)
    lib = cluster_slug(str(LIBRARY), pobs=pobs, priors=priors, filtersets=["Lbol"],
                       inference_quantities=["mass", "Q(HI)"], bw_phot=0.2, bw_phys=0.05,
                       bw_cov=0.02, abstol=0.0, reltol=1e-3, use_nebular=False, use_extinct=False)
    assert isinstance(lib.pobs, np.ndarray) and np.array_equal(lib.pobs, pobs)
    assert isinstance(lib.priors, np.ndarray) and np.array_equal(lib.priors, priors)
    assert list(lib.filtersets) == [("Lbol",)]
    assert lib.inference_quantities == ["mass", "Q(HI)"]
    assert lib.abstol == 0.0 and lib.reltol == 1e-3
    assert lib.bw_phot == 0.2 and lib.bw_phys == 0.05 and lib.bw_cov == 0.02
    assert lib.use_nebular is False and lib.use_extinct is False

    two = cluster_slug(str(LIBRARY), filtersets=[["Lbol"], ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]])
    assert list(two.filtersets) == [("Lbol",), ("HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W")]
    assert cluster_slug(str(LIBRARY), filtersets=[]).kdes == {}
    for bad in ["Lbol", [("Lbol",)], [[1]], [["Lbol"], "Lbol"]]:
        with pytest.raises(TypeError):
            cluster_slug(str(LIBRARY), filtersets=bad)  # pyright: ignore[reportArgumentType]


def test_pobs_and_priors_arrays_are_copied() -> None:
    """An array pobs or priors is a read-only copy, so the caller's array can change freely."""
    lib = cluster_slug(str(LIBRARY), filtersets=["Lbol"])
    kde = lib.kdes[("Lbol",)]
    priors = np.ones(LIBRARY_SIZE)
    lib.priors = priors
    w = kde.w.copy()
    priors[:] = 2.0 * np.arange(LIBRARY_SIZE)
    held = lib.priors
    assert isinstance(held, np.ndarray) and np.all(held == 1.0) and not held.flags.writeable
    assert np.array_equal(kde.w, w)
    with pytest.raises(ValueError):
        held[0] = 5.0


def test_pobs_and_priors_validation(lib: cluster_slug) -> None:
    """pobs and priors accept None, arrays of the right size and range, and callables."""
    lib.pobs = np.linspace(0.0, 1.0, LIBRARY_SIZE)
    lib.pobs = lambda m, a, av, feh, cf: np.full(LIBRARY_SIZE, 0.5)  # pyright: ignore[reportUnknownLambdaType]
    lib.pobs = None
    lib.priors = np.linspace(0.0, 5.0, LIBRARY_SIZE)
    lib.priors = None
    for name, bad_values in [("pobs", [1.5, -0.1]), ("priors", [-0.1])]:
        for bad in bad_values:
            with pytest.raises(ValueError):
                setattr(lib, name, np.full(LIBRARY_SIZE, bad))
        with pytest.raises(ValueError):
            setattr(lib, name, np.full(LIBRARY_SIZE - 1, 0.5))
        with pytest.raises(ValueError):
            setattr(lib, name, np.full((LIBRARY_SIZE, 1), 0.5))
        with pytest.raises(ValueError):
            setattr(lib, name, np.full(LIBRARY_SIZE, np.nan))
        with pytest.raises(TypeError):
            setattr(lib, name, [0.5] * LIBRARY_SIZE)
        with pytest.raises(TypeError):
            setattr(lib, name, 0.5)
        assert getattr(lib, name) is None


def test_tolerances_validation(lib: cluster_slug) -> None:
    """Tolerances must be non-negative reals."""
    lib.abstol = 1
    assert lib.abstol == 1.0 and isinstance(lib.abstol, float)
    for bad, err in [(-1.0, ValueError), (np.inf, ValueError), ("1e-3", TypeError), (True, TypeError)]:
        with pytest.raises(err):
            lib.reltol = bad
    lib.abstol, lib.reltol = 1e-8, 1e-2


def test_nebular_and_extinct_availability(tmp_path: pathlib.Path, lib: cluster_slug) -> None:
    """use_nebular/use_extinct default to what the library has, and may not be True without it."""
    with pytest.raises(ValueError, match="nebular"):
        lib.use_nebular = True
    with pytest.raises(ValueError, match="nebular"):
        cluster_slug(str(LIBRARY), use_nebular=True)
    with pytest.raises(TypeError):
        lib.use_extinct = 1
    lib.use_extinct = False
    lib.use_extinct = True

    # A copy with nebular, but no extincted, photometry
    def neb_not_ext(f: h5py.File) -> None:
        group = f["cluster_phot"]
        assert isinstance(group, h5py.Group)
        group.copy("phot_extinct", "phot_neb")
        del group["phot_extinct"]

    neb = cluster_slug(_edited_copy(tmp_path, neb_not_ext))
    assert neb.use_nebular is True and neb.use_extinct is False
    with pytest.raises(ValueError, match="extincted"):
        neb.use_extinct = True
    neb.use_nebular = False


def test_inference_quantities(lib: cluster_slug) -> None:
    """inference_quantities takes physical quantities and library filters, disjoint from filter sets."""
    lib.inference_quantities = ["age", "Q(HI)", "HST.WFC3_UVIS1.F275W"]
    q = lib.inference_quantities
    q.append("mass")  # the property returns a copy
    assert lib.inference_quantities == ["age", "Q(HI)", "HST.WFC3_UVIS1.F275W"]
    for bad, err in [("mass", TypeError), ([1], TypeError), ([], ValueError),
                     (["mass", "mass"], ValueError), (["mass", "radius"], ValueError),
                     (["NOT.A.FILTER"], ValueError)]:
        with pytest.raises(err):
            lib.inference_quantities = bad

    # A filter cannot be both inferred and used for inference, whichever is set second
    with pytest.raises(ValueError, match="Q\\(HI\\)"):
        lib.add_filterset(["Q(HI)", "Lbol"])
    lib.inference_quantities = ["mass", "age"]
    lib.add_filterset(["Lbol"])
    with pytest.raises(ValueError, match="Lbol"):
        lib.inference_quantities = ["mass", "Lbol"]
    with pytest.raises(ValueError, match="Lbol"):
        cluster_slug(str(LIBRARY), filtersets=[["Lbol"]], inference_quantities=["Lbol"])
    lib.remove_filterset(["Lbol"])
    lib.inference_quantities = ["mass", "age", "A_V", "metallicity"]


def test_singular_quantities(tmp_path: pathlib.Path) -> None:
    """Quantities drawn from an absent or delta PDF are left out by default, and cannot be requested."""
    def singular(f: h5py.File) -> None:
        pdfs = f["PDFs"]
        assert isinstance(pdfs, h5py.Group)
        pdfs.attrs["fehDist"] = pdfs.attrs["avNebFac"]  # a delta distribution
        del pdfs.attrs["outTimeDist"]                   # absent

    path = _edited_copy(tmp_path, singular)
    lib = cluster_slug(path)
    assert lib.pdfs["fehDist"].getMin() == lib.pdfs["fehDist"].getMax()
    assert lib.inference_quantities == ["mass", "A_V"]
    for bad in [["mass", "metallicity"], ["age"]]:
        with pytest.raises(ValueError, match="cannot infer"):
            lib.inference_quantities = bad
        with pytest.raises(ValueError, match="cannot infer"):
            cluster_slug(path, inference_quantities=bad)
    # Filters may still be inferred
    lib.inference_quantities = ["mass", "Q(HI)"]

    # Priors are divided only by the non-singular PDFs
    lib.inference_quantities = ["mass", "A_V"]
    lib.priors = np.ones(LIBRARY_SIZE)
    lib.add_filterset(["HST.WFC3_UVIS1.F555W"])
    kde = lib.kdes[("HST.WFC3_UVIS1.F555W",)]
    clusters = lib.clusters
    assert clusters is not None
    mass = _values(clusters["target_mass"])
    av = _values(clusters["A_V"])
    want = 1.0 / (lib.pdfs["cmf"](mass) * lib.pdfs["avDist"](av))
    want = want[kde.aux] / want[kde.aux].sum()
    assert np.allclose(kde.w, want)


def test_add_filterset_dataset() -> None:
    """add_filterset() builds the dataset as specified: transforms, fallback, row filtering, layout."""
    lib = cluster_slug(str(LIBRARY))
    filters = ["HST.WFC3_UVIS1.F555W", "Q(HI)", "Lbol"]
    lib.add_filterset(filters)
    kde = lib.kdes[tuple(filters)]
    assert kde.names == filters + ["mass", "age", "A_V", "metallicity"]
    phot, clusters = lib.cluster_phot, lib.clusters
    assert phot is not None and clusters is not None

    # Expected columns, in library order: extincted F555W (mag, unlogged);
    # Q(HI), whose extincted values are all zero, so plain, logged; Lbol,
    # which has no extincted variant, so plain, logged
    with np.errstate(divide="ignore"):
        expected = np.column_stack([
            _values(phot["HST.WFC3_UVIS1.F555W_ex"]),
            np.log10(_values(phot["Q(HI)"])),
            np.log10(_values(phot["Lbol"])),
            np.log10(_values(clusters["target_mass"])),
            np.log10(_values(phot["time"])),
            _values(clusters["A_V"]),
            np.asarray(clusters["feh"]),
        ])
    assert np.all(_values(phot["Q(HI)_ex"]) == 0.0)

    # Clusters with a non-finite value (here, the one with Q(HI) = 0) are left out
    valid = np.all(np.isfinite(expected), axis=1)
    assert np.sum(~valid) == 1
    assert kde.dataset.shape == (np.sum(valid), 7)
    assert sorted(kde.aux.tolist()) == np.nonzero(valid)[0].tolist()
    assert np.array_equal(kde.dataset, expected[kde.aux])
    assert kde.w.sum() == pytest.approx(1.0) and np.allclose(kde.w, kde.w[0])

    # The tree is never split along the inference quantities
    split_dims = {n.splitDim for n in kde.kernel_density.nodes()}
    assert split_dims <= {-1, 0, 1, 2}

    # Without extinction, the plain photometry
    lib.use_extinct = False
    lib.add_filterset(["HST.WFC3_UVIS1.F555W"])
    plain = lib.kdes[("HST.WFC3_UVIS1.F555W",)]
    assert np.array_equal(plain.dataset[:, 0], _values(phot["HST.WFC3_UVIS1.F555W"])[plain.aux])


def test_add_filterset_fallback(tmp_path: pathlib.Path) -> None:
    """Where the chosen variant is NaN, photometry falls back to the next variant, cluster by cluster."""
    nan_rows = np.arange(0, LIBRARY_SIZE, 7)

    def nan_extinct(f: h5py.File) -> None:
        dset = f["cluster_phot"]["phot_extinct"]
        assert isinstance(dset, h5py.Dataset)
        data = dset[()]
        data[nan_rows, 3] = np.nan  # HST.WFC3_UVIS1.F555W
        dset[...] = data

    lib = cluster_slug(_edited_copy(tmp_path, nan_extinct), filtersets=["HST.WFC3_UVIS1.F555W"])
    kde = lib.kdes[("HST.WFC3_UVIS1.F555W",)]
    phot = lib.cluster_phot
    assert phot is not None
    ext = _values(phot["HST.WFC3_UVIS1.F555W_ex"])
    plain = _values(phot["HST.WFC3_UVIS1.F555W"])
    want = np.where(np.isnan(ext), plain, ext)
    assert kde.dataset.shape[0] == LIBRARY_SIZE
    assert np.array_equal(kde.dataset[:, 0], want[kde.aux])
    assert np.any(np.isin(kde.aux, nan_rows))


def test_add_filterset_reads_fallback_only_when_needed() -> None:
    """A fallback variant is not read (or cached) when the chosen variant has no missing values."""
    lib = cluster_slug(str(LIBRARY), filtersets=["HST.WFC3_UVIS1.F555W"])
    phot = lib.cluster_phot
    assert phot is not None
    assert phot._phot["HST.WFC3_UVIS1.F555W"] is None  # pyright: ignore[reportPrivateUsage]
    ext = _values(phot["HST.WFC3_UVIS1.F555W_ex"])
    assert not np.any(np.isnan(ext))
    kde = lib.kdes[("HST.WFC3_UVIS1.F555W",)]
    assert np.array_equal(kde.dataset[:, 0], ext[kde.aux])


def test_add_filterset_weights() -> None:
    """Weights combine pobs and priors over the sampling density; callables get astropy Quantities."""
    rng = np.random.default_rng(1)
    pobs = rng.uniform(0.0, 1.0, LIBRARY_SIZE)
    pobs[:100] = 0.0  # never observed: kept, with no weight, so that reweighting can restore them
    lib = cluster_slug(str(LIBRARY), pobs=pobs, filtersets=["HST.WFC3_UVIS1.F555W"])
    kde = lib.kdes[("HST.WFC3_UVIS1.F555W",)]
    assert kde.dataset.shape[0] == LIBRARY_SIZE
    assert np.allclose(kde.w, pobs[kde.aux] / pobs[kde.aux].sum())
    assert np.all(kde.w[kde.aux < 100] == 0.0)

    # Callable pobs and priors, with the expected argument types
    seen: list[tuple[type, ...]] = []

    def prior(mass: u.Quantity, age: u.Quantity, av: u.Quantity, feh: np.ndarray,
              cov_fac: np.ndarray | None) -> np.ndarray:
        seen.append((type(mass), type(age), type(av), type(feh), type(cov_fac)))
        assert mass.unit == u.Msun and age.unit == u.yr and av.unit == u.mag
        return np.asarray(mass.value) ** -1.0

    lib.pobs = None
    lib.priors = prior
    lib.add_filterset(["HST.WFC3_UVIS1.F814W"])
    assert seen == [(u.Quantity, u.Quantity, u.Quantity, np.ndarray, type(None))]
    clusters, phot = lib.clusters, lib.cluster_phot
    assert clusters is not None and phot is not None
    mass = _values(clusters["target_mass"])
    sampling = (lib.pdfs["cmf"](mass) * lib.pdfs["outTimeDist"](_values(phot["time"]))
                * lib.pdfs["avDist"](_values(clusters["A_V"]))
                * lib.pdfs["fehDist"](np.asarray(clusters["feh"])))
    want = mass ** -1.0 / sampling
    kde = lib.kdes[("HST.WFC3_UVIS1.F814W",)]
    assert np.allclose(kde.w, want[kde.aux] / want[kde.aux].sum())


def test_kdes_and_removal() -> None:
    """kdes and filtersets are read-only; add_filterset() validates; remove_filterset() removes."""
    lib = cluster_slug(str(LIBRARY), filtersets=[["Lbol"], ["HST.WFC3_UVIS1.F555W"]])
    assert set(lib.kdes) == {("Lbol",), ("HST.WFC3_UVIS1.F555W",)}
    with pytest.raises(TypeError):
        lib.kdes[("x",)] = lib.kdes[("Lbol",)]  # pyright: ignore[reportIndexIssue]
    with pytest.raises(AttributeError):
        lib.filtersets = []  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(AttributeError):
        lib.kdes = {}  # pyright: ignore[reportAttributeAccessIssue]
    for bad, err in [("Lbol", TypeError), ([1], TypeError), ([], ValueError),
                     (["Lbol", "Lbol"], ValueError), (["NOT.A.FILTER"], ValueError),
                     (["mass"], ValueError)]:
        with pytest.raises(err):
            lib.add_filterset(bad)  # pyright: ignore[reportArgumentType]

    # An explicit bandwidth is used as given
    lib.add_filterset(["Lbol"], h2Inv=2.0)
    assert np.array_equal(lib.kdes[("Lbol",)].h2Inv, 2.0 * np.eye(5))

    lib.remove_filterset(["Lbol"])
    assert list(lib.filtersets) == [("HST.WFC3_UVIS1.F555W",)]
    with pytest.raises(KeyError):
        lib.remove_filterset(["Lbol"])


def test_default_bandwidth() -> None:
    """The default h2Inv is diagonal from bw_phot/bw_phys, and follows changes to them."""
    lib = cluster_slug(str(LIBRARY), inference_quantities=["mass", "age", "Q(HI)"],
                       bw_phot=0.2, bw_phys=0.05)
    filters = ["HST.WFC3_UVIS1.F555W", "Lbol"]
    lib.add_filterset(filters)
    lib.add_filterset(["HST.WFC3_UVIS1.F814W"], h2Inv=3.0)
    kde = lib.kdes[tuple(filters)]
    assert kde.names == filters + ["mass", "age", "Q(HI)"]

    def expected(bw_phot: float, bw_phys: float) -> np.ndarray:
        # F555W in mag; Lbol and Q(HI) stored as log10, so 0.4 bw_phot dex
        return np.diag(1.0 / np.square([bw_phot, 0.4 * bw_phot, bw_phys, bw_phys, 0.4 * bw_phot]))

    assert np.allclose(kde.h2Inv, expected(0.2, 0.05), rtol=1e-14)

    # Changing either bandwidth updates default-bandwidth estimates in
    # place, and their evaluation uses the new bandwidth; estimates with
    # an explicit h2Inv are left alone
    x = kde.dataset[7].copy()
    before = kde.pdf(x, relTol=0.0, absTol=0.0)
    lib.bw_phot = 0.1
    lib.bw_phys = 0.2
    assert np.allclose(kde.h2Inv, expected(0.1, 0.2), rtol=1e-14)
    assert np.array_equal(lib.kdes[("HST.WFC3_UVIS1.F814W",)].h2Inv, 3.0 * np.eye(4))
    after = kde.pdf(x, relTol=0.0, absTol=0.0)
    ref = cluster_slug(str(LIBRARY), inference_quantities=["mass", "age", "Q(HI)"],
                       bw_phot=0.1, bw_phys=0.2, filtersets=[filters])
    assert after == pytest.approx(ref.kdes[tuple(filters)].pdf(x, relTol=0.0, absTol=0.0), rel=1e-12)
    assert after != pytest.approx(before)

    # Re-adding with an explicit h2Inv stops it following the
    # bandwidths; re-adding with the default starts again
    lib.add_filterset(filters, h2Inv=5.0)
    lib.bw_phot = 0.3
    assert np.array_equal(lib.kdes[tuple(filters)].h2Inv, 5.0 * np.eye(5))
    lib.add_filterset(filters)
    assert np.allclose(lib.kdes[tuple(filters)].h2Inv, expected(0.3, 0.2), rtol=1e-14)
    lib.remove_filterset(filters)
    lib.bw_phys = 0.1

    for bad, err in [(0.0, ValueError), (-0.1, ValueError), (np.inf, ValueError),
                     (np.nan, ValueError), ("0.1", TypeError), (True, TypeError)]:
        for name in ["bw_phot", "bw_phys", "bw_cov"]:
            with pytest.raises(err):
                setattr(lib, name, bad)
    assert lib.bw_phot == 0.3 and lib.bw_phys == 0.1 and lib.bw_cov == 0.05


def test_sampling_density() -> None:
    """sampling_density is the product of the library's PDFs, cached and read-only."""
    lib = cluster_slug(str(LIBRARY))
    clusters, phot = lib.clusters, lib.cluster_phot
    assert clusters is not None and phot is not None
    want = (lib.pdfs["cmf"](_values(clusters["target_mass"]))
            * lib.pdfs["outTimeDist"](_values(phot["time"]))
            * lib.pdfs["avDist"](_values(clusters["A_V"]))
            * lib.pdfs["fehDist"](_values(clusters["feh"])))
    assert np.allclose(lib.sampling_density, want)
    with pytest.raises(ValueError):
        lib.sampling_density[0] = 1.0
    with pytest.raises(AttributeError):
        lib.sampling_density = want  # pyright: ignore[reportAttributeAccessIssue]


def test_reweighting() -> None:
    """Setting pobs or priors reweights every KDE in place, matching a KDE built with those weights."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    other = ["Lbol"]
    h2inv = 4.0 * np.eye(6)
    lib = cluster_slug(str(LIBRARY))
    lib.add_filterset(filters, h2Inv=h2inv)
    lib.add_filterset(other)
    kde = lib.kdes[tuple(filters)]
    rng = np.random.default_rng(2)
    q = kde.dataset[rng.choice(kde.dataset.shape[0], 5, replace=False)] + 0.05

    def fresh(**settings: object) -> np.ndarray:
        # The same KDE, built from scratch with the given pobs/priors
        ref = cluster_slug(str(LIBRARY), **settings)  # pyright: ignore[reportArgumentType]
        ref.add_filterset(filters, h2Inv=h2inv)
        return np.asarray(ref.kdes[tuple(filters)].pdf(q, 0.0, 0.0))

    # pobs as an array; zero for some clusters
    pobs = rng.uniform(0.0, 1.0, LIBRARY_SIZE)
    pobs[::3] = 0.0
    lib.pobs = pobs
    assert np.allclose(kde.w, pobs[kde.aux] / pobs[kde.aux].sum())
    assert np.allclose(np.asarray(kde.pdf(q, 0.0, 0.0)), fresh(pobs=pobs), rtol=1e-10)
    other_kde = lib.kdes[tuple(other)]
    assert np.allclose(other_kde.w, pobs[other_kde.aux] / pobs[other_kde.aux].sum())

    # Callable priors: called once on setting, and not again when pobs changes
    calls: list[int] = []

    def prior(mass: u.Quantity, age: u.Quantity, av: u.Quantity, feh: np.ndarray,
              cov_fac: np.ndarray | None) -> np.ndarray:
        calls.append(1)
        return np.asarray(mass.value) ** -0.5

    lib.priors = prior
    assert len(calls) == 1
    mass = _values(lib.clusters["target_mass"]) if lib.clusters is not None else None
    assert mass is not None
    want = pobs * mass ** -0.5 / lib.sampling_density
    assert np.allclose(kde.w, want[kde.aux] / want[kde.aux].sum())
    assert np.allclose(np.asarray(kde.pdf(q, 0.0, 0.0)), fresh(pobs=pobs, priors=prior), rtol=1e-10)
    n_calls = len(calls)  # fresh() calls prior too, for its own cluster_slug
    lib.pobs = np.ones(LIBRARY_SIZE)  # restores the clusters pobs had zeroed
    assert len(calls) == n_calls
    want = mass ** -0.5 / lib.sampling_density
    assert np.allclose(kde.w, want[kde.aux] / want[kde.aux].sum())
    assert np.all(kde.w > 0.0)

    # Back to no weights: every cluster equal
    lib.pobs = None
    lib.priors = None
    assert np.allclose(kde.w, 1.0 / kde.w.size)
    assert np.allclose(np.asarray(kde.pdf(q, 0.0, 0.0)), fresh(), rtol=1e-10)

    # A change that would leave an estimate with no weight is refused, changing nothing
    before = kde.w.copy()
    with pytest.raises(ValueError, match="no weight"):
        lib.pobs = np.zeros(LIBRARY_SIZE)
    assert lib.pobs is None and np.array_equal(kde.w, before)

    # A callable's result is checked like an array
    with pytest.raises(ValueError, match="callable"):
        lib.pobs = lambda m, a, av, feh, cf: np.full(LIBRARY_SIZE, 2.0)  # pyright: ignore[reportUnknownLambdaType]
    assert lib.pobs is None


def test_conditional_filterset_selection() -> None:
    """conditional() uses the only filter set, requires one when there are several, and adds new ones."""
    lib = cluster_slug(str(LIBRARY))
    x0 = np.full(5, np.nan)
    with pytest.raises(ValueError, match="filterset must be given"):
        _one(lib.conditional(x0))
    lib.add_filterset(["Lbol"])
    kde = lib.kdes[("Lbol",)]
    x0[0] = float(np.median(kde.dataset[:, 0]))
    cond = _one(lib.conditional(x0, massTol=0.0))
    direct = _one(kde.conditional(x0, massTol=0.0))
    assert cond.names == direct.names == ["mass", "age", "A_V", "metallicity"]
    assert cond.marginal == pytest.approx(direct.marginal, rel=1e-12)
    assert np.array_equal(cond.h2Inv, direct.h2Inv)

    # A second filter set: now one must be named; naming a new one adds it
    lib.add_filterset(["HST.WFC3_UVIS1.F555W"])
    with pytest.raises(ValueError, match="filterset must be given"):
        _one(lib.conditional(x0))
    assert _one(lib.conditional(x0, massTol=0.0, filterset=["Lbol"])).marginal == pytest.approx(cond.marginal)
    phot = lib.cluster_phot
    assert phot is not None
    y0 = np.full(6, np.nan)
    y0[0] = float(np.median(_values(phot["HST.WFC3_UVIS1.F814W_ex"])))
    y0[1] = float(np.median(_values(phot["HST.WFC3_UVIS1.F555W_ex"])))
    _one(lib.conditional(y0, filterset=["HST.WFC3_UVIS1.F814W", "HST.WFC3_UVIS1.F555W"]))
    assert ("HST.WFC3_UVIS1.F814W", "HST.WFC3_UVIS1.F555W") in lib.filtersets
    with pytest.raises(TypeError):
        _one(lib.conditional(x0, filterset="Lbol"))  # pyright: ignore[reportArgumentType]


def test_conditional_errors() -> None:
    """Photometric errors convolve the bandwidth as (M^-1 + 2 C)^-1 before conditioning."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    x0 = np.full(6, np.nan)
    x0[:2] = kde.dataset[17, :2] + 0.05
    m = kde.h2Inv

    def expected(c_phot: np.ndarray) -> tuple[np.ndarray, float]:
        c = np.zeros((6, 6))
        c[:2, :2] = c_phot
        mtot = np.linalg.inv(np.linalg.inv(m) + 2.0 * c)
        marginal = kde.pdf(x0, 0.0, 0.0, bandwidth=Bandwidth(0.5 * (mtot + mtot.T)))
        return mtot[2:, 2:], float(np.asarray(marginal))

    # Same error in every band, one per band, and the equivalent covariance
    cond = _one(lib.conditional(x0, massTol=0.0, errors=0.1))
    m_rr, marginal = expected(np.diag([0.01, 0.01]))
    assert np.allclose(cond.h2Inv, m_rr) and cond.marginal == pytest.approx(marginal, rel=1e-10)
    per_band = _one(lib.conditional(x0, massTol=0.0, errors=np.array([0.1, 0.2])))
    m_rr, marginal = expected(np.diag([0.01, 0.04]))
    assert np.allclose(per_band.h2Inv, m_rr) and per_band.marginal == pytest.approx(marginal, rel=1e-10)
    via_cov = _one(lib.conditional(x0, massTol=0.0, cov=np.diag([0.01, 0.04])))
    assert np.allclose(via_cov.h2Inv, per_band.h2Inv) and via_cov.marginal == pytest.approx(per_band.marginal)

    # Just the photometry: the inference quantities are kept automatically
    short = _one(lib.conditional(x0[:2], massTol=0.0, errors=0.1))
    assert short.names == ["mass", "age", "A_V", "metallicity"]
    assert np.array_equal(short.h2Inv, cond.h2Inv) and short.marginal == pytest.approx(cond.marginal, rel=1e-12)
    for bad_x0 in [x0[:1], x0[:3], np.zeros(7)]:
        with pytest.raises(ValueError, match="one element per band"):
            _one(lib.conditional(bad_x0))

    # Correlated errors
    c_corr = np.array([[0.04, 0.03], [0.03, 0.04]])
    corr = _one(lib.conditional(x0, massTol=0.0, cov=c_corr))
    m_rr, marginal = expected(c_corr)
    assert np.allclose(corr.h2Inv, m_rr) and corr.marginal == pytest.approx(marginal, rel=1e-10)

    # Units: magnitudes for these bands
    as_quantity = _one(lib.conditional(x0, massTol=0.0, errors=0.1 * u.mag))
    assert as_quantity.marginal == pytest.approx(cond.marginal)
    _one(lib.conditional(x0, massTol=0.0, cov=np.diag([0.01, 0.04]) * u.mag ** 2))
    for bad in [0.1 * u.dex, 0.1 * u.Lsun, 0.1 * u.ABmag]:
        with pytest.raises(ValueError, match="does not match"):
            _one(lib.conditional(x0, errors=bad))
    with pytest.raises(ValueError, match="must be in"):
        _one(lib.conditional(x0, cov=np.diag([0.01, 0.04]) * u.dex ** 2))

    # Shapes and values
    for bad in [np.array([0.1, 0.2, 0.3]), np.full((1, 1, 2), 0.1), np.full((2, 2), 0.1), -0.1, np.nan]:
        with pytest.raises(ValueError):
            _one(lib.conditional(x0, errors=bad))
    with pytest.raises(ValueError):
        _one(lib.conditional(x0, cov=np.eye(3)))
    with pytest.raises(ValueError, match="not both"):
        _one(lib.conditional(x0, errors=0.1, cov=np.eye(2)))
    with pytest.raises(ValueError):
        _one(lib.conditional(x0, cov=-np.eye(2)))


def test_pdf() -> None:
    """pdf() passes through to KDE.pdf(), filling in the inference quantities and convolving errors."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters, abstol=0.0, reltol=0.0)
    kde = lib.kdes[tuple(filters)]
    full = kde.dataset[[3, 17, 40]] + 0.02
    phot = full[:, :2]
    padded = np.concatenate([phot, np.full((3, 4), np.nan)], axis=1)

    # Full points and photometry alone, one point or several; the
    # tolerances default to reltol and abstol (zero here, so exact)
    assert np.array_equal(lib.pdf(full), kde.pdf(full, 0.0, 0.0))
    assert lib.pdf(full[0]) == kde.pdf(full[0], 0.0, 0.0)
    marginal = kde.pdf(padded, 0.0, 0.0)
    assert np.array_equal(lib.pdf(phot), marginal)
    single = lib.pdf(phot[1])
    assert isinstance(single, float) and single == float(np.asarray(marginal)[1])
    assert np.shape(lib.pdf(phot, relTol=0.5, absTol=1e-3)) == (3,)

    # Errors convolve the bandwidth, as for conditional(), whose
    # marginal is this density of the photometry
    c = np.zeros((6, 6))
    c[:2, :2] = np.diag([0.01, 0.04])
    mtot = np.linalg.inv(np.linalg.inv(kde.h2Inv) + 2.0 * c)
    want = kde.pdf(padded, 0.0, 0.0, bandwidth=Bandwidth(0.5 * (mtot + mtot.T)))
    with_errors = lib.pdf(phot, errors=np.array([0.1, 0.2]))
    assert np.allclose(with_errors, want, rtol=1e-10)
    assert np.allclose(lib.pdf(phot, cov=np.diag([0.01, 0.04]) * u.mag ** 2), want, rtol=1e-10)
    cond = _one(lib.conditional(phot[0], massTol=0.0, errors=np.array([0.1, 0.2])))
    assert cond.marginal == pytest.approx(float(np.asarray(with_errors)[0]), rel=1e-10)
    with pytest.raises(ValueError, match="not both"):
        lib.pdf(phot, errors=0.1, cov=np.eye(2))
    with pytest.raises(ValueError, match="does not match"):
        lib.pdf(phot, errors=0.1 * u.dex)

    # Shapes
    for bad in [np.zeros(3), np.zeros(7), np.zeros((2, 5)), np.zeros((2, 2, 6)), 0.0]:
        with pytest.raises(ValueError, match="one element per band"):
            lib.pdf(bad)

    # Filter set selection, as for conditional()
    lib.add_filterset(["Lbol"])
    with pytest.raises(ValueError, match="filterset must be given"):
        lib.pdf(phot)
    assert np.array_equal(lib.pdf(phot, filterset=filters), marginal)
    lbol = lib.kdes[("Lbol",)].dataset[:2, :1]
    lib.pdf(lbol, filterset=["Lbol"])


def test_per_point_errors_and_batches() -> None:
    """pdf() and conditional() take a batch of photometry with one set of errors per point."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters, abstol=0.0, reltol=0.0)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[[5, 50, 500, 900], :2] + 0.03
    errors = np.array([[0.05, 0.1], [0.2, 0.1], [0.1, 0.3], [0.15, 0.15]])

    # pdf: each point with its own errors, as if evaluated alone
    dens = np.asarray(lib.pdf(phot, errors=errors))
    for i in range(4):
        assert dens[i] == pytest.approx(lib.pdf(phot[i], errors=errors[i]), rel=1e-10)
    assert np.allclose(np.asarray(lib.pdf(phot, errors=errors * u.mag)), dens, rtol=1e-12)
    cov = (errors ** 2)[:, :, np.newaxis] * np.eye(2)
    assert np.allclose(np.asarray(lib.pdf(phot, cov=cov)), dens, rtol=1e-12)

    # conditional: a batch of posteriors, each with its own errors, its
    # marginal the density pdf() gives for that point
    posts = lib.conditional(phot, massTol=0.0, errors=errors)
    assert isinstance(posts, list) and len(posts) == 4
    for i, post in enumerate(posts):
        assert post.names == ["mass", "age", "A_V", "metallicity"]
        assert post.marginal == pytest.approx(dens[i], rel=1e-10)
        alone = _one(lib.conditional(phot[i], massTol=0.0, errors=errors[i]))
        assert post.marginal == pytest.approx(alone.marginal, rel=1e-10)
    # Shared errors for a batch, and per-point errors for one point
    shared = lib.conditional(phot, massTol=0.0, errors=0.1)
    assert isinstance(shared, list) and len(shared) == 4
    assert _one(lib.conditional(phot[1], massTol=0.0, errors=errors[1:2])).marginal == \
        pytest.approx(posts[1].marginal, rel=1e-10)

    # Per-point errors for the wrong number of points
    with pytest.raises(ValueError, match="for 3 points"):
        lib.pdf(phot, errors=errors[:3])
    with pytest.raises(ValueError, match="for 4 points"):
        lib.conditional(phot[0], errors=errors)
    with pytest.raises(ValueError, match="for 2 points"):
        lib.conditional(phot, cov=cov[:2])


def test_conditional_sample() -> None:
    """conditional_sample() gives the posterior's points and weights, from which it can be rebuilt."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[[5, 50, 500], :2] + 0.03
    errors = np.array([[0.05, 0.1], [0.2, 0.1], [0.1, 0.3]])
    posts = lib.conditional(phot, errors=errors)
    samples = lib.conditional_sample(phot, errors=errors)
    assert isinstance(posts, list) and isinstance(samples, list) and len(samples) == 3
    y = np.column_stack([np.linspace(2.0, 4.0, 4), np.linspace(6.5, 9.5, 4), np.full(4, 0.5), np.zeros(4)])
    for post, (pts, wts, rows) in zip(posts, samples, strict=True):
        assert pts.shape == (post.dataset.shape[0], 4)
        # The aux labels are library rows, as the posterior's are
        assert np.array_equal(np.sort(rows), np.sort(post.aux)) and np.all(rows < LIBRARY_SIZE)
        rebuilt = KDE(pts.copy(), h2Inv=post.h2Inv, w=wts.copy(), aux=rows.copy())
        assert np.allclose(np.asarray(rebuilt.pdf(y, 0.0, 0.0)), np.asarray(post.pdf(y, 0.0, 0.0)),
                           rtol=1e-12, atol=1e-300)
    # One point, with errors shared by the bands
    single = lib.conditional_sample(phot[0], errors=0.1)
    assert isinstance(single, tuple) and len(single) == 3 and single[0].shape[1] == 4


def _brute_neighbors(points: np.ndarray, x: np.ndarray, m: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Nearest neighbors by brute force.

    Parameters
    ----------
    points : numpy.ndarray, shape (N, n)
        The points.
    x : numpy.ndarray, shape (n,)
        The search point.
    m : numpy.ndarray, shape (n, n)
        The metric: squared distance d^T m d.
    k : int
        Number of neighbors.

    Returns
    -------
    dist : numpy.ndarray, shape (k,)
        Distances to the k nearest points, nearest first.
    idx : numpy.ndarray, shape (k,)
        Their indices in points.
    """
    d = points - x
    dist2 = np.einsum("ij,jk,ik->i", d, m, d)
    order = np.argsort(dist2, kind="stable")[:k]
    return np.sqrt(dist2[order]), order


def test_neighbors() -> None:
    """neighbors() finds the nearest library clusters, with distance per dimension in the chosen metric."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[[3, 40, 700], :2] + np.array([0.02, -0.03])
    m_phot = np.linalg.inv(np.linalg.inv(kde.h2Inv)[:2, :2])  # the metric reduced to the photometry
    root2 = np.sqrt(2.0)  # distances are per dimension: two bands

    # Photometry alone, in the bandwidth's metric (the default): brute
    # force over the estimate's points, mapped to library rows through aux
    dist, rows = lib.neighbors(phot, 5)
    assert isinstance(dist, np.ndarray) and not isinstance(dist, u.Quantity)
    assert dist.shape == rows.shape == (3, 5) and rows.dtype == np.int64
    for i in range(3):
        want_d, want_i = _brute_neighbors(kde.dataset[:, :2], phot[i], m_phot, 5)
        assert np.allclose(dist[i], want_d / root2, rtol=1e-10)
        assert np.array_equal(rows[i], kde.aux[want_i])
    one_d, one_rows = lib.neighbors(phot[1], 5, norm="bandwidth")
    assert one_d.shape == (5,) and np.array_equal(one_rows, rows[1])
    assert np.allclose(one_d, dist[1], rtol=1e-12)

    # The Euclidean metric: distances in mag (any capitalization)
    for spelling in ["Euclidean", "euclidean"]:
        dist_e, rows_e = lib.neighbors(phot, 4, norm=spelling)
        assert isinstance(dist_e, u.Quantity)
        dist_eq = cast(u.Quantity, dist_e)
        assert dist_eq.unit == u.mag
        want_d, want_i = _brute_neighbors(kde.dataset[:, :2], phot[0], np.eye(2), 4)
        assert np.allclose(dist_eq[0].to_value(u.mag), want_d / root2, rtol=1e-10)
        assert np.array_equal(rows_e[0], kde.aux[want_i])

    # Different numbers of neighbors per point: padded with -1 and NaN
    dist_r, rows_r = lib.neighbors(phot, np.array([2, 6, 4]))
    assert rows_r.shape == (3, 6)
    assert np.all(rows_r[0, 2:] == -1) and np.all(np.isnan(dist_r[0, 2:])) and np.all(rows_r[0, :2] >= 0)
    assert np.all(rows_r[1] >= 0) and np.array_equal(rows_r[1], np.asarray(lib.neighbors(phot[1], 6)[1]))

    # Errors: the bandwidth's metric convolved with them, shared or per point
    errors = np.array([[0.1, 0.2], [0.3, 0.1], [0.05, 0.05]])
    dist_err, rows_err = lib.neighbors(phot, 3, errors=errors)
    for i in range(3):
        m_conv = np.linalg.inv(np.linalg.inv(m_phot) + 2.0 * np.diag(errors[i] ** 2))
        want_d, want_i = _brute_neighbors(kde.dataset[:, :2], phot[i], m_conv, 3)
        assert np.allclose(dist_err[i], want_d / root2, rtol=1e-10)
        assert np.array_equal(rows_err[i], kde.aux[want_i])
        alone_d, alone_rows = lib.neighbors(phot[i], 3, errors=errors[i])
        assert np.allclose(alone_d, dist_err[i], rtol=1e-12) and np.array_equal(alone_rows, rows_err[i])
    # The Euclidean metric ignores errors and cov entirely
    plain_d, plain_rows = lib.neighbors(phot, 3, norm="Euclidean")
    for kwargs in [{"errors": 0.1}, {"errors": errors}, {"cov": np.eye(2)}]:
        dist_en, rows_en = lib.neighbors(phot, 3, norm="Euclidean", **kwargs)
        assert isinstance(dist_en, u.Quantity) and isinstance(plain_d, u.Quantity)
        assert np.array_equal(cast(u.Quantity, dist_en).to_value(u.mag),
                              cast(u.Quantity, plain_d).to_value(u.mag))
        assert np.array_equal(rows_en, plain_rows)

    # The errors alone: each band's difference divided by its error
    dist_x, rows_x = lib.neighbors(phot, 3, errors=errors, norm="errors")
    assert not isinstance(dist_x, u.Quantity)
    for i in range(3):
        want_d, want_i = _brute_neighbors(kde.dataset[:, :2], phot[i], np.diag(errors[i] ** -2.0), 3)
        assert np.allclose(dist_x[i], want_d / root2, rtol=1e-10)
        assert np.array_equal(rows_x[i], kde.aux[want_i])
    c_corr = np.array([[0.04, 0.01], [0.01, 0.02]])
    dist_c, rows_c = lib.neighbors(phot[2], 3, cov=c_corr, norm="errors")
    want_d, want_i = _brute_neighbors(kde.dataset[:, :2], phot[2], np.linalg.inv(c_corr), 3)
    assert np.allclose(dist_c, want_d / root2, rtol=1e-10) and np.array_equal(rows_c, kde.aux[want_i])
    shared_d, _ = lib.neighbors(phot, 3, errors=0.1, norm="errors")
    assert np.allclose(shared_d, np.asarray(lib.neighbors(phot, 3, norm="Euclidean")[0]) / 0.1, rtol=1e-10)
    with pytest.raises(ValueError, match="requires the photometric errors"):
        lib.neighbors(phot, 3, norm="errors")
    with pytest.raises(ValueError, match="positive definite"):
        lib.neighbors(phot, 3, errors=np.array([0.1, 0.0]), norm="errors")
    with pytest.raises(ValueError, match="inference quantity"):
        lib.neighbors(kde.dataset[12], 3, errors=0.1, norm="errors")
    with pytest.raises(ValueError, match="for 2 points"):
        lib.neighbors(phot, 3, errors=errors[:2], norm="errors")

    # Full points: nearness judged in every specified dimension, per
    # dimension; with a physical quantity, Euclidean distances mix
    # units, so are plain numbers
    full = kde.dataset[12].copy()
    dist_f, rows_f = lib.neighbors(full, 2)
    assert dist_f[0] == pytest.approx(0.0, abs=1e-12) and rows_f[0] == kde.aux[12]
    want_d, _ = _brute_neighbors(kde.dataset, full, kde.h2Inv, 2)
    assert np.allclose(dist_f, want_d / np.sqrt(kde.nDim), rtol=1e-10, atol=1e-12)
    dist_fe, _ = lib.neighbors(full, 2, norm="Euclidean")
    assert not isinstance(dist_fe, u.Quantity)

    # Invalid numbers of neighbors and norms
    for bad, err in [(0, ValueError), (-2, ValueError), (np.array([1, 2]), ValueError),
                     (np.array([1, 0, 2]), ValueError), (1.5, TypeError), (True, TypeError),
                     (np.array([1.0, 2.0, 3.0]), TypeError)]:
        with pytest.raises(err):
            lib.neighbors(phot, bad)
    for bad_norm, err in [(True, TypeError), (False, TypeError), ("mahalanobis", ValueError)]:
        with pytest.raises(err):
            lib.neighbors(phot, 3, norm=bad_norm)  # pyright: ignore[reportArgumentType]


def test_neighbors_limits() -> None:
    """neighbors() takes loLims/upLims as conditional() does, measuring distances to clamped library clusters.

    Distances are per exact value, so limits are left out of the count
    they are divided by.
    """
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[[3, 40, 700], :2] + np.array([0.02, -0.03])
    m_phot = np.linalg.inv(np.linalg.inv(kde.h2Inv)[:2, :2])
    # A non-detection in F555W (a lower limit on the magnitude) for the
    # first two clusters, an upper limit in F814W for the third
    lo = np.array([[True, False], [True, False], [False, False]])
    up = np.array([[False, False], [False, False], [False, True]])

    def clamped(i: int) -> np.ndarray:
        c = kde.dataset[:, :2].copy()
        c[:, lo[i]] = np.minimum(c[:, lo[i]], phot[i, lo[i]])
        c[:, up[i]] = np.maximum(c[:, up[i]], phot[i, up[i]])
        return c

    # Every norm measures the distance to the clamped clusters; each
    # point has one exact value, so the distance is not divided down
    errors = np.array([[0.1, 0.2], [0.3, 0.1], [0.05, 0.05]])
    dist_b, rows_b = lib.neighbors(phot, 4, loLims=lo, upLims=up)
    dist_err, rows_err = lib.neighbors(phot, 4, errors=errors, loLims=lo, upLims=up)
    dist_x, rows_x = lib.neighbors(phot, 4, errors=errors, norm="errors", loLims=lo, upLims=up)
    dist_e, rows_e = lib.neighbors(phot, 4, norm="Euclidean", loLims=lo, upLims=up)
    assert isinstance(dist_e, u.Quantity)
    dist_e_mag = cast(u.Quantity, dist_e).to_value(u.mag)
    for i in range(3):
        m_conv = np.linalg.inv(np.linalg.inv(m_phot) + 2.0 * np.diag(errors[i] ** 2))
        for dist, rows, m in [(dist_b, rows_b, m_phot), (dist_err, rows_err, m_conv),
                              (dist_x, rows_x, np.diag(errors[i] ** -2.0)), (dist_e_mag, rows_e, np.eye(2))]:
            want_d, want_i = _brute_neighbors(clamped(i), phot[i], m, 4)
            assert np.allclose(np.asarray(dist)[i], want_d, rtol=1e-10)
            assert np.array_equal(rows[i], kde.aux[want_i])
    # Limits make a difference here
    assert not np.allclose(dist_b[0], np.asarray(lib.neighbors(phot, 4)[0])[0])

    # Masks over the bands for photometry alone, or over every
    # dimension for full points, give the same result; one mask of
    # shape (nband,) applies to every point
    padded = np.concatenate([phot, np.full((3, 4), np.nan)], axis=1)
    pad = np.zeros((3, 4), dtype=bool)
    dist_f, rows_f = lib.neighbors(padded, 4, loLims=np.concatenate([lo, pad], axis=1),
                                   upLims=np.concatenate([up, pad], axis=1))
    assert np.array_equal(dist_f, dist_b) and np.array_equal(rows_f, rows_b)
    shared_d, shared_rows = lib.neighbors(phot, 4, loLims=lo[0])
    alone_d, alone_rows = lib.neighbors(phot[2], 4, loLims=np.array([True, False]))
    assert np.array_equal(np.asarray(shared_d)[2], alone_d) and np.array_equal(shared_rows[2], alone_rows)

    # A lower limit brighter than every library cluster: every cluster
    # matches it (every cluster clamps onto the limit), and the distance
    # is divided only by the one exact band
    bright = np.array([kde.dataset[:, 0].min() - 1.0, phot[0, 1]])
    dist_z, rows_z = lib.neighbors(bright, 10, loLims=[True, False])
    on_limit = kde.dataset[:, :2].copy()
    on_limit[:, 0] = bright[0]
    want_d, want_i = _brute_neighbors(on_limit, bright, m_phot, 10)
    assert np.allclose(np.asarray(dist_z), want_d, rtol=1e-10)
    assert np.array_equal(rows_z, kde.aux[want_i])

    # norm keeps its positional slot, ahead of the limits
    dist_p, rows_p = lib.neighbors(phot, 4, None, None, None, "Euclidean", lo, up)
    assert isinstance(dist_p, u.Quantity) and np.array_equal(rows_p, rows_e)

    # Bad masks
    with pytest.raises(ValueError, match="loLims has shape"):
        lib.neighbors(phot[0], 3, loLims=np.zeros(6, dtype=bool))
    with pytest.raises(ValueError, match="not finite"):
        lib.neighbors(np.array([np.inf, 20.0]), 3, loLims=[True, False])
    with pytest.raises(ValueError, match="both a lower and an upper limit"):
        lib.neighbors(phot, 3, loLims=lo, upLims=lo)
    with pytest.raises(TypeError, match="upLims must be a boolean array"):
        lib.neighbors(phot, 3, upLims=[0, 1])

    # A point with limits alone (or limits and NaN) has no exact value
    with pytest.raises(ValueError, match="point 0 of x0 has no exact value"):
        lib.neighbors(phot[0], 3, loLims=True)
    with pytest.raises(ValueError, match="point 0 of x0 has no exact value"):
        lib.neighbors(np.array([np.nan, phot[0, 1]]), 3, upLims=[False, True])
    with pytest.raises(ValueError, match="point 1 of x0 has no exact value"):
        lib.neighbors(phot, 3, loLims=lo, upLims=np.array([[False, False], [False, True], [False, False]]))


def test_neighbors_distance_units() -> None:
    """With the Euclidean metric, distances are in dex for bands stored as log10, and unitless for a mix."""
    lib = cluster_slug(str(LIBRARY), filtersets=[["Lbol"], ["HST.WFC3_UVIS1.F555W", "Lbol"]])
    lbol = lib.kdes[("Lbol",)]
    dist, rows = lib.neighbors(lbol.dataset[:2, :1], 3, filterset=["Lbol"], norm="Euclidean")
    assert isinstance(dist, u.Quantity) and cast(u.Quantity, dist).unit == u.dex and rows.shape == (2, 3)
    mixed = lib.kdes[("HST.WFC3_UVIS1.F555W", "Lbol")]
    dist_m, _ = lib.neighbors(mixed.dataset[:2, :2], 3, filterset=["HST.WFC3_UVIS1.F555W", "Lbol"],
                              norm="Euclidean")
    assert not isinstance(dist_m, u.Quantity)
    with pytest.raises(ValueError, match="filterset must be given"):
        lib.neighbors(lbol.dataset[0, :1], 1)


def test_posterior_percentiles() -> None:
    """Percentiles of a posterior from conditional(), by name, ordered and within the posterior's support."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    phot = lib.kdes[tuple(filters)].dataset[[5, 50], :2]
    posts = lib.conditional(phot, errors=0.1)
    assert isinstance(posts, list)
    for post in posts:
        q = np.asarray(post.percentile("mass", [2.5, 16.0, 50.0, 84.0, 97.5]))
        assert np.all(np.diff(q) > 0)
        assert post.dataset[:, 0].min() - 1.0 < q[0] and q[-1] < post.dataset[:, 0].max() + 1.0
        assert float(np.asarray(post.percentile(0, 50.0))) == pytest.approx(q[2])


def test_marginal_dims_by_name() -> None:
    """conditional() and conditional_sample() take marginalDims by name, from the estimate's names."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[5, :2] + 0.03
    indices = [kde.names.index("A_V"), kde.names.index("metallicity")]
    post = _one(lib.conditional(phot, marginalDims=indices, errors=0.1))
    post_named = _one(lib.conditional(phot, marginalDims=["A_V", "metallicity"], errors=0.1))
    assert post_named.names == post.names == ["mass", "age"]
    y = np.column_stack([np.linspace(2.0, 4.0, 4), np.linspace(6.5, 9.5, 4)])
    assert np.array_equal(np.asarray(post_named.pdf(y, 0.0, 0.0)), np.asarray(post.pdf(y, 0.0, 0.0)))
    sample = lib.conditional_sample(phot, marginalDims=indices, errors=0.1)
    sample_named = lib.conditional_sample(phot, marginalDims=["A_V", indices[1]], errors=0.1)
    assert isinstance(sample, tuple) and isinstance(sample_named, tuple)
    assert all(np.array_equal(a, b) for a, b in zip(sample, sample_named, strict=True))
    with pytest.raises(ValueError, match="no dimension named 'Z'"):
        lib.conditional(phot, marginalDims=["Z"])


def test_conditional_limits() -> None:
    """conditional() and conditional_sample() pass limits to KDE, broadcast against x0 as given."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    kde = lib.kdes[tuple(filters)]
    phot = kde.dataset[[5, 50, 500], :2] + 0.03
    padded = np.concatenate([phot, np.full((3, 4), np.nan)], axis=1)
    lo = np.array([True, False])
    lo_full = np.array([True, False, False, False, False, False])

    def same(a: KDE, b: KDE) -> None:
        assert a.names == b.names and np.array_equal(a.h2Inv, b.h2Inv)
        assert a.marginal == pytest.approx(b.marginal, rel=1e-12)
        assert np.array_equal(np.sort(a.aux), np.sort(b.aux))

    # Photometry alone, a mask over the bands: the same as KDE's
    # conditional on the padded point, with the mask padded with False
    direct = _one(kde.conditional(padded[0], massTol=0.0, loLims=lo_full))
    same(_one(lib.conditional(phot[0], massTol=0.0, loLims=lo)), direct)
    same(_one(lib.conditional(padded[0], massTol=0.0, loLims=lo_full)), direct)
    exact = _one(lib.conditional(phot[0], massTol=0.0))
    assert direct.marginal != pytest.approx(exact.marginal)
    up_direct = _one(kde.conditional(padded[0], massTol=0.0, upLims=lo_full))
    same(_one(lib.conditional(phot[0], massTol=0.0, upLims=lo)), up_direct)

    # A batch, with one mask shared by every point or one per point, and
    # with errors
    masks = np.array([[True, False], [False, True], [False, False]])
    full_masks = np.concatenate([masks, np.zeros((3, 4), dtype=bool)], axis=1)
    for mask, full_mask in [(lo, lo_full), (masks, full_masks)]:
        posts = lib.conditional(phot, massTol=0.0, errors=0.1, upLims=mask)
        want = kde.conditional(padded, massTol=0.0, errDims=[0, 1], errCov=0.01 * np.eye(2), upLims=full_mask)
        assert isinstance(posts, list) and isinstance(want, list)
        for post, w in zip(posts, want, strict=True):
            same(post, w)

    # conditional_sample() gives the same points as conditional()
    samples = lib.conditional_sample(phot, massTol=0.0, loLims=masks)
    posts = lib.conditional(phot, massTol=0.0, loLims=masks)
    assert isinstance(samples, list) and isinstance(posts, list)
    for (pts, _, rows), post in zip(samples, posts, strict=True):
        assert pts.shape == post.dataset.shape and np.array_equal(np.sort(rows), np.sort(post.aux))

    # Lower limits (in magnitudes) brighter than every cluster in the
    # library: every cluster satisfies them, so the posterior is the
    # prior, the library weighted as the estimate is
    bright = kde.dataset[:, :2].min(axis=0) - 1.0
    single = lib.conditional_sample(bright, massTol=0.0, loLims=True)
    assert isinstance(single, tuple)
    pts, wts, rows = single
    order = np.argsort(rows)
    assert np.array_equal(rows[order], np.sort(kde.aux))
    assert np.allclose(wts[order] / wts.sum(), kde.w[np.argsort(kde.aux)] / kde.w.sum(), rtol=1e-12)

    # Errors: non-boolean masks, masks that do not fit x0 as given, and
    # entries marked as both
    with pytest.raises(TypeError, match="loLims must be a boolean array"):
        lib.conditional(phot[0], loLims=np.array([1, 0]))
    with pytest.raises(ValueError, match="upLims has shape"):
        lib.conditional(phot[0], upLims=lo_full)
    with pytest.raises(ValueError, match="loLims has shape"):
        lib.conditional_sample(phot, loLims=masks[:2])
    with pytest.raises(ValueError, match="both a lower and an upper limit"):
        lib.conditional(phot, loLims=lo, upLims=masks)


def test_asymmetric_cov_rejected() -> None:
    """Every method rejects an asymmetric cov, including neighbors() with norm "errors"."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY), filtersets=filters)
    phot = lib.kdes[tuple(filters)].dataset[[3, 40], :2]
    asym = np.array([[1.0, 0.2], [0.1, 1.0]])  # passes a Cholesky test of its lower triangle
    per_point = np.stack([np.eye(2), asym])
    calls: list[Callable[[], object]] = [
        lambda: lib.pdf(phot, cov=asym),
        lambda: lib.conditional(phot[0], cov=asym),
        lambda: lib.conditional_sample(phot, cov=per_point),
        lambda: lib.neighbors(phot, 2, cov=asym),
        lambda: lib.neighbors(phot, 2, cov=asym, norm="errors"),
        lambda: lib.neighbors(phot, 2, cov=per_point, norm="errors"),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="symmetric"):
            call()
    # Symmetric to rounding is fine
    nearly = np.array([[0.04, 0.01], [0.01 * (1.0 + 1e-15), 0.02]])
    lib.neighbors(phot, 2, cov=nearly, norm="errors")
    lib.pdf(phot, cov=nearly)


def test_conditional_error_units_for_linear_bands() -> None:
    """Errors for bands not in magnitudes are in dex, of the log10 photometry the KDE stores."""
    lib = cluster_slug(str(LIBRARY), filtersets=[["Lbol"], ["HST.WFC3_UVIS1.F555W", "Lbol"]])
    kde = lib.kdes[("Lbol",)]
    x0 = np.full(5, np.nan)
    x0[0] = float(np.median(kde.dataset[:, 0]))
    plain = _one(lib.conditional(x0, massTol=0.0, filterset=["Lbol"], errors=0.1))
    for ok in [0.1 * u.dex, 0.1 * u.dex(u.Lsun), 0.1 * u.dex(u.erg / u.s)]:
        assert _one(lib.conditional(x0, massTol=0.0, filterset=["Lbol"], errors=ok)).marginal == pytest.approx(plain.marginal)
    _one(lib.conditional(x0, filterset=["Lbol"], cov=np.array([[0.01]]) * u.dex ** 2))
    for bad in [0.1 * u.mag, 0.1 * u.Lsun, 0.1 * u.dex(u.erg / u.s / u.Hz)]:
        with pytest.raises(ValueError, match="does not match"):
            _one(lib.conditional(x0, filterset=["Lbol"], errors=bad))

    # A filter set mixing magnitudes and other units: a Quantity cov is ambiguous
    mixed = lib.kdes[("HST.WFC3_UVIS1.F555W", "Lbol")]
    y0 = np.full(6, np.nan)
    y0[:2] = mixed.dataset[5, :2]
    filterset = ["HST.WFC3_UVIS1.F555W", "Lbol"]
    _one(lib.conditional(y0, filterset=filterset, cov=np.diag([0.01, 0.01])))
    with pytest.raises(ValueError, match="mixes"):
        _one(lib.conditional(y0, filterset=filterset, cov=np.diag([0.01, 0.01]) * u.mag ** 2))
    with pytest.raises(ValueError, match="does not match"):
        _one(lib.conditional(y0, filterset=filterset, errors=0.1 * u.mag))


def test_phot_convert_library() -> None:
    """A library converted to another photometric system is stored, and checked, in that system's units."""
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib = cluster_slug(str(LIBRARY))
    phot = lib.cluster_phot
    assert phot is not None
    try:
        for f in filters:
            phot.get_filter(f)
    except RuntimeError:
        pytest.skip("requires the filter registry (fetched data, not committed to the repo)")

    # To Fnu: no longer magnitudes, so stored as log10, with the log bandwidth
    lib.phot_convert("Fnu")
    lib.add_filterset(filters)
    kde = lib.kdes[tuple(filters)]
    for i, f in enumerate(filters):
        fnu = cast(u.Quantity, phot[f + "_ex"])
        assert fnu.unit == u.erg / u.s / u.Hz
        assert np.allclose(kde.dataset[:, i], np.log10(fnu.value[kde.aux]), rtol=1e-12)
    assert kde.h2Inv[0, 0] == pytest.approx(1.0 / (0.4 * 0.1)**2)

    # To AB: errors in mag(AB), the bands' own magnitude unit, are accepted
    ab = cluster_slug(str(LIBRARY))
    ab.phot_convert("AB")
    ab.add_filterset(filters)
    x0 = ab.kdes[tuple(filters)].dataset[5, :2]
    post = _one(ab.conditional(x0, errors=[0.1, 0.1] * u.ABmag))
    assert post.names == ["mass", "age", "A_V", "metallicity"]


def test_cov_fac_unavailable_without_nebular(tmp_path: pathlib.Path, lib: cluster_slug) -> None:
    """cov_fac cannot be inferred from a library that does not record it, even with a covFac PDF."""
    assert "cov_fac" not in lib.inference_quantities
    with pytest.raises(ValueError, match="cannot infer"):
        lib.inference_quantities = ["mass", "cov_fac"]

    # A varying covFac PDF, but no per-cluster values (nebular off): still
    # singular, and its PDF is not part of the sampling density
    path = _edited_copy(tmp_path, lambda f: _add_cov_fac(f, dataset=False))
    pdf_only = cluster_slug(path)
    assert pdf_only.pdfs["covFac"].getMin() < pdf_only.pdfs["covFac"].getMax()
    assert pdf_only.inference_quantities == ["mass", "age", "A_V", "metallicity"]
    with pytest.raises(ValueError, match="cannot infer"):
        cluster_slug(path, inference_quantities=["cov_fac"])
    assert np.array_equal(pdf_only.sampling_density, lib.sampling_density)


def test_cov_fac_inference(tmp_path: pathlib.Path) -> None:
    """A library that records a varying covering factor infers it, with its own bandwidth bw_cov."""
    lib = cluster_slug(_edited_copy(tmp_path, _add_cov_fac))
    assert lib.inference_quantities == ["mass", "age", "A_V", "metallicity", "cov_fac"]
    clusters, phot = lib.clusters, lib.cluster_phot
    assert clusters is not None and phot is not None
    cov_fac = _values(clusters["cov_fac"])

    # The sampling density includes the covFac PDF
    assert np.allclose(lib.sampling_density,
                       lib.pdfs["cmf"](_values(clusters["target_mass"]))
                       * lib.pdfs["outTimeDist"](_values(phot["time"]))
                       * lib.pdfs["avDist"](_values(clusters["A_V"]))
                       * lib.pdfs["fehDist"](_values(clusters["feh"]))
                       * lib.pdfs["covFac"](cov_fac))

    # cov_fac is the last dimension, unlogged, with bandwidth bw_cov
    filters = ["HST.WFC3_UVIS1.F555W", "HST.WFC3_UVIS1.F814W"]
    lib.add_filterset(filters)
    kde = lib.kdes[tuple(filters)]
    assert kde.names == filters + ["mass", "age", "A_V", "metallicity", "cov_fac"]
    assert np.array_equal(kde.dataset[:, -1], cov_fac[kde.aux])
    assert kde.h2Inv[-1, -1] == pytest.approx(1.0 / 0.05**2, rel=1e-14)
    assert kde.h2Inv[-2, -2] == pytest.approx(1.0 / 0.1**2, rel=1e-14)
    lib.bw_cov = 0.02
    assert kde.h2Inv[-1, -1] == pytest.approx(1.0 / 0.02**2, rel=1e-14)
    assert kde.h2Inv[-2, -2] == pytest.approx(1.0 / 0.1**2, rel=1e-14)
    lib.bw_phys = 0.2
    assert kde.h2Inv[-1, -1] == pytest.approx(1.0 / 0.02**2, rel=1e-14)

    # Priors are divided by the full sampling density, covFac included,
    # and a callable receives the covering factors as its fifth argument
    lib.priors = np.ones(LIBRARY_SIZE)
    want = 1.0 / lib.sampling_density[kde.aux]
    assert np.allclose(kde.w, want / want.sum())
    seen: list[np.ndarray | None] = []

    def prior(mass: u.Quantity, age: u.Quantity, av: u.Quantity, feh: np.ndarray,
              cov_fac: np.ndarray | None) -> np.ndarray:
        seen.append(cov_fac)
        return np.ones(LIBRARY_SIZE)

    lib.priors = prior
    assert len(seen) == 1 and seen[0] is not None and np.array_equal(seen[0], cov_fac)
    lib.priors = None

    # The posterior in cov_fac alone, for one library cluster's photometry
    i = 17
    x0 = kde.dataset[i, :2]
    post = _one(lib.conditional(x0, marginalDims=["mass", "age", "A_V", "metallicity"], errors=0.05))
    assert post.names == ["cov_fac"]
    grid = np.linspace(0.0, 1.2, 25)
    density = np.asarray(post.pdf(grid[:, np.newaxis], 0.0, 0.0))
    assert np.all(np.isfinite(density)) and np.all(density >= 0.0) and np.any(density > 0.0)
    pts, wts, rows = cast(tuple[np.ndarray, np.ndarray, np.ndarray],
                          lib.conditional_sample(x0, marginalDims=["mass", "age", "A_V", "metallicity"],
                                                 errors=0.05))
    assert pts.shape[1] == 1 and np.array_equal(pts[:, 0], cov_fac[rows])
    assert wts.shape == rows.shape


def test_default_library(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """With no filename, cluster_slug reads data/cluster_slug/default.h5 from slug's data search path."""
    (tmp_path / "data" / "cluster_slug").mkdir(parents=True)
    (tmp_path / "data" / "cluster_slug" / "default.h5").symlink_to(LIBRARY)
    monkeypatch.chdir(tmp_path)
    lib = cluster_slug()
    assert lib.size == LIBRARY_SIZE

    # Not found anywhere: an error that says how to download it
    # (slugpy.cluster_slug is the class, re-exported over the module's own name)
    module = sys.modules[cluster_slug.__module__]
    monkeypatch.setattr(module, "getFilePath", lambda fileName, prefix="": None)
    with pytest.raises(FileNotFoundError, match="--subdir cluster_slug"):
        cluster_slug()
