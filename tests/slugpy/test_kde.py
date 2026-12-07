"""
Unit tests for KDE, the Python wrapper around the compiled
KernelDensity class: bandwidth specification (explicit and by
Silverman's rule), the zero-copy handling of the data set and weights,
evaluation against brute force, in-place changes to the weights and
bandwidth, conditional estimates, and dimensions given by index or by
name.

Uses small random data sets made here, so needs no data fetched.

:copyright: Copyright (c) 2026 Mark Krumholz
"""

from typing import cast

import numpy as np
import pytest

from slugpy import KDE, Bandwidth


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


def equal_to_roundoff(a: np.ndarray, b: np.ndarray) -> bool:
    """
    Whether two estimates from separately constructed KDEs agree to roundoff.

    Each constructed KDE normalizes its weights by a sum computed with an
    OpenMP reduction. The order in which that combines the threads' partial
    sums is unspecified, so with three or more threads two KDEs built from
    identical inputs can have weights, and hence densities, that differ at
    the level of machine epsilon.

    Parameters
    ----------
    a, b : numpy.ndarray
        The two estimates.

    Returns
    -------
    bool
        True if a and b have the same shape and every element of a is within
        100 machine epsilon, relative, of the corresponding element of b.
    """
    return a.shape == b.shape and bool(np.allclose(a, b, rtol=100.0 * np.finfo(float).eps, atol=0.0))


def make_points(n: int, ndim: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Random points with correlated first two dimensions, and weights.

    Parameters
    ----------
    n : int
        Number of points.
    ndim : int
        Number of dimensions.
    seed : int
        Random seed.

    Returns
    -------
    x : numpy.ndarray, shape (n, ndim)
        The points.
    w : numpy.ndarray, shape (n,)
        Weights in [0.5, 2).
    """
    rng = np.random.default_rng(seed)
    common = 3.0 * rng.standard_normal(n)
    x = rng.standard_normal((n, ndim))
    x[:, :2] = common[:, None] + 0.2 * rng.standard_normal((n, 2))
    return np.ascontiguousarray(x), rng.uniform(0.5, 2.0, n)


def brute_pdf(x: np.ndarray, w: np.ndarray, m: np.ndarray, q: np.ndarray) -> float:
    """
    Normalized Gaussian KDE exp(-d^T M d) at a point, by brute force.

    Parameters
    ----------
    x : numpy.ndarray, shape (n, d)
        Kernel centers.
    w : numpy.ndarray, shape (n,)
        Weights.
    m : numpy.ndarray, shape (d, d)
        Inverse squared bandwidth matrix.
    q : numpy.ndarray, shape (d,)
        The point.

    Returns
    -------
    float
        The estimate at q.
    """
    d = x - q
    r2 = np.einsum("ij,jk,ik->i", d, m, d)
    norm = np.sqrt(np.linalg.det(m)) / np.pi ** (0.5 * x.shape[1])
    return float(norm * np.sum(w * np.exp(-r2)) / np.sum(w))


def test_bandwidth_forms() -> None:
    """h2Inv may be a float, a diagonal, or a matrix."""
    x, _ = make_points(200, 3, 1)
    assert np.array_equal(KDE(x.copy(), h2Inv=2.0).h2Inv, 2.0 * np.eye(3))
    assert np.array_equal(KDE(x.copy(), h2Inv=np.array([1.0, 2.0, 3.0])).h2Inv, np.diag([1.0, 2.0, 3.0]))
    m = np.array([[2.0, 0.5, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.array_equal(KDE(x.copy(), h2Inv=m).h2Inv, m)
    with pytest.raises(ValueError):
        KDE(x.copy(), h2Inv=np.ones(2))
    with pytest.raises(TypeError):
        KDE(x.copy(), h2Inv=[1.0, 2.0, 3.0])  # pyright: ignore[reportArgumentType]


def test_silverman_bandwidth() -> None:
    """The automatic bandwidth is Silverman's rule, with weights."""
    x, w = make_points(500, 3, 2)
    x0, w0 = x.copy(), w.copy()
    kde = KDE(x, w=w)
    neff = w0.sum() ** 2 / (w0 ** 2).sum()
    factor = (neff * 5.0 / 4.0) ** (-1.0 / 7.0)
    cov = np.cov(x0, rowvar=False, aweights=w0) * factor ** 2
    assert np.allclose(kde.h2Inv, np.linalg.inv(cov) / 2.0)
    # Tiny (but valid) weights, whose squares underflow, give the same bandwidth
    z = x0.copy()
    tiny = KDE(z, w=1e-200 * w0 / w0.max())
    assert np.allclose(tiny.h2Inv, np.linalg.inv(cov) / 2.0)
    with pytest.raises(ValueError):
        KDE(x0.copy(), w=np.zeros(500))

    # Unweighted: neff = N
    y, _ = make_points(300, 2, 3)
    y0 = y.copy()
    cov_u = np.cov(y0, rowvar=False) * ((300 * 4.0 / 4.0) ** (-1.0 / 6.0)) ** 2
    assert np.allclose(KDE(y).h2Inv, np.linalg.inv(cov_u) / 2.0)


def test_data_handling() -> None:
    """dataset is reordered in place and locked; w is normalized in place and editable."""
    x, w = make_points(400, 3, 4)
    x0, w0 = x.copy(), w.copy()
    kde = KDE(x, h2Inv=1.0, w=w, names=["a", "b", "c"])
    assert kde.dataset is x and kde.w is w
    assert np.array_equal(x, x0[kde.aux])
    assert np.allclose(w, (w0 / w0.sum())[kde.aux])
    assert kde.nDim == 3 and kde.names == ["a", "b", "c"] and kde.marginal is None
    with pytest.raises(ValueError):
        x[0, 0] = 1.0  # the data set is locked, whichever reference is used
    with pytest.raises(ValueError):
        kde.dataset[0, 0] = 1.0
    kde.w[0] = kde.w[0]  # weights are editable in place
    kde.h2Inv[0, 0] = kde.h2Inv[0, 0]
    kde.names[0] = "A"
    assert kde.names == ["A", "b", "c"]
    for attr in ["dataset", "w", "h2Inv", "names", "aux"]:
        with pytest.raises(AttributeError):
            setattr(kde, attr, None)

    # Explicit aux labels are reordered with the points
    y, _ = make_points(100, 2, 10)
    y0 = y.copy()
    labels = np.arange(1000, 1100, dtype=np.int64)
    labeled = KDE(y, h2Inv=1.0, aux=labels)
    assert np.array_equal(labeled.aux, labels) and np.array_equal(y, y0[labels - 1000])

    # Argument checks
    with pytest.raises(ValueError):
        KDE(make_points(50, 3, 5)[0], h2Inv=1.0, names=["a"])
    with pytest.raises(TypeError):
        KDE(make_points(50, 3, 5)[0].astype(np.float32), h2Inv=1.0)
    with pytest.raises(ValueError):
        KDE(make_points(50, 3, 5)[0], h2Inv=1.0, w=np.ones(49))

    # Weights sharing memory with the data set (here, its only column)
    one_d = np.random.default_rng(5).uniform(1.0, 2.0, (50, 1))
    with pytest.raises(ValueError, match="share memory"):
        KDE(one_d, h2Inv=1.0, w=one_d[:, 0])


def test_pdf_matches_brute_force() -> None:
    """pdf() matches brute force, and follows in-place changes to w (after reweight()) and h2Inv."""
    x, w = make_points(1500, 3, 6)
    x0, w0 = x.copy(), w.copy()
    m = np.array([[2.0, 0.8, 0.0], [0.8, 1.0, 0.2], [0.0, 0.2, 1.5]])
    kde = KDE(x, h2Inv=m, w=w, leafSize=8)
    q = 1.5 * np.random.default_rng(7).standard_normal((8, 3))
    want = np.array([brute_pdf(x0, w0, m, qi) for qi in q])
    got = kde.pdf(q, 1e-3, 0.0)
    assert isinstance(got, np.ndarray)
    assert np.all(np.abs(got - want) <= 1e-3 * got * (1 + 1e-9))
    assert kde.pdf(q[0], 0.0, 0.0) == pytest.approx(want[0], rel=1e-12)
    default = kde.pdf(q[0])  # relTol = 1e-2, absTol = 1e-8
    assert isinstance(default, float) and abs(default - want[0]) <= 1e-2 * default

    # New weights, in place
    kde.w[:] = np.where(kde.aux % 2 == 0, 1.0, 0.0)
    kde.reweight()
    assert kde.w.sum() == pytest.approx(1.0)
    w_new = np.where(np.arange(1500) % 2 == 0, 1.0, 0.0)
    assert kde.pdf(q[0], 0.0, 0.0) == pytest.approx(brute_pdf(x0, w_new, m, q[0]), rel=1e-12)
    kde.w[:] = 0.0
    with pytest.raises(ValueError):
        kde.reweight()
    kde.w[:] = 1.0
    kde.reweight()

    # A new bandwidth, in place
    kde.h2Inv[:] = 3.0 * np.eye(3)
    assert kde.pdf(q[1], 0.0, 0.0) == pytest.approx(brute_pdf(x0, np.ones(1500), 3.0 * np.eye(3), q[1]), rel=1e-12)


def test_conditional() -> None:
    """conditional() returns a KDE over the kept dimensions that reproduces the full estimate."""
    x, w = make_points(1500, 4, 8)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "A_V", "Z"])
    x0 = np.array([0.4, np.nan, 0.9, np.nan])
    cond = _one(kde.conditional(x0, 0.0))
    assert isinstance(cond, KDE)
    assert cond.names == ["age", "Z"] and cond.nDim == 2
    assert cond.dataset.shape[1] == 2 and cond.w.sum() == pytest.approx(1.0)
    marg = kde.pdf(x0, 0.0, 0.0)
    assert cond.marginal == pytest.approx(marg, rel=1e-10)
    y = np.random.default_rng(9).standard_normal((5, 2))
    full = kde.pdf(np.column_stack([np.full(5, 0.4), y[:, 0], np.full(5, 0.9), y[:, 1]]), 0.0, 0.0)
    cond_pdf = cond.pdf(y, 0.0, 0.0)
    assert cond.marginal is not None
    assert np.allclose(cond.marginal * np.asarray(cond_pdf), full, rtol=1e-10)
    with pytest.raises(ValueError):
        cond.dataset[0, 0] = 0.0

    # Marginalizing, pruning, and conditioning again
    pruned = _one(kde.conditional(np.array([0.4, np.nan, 0.9, 0.0]), marginalDims=[3]))  # massTol = 1e-2
    assert pruned.names == ["age"] and 0 < pruned.dataset.shape[0] < cond.dataset.shape[0]
    again = _one(cond.conditional(np.array([np.nan, 0.2]), 0.0))
    assert again.names == ["age"] and again.nDim == 1

    # The conditional's weights can be changed in place too
    cond.w[:] = 1.0
    cond.reweight()
    assert cond.w.sum() == pytest.approx(1.0)


def test_batches_with_errors() -> None:
    """pdf() and conditional() pass per-point errors through; conditional() takes a batch of points."""
    x, w = make_points(1500, 4, 21)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "A_V", "Z"])
    rng = np.random.default_rng(22)
    x0 = np.column_stack([rng.normal(0.0, 1.0, 6), np.full(6, np.nan),
                          rng.normal(0.0, 1.0, 6), np.full(6, np.nan)])
    cov = np.stack([np.diag([0.01 * (i + 1), 0.02]) for i in range(6)])
    err_dims = [0, 2]

    # A batch of conditionals: a list of KDEs, each named and as for its point alone
    batch = kde.conditional(x0, 0.0)
    assert isinstance(batch, list) and len(batch) == 6
    for xi, cond in zip(x0, batch, strict=True):
        assert cond.names == ["age", "Z"]
        assert cond.marginal == pytest.approx(_one(kde.conditional(xi, 0.0)).marginal, rel=1e-12)

    # Errors: each point's marginal is pdf() at it with the same errors
    with_errors = kde.conditional(x0, 0.0, errDims=err_dims, errCov=cov)
    densities = np.asarray(kde.pdf(x0, 0.0, 0.0, errDims=err_dims, errCov=cov))
    assert isinstance(with_errors, list)
    for i, cond in enumerate(with_errors):
        assert cond.marginal == pytest.approx(densities[i], rel=1e-10)
    full = np.zeros((4, 4))
    full[np.ix_(err_dims, err_dims)] = cov[2]
    one = kde.pdf(x0[2], 0.0, 0.0, bandwidth=Bandwidth(kde.h2Inv).convolveCov(full))
    assert densities[2] == pytest.approx(float(np.asarray(one)), rel=1e-10)
    with pytest.raises(ValueError, match="without errCov"):
        kde.pdf(x0, errDims=err_dims)


def test_conditional_sample() -> None:
    """conditional_sample() gives conditional()'s points and weights, from which it can be rebuilt."""
    x, w = make_points(1500, 4, 31)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "A_V", "Z"])
    x0 = np.array([0.4, np.nan, 0.9, np.nan])
    cond = _one(kde.conditional(x0))
    sample = kde.conditional_sample(x0)
    assert isinstance(sample, tuple)
    pts, wts, aux = sample
    assert pts.shape == (cond.dataset.shape[0], 2) and wts.shape == (pts.shape[0],)
    assert np.array_equal(np.sort(aux), np.sort(cond.aux))
    rebuilt = KDE(pts.copy(), h2Inv=cond.h2Inv, w=wts.copy(), aux=aux.copy())
    y = np.random.default_rng(32).standard_normal((5, 2))
    assert np.allclose(np.asarray(rebuilt.pdf(y, 0.0, 0.0)), np.asarray(cond.pdf(y, 0.0, 0.0)), rtol=1e-12)

    batch = kde.conditional_sample(np.stack([x0, x0 + np.array([0.2, 0.0, -0.1, 0.0])]))
    assert isinstance(batch, list) and len(batch) == 2
    assert all(np.array_equal(a, b) for a, b in zip(batch[0], sample, strict=True))


def test_neighbors() -> None:
    """neighbors() finds the nearest points in the bandwidth's metric, indexing dataset."""
    x, w = make_points(1000, 3, 41)
    m = np.diag([4.0, 1.0, 9.0])
    kde = KDE(x, h2Inv=m, w=w)
    q = np.array([[0.1, -0.2, 0.3], [1.0, 0.5, -0.5]])
    idx, dist2 = kde.neighbors(q, 4)
    assert idx.shape == dist2.shape == (2, 4)
    for i in range(2):
        d = kde.dataset - q[i]
        want = np.sort(np.einsum("ij,jk,ik->i", d, m, d))[:4]
        assert np.allclose(dist2[i], want, rtol=1e-12)
        dd = kde.dataset[idx[i]] - q[i]
        assert np.allclose(np.einsum("ij,jk,ik->i", dd, m, dd), dist2[i], rtol=1e-12)
    idx_r, dist2_r = kde.neighbors(q, np.array([1, 3]), bandwidth=Bandwidth.identity(3))
    assert idx_r.shape == (2, 3) and np.all(idx_r[0, 1:] == -1) and np.all(np.isnan(dist2_r[0, 1:]))


def test_neighbors_limits() -> None:
    """neighbors() with loLims/upLims passes them on as limitDims, measuring distances to clamped points."""
    x, w = make_points(800, 3, 43)
    m = np.diag([4.0, 1.0, 9.0])
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "Z"])
    q = np.array([[0.1, -0.2, 0.3], [1.0, 0.5, -0.5], [-0.4, np.nan, 0.2]])
    lo = np.array([[True, False, False], [False, False, True], [False, False, False]])
    up = np.array([[False, False, True], [True, False, False], [True, False, False]])

    # Matches brute force on clamped points, for each point of a batch
    idx, dist2 = kde.neighbors(q, 6, loLims=lo, upLims=up)
    for i in range(3):
        spec = ~np.isnan(q[i])
        c = kde.dataset.copy()
        c[:, lo[i]] = np.minimum(c[:, lo[i]], q[i, lo[i]])
        c[:, up[i]] = np.maximum(c[:, up[i]], q[i, up[i]])
        d = c[:, spec] - q[i, spec]
        r2 = np.einsum("ij,jk,ik->i", d, m[np.ix_(spec, spec)], d)
        assert np.allclose(dist2[i], np.sort(r2)[:6], rtol=1e-12)
        assert np.allclose(r2[idx[i]], dist2[i], rtol=1e-12)

    # The same as the compiled call with limitDims; a mask of shape
    # (nDim,) applies to every point
    _, via_dims = kde.kernel_density.neighbors(q, 6, Bandwidth(m), limitDims=up.astype(int) - lo.astype(int))
    assert np.array_equal(dist2, via_dims)
    shared = kde.neighbors(q[:2], 4, upLims=[False, True, False])
    for i in range(2):
        alone = kde.neighbors(q[i], 4, upLims=np.array([False, True, False]))
        assert all(np.array_equal(a[i], b) for a, b in zip(shared, alone, strict=True))
    # No limits, or none marked, is the same as before
    plain = kde.neighbors(q, 6)
    none = kde.neighbors(q, 6, loLims=np.zeros(3, dtype=bool))
    assert all(np.array_equal(a, b) for a, b in zip(plain, none, strict=True))

    # Bad masks
    with pytest.raises(ValueError, match="marked as both"):
        kde.neighbors(q[0], 3, loLims=lo[0], upLims=lo[0])
    with pytest.raises(ValueError, match=r"entry \(2, 1\) is marked as a limit but is not finite"):
        kde.neighbors(q, 3, loLims=[False, True, False])
    with pytest.raises(ValueError, match="upLims has shape"):
        kde.neighbors(q, 3, upLims=lo[:2])
    with pytest.raises(TypeError, match="loLims must be a boolean array"):
        kde.neighbors(q, 3, loLims=[1, 0, 0])
    with pytest.raises(ValueError, match=r"entry \(2,\) is marked as a limit but is not finite"):
        kde.neighbors(np.array([0.1, 0.2, -np.inf]), 3, loLims=[False, False, True])


def test_percentile() -> None:
    """percentile() takes a dimension's index or name, and meets its tolerance in probability."""
    from scipy.special import erfc  # pyright: ignore[reportMissingTypeStubs]

    x, w = make_points(1500, 3, 61)
    m = np.diag([25.0, 4.0, 100.0])
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "Z"])
    pcts = [16.0, 50.0, 84.0]
    by_name = np.asarray(kde.percentile("age", pcts))
    by_index = np.asarray(kde.percentile(1, pcts))
    assert np.array_equal(by_name, by_index) and np.all(np.diff(by_name) > 0)
    tight = np.asarray(kde.percentile("Z", pcts, relTol=0.0, absTol=1e-10))
    wn = kde.w / kde.w.sum()
    for t, pct in zip(tight, pcts, strict=True):
        f = float(np.sum(wn * 0.5 * cast(np.ndarray, erfc(-10.0 * (t - kde.dataset[:, 2])))))
        assert abs(f - pct / 100.0) <= 1e-10
    with pytest.raises(ValueError, match="no dimension named"):
        kde.percentile("A_V", 50.0)
    for bad_dim in [-1, 3]:
        with pytest.raises(ValueError):
            kde.percentile(bad_dim, 50.0)
    with pytest.raises(TypeError):
        kde.percentile(1.0, 50.0)  # pyright: ignore[reportArgumentType]


def test_marginalize() -> None:
    """marginalize() returns a KDE over the remaining dimensions that reproduces the marginal density."""
    x, w = make_points(1500, 4, 51)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    kde = KDE(x, h2Inv=m, w=w, names=["mass", "age", "A_V", "Z"])
    marg = kde.marginalize([2])
    assert marg.names == ["mass", "age", "Z"] and marg.nDim == 3 and marg.marginal is None
    assert marg.dataset.shape == (1500, 3) and marg.w.sum() == pytest.approx(1.0)
    want_metric = np.linalg.inv(np.linalg.inv(m)[np.ix_([0, 1, 3], [0, 1, 3])])
    assert np.allclose(marg.h2Inv, want_metric, rtol=1e-12)
    y = np.random.default_rng(52).standard_normal((4, 3))
    full = np.column_stack([y[:, 0], y[:, 1], np.full(4, np.nan), y[:, 2]])
    assert np.allclose(np.asarray(marg.pdf(y, 0.0, 0.0)), np.asarray(kde.pdf(full, 0.0, 0.0)), rtol=1e-10)
    # Marginalizing again, and over nothing
    again = marg.marginalize([0, 1])
    assert again.names == ["Z"]
    same = kde.marginalize([])
    assert np.allclose(np.asarray(same.pdf(x[:3], 0.0, 0.0)), np.asarray(kde.pdf(x[:3], 0.0, 0.0)), rtol=1e-12)
    with pytest.raises(ValueError):
        kde.marginalize([0, 1, 2, 3])


def test_dimensions_by_name() -> None:
    """Every dimension-list argument takes names as well as indices, mixed freely, with the same results."""
    x, w = make_points(1500, 4, 71)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    names = ["mass", "age", "A_V", "Z"]
    kde = KDE(x.copy(), h2Inv=m, w=w.copy(), names=names)
    rng = np.random.default_rng(72)

    # noSplitDims: the same tree, so the points end up in the same order
    by_index = KDE(x.copy(), h2Inv=m, w=w.copy(), names=names, noSplitDims=[2, 3])
    by_name = KDE(x.copy(), h2Inv=m, w=w.copy(), names=names, noSplitDims=["A_V", "Z"])
    assert np.array_equal(by_index.aux, by_name.aux) and np.array_equal(by_index.dataset, by_name.dataset)

    # marginalize(): by name, and mixed with indices
    y = rng.standard_normal((5, 2))
    marg = kde.marginalize([1, 3])
    for other in [kde.marginalize(["age", "Z"]), kde.marginalize([1, "Z"]), kde.marginalize(range(1, 4, 2))]:
        assert other.names == marg.names == ["mass", "A_V"]
        assert equal_to_roundoff(np.asarray(other.pdf(y, 0.0, 0.0)), np.asarray(marg.pdf(y, 0.0, 0.0)))

    # conditional() and conditional_sample(): marginalDims and errDims, as a tuple or array too
    x0 = np.array([0.4, np.nan, 0.9, 0.0])
    cov = np.diag([0.01, 0.02])
    cond = _one(kde.conditional(x0, 0.0, marginalDims=[3], errDims=[0, 2], errCov=cov))
    cond_named = _one(kde.conditional(x0, 0.0, marginalDims=["Z"], errDims=["mass", "A_V"], errCov=cov))
    assert cond_named.names == cond.names == ["age"] and cond_named.marginal == cond.marginal
    t = rng.standard_normal((5, 1))
    assert equal_to_roundoff(np.asarray(cond_named.pdf(t, 0.0, 0.0)), np.asarray(cond.pdf(t, 0.0, 0.0)))
    sample = kde.conditional_sample(x0, 0.0, marginalDims=[3], errDims=[0, 2], errCov=cov)
    sample_named = kde.conditional_sample(x0, 0.0, marginalDims=("Z",),
                                          errDims=np.array(["mass", "A_V"]), errCov=cov)  # pyright: ignore[reportArgumentType]
    assert isinstance(sample, tuple) and isinstance(sample_named, tuple)
    assert all(np.array_equal(a, b) for a, b in zip(sample, sample_named, strict=True))

    # pdf() and neighbors(): errDims
    q = rng.standard_normal((3, 4))
    assert np.array_equal(np.asarray(kde.pdf(q, 0.0, 0.0, errDims=["mass", "A_V"], errCov=cov)),
                          np.asarray(kde.pdf(q, 0.0, 0.0, errDims=[0, 2], errCov=cov)))
    idx, dist2 = kde.neighbors(q, 3, errDims=[0, 2], errCov=cov)
    idx_named, dist2_named = kde.neighbors(q, 3, errDims=["mass", 2], errCov=cov)
    assert np.array_equal(idx, idx_named) and np.array_equal(dist2, dist2_named)

    # Bad dimensions: an unknown name (also on a KDE without names), a negative index, a bare
    # name rather than a list of them, and an entry that is neither an int nor a str
    with pytest.raises(ValueError, match="marginalDims: no dimension named 'metallicity'"):
        kde.marginalize(["metallicity"])
    with pytest.raises(ValueError, match="no dimension named 'Z'"):
        KDE(x.copy(), h2Inv=m, w=w.copy()).marginalize(["Z"])
    with pytest.raises(ValueError, match="noSplitDims: no dimension named"):
        KDE(x.copy(), h2Inv=m, names=names, noSplitDims=["metallicity"])
    with pytest.raises(ValueError, match="errDims must be non-negative"):
        kde.pdf(q, errDims=[-1], errCov=np.eye(1))
    with pytest.raises(TypeError, match="marginalDims must be a list of int or str"):
        kde.marginalize("Z")  # a bare name, not a list of them
    with pytest.raises(TypeError, match="marginalDims must be a list of int or str, not None"):
        kde.marginalize(None)  # pyright: ignore[reportArgumentType]
    for bad in [1.0, True]:
        with pytest.raises(TypeError, match="marginalDims must be an int or a str"):
            kde.conditional(x0, marginalDims=[bad])  # pyright: ignore[reportArgumentType]


Sample = tuple[np.ndarray, np.ndarray, np.ndarray]


def _sample(result: Sample | list[Sample]) -> Sample:
    """
    A single-point conditional sample, narrowed from the batch type.

    Parameters
    ----------
    result : tuple of numpy.ndarray, or list of such tuples
        What conditional_sample() returned for one point.

    Returns
    -------
    tuple of numpy.ndarray
        result, checked to be a single (points, weights, aux) tuple.
    """
    assert isinstance(result, tuple)
    return result


def _samples(result: Sample | list[Sample]) -> list[Sample]:
    """
    A batch of conditional samples, narrowed from the single-point type.

    Parameters
    ----------
    result : tuple of numpy.ndarray, or list of such tuples
        What conditional_sample() returned for a batch of points.

    Returns
    -------
    list of tuple of numpy.ndarray
        result, checked to be a list.
    """
    assert isinstance(result, list)
    return result


def _same(a: Sample, b: Sample) -> bool:
    """
    Whether two conditional samples are identical.

    Parameters
    ----------
    a, b : tuple of numpy.ndarray
        The (points, weights, aux) tuples.

    Returns
    -------
    bool
        True if every array of a equals the corresponding array of b exactly.
    """
    return all(np.array_equal(p, q) for p, q in zip(a, b, strict=True))


def test_conditional_limits() -> None:
    """loLims/upLims become the binding's limitDims, act in the right direction, and broadcast."""
    x, w = make_points(1500, 4, 81)
    m = np.linalg.inv(0.2 * np.eye(4) + 0.8 * np.ones((4, 4)))
    kde = KDE(x.copy(), h2Inv=m, w=w.copy(), names=["mass", "age", "A_V", "Z"])
    bw = Bandwidth(kde.h2Inv)
    raw = kde.kernel_density
    lo = np.array([True, False, False, False])
    up = np.array([False, False, True, False])

    # Delegation: the masks become limitDims, with -1 for a lower limit and +1 for an upper one
    x0 = np.array([0.4, np.nan, 0.9, 0.1])
    got = _sample(kde.conditional_sample(x0, 0.0, marginalDims=["Z"], loLims=lo, upLims=up))
    want = cast(Sample, raw.conditionalSample(x0, 0.0, [3], bw, limitDims=[-1, 0, 1, 0]))
    assert _same(got, want)
    plain = _sample(kde.conditional_sample(x0, 0.0, marginalDims=["Z"]))
    assert not _same(got, plain)

    # A batch with masks that differ between rows
    rng = np.random.default_rng(82)
    xb = np.column_stack([rng.normal(0.0, 1.0, 4), np.full(4, np.nan), rng.normal(0.0, 1.0, 4), np.zeros(4)])
    lob = np.array([[True, False, False, False], [False] * 4, [False, False, True, False], [True, False, True, True]])
    upb = np.array([[False, False, True, False], [True, False, False, False], [False] * 4, [False] * 4])
    batch = _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], loLims=lob, upLims=upb))
    limits = upb.astype(np.int64) - lob.astype(np.int64)
    limits[:, 3] = 0
    for i, sample in enumerate(batch):
        assert _same(sample, cast(Sample, raw.conditionalSample(xb[i], 0.0, [3], bw, limitDims=limits[i])))

    # Broadcasting: an (nDim,) or (1, nDim) mask applies to every row, and may be mixed with a
    # full (M, nDim) one; a scalar False is no limits
    shared = _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], loLims=lo, upLims=up))
    tiled = _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], loLims=np.tile(lo, (4, 1)),
                                            upLims=np.tile(up, (4, 1))))
    assert all(_same(a, b) for a, b in zip(shared, tiled, strict=True))
    mixed = _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], loLims=lo[None, :],
                                            upLims=np.tile(up, (4, 1))))
    assert all(_same(a, b) for a, b in zip(shared, mixed, strict=True))
    xs = np.array([0.4, np.nan, np.nan, np.nan])
    assert _same(_sample(kde.conditional_sample(xs, 0.0, loLims=False)),
                 _sample(kde.conditional_sample(xs, 0.0)))

    # Direction: with one fixed dimension, a point that satisfies the limit keeps its weight and
    # position exactly; one that violates it is down-weighted
    tree_of = np.empty(1500, dtype=np.int64)
    tree_of[kde.aux] = np.arange(1500)
    for upper in [False, True]:
        pts, wts, aux = _sample(kde.conditional_sample(xs, 0.0, loLims=None if upper else lo,
                                                       upLims=lo if upper else None))
        rows_t = tree_of[aux]
        ok = kde.dataset[rows_t, 0] <= 0.4 if upper else kde.dataset[rows_t, 0] >= 0.4
        # every satisfying point is kept
        assert ok.sum() == np.count_nonzero(x[:, 0] <= 0.4 if upper else x[:, 0] >= 0.4)
        assert np.array_equal(wts[ok], kde.w[rows_t[ok]])
        assert np.array_equal(pts[ok], kde.dataset[rows_t[ok]][:, 1:])
        assert np.all(wts[~ok] < kde.w[rows_t[~ok]])
    # A limit that every point satisfies leaves every weight and position as it was
    for upper, value in [(False, x[:, 0].min() - 1.0), (True, x[:, 0].max() + 1.0)]:
        pts, wts, aux = _sample(kde.conditional_sample(np.array([value, np.nan, np.nan, np.nan]), 0.0,
                                                       loLims=None if upper else lo, upLims=lo if upper else None))
        assert len(aux) == 1500
        assert np.array_equal(wts, kde.w[tree_of[aux]])
        assert np.array_equal(pts, kde.dataset[tree_of[aux]][:, 1:])

    # No-ops: no masks, all-False masks, one mask alone, and limits only in a marginalized dimension
    # (where marking both, or a NaN, is not an error); the caller's masks are left unchanged
    x0m = np.array([0.4, np.nan, 0.9, np.nan])
    base = _sample(kde.conditional_sample(x0m, 0.0, marginalDims=[3]))
    both_z = np.array([False, False, False, True])
    for kwargs in [{}, {"loLims": None, "upLims": None}, {"loLims": np.zeros(4, dtype=bool)},
                   {"upLims": [False] * 4}, {"loLims": both_z, "upLims": both_z}]:
        assert _same(_sample(kde.conditional_sample(x0m, 0.0, marginalDims=["Z"], **kwargs)), base)
        assert _same(_sample(kde.conditional_sample(x0m, 0.0, marginalDims=[3], **kwargs)), base)
    assert np.array_equal(both_z, [False, False, False, True])

    # conditional(): the same points, names, and a marginal of sum(w') sqrt(det S) / pi^(|F| / 2)
    cond = _one(kde.conditional(x0, 0.0, marginalDims=["Z"], loLims=lo, upLims=up))
    assert cond.names == ["age"]
    order = np.argsort(cond.aux)
    pts, wts, aux = got
    assert np.array_equal(np.sort(aux), cond.aux[order])
    assert np.allclose(cond.dataset[order], pts[np.argsort(aux)], rtol=0.0, atol=1e-14)
    s = kde.marginalize(["age", "Z"]).h2Inv
    assert cond.marginal == pytest.approx(wts.sum() * np.sqrt(np.linalg.det(s)) / np.pi, rel=1e-10)
    conds = kde.conditional(xb, 0.0, marginalDims=[3], loLims=lob, upLims=upb)
    assert isinstance(conds, list) and len(conds) == 4
    for c, (_, wb, auxb) in zip(conds, batch, strict=True):
        assert np.array_equal(np.sort(c.aux), np.sort(auxb))
        assert c.w.sum() == pytest.approx(1.0) and len(wb) == c.dataset.shape[0]

    # Measurement errors on a limit dimension
    cov = np.stack([np.diag([0.01 * (i + 1)]) for i in range(4)])
    with_err = _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], errDims=["mass"], errCov=cov, loLims=lo))
    want_err = cast(list[Sample], raw.conditionalSample(xb, 0.0, [3], bw, [0], cov, limitDims=[-1, 0, 0, 0]))
    assert all(_same(a, b) for a, b in zip(with_err, want_err, strict=True))
    assert not _same(with_err[0], _samples(kde.conditional_sample(xb, 0.0, marginalDims=[3], errDims=["mass"],
                                                                  errCov=cov))[0])


def test_conditional_limits_errors() -> None:
    """Bad loLims/upLims raise, except where they fall only in a marginalized dimension."""
    x, w = make_points(500, 4, 91)
    kde = KDE(x, w=w, names=["mass", "age", "A_V", "Z"])
    x0 = np.array([0.4, np.nan, 0.9, np.nan])
    xb = np.stack([x0, x0, np.array([np.nan, np.nan, 0.9, np.nan])])
    lo = np.array([True, False, False, False])
    for method in [kde.conditional, kde.conditional_sample]:
        with pytest.raises(ValueError, match=r"entry \(0,\) is marked as both"):
            method(x0, loLims=lo, upLims=lo)
        with pytest.raises(ValueError, match=r"entry \(1,\) is marked as a limit but is not finite"):
            method(x0, upLims=[False, True, False, False])
        with pytest.raises(ValueError, match=r"entry \(2, 0\) is marked as a limit but is not finite"):
            method(xb, loLims=lo)  # broadcast to a row with NaN there
        with pytest.raises(ValueError, match=r"entry \(0,\) is marked as a limit but is not finite"):
            method(np.array([np.inf, np.nan, 0.9, np.nan]), upLims=lo)
        with pytest.raises(ValueError, match="loLims has shape"):
            method(x0, loLims=lo[:3])
        with pytest.raises(ValueError, match="upLims has shape"):
            method(x0, upLims=np.tile(lo, (3, 1)))
        with pytest.raises(TypeError, match="loLims must be a boolean array"):
            method(x0, loLims=[1, 0, 0, 0])
        with pytest.raises(TypeError, match="upLims must be a boolean array"):
            method(x0, upLims=np.array([0.0, 0.0, 1.0, 0.0]))
        # Not errors in a marginalized dimension
        method(x0, marginalDims=[3], loLims=[False, False, False, True], upLims=[False, False, False, True])
