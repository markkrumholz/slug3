"""
kde.py

Implements KDE, a Gaussian kernel density estimate over a numpy data set,
wrapping the compiled KernelDensity class.

:copyright: Copyright (c) 2026 Mark Krumholz
"""

from collections.abc import Sequence
from typing import Any, cast

import numpy as np

from ._slug import Bandwidth, KernelDensity, KernelDensityView


def _parse_h2inv(h2Inv: Any, ndim: int) -> np.ndarray:
    """
    Convert an inverse squared bandwidth specification to a matrix.

    Parameters
    ----------
    h2Inv : float or numpy.ndarray
        A float (the same value for every diagonal element), an array
        of ndim values (the diagonal), or an ndim x ndim matrix.
    ndim : int
        Number of dimensions.

    Returns
    -------
    numpy.ndarray
        The ndim x ndim matrix, as a new float64 array.

    Raises
    ------
    TypeError
        If h2Inv is neither a real number nor a numpy array.
    ValueError
        If an array has the wrong shape.
    """
    if isinstance(h2Inv, (int, float, np.integer, np.floating)) and not isinstance(h2Inv, bool):
        return float(h2Inv) * np.eye(ndim)
    if not isinstance(h2Inv, np.ndarray):
        raise TypeError("h2Inv must be None, a float, or a numpy array")
    arr = np.array(h2Inv, dtype=np.float64)
    if arr.shape == (ndim,):
        return np.diag(arr)
    if arr.shape == (ndim, ndim):
        return arr
    raise ValueError(f"h2Inv must be a float, or an array of shape ({ndim},) or ({ndim}, {ndim})")


def _silverman_h2inv(dataset: np.ndarray, w: np.ndarray) -> np.ndarray:
    """
    Compute an inverse squared bandwidth matrix by Silverman's rule.

    Parameters
    ----------
    dataset : numpy.ndarray, shape (N, d)
        The points.
    w : numpy.ndarray, shape (N,)
        Their weights.

    Returns
    -------
    numpy.ndarray
        The d x d matrix M = Sigma^-1 / 2, where Sigma is the weighted
        covariance of the data times the square of Silverman's factor
        (n_eff (d + 2) / 4)^(-1 / (d + 4)), n_eff = (sum w)^2 / sum w^2;
        the factor scales the bandwidth, so its square scales the
        covariance. The 1/2 converts the covariance of the Gaussian
        exp(-d^T Sigma^-1 d / 2) to the kernel exp(-d^T M d).

    Raises
    ------
    ValueError
        If the weights are not finite and non-negative, or are all zero,
        or the kernel covariance is singular (e.g. too few points, or a
        dimension with no spread).
    """
    d = dataset.shape[1]
    # Scale the weights by the largest first, so that squaring tiny (but
    # valid) weights cannot underflow
    w_max = float(np.max(w)) if w.size > 0 else 0.0
    if not (np.all(np.isfinite(w)) and np.all(w >= 0.0) and w_max > 0.0):
        raise ValueError("weights must be finite and non-negative, and not all zero")
    ws = w / w_max
    cov = np.atleast_2d(np.cov(dataset, rowvar=False, aweights=ws))
    neff = float(np.sum(ws)) ** 2 / float(np.sum(ws ** 2))
    factor = (neff * (d + 2) / 4.0) ** (-1.0 / (d + 4))
    kernel_cov = cov * factor ** 2
    try:
        h2inv = np.linalg.inv(kernel_cov) / 2.0
    except np.linalg.LinAlgError as err:
        raise ValueError("cannot compute a bandwidth: the data covariance is singular") from err
    return 0.5 * (h2inv + h2inv.T)


class KDE:
    """
    A Gaussian kernel density estimate over a numpy data set.

    Wraps the compiled KernelDensity class: the estimate at x is
    p(x) = sqrt(det M) / pi^(d / 2) sum_i w_i exp(-(x - x_i)^T M (x - x_i)),
    with the weights normalized to sum to one and M = h2Inv the inverse
    squared bandwidth matrix, evaluated to within a tolerance by a kd
    tree.

    The data set is not copied: building the estimate reorders dataset
    (and w) in place, and dataset is then made read-only, since the tree
    is built around it; aux maps the reordered points back to their
    original indices. The weights may be changed in place, after which
    reweight() must be called; h2Inv may also be changed in place, and
    takes effect on the next evaluation.

    Parameters
    ----------
    dataset : numpy.ndarray of float64, shape (N, nDim)
        The data set; C-contiguous and writeable, with every value
        finite. Reordered in place, then made read-only.
    h2Inv : float or numpy.ndarray, optional
        The inverse squared bandwidth matrix: a float (the same value
        for every diagonal element, with zero off-diagonal elements), an
        array of nDim values (the diagonal), or an nDim x nDim matrix.
        If None (the default), computed from the data by Silverman's
        rule (see Notes).
    w : numpy.ndarray of float64, shape (N,), optional
        The weight of each point: C-contiguous, writeable, finite,
        non-negative, and not all zero. Reordered in place along with
        dataset, and normalized in place to sum to one. If None (the
        default), equal weights.
    names : list of str, optional
        Names of the nDim quantities in the data set (default: none).
    aux : numpy.ndarray of int64, shape (N,), optional
        An integer label for each point (e.g. its row in a library on
        disk), C-contiguous and writeable; reordered in place along with
        dataset. If None (the default), each point's index in dataset as
        given.
    noSplitDims : list of int or str, optional
        Dimensions along which the kd tree is never split (default:
        none), as for KernelDensity; each given by its index or by its
        name (see names).
    leafSize : int, optional
        Maximum number of points in a leaf of the kd tree (default 16).

    Raises
    ------
    TypeError
        If an argument has the wrong type (in particular, if dataset or
        w is not a float64 numpy array, which would need copying).
    ValueError
        If an argument has the wrong shape or invalid values, or the
        automatic bandwidth cannot be computed.

    Attributes
    ----------
    dataset : numpy.ndarray of float, shape (N, nDim)
        The data set, in tree order (read-only array).
    w : numpy.ndarray of float, shape (N,)
        The weights, in tree order, normalized to sum to one. Elements
        may be changed; call reweight() afterwards.
    h2Inv : numpy.ndarray of float, shape (nDim, nDim)
        The inverse squared bandwidth matrix. Elements may be changed;
        the change takes effect on the next evaluation.
    names : list of str
        Names of the quantities in the data set (empty if not given).
    aux : numpy.ndarray of int64, shape (N,)
        Each point's label, in tree order (read-only array): by default
        its index in the data set as originally given; for a KDE from
        conditional(), its parent's label.
    nDim : int
        Number of dimensions.
    marginal : float or None
        For a KDE from conditional(), the parent's marginal density over
        the fixed dimensions at the fixed values (with limits, the
        density of the parent with its points clamped to the limits;
        see conditional()); otherwise None.
    kernel_density : KernelDensityView
        The underlying compiled kernel density estimate.

    Notes
    -----
    The automatic bandwidth follows Silverman's rule: the kernel
    covariance is the weighted covariance of the data times f^2, with
    f = (n_eff (d + 2) / 4)^(-1 / (d + 4)), d = nDim, and n_eff =
    (sum w)^2 / sum w^2 the effective number of points; then
    h2Inv = Sigma^-1 / 2, since the kernel is exp(-d^T h2Inv d). The
    kd tree's split dimensions are chosen with this same bandwidth.
    """

    def __init__(self, dataset: np.ndarray, h2Inv: float | np.ndarray | None = None,
                 w: np.ndarray | None = None, names: list[str] | None = None,
                 aux: np.ndarray | None = None, noSplitDims: Sequence[int | str] | None = None,
                 leafSize: int = 16) -> None:
        if not isinstance(dataset, np.ndarray) or dataset.ndim != 2:
            raise TypeError("dataset must be a 2D numpy array")
        n, ndim = dataset.shape
        weights = np.ones(n) if w is None else w
        if not isinstance(weights, np.ndarray):
            raise TypeError("w must be a numpy array")
        if weights.shape != (n,):
            raise ValueError(f"w must have shape ({n},)")
        self._names: list[str] = self._check_names(names, ndim)
        self._h2Inv: np.ndarray = (_silverman_h2inv(dataset, weights) if h2Inv is None
                                   else _parse_h2inv(h2Inv, ndim))
        bandwidth = Bandwidth(self._h2Inv)
        self._kde: KernelDensityView = KernelDensity(
            dataset, weights, aux, leafSize, bandwidth, self._dim_list(noSplitDims, "noSplitDims"))
        self._bandwidth: Bandwidth = bandwidth
        self._bandwidth_h2Inv: np.ndarray = self._h2Inv.copy()
        dataset.setflags(write=False)
        self._dataset: np.ndarray = dataset
        self._w: np.ndarray = weights
        self._aux: np.ndarray = self._kde.aux
        self._marginal: float | None = None
        self._owner: Any = None

    @classmethod
    def _from_kernel_density(cls, kde: KernelDensityView, h2Inv: np.ndarray,
                             names: list[str], marginal: float | None, owner: Any) -> "KDE":
        """
        Wrap an existing compiled kernel density estimate.

        Parameters
        ----------
        kde : KernelDensityView
            The estimate.
        h2Inv : numpy.ndarray, shape (nDim, nDim)
            Its inverse squared bandwidth matrix.
        names : list of str
            Names of its dimensions (empty or nDim of them).
        marginal : float or None
            Value of the marginal property.
        owner : Any
            Object that owns kde's points, kept alive with the KDE.

        Returns
        -------
        KDE
            A KDE whose dataset, w, and aux view kde's own points.
        """
        self = cls.__new__(cls)
        ndim = kde.nDim()
        self._names = cls._check_names(names, ndim)
        self._h2Inv = np.array(h2Inv, dtype=np.float64)
        self._kde = kde
        self._bandwidth = Bandwidth(self._h2Inv)
        self._bandwidth_h2Inv = self._h2Inv.copy()
        self._dataset = kde.x
        self._w = kde.w
        self._aux = kde.aux
        self._marginal = marginal
        self._owner = owner
        return self

    @staticmethod
    def _check_names(names: Any, ndim: int) -> list[str]:
        """
        Check a list of dimension names.

        Parameters
        ----------
        names : list of str or None
            The names; None means none.
        ndim : int
            Number of dimensions.

        Returns
        -------
        list of str
            The names (an empty list if None).

        Raises
        ------
        TypeError
            If names is not a list of str.
        ValueError
            If names is neither empty nor of length ndim.
        """
        if names is None:
            return []
        if not isinstance(names, list) or not all(isinstance(n, str) for n in cast(list[Any], names)):
            raise TypeError("names must be a list of str")
        checked = cast(list[str], names)
        if len(checked) not in (0, ndim):
            raise ValueError(f"names must be empty or have one entry per dimension ({ndim})")
        return checked

    def _dim_index(self, dim: Any, arg: str) -> int:
        """
        Resolve one dimension, given by index or by name, to its index.

        Parameters
        ----------
        dim : int or str
            The dimension: its index, or its name (see names).
        arg : str
            Name of the argument dim came from, for error messages.

        Returns
        -------
        int
            The dimension's index. An index is returned as it is (other
            than being checked to be non-negative), so an index not below
            nDim is left for the compiled code to reject.

        Raises
        ------
        ValueError
            If dim is a name not in names, or a negative index.
        TypeError
            If dim is neither an int nor a str.
        """
        if isinstance(dim, str):
            if dim not in self._names:
                raise ValueError(f"{arg}: no dimension named {dim!r}; the names are {self._names}")
            return self._names.index(dim)
        if isinstance(dim, (int, np.integer)) and not isinstance(dim, bool):
            index = int(dim)
            if index < 0:
                raise ValueError(f"{arg} must be non-negative, not {index}")
            return index
        raise TypeError(f"{arg} must be an int or a str, not {type(dim).__name__}")

    def _dim_list(self, dims: Any, arg: str) -> list[int]:
        """
        Resolve a list of dimensions, each given by index or by name, to their indices.

        Parameters
        ----------
        dims : sequence (e.g. list, tuple, or range) or numpy.ndarray of int or str, or None
            The dimensions, each as for _dim_index(); None means none.
        arg : str
            Name of the argument dims came from, for error messages.

        Returns
        -------
        list of int
            The dimensions' indices, in the order given (empty if dims is
            None).

        Raises
        ------
        ValueError
            If an entry is a name not in names, or a negative index.
        TypeError
            If dims is a str (a single name, not a sequence of them), or
            not a sequence or array, or an entry is neither an int nor a
            str.
        """
        if dims is None:
            return []
        if isinstance(dims, (str, bytes)) or not isinstance(dims, (Sequence, np.ndarray)):
            raise TypeError(f"{arg} must be a list of int or str, not {type(dims).__name__}")
        return [self._dim_index(d, arg) for d in dims]

    @staticmethod
    def _limit_mask(mask: Any, shape: tuple[int, ...], arg: str) -> np.ndarray:
        """
        Convert a limit mask to a writeable boolean array of a given shape.

        Parameters
        ----------
        mask : bool array_like or None
            The mask, broadcastable to shape; None means all False.
        shape : tuple of int
            The shape of x0.
        arg : str
            Name of the argument mask came from, for error messages.

        Returns
        -------
        numpy.ndarray of bool
            The mask, broadcast to shape, as a new array.

        Raises
        ------
        TypeError
            If mask is not boolean.
        ValueError
            If mask cannot be broadcast to shape.
        """
        if mask is None:
            return np.zeros(shape, dtype=bool)
        arr = np.asarray(mask)
        if arr.dtype != np.bool_:
            raise TypeError(f"{arg} must be a boolean array, not an array of {arr.dtype}")
        try:
            return np.array(np.broadcast_to(arr, shape))
        except ValueError:
            raise ValueError(f"{arg} has shape {arr.shape}, which cannot be broadcast to the shape of x0, "
                             f"{shape}") from None

    @classmethod
    def _limit_dims(cls, x0: np.ndarray, loLims: Any, upLims: Any, marginal: list[int]) -> np.ndarray | None:
        """
        Build the compiled code's limitDims from lower and upper limit masks.

        Parameters
        ----------
        x0 : numpy.ndarray of float, shape (nDim,) or (M, nDim)
            The point or points being conditioned on.
        loLims, upLims : bool array_like or None
            Masks of the entries of x0 that are lower or upper limits, each
            broadcastable to the shape of x0; None means none.
        marginal : list of int
            Indices of the dimensions marginalized over, whose entries in
            the masks are ignored.

        Returns
        -------
        numpy.ndarray of int64 or None
            limitDims, of the shape of x0: -1 for a lower limit, +1 for an
            upper limit, 0 otherwise; None if there are no limits.

        Raises
        ------
        TypeError
            If a mask is not boolean.
        ValueError
            If a mask cannot be broadcast to the shape of x0, an entry is
            marked as both a lower and an upper limit, or an entry marked
            as a limit is not finite (NaN or infinite) in x0.
        """
        if loLims is None and upLims is None:
            return None
        lo = cls._limit_mask(loLims, x0.shape, "loLims")
        up = cls._limit_mask(upLims, x0.shape, "upLims")
        if x0.ndim > 0:
            ndim = x0.shape[-1]
            ignored = [d for d in marginal if d < ndim]
            lo[..., ignored] = False
            up[..., ignored] = False
        both = np.argwhere(lo & up)
        if both.size > 0:
            raise ValueError(f"x0 entry {tuple(int(i) for i in both[0])} is marked as both a lower and an upper limit")
        # A limit at an infinite value would clamp points to infinity, and
        # so give NaN offsets
        bad = np.argwhere((lo | up) & ~np.isfinite(x0))
        if bad.size > 0:
            raise ValueError(f"x0 entry {tuple(int(i) for i in bad[0])} is marked as a limit but is not finite")
        if not (lo.any() or up.any()):
            return None
        return up.astype(np.int64) - lo.astype(np.int64)

    def _current_bandwidth(self) -> Bandwidth:
        """
        The Bandwidth for h2Inv as it now stands, rebuilt if it has been changed in place.

        Returns
        -------
        Bandwidth
            The bandwidth.
        """
        if not np.array_equal(self._h2Inv, self._bandwidth_h2Inv):
            self._bandwidth = Bandwidth(self._h2Inv)
            self._bandwidth_h2Inv = self._h2Inv.copy()
        return self._bandwidth

    @property
    def dataset(self) -> np.ndarray:
        """
        numpy.ndarray of float, shape (N, nDim) : the data set, in tree
        order (a read-only array).
        """
        return self._dataset

    @property
    def w(self) -> np.ndarray:
        """
        numpy.ndarray of float, shape (N,) : the weights, in tree order,
        normalized to sum to one. Elements may be changed in place; call
        reweight() afterwards.
        """
        return self._w

    @property
    def h2Inv(self) -> np.ndarray:
        """
        numpy.ndarray of float, shape (nDim, nDim) : the inverse squared
        bandwidth matrix. Elements may be changed in place; the change
        takes effect on the next evaluation.
        """
        return self._h2Inv

    @property
    def names(self) -> list[str]:
        """
        list of str : names of the quantities in the data set (empty if
        not given).
        """
        return self._names

    @property
    def aux(self) -> np.ndarray:
        """
        numpy.ndarray of int64, shape (N,) : each point's label, in tree
        order (a read-only array): by default its index in the data set
        as originally given; for a KDE from conditional(), its parent's
        label.
        """
        return self._aux

    @property
    def nDim(self) -> int:
        """
        int : number of dimensions.
        """
        return self._kde.nDim()

    @property
    def marginal(self) -> float | None:
        """
        float or None : for a KDE from conditional(), the parent's
        marginal density over the fixed dimensions at the fixed values
        (so the parent's density at (x0, y) is marginal times this KDE's
        density at y); otherwise None. For a conditional with limits
        (see conditional()), the same quantity for the parent with its
        points clamped to the limits, so not a density in the limit
        dimensions.
        """
        return self._marginal

    @property
    def kernel_density(self) -> KernelDensityView:
        """
        KernelDensityView : the underlying compiled kernel density
        estimate.
        """
        return self._kde

    def reweight(self) -> None:
        """
        Bring the estimate up to date after the weights are changed in place.

        Renormalizes w in place to sum to one, and recomputes the kd
        tree's node weight sums. Costs O(N), in parallel. Like changing
        the weights in place, this must not happen while the estimate is
        being evaluated (pdf() or conditional(), e.g. from another
        thread): reweighting is not synchronized with evaluations.

        Raises
        ------
        ValueError
            If the weights are not finite and non-negative, or are all
            zero.
        """
        self._kde.reweight()

    def pdf(self, x: Any, relTol: float = 1e-2, absTol: float = 1e-8,
            bandwidth: Bandwidth | None = None, errDims: Sequence[int | str] | None = None,
            errCov: Any = None) -> float | np.ndarray:
        """
        Evaluate the kernel density estimate at one or more points.

        Parameters
        ----------
        x : array_like of float, shape (nDim,) or (M, nDim)
            One point, or M of them. Coordinates may be NaN, to evaluate
            the marginal density over the other dimensions.
        relTol : float, optional
            Relative tolerance: stop once the uncertainty is less than
            relTol times the estimate (default 1e-2).
        absTol : float, optional
            Absolute tolerance: stop once the estimate plus its
            uncertainty is less than absTol (default 1e-8).
        bandwidth : Bandwidth, optional
            The kernel's bandwidth, in place of h2Inv (e.g. h2Inv
            convolved with measurement errors; see
            Bandwidth.convolveCov()); if None (the default), h2Inv.
        errDims : list of int or str, optional
            Dimensions with measurement errors (default: none), each
            given by its index or by its name (see names); each must be
            specified (not NaN) in every point. Requires errCov.
        errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
            Covariance matrices of the measurement errors in errDims, in
            that order (nErr = len(errDims)): one shared by every point,
            or one per point. Each point's kernel is convolved with its
            own errors (see Bandwidth.convolveCov()), so that the result
            is the density of measuring that point with those errors.

        Returns
        -------
        float or numpy.ndarray of float
            The estimate, normalized to unit integral (over the
            specified dimensions, for a point with NaNs); a float for
            one point.

        Raises
        ------
        ValueError
            If errDims names a dimension not in names, or holds a
            negative index; or as for KernelDensity.pdf().
        TypeError
            If errDims is not a list of int or str.

        Notes
        -----
        Several points are evaluated in parallel, one per thread at a
        time, without the GIL, each convolving its own errors in the
        thread that evaluates it.
        """
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        return self._kde.pdf(x, relTol, absTol, bw, self._dim_list(errDims, "errDims"), errCov)

    def neighbors(self, x: Any, nNeighbor: Any, bandwidth: Bandwidth | list[Bandwidth] | None = None,
                  errDims: Sequence[int | str] | None = None, errCov: Any = None,
                  loLims: Any = None, upLims: Any = None) -> tuple[np.ndarray, np.ndarray]:
        """
        Find the nearest neighbors of one or more points among the estimate's points.

        Parameters
        ----------
        x : array_like of float, shape (nDim,) or (M, nDim)
            One point, or M of them. Coordinates may be NaN, to judge
            nearness only in the other dimensions.
        nNeighbor : int or array_like of int
            Number of neighbors to find for each point: one for every
            point, or (for M points) one per point.
        bandwidth : Bandwidth or list of Bandwidth, optional
            The metric, in which the squared distance between points
            separated by d is d^T M d: one for every point, or (for M
            points, without errCov) a list of one per point; if None
            (the default), h2Inv, so that distances are in units of the
            kernel's bandwidth.
        errDims : list of int or str, optional
            Dimensions with measurement errors (default: none), each
            given by its index or by its name (see names); each must be
            specified (not NaN) in every point. Requires errCov.
        errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
            Covariance matrices of the measurement errors in errDims, as
            for pdf(): each point's metric is convolved with its errors.
        loLims : bool array_like, broadcastable to the shape of x, optional
            True for each entry of x that is a lower limit on that
            dimension, rather than an exact value (default: none), as for
            conditional(); e.g. shape (nDim,) marks the same dimensions
            for every point of a batch. Any entry marked must be finite
            in x. A limit may also have measurement errors (see errDims).
        upLims : bool array_like, broadcastable to the shape of x, optional
            As loLims, for upper limits; no entry may be marked in both.

        Returns
        -------
        idx : numpy.ndarray of int64, shape (k,) or (M, k)
            Indices of the neighbors in dataset (and w and aux), nearest
            first, with k the most neighbors found for any point; a
            point for which fewer were found is padded with -1.
        dist2 : numpy.ndarray of float, shape (k,) or (M, k)
            Their squared distances in the metric (with limits, to the
            points as clamped; see Notes), padded with NaN.

        Raises
        ------
        ValueError
            If errDims names a dimension not in names, or holds a
            negative index; if loLims or upLims cannot be broadcast to
            the shape of x, marks an entry that is not finite in x, or
            both mark the same entry; or as for KernelDensity.neighbors().
        TypeError
            If errDims is not a list of int or str, or loLims or upLims
            is not boolean.

        Notes
        -----
        A limit replaces each data point's coordinate p in that
        dimension by min(p, x) for a lower limit, or max(p, x) for an
        upper limit, before measuring its distance from x, as
        conditional() does: a point on the allowed side of the limit is
        as near as if it matched x exactly in that dimension, while one
        on the other side is as far as from an exact value.

        An exact search; several points are searched around in parallel,
        one per thread at a time, without the GIL.
        """
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        nn = nNeighbor.tolist() if isinstance(nNeighbor, np.ndarray) else nNeighbor
        xarr = np.asarray(x, dtype=float)
        idx, dist2 = self._kde.neighbors(xarr, nn, bw, self._dim_list(errDims, "errDims"), errCov,
                                         limitDims=self._limit_dims(xarr, loLims, upLims, []))
        return np.asarray(idx), np.asarray(dist2)

    def percentile(self, dim: int | str, pct: Any, relTol: float = 1e-2, absTol: float = 1e-8,
                   bandwidth: Bandwidth | None = None) -> float | np.ndarray:
        """
        Compute one-dimensional percentiles of the estimate.

        Parameters
        ----------
        dim : int or str
            The dimension: its index, or its name (see names).
        pct : float or array_like of float
            The percentile(s), each in (0, 100).
        relTol : float, optional
            Relative tolerance, in probability (default 1e-2); see
            Returns.
        absTol : float, optional
            Absolute tolerance, in probability (default 1e-8); see
            Returns.
        bandwidth : Bandwidth, optional
            The kernel's bandwidth, in place of h2Inv; if None (the
            default), h2Inv.

        Returns
        -------
        float or numpy.ndarray of float
            For each percentile, a value t of dimension dim at which the
            estimate's marginal cumulative distribution in dim, F,
            satisfies abs(F(t) - p) <= max(absTol, relTol * min(p, 1 - p)),
            with p = pct / 100 (guaranteed); a float for a float pct,
            otherwise an array of pct's shape. For a conditional estimate
            (from conditional()), these are percentiles of the posterior.

        Raises
        ------
        ValueError
            If dim is a name not in names, or a negative index; or as for
            KernelDensity.percentile() (e.g. an index not below nDim).
        TypeError
            If dim is neither an int nor a str.

        Notes
        -----
        A tree walk that brackets the percentile between bounds on F from
        a cut through the tree, refined near the percentile (see
        KernelDensity.percentile()); several percentiles are computed in
        parallel, without the GIL.
        """
        index = self._dim_index(dim, "dim")
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        return self._kde.percentile(index, pct, relTol, absTol, bw)

    def conditional(self, x0: Any, massTol: float = 1e-2, marginalDims: Sequence[int | str] | None = None,
                    leafSize: int = 16, bandwidth: Bandwidth | None = None,
                    errDims: Sequence[int | str] | None = None, errCov: Any = None,
                    loLims: Any = None, upLims: Any = None) -> "KDE | list[KDE]":
        """
        Condition the estimate on values of some dimensions, optionally marginalizing over others.

        Parameters
        ----------
        x0 : array_like of float, shape (nDim,) or (M, nDim)
            One point, or M of them. A finite value fixes that
            dimension (to an exact value, or a limit; see loLims and
            upLims); NaN keeps it as a dimension of the result. Values
            for dimensions in marginalDims are ignored.
        massTol : float, optional
            Largest fraction of the conditional estimate's total weight
            that may be dropped, in [0, 1) (default 1e-2); the result is
            within L1 distance 2 massTol of the exact conditional
            density.
        marginalDims : list of int or str, optional
            Dimensions to marginalize over (default: none), each given by
            its index or by its name (see names).
        leafSize : int, optional
            Leaf size of the result's kd tree (default 16).
        bandwidth : Bandwidth, optional
            The kernel's bandwidth, in place of h2Inv (e.g. h2Inv
            convolved with measurement errors; see
            Bandwidth.convolveCov()); if None (the default), h2Inv.
        errDims : list of int or str, optional
            Dimensions with measurement errors (default: none), each
            given by its index or by its name (see names); each must be
            fixed (finite, and not in marginalDims) in every point.
            Requires errCov.
        errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
            Covariance matrices of the measurement errors in errDims, as
            for pdf(). Each point's kernel is convolved with its own
            errors before conditioning, so that the result is the
            posterior given a measurement of that point with those
            errors.
        loLims : bool array_like, broadcastable to the shape of x0, optional
            True for each entry of x0 that is a lower limit on that
            dimension, rather than an exact value (default: none); e.g.
            shape (nDim,) marks the same dimensions for every point of a
            batch. Entries for dimensions in marginalDims are ignored;
            any other entry marked must be finite in x0. A limit may
            also have measurement errors (see errDims).
        upLims : bool array_like, broadcastable to the shape of x0, optional
            As loLims, for upper limits; no entry may be marked in both.

        Returns
        -------
        KDE or list of KDE
            The conditional estimate p(y | x0) over the kept dimensions,
            with its names taken from this KDE's, its marginal set to
            this KDE's marginal density at x0 (but see Notes for
            limits), and each point's aux label carried over from this
            KDE; a list of one per point for M points.

        Raises
        ------
        ValueError
            If marginalDims or errDims names a dimension not in names, or
            holds a negative index; if loLims or upLims cannot be
            broadcast to the shape of x0, marks an entry that is not
            finite in x0, or both mark the same entry; or as for
            KernelDensity.conditional().
        TypeError
            If marginalDims or errDims is not a list of int or str, or
            loLims or upLims is not boolean.

        Notes
        -----
        A limit replaces each data point's coordinate x in that
        dimension by min(x, x0) for a lower limit, or max(x, x0) for an
        upper limit, before conditioning as usual: a point that
        satisfies the limit counts as though it matched x0 exactly,
        while one that violates it is weighted and shifted as for an
        exact value. Equivalently, the offset x0 - x from the point to
        x0 becomes max(x0 - x, 0) for a lower limit and min(x0 - x, 0)
        for an upper limit (see KernelDensity.conditional()). The
        result's marginal is then the density at x0 of this estimate
        with its points so clamped, which is not a density in the limit
        dimensions.

        Several points are conditioned on in parallel, one per thread at
        a time, without the GIL.
        """
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        marginal = self._dim_list(marginalDims, "marginalDims")
        x0arr = np.asarray(x0, dtype=float)
        result = self._kde.conditional(x0arr, massTol, marginal, bw, leafSize, self._dim_list(errDims, "errDims"),
                                       errCov, limitDims=self._limit_dims(x0arr, loLims, upLims, marginal))
        if isinstance(result, list):
            return [self._wrap_conditional(cd) for cd in cast(list[Any], result)]
        return self._wrap_conditional(result)

    def conditional_sample(self, x0: Any, massTol: float = 1e-2, marginalDims: Sequence[int | str] | None = None,
                           bandwidth: Bandwidth | None = None, errDims: Sequence[int | str] | None = None,
                           errCov: Any = None, loLims: Any = None, upLims: Any = None,
                           ) -> "tuple[np.ndarray, np.ndarray, np.ndarray] | list[tuple[np.ndarray, np.ndarray, np.ndarray]]":
        """
        Find the sample points, weights, and aux labels of a conditional estimate, without building it.

        The same points, weights, and aux labels conditional() keeps,
        e.g. for storing a conditional estimate and rebuilding it later:
        a KDE
        over them, with dataset the points, w the weights, and h2Inv the
        conditional kernel metric -- the block over the kept dimensions
        of the bandwidth reduced over marginalDims (or of the bandwidth
        convolved with the errors, if errCov is given) -- is the
        conditional estimate.

        Parameters
        ----------
        x0 : array_like of float, shape (nDim,) or (M, nDim)
            As for conditional().
        massTol : float, optional
            As for conditional() (default 1e-2).
        marginalDims : list of int or str, optional
            As for conditional() (default: none).
        bandwidth : Bandwidth, optional
            As for conditional(); if None (the default), h2Inv.
        errDims : list of int or str, optional
            As for conditional() (default: none).
        errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
            As for conditional().
        loLims : bool array_like, broadcastable to the shape of x0, optional
            As for conditional() (default: none).
        upLims : bool array_like, broadcastable to the shape of x0, optional
            As for conditional() (default: none).

        Returns
        -------
        tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray), or list of such tuples
            The points kept, shape (K, nR), in the kept dimensions (those
            NaN in x0 and not in marginalDims, in increasing order); their
            weights, shape (K,); and their aux labels, shape (K,), each
            that of the point in this KDE it came from (see aux); all in
            increasing order of weight. A list of one such tuple per
            point for M points. The weights are not normalized (see
            KernelDensity.conditionalSample()).

        Raises
        ------
        ValueError
            As for conditional().
        TypeError
            As for conditional().

        Notes
        -----
        Limits act as for conditional(). Several points are handled in
        parallel, one per thread at a time, without the GIL.
        """
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        marginal = self._dim_list(marginalDims, "marginalDims")
        x0arr = np.asarray(x0, dtype=float)
        result = self._kde.conditionalSample(x0arr, massTol, marginal, bw, self._dim_list(errDims, "errDims"),
                                             errCov, limitDims=self._limit_dims(x0arr, loLims, upLims, marginal))
        if isinstance(result, list):
            return [(x, w, aux) for x, w, aux in cast(list[tuple[np.ndarray, np.ndarray, np.ndarray]], result)]
        x, w, aux = cast(tuple[np.ndarray, np.ndarray, np.ndarray], result)
        return x, w, aux

    def marginalize(self, marginalDims: Sequence[int | str], leafSize: int = 16,
                    bandwidth: Bandwidth | None = None) -> "KDE":
        """
        Marginalize the estimate over some dimensions.

        Parameters
        ----------
        marginalDims : list of int or str
            Dimensions to marginalize over, each given by its index or by
            its name (see names): distinct, below nDim, and leaving at
            least one; may be empty, for a copy.
        leafSize : int, optional
            Leaf size of the result's kd tree (default 16).
        bandwidth : Bandwidth, optional
            The kernel's bandwidth, in place of h2Inv; if None (the
            default), h2Inv.

        Returns
        -------
        KDE
            The marginal estimate over the remaining dimensions: the
            same points, in those dimensions, with the same weights and
            aux labels, and h2Inv the bandwidth reduced over
            marginalDims (its Schur complement). Its names are this
            KDE's for the remaining dimensions, and its marginal None.
            Its pdf(y) equals this KDE's pdf() at the point with y in
            the remaining dimensions and NaN in marginalDims.

        Raises
        ------
        ValueError
            If marginalDims names a dimension not in names, or holds a
            negative index; or as for KernelDensity.marginalize().
        TypeError
            If marginalDims is not a list of int or str (including if it
            is None).

        Notes
        -----
        Copies every point (in parallel), then builds the result's
        tree, without the GIL.
        """
        # Unlike the optional dimension arguments elsewhere, marginalDims
        # is required here: None must not quietly mean [] (a copy)
        if marginalDims is None:
            raise TypeError("marginalDims must be a list of int or str, not None")
        bw = self._current_bandwidth() if bandwidth is None else bandwidth
        cd = self._kde.marginalize(self._dim_list(marginalDims, "marginalDims"), bw, leafSize)
        names = [self._names[d] for d in cd.dims()] if self._names else []
        return KDE._from_kernel_density(cd.kde(), cd.bandwidth().h2Inv(), names, None, cd)

    def _wrap_conditional(self, cd: Any) -> "KDE":
        """
        Wrap a ConditionalDensity as a KDE.

        Parameters
        ----------
        cd : ConditionalDensity
            The conditional density, from this KDE's kernel density.

        Returns
        -------
        KDE
            A KDE over cd's points (see conditional()), keeping cd alive.
        """
        dims = cd.dims()
        names = [self._names[d] for d in dims] if self._names else []
        return KDE._from_kernel_density(cd.kde(), cd.bandwidth().h2Inv(), names, cd.marginal(), cd)
