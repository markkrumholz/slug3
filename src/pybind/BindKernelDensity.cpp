/**
 * @file BindKernelDensity.cpp
 * @author Mark Krumholz
 * @brief Python bindings for kden::KernelDensity and kden::ConditionalDensity
 * @date 2026-10-16
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 * @details
 * kden::KernelDensity itself is bound as KernelDensityView, with all
 * its methods: it is what ConditionalDensity.kde() returns, an
 * estimate over points the ConditionalDensity owns. The Python
 * KernelDensity (PyKernelDensity below) derives from it, adding a
 * constructor that views numpy arrays owned by Python and reorders
 * them in place (see BindKden.hpp).
 */

#include "BindKden.hpp"
#include "../kden/Bandwidth.hpp"
#include "../kden/KernelDensity.hpp"
#include "Bindings.hpp"
#include <algorithm>
#include <cstddef>
#include <memory>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // NOLINT(misc-include-cleaner); needed for list/vector conversions
#include <string_view>
#include <utility>
#include <vector>

namespace {

    /**
     * @struct PyKDEArrays
     * @brief The numpy arrays a Python KernelDensity views, and its C++ view of them
     */
    struct PyKDEArrays
    {
        py::array_t<double> x_;             /**< Positions, N x nDim, owned by Python */
        py::array_t<double> w_;             /**< Weights, N, owned by Python */
        py::array_t<kdenbind::Aux> aux_;    /**< Auxiliary data, N, owned by Python */
        kdenbind::KDEData view_;            /**< C++ view of x_, w_, and aux_ */
    };

    /**
     * @class PyKernelDensity
     * @brief A KernelDensity over numpy arrays, holding references to them
     * @details
     * The arrays are a base, so they (and the view of them) exist
     * before the KernelDensity base is built over the view.
     */
    class PyKernelDensity : public PyKDEArrays, public kdenbind::KDE
    {
    public:

        /**
         * @brief Build the estimate over a set of arrays
         * @param arrays The arrays and the view of them
         * @param leafSize As for KernelDensity
         * @param splitBandwidth As for KernelDensity
         * @param noSplitDims As for KernelDensity
         */
        PyKernelDensity(PyKDEArrays arrays, const std::size_t leafSize, const kden::Bandwidth& splitBandwidth,
            const std::vector<std::size_t>& noSplitDims) :
            PyKDEArrays(std::move(arrays)),
            kdenbind::KDE(this->view_, leafSize, splitBandwidth, noSplitDims)
        {}
    };

} // namespace

static constexpr std::string_view viewClassDocstring = R"doc(A kernel density estimate over points it does not own.

The base of KernelDensity, with all its methods; on its own, it is
what ConditionalDensity.kde() returns, an estimate over points the
ConditionalDensity owns. See KernelDensity for the estimate itself.)doc";

static constexpr std::string_view classDocstring = R"doc(A kernel density estimate built on a kd tree, over points held in numpy arrays.

The estimate at x is p(x) = A sum_i w_i exp(-(x - x_i)^T M (x - x_i)),
with M the inverse squared bandwidth matrix (a Bandwidth, passed to
each evaluation) and A = sqrt(det M) / pi^(nDim / 2), and the weights
w_i normalized to sum to one, so that p integrates to one.

Like KDTree, it views the arrays it is given rather than copying them:
they must be C-contiguous and writeable, of exactly the right type,
and building the estimate reorders them in place (and normalizes the
weights in place). It keeps the arrays alive; changing their contents
afterwards invalidates it.)doc";

static constexpr std::string_view constructorDocstring = R"doc(Build a kernel density estimate over a set of weighted points, reordering them in place.

Parameters
----------
x : numpy.ndarray of float64, shape (N, nDim)
    The kernel centers; C-contiguous and writeable. Every coordinate
    must be finite. Reordered in place.
w : numpy.ndarray of float64, shape (N,), optional
    The weights; C-contiguous and writeable, finite, non-negative, and
    not all zero. Reordered in place along with x, and rescaled in
    place to sum to one. If None (the default), a new array of equal
    weights is made.
aux : numpy.ndarray of int64, shape (N,), optional
    Auxiliary data, as for KDTree; if None (the default), a new array
    holding 0, ..., N - 1.
leafSize : int, optional
    Maximum number of points in a leaf (default 16).
splitBandwidth : Bandwidth, optional
    Metric used to choose split dimensions (default: Euclidean).
noSplitDims : list of int, optional
    Dimensions along which no node is split (default: none), e.g.
    dimensions that evaluations will always leave unspecified.

Raises
------
TypeError
    If x, w, or aux is not a numpy array of the right type.
ValueError
    If an array has the wrong shape, is not C-contiguous or writeable,
    or holds invalid values; or leafSize, splitBandwidth, or
    noSplitDims is invalid.)doc";

static constexpr std::string_view nodeWDocstring = R"doc(Sum of the weights of a node's points.

Parameters
----------
idx : int
    Index of the node.

Returns
-------
w : float
    The sum (the weights sum to one over the whole tree).

Raises
------
IndexError
    If idx is out of range.)doc";

static constexpr std::string_view wDocstring = R"doc(The weights, in tree order.

Returns
-------
w : numpy.ndarray of float, shape (N,)
    A writeable view of the (reordered, normalized) weight array. The
    weights may be changed in place; call reweight() afterwards.)doc";

static constexpr std::string_view reweightDocstring = R"doc(Bring the estimate up to date after its weights are changed in place.

The weights (w) may be changed in place, but the positions may not:
the tree is built around them. After changing the weights, call this
to renormalize them to sum to one, in place, and recompute every
node's weight sum. Costs O(N), in parallel (without the GIL).

Reweighting is not synchronized with evaluation: like changing the
weights in place, it must not happen while the estimate is being
evaluated (pdf() or conditional(), e.g. from another thread).

Raises
------
ValueError
    If the weights are not finite and non-negative, or are all zero.)doc";

static constexpr std::string_view pdfDocstring = R"doc(Evaluate the kernel density estimate at one or more points, to within a tolerance.

Parameters
----------
x : array_like of float, shape (nDim,) or (M, nDim)
    One point, or M of them. Coordinates may be NaN, to evaluate the
    marginal density over the other dimensions.
relTol : float, optional
    Relative tolerance: stop once the uncertainty is less than relTol
    times the estimate (default 1e-2).
absTol : float, optional
    Absolute tolerance: stop once the estimate plus its uncertainty is
    less than absTol (default 1e-8).
bandwidth : Bandwidth or sequence of Bandwidth, optional
    The kernel's inverse squared bandwidth matrix: None (the default)
    for the identity, one Bandwidth for every point, or (for M points,
    without errCov) a sequence of M. A bandwidth not reduced for a
    point's NaNs is reduced automatically (once for the whole batch, if
    every point shares one pattern).
errDims : list of int, optional
    Dimensions with measurement errors (default: none); each must be
    specified (not NaN) in every point. Requires errCov.
errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
    Covariance matrices of the measurement errors in errDims (in that
    order, nErr = len(errDims)): one shared by every point, or one per
    point; each symmetric and positive semi-definite. Each point's
    kernel is convolved with its errors (see Bandwidth.convolveCov()),
    so that the result is the density of measuring that point with
    those errors.

Returns
-------
pdf : float or numpy.ndarray of float
    The estimate, normalized to unit integral (over the specified
    dimensions, for a point with NaNs); a float for one point.

Raises
------
ValueError
    If x or a bandwidth has the wrong number of dimensions, a bandwidth
    was reduced for a different pattern of NaNs, or a bandwidth is
    singular over the specified dimensions; if errDims is given without
    errCov, has a dimension out of range, repeated, or NaN in a point,
    errCov has the wrong shape, or is not finite, symmetric, and
    positive semi-definite, or a sequence of bandwidths is given with
    errCov.

Notes
-----
A batch runs in parallel, one point per thread at a time, without the
GIL.)doc";

static constexpr std::string_view conditionalDocstring = R"doc(Condition the estimate on values of some dimensions, optionally marginalizing over others.

Parameters
----------
x0 : array_like of float, shape (nDim,) or (M, nDim)
    One point or M of them. A finite value fixes that dimension; NaN
    keeps it as a dimension of the result. Values for dimensions in
    marginalDims are ignored.
massTol : float, optional
    Largest fraction of the conditional estimate's total weight that
    may be dropped, in [0, 1) (default 1e-2); 0 keeps every point with
    non-zero weight. The result is within L1 distance 2 massTol of the
    exact conditional density.
marginalDims : list of int, optional
    Dimensions to marginalize over (default: none).
bandwidth : Bandwidth, optional
    The kernel's inverse squared bandwidth matrix (default: identity);
    must not be reduced.
leafSize : int, optional
    Leaf size of the result's tree (default 16).
errDims : list of int, optional
    Dimensions with measurement errors (default: none); each must be
    fixed (finite, and not in marginalDims) in every point. Requires
    errCov.
errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
    Covariance matrices of the measurement errors in errDims, as for
    pdf(). Each point's kernel is convolved with its errors before
    conditioning, so that the result is the posterior given a
    measurement of that point with those errors.
limitDims : array_like of int, shape (nDim,) or (M, nDim), optional
    Which fixed values are limits rather than exact (default None:
    none are). One element per dimension, each -1, 0, or +1: for a
    dimension x0 fixes, 0 fixes it exactly, as without limitDims; -1
    makes x0's value a lower limit on it, and +1 an upper limit. Shape
    (nDim,) applies to every point; (M, nDim), only for M points, gives
    each point its own. Elements for dimensions x0 does not fix (NaN,
    or in marginalDims) have no effect. See Notes.

Returns
-------
conditional : ConditionalDensity or list of ConditionalDensity
    The conditional estimate p(y | x0) over the kept dimensions; a
    list of one per point for M points.

Raises
------
ValueError
    If x0 or bandwidth has the wrong number of dimensions, bandwidth
    is reduced, marginalDims is invalid, x0 fixes no dimension or
    every dimension, massTol is not in [0, 1), the bandwidth's blocks
    are not positive definite, or every point's conditional weight
    underflows to zero; if errDims or errCov is invalid, as for pdf();
    or if limitDims has the wrong shape or a value other than -1, 0, or
    +1, or makes an infinite value of x0 a limit.
TypeError
    If limitDims is not None or an array_like of integers.

Notes
-----
With a = x0_F - x_F, for a library point x, in the fixed dimensions
F, each point's weight in the result is its weight times exp(-a^T S
a), and its position is shifted by -K a, with S and K functions of the
bandwidth alone. A limit changes only a: for a lower limit, its element
becomes max(x0 - x, 0), and for an upper limit, min(x0 - x, 0), so that
a point on the allowed side of the limit is weighted and shifted as if
it lay exactly on it. The result's marginal() is then the density at
x0, in the fixed dimensions, of the estimate with its points so moved,
rather than the marginal density of the estimate itself.

A batch runs in parallel, one point per thread at a time, without the
GIL.)doc";

static constexpr std::string_view conditionalSampleDocstring = R"doc(Find the sample points, weights, and auxiliary data of a conditional estimate, without building it.

The same points, weights, and auxiliary data conditional() keeps, for
storing a conditional estimate (e.g. on disk) and rebuilding it later: a
KernelDensity over them, with the conditional kernel metric -- the block
over the kept dimensions of the bandwidth reduced over marginalDims (with
errors, of that bandwidth convolved with them) -- is the conditional
estimate.

Parameters
----------
x0 : array_like of float, shape (nDim,) or (M, nDim)
    As for conditional().
massTol : float, optional
    As for conditional() (default 1e-2).
marginalDims : list of int, optional
    As for conditional() (default: none).
bandwidth : Bandwidth, optional
    As for conditional() (default: identity).
errDims : list of int, optional
    As for conditional() (default: none).
errCov : array_like of float, shape (nErr, nErr) or (M, nErr, nErr), optional
    As for conditional().
limitDims : array_like of int, shape (nDim,) or (M, nDim), optional
    As for conditional() (default None: no limits).

Returns
-------
sample : tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray), or list of such tuples
    The points kept, shape (K, nR), in the kept dimensions (those NaN in
    x0 and not in marginalDims, in increasing order); their weights,
    shape (K,); and their auxiliary data (int64), shape (K,), each that
    of the point it came from (see aux); all in increasing order of
    weight. The weights are not
    normalized: their sum times sqrt(det S) / pi^(nF / 2), with S the
    bandwidth reduced to the nF fixed dimensions, is the marginal
    density at x0 (conditional()'s marginal(); see its Notes for its
    meaning with limitDims). A list of one tuple per point for M points.

Raises
------
ValueError
    As for conditional().
TypeError
    As for conditional().

Notes
-----
A batch runs in parallel, one point per thread at a time, without the
GIL.)doc";

static constexpr std::string_view marginalizeDocstring = R"doc(Marginalize the estimate over some dimensions.

The marginal estimate over the remaining dimensions: the same points,
in those dimensions, with the same weights and auxiliary data, and the
kernel metric the bandwidth reduced over marginalDims (its Schur
complement). Its pdf(y) equals this estimate's pdf() at the point with
y in the remaining dimensions and NaN in marginalDims.

Parameters
----------
marginalDims : list of int
    Dimensions to marginalize over: distinct, below nDim, and leaving at
    least one; may be empty, for a copy.
bandwidth : Bandwidth, optional
    The kernel's inverse squared bandwidth matrix (default: identity);
    must not be reduced.
leafSize : int, optional
    Leaf size of the result's tree (default 16).

Returns
-------
marginal : ConditionalDensity
    The marginal estimate over the remaining dimensions (see dims()),
    with marginal() 1, since no dimension is fixed.

Raises
------
ValueError
    If marginalDims has a dimension not below nDim or a repeated one,
    or leaves no dimension; if bandwidth has the wrong number of
    dimensions or is reduced; or if its block over marginalDims is not
    positive definite.

Notes
-----
Copies every point (in parallel), then builds the result's tree,
without the GIL.)doc";

static constexpr std::string_view percentileDocstring = R"doc(Compute one-dimensional percentiles of the estimate.

Parameters
----------
dim : int
    The dimension.
pct : float or array_like of float
    The percentile(s), each in (0, 100).
relTol : float, optional
    Relative tolerance, in probability (default 1e-2); see Returns.
absTol : float, optional
    Absolute tolerance, in probability (default 1e-8); see Returns.
bandwidth : Bandwidth, optional
    The kernel's inverse squared bandwidth matrix (default: identity);
    must not be reduced.

Returns
-------
t : float or numpy.ndarray of float
    For each percentile, a value t of dimension dim at which the
    estimate's marginal cumulative distribution in dim, F, satisfies
    abs(F(t) - p) <= max(absTol, relTol * min(p, 1 - p)), with p = pct / 100
    -- guaranteed, with the same relative standard in both tails; a
    float for a float pct, otherwise an array of pct's shape.

Raises
------
ValueError
    If dim is not below nDim, a pct is not in (0, 100), a tolerance is
    negative, bandwidth has the wrong number of dimensions or is reduced,
    the estimate has no points, or the bandwidth's marginal in dim is
    not positive.

Notes
-----
A tree walk: a cut through the tree bounds F above and below, and so
brackets the percentile; the cut is refined where it matters, near the
percentile, until the bounds meet the tolerance. This is fast in a
dimension the tree splits along; in one in noSplitDims (e.g. an
inference quantity of a cluster_slug library), every node spans the
whole range, so the walk reaches nearly every point, which is still
correct but much slower. Several percentiles are computed in parallel,
without the GIL.)doc";

static constexpr std::string_view condPercentileDocstring = R"doc(Compute one-dimensional percentiles of the conditional density.

Parameters
----------
dim : int
    Index of the dimension among the kept ones (see dims()).
pct : float or array_like of float
    The percentile(s), each in (0, 100).
relTol : float, optional
    As for KernelDensity.percentile() (default 1e-2).
absTol : float, optional
    As for KernelDensity.percentile() (default 1e-8).

Returns
-------
t : float or numpy.ndarray of float
    As for KernelDensity.percentile(), with the conditional kernel
    metric.

Raises
------
ValueError
    As for KernelDensity.percentile().)doc";

static constexpr std::string_view condClassDocstring = R"doc(A kernel density estimate conditioned on some dimensions' values.

Made by KernelDensity.conditional(). Owns its points: shifted,
reweighted, and pruned copies of the original estimate's points, with
their auxiliary data. Its pdf() is the conditional density p(y | x0)
over the kept dimensions (see dims()), and marginal() the original
estimate's marginal density at the fixed values, so that the original
estimate at (x0, y) is marginal() * pdf(y). If conditional() was given
limits (limitDims), both describe instead the estimate whose points
have first been clamped to the limits (see conditional()).

Also made by KernelDensity.marginalize(), as the marginal estimate over
the kept dimensions: a conditional on no dimensions, whose points are
copies of the original's in the kept dimensions, and whose marginal()
is 1.)doc";

static constexpr std::string_view condPdfDocstring = R"doc(Evaluate the conditional density at one or more points.

Parameters
----------
y : array_like of float, shape (nKept,) or (M, nKept)
    One point in the kept dimensions (see dims()), or M of them;
    coordinates may be NaN, to marginalize over them too.
relTol : float, optional
    Relative tolerance, as for KernelDensity.pdf() (default 1e-2).
absTol : float, optional
    Absolute tolerance, as for KernelDensity.pdf() (default 1e-8).

Returns
-------
pdf : float or numpy.ndarray of float
    p(y | x0), normalized to unit integral over the kept dimensions; a
    float for one point.

Notes
-----
A batch runs in parallel, without the GIL.)doc";

static constexpr std::string_view condDimsDocstring = R"doc(The kept dimensions.

Returns
-------
dims : list of int
    Their indices in the original estimate, in order: dimension i of
    this estimate is dims()[i] there.)doc";

static constexpr std::string_view condMarginalDocstring = R"doc(The original estimate's marginal density over the fixed dimensions, at x0.

Returns
-------
marginal : float
    p(x0), estimated from the points kept, so low by at most a
    fraction massTol. If conditional() was given limits (limitDims),
    the density at x0 of the estimate whose points have first been
    clamped to the limits, rather than of the original estimate (see
    conditional()).)doc";

static constexpr std::string_view condBandwidthDocstring = R"doc(The kernel metric of the conditional estimate.

Returns
-------
bandwidth : Bandwidth
    The block of the (marginalized) bandwidth over the kept dimensions.)doc";

static constexpr std::string_view condKdeDocstring = R"doc(The conditional estimate itself.

Returns
-------
kde : KernelDensityView
    Its kernel density estimate, to be evaluated with bandwidth(). It
    keeps this ConditionalDensity alive.)doc";

static constexpr std::string_view condXDocstring = R"doc(The conditional estimate's points, in tree order.

Returns
-------
x : numpy.ndarray of float, shape (K, nKept)
    A read-only view of the positions.)doc";

static constexpr std::string_view condWDocstring = R"doc(The conditional estimate's weights, in tree order.

Returns
-------
w : numpy.ndarray of float, shape (K,)
    A writeable view of the weights, normalized to sum to one. They may
    be changed in place; call kde().reweight() afterwards.)doc";

static constexpr std::string_view condAuxDocstring = R"doc(The conditional estimate's auxiliary data, in tree order.

Returns
-------
aux : numpy.ndarray of int64, shape (K,)
    A read-only view of the kept points' auxiliary data, carried over
    from the original estimate.)doc";

// Disable linting for includes -- the pybind macro magic seems to confuse
// the linter
// NOLINTBEGIN(misc-include-cleaner)
void bindKernelDensity(py::module_& m)
{
    using kdenbind::KDE;
    using kdenbind::Conditional;

    // kden::KernelDensity itself, as the base of the Python KernelDensity
    py::class_<KDE, py::smart_holder> view(m, "KernelDensityView", viewClassDocstring.data());
    kdenbind::addTreeMethods<KDE>(view, kdTreeMethodDocstrings());
    view.def("nodeW", [](const KDE& kde, const std::size_t idx) -> double
            {
                if (idx >= kde.nodes().size()) { throw py::index_error("node index out of range"); }
                return kde.nodeW(idx);
            }, nodeWDocstring.data(), py::arg("idx"))
        .def_property_readonly("w", [](const py::object& self) -> py::array_t<double>
            {
                const auto& kde = py::cast<const KDE&>(self);
                return kdenbind::spanView(kde.data().w_, {static_cast<py::ssize_t>(kde.data().size())}, self, true);
            }, wDocstring.data())
        .def("reweight", &KDE::reweight, reweightDocstring.data(),
            py::call_guard<py::gil_scoped_release>())
        .def("pdf", [](const KDE& kde, const kdenbind::QueryArray& x, const double relTol,
                const double absTol, const py::object& bandwidth, const std::vector<std::size_t>& errDims,
                const py::object& errCov) -> py::object
            {
                return kdenbind::pdf(kde, x, relTol, absTol, bandwidth, errDims, errCov,
                    kden::Bandwidth::identity(kde.nDim()));
            }, pdfDocstring.data(), py::arg("x"), py::arg("relTol") = 1e-2, py::arg("absTol") = 1e-8,
            py::arg("bandwidth") = py::none(), py::arg("errDims") = std::vector<std::size_t>{},
            py::arg("errCov") = py::none())
        .def("conditional", [](const KDE& kde, const kdenbind::QueryArray& x0, const double massTol,
                const std::vector<std::size_t>& marginalDims, const py::object& bandwidth,
                const std::size_t leafSize, const std::vector<std::size_t>& errDims,
                const py::object& errCov, const py::object& limitDims) -> py::object
            {
                return kdenbind::conditional(kde, x0, massTol, marginalDims, bandwidth, leafSize, errDims,
                    errCov, limitDims, kden::Bandwidth::identity(kde.nDim()));
            }, conditionalDocstring.data(), py::arg("x0"), py::arg("massTol") = 1e-2,
            py::arg("marginalDims") = std::vector<std::size_t>{}, py::arg("bandwidth") = py::none(),
            py::arg("leafSize") = 16, py::arg("errDims") = std::vector<std::size_t>{},
            py::arg("errCov") = py::none(), py::arg("limitDims") = py::none())
        .def("conditionalSample", [](const KDE& kde, const kdenbind::QueryArray& x0, const double massTol,
                const std::vector<std::size_t>& marginalDims, const py::object& bandwidth,
                const std::vector<std::size_t>& errDims, const py::object& errCov,
                const py::object& limitDims) -> py::object
            {
                return kdenbind::conditionalSample(kde, x0, massTol, marginalDims, bandwidth, errDims, errCov,
                    limitDims, kden::Bandwidth::identity(kde.nDim()));
            }, conditionalSampleDocstring.data(), py::arg("x0"), py::arg("massTol") = 1e-2,
            py::arg("marginalDims") = std::vector<std::size_t>{}, py::arg("bandwidth") = py::none(),
            py::arg("errDims") = std::vector<std::size_t>{}, py::arg("errCov") = py::none(),
            py::arg("limitDims") = py::none())
        .def("percentile", [](const KDE& kde, const std::size_t dim, const py::object& pct, const double relTol,
                const double absTol, const py::object& bandwidth) -> py::object
            {
                const kden::Bandwidth bw = bandwidth.is_none()
                    ? kden::Bandwidth::identity(kde.nDim())
                    : py::cast<kden::Bandwidth>(bandwidth);
                return kdenbind::percentiles(pct, [&](const std::vector<double>& ps) -> std::vector<double>
                    { return kde.percentile(dim, ps, relTol, absTol, bw); });
            }, percentileDocstring.data(), py::arg("dim"), py::arg("pct"), py::arg("relTol") = 1e-2,
            py::arg("absTol") = 1e-8, py::arg("bandwidth") = py::none())
        .def("marginalize", [](const KDE& kde, const std::vector<std::size_t>& marginalDims,
                const py::object& bandwidth, const std::size_t leafSize) -> Conditional
            {
                const kden::Bandwidth bw = bandwidth.is_none()
                    ? kden::Bandwidth::identity(kde.nDim())
                    : py::cast<kden::Bandwidth>(bandwidth);
                const py::gil_scoped_release release;
                return kde.marginalize(marginalDims, bw, leafSize);
            }, marginalizeDocstring.data(), py::arg("marginalDims"), py::arg("bandwidth") = py::none(),
            py::arg("leafSize") = 16);
    view.attr("nullNode") = kden::nullNode;
    view.attr("rootNode") = kden::rootNode;

    // The Python KernelDensity: the same, over numpy arrays
    // multiple_inheritance(): KDE is PyKernelDensity's second C++ base
    // (after the arrays), so is not at offset zero; without this,
    // pybind11 would cast a KernelDensity to its registered base KDE
    // as if it were
    py::class_<PyKernelDensity, KDE, py::smart_holder>(m, "KernelDensity", classDocstring.data(),
            py::multiple_inheritance())
        .def(py::init([](const py::object& x, const py::object& w, const py::object& aux,
                const std::size_t leafSize, const py::object& splitBandwidth,
                const std::vector<std::size_t>& noSplitDims) -> std::unique_ptr<PyKernelDensity>
            {
                PyKDEArrays arrays;
                arrays.x_ = kdenbind::viewableArray<double>(x, "x", 2);
                const auto n = static_cast<std::size_t>(arrays.x_.shape(0));
                const auto nDim = static_cast<std::size_t>(arrays.x_.shape(1));
                if (w.is_none())
                {
                    arrays.w_ = py::array_t<double>(static_cast<py::ssize_t>(n));
                    std::fill_n(arrays.w_.mutable_data(), n, 1.0);
                }
                else
                {
                    arrays.w_ = kdenbind::viewableArray<double>(w, "w", 1);
                    if (static_cast<std::size_t>(arrays.w_.size()) != n)
                    {
                        throw py::value_error("w must have one element per point");
                    }
                }
                arrays.aux_ = kdenbind::auxArray(aux, n);
                kdenbind::checkNoOverlap({arrays.x_, arrays.w_, arrays.aux_}, {"x", "w", "aux"});
                arrays.view_.nDim_ = nDim;
                arrays.view_.x_ = kdenbind::spanOf(arrays.x_);
                arrays.view_.w_ = kdenbind::spanOf(arrays.w_);
                arrays.view_.aux_ = kdenbind::spanOf(arrays.aux_);
                const kden::Bandwidth split = splitBandwidth.is_none()
                    ? kden::Bandwidth::identity(std::max<std::size_t>(nDim, 1))
                    : py::cast<kden::Bandwidth>(splitBandwidth);
                return std::make_unique<PyKernelDensity>(std::move(arrays), leafSize, split, noSplitDims);
            }),
            constructorDocstring.data(),
            py::arg("x"), py::arg("w") = py::none(), py::arg("aux") = py::none(),
            py::arg("leafSize") = 16, py::arg("splitBandwidth") = py::none(),
            py::arg("noSplitDims") = std::vector<std::size_t>{});

    // ConditionalDensity, which owns its points
    py::class_<Conditional, py::smart_holder>(m, "ConditionalDensity", condClassDocstring.data())
        .def("pdf", [](const Conditional& cd, const kdenbind::QueryArray& y, const double relTol,
                const double absTol) -> py::object
            {
                const auto [pts, single] = kdenbind::queryPoints(y, cd.dims().size());
                std::vector<double> out;
                {
                    const py::gil_scoped_release release;
                    out = cd.pdf(pts, relTol, absTol);
                }
                if (single) { return py::float_(out.front()); }
                return kdenbind::toArray(out);
            }, condPdfDocstring.data(), py::arg("y"), py::arg("relTol") = 1e-2, py::arg("absTol") = 1e-8)
        .def("percentile", [](const Conditional& cd, const std::size_t dim, const py::object& pct,
                const double relTol, const double absTol) -> py::object
            {
                return kdenbind::percentiles(pct, [&](const std::vector<double>& ps) -> std::vector<double>
                    { return cd.percentile(dim, ps, relTol, absTol); });
            }, condPercentileDocstring.data(), py::arg("dim"), py::arg("pct"), py::arg("relTol") = 1e-2,
            py::arg("absTol") = 1e-8)
        .def("dims", &Conditional::dims, condDimsDocstring.data())
        .def("marginal", &Conditional::marginal, condMarginalDocstring.data())
        .def("bandwidth", &Conditional::bandwidth, condBandwidthDocstring.data(),
            py::return_value_policy::reference_internal)
        .def("kde", &Conditional::kde, condKdeDocstring.data(),
            py::return_value_policy::reference_internal)
        .def_property_readonly("x", [](const py::object& self) -> py::array_t<double>
            {
                const auto& cd = py::cast<const Conditional&>(self);
                return kdenbind::readOnlyView(cd.data().x_, {static_cast<py::ssize_t>(cd.data().size()),
                    static_cast<py::ssize_t>(cd.dims().size())}, self);
            }, condXDocstring.data())
        .def_property_readonly("w", [](const py::object& self) -> py::array_t<double>
            {
                const auto& cd = py::cast<const Conditional&>(self);
                return kdenbind::spanView(cd.data().w_, {static_cast<py::ssize_t>(cd.data().size())}, self, true);
            }, condWDocstring.data())
        .def_property_readonly("aux", [](const py::object& self) -> py::array_t<kdenbind::Aux>
            {
                const auto& cd = py::cast<const Conditional&>(self);
                return kdenbind::readOnlyView(cd.data().aux_, {static_cast<py::ssize_t>(cd.data().size())}, self);
            }, condAuxDocstring.data());
}
// NOLINTEND(misc-include-cleaner)
