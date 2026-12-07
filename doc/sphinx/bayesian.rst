.. highlight:: rest

.. _sec-bayesian:

Bayesian Inference with SLUG
============================

SLUG can be used not only to generate stochastic stellar populations, but also
to use libraries of stochastically-sampled synthetic populations to do Bayesian
inference from observations. The full theory behind SLUG's Bayesian inference
methods is described in `Krumholz et al. (2015) <http://adsabs.harvard.edu/abs/2015MNRAS.452.1447K>`_
and `Krumholz et al. (2019) <https://ui.adsabs.harvard.edu/#abs/2019MNRAS.482.3550K/abstract>`_,
and this page just gives a brief summary of the theory intended for users who
want to implement their own Bayesian inference pipelines.

Physical-Photometric PDFs and Bayesian Inference
------------------------------------------------

SLUG's :ref:`basic operation <sec-intro>` is, given a choice of physical models
for stars (e.g., evolutionary tracks, IMF, atmospheres, etc.), to generate Monte
Carlo realizations of the resulting stellar population, sampled by drawing
stochastically from the IMF and, for :ref:`galaxy simulations <ssec-cluster-vs-galaxy>`,
from the distribution of stellar ages. Each realization produces (among other outputs)
the photometric properties of the cluster drawn. Mathematically, we can describe this
process as conditional sampling from a PDF. We have a space defined by a vector of
physical parameters :math:`\boldsymbol{\Theta}_\mathrm{phys}` (e.g., star cluster
mass, age, extinction, metallicity) and a vector of photometric parameters
:math:`\boldsymbol{\Theta}_\mathrm{phot}` (e.g., magnitudes in various filters),
and we can imagine that there is a joint PDF of physical and photometric properties
:math:`p(\boldsymbol{\Theta})`, where
:math:`\boldsymbol{\Theta} = (\boldsymbol{\Theta}_\mathrm{phys}, \boldsymbol{\Theta}_\mathrm{phot})`
is the vector of physical and photometric properties. The Monte Carlo realizations that
SLUG draws are then distributed in photometry as

.. math:: p_\mathrm{phot}(\boldsymbol{\Theta}_\mathrm{phot}) = \int p(\boldsymbol{\Theta}) \, \mathrm{d}\Theta_\mathrm{phys,1} \ldots \, \mathrm{d}\Theta_\mathrm{phys,N}

where the physical dimensions of :math:`p(\boldsymbol{\Theta})` are distributed following
the PDFs :math:`p_1(\Theta_\mathrm{phys,1}), p_2(\Theta_\mathrm{phys,2}),\ldots` specified
by the input deck (e.g., the PDF of cluster masses, the PDF of metallicities, etc.).

Just as we can regard the SLUG realizations as computing the photometric distribution
marginalized over the physical PDFs, we can equivalently use Bayes' Theorem to write
the PDF of physical variables given a set of measured photometry. Formally, if we
fixed the photometric properties for some observed object to be
:math:`\boldsymbol{\Theta}_\mathrm{phot,obs}`, then we can write the corresponding
PDF of physical properties conditional on the observed photometric properties as

.. math:: p_\mathrm{phys}(\boldsymbol{\Theta}_\mathrm{phys} \mid \boldsymbol{\Theta}_\mathrm{phot,obs}) = \mathcal{N} \int p(\boldsymbol{\Theta}) \delta(\boldsymbol{\Theta}_\mathrm{phot} - \boldsymbol{\Theta}_\mathrm{phot,obs}) \, \mathrm{d}\boldsymbol{\Theta}_\mathrm{phot}

where :math:`\mathcal{N}` is a normalization factor chosen to enforce that the conditional
PDF over physical properties has unit integral. This gives us a way to infer physical
properties from a set of photometric properties. In the case where one or more of the
photometric properties are not measured, but an upper or lower limit is available, we
simply replace the :math:`\delta` function in the integral with a Heaviside step function
over the dimensions where we have only limits; for example if we have detections in
the first :math:`N` photometric bands, :math:`\boldsymbol{\Theta}_\mathrm{phot,det}` and
lower limits on the next :math:`M` bands, :math:`\boldsymbol{\Theta}_\mathrm{phot,lim}`,
then we can write the PDF of physical properties as

.. math:: p_\mathrm{phys}(\boldsymbol{\Theta}_\mathrm{phys} \mid \boldsymbol{\Theta}_\mathrm{phot,det}, \boldsymbol{\Theta}_\mathrm{phot,lim}) = \mathcal{N} \int p(\boldsymbol{\Theta}) \delta(\Theta_{\mathrm{phot},1} - \Theta_{\mathrm{phot,det},1}) \ldots \delta(\Theta_{\mathrm{phot},N} - \Theta_{\mathrm{phot,det},N}) H(\Theta_{\mathrm{phot},N+1} - \Theta_{\mathrm{phot,lim},N+1}) \ldots H(\Theta_{\mathrm{phot},N+M} - \Theta_{\mathrm{phot,lim},N+M}) \, \mathrm{d}\boldsymbol{\Theta}_\mathrm{phot}

The principal challenge then becomes how to construct the continuous joint physical-photometric
PDF :math:`p(\boldsymbol{\Theta})` from the samples provided by a SLUG simulation, and how to
use that estimate to compute the integrals required to return the conditional PDF 
:math:`p_\mathrm{phys}(\boldsymbol{\Theta}_\mathrm{phys} \mid \boldsymbol{\Theta}_\mathrm{phot,det}, \boldsymbol{\Theta}_\mathrm{phot,lim})`,
in a computationally tractable manner.

.. _ssec-bayesian-kernel-density:

Kernel Density Estimation
-------------------------

SLUG solves this problem by constructing a kernel density estimate from the samples produced
by a SLUG simulation. Consider a SLUG output consisting of :math:`N` trials; we write the
joint physical-photometric PDF as

.. math:: p(\boldsymbol{\Theta}) = \mathcal{N}_\mathbb{G} \sum_{i=1}^{N} w_i \exp(-\mathbf{d}_i^\mathrm{T} \mathbb{G} \mathbf{d}_i),

where :math:`\mathbf{d}_i = \boldsymbol{\Theta} - \boldsymbol{\Theta}_i` is the difference
between a point :math:`\boldsymbol{\Theta}` in the joint physical-photometric space and
the physical-photometric parameters :math:`\boldsymbol{\Theta}_i` of the trial :math:`i`,
:math:`w_i` is the weight assigned to trial :math:`i` (with :math:`\sum_{i=1}^N w_i = 1`),
:math:`\mathbb{G}` is a real symmetric positive-definite matrix that defines the kernel
(which is related to the usual bandwidth matrix :math:`\mathbb{H}` by
:math:`\mathbb{G} = (\mathbb{H}^2)^{-1}`), and :math:`\mathcal{N}_\mathbb{G}` is a normalization
constant satisfying
:math:`\mathcal{N}_\mathbb{G} \int \exp(-\mathbf{x}^\mathrm{T} \mathbb{G} \mathbf{x}) \, \mathrm{d}\mathbf{x} = 1`.

The weights :math:`w_i` effectively specify the prior probabilities assigned to the physical
parameters. Weights that are equal for every trial correspond to adopting a prior probability
that is the same as the probability distribution from which the SLUG library was sampled, but one can
change the priors by resetting the weights to

.. math:: w_i \propto \frac{p_{\mathrm{prior},i}}{p_{\mathrm{lib},i}}

where :math:`p_{\mathrm{prior},i}` is the prior probability density for a set of cluster
properties matching those of cluster :math:`i` in the library, and :math:`p_{\mathrm{lib},i}`
is the probability density for that set of properties evaluated using the PDFs provided
when SLUG was run to create the library of simulation outputs.

For this functional form, integrals of the form
:math:`\int p(\boldsymbol{\Theta}) \delta(\boldsymbol{\Theta}_\mathrm{phot} - \boldsymbol{\Theta}_\mathrm{phot,obs}) \, \mathrm{d}\boldsymbol{\Theta}_\mathrm{phot}`
can be evaluated analytically, and the result is another kernel density estimate of the
same form, but over the physical dimensions only. In particular, if we have a set of
photometric observations :math:`\boldsymbol{\Theta}_\mathrm{phot,obs}`, we can write the
conditional PDF of the physical properties as

.. math:: p_\mathrm{phys}(\boldsymbol{\Theta}_\mathrm{phys} \mid \boldsymbol{\Theta}_\mathrm{phot,obs}) = \frac{\mathcal{N}_{\mathbb{G}_\mathrm{phys,phys}}}{\sum_{i=1}^N w_i'} \sum_{i=1}^{N} w_i' \exp\left[-\left(\boldsymbol{\Theta}_\mathrm{phys} - \boldsymbol{\Theta}_{i,\mathrm{phys}}'\right)^\mathrm{T} \mathbb{G}_\mathrm{phys,phys} \left(\boldsymbol{\Theta}_\mathrm{phys} - \boldsymbol{\Theta}_{i,\mathrm{phys}}'\right)\right].

To define the quantities appearing in this expression, we first partition the kernel matrix
:math:`\mathbb{G}` into blocks corresponding to the physical and photometric dimensions,

.. math:: \mathbb{G} = \left(\begin{array}{cc} \mathbb{G}_\mathrm{phys,phys} & \mathbb{G}_\mathrm{phys,phot} \\ \mathbb{G}_\mathrm{phot,phys} & \mathbb{G}_\mathrm{phot,phot} \end{array}\right),

where :math:`\mathbb{G}_\mathrm{phot,phys} = \mathbb{G}_\mathrm{phys,phot}^\mathrm{T}` since
:math:`\mathbb{G}` is symmetric, and we define the matrices

.. math:: \mathbb{K} = \mathbb{G}_\mathrm{phys,phys}^{-1} \mathbb{G}_\mathrm{phys,phot}

.. math:: \mathbb{S} = \mathbb{G}_\mathrm{phot,phot} - \mathbb{G}_\mathrm{phot,phys} \mathbb{G}_\mathrm{phys,phys}^{-1} \mathbb{G}_\mathrm{phys,phot}.

Here :math:`\mathbb{S}` is the Schur complement of :math:`\mathbb{G}_\mathrm{phys,phys}` in
:math:`\mathbb{G}`. Similarly, we split the difference vector for trial :math:`i` into its
photometric and physical parts,

.. math:: \mathbf{a}_i = \boldsymbol{\Theta}_\mathrm{phot,obs} - \boldsymbol{\Theta}_{i,\mathrm{phot}}

.. math:: \mathbf{b}_i = \boldsymbol{\Theta}_\mathrm{phys} - \boldsymbol{\Theta}_{i,\mathrm{phys}}.

At :math:`\boldsymbol{\Theta}_\mathrm{phot} = \boldsymbol{\Theta}_\mathrm{phot,obs}`,
:math:`\mathbf{a}_i` and :math:`\mathbf{b}_i` are the photometric and physical parts of
:math:`\mathbf{d}_i`. Completing the square in :math:`\mathbf{b}_i` then gives

.. math:: \mathbf{d}_i^\mathrm{T} \mathbb{G} \mathbf{d}_i = \left(\mathbf{b}_i + \mathbb{K} \mathbf{a}_i\right)^\mathrm{T} \mathbb{G}_\mathrm{phys,phys} \left(\mathbf{b}_i + \mathbb{K} \mathbf{a}_i\right) + \mathbf{a}_i^\mathrm{T} \mathbb{S} \mathbf{a}_i.

The first term depends on :math:`\boldsymbol{\Theta}_\mathrm{phys}`, and the second does not.
Consequently, the conditional PDF is a sum of Gaussian kernels in the physical dimensions alone,
with kernel matrix :math:`\mathbb{G}_\mathrm{phys,phys}`. The kernel centers are shifted to

.. math:: \boldsymbol{\Theta}_{i,\mathrm{phys}}' = \boldsymbol{\Theta}_{i,\mathrm{phys}} - \mathbb{K} \mathbf{a}_i,

and the weights are modified to

.. math:: w_i' = w_i \exp\left(-\mathbf{a}_i^\mathrm{T} \mathbb{S} \mathbf{a}_i\right).

The normalization constant :math:`\mathcal{N}_{\mathbb{G}_\mathrm{phys,phys}}` is defined in the
same way as :math:`\mathcal{N}_\mathbb{G}`, but with :math:`\mathbb{G}_\mathrm{phys,phys}` in
place of :math:`\mathbb{G}` and the integral taken over the physical dimensions only. The
factor :math:`1/\sum_i w_i'` plays the role of :math:`\mathcal{N}` in the general expression for
the conditional PDF above.

In the case where some of the photometric quantities available are only upper or lower limits,
and thus we have Heaviside step functions in place of :math:`\delta` functions in the integral,
the result is not exactly a kernel density estimate of the same form, since the integral of a
Gaussian kernel against a Heaviside step function gives an error function rather than another
Gaussian; however, it can be approximated as a Gaussian KDE to reasonable accuracy. SLUG
approximates the error function of the trial's offset from the limit by a one-sided Gaussian:
unity for trials on the allowed side of the limit, falling off as the kernel itself on the
other side. Compared to the exact result, for a single limit band, this approximation doubles
the weight of trial points exactly at the limit. On the allowed side the excess vanishes within about one kernel width. On
the forbidden side both weights fall off as Gaussians, but the approximation remains larger by a
factor that grows roughly linearly with distance from the limit (about 5 at one kernel width).
The absolute difference never exceeds about 60% of the kernel's peak weight, and becomes negligible
beyond about two kernel widths. With several limit bands (and a kernel without correlations
between them), the per-band factors multiply, so, for example, a trial exactly at two limits
receives weight 1 rather than the exact 1/4. In terms of the quantities defined
above, this approximation is implemented by breaking up :math:`\mathbf{a}_i` above into its
detected and limit parts, with the detected part defined as above, and the limit part defined
for lower limits as

.. math:: \mathbf{a}_{i,\mathrm{lim}} = \max(0, \boldsymbol{\Theta}_\mathrm{phot,lim} - \boldsymbol{\Theta}_{i,\mathrm{phot,lim}})

where :math:`\boldsymbol{\Theta}_{i,\mathrm{phot,lim}}` is the vector of photometric properties
for trial :math:`i` in the bands where we have only limits, and the maximum is taken element-wise.
The expression for upper limits is the same, with the maximum replaced by a minimum. This
new :math:`\mathbf{a}`, including both the detected and limit parts, is then used in the
expressions above.

The Gaussian kernel density estimate described above has three main advantages. First, it
allows :math:`p(\boldsymbol{\Theta})` to be evaluated to high accuracy in order
:math:`\ln N` time using a tree-based divide-and-conquer strategy (after an initial,
one-time order :math:`N\ln N` operation to construct a tree). The conditional PDF can also
be constructed using a similar divide-and-conquer strategy, which finds the :math:`K` trials
that carry non-negligible weight in the conditional PDF while pruning whole branches of the
tree whose total weight is negligible; these trials are then copied and a new tree is built from them, at a cost of order :math:`K \ln K`.
The resulting conditional PDF is also a kernel density estimate and can therefore again be
evaluated in order :math:`\ln K` time.

Second, if the observed photometric values :math:`\boldsymbol{\Theta}_\mathrm{phot,obs}` (or the
limits :math:`\boldsymbol{\Theta}_\mathrm{phot,lim}`) have Gaussian
uncertainties described by a covariance matrix :math:`\boldsymbol{\Sigma}`, the conditional probability
may be obtained by convolving the expression 
:math:`p_\mathrm{phys}(\boldsymbol{\Theta}_\mathrm{phys} \mid \boldsymbol{\Theta}_\mathrm{phot,obs})`
given above with the uncertainty distribution around :math:`\boldsymbol{\Theta}_\mathrm{phot,obs}`
-- and this convolution can be computed analytically simply by replacing :math:`\mathbb{G}`
with a new bandwidth :math:`\mathbb{G}'` generated by the standard rule for convolution
of Gaussians; consequently, marginalization over an uncertainty distribution is only
marginally more expensive than calculation of the case where the observations are exact.
For limits with uncertainties, SLUG first replaces :math:`\mathbb{G}` with :math:`\mathbb{G}'`
in this way and then applies the one-sided approximation described above. The result is
therefore not exact; it approximates the exact convolution with the same accuracy as described
above, with the kernel width replaced by the convolved one.

Third, the weights can be altered in-place, allowing the set of adopted prior probabilities
to be changed without needing to rebuild the full tree or (even worse) run a new simulation.
Thus the cost of changing the priors is simply one order :math:`N` step to replace the
priors and then another :math:`\ln N` step per evaluation of the full or conditional PDF.

SLUG's Implementation
---------------------

SLUG provides a class called ``KernelDensity`` -- accessible via the :doc:`C++ API <cpp_api/cpp_api_root>`, and via
a wrapper class called ``KDE`` via the :ref:`Python API <sec-slugpy-full>` -- to perform kernel density
estimation and computation of conditional and marginal PDFs from it. Convolution of
bandwidths is provided by the ``Bandwidth`` class, also accessible via both APIs. These
classes provide the ability to carry out the mathematical operations described above with
high efficiency and in parallel. The :ref:`cluster_slug <sec-cluster-slug>` cluster
estimation tool is built on this foundation, and can serve as a guide for designing other
Bayesian inference tools.