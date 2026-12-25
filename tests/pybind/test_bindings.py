"""
Unit tests for the Python bindings exposed by src/pybind/Bindings.cpp.

Sections, in file order, and the fixtures each is built around:

- Tracks2D / Tracks3D / Interpolator1D: the small MIST_test track set
  in tests/tracks/assets/tracks.toml, the same fixture the C++ tests
  in tests/tracks use, so this suite can run without access to the
  full-size track files under data/tracks. Interpolator1D has no
  exposed constructor (it is only ever returned by Tracks2D/Tracks3D
  methods), so it is exercised indirectly through the objects
  getTrack() and getIsochrone() return.

- SimControls / Cluster: SimControls merges what were originally two
  separate classes/bindings, SimControls (control-flow settings) and
  SimPhysics (physics settings) -- see io::SimControls's own class
  comment. Tests here are mostly built from
  tests/core/assets/testCluster.in (CLUSTER_DECK), the same fixture
  the C++ tests in tests/core use, which points at the MIST_test track
  set and requests spectra.model = "blackbody". A few tests need
  variant decks for a specific scenario: PHOT_DECK/LBOL_DECK add
  phot.filters (otherwise identical to CLUSTER_DECK); VAR_FEH_DECK
  gives stars.FeH a variable (rather than fixed) distribution, needed
  by any test that changes SimControls.feH to a new value --
  CLUSTER_DECK's own tracks_ loads as a single degenerate [Fe/H] slice
  at exactly 0.0 (a Tracks3D optimization when the requested range's
  min and max coincide with one grid point), so it has no track data
  to interpolate at any other [Fe/H]. PyDefaults.toml (PY_DEFAULTS_PATH)
  is slug's own bundled default deck, used by SimControls() when path
  is omitted; unlike every other deck here it references the real MIST
  tracks and a real spectral-library chain (data/tracks, data/spectra)
  rather than small test fixtures, which this environment does not
  guarantee are fetched (CI in particular never fetches them) -- tests
  that exercise it accept either success or a failure that isn't about
  the deck-loading step itself. SimControls's PDF-valued properties
  (imf, cmf, feH, clf, sfr) and its constructor keyword arguments are
  also covered here.

- FilterIdeal / FilterTabulated / FilterCollection / PhotConvert: the
  small filter registry in tests/phot/assets/filters_test.toml (a
  single tabulated filter, SLUGTEST.CAM1.G500), the same fixture the
  C++ tests in tests/phot use, combined with a few of FilterIdeal's
  idealized naming conventions (ideal_energy_*, ideal_phot_*, Q(HI)).

- PDF: parsePDFDescriptor() applied to
  tests/pdfs/assets/chabrier_imf.txt (CHABRIER_IMF_DESCRIPTOR), the
  same two-segment (lognormal + powerlaw) IMF fixture
  tests/pdfs/testPDF.cpp itself uses -- PDF has no exposed constructor
  of its own, so parsePDFDescriptor() is the only way to obtain one
  from Python.

- Galaxy: built from tests/core/assets/testGalaxy.in (GALAXY_DECK,
  also shared with the C++ testSimGalaxy.cpp fixture), a galaxy-type
  counterpart to CLUSTER_DECK -- fixed clusters.CMF = 1e3,
  spectra.model = "blackbody", no phot.filters. Since a Galaxy's own
  clusters form stochastically (unlike a Cluster's single, fixed-mass
  population), most tests here call advance() with an explicit, large
  time directly rather than relying on GALAXY_DECK's own (deliberately
  tiny, 10 yr) output range, so at least one cluster reliably forms.
  GALAXY_DYNAMICS_DECK (tests/core/assets/testGalaxyDynamics.in, the
  same fixture tests/core/testGalaxy.cpp's own C++ tests use) adds
  photometry and extinction, with a real (file-based) CMF and a finite
  clusters.CLF, for the phot()/photExtinct()/lbol() tests.

- OutputManagerH5 / OutputManagerAscii / SimCluster / SimGalaxy: built
  from CLUSTER_DECK_ABS/GALAXY_PYBIND_DECK_ABS (each deck's own
  absolute path, needed since these tests chdir into tmp_path so the
  files they write don't land in the repo itself -- SimControls's own
  path argument has no SLUG_DIR fallback the way paths *inside* a deck
  do, so a relative path would stop resolving once the cwd moves).
  GALAXY_PYBIND_DECK_ABS (tests/core/assets/testGalaxyPybind.in) is
  GALAXY_DECK's own shape with a much longer output range, so
  SimGalaxy.run() reliably forms clusters to check the output against,
  unlike GALAXY_DECK's own tiny range. OutputManager itself has no
  exposed constructor (Python only ever encounters it as the common
  base of OutputManagerH5/OutputManagerAscii, e.g. via
  isinstance()) -- see BindOutputManager.cpp.

- IsotopeData / isotopeTable / YieldChannelType / YieldChannelDescriptor /
  YieldChannel / Yields / SimControls's own yield-related properties:
  built from CLUSTER_DECK plus two ccsn channels, sukhbold_test and
  kobayashi_test, from the small, two-model fixture registry
  (tests/yields/assets/yields.toml -- the same one
  tests/io/testSimControls.cpp's own C++ tests use) whose isotope union
  is h1/fe56/ni56/ni58, force-expanded (see Yields::rebuildYieldGrid()'s
  own comment) to also include co56 -- Ni56's own decay daughter, not
  itself tabulated by either model -- giving h1/fe56/co56/ni56/ni58 in
  Z-then-A order, so this needs no data fetched separately.
  isotopeTable() itself is exercised independently of any deck, since it
  just looks up the single, global isotope table by (Z, A).

  elem::DecayChain itself (the matrix-exponential radioactive-decay
  solver Yields.yield_()/yieldSum()'s own dt_decay argument uses
  internally) has no direct Python binding -- it is Yields's own
  implementation detail, not something a Python caller constructs
  standalone. Its physics is exercised end-to-end here through
  test_yields_yield_and_yield_sum_dt_decay() and
  test_yields_yield_ignores_dt_decay_when_no_decay_set() instead, and
  directly, in more detail, by tests/elem/testDecayChain.hpp's own C++
  tests.

- Bandwidth / BoxBounder / KDTree / KDTreeNode / KernelDensity /
  KernelDensityView / ConditionalDensity: small random point sets made
  here (make_kde_points()), checked against brute-force numpy
  evaluations. KDTree and KernelDensity view the numpy arrays they are
  given and reorder them in place (no copies), so these tests also
  check that the caller's own arrays are what get reordered, that the
  aux index array maps them back to the original order, and that the
  arrays stay alive with the tree.

This file is run via pytest, invoked as a CTest test from CMakeLists.txt
(see the test_PythonBindings target), so `ctest` alone runs both the
C++ and Python sides of the test suite. It requires the SLUG_DIR
environment variable to be set to the repo root (see the
test_PythonBindings target in CMakeLists.txt), since SimControls
resolves stars.IMF = "chabrier.toml" via SLUG_DIR + "data/imfs".

:copyright: Copyright (c) 2026 Mark Krumholz
"""

import gc
import glob
import math
import os
import pathlib
import tomllib

import h5py
import numpy as np
import pytest
import tomlkit

import slugpy as slug

# Registry and track set used throughout this file: a reduced, 5-group
# fixture with afe = -0.2, vvcrit = 0.0, and feh = -1.0, -0.5, -0.25,
# 0.0, and 0.5 (see tests/tracks/assets/tracks.toml and the docstrings
# in tests/tracks/testTracksAll.cpp for the same metadata used by the
# C++ tests).
REGISTRY = "tests/tracks/assets/tracks.toml"
TRACK_SET = "MIST_test"
KNOWN_FEH = -0.25
KNOWN_AFE = -0.2
KNOWN_VVCRIT = 0.0

# Masses that land exactly on the MIST_test mass grid: 0.1 (== mMin()),
# 1, 5, 20, 100, and 300 (== mMax()) Msun.
GRID_MASSES = (0.1, 1.0, 5.0, 20.0, 100.0, 300.0)

# logT values used for cross-checking getTrack() against getIsochrone();
# kept low enough to stay within every grid mass's real (non-padded)
# time coverage.
SAFE_LOG_TIMES = (0.0, 1.0, 2.0, 3.0)

# Input deck used for the SimControls/Cluster tests below: a cluster-
# type deck pointing at the MIST_test track set, with a fixed target
# mass (clusters.CMF = 1e3) and [Fe/H] (stars.FeH = 0.0), and
# spectra.model = "blackbody".
CLUSTER_DECK = "tests/core/assets/testCluster.in"
CLUSTER_TARGET_MASS = 1e3

# Absolute form of CLUSTER_DECK, for the OutputManagerH5/
# OutputManagerAscii/SimCluster tests below, which chdir into tmp_path
# (so the files they write don't land in the repo) before constructing
# anything from it -- see those tests' own comment.
CLUSTER_DECK_ABS = str(pathlib.Path(CLUSTER_DECK).resolve())

# Input decks used for the Cluster.phot()/lbol() tests below.
# PHOT_DECK requests two real/idealized filters plus "Lbol"; LBOL_DECK
# requests "Lbol" alone, so SimControls.filters() stays None there while
# SimControls.computeLbol is True (see the deck's own comment) -- both
# are otherwise identical to CLUSTER_DECK and are also used by the C++
# tests in tests/core/testCluster.cpp.
PHOT_DECK = "tests/core/assets/testClusterPhot.in"
PHOT_DECK_NFILTERS = 2  # SLUGTEST.CAM1.G500, ideal_phot_700_1500 ("Lbol" is not a filter)
LBOL_DECK = "tests/core/assets/testClusterLbol.in"

# Otherwise identical to CLUSTER_DECK, but with stars.FeH set to a
# uniform distribution over [-0.5, 0.5] rather than a fixed value, so
# SimControls.constFeH() is False at construction (see the deck's own
# comment) -- used by the setFeH() tests below to exercise the
# variable-to-fixed transition.
VAR_FEH_DECK = "tests/core/assets/testClusterVarFeH.in"

# Input deck used for the Galaxy tests below: a galaxy-type deck
# pointing at the MIST_test track set, with a fixed cluster mass
# (clusters.CMF = 1e3, same value as CLUSTER_TARGET_MASS) and a
# constant star formation rate (galaxy.sfr = 1.0 Msun/yr), and
# spectra.model = "blackbody" -- otherwise the same shape as
# CLUSTER_DECK. Its own output.end_time (10 yr) is deliberately short
# (matching the C++ testSimGalaxy.cpp fixture it's shared with), so
# most Galaxy tests below call advance() directly with an explicit,
# much larger time rather than relying on GALAXY_DECK's own output
# times. clusters.CLF = 1e300 means clusters essentially never
# disrupt, so disruptedClusters() stays empty throughout.
GALAXY_DECK = "tests/core/assets/testGalaxy.in"
GALAXY_CLUSTER_MASS = 1e3

# Absolute form of GALAXY_DECK -- unused directly (no Python test
# currently chdirs while using it), kept for symmetry with
# CLUSTER_DECK_ABS in case a future test needs it.
GALAXY_DECK_ABS = str(pathlib.Path(GALAXY_DECK).resolve())

# A galaxy-type deck with a much longer output time range than
# GALAXY_DECK (0 to 5e4 yr, vs. 10 yr), so its own final target mass
# (5e4 Msun) reliably forms several clusters by the last output time --
# see the deck's own comment. Used by the SimGalaxy.run() test below,
# which checks that clusters actually appear in the output, not just
# that the run doesn't crash.
GALAXY_PYBIND_DECK_ABS = str(
    pathlib.Path("tests/core/assets/testGalaxyPybind.in").resolve())

# Input deck used for the Galaxy.phot()/photExtinct()/lbol() tests
# below: the same fixture tests/core/testGalaxy.cpp's own C++ tests
# use, combining photometry and extinction with a real (file-based)
# CMF and clusters.CLF = 5e5 yr, so clusters form well within a single
# advance() call (see GALAXY_DYNAMICS_TIME below).
GALAXY_DYNAMICS_DECK = "tests/core/assets/testGalaxyDynamics.in"

# An advance() time (matching tests/io/testOutputManager.cpp's own
# galaxyWriteTime) chosen to form "a manageable number of clusters"
# from GALAXY_DYNAMICS_DECK's own sfr/CMF, well before any of them
# reach their clusters.CLF = 5e5 yr disruption time.
GALAXY_DYNAMICS_TIME = 3e5

# The small, two-model fixture registry used by the Yields/YieldChannel
# tests below -- the same one tests/io/testSimControls.cpp's own C++
# tests (testSimControlsYieldsIsotopes) use: "sukhbold_test" tabulates
# h1/fe56/ni56, "kobayashi_test" tabulates h1/fe56/ni58, so their union
# (deliberately sharing some isotopes and differing in one) is
# h1/fe56/ni56/ni58, in Z-then-A order.
YIELDS_REGISTRY = "tests/yields/assets/yields.toml"
YIELDS_ISOTOPES = ["H1", "Fe56", "Co56", "Ni56", "Ni58"] # Co56 force-expanded in as Ni56's own decay daughter -- see Yields::rebuildYieldGrid()'s own comment

# slug's own bundled default deck, used by SimControls() when path is
# omitted/empty (see the SimControls tests below). Unlike every other
# deck used in this file, it references the real MIST tracks and a
# real spectral-library chain (data/tracks, data/spectra), rather than
# the small MIST_test/blackbody test fixtures -- see fetch_mist.py
# etc. -- which this test environment does not guarantee are fetched
# (CI in particular never fetches them).
PY_DEFAULTS_PATH = pathlib.Path("src/pybind/assets/PyDefaults.toml")

# Filter registry used by the FilterIdeal/FilterTabulated/FilterCollection
# tests below: a single tabulated filter, SLUGTEST.CAM1.G500 (a
# synthetic Gaussian response peaked at 5000 Angstrom), on a facility
# with exactly one instrument -- same fixture used by
# tests/phot/testFilterCollection.hpp et al.
FILTER_REGISTRY = "tests/phot/assets/filters_test.toml"

# A two-segment (lognormal + powerlaw) IMF descriptor used by the PDF
# tests below -- the same fixture tests/pdfs/testPDF.cpp itself uses,
# with breakpoints 0.08, 1, 120 Msun.
CHABRIER_IMF_DESCRIPTOR = "tests/pdfs/assets/chabrier_imf.txt"


def _make_const_spec(wl_lo, wl_hi, n, f0):
    """A constant-F_lambda spectrum on a uniform grid of n points over
    [wl_lo, wl_hi], mirroring tests/phot/testFilterCollection.hpp's own
    makeConstSpec(): a constant spectrum's filter-integrated value
    doesn't depend on the filter's response shape, giving an exact
    closed form (== f0) for any energy-flux filter without needing to
    duplicate any filter's own integration machinery."""
    wl = [wl_lo + (wl_hi - wl_lo) * i / (n - 1) for i in range(n)]
    wl[-1] = wl_hi
    return wl, [f0] * n


@pytest.fixture(scope="module")
def tracks2d():
    """A Tracks2D object built from the known MIST_test slice at KNOWN_FEH."""
    return slug.Tracks2D(
        TRACK_SET, KNOWN_FEH, KNOWN_VVCRIT, KNOWN_AFE, registryName=REGISTRY
    )


@pytest.fixture(scope="module")
def tracks3d():
    """A Tracks3D object spanning the full MIST_test feh range."""
    return slug.Tracks3D(TRACK_SET, -1.0, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)


@pytest.fixture(scope="module")
def sim_controls():
    """A SimControls object built from CLUSTER_DECK."""
    return slug.SimControls(CLUSTER_DECK)


@pytest.fixture(scope="module")
def phot_controls():
    """A SimControls object built from PHOT_DECK."""
    return slug.SimControls(PHOT_DECK)


@pytest.fixture(scope="module")
def lbol_controls():
    """A SimControls object built from LBOL_DECK."""
    return slug.SimControls(LBOL_DECK)


@pytest.fixture(scope="module")
def galaxy_controls():
    """A SimControls object built from GALAXY_DECK."""
    return slug.SimControls(GALAXY_DECK)


@pytest.fixture(scope="module")
def galaxy_dynamics_controls():
    """A SimControls object built from GALAXY_DYNAMICS_DECK."""
    return slug.SimControls(GALAXY_DYNAMICS_DECK)


@pytest.fixture(scope="module")
def yields_controls():
    """A SimControls object built from CLUSTER_DECK plus two ccsn
    channels (sukhbold_test/kobayashi_test) from YIELDS_REGISTRY, with
    min_isotope_lifetime = 0 so that Co56/Ni56 are tracked explicitly
    (YIELDS_ISOTOPES) rather than skipped as instantly decaying."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test"}
    deck["yields"]["channel2"] = {"channel": "ccsn", "model": "kobayashi_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    deck["yields"]["min_isotope_lifetime"] = 0.0
    return slug.SimControls(tomlkit.dumps(deck))


# ---------------------------------------------------------------------
# Tracks2D
# ---------------------------------------------------------------------


def test_tracks2d_getters(tracks2d):
    """feH(), aFe(), and vVcrit() should report the known fixture metadata."""
    assert tracks2d.feH() == pytest.approx(KNOWN_FEH)
    assert tracks2d.aFe() == pytest.approx(KNOWN_AFE)
    assert tracks2d.vVcrit() == pytest.approx(KNOWN_VVCRIT)
    assert tracks2d.mMin() == pytest.approx(0.1)
    assert tracks2d.mMax() == pytest.approx(300.0)
    assert tracks2d.logTMax() > 0.0


def test_tracks2d_gettrack_out_of_range_mass_raises(tracks2d):
    """getTrack() should raise, not assert-crash or silently misbehave,
    for a mass outside [mMin(), mMax()]."""
    with pytest.raises(RuntimeError):
        tracks2d.getTrack(tracks2d.mMax() + 1.0)
    with pytest.raises(RuntimeError):
        tracks2d.getTrack(tracks2d.mMin() - 1.0)


@pytest.mark.parametrize("mass", GRID_MASSES)
def test_tracks2d_gettrack_selects_correct_mass(tracks2d, mass):
    """The tabulated 'mass' field of the track returned for a given grid
    mass should closely match that mass at the earliest evaluable time,
    confirming both that getTrack() selects the right track and that
    fields are read in the correct column order."""
    track = tracks2d.getTrack(mass)
    reported_mass = track(track.xMin(), "mass")
    assert reported_mass == pytest.approx(mass, rel=1e-3)


@pytest.mark.parametrize("mass", GRID_MASSES)
@pytest.mark.parametrize("logT", SAFE_LOG_TIMES)
def test_tracks2d_gettrack_matches_isochrone(tracks2d, mass, logT):
    """getTrack(mass) evaluated at a given logT and getIsochrone(logT)
    evaluated at that mass are two different slices through the same
    underlying interpolated mesh, so they should agree."""
    track = tracks2d.getTrack(mass)
    value_from_track = track(logT, "log_L")

    isochrone = tracks2d.getIsochrone(logT)
    matching = [seg for seg in isochrone if seg.xMin() <= mass <= seg.xMax()]
    assert matching, "no isochrone segment spans the requested mass"
    value_from_isochrone = matching[0](mass, "log_L")

    assert value_from_track == pytest.approx(value_from_isochrone, abs=1e-6)


def test_tracks2d_gettrack_at_mass_boundaries(tracks2d):
    """Regression test: getTrack() at exactly mMin() or mMax() used to
    crash. yIdx()'s cell-search clamps its returned index at the upper
    mass boundary so it always refers to a valid cell, which makes the
    mass offset within that cell nonzero there (unlike every interior
    grid mass, where the offset is naturally zero); combined with a
    degenerate (collapsed) last cell -- which happens for real MIST
    data, since different masses cross a given age at very different
    rows -- this corrupted Mesh2DGrid's traversal and tripped
    Interpolator1D's monotonicity check."""
    for mass in (tracks2d.mMin(), tracks2d.mMax()):
        track = tracks2d.getTrack(mass)
        assert track(track.xMin(), "mass") == pytest.approx(mass, rel=1e-3)


def test_tracks2d_isochrone_covers_mass_range(tracks2d):
    """The union of the isochrone's segments should span the track
    set's full mass range."""
    isochrone = tracks2d.getIsochrone(1.0)
    assert len(isochrone) >= 1
    assert min(seg.xMin() for seg in isochrone) == pytest.approx(tracks2d.mMin())
    assert max(seg.xMax() for seg in isochrone) == pytest.approx(tracks2d.mMax())


def test_tracks2d_isochrone_at_time_boundaries(tracks2d):
    """Regression test: getIsochrone() at exactly logTMax() used to
    crash (an uncaught GSL abort). Only the lowest mass (0.1 Msun,
    with by far the longest lifetime in this fixture) actually reaches
    logTMax(), so the line of constant time is tangent to the mesh at
    a single point there; since an isochrone needs at least 2 points
    to interpolate over, this should now cleanly report zero segments
    rather than raising or crashing. logTMin() is the opposite
    extreme: every mass shares that sentinel starting time, so the
    isochrone there should span the full mass range in one segment."""
    isochrone_max = tracks2d.getIsochrone(tracks2d.logTMax())
    assert not isochrone_max

    isochrone_min = tracks2d.getIsochrone(tracks2d.logTMin())
    assert len(isochrone_min) == 1
    assert isochrone_min[0].xMin() == pytest.approx(tracks2d.mMin())
    assert isochrone_min[0].xMax() == pytest.approx(tracks2d.mMax())


@pytest.mark.parametrize("mass", GRID_MASSES)
def test_tracks2d_starlifetime_matches_track_xmax(tracks2d, mass):
    """starLifetime(m) should match 10**xMax() of the track getTrack(m)
    returns -- xMax() is log10(time) (this mesh's own x-axis
    convention throughout), while starLifetime() reports the same
    'star ends its track here' time un-logged, in yr."""
    track = tracks2d.getTrack(mass)
    assert tracks2d.starLifetime(mass) == pytest.approx(10.0 ** track.xMax())


def test_tracks2d_starlifetime_vectorized(tracks2d):
    """starLifetime() should broadcast elementwise over a numpy array of
    masses, matching scalar evaluation at each mass."""
    masses = np.array(GRID_MASSES)
    lifetimes = tracks2d.starLifetime(masses)
    assert lifetimes.shape == masses.shape
    for i, m in enumerate(masses):
        assert lifetimes[i] == pytest.approx(tracks2d.starLifetime(float(m)))


# ---------------------------------------------------------------------
# Tracks3D
# ---------------------------------------------------------------------


def test_tracks3d_getters(tracks3d):
    """feH() should report all 5 feh values in the fixture (loading a
    3D mesh requires enough feh points to support the default spline
    type, so all of them get loaded regardless of the requested
    range); aFe()/vVcrit() should match the known fixture metadata."""
    assert list(tracks3d.feH()) == pytest.approx([-1.0, -0.5, -0.25, 0.0, 0.5])
    assert tracks3d.aFe() == pytest.approx(KNOWN_AFE)
    assert tracks3d.vVcrit() == pytest.approx(KNOWN_VVCRIT)
    assert tracks3d.mMin() == pytest.approx(0.1)
    assert tracks3d.mMax() == pytest.approx(300.0)
    assert tracks3d.logTMax() > 0.0


def test_tracks3d_gettrack_out_of_range_mass_raises(tracks3d):
    """getTrack() should raise for a mass outside [mMin(), mMax()],
    regardless of feh."""
    with pytest.raises(RuntimeError):
        tracks3d.getTrack(tracks3d.mMax() + 1.0, KNOWN_FEH)
    with pytest.raises(RuntimeError):
        tracks3d.getTrack(tracks3d.mMin() - 1.0, KNOWN_FEH)


@pytest.mark.parametrize("mass", GRID_MASSES)
def test_tracks3d_gettrack_selects_correct_mass(tracks3d, mass):
    """As with Tracks2D, the tabulated 'mass' field should closely
    match the requested grid mass at the earliest evaluable time."""
    track = tracks3d.getTrack(mass, KNOWN_FEH)
    reported_mass = track(track.xMin(), "mass")
    assert reported_mass == pytest.approx(mass, rel=1e-3)


@pytest.mark.parametrize("mass", GRID_MASSES)
@pytest.mark.parametrize("logT", SAFE_LOG_TIMES)
def test_tracks3d_gettrack_matches_isochrone(tracks3d, mass, logT):
    """Same cross-check as test_tracks2d_gettrack_matches_isochrone,
    but for the 3D (mass, logT, feh) mesh at a fixed feh."""
    track = tracks3d.getTrack(mass, KNOWN_FEH)
    value_from_track = track(logT, "log_L")

    isochrone = tracks3d.getIsochrone(logT, KNOWN_FEH)
    matching = [seg for seg in isochrone if seg.xMin() <= mass <= seg.xMax()]
    assert matching, "no isochrone segment spans the requested mass"
    value_from_isochrone = matching[0](mass, "log_L")

    assert value_from_track == pytest.approx(value_from_isochrone, abs=1e-6)


def test_tracks3d_gettrack_at_mass_boundaries(tracks3d):
    """Same regression as test_tracks2d_gettrack_at_mass_boundaries,
    for Tracks3D."""
    for mass in (tracks3d.mMin(), tracks3d.mMax()):
        track = tracks3d.getTrack(mass, KNOWN_FEH)
        assert track(track.xMin(), "mass") == pytest.approx(mass, rel=1e-3)


def test_tracks3d_isochrone_covers_mass_range(tracks3d):
    """The union of the isochrone's segments should span the track
    set's full mass range, at a fixed feh."""
    isochrone = tracks3d.getIsochrone(1.0, KNOWN_FEH)
    assert len(isochrone) >= 1
    assert min(seg.xMin() for seg in isochrone) == pytest.approx(tracks3d.mMin())
    assert max(seg.xMax() for seg in isochrone) == pytest.approx(tracks3d.mMax())


def test_tracks3d_isochrone_at_time_boundaries(tracks3d):
    """Same regression as test_tracks2d_isochrone_at_time_boundaries,
    for Tracks3D."""
    isochrone_max = tracks3d.getIsochrone(tracks3d.logTMax(), KNOWN_FEH)
    assert not isochrone_max

    isochrone_min = tracks3d.getIsochrone(tracks3d.logTMin(), KNOWN_FEH)
    assert len(isochrone_min) == 1
    assert isochrone_min[0].xMin() == pytest.approx(tracks3d.mMin())
    assert isochrone_min[0].xMax() == pytest.approx(tracks3d.mMax())


@pytest.mark.parametrize("mass", GRID_MASSES)
def test_tracks3d_starlifetime_matches_track_xmax(tracks3d, mass):
    """starLifetime(m, feh) should match 10**xMax() of the track
    getTrack(m, feh) returns, same cross-check as Tracks2D's own."""
    track = tracks3d.getTrack(mass, KNOWN_FEH)
    assert tracks3d.starLifetime(mass, KNOWN_FEH) == pytest.approx(10.0 ** track.xMax())


def test_tracks3d_starlifetime_vectorized(tracks3d):
    """starLifetime() should broadcast elementwise over numpy arrays of
    mass and feh, matching scalar evaluation at each pair."""
    masses = np.array(GRID_MASSES)
    fehs = np.full_like(masses, KNOWN_FEH)
    lifetimes = tracks3d.starLifetime(masses, fehs)
    assert lifetimes.shape == masses.shape
    for i, m in enumerate(masses):
        assert lifetimes[i] == pytest.approx(
            tracks3d.starLifetime(float(m), KNOWN_FEH))


def test_tracks3d_livemassrange_matches_isochrone(tracks3d):
    """liveMassRange(t, feh) should report ranges consistent with the
    isochrone getIsochrone(t, feh) returns at the same time/feh: the
    union of both should span the same mass extremes."""
    ranges = tracks3d.liveMassRange(1.0, KNOWN_FEH)
    isochrone = tracks3d.getIsochrone(1.0, KNOWN_FEH)
    assert len(ranges) >= 1
    assert min(r[0] for r in ranges) == pytest.approx(
        min(seg.xMin() for seg in isochrone))
    assert max(r[1] for r in ranges) == pytest.approx(
        max(seg.xMax() for seg in isochrone))


# ---------------------------------------------------------------------
# Interpolator1D (indirectly, via Tracks2D.getTrack())
# ---------------------------------------------------------------------


def test_interpolator1d_call_variants_agree(tracks2d):
    """The three __call__ overloads (full array, indexed, and named)
    should all agree with each other for the same (x, quantity)."""
    track = tracks2d.getTrack(5.0)
    x = 1.0

    full = track(x)
    by_index = track(x, 0)  # 0 == FieldIdx::mass
    by_name = track(x, "mass")

    assert full[0] == pytest.approx(by_index)
    assert by_index == pytest.approx(by_name)


def test_interpolator1d_call_out_of_range_raises(tracks2d):
    """All three __call__ overloads should raise for x outside
    [xMin(), xMax()], rather than asserting or returning junk."""
    track = tracks2d.getTrack(5.0)
    bad_x = track.xMax() + 1000.0

    with pytest.raises(RuntimeError):
        track(bad_x)
    with pytest.raises(RuntimeError):
        track(bad_x, 0)
    with pytest.raises(RuntimeError):
        track(bad_x, "mass")


def test_interpolator1d_call_unknown_name_raises(tracks2d):
    """The named-quantity __call__ overload should raise for an
    unrecognized field name."""
    track = tracks2d.getTrack(5.0)
    with pytest.raises(RuntimeError):
        track(1.0, "not_a_real_field")


def test_interpolator1d_vectorized_call(tracks2d):
    """The indexed and named __call__ overloads should broadcast
    elementwise over a numpy array of x values."""
    track = tracks2d.getTrack(5.0)
    xs = np.array([0.0, 1.0, 2.0])

    by_index = track(xs, 0)
    by_name = track(xs, "mass")

    assert by_index.shape == xs.shape
    assert by_index == pytest.approx(by_name)
    for i, x in enumerate(xs):
        assert by_index[i] == pytest.approx(track(x, "mass"))


# ---------------------------------------------------------------------
# SimControls
# ---------------------------------------------------------------------


def test_simcontrols_construction(sim_controls):
    """Constructing from CLUSTER_DECK should succeed (the fixture
    itself would already have failed the whole module if not); this
    just documents the expectation explicitly."""
    assert sim_controls is not None


def test_simcontrols_invalid_sim_type_raises():
    """sim_type must be 'cluster' or 'galaxy'."""
    with pytest.raises(RuntimeError):
        slug.SimControls(CLUSTER_DECK, "not_a_sim_type")


def test_simcontrols_missing_file_raises():
    """A nonexistent input deck path should raise, not crash."""
    with pytest.raises(RuntimeError):
        slug.SimControls("tests/core/assets/does_not_exist.in", "cluster")


def test_simcontrols_wl_and_wlobs(sim_controls):
    """wl() and wlObs() should return equal-length, non-empty lists;
    at z = 0 (the default SpecsynBlackbody redshift) they should be
    identical, since wlObs() is just wl() redshifted by (1 + z)."""
    wl = sim_controls.wl()
    wl_obs = sim_controls.wlObs()

    assert len(wl) > 0
    assert len(wl_obs) == len(wl)
    assert list(wl) == pytest.approx(list(wl_obs))


def test_simcontrols_wl_without_specsyn_raises(tmp_path):
    """wl()/wlObs() should raise, not crash, if spectra.model was not
    set in the input deck (so SimControls.specsyn() is null)."""
    deck_text = pathlib.Path(CLUSTER_DECK).read_text()
    stripped = deck_text.replace('[spectra]\nmodel = "blackbody"\n\n', "")
    assert stripped != deck_text, "expected to find and strip a [spectra] section"
    deck_path = tmp_path / "no_spectra.in"
    deck_path.write_text(stripped)

    controls = slug.SimControls(str(deck_path), "cluster")
    with pytest.raises(RuntimeError):
        controls.wl()
    with pytest.raises(RuntimeError):
        controls.wlObs()


def test_simcontrols_default_deck_file_contents():
    """The bundled default deck should exist and contain the expected
    keys, including a placeholder [output] section (a single output
    time), which the merged SimControls constructor requires even
    though nothing here ever reads it -- see PyDefaults.toml's own
    comment. Checked directly against the file (independent of whether
    slug.SimControls() itself can fully construct in this environment,
    see test_simcontrols_default_construction_finds_bundled_deck)."""
    assert PY_DEFAULTS_PATH.is_file()
    with PY_DEFAULTS_PATH.open("rb") as f:
        deck = tomllib.load(f)

    assert deck["sim_type"] == "cluster"
    assert deck["n_trial"] == 1
    assert deck["output"]["output_times"] == [0.0]
    assert deck["stars"]["IMF"] == "chabrier.toml"
    assert deck["stars"]["tracks"] == "MIST"
    assert deck["stars"]["v_vcrit"] == pytest.approx(0.4)
    assert deck["stars"]["alphaFe"] == pytest.approx(0.0)
    assert deck["stars"]["FeH"] == pytest.approx(0.0)
    assert deck["spectra"]["model"] == [
        "POWR_WC", "POWR_WNE", "POWR_WNL_H20", "POWR_WNL_H40", "POWR_WNL_H60",
        "TLUSTY_O", "TLUSTY_B", "BOSZ", "CK04", "MARCS"]


def test_simcontrols_default_construction_finds_bundled_deck():
    """SimControls() with an empty (or omitted) path should locate and
    parse the bundled default deck, rather than raising "file not
    found" the way it would for a genuinely missing path -- and,
    unlike an explicit path, should not require sim_type either. Since
    the bundled deck references real MIST/spectral-library data this
    environment does not guarantee is fetched (see PY_DEFAULTS_PATH's
    own comment), this only checks that the *deck itself* was found
    (any failure must come from further downstream, e.g. missing
    track/spectral data, not from the deck-loading step itself), not
    that construction fully succeeds everywhere this suite runs."""
    for kwargs in ({}, {"sim_type": "cluster"}, {"path": ""}):
        try:
            controls = slug.SimControls(**kwargs)
        except RuntimeError as e:
            assert "PyDefaults.toml" not in str(e)
        else:
            assert controls is not None


def test_simcontrols_compute_lbol_default_false(sim_controls):
    """CLUSTER_DECK has no [phot] section, so computeLbol should
    default to False."""
    assert not sim_controls.computeLbol


def test_simcontrols_set_compute_lbol_toggles():
    """setComputeLbol() should be reflected back by the computeLbol
    property. Uses its own SimControls, rather than the shared
    sim_controls fixture, so a failed assertion here can't leave
    module-scoped state behind for other tests to trip over."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert not controls.computeLbol

    controls.setComputeLbol(True)
    assert controls.computeLbol

    controls.setComputeLbol(False)
    assert not controls.computeLbol


def test_simcontrols_set_compute_lbol_enables_lbol_computation():
    """setComputeLbol(True) on a SimControls built from a deck with no
    [phot] section should, on its own, be enough to make advance()
    populate a Cluster's lbol() -- the Python-only path for requesting
    Lbol output without a phot.filters deck entry."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setComputeLbol(True)
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 30, 0.0, controls)
    assert cluster.lbol() == pytest.approx(0.0)

    cluster.advance(5.0)

    assert cluster.lbol() > 0.0


def test_simcontrols_set_imf_numeric_reflected_in_cluster_stars():
    """setIMF() with a numeric argument should install a delta-function
    IMF; every star in a Cluster built from the resulting SimControls
    should then have exactly that mass, since there is no other mass
    the IMF could ever draw."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setIMF("20.0")
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 31, 0.0, controls)

    assert len(cluster.starMasses()) > 0
    for mass in cluster.starMasses():
        assert mass == pytest.approx(20.0)


def test_simcontrols_set_imf_file():
    """setIMF() with a file name should load an IMF from that file,
    exercising the non-numeric branch of setIMF()/initPDFFromString(),
    including its data/imfs prefix resolution (mirroring how stars.IMF
    itself is resolved when parsing an input deck)."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setIMF("chabrier.toml")
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 32, 0.0, controls)

    assert len(cluster.starMasses()) > 0


def test_simcontrols_set_imf_invalid_raises():
    """setIMF() with neither a numeric value nor a findable file name
    should raise, not crash."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError):
        controls.setIMF("not_numeric_or_a_real_file")


def test_simcontrols_set_feh_rebuilds_tracks2d_cache():
    """setFeH() pinning a previously-variable [Fe/H] to a fixed value
    must rebuild tracks2D() (constFeHTracks_) from the current
    tracks_, not just fehDist_ -- otherwise Cluster (which switches to
    reading tracks2D() once constFeH() is true, see Cluster.cpp) would
    be left with a stale or invalid cache. VAR_FEH_DECK's [Fe/H] is a
    uniform distribution over [-0.5, 0.5] (constFeH() is False at
    construction, so the constructor itself never builds this cache),
    so this exercises setFeH() building the cache for the first time,
    including advancing the resulting Cluster far enough to require
    tracks2D() actually being usable."""
    controls = slug.SimControls(VAR_FEH_DECK)
    controls.setFeH("-0.25")
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 34, 0.0, controls)
    assert cluster.feH() == pytest.approx(-0.25)

    cluster.advance(5.0)

    assert len(cluster.spec()) > 0
    assert all(np.isfinite(v) for v in cluster.spec())


def test_simcontrols_set_feh_invalid_raises():
    """setFeH() with neither a numeric value nor a findable file name
    should raise, not crash."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError):
        controls.setFeH("not_numeric_or_a_real_file")


def test_simcontrols_set_feh_rejects_broadening():
    """setFeH() must reject a new [Fe/H] distribution whose own
    [min, max] range is broader than tracks_'s own [fehMin(),
    fehMax()] -- tracks_ is only ever loaded, once, at construction,
    over that range, so accepting anything broader risks interpolating
    outside the data actually loaded. The check compares against
    tracks_'s own construction-time range, not fehDist_'s current one,
    so: narrowing to a point, then setting a second, unrelated narrow
    point that doesn't nest inside the first, must succeed (both are
    within tracks_'s own [-0.5, 0.5]); widening back out to exactly
    that same [-0.5, 0.5] (VAR_FEH_DECK's own stars.FeH) must also
    succeed; only a distribution that actually exceeds [-0.5, 0.5]
    should be rejected, leaving feH unchanged."""
    controls = slug.SimControls(VAR_FEH_DECK)
    assert controls.feH.getMin() == pytest.approx(-0.5)
    assert controls.feH.getMax() == pytest.approx(0.5)

    controls.setFeH("-0.25")
    assert controls.feH.getMin() == pytest.approx(-0.25)
    assert controls.feH.getMax() == pytest.approx(-0.25)

    # A second, unrelated narrow value that doesn't nest inside the
    # first must still succeed, since both are within tracks_'s own
    # [-0.5, 0.5] -- this is exactly the case the old, buggy comparison
    # against fehDist_'s current (already narrowed) value got wrong
    controls.setFeH("0.4")
    assert controls.feH.getMin() == pytest.approx(0.4)
    assert controls.feH.getMax() == pytest.approx(0.4)

    # Widening back out to exactly [-0.5, 0.5] -- tracks_'s own range,
    # loaded at construction -- must also succeed
    controls.setFeH("tests/core/assets/testClusterFeHDist.toml")
    assert controls.feH.getMin() == pytest.approx(-0.5)
    assert controls.feH.getMax() == pytest.approx(0.5)

    # A distribution that actually exceeds tracks_'s own [-0.5, 0.5]
    # (here, a single point at -0.75, still within the MIST_test
    # fixture's real [-1.0, 0.5] availability, but outside what this
    # SimControls' own tracks_ was actually constructed to cover)
    # should still be rejected, leaving feH unchanged
    with pytest.raises(RuntimeError):
        controls.setFeH("-0.75")

    assert controls.feH.getMin() == pytest.approx(-0.5)
    assert controls.feH.getMax() == pytest.approx(0.5)


def test_simcontrols_set_cmf_clf_sfr_numeric():
    """setCMF()/setCLF()/setSFR() should all accept a numeric argument
    without raising. This only exercises that the bindings are wired up
    and accept valid input, not their downstream effect -- see the
    Galaxy tests below (which read cmf_/clf_/sfr_ via Galaxy.advance())
    for that."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setCMF("2e3")
    controls.setCLF("1e7")
    controls.setSFR("0.5")


@pytest.mark.parametrize("setter", ["setCMF", "setCLF", "setSFR"])
def test_simcontrols_set_cmf_clf_sfr_invalid_raises(setter):
    """setCMF()/setCLF()/setSFR() should each raise, not crash, for a
    value that is neither numeric nor a findable file name."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError):
        getattr(controls, setter)("not_numeric_or_a_real_file")


def test_simcontrols_set_av_dist_numeric_no_extinct():
    """setAVDist()/setAVDistField() should both accept a numeric
    argument without raising, and should be harmless (no extinction
    curve to rebuild) on a SimControls with no extinct.AV/extinct.AV_field
    -- see extinct's own None-ness below. No av_dist/av_dist_field
    getter is exposed to Python, so this only checks that neither
    setter raises; see test_simcontrols_set_av_dist_field_rebuilds_extinct_cache
    below for a check of the actual value taking effect."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.extinct is None

    controls.setAVDist("1.0")
    controls.setAVDistField("2.0")


@pytest.mark.parametrize("setter", ["setAVDist", "setAVDistField"])
def test_simcontrols_set_av_dist_invalid_raises(setter):
    """setAVDist()/setAVDistField() should each raise, not crash, for a
    value that is neither numeric nor a findable file name."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError):
        getattr(controls, setter)("not_numeric_or_a_real_file")


def test_simcontrols_av_neb_fac_default_and_setters():
    """avNebFac defaults to a delta at 1 (here with no extinction at
    all); assigning the property and calling setAVNebFac() both replace
    it; a negative factor raises and leaves the old value in place."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.avNebFac.draw() == pytest.approx(1.0)
    controls.avNebFac = "2.0"
    assert controls.avNebFac.draw() == pytest.approx(2.0)
    controls.setAVNebFac("1.5")
    assert controls.avNebFac.draw() == pytest.approx(1.5)
    with pytest.raises(RuntimeError):
        controls.setAVNebFac("-1.0")
    assert controls.avNebFac.draw() == pytest.approx(1.5)
    with pytest.raises(RuntimeError):
        controls.setAVNebFac("not_numeric_or_a_real_file")


def test_simcontrols_cov_fac_default_and_setters():
    """covFac defaults to a delta at 0.5; assigning the property and
    calling setCovFac() both replace it; a value outside [0, 1] raises
    and leaves the old value in place."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.covFac.getMin() == controls.covFac.getMax() == pytest.approx(0.5)
    controls.covFac = "0.25"
    assert controls.covFac.draw() == pytest.approx(0.25)
    controls.setCovFac("0.75")
    assert controls.covFac.draw() == pytest.approx(0.75)
    for bad in ("-0.1", "1.5", "nan", "not_numeric_or_a_real_file"):
        with pytest.raises(RuntimeError):
            controls.setCovFac(bad)
        assert controls.covFac.draw() == pytest.approx(0.75)


def test_simcontrols_av_neb_fac_from_deck():
    """extinct.neb_factor in the input deck sets avNebFac."""
    deck = tomllib.loads(pathlib.Path(CLUSTER_DECK).read_text())
    deck["extinct"] = {"AV": 1.0, "neb_factor": 2.5, "model": "Calzetti_starburst"}
    controls = slug.SimControls(tomlkit.dumps(deck))
    assert controls.avNebFac.draw() == pytest.approx(2.5)


def _controls_with_extinct(av_field):
    """A SimControls built from CLUSTER_DECK with extinction enabled
    (extinct.AV/extinct.AV_field/extinct.model added), so extinct is
    populated -- shared by the setAVDistField() cache-rebuild tests
    below."""
    deck = tomllib.loads(pathlib.Path(CLUSTER_DECK).read_text())
    deck["extinct"] = {"AV": 1.0, "AV_field": av_field, "model": "Calzetti_starburst"}
    return slug.SimControls(tomlkit.dumps(deck))


def test_simcontrols_set_av_dist_field_rebuilds_extinct_cache():
    """setAVDistField() must rebuild extinct's own cached quantities
    (Extinct.rebuildCache()), not just avDistField itself -- otherwise
    applyExtinctionCts() (which reads extinctionFacCts_, precomputed
    from avDistField) would keep using a stale value computed from the
    *old* distribution. Checked by comparing applyExtinctionCts() on an
    unattenuated spectrum before and after changing extinct.AV_field
    from 1.0 (near-zero attenuation) to a much larger value (strong
    attenuation): the two must differ, and the "after" value must match
    a SimControls built with that same field value from the start."""
    controls = _controls_with_extinct(av_field=1e-6)
    spec = [1.0] * len(controls.wl())
    before = controls.extinct.applyExtinctionCts(spec)

    controls.setAVDistField("5.0")
    after = controls.extinct.applyExtinctionCts(spec)

    assert not np.allclose(before, after)

    expected_controls = _controls_with_extinct(av_field=5.0)
    expected = expected_controls.extinct.applyExtinctionCts(spec)
    assert np.allclose(after, expected)


def test_simcontrols_set_specsyn_installs_new_synthesizer(tmp_path):
    """setSpecsyn() should install a working spectral synthesizer on a
    SimControls built from a deck with no spectra.model (so wl() raises
    beforehand), transferring ownership of the Python-built Specsyn
    (mirroring FilterCollection.addFilter()'s own ownership-transfer
    behavior for a directly-built Filter)."""
    deck_text = pathlib.Path(CLUSTER_DECK).read_text()
    stripped = deck_text.replace('[spectra]\nmodel = "blackbody"\n\n', "")
    assert stripped != deck_text, "expected to find and strip a [spectra] section"
    deck_path = tmp_path / "no_spectra.in"
    deck_path.write_text(stripped)

    controls = slug.SimControls(str(deck_path), "cluster")
    with pytest.raises(RuntimeError):
        controls.wl()

    specsyn = slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), controls)
    controls.setSpecsyn(specsyn)

    assert list(controls.wl()) == pytest.approx(list(controls.wlObs()))
    assert len(controls.wl()) == 50

    with pytest.raises(ValueError):
        specsyn.wl()


def test_simcontrols_specsyn_survives_replacement():
    """A Specsyn read from the specsyn property is backed by a
    shared_ptr, not a raw pointer into SimControls's own storage, so
    it stays fully valid and keeps describing its own original data
    even after a later setSpecsyn() call replaces it -- unlike the
    argument passed directly to setSpecsyn() (see
    test_simcontrols_set_specsyn_installs_new_synthesizer), which is
    disowned by that call itself, this is about an object read back
    *before* the replacement."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setSpecsyn(slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), controls))
    old_specsyn = controls.specsyn
    assert len(old_specsyn.wl()) == 50

    controls.setSpecsyn(slug.SpecsynBlackbody(np.geomspace(4000.0, 8000.0, 30), controls))

    assert len(old_specsyn.wl()) == 50
    assert len(controls.specsyn.wl()) == 30


def test_simcontrols_set_specsyn_mismatched_controls_raises():
    """setSpecsyn() must reject a Specsyn built against a different
    SimControls than the one it's being installed on -- a Specsyn
    stores a live reference to whichever SimControls it was built
    against, so installing one bound elsewhere would leave it reading
    that other SimControls's own tolerances/redshift live, not this
    one's."""
    controls = slug.SimControls(CLUSTER_DECK)
    other_controls = slug.SimControls(CLUSTER_DECK)
    specsyn = slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), other_controls)

    with pytest.raises(ValueError):
        controls.setSpecsyn(specsyn)


def test_simcontrols_set_specsyn_rebuilds_extinct_cache():
    """setSpecsyn() must rebuild extinct's own cached quantities
    (Extinct.rebuildCache()), not just specsyn itself -- otherwise
    extinct.wl()/extinct() (interpolated onto controls.specsyn().wl())
    would keep describing the *old* spectral synthesizer's own
    wavelength grid. Checked by installing a new SpecsynBlackbody with
    a different wavelength range and confirming extinct.wl() is
    re-truncated from that new range (via wlDat(), the curve's own
    native coverage, unaffected by the rebuild) rather than the
    original one."""
    controls = _controls_with_extinct(av_field=1.0)
    wl_dat = list(controls.extinct.wlDat())

    new_specsyn = slug.SpecsynBlackbody(np.geomspace(wl_dat[0] - 200.0, wl_dat[-1] + 200.0, 80), controls)
    controls.setSpecsyn(new_specsyn)

    new_wl = list(controls.wl())
    expected_wl = [w for w in new_wl if wl_dat[0] <= w <= wl_dat[-1]]
    assert list(controls.extinct.wl()) == pytest.approx(expected_wl)
    assert len(controls.extinct.wl()) == len(controls.extinct.extinct())


def test_simcontrols_set_specsyn_none_empties_extinct_cache():
    """setSpecsyn(None) should not raise even when this SimControls
    already has an extinction curve -- Extinct tolerates a null
    specsyn by clearing its own cached quantities (wl()/extinct() end
    up empty) rather than throwing, so removing/replacing the spectral
    synthesizer stays a valid operation either way.
    applyExtinctionCts() should then raise, and installing a real
    specsyn again should make extinct fully usable once more."""
    controls = _controls_with_extinct(av_field=1.0)
    assert len(controls.extinct.wl()) > 0

    controls.setSpecsyn(None)

    assert controls.specsyn is None
    assert len(controls.extinct.wl()) == 0
    with pytest.raises(RuntimeError):
        controls.extinct.applyExtinctionCts([])

    new_specsyn = slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), controls)
    controls.setSpecsyn(new_specsyn)
    assert len(controls.extinct.wl()) > 0


def test_simcontrols_set_extinct_installs_new_curve():
    """setExtinct() should install a working Extinct on a SimControls
    whose extinct property was previously None, transferring ownership
    of the Python-built Extinct (mirroring setSpecsyn()'s own
    ownership-transfer behavior)."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.extinct is None

    ext = slug.Extinct("Calzetti_starburst", controls=controls)
    controls.setExtinct(ext)

    assert controls.extinct is not None
    assert len(controls.extinct.wl()) > 0
    assert len(controls.extinct.wl()) == len(controls.extinct.extinct())

    with pytest.raises(ValueError):
        ext.wl()


def test_simcontrols_extinct_survives_replacement():
    """An Extinct read from the extinct property stays fully valid,
    reflecting its own original curve, even after a later setExtinct()
    call replaces or removes it -- see
    test_simcontrols_specsyn_survives_replacement's own identical
    reasoning."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setExtinct(slug.Extinct("Calzetti_starburst", controls=controls))
    old_extinct = controls.extinct
    old_wl = list(old_extinct.wl())
    assert len(old_wl) > 0

    controls.setExtinct(slug.Extinct("Calzetti_starburst", controls=controls))
    assert list(old_extinct.wl()) == pytest.approx(old_wl)

    controls.setExtinct(None)
    assert list(old_extinct.wl()) == pytest.approx(old_wl)


def test_simcontrols_set_extinct_none_removes_curve():
    """setExtinct(None) should remove an already-installed extinction
    curve, leaving the extinct property None again."""
    controls = _controls_with_extinct(av_field=1.0)
    assert controls.extinct is not None

    controls.setExtinct(None)
    assert controls.extinct is None


def test_simcontrols_set_extinct_mismatched_controls_raises():
    """setExtinct() must reject an Extinct built against a different
    SimControls than the one it's being installed on -- an Extinct
    stores a live reference to whichever SimControls it was built
    against, so installing one bound elsewhere would leave its cached
    quantities silently describing that other SimControls's own
    settings, not this one's."""
    controls = slug.SimControls(CLUSTER_DECK)
    other_controls = slug.SimControls(CLUSTER_DECK)
    ext = slug.Extinct("Calzetti_starburst", controls=other_controls)

    with pytest.raises(ValueError):
        controls.setExtinct(ext)


def test_simcontrols_set_nebular_installs_new_grid():
    """setNebular() should install a working Nebular on a SimControls
    whose nebular property was previously None (CLUSTER_DECK sets
    nebular.compute_neb = false), transferring ownership of the
    Python-built Nebular (mirroring setSpecsyn()'s own
    ownership-transfer behavior)."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.nebular is None

    neb = slug.Nebular("tests/nebular/assets/nebular_test.h5", "MIST_test", controls)
    controls.setNebular(neb)

    assert controls.nebular is not None
    assert len(controls.nebular.lineWl()) > 0

    with pytest.raises(ValueError):
        neb.lineWl()


def _deck_without_spectra(tmp_path, *, compute_neb):
    """Write a copy of CLUSTER_DECK with its [spectra] section removed
    and nebular.compute_neb set to compute_neb (or removed entirely
    if compute_neb is None), returning its path as a str."""
    deck_text = pathlib.Path(CLUSTER_DECK).read_text()
    stripped = deck_text.replace('[spectra]\nmodel = "blackbody"\n\n', "")
    assert stripped != deck_text, "expected to find and strip a [spectra] section"
    neb_section = "[nebular]\ncompute_neb = false\n"
    assert neb_section in stripped, "expected to find CLUSTER_DECK's [nebular] section"
    replacement = "" if compute_neb is None else (
        "[nebular]\ncompute_neb = " + ("true" if compute_neb else "false") + "\n")
    deck_path = tmp_path / "no_spectra_neb.in"
    deck_path.write_text(stripped.replace(neb_section, replacement))
    return str(deck_path)


def test_simcontrols_nebular_defaults_off_without_spectra(tmp_path):
    """With no [spectra] section, nebular.compute_neb defaults to false
    (nebular emission is added to a synthesized spectrum, so it needs
    one) rather than trying to build a Nebular with nothing to resample
    onto -- the nebular property is None even with no [nebular] section
    at all. Explicitly setting compute_neb = true is an error."""
    controls = slug.SimControls(_deck_without_spectra(tmp_path, compute_neb=None), "cluster")
    assert controls.nebular is None

    with pytest.raises(RuntimeError, match="compute_neb"):
        slug.SimControls(_deck_without_spectra(tmp_path, compute_neb=True), "cluster")


def test_nebular_requires_specsyn(tmp_path):
    """Constructing a Nebular against a SimControls with no spectral
    synthesizer raises ValueError, rather than dereferencing the null
    specsyn() to get a wavelength grid."""
    controls = slug.SimControls(_deck_without_spectra(tmp_path, compute_neb=False), "cluster")
    assert controls.specsyn is None

    with pytest.raises(ValueError, match="specsyn"):
        slug.Nebular("tests/nebular/assets/nebular_test.h5", "MIST_test", controls)


def test_simcontrols_nebular_survives_replacement():
    """A Nebular read from the nebular property stays fully valid
    after a later setNebular() call replaces or removes it -- see
    test_simcontrols_specsyn_survives_replacement's own identical
    reasoning."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setNebular(slug.Nebular("tests/nebular/assets/nebular_test.h5", "MIST_test", controls))
    old_nebular = controls.nebular
    old_line_wl = list(old_nebular.lineWl())
    assert len(old_line_wl) > 0

    controls.setNebular(None)
    assert list(old_nebular.lineWl()) == pytest.approx(old_line_wl)


def _cluster_deck_text_with(section, line):
    """CLUSTER_DECK's text with an extra line inserted just after the
    header of the given [section], returning the new text and the
    (1-based) line number the new line ends up on."""
    lines = pathlib.Path(CLUSTER_DECK).read_text().splitlines()
    header = lines.index(f"[{section}]")
    lines.insert(header + 1, line)
    return "\n".join(lines) + "\n", header + 2


def test_simcontrols_unused_keys_reports_stray_keys():
    """A key nothing reads is listed in unusedKeys with its line in the
    deck and a hint for what it was probably meant to be: n_trial given
    under [output] rather than at the top level, and a misspelled
    stars.v_vcrit."""
    text, _ = _cluster_deck_text_with("output", "n_trial = 5")
    text = text.replace("[stars]\n", "[stars]\nv_vcirt = 0.1\n", 1)
    line = text.splitlines().index("n_trial = 5") + 1  # after both insertions
    controls = slug.SimControls(text)

    keys = {key["path"]: key for key in controls.unusedKeys}
    assert sorted(keys) == ["output.n_trial", "stars.v_vcirt"]
    assert keys["output.n_trial"]["line"] == line
    assert keys["output.n_trial"]["hint"] == "did you mean 'n_trial'?"
    assert keys["stars.v_vcirt"]["hint"] == "did you mean 'stars.v_vcrit'?"
    assert controls.strictInput is False


def test_simcontrols_unused_keys_empty_for_clean_deck():
    """A deck with no stray keys reports none, and none ignored."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.unusedKeys == []
    assert controls.strictInput is False


def test_simcontrols_strict_input_rejects_unused_keys():
    """With strict_input = true, an unused key is an error naming it."""
    text, _ = _cluster_deck_text_with("output", "n_trial = 5")
    text = "strict_input = true\n" + text
    with pytest.raises(RuntimeError, match="output.n_trial"):
        slug.SimControls(text)


def test_simcontrols_ignored_keys_have_reasons():
    """A valid key that is not read because of the simulation's own
    settings (nebular.log_U with compute_neb = false) is listed in
    ignoredKeys with a reason, not in unusedKeys."""
    text, _ = _cluster_deck_text_with("nebular", "log_U = -2.0")
    controls = slug.SimControls(text)
    assert controls.unusedKeys == []
    ignored = {key["path"]: key for key in controls.ignoredKeys}
    assert "nebular.log_U" in ignored
    assert "compute_neb" in ignored["nebular.log_U"]["reason"]


def test_repo_input_decks_have_no_unused_keys(monkeypatch):
    """Every input deck in the repository's tests and examples leaves no
    key unused, so a misplaced or misspelled key (like n_trial under
    [output]) cannot creep back in unnoticed. Decks that cannot be
    constructed at all -- ones that are invalid on purpose, or that need
    data files that are not present -- are skipped."""
    root = pathlib.Path.cwd()
    decks = sorted(set(glob.glob("tests/**/*.in", recursive=True)) | set(glob.glob("examples/*/*.toml")))
    found = 0
    checked = 0
    problems = {}
    for deck in decks:
        try:
            contents = tomllib.loads((root / deck).read_text())
        except (tomllib.TOMLDecodeError, UnicodeDecodeError):
            continue
        if "sim_type" not in contents:
            continue  # not an input deck
        found += 1
        # Examples locate their own files relative to their own directory
        deck_dir = root / pathlib.Path(deck).parent if deck.startswith("examples/") else root
        monkeypatch.chdir(deck_dir)
        try:
            controls = slug.SimControls(str((root / deck).resolve()))
        except (RuntimeError, ValueError):
            continue
        checked += 1
        if controls.unusedKeys:
            problems[deck] = [f"{key['path']} (line {key['line']})" for key in controls.unusedKeys]
    # The number of decks found does not depend on which data files are
    # installed, so it guards against the search itself being broken; how
    # many of them can be constructed does depend on that (some need
    # large data files that not every environment has), so only require
    # a modest number
    assert found >= 30, f"only {found} input decks were found; expected the repo's decks to be found"
    assert checked >= 10, f"only {checked} of {found} decks could be constructed and checked"
    assert not problems, f"input decks with keys that nothing reads: {problems}"


def test_simcontrols_set_nebular_none_removes_grid():
    """setNebular(None) should remove an already-installed nebular
    emission grid, leaving the nebular property None again."""
    deck = tomllib.loads(pathlib.Path(CLUSTER_DECK).read_text())
    deck["nebular"] = {"compute_neb": True, "table": "tests/nebular/assets/nebular_test.h5"}
    controls = slug.SimControls(tomlkit.dumps(deck))
    assert controls.nebular is not None

    controls.setNebular(None)
    assert controls.nebular is None


def test_simcontrols_set_nebular_mismatched_controls_raises():
    """setNebular() must reject a Nebular built against a different
    SimControls than the one it's being installed on -- see
    test_simcontrols_set_extinct_mismatched_controls_raises's own
    identical reasoning."""
    controls = slug.SimControls(CLUSTER_DECK)
    other_controls = slug.SimControls(CLUSTER_DECK)
    neb = slug.Nebular("tests/nebular/assets/nebular_test.h5", "MIST_test", other_controls)

    with pytest.raises(ValueError):
        controls.setNebular(neb)


def test_simcontrols_set_filters_installs_new_collection():
    """setFilters() should install a working FilterCollection on a
    SimControls built from a deck with no phot.filters (so Cluster.phot()
    stays empty), reflected in a Cluster built afterward."""
    controls = slug.SimControls(CLUSTER_DECK)

    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)
    fc.addFilter("Q(HI)")
    controls.setFilters(fc)

    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 35, 0.0, controls)
    assert len(cluster.phot()) == 0

    cluster.advance(5.0)

    assert len(cluster.phot()) == 1
    assert cluster.phot()[0] > 0.0


def test_simcontrols_filters_survives_replacement():
    """A FilterCollection read from the filters property stays fully
    valid after a later setFilters() call replaces it -- see
    test_simcontrols_specsyn_survives_replacement's own identical
    reasoning."""
    controls = slug.SimControls(CLUSTER_DECK)
    first = slug.FilterCollection([], slug.PhotSystem.Flambda)
    first.addFilter("Q(HI)")
    controls.setFilters(first)
    old_filters = controls.filters
    assert list(old_filters.filterNames()) == ["Q(HI)"]

    second = slug.FilterCollection([], slug.PhotSystem.Flambda)
    controls.setFilters(second)

    assert list(old_filters.filterNames()) == ["Q(HI)"]
    assert list(controls.filters.filterNames()) == []


def test_simcontrols_set_tracks_installs_new_tracks():
    """setTracks() should install new stellar tracks, transferring
    ownership of the Python-built Tracks3D, and a Cluster built
    afterward should work normally with them. CLUSTER_DECK's [Fe/H] is
    fixed (constFeH() is True), so this also exercises setTracks()'s
    own recomputation of tracks2D() (constFeHTracks_) from the new
    tracks -- the new Tracks3D spans the full MIST_test grid (unlike
    CLUSTER_DECK's own tracks_, loaded as a single degenerate slice
    at exactly [Fe/H] = 0.0, see testClusterVarFeH.in's own comment),
    so the recomputed slice at [Fe/H] = 0.0 comes from genuinely
    different (interpolated, not just copied) track data than before."""
    controls = slug.SimControls(CLUSTER_DECK)

    tracks = slug.Tracks3D(TRACK_SET, -1.0, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)
    controls.setTracks(tracks)

    with pytest.raises(ValueError):
        tracks.mMin()

    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 36, 0.0, controls)
    cluster.advance(5.0)

    assert len(cluster.starMasses()) + len(cluster.deadStarMasses()) > 0
    assert len(cluster.spec()) > 0
    assert all(np.isfinite(v) for v in cluster.spec())


def test_simcontrols_tracks_survives_replacement():
    """A Tracks3D read from the tracks property stays fully valid
    after a later setTracks() call replaces it -- see
    test_simcontrols_specsyn_survives_replacement's own identical
    reasoning. Unlike specsyn/extinct/nebular/filters/yields,
    SimControls's own tracks_ used to be a plain value member (not a
    pointer at all), so this specifically exercises the shared_ptr
    conversion described in setTracks()'s own docstring."""
    controls = slug.SimControls(CLUSTER_DECK)
    old_tracks = controls.tracks
    old_mmin = old_tracks.mMin()

    new_tracks = slug.Tracks3D(TRACK_SET, -1.0, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)
    controls.setTracks(new_tracks)

    assert old_tracks.mMin() == pytest.approx(old_mmin)
    assert controls.tracks is not old_tracks
    with pytest.raises(ValueError):
        new_tracks.mMin()


def test_simcontrols_set_tracks_rejects_uncovered_feh():
    """setTracks() and the tracks property should both raise ValueError
    for tracks whose [Fe/H] range does not cover the current [Fe/H]
    distribution (CLUSTER_DECK's fixed [Fe/H] = 0.0 is outside
    [-1.0, -0.75]), leaving the SimControls' own tracks unchanged and
    the rejected Tracks3D still usable from Python -- ownership is only
    transferred once the check has passed."""
    controls = slug.SimControls(CLUSTER_DECK)
    old_tracks = controls.tracks

    for install in (controls.setTracks, lambda t: setattr(controls, "tracks", t)):
        rejected = slug.Tracks3D(TRACK_SET, -1.0, -0.75, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)
        with pytest.raises(ValueError, match="does not cover"):
            install(rejected)
        assert rejected.mMin() > 0.0
        assert controls.tracks.mMin() == pytest.approx(old_tracks.mMin())


LOWMASS_TRACK_SET = "MIST_test_lowmass"  # MIST_test truncated at 100 Msun


def lowmass_tracks():
    """Build MIST_test_lowmass tracks covering CLUSTER_DECK's [Fe/H]."""
    return slug.Tracks3D(LOWMASS_TRACK_SET, -0.5, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)


def test_simcontrols_imf_must_lie_within_tracks():
    """setIMF() should raise ValueError for an IMF extending above the
    current tracks' maximum mass, and setTracks() for tracks whose
    maximum mass is below the current IMF's, each leaving the
    SimControls unchanged and (for setTracks()) the rejected Tracks3D
    still usable from Python."""
    controls = slug.SimControls(CLUSTER_DECK)
    imf_max = controls.imf.getMax()
    with pytest.raises(ValueError, match="exceeds the maximum mass"):
        controls.setIMF("400.0")
    assert controls.imf.getMax() == pytest.approx(imf_max)

    controls.imf = "300.0"
    for install in (controls.setTracks, lambda t: setattr(controls, "tracks", t)):
        rejected = lowmass_tracks()
        with pytest.raises(ValueError, match="maximum mass"):
            install(rejected)
        assert rejected.mMax() == pytest.approx(100.0)
        assert controls.tracks.mMax() == pytest.approx(300.0)

    controls.imf = "50.0"
    controls.tracks = lowmass_tracks()
    assert controls.tracks.mMax() == pytest.approx(100.0)


@pytest.mark.parametrize("imf, tracks_max", [("50.0", 100.0), ("250.0", 300.0)])
def test_simcontrols_constructor_imf_and_tracks_any_order(imf, tracks_max):
    """Passing both imf and tracks to the constructor should accept a
    pair where the IMF lies within the tracks, regardless of the deck's
    own IMF: a 50 Msun IMF with tracks ending at 100 Msun (the IMF must
    be applied first, since the tracks would fail against the deck's
    120 Msun IMF), and a 250 Msun IMF with tracks ending at 300 Msun
    (the tracks are applied first)."""
    tracks = lowmass_tracks() if tracks_max < 300.0 else slug.Tracks3D(
        TRACK_SET, -0.5, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)
    controls = slug.SimControls(CLUSTER_DECK, imf=imf, tracks=tracks)
    assert controls.imf.getMax() == pytest.approx(float(imf))
    assert controls.tracks.mMax() == pytest.approx(tracks_max)


def test_simcontrols_set_specsyn_and_yields_reject_narrower_feh():
    """setSpecsyn()/setYields() should raise ValueError for an object
    built for a narrower [Fe/H] range (requestedFehMin()/Max()) than the
    installed one -- or, with none installed, than the [Fe/H]
    distribution -- leaving the rejected object usable from Python.
    The deck's own blackbody synthesizer has no [Fe/H] axis, so its
    range is unbounded and any library-based replacement is narrower;
    after removing it, a library covering the distribution is accepted.
    A Yields built while the distribution was narrowed is rejected once
    it has been broadened again."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["stars"]["FeH"] = "tests/core/assets/testClusterSpecsynFullFeHDist.toml"
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    controls = slug.SimControls(tomlkit.dumps(deck))

    assert controls.specsyn.requestedFehMin() == -np.inf
    assert controls.specsyn.requestedFehMax() == np.inf

    def bosz():
        return slug.SpecsynLibNoWind(
            "BOSZ_test", -1.0, 0.0, afe=0.0, micro_turb=0.0,
            registry_name="tests/specsyn/assets/spectra.toml", controls=controls)

    rejected = bosz()
    with pytest.raises(ValueError, match="does not contain"):
        controls.setSpecsyn(rejected)
    assert rejected.requestedFehMin() == -1.0
    assert controls.specsyn.requestedFehMin() == -np.inf
    controls.setSpecsyn(None)
    controls.setSpecsyn(bosz())
    assert controls.specsyn.requestedFehMin() == -1.0

    assert controls.yields.requestedFehMin() == -1.0
    assert controls.yields.requestedFehMax() == 0.0
    controls.feH = "-0.5"
    narrow = slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY)
    controls.feH = "tests/core/assets/testClusterSpecsynFullFeHDist.toml"
    with pytest.raises(ValueError, match="does not contain"):
        controls.setYields(narrow)
    assert narrow.requestedFehMin() == -0.5
    assert controls.yields.requestedFehMin() == -1.0

    # Mutating the installed Yields with a pre-built channel narrower
    # than the [Fe/H] distribution is rejected by every ownership-
    # transferring path, leaving the channel usable and the Yields
    # unchanged
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, -0.5, 0.0, registry_name=YIELDS_REGISTRY)
    installed = controls.yields
    n_channels = len(installed.yieldChannels)
    for install in (installed.addChannel, installed.setChannels,
                    lambda c: setattr(installed, "yieldChannels", c)):
        arg = channel if install == installed.addChannel else [channel]
        with pytest.raises(ValueError, match="installed in its SimControls"):
            install(arg)
        assert channel.requestedFehMin() == -0.5
        assert len(installed.yieldChannels) == n_channels


def test_simcontrols_set_min_stoch_mass_disables_stochastic_sampling():
    """setMinStochMass() with a value above the IMF's own maximum mass
    should drive the stochastic mass fraction (recomputed internally
    as imf().integral(min_stoch_mass, imf().getMax())) to zero, so no
    stars in a Cluster built from the resulting SimControls are drawn
    individually (starMasses() empty), while the continuously-sampled
    population still produces a valid spectrum."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setMinStochMass(1e6)

    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 37, 0.0, controls)
    assert len(cluster.starMasses()) == 0

    cluster.advance(5.0)

    assert len(cluster.spec()) > 0
    assert all(np.isfinite(v) for v in cluster.spec())


def test_simcontrols_imf_property():
    """The imf property should read back a real PDF reflecting the
    deck's own stars.IMF, and assigning a str to it should have the
    same effect as setIMF()."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert isinstance(controls.imf, slug.PDF)
    assert controls.imf.valid()

    controls.imf = "20.0"
    assert controls.imf.getMin() == pytest.approx(20.0)
    assert controls.imf.getMax() == pytest.approx(20.0)


def test_simcontrols_cmf_property():
    """The cmf property should read back a real PDF reflecting the
    deck's own clusters.CMF, and assigning a str to it should have the
    same effect as setCMF()."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.cmf.getMin() == pytest.approx(CLUSTER_TARGET_MASS)

    controls.cmf = "500.0"
    assert controls.cmf.getMin() == pytest.approx(500.0)


def test_simcontrols_feh_property():
    """The feH property should read back a real PDF, and assigning a
    str to it should have the same effect as setFeH() -- including
    rebuilding tracks2D() when constFeH() becomes True, exercised here
    via VAR_FEH_DECK exactly as in
    test_simcontrols_set_feh_rebuilds_tracks2d_cache."""
    controls = slug.SimControls(VAR_FEH_DECK)
    assert controls.feH.getMin() == pytest.approx(-0.5)
    assert controls.feH.getMax() == pytest.approx(0.5)

    controls.feH = "-0.25"
    assert controls.feH.getMin() == pytest.approx(-0.25)
    assert controls.feH.getMax() == pytest.approx(-0.25)

    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 38, 0.0, controls)
    cluster.advance(5.0)
    assert len(cluster.spec()) > 0


def test_simcontrols_clf_property():
    """The clf property should read back a real PDF, and assigning a
    str to it should have the same effect as setCLF()."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.clf = "1e7"
    assert controls.clf.getMin() == pytest.approx(1e7)


def test_simcontrols_sfr_property():
    """The sfr property should read back a real PDF, and assigning a
    str to it should have the same effect as setSFR()."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.sfr = "1.0"
    assert controls.sfr.valid()


def test_simcontrols_fcluster_property():
    """The fCluster property should default to 1.0 and be assignable,
    with the same effect as setFCluster()."""
    controls = slug.SimControls(GALAXY_DECK)
    assert controls.fCluster == pytest.approx(1.0)

    controls.fCluster = 0.5
    assert controls.fCluster == pytest.approx(0.5)

    controls.setFCluster(0.75)
    assert controls.fCluster == pytest.approx(0.75)


def test_simcontrols_write_flag_properties():
    """The six output content flags (writeCluster/writeClusterSpec/
    writeClusterPhot/writeGalaxy/writeGalaxySpec/writeGalaxyPhot)
    should default to True (CLUSTER_DECK's own deck sets none of the
    corresponding output.write_* keys), and be assignable either via
    the property or via the matching setWrite*() method, with the
    same effect."""
    controls = slug.SimControls(CLUSTER_DECK)

    properties = (
        "writeCluster", "writeClusterSpec", "writeClusterPhot",
        "writeGalaxy", "writeGalaxySpec", "writeGalaxyPhot",
    )
    for name in properties:
        assert getattr(controls, name) is True

    controls.writeCluster = False
    assert controls.writeCluster is False

    controls.setWriteCluster(True)
    assert controls.writeCluster is True

    controls.setWriteGalaxyPhot(False)
    assert controls.writeGalaxyPhot is False

    controls.writeGalaxyPhot = True
    assert controls.writeGalaxyPhot is True


def test_simcontrols_write_flag_read_from_deck():
    """A deck that explicitly sets output.write_cluster = false should
    be reflected in the writeCluster property immediately after
    construction, not just via the setter."""
    deck = tomllib.loads(pathlib.Path(CLUSTER_DECK).read_text())
    deck["output"]["write_cluster"] = False
    controls = slug.SimControls(tomlkit.dumps(deck))
    assert controls.writeCluster is False
    assert controls.writeClusterSpec is True


def test_simcontrols_output_identity_properties():
    """modelName, outDir, nTrial, and outputMode should each be readable
    as a property, reflect deck values (or defaults), and be writable
    both via the property and via the matching set*() method."""
    controls = slug.SimControls(CLUSTER_DECK)

    # Default values when the deck sets none of these explicitly
    assert controls.modelName == "slug_sim"
    assert controls.outDir == ""
    assert controls.nTrial == 1
    assert controls.outputMode == slug.SimControls.OutputMode.h5

    # Assign via property; read back via property
    controls.modelName = "my_run"
    assert controls.modelName == "my_run"

    controls.outDir = "/tmp/slug_out"
    assert controls.outDir == "/tmp/slug_out"

    controls.nTrial = 42
    assert controls.nTrial == 42

    controls.outputMode = slug.SimControls.OutputMode.ascii
    assert controls.outputMode == slug.SimControls.OutputMode.ascii

    # Assign via setter method; read back via property
    controls.setModelName("other_run")
    assert controls.modelName == "other_run"

    controls.setOutDir("")
    assert controls.outDir == ""

    controls.setNTrial(7)
    assert controls.nTrial == 7

    controls.setOutputMode(slug.SimControls.OutputMode.h5)
    assert controls.outputMode == slug.SimControls.OutputMode.h5


def test_simcontrols_output_identity_from_deck():
    """modelName, outDir, nTrial, and outputMode should reflect values
    actually set in the input deck, not just the defaults."""
    import tomlkit
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck.setdefault("output", tomlkit.table())
    deck["output"]["model_name"] = "deck_model"
    deck["output"]["out_dir"] = "/deck/dir"
    deck["output"]["output_mode"] = "ascii"
    deck["n_trial"] = 5
    controls = slug.SimControls(tomlkit.dumps(deck))
    assert controls.modelName == "deck_model"
    assert controls.outDir == "/deck/dir"
    assert controls.nTrial == 5
    assert controls.outputMode == slug.SimControls.OutputMode.ascii


def test_simcontrols_verbosity_property():
    """verbosity should default to 0, be readable as a property, and be
    writable both via the property and via setVerbosity()."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.verbosity == 0
    controls.verbosity = 3
    assert controls.verbosity == 3
    controls.setVerbosity(0)
    assert controls.verbosity == 0


def test_simcontrols_out_times_property():
    """outTimes should return the deck's output times as a list, and
    assigning a list should replace them (clearing any distribution)."""
    controls = slug.SimControls(CLUSTER_DECK)
    original = controls.outTimes
    assert isinstance(original, list)
    assert len(original) > 0

    new_times = [1e6, 1e7, 1e8]
    controls.outTimes = new_times
    assert controls.outTimes == new_times

    controls.setOutTimes([5e8])
    assert controls.outTimes == [5e8]

    with pytest.raises((ValueError, RuntimeError)):
        controls.setOutTimes([])


def test_simcontrols_input_deck_str_property():
    """inputDeckStr should round-trip to a table equivalent to the deck
    that built this SimControls, and be read-only (no setInputDeckStr/
    no setter -- assigning to the property should fail)."""
    deck_text = pathlib.Path(CLUSTER_DECK).read_text()
    controls = slug.SimControls(deck_text)
    assert tomllib.loads(controls.inputDeckStr) == tomllib.loads(deck_text)

    with pytest.raises(AttributeError):
        controls.inputDeckStr = "sim_type = \"cluster\"\n"


def test_simcontrols_specsyn_property():
    """The specsyn property should read back the Specsyn requested via
    spectra.model, and assigning a Specsyn to it should have the same
    effect as setSpecsyn(), transferring ownership."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert isinstance(controls.specsyn, slug.SpecsynBlackbody)

    new_specsyn = slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), controls)
    controls.specsyn = new_specsyn
    assert len(controls.wl()) == 50
    with pytest.raises(ValueError):
        new_specsyn.wl()


def test_specsyn_explicit_wl_grid():
    """An explicit, non-uniform wl grid passed to SpecsynBlackbody is
    used exactly as given; omitting it falls back to the built-in
    default grid; and a malformed one raises ValueError."""
    controls = slug.SimControls(CLUSTER_DECK)
    wl_in = [1000.0, 2000.0, 6560.0, 6561.0, 6562.0, 9000.0]
    assert slug.SpecsynBlackbody(wl=wl_in, controls=controls).wl() == wl_in
    assert len(slug.SpecsynBlackbody(controls=controls).wl()) == 1000
    with pytest.raises(ValueError):
        slug.SpecsynBlackbody(wl=[3000.0, 2000.0], controls=controls)
    with pytest.raises(ValueError):
        slug.SpecsynBlackbody(wl=[3000.0], controls=controls)


def test_refine_wl_grid():
    """refineWlGrid puts exactly min_points points across a range
    narrower than a grid cell, landing on its edges, leaves the rest
    of the grid untouched, and rejects min_points = 1."""
    wl = list(np.geomspace(1000.0, 10000.0, 21))
    refined = slug.refineWlGrid(wl, [(6550.0, 6575.0)], 12)
    inside = [w for w in refined if 6550.0 <= w <= 6575.0]
    assert len(inside) == 12
    assert inside[0] == 6550.0 and inside[-1] == 6575.0
    assert len(refined) == len(wl) + 12
    assert all(b > a for a, b in zip(refined[:-1], refined[1:]))
    assert slug.refineWlGrid(wl, [(6550.0, 6575.0)], 0) == wl
    with pytest.raises(ValueError):
        slug.refineWlGrid(wl, [(6550.0, 6575.0)], 1)


def test_simcontrols_min_filter_points():
    """spectra.min_filter_points refines the SimControls' own output
    grid across each filter, and is readable back via minFilterPoints;
    it defaults to 32 when absent, and 0 disables it."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["spectra"]["min_filter_points"] = 20
    deck["phot"] = {"filters": ["ideal_energy_6555_6570"]}
    controls = slug.SimControls(tomlkit.dumps(deck))
    assert controls.minFilterPoints == 20
    inside = [w for w in controls.wl() if 6555.0 <= w <= 6570.0]
    assert len(inside) == 20

    # Default when the key is absent; 0 disables refinement entirely
    assert slug.SimControls(CLUSTER_DECK).minFilterPoints == 32
    deck["spectra"]["min_filter_points"] = 0
    unrefined = slug.SimControls(tomlkit.dumps(deck))
    assert unrefined.minFilterPoints == 0
    assert len(unrefined.wl()) == 2048


def test_simcontrols_filters_property():
    """The filters property should be None when phot.filters was not
    given, and reflect an assigned FilterCollection afterward,
    transferring ownership like setFilters()."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.filters is None

    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)
    fc.addFilter("Q(HI)")
    controls.filters = fc
    assert controls.filters is not None
    assert controls.filters.filterNames() == ["Q(HI)"]


def test_simcontrols_tracks_property():
    """The tracks property should read back the current stellar
    tracks, and assigning a Tracks3D to it should have the same effect
    as setTracks(), transferring ownership."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.tracks.mMin() == pytest.approx(0.1)
    assert controls.tracks.mMax() == pytest.approx(300.0)

    new_tracks = slug.Tracks3D(TRACK_SET, -1.0, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)
    controls.tracks = new_tracks
    assert controls.tracks.mMin() == pytest.approx(0.1)
    assert controls.tracks.mMax() == pytest.approx(300.0)
    with pytest.raises(ValueError):
        new_tracks.mMin()


def test_simcontrols_extinct_property():
    """The extinct property should read back the current extinction
    curve (or None), and assigning an Extinct to it should have the
    same effect as setExtinct(), transferring ownership -- assigning
    None should remove one already present."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.extinct is None

    ext = slug.Extinct("Calzetti_starburst", controls=controls)
    controls.extinct = ext
    assert controls.extinct is not None
    assert len(controls.extinct.wl()) > 0
    with pytest.raises(ValueError):
        ext.wl()

    controls.extinct = None
    assert controls.extinct is None


def test_simcontrols_nebular_property():
    """The nebular property should read back the current nebular
    emission grid (or None), and assigning a Nebular to it should have
    the same effect as setNebular(), transferring ownership --
    assigning None should remove one already present."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.nebular is None

    neb = slug.Nebular("tests/nebular/assets/nebular_test.h5", "MIST_test", controls)
    controls.nebular = neb
    assert controls.nebular is not None
    assert len(controls.nebular.lineWl()) > 0
    with pytest.raises(ValueError):
        neb.lineWl()

    controls.nebular = None
    assert controls.nebular is None


def test_simcontrols_min_stoch_mass_property():
    """The minStochMass property should read back its current value,
    and assigning a value to it should have the same effect as
    setMinStochMass()."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.minStochMass == pytest.approx(0.0)

    controls.minStochMass = 1e6
    assert controls.minStochMass == pytest.approx(1e6)

    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 39, 0.0, controls)
    assert len(cluster.starMasses()) == 0


def test_simcontrols_int_tolerance_properties(sim_controls):
    """intRelTol/intAbsTol/intMaxIter should be readable and
    assignable as properties, matching setIntRelTol()/setIntAbsTol()/
    setIntMaxIter()'s own effect."""
    sim_controls.intRelTol = 1e-4
    assert sim_controls.intRelTol == pytest.approx(1e-4)

    sim_controls.intAbsTol = 1e-8
    assert sim_controls.intAbsTol == pytest.approx(1e-8)

    sim_controls.intMaxIter = 100
    assert sim_controls.intMaxIter == 100

    # Restore defaults so this shared, module-scoped fixture doesn't
    # leak state into other tests
    sim_controls.intRelTol = 1e-2
    sim_controls.intAbsTol = 0.0
    sim_controls.intMaxIter = 0


def test_simcontrols_int_tolerance_properties_without_specsyn(tmp_path):
    """Reading or assigning the int*Tol/intMaxIter properties should
    work even if no spectral synthesizer was requested -- unlike
    before SimPhysics and SimControls merged, when these properties
    forwarded to (and so required) a spectral synthesizer, they are
    now plain members of SimControls itself, read live by whatever
    Specsyn a SimControls does end up building (see Specsyn's own
    controls_ member), but never dependent on one existing at all."""
    deck_text = pathlib.Path(CLUSTER_DECK).read_text()
    stripped = deck_text.replace('[spectra]\nmodel = "blackbody"\n\n', "")
    deck_path = tmp_path / "no_spectra.in"
    deck_path.write_text(stripped)
    controls = slug.SimControls(str(deck_path), "cluster")

    assert controls.intRelTol == pytest.approx(1e-2)
    controls.intRelTol = 1e-4
    assert controls.intRelTol == pytest.approx(1e-4)


def test_simcontrols_constructor_kwargs_string_properties():
    """SimControls's constructor should accept imf/cmf/feH/clf/sfr as
    keyword arguments, each applying the corresponding setter after
    the deck-driven SimControls is otherwise fully built -- equivalent
    to constructing plain and then assigning the property. Uses
    VAR_FEH_DECK for feH specifically so the value actually changes
    (see test_simcontrols_set_feh_rebuilds_tracks2d_cache's own
    comment for why CLUSTER_DECK can't be used for that one)."""
    controls = slug.SimControls(CLUSTER_DECK, "cluster", imf="20.0", cmf="500.0",
                                 clf="1e7", sfr="1.0")
    assert controls.imf.getMin() == pytest.approx(20.0)
    assert controls.cmf.getMin() == pytest.approx(500.0)
    assert controls.clf.getMin() == pytest.approx(1e7)
    assert controls.sfr.valid()

    feh_controls = slug.SimControls(VAR_FEH_DECK, "cluster", feH="-0.25")
    assert feh_controls.feH.getMin() == pytest.approx(-0.25)
    assert feh_controls.feH.getMax() == pytest.approx(-0.25)


def test_simcontrols_constructor_kwargs_compute_lbol():
    """SimControls's constructor should accept computeLbol as a keyword
    argument, applying setComputeLbol()."""
    controls = slug.SimControls(CLUSTER_DECK, "cluster", computeLbol=True)
    assert controls.computeLbol


def test_simcontrols_constructor_kwargs_move_only_properties():
    """SimControls's constructor should accept filters/tracks as
    keyword arguments, each transferring ownership exactly like the
    corresponding property/setter does (disowning the Python object
    passed in). specsyn is exercised separately, in
    test_simcontrols_constructor_kwargs_specsyn_mismatched_controls_raises
    -- unlike FilterCollection/Tracks3D, a Specsyn must be built
    against the exact SimControls it ends up installed on (see
    setSpecsyn()'s own docstring), which the constructor's own kwarg
    path can never satisfy (that SimControls doesn't exist yet at the
    point a specsyn= value would need to be built), so it doesn't fit
    this shared success-path pattern."""
    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)
    fc.addFilter("Q(HI)")
    tracks = slug.Tracks3D(TRACK_SET, -1.0, 0.5, KNOWN_VVCRIT, KNOWN_AFE, REGISTRY)

    controls = slug.SimControls(
        CLUSTER_DECK, "cluster", filters=fc, tracks=tracks)

    assert controls.filters.filterNames() == ["Q(HI)"]
    assert controls.tracks.mMin() == pytest.approx(0.1)
    assert controls.tracks.mMax() == pytest.approx(300.0)

    for obj, method in ((fc, "filterNames"), (tracks, "mMin")):
        with pytest.raises(ValueError):
            getattr(obj, method)()


def test_simcontrols_constructor_kwargs_specsyn_mismatched_controls_raises():
    """Passing specsyn= to the constructor with a Specsyn built against
    a different SimControls must raise ValueError (via setSpecsyn()'s
    own cross-SimControls validation) rather than silently installing
    it -- see the constructor's own docstring on why specsyn can't
    usefully be passed this way at all, unlike filters/tracks."""
    other_controls = slug.SimControls(CLUSTER_DECK)
    specsyn = slug.SpecsynBlackbody(np.geomspace(3000.0, 9000.0, 50), other_controls)

    with pytest.raises(ValueError):
        slug.SimControls(CLUSTER_DECK, "cluster", specsyn=specsyn)


def test_simcontrols_constructor_kwargs_numeric_properties():
    """SimControls's constructor should accept minStochMass/intRelTol/
    intAbsTol/intMaxIter as keyword arguments, applying the
    corresponding setter."""
    controls = slug.SimControls(
        CLUSTER_DECK, "cluster", minStochMass=1e6,
        intRelTol=1e-4, intAbsTol=1e-8, intMaxIter=100)

    assert controls.minStochMass == pytest.approx(1e6)
    assert controls.intRelTol == pytest.approx(1e-4)
    assert controls.intAbsTol == pytest.approx(1e-8)
    assert controls.intMaxIter == 100


def test_simcontrols_constructor_kwargs_with_bundled_default_deck():
    """Property-named keyword arguments should also work together with
    the bundled default deck (path omitted), i.e. slug.SimControls(imf=...)
    with no other arguments. Subject to the same environment caveat as
    test_simcontrols_default_construction_finds_bundled_deck (see
    PY_DEFAULTS_PATH's own comment): only checks that any failure is
    not from the deck-loading step itself."""
    try:
        controls = slug.SimControls(imf="30.0")
    except RuntimeError as e:
        assert "PyDefaults.toml" not in str(e)
        return
    assert controls.imf.getMin() == pytest.approx(30.0)


# ---------------------------------------------------------------------
# Cluster
# ---------------------------------------------------------------------


def test_cluster_construction(sim_controls):
    """A freshly constructed Cluster should report the uid, target
    mass, and formation time it was given; birth mass should be
    within 5% of the target (stochastic IMF sampling, same tolerance
    used by the C++ testCluster.cpp); feh should match the deck's
    fixed stars.FeH; it should not be disrupted, and should have no
    spectrum yet (advance() has not been called)."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 1, 0.0, sim_controls)

    assert cluster.uid() == 1
    assert cluster.targetMass() == pytest.approx(CLUSTER_TARGET_MASS)
    assert cluster.birthMass() == pytest.approx(CLUSTER_TARGET_MASS, rel=0.05)
    assert cluster.formTime() == pytest.approx(0.0)
    assert cluster.feH() == pytest.approx(0.0)
    assert not cluster.isDisrupted()
    assert len(cluster.starMasses()) > 0
    assert len(cluster.deadStarMasses()) == 0
    assert len(cluster.spec()) == 0


def test_cluster_mass_only_defaults(sim_controls):
    """Supplying only mass (by position) and controls (by keyword)
    should leave uid and time at their documented defaults (0 and
    0.0), confirming mass is now the first positional parameter and
    that uid/time/controls are all independently optional."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, controls=sim_controls)

    assert cluster.uid() == 0
    assert cluster.targetMass() == pytest.approx(CLUSTER_TARGET_MASS)
    assert cluster.formTime() == pytest.approx(0.0)
    assert cluster.feH() == pytest.approx(0.0)  # from CLUSTER_DECK's stars.FeH


def test_cluster_fully_default_construction():
    """Cluster(mass) -- with uid, time, and controls all omitted --
    should construct a Cluster with uid() == 0, formTime() == 0.0, and
    the given mass, using slug's own shared default SimControls (built
    from PY_DEFAULTS_PATH). Since that deck references real MIST/
    spectral-library data this environment does not guarantee is
    fetched (see PY_DEFAULTS_PATH's own comment), this only checks
    that any failure is not from the deck-loading step itself, not
    that construction fully succeeds everywhere this suite runs."""
    try:
        cluster = slug.Cluster(750.0)
    except RuntimeError as e:
        assert "PyDefaults.toml" not in str(e)
        return

    assert cluster.uid() == 0
    assert cluster.targetMass() == pytest.approx(750.0)
    assert cluster.formTime() == pytest.approx(0.0)


def test_cluster_advance_populates_spec(sim_controls):
    """advance() should populate spec() (empty beforehand, since
    spectra.model = "blackbody" is set in CLUSTER_DECK) and can move
    stars from starMasses() to deadStarMasses() as the population
    ages."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 2, 0.0, sim_controls)
    assert len(cluster.spec()) == 0

    cluster.advance(5.0)

    assert len(cluster.spec()) > 0
    assert len(cluster.starMasses()) + len(cluster.deadStarMasses()) > 0


def test_cluster_spec_matches_wl_length(sim_controls):
    """Cluster.spec() should be evaluated on the same wavelength grid
    as SimControls.wl()/wlObs()."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 7, 0.0, sim_controls)
    cluster.advance(5.0)

    assert len(cluster.spec()) == len(sim_controls.wl())
    assert len(cluster.spec()) == len(sim_controls.wlObs())


def test_cluster_advance_backwards_raises(sim_controls):
    """advance() to a time before the cluster's current time should
    raise, not silently misbehave."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 3, 0.0, sim_controls)
    cluster.advance(5.0)
    with pytest.raises(RuntimeError):
        cluster.advance(1.0)


def test_cluster_star_death_times(sim_controls):
    """starDeathTimes() has one entry per starMasses() entry, each
    equal to formTime() plus this cluster's own tracks' starLifetime()
    at that mass and [Fe/H] -- or +/-inf for a mass outside the
    tracks' own tabulated mass grid, mirroring
    tests/core/testCluster.cpp's own testClusterStarDeathTimes(). The
    whole list is sorted non-increasing (largest death time first),
    and deadStarDeathTimes() starts out empty."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 20, 0.0, sim_controls)
    masses = cluster.starMasses()
    death_times = cluster.starDeathTimes()

    assert len(death_times) == len(masses)
    assert len(cluster.deadStarDeathTimes()) == 0

    tracks = sim_controls.tracks
    prev = math.inf
    for m, t in zip(masses, death_times):
        if m < tracks.mMin():
            expected = math.inf
        elif m > tracks.mMax():
            expected = -math.inf
        else:
            expected = cluster.formTime() + tracks.starLifetime(m, cluster.feH())
        assert t == expected
        assert t <= prev
        prev = t


def test_cluster_dead_star_death_times(sim_controls):
    """After advance(), deadStarDeathTimes() matches deadStarMasses()
    one-for-one, every entry is before the time advanced to, and every
    remaining starDeathTimes() entry is at or after it -- mirroring
    tests/core/testCluster.cpp's own testClusterDeadStarDeathTimes().
    Uses a mass 100x CLUSTER_TARGET_MASS (rather than that constant
    itself) to make at least one death at age_yr overwhelmingly likely
    regardless of live rng state -- unlike the C++ suite, nothing here
    seeds the rng for reproducibility (no such binding exists), so this
    test cannot rely on a fixed draw the way testClusterDeadStarDeathTimes()
    does."""
    age_yr = 5e6
    cluster = slug.Cluster(100.0 * CLUSTER_TARGET_MASS, 21, 0.0, sim_controls)
    cluster.advance(age_yr)

    dead = cluster.deadStarMasses()
    t_died = cluster.deadStarDeathTimes()
    assert len(dead) > 0
    assert len(t_died) == len(dead)

    tracks = sim_controls.tracks
    for m, t in zip(dead, t_died):
        assert t < age_yr
        assert t == cluster.formTime() + tracks.starLifetime(m, cluster.feH())

    for t in cluster.starDeathTimes():
        assert t >= age_yr


def test_cluster_tracks_returns_tracks2d(sim_controls):
    """tracks() should return a usable Tracks2D spanning the
    MIST_test mass grid."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 4, 0.0, sim_controls)
    cluster_tracks = cluster.tracks()

    assert cluster_tracks.mMin() == pytest.approx(0.1)
    assert cluster_tracks.mMax() == pytest.approx(300.0)


def test_cluster_tracks_reference_survives_cluster_deletion(sim_controls):
    """tracks() returns a reference tied to the owning Cluster's
    lifetime (py::return_value_policy::reference_internal); dropping
    every other reference to the Cluster should not invalidate a
    still-live Tracks2D object obtained from it."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 5, 0.0, sim_controls)
    cluster_tracks = cluster.tracks()
    del cluster
    gc.collect()

    assert cluster_tracks.mMin() == pytest.approx(0.1)


def test_cluster_keeps_controls_alive():
    """Cluster stores only a live reference to the SimControls it was
    constructed with, so the binding must keep_alive its controls
    argument; dropping every other reference to the SimControls object
    used to construct a Cluster should not leave that Cluster with a
    dangling reference."""
    controls = slug.SimControls(CLUSTER_DECK)
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 6, 0.0, controls)
    del controls
    gc.collect()

    # advance() reads controls_ internally; this would be a
    # use-after-free (and likely crash) if keep_alive were missing
    cluster.advance(5.0)
    assert len(cluster.spec()) > 0


# ---------------------------------------------------------------------
# Galaxy
# ---------------------------------------------------------------------


def test_galaxy_construction(galaxy_controls):
    """A freshly constructed Galaxy should report curTime() == 0,
    empty clusters()/disruptedClusters()/spec()/specExtinct()/phot()/
    photExtinct(), and lbol()/targetMass()/actualMass() == 0 -- before
    advance() has ever run."""
    galaxy = slug.Galaxy(galaxy_controls)

    assert galaxy.curTime() == pytest.approx(0.0)
    assert galaxy.clusters() == []
    assert galaxy.disruptedClusters() == []
    assert galaxy.spec() == []
    assert galaxy.specExtinct() == []
    assert galaxy.phot() == []
    assert galaxy.photExtinct() == []
    assert galaxy.lbol() == pytest.approx(0.0)
    assert galaxy.targetMass() == pytest.approx(0.0)
    assert galaxy.actualMass() == pytest.approx(0.0)


def test_galaxy_fully_default_construction():
    """Galaxy() -- with controls omitted -- should construct a Galaxy
    using slug's own shared default SimControls (built from
    PY_DEFAULTS_PATH); see test_cluster_fully_default_construction's
    own comment on why this only checks that any failure is not from
    the deck-loading step itself, not that construction fully succeeds
    everywhere this suite runs."""
    try:
        galaxy = slug.Galaxy()
    except RuntimeError as e:
        assert "PyDefaults.toml" not in str(e)
        return

    assert galaxy.curTime() == pytest.approx(0.0)


def test_galaxy_advance_forms_clusters(galaxy_controls):
    """advance() to a time far beyond GALAXY_DECK's own tiny 10 yr
    output range should form clusters (galaxy.sfr = 1.0 Msun/yr,
    clusters.CMF = 1e3 -- a delta function -- so a large enough target
    mass reliably forms several whole clusters), each with a
    targetMass() equal to GALAXY_CLUSTER_MASS and a formTime() within
    [0, t]; clusters.CLF = 1e300 means none of them disrupt."""
    galaxy = slug.Galaxy(galaxy_controls)
    galaxy.advance(5000.0)

    clusters = galaxy.clusters()
    assert len(clusters) > 0
    for cluster in clusters:
        assert cluster.targetMass() == pytest.approx(GALAXY_CLUSTER_MASS)
        assert 0.0 <= cluster.formTime() <= 5000.0
    assert galaxy.disruptedClusters() == []
    assert galaxy.actualMass() == pytest.approx(len(clusters) * GALAXY_CLUSTER_MASS)


def test_galaxy_advance_populates_spec(galaxy_controls):
    """advance() should populate spec() (empty beforehand, since
    spectra.model = "blackbody" is set in GALAXY_DECK) once at least
    one cluster has formed, matching galaxy_controls's own wavelength
    grid length."""
    galaxy = slug.Galaxy(galaxy_controls)
    assert len(galaxy.spec()) == 0

    galaxy.advance(5000.0)

    assert len(galaxy.clusters()) > 0
    assert len(galaxy.spec()) == len(galaxy_controls.wl())
    assert sum(galaxy.spec()) > 0.0


def test_galaxy_advance_backwards_raises(galaxy_controls):
    """advance() to a time before the galaxy's current time should
    raise, not silently misbehave."""
    galaxy = slug.Galaxy(galaxy_controls)
    galaxy.advance(5.0)
    with pytest.raises(RuntimeError):
        galaxy.advance(1.0)


def test_galaxy_keeps_controls_alive():
    """Galaxy stores only a live reference to the SimControls it was
    constructed with, so the binding must keep_alive its controls
    argument; dropping every other reference to the SimControls object
    used to construct a Galaxy should not leave that Galaxy with a
    dangling reference."""
    controls = slug.SimControls(GALAXY_DECK)
    galaxy = slug.Galaxy(controls)
    del controls
    gc.collect()

    # advance() reads controls_ internally (sfr()/cmf()); this would be
    # a use-after-free (and likely crash) if keep_alive were missing
    galaxy.advance(5000.0)
    assert len(galaxy.clusters()) > 0


def test_galaxy_cluster_reference_survives_galaxy_deletion(galaxy_controls):
    """clusters() returns Cluster objects tied to the owning Galaxy's
    lifetime (py::return_value_policy::reference_internal); dropping
    every other reference to the Galaxy should not invalidate a
    still-live Cluster obtained from it."""
    galaxy = slug.Galaxy(galaxy_controls)
    galaxy.advance(5000.0)
    cluster = galaxy.clusters()[0]
    del galaxy
    gc.collect()

    assert cluster.targetMass() == pytest.approx(GALAXY_CLUSTER_MASS)


def test_galaxy_phot_empty_without_filters(galaxy_controls):
    """GALAXY_DECK has no [phot] section, so phot() should stay empty
    even after advance() forms clusters."""
    galaxy = slug.Galaxy(galaxy_controls)
    galaxy.advance(5000.0)
    assert len(galaxy.clusters()) > 0
    assert len(galaxy.phot()) == 0


def test_galaxy_advance_populates_phot_and_extinct(galaxy_dynamics_controls):
    """advance() should populate phot()/photExtinct() with one value
    per filter in GALAXY_DYNAMICS_DECK's phot.filters (not counting
    "Lbol", which is tracked separately via lbol() -- see
    Galaxy.phot()'s own docstring), each extincted value no brighter
    than its unextincted counterpart, once at least one cluster has
    formed -- except ideal_phot_700_1500, whose passband runs past the
    912 Angstrom blue edge of the deck's Calzetti_starburst curve, and
    so is NaN (see FilterCollection.phot()'s wl_full argument)."""
    galaxy = slug.Galaxy(galaxy_dynamics_controls)
    assert len(galaxy.phot()) == 0

    galaxy.advance(GALAXY_DYNAMICS_TIME)

    assert len(galaxy.clusters()) > 0
    n_filters = len(galaxy_dynamics_controls.filters.filterNames())
    assert len(galaxy.phot()) == n_filters
    assert all(value > 0.0 for value in galaxy.phot())
    assert len(galaxy.photExtinct()) == n_filters
    for name, extinct_value, value in zip(
            galaxy_dynamics_controls.filters.filterNames(),
            galaxy.photExtinct(), galaxy.phot()):
        if name == "ideal_phot_700_1500":
            assert math.isnan(extinct_value)
        else:
            assert extinct_value <= value


def test_galaxy_advance_populates_lbol(galaxy_dynamics_controls):
    """advance() should populate lbol() with a finite, positive value,
    equal to the sum of lbol() over every currently-alive and disrupted
    cluster, once at least one cluster has formed."""
    galaxy = slug.Galaxy(galaxy_dynamics_controls)
    assert galaxy.lbol() == pytest.approx(0.0)

    galaxy.advance(GALAXY_DYNAMICS_TIME)

    assert len(galaxy.clusters()) > 0
    assert np.isfinite(galaxy.lbol())
    assert galaxy.lbol() > 0.0
    expected_lbol = sum(c.lbol() for c in galaxy.clusters()) + sum(
        c.lbol() for c in galaxy.disruptedClusters())
    assert galaxy.lbol() == pytest.approx(expected_lbol)


# ---------------------------------------------------------------------
# FilterIdeal
# ---------------------------------------------------------------------


def test_filterideal_energy_filter():
    """An ideal_energy_X_Y filter should report the parsed range and
    photCount() == False, and phot() of a constant spectrum should
    return that same constant (see _make_const_spec's own docstring)."""
    filt = slug.FilterIdeal("ideal_energy_700_1500")
    assert filt.name() == "ideal_energy_700_1500"
    assert not filt.photCount()
    assert filt.wlMin() == pytest.approx(700.0)
    assert filt.wlMax() == pytest.approx(1500.0)
    assert filt.wlPivot() == pytest.approx(1100.0)

    wl, spec = _make_const_spec(500.0, 2000.0, 2000, 3.5)
    assert filt.phot(wl, spec) == pytest.approx(3.5, rel=1e-6)


def test_filterideal_phot_filter():
    """An ideal_phot_X_Y filter should report photCount() == True and a
    positive photon-count rate for a positive spectrum."""
    filt = slug.FilterIdeal("ideal_phot_700_1500")
    assert filt.photCount()
    wl, spec = _make_const_spec(500.0, 2000.0, 2000, 3.5)
    assert filt.phot(wl, spec) > 0.0


def test_filterideal_ionization_threshold():
    """A Q(<elem><ion>) filter should have wlMin() == 0.0 (no lower
    bound -- ionizing photons have no minimum energy) and a finite,
    positive wlMax() set from the ionization threshold (ionizing
    photons have wavelength BELOW the threshold, not above it), with
    photCount() == True."""
    filt = slug.FilterIdeal("Q(HI)")
    assert filt.photCount()
    assert filt.wlMin() == 0.0
    assert filt.wlMax() > 0.0
    assert not np.isinf(filt.wlMax())
    assert filt.wlPivot() == pytest.approx(filt.wlMax())


def test_filterideal_invalid_name_raises():
    """A name matching neither recognized convention should raise, not
    crash."""
    with pytest.raises(RuntimeError):
        slug.FilterIdeal("not_a_valid_name")


# ---------------------------------------------------------------------
# FilterTabulated
# ---------------------------------------------------------------------


def test_filtertabulated_registry_constructor():
    """The registry constructor should resolve SLUGTEST.CAM1.G500 from
    FILTER_REGISTRY, reporting the full facility.instrument.filter name,
    photCount() == False, and a finite, positive wlPivot()/norm()."""
    filt = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    assert filt.name() == "SLUGTEST.CAM1.G500"
    assert not filt.photCount()
    assert filt.wlPivot() == pytest.approx(5000.0)
    assert filt.norm() > 0.0


def test_filtertabulated_direct_constructor():
    """The direct (name, wl, response, wl_pivot) constructor should
    round-trip its wl/response arrays through wl()/responseData(), and
    report the supplied wlPivot()."""
    wl = [1000.0, 2000.0, 3000.0]
    response = [0.0, 1.0, 0.0]
    filt = slug.FilterTabulated("my_filter", wl, response, 2000.0)

    assert filt.name() == "my_filter"
    assert not filt.photCount()
    assert filt.wlPivot() == pytest.approx(2000.0)
    assert list(filt.wl()) == pytest.approx(wl)
    assert list(filt.responseData()) == pytest.approx(response)


def test_filtertabulated_response_interpolator():
    """response() should return an Interpolator1DScalar spanning
    ln(wl()) that evaluates to responseData()'s peak value at the
    corresponding ln(wavelength)."""
    wl = [1000.0, 2000.0, 3000.0]
    response = [0.0, 1.0, 0.0]
    filt = slug.FilterTabulated("my_filter", wl, response, 2000.0)

    interp = filt.response()
    assert interp.xMin() == pytest.approx(np.log(1000.0))
    assert interp.xMax() == pytest.approx(np.log(3000.0))
    assert interp(np.log(2000.0)) == pytest.approx(1.0)


def test_filtertabulated_response_interpolator_vectorized():
    """Interpolator1DScalar's __call__ should broadcast elementwise
    over a numpy array of x values, matching scalar evaluation at each
    point."""
    wl = [1000.0, 2000.0, 3000.0]
    response = [0.0, 1.0, 0.0]
    filt = slug.FilterTabulated("my_filter", wl, response, 2000.0)
    interp = filt.response()

    xs = np.log(np.array([1000.0, 1500.0, 2000.0, 3000.0]))
    values = interp(xs)
    assert values.shape == xs.shape
    for i, x in enumerate(xs):
        assert values[i] == pytest.approx(interp(float(x)))


def test_filtertabulated_response_interpolator_vectorized_out_of_range_raises():
    """The vectorized __call__ should still raise if any requested x is
    outside [xMin(), xMax()], not silently return junk for that element."""
    wl = [1000.0, 2000.0, 3000.0]
    response = [0.0, 1.0, 0.0]
    filt = slug.FilterTabulated("my_filter", wl, response, 2000.0)
    interp = filt.response()

    xs = np.array([np.log(1500.0), interp.xMax() + 1.0])
    with pytest.raises(RuntimeError):
        interp(xs)


def test_filtertabulated_phot_matches_const_spectrum():
    """phot() of a constant spectrum should return that same constant,
    same closed-form argument as test_filterideal_energy_filter."""
    filt = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    wl, spec = _make_const_spec(2000.0, 8000.0, 5000, 3.5)
    assert filt.phot(wl, spec) == pytest.approx(3.5, rel=1e-6)


def test_filtertabulated_unknown_facility_raises():
    """An unrecognized facility should raise, not crash."""
    with pytest.raises(RuntimeError):
        slug.FilterTabulated("BOGUS", "CAM1", "G500", FILTER_REGISTRY)


# ---------------------------------------------------------------------
# FilterCollection
# ---------------------------------------------------------------------


def test_filtercollection_mixed_construction():
    """A FilterCollection built from one tabulated and three idealized
    filter names should report filterNames()/filterUnits() in the
    supplied order, and phot() should agree with the same filters'
    own phot(), matching testFilterCollectionMixedConstruction in
    tests/phot/testFilterCollection.hpp."""
    names = ["SLUGTEST.CAM1.G500", "ideal_energy_700_1500", "ideal_phot_700_1500", "Q(HI)"]
    fc = slug.FilterCollection(names, slug.PhotSystem.Flambda, FILTER_REGISTRY)

    assert fc.filterNames() == names
    assert fc.filterUnits() == [
        "erg/(s Angstrom)", "erg/(s Angstrom)", "photon/s", "photon/s"]

    wl, spec = _make_const_spec(500.0, 9000.0, 5000, 3.5)

    ref_tab = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    ref_energy = slug.FilterIdeal("ideal_energy_700_1500")
    ref_phot = slug.FilterIdeal("ideal_phot_700_1500")
    ref_qhi = slug.FilterIdeal("Q(HI)")
    expected = [
        ref_tab.phot(wl, spec), ref_energy.phot(wl, spec),
        ref_phot.phot(wl, spec), ref_qhi.phot(wl, spec)]

    assert list(fc.phot(wl, spec)) == pytest.approx(expected, rel=1e-9)


def test_filtercollection_phot_system_conversion():
    """filterUnits() should report the requested photSystem's unit for
    every energy-flux filter, leaving photon-count filters
    unconverted."""
    names = ["SLUGTEST.CAM1.G500", "ideal_phot_700_1500"]
    fc = slug.FilterCollection(names, slug.PhotSystem.AB, FILTER_REGISTRY)
    assert fc.filterUnits() == ["mag(AB)", "photon/s"]


def test_filtercollection_instrument_omitted():
    """FILTER_REGISTRY's SLUGTEST facility has exactly one instrument
    (CAM1), so the instrument-omitted "SLUGTEST.G500" name should
    resolve to the same filter as "SLUGTEST.CAM1.G500"."""
    fc = slug.FilterCollection(["SLUGTEST.G500"], slug.PhotSystem.Flambda, FILTER_REGISTRY)
    assert fc.filterNames() == ["SLUGTEST.CAM1.G500"]


def test_filtercollection_invalid_name_raises():
    """An unparseable filter name should raise, not crash."""
    with pytest.raises(RuntimeError):
        slug.FilterCollection(["not_a_valid_name"], slug.PhotSystem.Flambda, FILTER_REGISTRY)


def test_filtercollection_getfilter_by_index_downcasts():
    """getFilter(i) should hand back each filter as its actual
    concrete type (FilterTabulated or FilterIdeal), not a bare Filter
    -- pybind11's automatic polymorphic downcasting, since FilterIdeal
    and FilterTabulated are both registered as Filter subclasses."""
    names = ["SLUGTEST.CAM1.G500", "ideal_phot_700_1500", "Q(HI)"]
    fc = slug.FilterCollection(names, slug.PhotSystem.Flambda, FILTER_REGISTRY)

    tab = fc.getFilter(0)
    assert isinstance(tab, slug.FilterTabulated)
    assert isinstance(tab, slug.Filter)
    assert tab.name() == "SLUGTEST.CAM1.G500"
    assert tab.norm() > 0.0  # FilterTabulated-only method

    ideal = fc.getFilter(1)
    assert isinstance(ideal, slug.FilterIdeal)
    assert ideal.name() == "ideal_phot_700_1500"
    assert ideal.wlMin() == pytest.approx(700.0)  # FilterIdeal-only method


def test_filtercollection_getfilter_by_name():
    """getFilter(name) should return the filter whose name() exactly
    matches, agreeing with the same filter fetched by index."""
    names = ["SLUGTEST.CAM1.G500", "ideal_phot_700_1500", "Q(HI)"]
    fc = slug.FilterCollection(names, slug.PhotSystem.Flambda, FILTER_REGISTRY)

    by_name = fc.getFilter("Q(HI)")
    by_index = fc.getFilter(2)
    assert type(by_name) is type(by_index)
    assert by_name.name() == by_index.name() == "Q(HI)"


def test_filtercollection_getfilter_bad_index_raises_indexerror():
    """An out-of-range index should raise IndexError specifically, not
    just any RuntimeError."""
    fc = slug.FilterCollection(["Q(HI)"], slug.PhotSystem.Flambda, FILTER_REGISTRY)
    with pytest.raises(IndexError):
        fc.getFilter(1)


def test_filtercollection_getfilter_bad_name_raises_runtimeerror():
    """A name with no matching filter should raise RuntimeError, not
    IndexError."""
    fc = slug.FilterCollection(["Q(HI)"], slug.PhotSystem.Flambda, FILTER_REGISTRY)
    with pytest.raises(RuntimeError):
        fc.getFilter("not_in_this_collection")


def test_filtercollection_filters_matches_names_and_order():
    """filters() should return one filter per filterNames() entry, in
    the same order, each downcast to its concrete type, agreeing with
    the same filters fetched one at a time via getFilter()."""
    names = ["SLUGTEST.CAM1.G500", "ideal_energy_700_1500", "ideal_phot_700_1500", "Q(HI)"]
    fc = slug.FilterCollection(names, slug.PhotSystem.Flambda, FILTER_REGISTRY)

    filts = fc.filters()
    assert [f.name() for f in filts] == names
    assert [type(f).__name__ for f in filts] == [
        "FilterTabulated", "FilterIdeal", "FilterIdeal", "FilterIdeal"]
    for i, filt in enumerate(filts):
        assert type(filt) is type(fc.getFilter(i))
        assert filt.name() == fc.getFilter(i).name()


def test_filtercollection_filter_outlives_collection():
    """A filter obtained from getFilter()/filters() must stay usable
    even after every other reference to its owning FilterCollection is
    dropped -- FilterCollection owns the underlying Filter objects, so
    the binding must keep the collection alive as long as any filter
    obtained from it survives (mirrors
    test_cluster_tracks_reference_survives_cluster_deletion)."""
    fc = slug.FilterCollection(["Q(HI)"], slug.PhotSystem.Flambda, FILTER_REGISTRY)
    filt = fc.getFilter(0)
    filts = fc.filters()
    del fc
    gc.collect()

    assert filt.name() == "Q(HI)"
    assert filts[0].name() == "Q(HI)"


def test_filtercollection_addfilter_by_name_matches_constructor():
    """Building a FilterCollection incrementally via addFilter(name)
    should be equivalent to passing the same names to the constructor
    up front: same filterNames() and same phot() values."""
    names = ["SLUGTEST.CAM1.G500", "ideal_phot_700_1500", "Q(HI)"]

    fc_ctor = slug.FilterCollection(names, slug.PhotSystem.Flambda, FILTER_REGISTRY)

    fc_incremental = slug.FilterCollection([], slug.PhotSystem.Flambda)
    for name in names:
        fc_incremental.addFilter(name, FILTER_REGISTRY)

    assert fc_incremental.filterNames() == fc_ctor.filterNames() == names

    wl, spec = _make_const_spec(500.0, 9000.0, 5000, 3.5)
    assert list(fc_incremental.phot(wl, spec)) == pytest.approx(
        list(fc_ctor.phot(wl, spec)), rel=1e-9)


def test_filtercollection_addfilter_by_name_invalid_raises():
    """addFilter(name) should raise, not crash, for an unparseable name."""
    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)
    with pytest.raises(RuntimeError):
        fc.addFilter("not_a_valid_name")


def test_filtercollection_addfilter_direct():
    """addFilter(filter) should accept a directly-constructed
    FilterIdeal or FilterTabulated and append it, preserving each
    filter's own concrete type and values."""
    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)

    ideal = slug.FilterIdeal("Q(HeI)")
    fc.addFilter(ideal)

    tab = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    fc.addFilter(tab)

    assert fc.filterNames() == ["Q(HeI)", "SLUGTEST.CAM1.G500"]
    assert isinstance(fc.getFilter(0), slug.FilterIdeal)
    assert isinstance(fc.getFilter(1), slug.FilterTabulated)
    assert fc.getFilter(1).norm() > 0.0


def test_filtercollection_addfilter_direct_transfers_ownership():
    """addFilter(filter) transfers filter's underlying C++ object into
    the FilterCollection; the Python wrapper that was passed in should
    no longer be usable afterwards, rather than silently aliasing an
    object now owned (and possibly later destroyed alongside) the
    collection."""
    fc = slug.FilterCollection([], slug.PhotSystem.Flambda)
    ideal = slug.FilterIdeal("Q(HeI)")
    fc.addFilter(ideal)

    with pytest.raises(ValueError):
        ideal.name()

    # the collection's own copy is unaffected
    assert fc.getFilter(0).name() == "Q(HeI)"


def test_cluster_phot_empty_without_filters(sim_controls):
    """CLUSTER_DECK has no [phot] section, so phot() should stay empty
    even after advance()."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 8, 0.0, sim_controls)
    cluster.advance(5.0)
    assert len(cluster.phot()) == 0


def test_cluster_advance_populates_phot(phot_controls):
    """phot() should be empty before advance() and, afterwards, should
    hold one positive value per non-"Lbol" filter in PHOT_DECK's
    phot.filters."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 9, 0.0, phot_controls)
    assert len(cluster.phot()) == 0

    cluster.advance(5.0)

    assert len(cluster.phot()) == PHOT_DECK_NFILTERS
    assert all(value > 0.0 for value in cluster.phot())


def test_cluster_lbol_zero_before_advance(lbol_controls):
    """lbol() should be 0 for a freshly constructed Cluster, before
    advance() has ever run."""
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 10, 0.0, lbol_controls)
    assert cluster.lbol() == pytest.approx(0.0)


def test_cluster_advance_populates_lbol(lbol_controls):
    """advance() should populate lbol() with a finite, positive value
    when computeLbol is True -- LBOL_DECK sets stars.min_stoch_mass,
    so this exercises both the stochastic and continuously-sampled
    code paths in Cluster's bolometric-luminosity computation."""
    assert lbol_controls.computeLbol
    cluster = slug.Cluster(CLUSTER_TARGET_MASS, 11, 0.0, lbol_controls)

    cluster.advance(5.0)

    assert np.isfinite(cluster.lbol())
    assert cluster.lbol() > 0.0


# ---------------------------------------------------------------------
# PhotConvert
# ---------------------------------------------------------------------

# 4 pi (10 pc)^2, in cm^2 -- matches phot::fourPiTenPcSq (PhotCommons.hpp),
# computed independently here (from GSL's own CGSM parsec value, the
# same one utils::pc is built from) rather than imported from slug, so
# these tests cross-check that constant rather than assuming it.
_FOUR_PI_TEN_PC_SQ = 4.0 * math.pi * (10.0 * 3.08567758135e18) ** 2


@pytest.mark.parametrize("system", ["Flambda", "Fnu", "ST", "AB", "Vega"])
def test_photconvert_identity(system):
    """Converting a system to itself should return flux_in unchanged,
    even for Vega (where no filter is needed, since the identity case
    is handled before fluxVega() would ever be read)."""
    assert slug.PhotConvert(system, system, 5.0, 1000.0) == pytest.approx(5.0)


def test_photconvert_flambda_fnu_roundtrip():
    """Flambda -> Fnu -> Flambda should round-trip to the original value."""
    flambda_in = 1e-15
    wl = 5000.0
    fnu = slug.PhotConvert("Flambda", "Fnu", flambda_in, wl)
    back = slug.PhotConvert("Fnu", "Flambda", fnu, wl)
    assert back == pytest.approx(flambda_in, rel=1e-9)


@pytest.mark.parametrize("phot_to", ["ST", "AB"])
def test_photconvert_flambda_magnitude_roundtrip(phot_to):
    """Flambda -> {ST, AB} -> Flambda should round-trip, exercising the
    magnitude-system conversions that don't need a filter."""
    flambda_in = 1e-15
    wl = 5000.0
    mag = slug.PhotConvert("Flambda", phot_to, flambda_in, wl)
    back = slug.PhotConvert(phot_to, "Flambda", mag, wl)
    assert back == pytest.approx(flambda_in, rel=1e-9)


def test_photconvert_unknown_system_raises():
    """An unrecognized phot_from/phot_to should raise, not crash."""
    with pytest.raises(RuntimeError):
        slug.PhotConvert("bogus", "AB", 1.0, 1000.0)
    with pytest.raises(RuntimeError):
        slug.PhotConvert("AB", "bogus", 1.0, 1000.0)


def test_photconvert_vega_without_filter_raises():
    """Converting to or from Vega without a filter should raise."""
    with pytest.raises(RuntimeError):
        slug.PhotConvert("Flambda", "Vega", 1e-15, 5000.0)
    with pytest.raises(RuntimeError):
        slug.PhotConvert("Vega", "Flambda", 10.0, 5000.0)


def test_photconvert_vega_matches_filter_fluxvega():
    """Flambda -> Vega should match
    -2.5*log10((flux_in / (4*pi*(10 pc)^2)) / filter.fluxVega()) -- the
    definition of a Vega magnitude, applied to the flux flux_in (a
    specific luminosity) would produce at the standard distance of
    10 pc -- and round-trip back to flux_in. This also exercises
    fluxVega()'s lazy computation being triggered as a side effect of
    the conversion."""
    filt = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    flambda_in = 1e-15
    wl = filt.wlPivot()

    vegamag = slug.PhotConvert("Flambda", "Vega", flambda_in, wl, filt)

    assert filt.fluxVega() > 0.0
    expected_flux = flambda_in / _FOUR_PI_TEN_PC_SQ
    assert vegamag == pytest.approx(-2.5 * np.log10(expected_flux / filt.fluxVega()))

    back = slug.PhotConvert("Vega", "Flambda", vegamag, wl, filt)
    assert back == pytest.approx(flambda_in, rel=1e-9)


def test_photconvert_vega_photcount_filter_gives_negative_infinity():
    """A photCount() filter's fluxVega() is always 0 (see
    Filter.fluxVega()); PhotConvert should still accept it (it just
    forwards fluxVega() through, without raising), giving
    -2.5*log10(flux_in / 0) == -inf -- a well-defined, if degenerate,
    IEEE double rather than a crash or NaN."""
    filt = slug.FilterIdeal("Q(HI)")
    assert filt.photCount()

    result = slug.PhotConvert("Flambda", "Vega", 1e-15, filt.wlPivot(), filt)
    assert result == float("-inf")


def test_photconvert_vectorized():
    """PhotConvert should broadcast elementwise over numpy arrays of
    flux_in and wl, matching scalar evaluation at each point -- e.g.
    converting a whole spectrum from one photometric system to another
    in a single call."""
    flambda_in = np.array([1e-15, 2e-15, 3e-15])
    wl = np.array([4000.0, 5000.0, 6000.0])
    fnu = slug.PhotConvert("Flambda", "Fnu", flambda_in, wl)
    assert fnu.shape == flambda_in.shape
    for i in range(len(flambda_in)):
        assert fnu[i] == pytest.approx(
            slug.PhotConvert("Flambda", "Fnu", float(flambda_in[i]), float(wl[i])))


def test_photconvert_vectorized_with_filter():
    """The vectorized form should also work with a fixed filter
    argument (needed for Vega conversions), broadcasting an array
    flux_in against a scalar wl."""
    filt = slug.FilterTabulated("SLUGTEST", "CAM1", "G500", FILTER_REGISTRY)
    flambda_in = np.array([1e-15, 2e-15, 3e-15])

    vegamag = slug.PhotConvert("Flambda", "Vega", flambda_in, filt.wlPivot(), filt)
    assert vegamag.shape == flambda_in.shape
    for i in range(len(flambda_in)):
        expected_flux = flambda_in[i] / _FOUR_PI_TEN_PC_SQ
        assert vegamag[i] == pytest.approx(
            -2.5 * np.log10(expected_flux / filt.fluxVega()))


# ---------------------------------------------------------------------
# PDF
# ---------------------------------------------------------------------


def test_parse_pdf_descriptor():
    """parsePDFDescriptor() should build a valid, normalized PDF whose
    range matches CHABRIER_IMF_DESCRIPTOR's own breakpoints (0.08, 1,
    120), with one weight per segment (lognormal + powerlaw)."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)

    assert pdf.valid()
    assert pdf.getMin() == pytest.approx(0.08)
    assert pdf.getMax() == pytest.approx(120.0)
    assert pdf.normalized()
    assert len(pdf.getWeights()) == 2
    assert pdf.integral() == pytest.approx(1.0)


def test_pdf_to_toml_round_trip():
    """toToml() should produce an advanced-format descriptor that
    parsePDFTomlString() turns back into an identical PDF: same text
    when re-serialized, same weights, limits, normalization, and
    sampling method."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    text = pdf.toToml()
    descriptor = tomllib.loads(text)
    assert descriptor["format"] == "advanced"
    assert descriptor["segment1"]["type"] == "lognormal"
    assert descriptor["segment1"]["disp"] == 0.55

    copy = slug.parsePDFTomlString(text)
    assert copy.toToml() == text
    assert copy.getWeights() == pdf.getWeights()
    assert (copy.getMin(), copy.getMax()) == (pdf.getMin(), pdf.getMax())
    assert copy.normalized() == pdf.normalized()
    assert copy.sampling == pdf.sampling
    assert copy.expectationValue() == pdf.expectationValue()


def test_parse_pdf_toml_string_invalid_raises():
    """parsePDFTomlString() should raise, not crash, for text that is
    not valid toml or not a valid PDF descriptor."""
    with pytest.raises(RuntimeError):
        slug.parsePDFTomlString("this is [ not toml")
    with pytest.raises(RuntimeError):
        slug.parsePDFTomlString('format = "advanced"\n')


def test_parse_pdf_descriptor_missing_file_raises():
    """parsePDFDescriptor() should raise, not crash, for a file that
    cannot be found."""
    with pytest.raises(RuntimeError):
        slug.parsePDFDescriptor("not_a_real_pdf_descriptor_file.txt")


def test_pdf_sampling_default():
    """CHABRIER_IMF_DESCRIPTOR specifies no explicit sampling method,
    so the sampling property should read back
    parsePDFDescriptor()'s/the file parser's own default,
    "stop_nearest"."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    assert pdf.sampling == "stop_nearest"


@pytest.mark.parametrize("method", [
    "stop_nearest", "stop_before", "stop_after", "stop_50",
    "number", "poisson", "sorted_sampling"])
def test_pdf_sampling_property_round_trips(method):
    """Setting the sampling property to each recognized method string
    should be reflected back exactly by the getter."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    pdf.sampling = method
    assert pdf.sampling == method


def test_pdf_sampling_property_invalid_raises():
    """Setting the sampling property to an unrecognized string should
    raise, not crash, and should leave the previous value unchanged."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    with pytest.raises(RuntimeError):
        pdf.sampling = "not_a_real_sampling_method"
    assert pdf.sampling == "stop_nearest"


def test_pdf_call_and_expectation_value():
    """__call__ should return a non-negative density everywhere in
    range; expectationValue() (full range) should itself lie within
    [getMin(), getMax()], and narrowing the range via the two-argument
    overload should change the result."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)

    assert pdf(0.5) >= 0.0
    assert pdf(50.0) >= 0.0

    full = pdf.expectationValue()
    assert pdf.getMin() <= full <= pdf.getMax()

    narrow = pdf.expectationValue(0.08, 1.0)
    assert 0.08 <= narrow <= 1.0
    assert narrow != pytest.approx(full)


def test_pdf_call_vectorized():
    """__call__ should broadcast elementwise over a numpy array of x
    values, matching scalar evaluation at each point."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    xs = np.array([0.1, 0.5, 1.0, 50.0])
    values = pdf(xs)
    assert values.shape == xs.shape
    for i, x in enumerate(xs):
        assert values[i] == pytest.approx(pdf(float(x)))


def test_pdf_integral_range():
    """integral(a, b) over the full range should match integral();
    over a sub-range it should be smaller (strictly, since both
    segments have positive weight throughout)."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)

    assert pdf.integral(pdf.getMin(), pdf.getMax()) == pytest.approx(pdf.integral())
    assert pdf.integral(0.08, 1.0) < pdf.integral()


def test_pdf_draw_single_and_multiple():
    """draw() (no args) should return a single float in range;
    draw(n) should return a list of n floats, all in range -- these
    are two distinct C++ overloads bound under the same Python name,
    disambiguated by pybind on arity/argument type."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)

    single = pdf.draw()
    assert pdf.getMin() <= single <= pdf.getMax()

    many = pdf.draw(10)
    assert len(many) == 10
    assert all(pdf.getMin() <= v <= pdf.getMax() for v in many)


def test_pdf_draw_range_override():
    """draw(a=, b=) should restrict sampling to the given sub-range."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    samples = pdf.draw(20, a=1.0, b=10.0)
    assert len(samples) == 20
    assert all(1.0 <= v <= 10.0 for v in samples)


def test_pdf_draw_target():
    """drawTarget() should return a non-empty list of samples whose
    sum is close to the requested target (guaranteed by the default
    "stop_nearest" sampling policy)."""
    pdf = slug.parsePDFDescriptor(CHABRIER_IMF_DESCRIPTOR)
    target = 500.0
    samples = pdf.drawTarget(target)
    assert len(samples) > 0
    assert sum(samples) == pytest.approx(target, rel=0.5)


# ---------------------------------------------------------------------
# OutputManagerH5 / OutputManagerAscii / SimCluster
# ---------------------------------------------------------------------

def test_outputmanagerh5_writes_valid_file(tmp_path, monkeypatch):
    """OutputManagerH5 opens a real HDF5 file (named after
    sim_controls.modelName(), in the current directory since
    CLUSTER_DECK sets neither), writing its header and input_deck
    group to match sim_controls and sim_controls.inputDeckStr."""
    sim_controls = slug.SimControls(CLUSTER_DECK_ABS)
    monkeypatch.chdir(tmp_path)

    output_manager = slug.OutputManagerH5(sim_controls)
    del output_manager
    gc.collect()

    output_path = tmp_path / "slug_sim.h5"
    assert output_path.exists()

    with h5py.File(output_path, "r") as f:
        assert {"slug-hash", "date", "time", "rng_state"} <= set(f.attrs.keys())
        assert "input_deck" in f
        assert "clusters" in f
        assert "cluster_spectra" in f


def test_outputmanagerh5_existing_file_raises(tmp_path, monkeypatch):
    """Constructing a second OutputManagerH5 for the same output file
    raises RuntimeError rather than silently overwriting it."""
    sim_controls = slug.SimControls(CLUSTER_DECK_ABS)
    monkeypatch.chdir(tmp_path)

    slug.OutputManagerH5(sim_controls)
    with pytest.raises(RuntimeError):
        slug.OutputManagerH5(sim_controls)


def test_outputmanagerh5_records_simcontrols_input_deck(tmp_path, monkeypatch):
    """The output file's own input_deck group should record exactly
    sim_controls.inputDeckStr -- the deck that actually built
    sim_controls -- regardless of how sim_controls itself was built
    (here, from literal TOML text rather than a path)."""
    deck_text = pathlib.Path(CLUSTER_DECK_ABS).read_text()
    sim_controls = slug.SimControls(deck_text)
    monkeypatch.chdir(tmp_path)

    slug.OutputManagerH5(sim_controls)

    output_path = tmp_path / "slug_sim.h5"
    assert output_path.exists()
    with h5py.File(output_path, "r") as f:
        written_deck = tomllib.loads(f["input_deck"]["toml"][()].decode())
        assert written_deck == tomllib.loads(sim_controls.inputDeckStr)


def test_outputmanagerh5_is_an_outputmanager(tmp_path, monkeypatch):
    """OutputManagerH5 is recognized as an OutputManager -- the
    relationship SimCluster's own constructor relies on to accept
    either OutputManagerH5 or OutputManagerAscii."""
    sim_controls = slug.SimControls(CLUSTER_DECK_ABS)
    monkeypatch.chdir(tmp_path)

    output_manager = slug.OutputManagerH5(sim_controls)
    assert isinstance(output_manager, slug.OutputManager)


def test_outputmanagerascii_writes_valid_files(tmp_path, monkeypatch):
    """OutputManagerAscii opens the summary/clusters/cluster_spectra
    text files (no cluster_phot, since CLUSTER_DECK requests no
    filters) and writes sim_controls's own header plus the input deck
    into the summary file."""
    sim_controls = slug.SimControls(CLUSTER_DECK_ABS)
    monkeypatch.chdir(tmp_path)

    output_manager = slug.OutputManagerAscii(sim_controls)
    assert isinstance(output_manager, slug.OutputManager)
    del output_manager
    gc.collect()

    assert (tmp_path / "slug_sim_summary.txt").exists()
    assert (tmp_path / "slug_sim_clusters.txt").exists()
    assert (tmp_path / "slug_sim_cluster_spectra.txt").exists()
    assert not (tmp_path / "slug_sim_cluster_phot.txt").exists()

    summary = (tmp_path / "slug_sim_summary.txt").read_text()
    assert "slug-hash" in summary
    assert "input_deck" in summary


def test_simcluster_run_matches_deck(tmp_path, monkeypatch):
    """SimCluster.run() drives a full simulation exactly as the slug
    command-line executable does: one cluster (CLUSTER_DECK's own
    fixed clusters.CMF), advanced through each of its own three output
    times (output.start_time/end_time/ntime), with a spectrum written
    at each."""
    sim_controls = slug.SimControls(CLUSTER_DECK_ABS)
    monkeypatch.chdir(tmp_path)
    output_manager = slug.OutputManagerH5(sim_controls)

    sim = slug.SimCluster(sim_controls, output_manager)
    sim.run()
    del sim
    gc.collect()

    with h5py.File(tmp_path / "slug_sim.h5", "r") as f:
        assert list(f["clusters"]["target_mass"]) == [CLUSTER_TARGET_MASS]
        assert sorted(f["cluster_spectra"]["time"][:]) == [0.0, 5.0, 10.0]
        assert f["cluster_spectra"]["spec"].shape[0] == 3


def test_simgalaxy_run_writes_output(tmp_path, monkeypatch):
    """SimGalaxy.run() drives a full simulation exactly as the slug
    command-line executable does for a galaxy-type deck: one trial,
    advanced through each of GALAXY_PYBIND_DECK's own three output
    times, forming at least one cluster (its target mass at the final,
    5e4 yr output time is 5e4 Msun -- see the deck's own comment) and
    writing each through to the clusters/cluster_spectra groups via
    writeGalaxy()'s/writeGalaxySpec()'s own per-cluster passthrough."""
    sim_controls = slug.SimControls(GALAXY_PYBIND_DECK_ABS)
    monkeypatch.chdir(tmp_path)
    output_manager = slug.OutputManagerH5(sim_controls)

    sim = slug.SimGalaxy(sim_controls, output_manager)
    sim.run()
    del sim
    gc.collect()

    with h5py.File(tmp_path / "slug_sim.h5", "r") as f:
        assert sorted(f["galaxy"]["time"][:]) == [0.0, 25000.0, 50000.0]
        assert f["galaxy"]["target_mass"][-1] == pytest.approx(50000.0)
        n_clusters = len(f["clusters"]["uid"])
        assert n_clusters > 0
        assert f["cluster_spectra"]["spec"].shape[0] == n_clusters


# ---------------------------------------------------------------------
# IsotopeData / isotopeTable / YieldChannelType / YieldChannelDescriptor /
# YieldChannel / Yields / SimControls's own yield-related properties
# ---------------------------------------------------------------------

def test_isotope_table_lookup():
    """isotopeTable(z, a) returns the requested isotope's own data."""
    fe56 = slug.isotopeTable(26, 56)
    assert fe56.Z() == 26
    assert fe56.A() == 56
    assert fe56.label() == "Fe56"
    assert fe56.lifetime() == 0.0
    assert fe56.stable() is True

    h1 = slug.isotopeTable(1, 1)
    assert h1.label() == "H1"


def test_isotope_table_unknown_raises_keyerror():
    """An (Z, A) pair with no matching isotope raises KeyError."""
    with pytest.raises(KeyError):
        slug.isotopeTable(999, 999)


def test_yield_channel_type_enum_members():
    """YieldChannelType has exactly the three currently-known channels."""
    assert set(slug.YieldChannelType.__members__.keys()) == {"ccsn", "massive_star_winds", "agb"}


def test_yield_channel_descriptor_defaults():
    """YieldChannelDescriptor's m_min/m_max default to None."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    assert descriptor.channel == slug.YieldChannelType.ccsn
    assert descriptor.model_name == "sukhbold_test"
    assert descriptor.m_min is None
    assert descriptor.m_max is None


def test_yield_channel_descriptor_keyword_args():
    """YieldChannelDescriptor accepts every field as a keyword argument."""
    descriptor = slug.YieldChannelDescriptor(
        channel=slug.YieldChannelType.massive_star_winds, model_name="sukhbold_test",
        m_min=8.0, m_max=25.0)
    assert descriptor.channel == slug.YieldChannelType.massive_star_winds
    assert descriptor.m_min == 8.0
    assert descriptor.m_max == 25.0


def test_yield_channel_descriptor_fields_are_settable():
    """YieldChannelDescriptor's fields can be reassigned after construction."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    descriptor.model_name = "kobayashi_test"
    descriptor.m_min = 10.0
    assert descriptor.model_name == "kobayashi_test"
    assert descriptor.m_min == 10.0


def test_yield_channel_native_data_available_before_rebuild():
    """massesOrig()/isotopesOrig() are populated as soon as a YieldChannel is constructed."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    assert len(channel.massesOrig()) > 0
    assert {iso.label() for iso in channel.isotopesOrig()} == {"H1", "Fe56", "Ni56"}
    # masses()/isotopes() are still empty -- rebuildYieldGrid() has not been called yet
    assert channel.masses() == []
    assert channel.isotopes() == []


def test_yield_channel_descriptor_reflects_constructor_argument():
    """descriptor() starts out equal to the descriptor passed to the constructor."""
    descriptor = slug.YieldChannelDescriptor(
        slug.YieldChannelType.ccsn, "sukhbold_test", m_min=10.0)
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    got = channel.descriptor()
    assert got.channel == descriptor.channel
    assert got.model_name == descriptor.model_name
    assert got.m_min == descriptor.m_min
    assert got.m_max is None
    # channel() itself still works, now sourced from descriptor()
    assert channel.channel() == slug.YieldChannelType.ccsn


def test_yield_channel_descriptor_tracks_rebuild_yield_grid():
    """descriptor() picks up whichever m_min/m_max was last explicitly
    passed to rebuildYieldGrid(), leaving the other field untouched if
    only one of the two is given."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)

    channel.rebuildYieldGrid()
    assert channel.descriptor().m_min is None
    assert channel.descriptor().m_max is None

    channel.rebuildYieldGrid(m_min=9.5)
    assert channel.descriptor().m_min == 9.5
    assert channel.descriptor().m_max is None

    channel.rebuildYieldGrid(m_max=30.0)
    assert channel.descriptor().m_min == 9.5  # untouched by the m_max-only call above
    assert channel.descriptor().m_max == 30.0

    # descriptor() is a snapshot copy, not a live view
    snapshot = channel.descriptor()
    channel.rebuildYieldGrid(m_min=12.0)
    assert snapshot.m_min == 9.5
    assert channel.descriptor().m_min == 12.0


def test_yield_channel_rebuild_yield_grid_defaults():
    """rebuildYieldGrid() with no arguments uses the channel's own native mass/isotope range."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    channel.rebuildYieldGrid()
    assert channel.masses() == channel.massesOrig()
    assert [iso.label() for iso in channel.isotopes()] == [iso.label() for iso in channel.isotopesOrig()]


def test_yield_channel_has_yield_and_yield():
    """hasYield()/yield_() report and compute over the rebuilt mass grid."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    channel.rebuildYieldGrid()

    assert channel.hasYield(channel.masses()[0]) is True
    assert channel.hasYield(0.0) is False

    row = channel.yield_(channel.masses()[0], channel.feH()[0])
    assert len(row) == len(channel.isotopes())
    assert all(v >= 0.0 for v in row)


def test_yield_channel_has_yield_feh_detects_gaps():
    """hasYield(mass, feh) is False inside gap_test's failed-supernova gap
    (20-30 Msun, all-zero yields at [Fe/H] = -1 and 0), where the
    mass-only hasYield(mass) is True, but True where the gap closes
    ([Fe/H] between -2 and -1), and False for an extrapolated mass
    column built from an all-zero one."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "gap_test")
    channel = slug.YieldChannel(descriptor, -2.0, 0.0, registry_name=YIELDS_REGISTRY)
    assert channel.hasYield(15.0, -0.5) is False  # grid not yet built
    channel.rebuildYieldGrid()
    assert channel.hasYield(25.0) is True
    assert channel.hasYield(25.0, -0.5) is False
    assert channel.hasYield(mass=25.0, feh=-1.5) is True
    assert channel.hasYield(15.0, -0.5) is True

    sukhbold = slug.YieldChannel(
        slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test"),
        0.0, 0.0, registry_name=YIELDS_REGISTRY)
    sukhbold.rebuildYieldGrid(m_min=10.0, m_max=150.0)
    assert sukhbold.hasYield(120.0) is True
    assert sukhbold.hasYield(120.0, 0.0) is False
    assert sukhbold.hasYield(50.0, 0.0) is True


def test_yields_and_simcontrols_feh_aware_overloads():
    """Yields.hasYield(mass, feh, channel) and SimControls.hasSN(mass, feh)
    detect gap_test's failed-supernova gap, unlike their mass-only
    overloads; explicit snMassLimits still override yields."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "gap_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    sc = slug.SimControls(tomlkit.dumps(deck))
    ccsn = slug.YieldChannelType.ccsn

    assert sc.yields.hasYield(25.0, ccsn) is True
    assert sc.yields.hasYield(25.0, 0.0, ccsn) is False
    assert sc.yields.hasYield(mass=15.0, feh=0.0, channel=ccsn) is True
    assert sc.hasSN(25.0) is True
    assert sc.hasSN(25.0, 0.0) is False
    assert sc.hasSN(mass=15.0, feh=0.0) is True

    sc.snMassLimits = [20.0, 30.0]
    assert sc.hasSN(25.0, 0.0) is True
    assert sc.hasSN(15.0, 0.0) is False


def test_yield_channel_rebuild_yield_grid_restricts_isotopes():
    """Passing an explicit isotopes list to rebuildYieldGrid() reorders/subsets the isotope axis."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    fe56 = slug.isotopeTable(26, 56)
    h1 = slug.isotopeTable(1, 1)
    channel.rebuildYieldGrid(isotopes=[fe56, h1])
    assert [iso.label() for iso in channel.isotopes()] == ["Fe56", "H1"]
    assert len(channel.yield_(channel.masses()[0], channel.feH()[0])) == 2


def test_yield_channel_unknown_model_raises():
    """A descriptor naming a model absent from the registry raises RuntimeError."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "not_a_real_model")
    with pytest.raises(RuntimeError):
        slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)


def test_simcontrols_no_yields_by_default(sim_controls):
    """A deck with no [yields] table leaves yieldChannels empty and yields None."""
    assert sim_controls.yieldChannels == []
    assert sim_controls.yields is None


def test_simcontrols_yield_channels_match_deck(yields_controls):
    """yieldChannels reflects the deck's own two ccsn channels, in order."""
    channels = yields_controls.yieldChannels
    assert len(channels) == 2
    assert [d.channel for d in channels] == [slug.YieldChannelType.ccsn] * 2
    assert [d.model_name for d in channels] == ["sukhbold_test", "kobayashi_test"]


def test_simcontrols_yields_is_not_none_once_requested(yields_controls):
    """yields is a Yields object once yieldChannels is non-empty."""
    assert isinstance(yields_controls.yields, slug.Yields)
    assert yields_controls.yields.registryName() == YIELDS_REGISTRY


def test_yields_isotopes_is_union_of_channels(yields_controls):
    """Yields.isotopes is the deduplicated, sorted union of both channels' own isotopes."""
    isotopes = yields_controls.yields.isotopes
    assert [iso.label() for iso in isotopes] == YIELDS_ISOTOPES


def test_yields_channel_count_matches_deck(yields_controls):
    """Yields.yieldChannels is one YieldChannel per deck entry, all synchronized onto isotopes()."""
    channels = yields_controls.yields.yieldChannels
    assert len(channels) == 2
    for channel in channels:
        assert [iso.label() for iso in channel.isotopes()] == YIELDS_ISOTOPES


def test_yields_yield_and_yield_sum_shapes(yields_controls):
    """yield_() returns one row per channel; yieldSum() sums those rows column-wise."""
    yields = yields_controls.yields
    mass = yields.yieldChannels[0].masses()[0]
    feh = yields.yieldChannels[0].feH()[0]

    rows = yields.yield_(mass, feh)
    assert len(rows) == 2
    assert all(len(row) == len(YIELDS_ISOTOPES) for row in rows)

    total = yields.yieldSum(mass, feh)
    assert len(total) == len(YIELDS_ISOTOPES)
    for j in range(len(YIELDS_ISOTOPES)):
        assert total[j] == pytest.approx(rows[0][j] + rows[1][j])


def test_yields_has_yield(yields_controls):
    """hasYield is True for a ccsn mass within either ccsn channel's range
    (kobayashi_test, 13-18 Msun; sukhbold_test, 18.2-100 Msun), False in
    the gap between them or outside both, and False for any channel type
    with no channels loaded at all."""
    yields = yields_controls.yields
    ccsn = slug.YieldChannelType.ccsn
    assert [yields.hasYield(m, ccsn) for m in (10.0, 15.0, 18.1, 50.0, 120.0)] == \
        [False, True, False, True, False]
    assert not yields.hasYield(50.0, slug.YieldChannelType.massive_star_winds)
    assert not yields.hasYield(mass=50.0, channel=slug.YieldChannelType.massive_star_winds)
    assert not yields.hasYield(3.0, slug.YieldChannelType.agb)


def test_yields_yield_and_yield_sum_dt_decay():
    """yield_()/yieldSum()'s optional dt_decay argument applies radioactive
    decay via Yields's own internal DecayChain. Mirrors
    tests/io/testSimControls.cpp's testSimControlsYieldsDecayApplication():
    Ni56 -> Co56 -> Fe56 is real and non-branching; Co56 is not itself
    tabulated by either model here, but Yields::rebuildYieldGrid() force-
    expands isotopes() to include it anyway (as Ni56's own decay daughter),
    so its own transient abundance is tracked explicitly rather than
    dropped, while Fe56 still receives its own correct, delayed inflow via
    the closed-form two-step Bateman solution. Uses a dedicated deck
    (channel1's m_min overridden to 15.0) rather than the shared
    yields_controls fixture, so both channels answer the same query mass
    at once."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test", "m_min": 15.0}
    deck["yields"]["channel2"] = {"channel": "ccsn", "model": "kobayashi_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    deck["yields"]["min_isotope_lifetime"] = 0.0  # track Co56/Ni56 explicitly
    controls = slug.SimControls(tomlkit.dumps(deck))
    yields = controls.yields
    assert [iso.label() for iso in yields.isotopes] == YIELDS_ISOTOPES

    ni56 = slug.isotopeTable(28, 56)
    co56 = slug.isotopeTable(27, 56)
    l1 = 1.0 / ni56.lifetime()
    l2 = 1.0 / co56.lifetime()
    dt = 2.0 * ni56.lifetime()
    n1 = np.exp(-l1 * dt)
    n2 = l1 / (l2 - l1) * (np.exp(-l1 * dt) - np.exp(-l2 * dt))
    n3 = 1.0 - n1 - n2

    # Isotope order [H1, Fe56, Co56, Ni56, Ni58]
    row0 = [5.93 * 15.0 / 18.2, 8.46e-2 * 15.0 / 18.2, 0.0, 7.02e-2 * 15.0 / 18.2, 0.0]
    row1 = [6.79, 8.52e-2, 0.0, 0.0, 1.15e-3]
    m0_ni56 = row0[3]
    row0_decayed = [row0[0], row0[1] + (m0_ni56 * n3), m0_ni56 * n2, m0_ni56 * n1, row0[4]]

    # dt_decay == 0 is a no-op
    rows = yields.yield_(15.0, 0.0, 0.0)
    assert rows[0] == pytest.approx(row0, abs=1e-9)
    assert rows[1] == pytest.approx(row1, abs=1e-9)
    total = yields.yieldSum(15.0, 0.0, 0.0)
    assert total == pytest.approx([row0[j] + row1[j] for j in range(5)], abs=1e-9)

    # dt_decay > 0 applies decay
    rows_decayed = yields.yield_(15.0, 0.0, dt)
    assert rows_decayed[0] == pytest.approx(row0_decayed, abs=1e-9)
    assert rows_decayed[1] == pytest.approx(row1, abs=1e-9)
    total_decayed = yields.yieldSum(15.0, 0.0, dt)
    assert total_decayed == pytest.approx(
        [row0_decayed[j] + row1[j] for j in range(5)], abs=1e-9)


def test_yields_yield_ignores_dt_decay_when_no_decay_set():
    """noDecay = True on the owning SimControls makes dt_decay a pure
    no-op for yield_()/yieldSum(), even when nonzero."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test", "m_min": 15.0}
    deck["yields"]["channel2"] = {"channel": "ccsn", "model": "kobayashi_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    deck["yields"]["min_isotope_lifetime"] = 0.0  # track Co56/Ni56 explicitly
    deck["yields"]["no_decay"] = True
    controls = slug.SimControls(tomlkit.dumps(deck))
    yields = controls.yields

    ni56 = slug.isotopeTable(28, 56)
    dt = 2.0 * ni56.lifetime()

    # Isotope order [H1, Fe56, Co56, Ni56, Ni58]
    row0 = [5.93 * 15.0 / 18.2, 8.46e-2 * 15.0 / 18.2, 0.0, 7.02e-2 * 15.0 / 18.2, 0.0]
    row1 = [6.79, 8.52e-2, 0.0, 0.0, 1.15e-3]

    rows = yields.yield_(15.0, 0.0, dt)
    assert rows[0] == pytest.approx(row0, abs=1e-9)
    assert rows[1] == pytest.approx(row1, abs=1e-9)
    total = yields.yieldSum(15.0, 0.0, dt)
    assert total == pytest.approx([row0[j] + row1[j] for j in range(5)], abs=1e-9)


def test_yields_rebuild_yield_grid_restricts_isotopes(yields_controls):
    """rebuildYieldGrid() on Yields itself can narrow isotopes() after
    construction -- to the requested isotopes plus their decay-chain
    context: requesting Fe56 (which Ni56 decays into, via Co56) also
    keeps Ni56 and Co56, while H1 (on no decay chain) is dropped."""
    yields = yields_controls.yields
    expected = ["Fe56", "Co56", "Ni56", "Ni58"]
    try:
        fe56 = slug.isotopeTable(26, 56)
        ni58 = slug.isotopeTable(28, 58)
        yields.rebuildYieldGrid(isotopes=[fe56, ni58])
        assert [iso.label() for iso in yields.isotopes] == expected
        for channel in yields.yieldChannels:
            assert [iso.label() for iso in channel.isotopes()] == expected
    finally:
        # Restore the shared, module-scoped fixture back to its
        # original, unrestricted isotope set, so this test doesn't leak
        # state into whichever other test happens to run after it.
        yields.rebuildYieldGrid()


def test_yields_rebuild_yield_grid_keeps_decay_chain_closed(yields_controls):
    """Requesting an unstable isotope while leaving out its decay
    products used to raise (DecayChain requires the isotope list be
    closed under decay); rebuildYieldGrid() now keeps the decay products
    too, so {H1, Ni56} yields H1 plus the whole Ni56 -> Co56 -> Fe56 chain."""
    yields = yields_controls.yields
    try:
        h1 = slug.isotopeTable(1, 1)
        ni56 = slug.isotopeTable(28, 56)
        yields.rebuildYieldGrid(isotopes=[h1, ni56])
        assert [iso.label() for iso in yields.isotopes] == ["H1", "Fe56", "Co56", "Ni56"]
    finally:
        yields.rebuildYieldGrid()


def test_yields_add_channel_pointer_appends_built_channel(yields_controls):
    """addChannel(YieldChannel) moves an already-built channel into
    yieldChannels, distinct from addChannel(descriptor)'s own
    from-scratch construction, and resynchronizes isotopes()
    afterward."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    assert len(yields.yieldChannels) == 2

    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    yields.addChannel(channel)

    assert len(yields.yieldChannels) == 3
    assert [iso.label() for iso in yields.yieldChannels[2].isotopes()] == YIELDS_ISOTOPES
    # channel's own ownership was transferred to yields
    with pytest.raises(ValueError):
        channel.masses()


def test_yields_delete_channel_removes_entry(yields_controls):
    """deleteChannel(index) removes exactly that entry from
    yieldChannels, leaving the rest in order."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    assert [d.model_name for d in yields_controls.yieldChannels] == ["sukhbold_test", "kobayashi_test"]

    yields.deleteChannel(0)
    assert len(yields.yieldChannels) == 1
    assert yields.yieldChannels[0].descriptor().model_name == "kobayashi_test"


def test_yields_channel_survives_deletion(yields_controls):
    """A YieldChannel read from yieldChannels stays fully valid and
    keeps returning its own correct data even after a later
    deleteChannel() call removes it from its parent Yields -- it's
    backed by a shared_ptr, not a raw pointer into Yields's own
    storage. See test_simcontrols_specsyn_survives_replacement's own
    identical reasoning for the SimControls-level version of this."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    removed_channel = yields.yieldChannels[0]
    assert removed_channel.descriptor().model_name == "sukhbold_test"
    old_masses = list(removed_channel.masses())
    assert len(old_masses) > 0

    yields.deleteChannel(0)

    assert len(yields.yieldChannels) == 1
    assert list(removed_channel.masses()) == pytest.approx(old_masses)
    assert removed_channel.descriptor().model_name == "sukhbold_test"


def test_yields_delete_channel_out_of_range_raises(yields_controls):
    """deleteChannel() on an out-of-range index raises IndexError rather
    than crashing."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    with pytest.raises(IndexError):
        yields.deleteChannel(100)


def test_yields_set_channels_with_channel_list(yields_controls):
    """setChannels(list of YieldChannel) replaces yieldChannels wholesale
    by moving in already-built channels, rather than building fresh
    ones from descriptors."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)

    yields.setChannels([channel])

    assert len(yields.yieldChannels) == 1
    assert yields.yieldChannels[0].descriptor().model_name == "sukhbold_test"


def test_yields_set_channels_with_descriptor_list(yields_controls):
    """setChannels(list of YieldChannelDescriptor) replaces yieldChannels
    wholesale by building fresh channels from each descriptor, exactly
    as addChannel(descriptor) would, one at a time."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "kobayashi_test")

    yields.setChannels([descriptor])

    assert len(yields.yieldChannels) == 1
    assert yields.yieldChannels[0].descriptor().model_name == "kobayashi_test"


def test_yields_set_channels_with_descriptor_list_is_transactional(yields_controls):
    """If a later descriptor in the list fails to load, setChannels()
    must leave yieldChannels completely unchanged -- not a mix of some
    newly-built channels and none of the old ones."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    original_names = [d.descriptor().model_name for d in yields.yieldChannels]

    good_descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "kobayashi_test")
    bad_descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "not_a_real_model")
    with pytest.raises(RuntimeError):
        yields.setChannels([good_descriptor, bad_descriptor])

    assert [d.descriptor().model_name for d in yields.yieldChannels] == original_names


def test_yields_yield_channels_property_setter_dispatches_by_element_type(yields_controls):
    """Assigning to the yieldChannels property has the same effect as
    setChannels(), for either accepted element type, and resynchronizes
    isotopes() via rebuildYieldGrid() afterward."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)

    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    yields.yieldChannels = [descriptor]
    assert len(yields.yieldChannels) == 1
    assert yields.yieldChannels[0].descriptor().model_name == "sukhbold_test"
    # sukhbold_test alone tabulates H1/Fe56/Ni56 -- Ni56 is unstable, so
    # isotopes() force-expands to also include its own decay daughter
    # Co56, one more entry than isotopesOrig() itself has.
    assert [iso.label() for iso in yields.isotopes] == ["H1", "Fe56", "Co56", "Ni56"]

    other_descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "kobayashi_test")
    channel = slug.YieldChannel(other_descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    yields.yieldChannels = [channel]
    assert len(yields.yieldChannels) == 1
    assert yields.yieldChannels[0].descriptor().model_name == "kobayashi_test"


def test_yields_yield_channels_property_setter_mixed_types_raises(yields_controls):
    """Assigning a list mixing YieldChannel and YieldChannelDescriptor
    elements must be rejected outright with TypeError, rather than
    silently picking a branch from the first element and releasing
    ownership of any YieldChannel elements before the mismatch is
    discovered partway through."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)

    with pytest.raises(TypeError):
        yields.yieldChannels = [channel, descriptor]

    # channel must still be usable: the rejected assignment must not
    # have released its ownership before raising
    channel.rebuildYieldGrid()
    assert len(channel.masses()) > 0


def test_yields_yield_channels_property_setter_empty_list(yields_controls):
    """Assigning an empty list to yieldChannels clears every channel and
    leaves isotopes() empty, without raising (only a non-empty explicit
    isotopes filter that matches nothing raises)."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    yields.yieldChannels = []
    assert yields.yieldChannels == []
    assert yields.isotopes == []


def test_yields_isotopes_property_setter_restricts_isotopes(yields_controls):
    """Assigning to the isotopes property has the same effect as
    rebuildYieldGrid(isotopes=...): it narrows isotopes() (and every
    channel's own isotopes()) down to the assigned list plus its
    decay-chain context (here, Fe56's parents Ni56 and Co56), and an
    empty list resets it back to the full union."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    fe56 = slug.isotopeTable(26, 56)
    ni58 = slug.isotopeTable(28, 58)
    expected = ["Fe56", "Co56", "Ni56", "Ni58"]

    yields.isotopes = [fe56, ni58]
    assert [iso.label() for iso in yields.isotopes] == expected
    for channel in yields.yieldChannels:
        assert [iso.label() for iso in channel.isotopes()] == expected

    yields.isotopes = []
    assert [iso.label() for iso in yields.isotopes] == YIELDS_ISOTOPES


def test_yields_isotopes_property_setter_no_match_raises(yields_controls):
    """Assigning a non-empty isotopes list that matches nothing any
    loaded channel tabulates raises RuntimeError, mirroring
    rebuildYieldGrid()'s own identical check."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    c12 = slug.isotopeTable(6, 12)
    with pytest.raises(RuntimeError):
        yields.isotopes = [c12]


def test_yields_rebuild_yield_grid_rejects_none_isotope(yields_controls):
    """A None entry in the isotopes list must raise ValueError rather
    than crash by dereferencing a null IsotopeData pointer."""
    fe56 = slug.isotopeTable(26, 56)
    with pytest.raises(ValueError):
        yields_controls.yields.rebuildYieldGrid(isotopes=[fe56, None])


def test_yield_channel_rebuild_yield_grid_rejects_none_isotope():
    """Same None-isotope rejection as Yields.rebuildYieldGrid(), for
    YieldChannel.rebuildYieldGrid() itself."""
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    channel = slug.YieldChannel(descriptor, 0.0, 0.0, registry_name=YIELDS_REGISTRY)
    with pytest.raises(ValueError):
        channel.rebuildYieldGrid(isotopes=[None])


def test_yields_add_channel_pointer_rejects_none():
    """addChannel(None) must raise ValueError rather than store a null
    channel that would crash on the next use."""
    controls = slug.SimControls(CLUSTER_DECK)
    yields = slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY)
    with pytest.raises(ValueError):
        yields.addChannel(None)


def test_yields_set_channels_rejects_none_entry(yields_controls):
    """setChannels([None]) (via the YieldChannel-list overload) must
    raise ValueError rather than install a null channel, and must leave
    yieldChannels unchanged."""
    yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)
    original_count = len(yields.yieldChannels)
    with pytest.raises(ValueError):
        yields.setChannels([None])
    assert len(yields.yieldChannels) == original_count


def test_simcontrols_set_yields_installs_new_yields():
    """setYields() should install a working Yields on a SimControls
    whose yields property was previously None (no [yields] table in
    CLUSTER_DECK), transferring ownership of the Python-built Yields
    (mirroring setSpecsyn()'s/setExtinct()'s/setNebular()'s own
    ownership-transfer behavior)."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.yields is None

    yields = slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY)
    descriptor = slug.YieldChannelDescriptor(slug.YieldChannelType.ccsn, "sukhbold_test")
    yields.addChannel(descriptor)
    controls.setYields(yields)

    assert controls.yields is not None
    assert len(controls.yields.yieldChannels) == 1
    with pytest.raises(ValueError):
        yields.registryName()


def test_simcontrols_set_yields_none_removes_yields():
    """setYields(None) should remove an already-installed Yields,
    leaving the yields property None again."""
    controls = slug.SimControls(CLUSTER_DECK)
    yields = slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY)
    controls.setYields(yields)
    assert controls.yields is not None

    controls.setYields(None)
    assert controls.yields is None


def test_simcontrols_set_yields_mismatched_controls_raises(yields_controls):
    """setYields() must reject a Yields built against a different
    SimControls than the one it's being installed on -- a Yields stores
    a live reference to whichever SimControls it was built against, so
    installing one bound elsewhere would leave it silently reading that
    other SimControls's own yieldChannels()/fehDist(), not this one's."""
    controls = slug.SimControls(CLUSTER_DECK)
    foreign_yields = slug.Yields(controls=yields_controls, registry_name=YIELDS_REGISTRY)

    with pytest.raises(ValueError):
        controls.setYields(foreign_yields)


def test_simcontrols_yields_property_setter():
    """The yields property should read back the current Yields (or
    None), and assigning a Yields to it should have the same effect as
    setYields(), transferring ownership -- assigning None should remove
    one already present."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.yields is None

    yields = slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY)
    controls.yields = yields
    assert controls.yields is not None
    with pytest.raises(ValueError):
        yields.registryName()

    controls.yields = None
    assert controls.yields is None


def test_simcontrols_yields_survives_replacement():
    """A Yields read from the yields property stays fully valid after
    a later setYields() call replaces or removes it -- see
    test_simcontrols_specsyn_survives_replacement's own identical
    reasoning."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.setYields(slug.Yields(controls=controls, registry_name=YIELDS_REGISTRY))
    old_yields = controls.yields
    assert old_yields.registryName() == YIELDS_REGISTRY

    controls.setYields(None)
    assert old_yields.registryName() == YIELDS_REGISTRY


# A real Wolf-Rayet (WNE) snapshot from MIST (feh=0, afe=0, vvcrit=0,
# initial mass 48 Msun), in Winds.vWindWR()'s props order (mass, mdot,
# logL, logTe, h_surf, he_surf, c_surf, n_surf, o_surf), with mdot =
# 2e-5 Msun/yr -- the same star tests/feedback/testWinds.cpp's own
# testVWindWRModelSwitchLive uses. Its expected velocity (cm/s) under
# each WR wind model was computed independently of slug, from the same
# formulas and GSL constants; the three are deliberately all distinct.
# The l_over_c one, v = L / (mdot c), is built from slug's own
# (GSL-supplied) constants, so that it tracks whichever GSL slug was
# built against: GSL_CONST_CGSM_SOLAR_MASS changed between GSL 2.8 and
# 2.9, shifting it by ~0.03%.
WR_WIND_PROPS = [19.2440, 2e-5, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297, 0.0]
WR_WIND_EXPECTED = {
    "none": 0.0,
    "l_over_c": (10.0 ** WR_WIND_PROPS[2] * slug.constants.Lsun)
    / (WR_WIND_PROPS[1] * slug.constants.Msun / slug.constants.yr * slug.constants.c),
    "nugis_lamers_00": 1.0003508346e8,
}


def _deck_with_wr_winds(model):
    """CLUSTER_DECK's own text, plus feedback.wr_winds = model."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["feedback"] = tomlkit.table()
    deck["feedback"]["wr_winds"] = model
    return tomlkit.dumps(deck)


def test_simcontrols_wr_wind_model_default_and_winds_built():
    """With no feedback.wr_winds, wrWindModel defaults to
    nugis_lamers_00, and a Winds is always built."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.wrWindModel == "nugis_lamers_00"
    assert controls.winds is not None


@pytest.mark.parametrize("model", ["none", "l_over_c", "nugis_lamers_00"])
def test_simcontrols_wr_wind_model_from_deck(model):
    """feedback.wr_winds selects the named model, without being
    reported as an unused key."""
    controls = slug.SimControls(_deck_with_wr_winds(model))
    assert controls.wrWindModel == model
    assert controls.winds is not None
    assert not controls.unusedKeys


def test_simcontrols_wr_wind_model_invalid_deck_raises():
    """An unrecognized feedback.wr_winds name is rejected."""
    with pytest.raises(ValueError):
        slug.SimControls(_deck_with_wr_winds("nugis_lamers"))


def test_simcontrols_wr_wind_model_property_and_setter():
    """wrWindModel is settable both via the property and
    setWRWindModel(); an unrecognized name raises ValueError and
    leaves the current model unchanged."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.wrWindModel = "l_over_c"
    assert controls.wrWindModel == "l_over_c"
    controls.setWRWindModel("none")
    assert controls.wrWindModel == "none"

    with pytest.raises(ValueError):
        controls.wrWindModel = "None"
    with pytest.raises(ValueError):
        controls.setWRWindModel("nugis_lamers")
    assert controls.wrWindModel == "none"


def test_winds_vwindwr_follows_wr_wind_model_live():
    """The very same Winds returns each model's own answer as
    wrWindModel is changed on its SimControls, with no rebuild --
    including switching back to a model used earlier."""
    controls = slug.SimControls(CLUSTER_DECK)
    winds = controls.winds
    for model in ["none", "l_over_c", "nugis_lamers_00", "l_over_c", "none", "nugis_lamers_00"]:
        controls.wrWindModel = model
        expected = WR_WIND_EXPECTED[model]
        if expected == 0.0:
            assert winds.vWindWR(WR_WIND_PROPS) == 0.0
        else:
            assert winds.vWindWR(WR_WIND_PROPS) == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("model", ["none", "l_over_c", "nugis_lamers_00"])
def test_winds_vwindwr_matches_deck_selected_model(model):
    """A Winds built from a deck selecting a model gives that model's
    own answer."""
    controls = slug.SimControls(_deck_with_wr_winds(model))
    assert controls.winds.vWindWR(props=WR_WIND_PROPS) == pytest.approx(
        WR_WIND_EXPECTED[model], rel=1e-4, abs=0.0)


def test_winds_vwindwr_wrong_length_raises():
    """props must have exactly 9 elements."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError):
        controls.winds.vWindWR(WR_WIND_PROPS[:-1])


def test_simcontrols_set_winds():
    """setWinds()/the winds property install a Python-built Winds
    (transferring ownership), reject one built against a different
    SimControls (leaving it usable and the current one unchanged), and
    accept None to remove the current one."""
    controls = slug.SimControls(CLUSTER_DECK)
    other_controls = slug.SimControls(CLUSTER_DECK)
    controls.wrWindModel = "l_over_c"

    foreign = slug.Winds(controls=other_controls)
    with pytest.raises(ValueError):
        controls.setWinds(foreign)
    # Rejected: still usable, and reads its own SimControls's model
    assert foreign.vWindWR(WR_WIND_PROPS) == pytest.approx(
        WR_WIND_EXPECTED["nugis_lamers_00"], rel=1e-4)
    assert controls.winds.vWindWR(WR_WIND_PROPS) == pytest.approx(
        WR_WIND_EXPECTED["l_over_c"], rel=1e-4)

    winds = slug.Winds(controls=controls)
    controls.setWinds(winds)
    with pytest.raises(ValueError):
        winds.vWindWR(WR_WIND_PROPS)
    assert controls.winds.vWindWR(WR_WIND_PROPS) == pytest.approx(
        WR_WIND_EXPECTED["l_over_c"], rel=1e-4)

    controls.setWinds(None)
    assert controls.winds is None

    controls.winds = slug.Winds(controls=controls)
    assert controls.winds is not None
    controls.winds = None
    assert controls.winds is None


# A hot O star (40 Msun, log L = 5.35, Teff = 44.7 kK, [Fe/H] = 0), in
# Winds.vWindOB()'s props order -- the same star
# tests/feedback/testWinds.cpp's own obCases starts with. Only mass,
# logL, and logTe matter to the OB wind models. Its expected velocity
# (cm/s) under each OB wind model was computed independently of slug,
# from the same formulas and GSL constants; the three are deliberately
# all distinct.
OB_WIND_PROPS = [40.0, 0.0, 5.35, 4.65, 0.7, 0.28, 0.002, 0.0007, 0.0]
OB_WIND_FEH = 0.0
OB_WIND_EXPECTED = {
    "none": 0.0,
    "vink_01": 3.3409153218e8,
    "vink_sander_21": 4.1399967482e8,
}


def _deck_with_ob_winds(model):
    """CLUSTER_DECK's own text, plus feedback.ob_winds = model."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["feedback"] = tomlkit.table()
    deck["feedback"]["ob_winds"] = model
    return tomlkit.dumps(deck)


def test_simcontrols_ob_wind_model_default():
    """With no feedback.ob_winds, obWindModel defaults to
    vink_sander_21."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.obWindModel == "vink_sander_21"


@pytest.mark.parametrize("model", ["none", "vink_01", "vink_sander_21"])
def test_simcontrols_ob_wind_model_from_deck(model):
    """feedback.ob_winds selects the named model, without being
    reported as an unused key, and without changing wrWindModel."""
    controls = slug.SimControls(_deck_with_ob_winds(model))
    assert controls.obWindModel == model
    assert controls.wrWindModel == "nugis_lamers_00"
    assert controls.winds is not None
    assert not controls.unusedKeys


def test_simcontrols_ob_wind_model_invalid_deck_raises():
    """An unrecognized feedback.ob_winds name is rejected."""
    with pytest.raises(ValueError):
        slug.SimControls(_deck_with_ob_winds("vink01"))


def test_simcontrols_ob_wind_model_property_and_setter():
    """obWindModel is settable both via the property and
    setOBWindModel(); an unrecognized name raises ValueError and
    leaves the current model unchanged."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.obWindModel = "vink_01"
    assert controls.obWindModel == "vink_01"
    controls.setOBWindModel("none")
    assert controls.obWindModel == "none"

    with pytest.raises(ValueError):
        controls.obWindModel = "None"
    with pytest.raises(ValueError):
        controls.setOBWindModel("nugis_lamers_00")
    assert controls.obWindModel == "none"


def test_winds_vwindob_follows_ob_wind_model_live():
    """The very same Winds returns each model's own answer as
    obWindModel is changed on its SimControls, with no rebuild --
    including switching back to a model used earlier."""
    controls = slug.SimControls(CLUSTER_DECK)
    winds = controls.winds
    for model in ["none", "vink_01", "vink_sander_21", "vink_01", "none", "vink_sander_21"]:
        controls.obWindModel = model
        expected = OB_WIND_EXPECTED[model]
        actual = winds.vWindOB(props=OB_WIND_PROPS, feh=OB_WIND_FEH)
        if expected == 0.0:
            assert actual == 0.0
        else:
            assert actual == pytest.approx(expected, rel=1e-4)


def test_winds_vwindob_wrong_length_raises():
    """props must have exactly 9 elements."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError, match="vWindOB"):
        controls.winds.vWindOB(OB_WIND_PROPS[:-1], OB_WIND_FEH)


# The Sun (1 Msun, L = Lsun, Teff = 5772 K), in Winds' props order --
# the same star tests/feedback/testWinds.cpp's own testVWindOther
# starts with. Its surface escape speed (cm/s) was computed
# independently of slug, from the same GSL constants.
SUN_PROPS = [1.0, 0.0, 0.0, 3.7613263224, 0.7, 0.28, 0.002, 0.0007, 0.0]
SUN_VESC = 6.1769410538e7


def _deck_with_feedback(**keys):
    """CLUSTER_DECK's own text, plus a [feedback] table holding keys."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["feedback"] = tomlkit.table()
    for key, value in keys.items():
        deck["feedback"][key] = value
    return tomlkit.dumps(deck)


def test_simcontrols_agb_other_wind_model_defaults():
    """With neither key given, agbWindModel defaults to slug2 and
    otherWindModel to vesc."""
    controls = slug.SimControls(CLUSTER_DECK)
    assert controls.agbWindModel == "slug2"
    assert controls.otherWindModel == "vesc"


@pytest.mark.parametrize("key,prop,model", [
    ("agb_winds", "agbWindModel", "none"),
    ("agb_winds", "agbWindModel", "slug2"),
    ("other_winds", "otherWindModel", "none"),
    ("other_winds", "otherWindModel", "vesc"),
])
def test_simcontrols_agb_other_wind_model_from_deck(key, prop, model):
    """feedback.agb_winds/feedback.other_winds select the named model,
    without being reported as an unused key."""
    controls = slug.SimControls(_deck_with_feedback(**{key: model}))
    assert getattr(controls, prop) == model
    assert controls.winds is not None
    assert not controls.unusedKeys


@pytest.mark.parametrize("key,model", [
    ("agb_winds", "vesc"), ("agb_winds", "None"),
    ("other_winds", "slug2"), ("other_winds", "v_esc"),
])
def test_simcontrols_agb_other_wind_model_invalid_deck_raises(key, model):
    """An unrecognized feedback.agb_winds/other_winds name is rejected."""
    with pytest.raises(ValueError):
        slug.SimControls(_deck_with_feedback(**{key: model}))


def test_simcontrols_agb_other_wind_model_property_and_setter():
    """agbWindModel/otherWindModel are settable both via the property
    and their setters; an unrecognized name raises ValueError and
    leaves the current model unchanged."""
    controls = slug.SimControls(CLUSTER_DECK)
    controls.agbWindModel = "none"
    assert controls.agbWindModel == "none"
    controls.setAGBWindModel("slug2")
    assert controls.agbWindModel == "slug2"
    with pytest.raises(ValueError):
        controls.agbWindModel = "vesc"
    assert controls.agbWindModel == "slug2"

    controls.otherWindModel = "none"
    assert controls.otherWindModel == "none"
    controls.setOtherWindModel("vesc")
    assert controls.otherWindModel == "vesc"
    with pytest.raises(ValueError):
        controls.setOtherWindModel("slug2")
    assert controls.otherWindModel == "vesc"


@pytest.mark.parametrize("log_l,feh,expected", [
    (4.0, 0.0, 9.4e5),
    (3.5, 0.0, 7.0490055677e5),
    (4.2, -0.5, 5.9309990381e5),
    (3.8, 0.3, 1.1833898871e6),
])
def test_winds_vwindagb(log_l, feh, expected):
    """vWindAGB gives 9.4 km/s (L / 1e4 Lsun)^(1/4) (10^feh)^(1/2) under
    slug2 (expected values computed independently of slug), and exactly
    0 under none, read live from the SimControls."""
    controls = slug.SimControls(CLUSTER_DECK)
    winds = controls.winds
    props = [1.5, 0.0, log_l, 3.5, 0.7, 0.28, 0.002, 0.0007, 0.0]
    assert winds.vWindAGB(props=props, feh=feh) == pytest.approx(expected, rel=1e-4)
    controls.agbWindModel = "none"
    assert winds.vWindAGB(props, feh) == 0.0


def test_winds_vwindother():
    """vWindOther gives the surface escape speed under vesc (the Sun's
    own 617.7 km/s), and exactly 0 under none, read live from the
    SimControls."""
    controls = slug.SimControls(CLUSTER_DECK)
    winds = controls.winds
    assert winds.vWindOther(props=SUN_PROPS) == pytest.approx(SUN_VESC, rel=1e-4)
    controls.otherWindModel = "none"
    assert winds.vWindOther(SUN_PROPS) == 0.0


@pytest.mark.parametrize("method,args", [
    ("vWindAGB", (0.0,)),
    ("vWindOther", ()),
])
def test_winds_agb_other_wrong_length_raises(method, args):
    """props must have exactly 9 elements, and the error names the
    method actually called."""
    controls = slug.SimControls(CLUSTER_DECK)
    with pytest.raises(RuntimeError, match=method):
        getattr(controls.winds, method)(SUN_PROPS[:-1], *args)


def test_simcontrols_yields_channel_decomposed_property(yields_controls):
    """yieldsChannelDecomposed defaults to True and is settable both via the property and the setter."""
    assert yields_controls.yieldsChannelDecomposed is True
    yields_controls.yieldsChannelDecomposed = False
    assert yields_controls.yieldsChannelDecomposed is False
    yields_controls.setYieldsChannelDecomposed(True)
    assert yields_controls.yieldsChannelDecomposed is True


def test_simcontrols_no_decay_property(yields_controls):
    """noDecay defaults to False and is settable both via the property and the setter."""
    assert yields_controls.noDecay is False
    yields_controls.noDecay = True
    assert yields_controls.noDecay is True
    yields_controls.setNoDecay(False)
    assert yields_controls.noDecay is False


def test_simcontrols_no_decay_parsed_from_deck():
    """yields.no_decay defaults to False when absent (even with a real
    [yields] table), and parses to True when given explicitly."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY

    default_controls = slug.SimControls(tomlkit.dumps(deck))
    assert default_controls.noDecay is False

    deck["yields"]["no_decay"] = True
    no_decay_controls = slug.SimControls(tomlkit.dumps(deck))
    assert no_decay_controls.noDecay is True


def _min_lifetime_controls(min_isotope_lifetime=None, isotopes=None):
    """A fresh SimControls built from CLUSTER_DECK with the
    sukhbold_test/kobayashi_test ccsn channels, optionally setting
    yields.min_isotope_lifetime and yields.isotopes."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    deck["yields"] = tomlkit.table()
    deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test"}
    deck["yields"]["channel2"] = {"channel": "ccsn", "model": "kobayashi_test"}
    deck["yields"]["registry"] = YIELDS_REGISTRY
    if min_isotope_lifetime is not None:
        deck["yields"]["min_isotope_lifetime"] = min_isotope_lifetime
    if isotopes is not None:
        deck["yields"]["isotopes"] = isotopes
    return slug.SimControls(tomlkit.dumps(deck))


def test_simcontrols_min_isotope_lifetime_default_skips_short_lived():
    """minIsotopeLifetime defaults to 1e4 yr, which skips Co56 and Ni56:
    they move from yields.isotopes to yields.skippedIsotopes, and long
    after they would have decayed, yieldSum() matches a SimControls that
    tracks them explicitly (min_isotope_lifetime = 0)."""
    skipping = _min_lifetime_controls()
    full = _min_lifetime_controls(0.0)
    assert skipping.minIsotopeLifetime == pytest.approx(1e4)
    assert [iso.label() for iso in skipping.yields.isotopes] == ["H1", "Fe56", "Ni58"]
    assert [iso.label() for iso in skipping.yields.skippedIsotopes] == ["Co56", "Ni56"]
    assert [iso.label() for iso in full.yields.isotopes] == YIELDS_ISOTOPES
    assert full.yields.skippedIsotopes == []

    skipped_sum = skipping.yields.yieldSum(15.0, 0.0, 1e3)
    full_sum = full.yields.yieldSum(15.0, 0.0, 1e3)
    np.testing.assert_allclose(skipped_sum, [full_sum[0], full_sum[1], full_sum[4]], rtol=1e-9)


def test_simcontrols_min_isotope_lifetime_property_rebuilds_yields():
    """Assigning minIsotopeLifetime (property or setter) rebuilds yields
    at once, keeping a yields.isotopes restriction; a negative or NaN
    value raises ValueError and leaves it unchanged."""
    controls = _min_lifetime_controls(0.0, ["fe56"])
    assert [iso.label() for iso in controls.yields.isotopes] == ["Fe56", "Co56", "Ni56"]
    assert [iso.label() for iso in controls.yields.requestedIsotopes()] == ["Fe56"]

    controls.minIsotopeLifetime = 1e4
    assert controls.minIsotopeLifetime == pytest.approx(1e4)
    assert [iso.label() for iso in controls.yields.isotopes] == ["Fe56"]
    controls.setMinIsotopeLifetime(0.0)
    assert [iso.label() for iso in controls.yields.isotopes] == ["Fe56", "Co56", "Ni56"]

    for bad in (-1.0, float("nan")):
        with pytest.raises(ValueError):
            controls.minIsotopeLifetime = bad
        assert controls.minIsotopeLifetime == 0.0


def test_simcontrols_min_isotope_lifetime_rejects_skipping_every_request():
    """A minIsotopeLifetime that would skip every requested isotope
    raises RuntimeError, restoring the old value and isotope list; a
    negative yields.min_isotope_lifetime in the deck is rejected too."""
    controls = _min_lifetime_controls(0.0, ["ni56"])
    before = [iso.label() for iso in controls.yields.isotopes]
    with pytest.raises(RuntimeError):
        controls.minIsotopeLifetime = 1e4
    assert controls.minIsotopeLifetime == 0.0
    assert [iso.label() for iso in controls.yields.isotopes] == before

    with pytest.raises(RuntimeError, match="min_isotope_lifetime"):
        _min_lifetime_controls(-1.0)


def _sn_controls(with_yields, sn_mass_range=None):
    """A fresh SimControls built from CLUSTER_DECK, optionally with two
    ccsn yield channels (sukhbold_test, 18.2-100 Msun; kobayashi_test,
    13-18 Msun) and/or feedback.sn_mass_range."""
    deck = tomlkit.parse(pathlib.Path(CLUSTER_DECK).read_text())
    if with_yields:
        deck["yields"] = tomlkit.table()
        deck["yields"]["channel1"] = {"channel": "ccsn", "model": "sukhbold_test"}
        deck["yields"]["channel2"] = {"channel": "ccsn", "model": "kobayashi_test"}
        deck["yields"]["registry"] = YIELDS_REGISTRY
    if sn_mass_range is not None:
        deck["feedback"] = tomlkit.table()
        deck["feedback"]["sn_mass_range"] = sn_mass_range
    return slug.SimControls(tomlkit.dumps(deck))


def test_simcontrols_sn_mass_limits_and_has_sn_from_deck():
    """snMassLimits reflects feedback.sn_mass_range, and hasSN uses it in
    preference to the ccsn yield channels, falling back to them (or to
    False, with no yields) when it is absent."""
    no_sn = _sn_controls(with_yields=False)
    assert no_sn.snMassLimits == []
    assert not no_sn.hasSN(20.0)

    yields_only = _sn_controls(with_yields=True)
    assert [yields_only.hasSN(m) for m in (10.0, 15.0, 18.1, 50.0)] == \
        [False, True, False, True]

    explicit = _sn_controls(with_yields=True, sn_mass_range=[8.0, 12.0, 20.0, 40.0])
    assert explicit.snMassLimits == [8.0, 12.0, 20.0, 40.0]
    assert [explicit.hasSN(m) for m in (8.0, 15.0, 30.0, 40.0, 50.0)] == \
        [True, False, True, True, False]


def test_simcontrols_sn_mass_limits_settable():
    """snMassLimits is settable both via the property and the setter, and
    an empty list makes hasSN defer to yields again."""
    sc = _sn_controls(with_yields=True)
    sc.snMassLimits = [8.0, 12.0]
    assert sc.snMassLimits == [8.0, 12.0]
    assert sc.hasSN(10.0) and not sc.hasSN(15.0)
    sc.setSNMassLimits([])
    assert sc.snMassLimits == []
    assert not sc.hasSN(10.0) and sc.hasSN(15.0)


@pytest.mark.parametrize("limits", [[8.0, 20.0, 25.0], [20.0, 8.0], [8.0, float("nan")]])
def test_simcontrols_sn_mass_limits_invalid_raises(limits):
    """An odd-length or non-strictly-increasing list raises ValueError and
    leaves snMassLimits unchanged."""
    sc = _sn_controls(with_yields=False, sn_mass_range=[8.0, 40.0])
    with pytest.raises(ValueError):
        sc.snMassLimits = limits
    assert sc.snMassLimits == [8.0, 40.0]


def test_simcontrols_write_yields_properties_default_true(yields_controls):
    """writeClusterYields/writeGalaxyYields default to True."""
    assert yields_controls.writeClusterYields is True
    assert yields_controls.writeGalaxyYields is True


def test_simcontrols_write_yields_properties_settable():
    """writeClusterYields/writeGalaxyYields are settable both via the property and the setter."""
    controls = slug.SimControls(GALAXY_DYNAMICS_DECK)
    controls.writeClusterYields = False
    assert controls.writeClusterYields is False
    controls.setWriteClusterYields(True)
    assert controls.writeClusterYields is True

    controls.setWriteGalaxyYields(False)
    assert controls.writeGalaxyYields is False
    controls.writeGalaxyYields = True
    assert controls.writeGalaxyYields is True


def test_simcontrols_write_feedback_properties():
    """writeClusterFeedback/writeGalaxyFeedback default to True and are settable via property and setter."""
    controls = slug.SimControls(GALAXY_DYNAMICS_DECK)
    assert controls.writeClusterFeedback is True
    assert controls.writeGalaxyFeedback is True

    controls.writeClusterFeedback = False
    assert controls.writeClusterFeedback is False
    controls.setWriteClusterFeedback(True)
    assert controls.writeClusterFeedback is True

    controls.setWriteGalaxyFeedback(False)
    assert controls.writeGalaxyFeedback is False
    controls.writeGalaxyFeedback = True
    assert controls.writeGalaxyFeedback is True


# ---------------------------------------------------------------------------
# Bandwidth / KDTree / KernelDensity / ConditionalDensity
# ---------------------------------------------------------------------------

def make_kde_points(n, ndim, seed):
    """Random points with correlated first two dimensions, plus weights in [0.5, 2)."""
    rng = np.random.default_rng(seed)
    common = 3.0 * rng.standard_normal(n)
    x = rng.standard_normal((n, ndim))
    x[:, :2] = common[:, None] + 0.2 * rng.standard_normal((n, 2))
    w = rng.uniform(0.5, 2.0, n)
    return np.ascontiguousarray(x), w


def kde_test_metric(ndim):
    """A full, strongly correlated inverse squared bandwidth matrix."""
    corr = 0.2 * np.eye(ndim) + 0.8 * np.ones((ndim, ndim))
    m = 4.0 * np.linalg.inv(corr)
    return 0.5 * (m + m.T)


def brute_pdf(x, w, m, q):
    """Normalized Gaussian KDE exp(-d^T M d) at q, by brute force (no NaNs)."""
    d = x - q
    r2 = np.einsum("ij,jk,ik->i", d, m, d)
    norm = np.sqrt(np.linalg.det(m)) / np.pi ** (0.5 * x.shape[1])
    return norm * np.sum(w * np.exp(-r2)) / np.sum(w)


def test_bandwidth_basics():
    """Bandwidth exposes its matrix, reduction, convolution, distances, and bounds."""
    m = kde_test_metric(3)
    bw = slug.Bandwidth(m)
    assert bw.nDim() == 3 and not bw.isDiagonal() and not bw.isReduced()
    assert np.allclose(bw.h2Inv(), m)
    assert bw.det() == pytest.approx(np.linalg.det(m))
    assert slug.Bandwidth.identity(2).isDiagonal()
    assert slug.Bandwidth.nanPattern([1.0, np.nan, 2.0]) == [False, True, False]

    # reduce(): the inverse of the specified block of the covariance
    red = bw.reduce([False, True, False])
    cov = np.linalg.inv(m)[np.ix_([0, 2], [0, 2])]
    assert np.allclose(red.h2Inv()[np.ix_([0, 2], [0, 2])], np.linalg.inv(cov))
    assert red.isReduced() and red.nSpecified() == 2
    assert red.unspecified() == [False, True, False]
    assert red.matches([0.0, np.nan, 0.0]) and not red.matches([0.0, 0.0, 0.0])

    # convolve(): (M1^-1 + M2^-1)^-1
    other = slug.Bandwidth(np.diag([1.0, 2.0, 3.0]))
    want = np.linalg.inv(np.linalg.inv(m) + np.diag([1.0, 0.5, 1.0 / 3.0]))
    assert np.allclose(bw.convolve(other).h2Inv(), want)

    # convolveCov(): (M^-1 + 2 C)^-1, with C singular (errors in one dimension only)
    c = np.diag([0.3, 0.0, 0.0])
    assert np.allclose(bw.convolveCov(c).h2Inv(), np.linalg.inv(np.linalg.inv(m) + 2.0 * c))
    with pytest.raises(ValueError):
        bw.convolveCov(-np.eye(3))

    # dist2(): scalar for two points, vectorized otherwise
    a = np.array([0.1, -0.4, 0.7])
    b = np.array([[1.0, 0.0, 0.0], [0.5, 0.5, -0.5]])
    assert bw.dist2(a, b[0]) == pytest.approx((a - b[0]) @ m @ (a - b[0]))
    assert np.allclose(bw.dist2(a, b), [(a - bi) @ m @ (a - bi) for bi in b])

    # BoxBounder brackets the distance to points in a box
    rng = np.random.default_rng(3)
    lo, hi = np.array([-1.0, 0.0, 0.5]), np.array([0.0, 1.0, 1.5])
    pts = lo + (hi - lo) * rng.uniform(size=(2000, 3))
    d2 = bw.dist2(a, pts)
    bounder = bw.boxBounder(a)
    lower, upper = bounder.bounds(lo, hi)
    assert lower == bounder.lower(lo, hi) and upper == bounder.upper(lo, hi)
    assert lower <= d2.min() and upper >= d2.max()


def test_bandwidth_errors():
    """Invalid matrices and mis-sized arguments raise."""
    with pytest.raises(ValueError):
        slug.Bandwidth(np.array([[1.0, 0.5], [0.0, 1.0]]))
    bw = slug.Bandwidth.identity(2)
    with pytest.raises(ValueError):
        bw.dist2([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])
    with pytest.raises(ValueError):
        bw.boxBounder([0.0, 0.0]).lower([0.0], [1.0])
    with pytest.raises(ValueError):
        bw.convolve(slug.Bandwidth.identity(3))


def test_kdtree_reorders_callers_arrays_in_place():
    """KDTree reorders the caller's own arrays, and aux maps them back to the original order."""
    x, _ = make_kde_points(500, 3, 1)
    x_orig = x.copy()
    aux = np.arange(1000, 1500, dtype=np.int64)
    tree = slug.KDTree(x, aux, leafSize=8)
    assert np.shares_memory(tree.x, x) and np.shares_memory(tree.aux, aux)
    assert not np.array_equal(x, x_orig)
    assert np.array_equal(x, x_orig[aux - 1000])
    with pytest.raises(ValueError):
        tree.x[0, 0] = 0.0  # the views are read-only

    # A default aux is the original index
    y, _ = make_kde_points(200, 3, 2)
    y_orig = y.copy()
    tree2 = slug.KDTree(y)
    assert np.array_equal(y, y_orig[tree2.aux])

    # The tree keeps its arrays alive
    del x, aux
    gc.collect()
    assert tree.x.shape == (500, 3)
    idx, _ = tree.neighbors(np.zeros(3), 3)
    assert idx.shape == (3,)


def test_kdtree_structure():
    """Tree accessors and traversal helpers are consistent."""
    x, _ = make_kde_points(300, 2, 3)
    tree = slug.KDTree(x, leafSize=10)
    nodes = tree.nodes()
    root = nodes[slug.KDTree.rootNode]
    assert root.start == 0 and root.count == 300 and root.parent == slug.KDTree.nullNode
    assert tree.nDim() == 2 and tree.leafSize() == 10 and tree.nLeaves() >= 1
    assert slug.KDTree.left(0) == 1 and slug.KDTree.right(0) == 2
    assert slug.KDTree.parent(4) == 1 and slug.KDTree.sibling(3) == 4
    assert slug.KDTree.next(0) == slug.KDTree.nullNode
    assert np.allclose(tree.nodeLo(0), x.min(axis=0)) and np.allclose(tree.nodeHi(0), x.max(axis=0))
    with pytest.raises(IndexError):
        tree.nodeLo(len(nodes))
    # Restricted splits
    tree3 = slug.KDTree(make_kde_points(300, 3, 4)[0], leafSize=10, noSplitDims=[1])
    assert all(n.splitDim != 1 for n in tree3.nodes())


def test_kdtree_neighbors_match_brute_force():
    """neighbors() matches brute force, singly and in batches, with shared and per-point metrics."""
    x, _ = make_kde_points(1000, 3, 5)
    tree = slug.KDTree(x)
    m = kde_test_metric(3)
    bw = slug.Bandwidth(m)
    rng = np.random.default_rng(6)
    q = rng.standard_normal((20, 3))

    def brute(qi, mm):
        d = x - qi
        r2 = np.einsum("ij,jk,ik->i", d, mm, d)
        return np.sort(r2)[:7]

    idx, d2 = tree.neighbors(q[0], 7, bw)
    assert np.allclose(d2, brute(q[0], m))
    assert np.allclose(bw.dist2(q[0], x[idx]), d2)
    idx, d2 = tree.neighbors(q, 7, bw)
    assert idx.shape == (20, 7)
    for i in range(20):
        assert np.allclose(d2[i], brute(q[i], m))
    _, d2e = tree.neighbors(q, 7)
    for i in range(20):
        assert np.allclose(d2e[i], brute(q[i], np.eye(3)))
    bws = [bw if i % 2 else slug.Bandwidth.identity(3) for i in range(20)]
    _, d2m = tree.neighbors(q, 7, bws)
    for i in range(20):
        assert np.allclose(d2m[i], brute(q[i], m if i % 2 else np.eye(3)))
    # More neighbors than points
    idx, _ = slug.KDTree(make_kde_points(5, 3, 7)[0]).neighbors(q[0], 10)
    assert idx.shape == (5,)


def test_kdtree_array_checks():
    """Arrays that cannot be reordered in place without a copy are rejected."""
    x, _ = make_kde_points(50, 2, 8)
    with pytest.raises(TypeError):
        slug.KDTree(x.astype(np.float32))
    with pytest.raises(TypeError):
        slug.KDTree(x.tolist())
    with pytest.raises(ValueError):
        slug.KDTree(np.asfortranarray(x))
    ro = x.copy()
    ro.setflags(write=False)
    with pytest.raises(ValueError):
        slug.KDTree(ro)
    with pytest.raises(TypeError):
        slug.KDTree(x.copy(), np.arange(50, dtype=np.int32))
    with pytest.raises(ValueError):
        slug.KDTree(x.copy(), np.arange(49, dtype=np.int64))
    bad = x.copy()
    bad[3, 1] = np.nan
    with pytest.raises(ValueError):
        slug.KDTree(bad)

    # Arrays that would be reordered in place must not share memory
    buf = np.zeros(150)
    xs = buf.reshape(50, 3)
    with pytest.raises(ValueError, match="share memory"):
        slug.KDTree(xs, buf.view(np.int64)[:50])
    with pytest.raises(ValueError, match="share memory"):
        slug.KernelDensity(xs, buf[100:])


def test_kernel_density_pdf_matches_brute_force():
    """KernelDensity normalizes weights in place, and pdf() matches brute force."""
    x, w = make_kde_points(2000, 3, 9)
    x0, w0 = x.copy(), w.copy()
    kde = slug.KernelDensity(x, w, leafSize=8)
    assert np.shares_memory(kde.w, w)
    assert w.sum() == pytest.approx(1.0) and kde.nodeW(0) == pytest.approx(1.0)
    assert np.allclose(w, (w0 / w0.sum())[kde.aux])
    m = kde_test_metric(3)
    bw = slug.Bandwidth(m)
    rng = np.random.default_rng(10)
    q = 1.5 * rng.standard_normal((10, 3))
    want = np.array([brute_pdf(x0, w0, m, qi) for qi in q])
    got = kde.pdf(q, 1e-3, 0.0, bw)
    assert np.all(np.abs(got - want) <= 1e-3 * got * (1 + 1e-9))
    assert kde.pdf(q[0], 0.0, 0.0, bw) == pytest.approx(want[0], rel=1e-12)
    assert isinstance(kde.pdf(q[0], 1e-3, 0.0), float)

    # NaN coordinates give the marginal: the 2D estimate with the reduced metric
    qn = q.copy()
    qn[:, 2] = np.nan
    red = np.linalg.inv(np.linalg.inv(m)[:2, :2])
    want_n = np.array([brute_pdf(x0[:, :2], w0, red, qi[:2]) for qi in qn])
    assert np.allclose(kde.pdf(qn, 0.0, 0.0, bw), want_n, rtol=1e-10)

    # Per-point bandwidths
    bws = [bw if i % 2 else slug.Bandwidth.identity(3) for i in range(10)]
    want_m = np.array([brute_pdf(x0, w0, m if i % 2 else np.eye(3), qi) for i, qi in enumerate(q)])
    assert np.allclose(kde.pdf(q, 0.0, 0.0, bws), want_m, rtol=1e-10)

    # Default weights are equal
    kde_eq = slug.KernelDensity(make_kde_points(100, 2, 11)[0])
    assert np.allclose(kde_eq.w, 0.01)
    with pytest.raises(ValueError):
        slug.KernelDensity(x0.copy(), -w0)


def test_conditional_density():
    """conditional() reproduces the full estimate, owns its points, and keeps them alive."""
    x, w = make_kde_points(1500, 4, 12)
    kde = slug.KernelDensity(x, w, leafSize=8)
    bw = slug.Bandwidth(kde_test_metric(4))
    x0 = np.array([0.4, np.nan, 0.9, np.nan])
    cd = kde.conditional(x0, 0.0, bandwidth=bw)
    assert cd.dims() == [1, 3]
    marg = kde.pdf(x0, 0.0, 0.0, bw)
    assert cd.marginal() == pytest.approx(marg, rel=1e-10)
    rng = np.random.default_rng(13)
    y = rng.standard_normal((5, 2))
    full = kde.pdf(np.column_stack([np.full(5, 0.4), y[:, 0], np.full(5, 0.9), y[:, 1]]), 0.0, 0.0, bw)
    assert np.allclose(cd.marginal() * cd.pdf(y, 0.0, 0.0), full, rtol=1e-10)

    # Marginalizing dimension 3
    cdm = kde.conditional(np.array([0.4, np.nan, 0.9, 0.0]), 0.0, marginalDims=[3], bandwidth=bw)
    fullm = kde.pdf(np.column_stack([np.full(5, 0.4), y[:, 0], np.full(5, 0.9), np.full(5, np.nan)]),
                    0.0, 0.0, bw)
    assert np.allclose(cdm.marginal() * cdm.pdf(y[:, :1], 0.0, 0.0), fullm, rtol=1e-10)

    # Pruning keeps fewer points; aux is carried over; kde() is a usable view
    pruned = kde.conditional(x0, 1e-2, bandwidth=bw)
    assert 0 < pruned.w.size < cd.w.size
    assert pruned.w.sum() == pytest.approx(1.0)
    assert set(pruned.aux.tolist()) <= set(kde.aux.tolist())
    view = pruned.kde()
    assert isinstance(view, slug.KernelDensityView) and not isinstance(view, slug.KernelDensity)
    assert view.pdf(y[0], 0.0, 0.0, pruned.bandwidth()) == pytest.approx(pruned.pdf(y[0], 0.0, 0.0))
    del pruned
    gc.collect()
    assert view.nDim() == 2 and view.x.shape[1] == 2

    with pytest.raises(ValueError):
        kde.conditional(np.full(4, np.nan), 0.0, bandwidth=bw)
    with pytest.raises(ValueError):
        kde.conditional(x0, 1.0, bandwidth=bw)


def test_kernel_density_batches_with_errors():
    """pdf() and conditional() take per-point measurement errors, and conditional() a batch of points."""
    x, w = make_kde_points(2000, 3, 14)
    x0, w0 = x.copy(), w.copy()
    kde = slug.KernelDensity(x, w, leafSize=8)
    m = kde_test_metric(3)
    bw = slug.Bandwidth(m)
    rng = np.random.default_rng(15)
    q = 1.5 * rng.standard_normal((8, 3))
    err_dims = [2, 0]
    cov = np.stack([np.array([[0.02 * (i + 1), 0.005], [0.005, 0.03]]) for i in range(8)])

    def convolved(c):
        # The errors, in the order errDims gives, embedded in all three dimensions
        full = np.zeros((3, 3))
        full[np.ix_(err_dims, err_dims)] = c
        return np.linalg.inv(np.linalg.inv(m) + 2.0 * full)

    # pdf: per-point errors, against brute force with each point's convolved kernel
    want = np.array([brute_pdf(x0, w0, convolved(c), qi) for qi, c in zip(q, cov, strict=True)])
    assert np.allclose(kde.pdf(q, 0.0, 0.0, bw, errDims=err_dims, errCov=cov), want, rtol=1e-10)
    # One matrix shared by every point, and a single point
    want_shared = np.array([brute_pdf(x0, w0, convolved(cov[0]), qi) for qi in q])
    assert np.allclose(kde.pdf(q, 0.0, 0.0, bw, errDims=err_dims, errCov=cov[0]), want_shared, rtol=1e-10)
    one = kde.pdf(q[3], 0.0, 0.0, bw, errDims=err_dims, errCov=cov[3])
    assert isinstance(one, float) and one == pytest.approx(want[3], rel=1e-10)

    # conditional: a batch gives a list, each as conditioning on its point alone
    q_cond = q.copy()
    q_cond[:, 1] = np.nan
    cds = kde.conditional(q_cond, 0.0, bandwidth=bw)
    assert isinstance(cds, list) and len(cds) == 8
    for qi, cd in zip(q_cond, cds, strict=True):
        single = kde.conditional(qi, 0.0, bandwidth=bw)
        assert cd.dims() == single.dims() == [1]
        assert cd.marginal() == single.marginal()
    # With errors: each is the posterior with that point's convolved kernel,
    # and its marginal the density pdf() gives for the same point and errors
    cds_err = kde.conditional(q_cond, 0.0, bandwidth=bw, errDims=err_dims, errCov=cov)
    marginals = kde.pdf(q_cond, 0.0, 0.0, bw, errDims=err_dims, errCov=cov)
    for i, cd in enumerate(cds_err):
        single = kde.conditional(q_cond[i], 0.0, bandwidth=slug.Bandwidth(convolved(cov[i])))
        assert cd.marginal() == pytest.approx(single.marginal(), rel=1e-10)
        assert cd.marginal() == pytest.approx(marginals[i], rel=1e-10)
    y = rng.standard_normal((5, 1))
    assert np.allclose(cds_err[0].pdf(y, 0.0, 0.0), [cds_err[0].pdf(yi, 0.0, 0.0) for yi in y], rtol=1e-12)

    # Invalid errors
    with pytest.raises(ValueError, match="without errCov"):
        kde.pdf(q, 0.0, 0.0, bw, errDims=err_dims)
    with pytest.raises(ValueError, match="without errCov"):
        kde.conditional(q_cond, 0.0, bandwidth=bw, errDims=err_dims)
    with pytest.raises(ValueError, match="errCov must have shape"):
        kde.pdf(q, 0.0, 0.0, bw, errDims=err_dims, errCov=cov[:5])
    with pytest.raises(ValueError, match="specified"):
        kde.pdf(q_cond, 0.0, 0.0, bw, errDims=[1], errCov=np.eye(1))
    with pytest.raises(ValueError, match="positive semi-definite"):
        kde.pdf(q, 0.0, 0.0, bw, errDims=err_dims, errCov=-cov)
    with pytest.raises(ValueError, match="single Bandwidth"):
        kde.pdf(q, 0.0, 0.0, [bw] * 8, errDims=err_dims, errCov=cov)
    with pytest.raises(ValueError, match="marginalized"):
        kde.conditional(q, 0.0, marginalDims=[0], bandwidth=bw, errDims=err_dims, errCov=cov)


def test_neighbors_counts_and_errors():
    """neighbors() takes one count per point (padding with -1 and NaN) and per-point errors."""
    x, w = make_kde_points(1500, 3, 18)
    kde = slug.KernelDensity(x, w, leafSize=8)
    bw = slug.Bandwidth(kde_test_metric(3))
    rng = np.random.default_rng(19)
    q = rng.standard_normal((5, 3))
    idx, dist2 = kde.neighbors(q, [1, 4, 2, 4, 3], bw)
    assert idx.shape == dist2.shape == (5, 4)
    for i, k in enumerate([1, 4, 2, 4, 3]):
        single_idx, single_d2 = kde.neighbors(q[i], k, bw)
        assert np.array_equal(idx[i, :k], single_idx) and np.array_equal(dist2[i, :k], single_d2)
        assert np.all(idx[i, k:] == -1) and np.all(np.isnan(dist2[i, k:]))
    # Per-point errors: each point's metric convolved with its own
    cov = np.stack([0.02 * (i + 1) * np.eye(2) for i in range(5)])
    idx_e, d2_e = kde.neighbors(q, 3, bw, errDims=[0, 2], errCov=cov)
    for i in range(5):
        full = np.zeros((3, 3))
        full[np.ix_([0, 2], [0, 2])] = cov[i]
        single_idx, single_d2 = kde.neighbors(q[i], 3, bw.convolveCov(full))
        assert np.array_equal(idx_e[i], single_idx) and np.allclose(d2_e[i], single_d2, rtol=1e-12)
    with pytest.raises(ValueError):
        kde.neighbors(q, [1, 2], bw)
    with pytest.raises(ValueError):
        kde.neighbors(q, -1, bw)
    with pytest.raises(ValueError, match="without errCov"):
        kde.neighbors(q, 2, bw, errDims=[0])


def test_percentile():
    """percentile() is within its tolerance in probability of the brute-force marginal distribution."""
    from scipy.special import erfc

    x, w = make_kde_points(2000, 3, 22)
    x0, w0 = x.copy(), w / w.sum()
    kde = slug.KernelDensity(x, w, leafSize=8)
    m = kde_test_metric(3) * 9.0
    bw = slug.Bandwidth(m)
    pcts = np.array([0.5, 16.0, 50.0, 84.0, 99.5])
    for dim in range(3):
        s = np.sqrt(1.0 / np.linalg.inv(m)[dim, dim])
        t = kde.percentile(dim, pcts, 1e-3, 1e-10, bw)
        assert t.shape == (5,) and np.all(np.diff(t) > 0)
        for ti, pct in zip(t, pcts, strict=True):
            p = pct / 100.0
            f = np.sum(w0 * 0.5 * erfc(-s * (ti - x0[:, dim])))
            assert abs(f - p) <= max(1e-10, 1e-3 * min(p, 1.0 - p))
    one = kde.percentile(2, 50.0, bandwidth=bw)
    assert isinstance(one, float)
    assert kde.percentile(2, np.array([[50.0]]), bandwidth=bw).shape == (1, 1)
    # A conditional density's percentiles
    cd = kde.conditional(np.array([0.3, np.nan, np.nan]), 0.0, bandwidth=bw)
    med = cd.percentile(0, 50.0, 0.0, 1e-9)
    s_cd = np.sqrt(1.0 / np.linalg.inv(cd.bandwidth().h2Inv())[0, 0])
    w_cd = cd.w / cd.w.sum()
    assert abs(np.sum(w_cd * 0.5 * erfc(-s_cd * (med - cd.x[:, 0]))) - 0.5) <= 1e-9
    for bad in [0.0, 100.0, -5.0, np.nan]:
        with pytest.raises(ValueError):
            kde.percentile(0, bad, bandwidth=bw)
    with pytest.raises(ValueError):
        kde.percentile(3, 50.0, bandwidth=bw)


def test_marginalize():
    """marginalize() keeps every point and weight in the remaining dimensions, with the reduced metric."""
    x, w = make_kde_points(1500, 4, 20)
    kde = slug.KernelDensity(x, w, leafSize=8)
    bw = slug.Bandwidth(kde_test_metric(4))
    marg = kde.marginalize([1, 3], bandwidth=bw)
    assert isinstance(marg, slug.ConditionalDensity)
    assert marg.dims() == [0, 2] and marg.marginal() == 1.0 and marg.w.size == kde.w.size
    assert np.array_equal(np.sort(marg.aux), np.sort(kde.aux))
    # Coordinates and weights, matched through aux
    order_m = np.argsort(marg.aux)
    order_k = np.argsort(kde.aux)
    assert np.array_equal(marg.x[order_m], kde.x[order_k][:, [0, 2]])
    assert np.allclose(marg.w[order_m], kde.w[order_k], rtol=1e-12)
    rng = np.random.default_rng(21)
    y = rng.standard_normal((5, 2))
    full = np.column_stack([y[:, 0], np.full(5, np.nan), y[:, 1], np.full(5, np.nan)])
    assert np.allclose(marg.pdf(y, 0.0, 0.0), kde.pdf(full, 0.0, 0.0, bw), rtol=1e-10)
    for bad in [[4], [1, 1], [0, 1, 2, 3]]:
        with pytest.raises(ValueError):
            kde.marginalize(bad, bandwidth=bw)


def test_conditional_sample():
    """conditionalSample() returns conditional()'s points and weights, from which it can be rebuilt."""
    x, w = make_kde_points(2000, 3, 16)
    kde = slug.KernelDensity(x, w, leafSize=8)
    m = kde_test_metric(3)
    bw = slug.Bandwidth(m)
    x0 = np.array([0.3, np.nan, -0.5])
    pts, wts, aux = kde.conditionalSample(x0, 1e-2, bandwidth=bw)
    cd = kde.conditional(x0, 1e-2, bandwidth=bw)
    assert pts.shape == (cd.w.size, 1) and wts.shape == (cd.w.size,) and aux.shape == (cd.w.size,)
    assert aux.dtype == np.int64
    assert np.array_equal(np.sort(pts[:, 0]), np.sort(cd.x[:, 0]))
    # Each point's aux label is the conditional estimate's for the same point
    assert dict(zip(aux.tolist(), pts[:, 0].tolist(), strict=True)) == \
        dict(zip(cd.aux.tolist(), cd.x[:, 0].tolist(), strict=True))
    assert np.all(np.diff(wts) >= 0.0)
    # Rebuilt with the conditional metric, it is the conditional estimate
    rebuilt = slug.KernelDensity(pts.copy(), wts.copy(), aux.copy())
    y = np.array([[-1.0], [0.0], [0.7]])
    assert np.allclose(rebuilt.pdf(y, 0.0, 0.0, cd.bandwidth()), cd.pdf(y, 0.0, 0.0), rtol=1e-12)
    # The weights' sum times the fixed dimensions' normalization is the marginal
    s = np.linalg.inv(np.linalg.inv(m)[np.ix_([0, 2], [0, 2])])
    assert wts.sum() * np.sqrt(np.linalg.det(s)) / np.pi == pytest.approx(cd.marginal(), rel=1e-10)

    # A batch, with per-point errors: a list of tuples, each as for its point alone
    q = np.array([[0.3, np.nan, -0.5], [-0.6, np.nan, 0.2], [1.0, np.nan, 0.8]])
    cov = np.stack([0.01 * (i + 1) * np.eye(2) for i in range(3)])
    batch = kde.conditionalSample(q, 1e-2, bandwidth=bw, errDims=[0, 2], errCov=cov)
    assert isinstance(batch, list) and len(batch) == 3
    for i, (bp, bw_i, ba) in enumerate(batch):
        full = np.zeros((3, 3))
        full[np.ix_([0, 2], [0, 2])] = cov[i]
        alone_p, alone_w, alone_a = kde.conditionalSample(q[i], 1e-2, bandwidth=bw.convolveCov(full))
        assert np.array_equal(bp, alone_p) and np.array_equal(bw_i, alone_w) and np.array_equal(ba, alone_a)
    with pytest.raises(ValueError):
        kde.conditionalSample(np.full(3, np.nan), bandwidth=bw)



def brute_conditional_limits(kde, m, x0, marginal_dims, limits):
    """
    Conditional weights and points with limits, by brute force.

    Parameters
    ----------
    kde : KernelDensity
        The estimate.
    m : numpy.ndarray
        Its full inverse squared bandwidth matrix.
    x0 : numpy.ndarray
        The point conditioned on, NaN in the kept dimensions.
    marginal_dims : list of int
        Dimensions marginalized over.
    limits : numpy.ndarray of int
        Each dimension's limit: -1 lower, +1 upper, 0 exact.

    Returns
    -------
    dict
        For each point with non-zero weight, keyed by its aux label: its
        conditional weight w' and its position y' in the kept dimensions.
    """
    ndim = kde.nDim()
    g = list(marginal_dims)
    f = [d for d in range(ndim) if d not in g and not np.isnan(x0[d])]
    r = [d for d in range(ndim) if d not in g and np.isnan(x0[d])]
    a_dims = f + r
    mp = m[np.ix_(a_dims, a_dims)]
    if g:
        mp = mp - m[np.ix_(a_dims, g)] @ np.linalg.inv(m[np.ix_(g, g)]) @ m[np.ix_(g, a_dims)]
    nf = len(f)
    k = np.linalg.solve(mp[nf:, nf:], mp[nf:, :nf])
    s = mp[:nf, :nf] - mp[:nf, nf:] @ k
    xf = kde.x[:, f].copy()
    for j, d in enumerate(f):
        if limits[d] < 0:
            xf[:, j] = np.minimum(xf[:, j], x0[d])
        elif limits[d] > 0:
            xf[:, j] = np.maximum(xf[:, j], x0[d])
    a = xf - x0[f]
    w = kde.w * np.exp(-np.einsum("ij,jk,ik->i", a, s, a))
    y = kde.x[:, r] + a @ k.T
    return {int(lab): (wi, yi) for lab, wi, yi in zip(kde.aux, w, y, strict=True) if wi > 0.0}


def test_conditional_limits():
    """limitDims makes fixed values lower (-1) or upper (+1) limits, matching brute force."""
    x, w = make_kde_points(1500, 4, 23)
    kde = slug.KernelDensity(x, w, leafSize=8)
    nan = np.nan
    for m in (kde_test_metric(4), np.diag([2.0, 4.0, 1.0, 3.0])):
        bw = slug.Bandwidth(m)
        for x0, marg, lim in [(np.array([0.5, nan, -0.3, nan]), [], np.array([-1, 0, 1, 0])),
                              (np.array([0.5, nan, -0.3, 0.0]), [3], np.array([1, 0, -1, 0])),
                              (np.array([-1.0, nan, 0.4, 0.7]), [], np.array([0, 0, -1, 1]))]:
            want = brute_conditional_limits(kde, m, x0, marg, lim)
            pts, wts, aux = kde.conditionalSample(x0, 0.0, marg, bandwidth=bw, limitDims=lim)
            assert sorted(aux.tolist()) == sorted(want)
            for p_i, w_i, a_i in zip(pts, wts, aux, strict=True):
                ww, wy = want[int(a_i)]
                assert w_i == pytest.approx(ww, rel=1e-12)
                assert np.allclose(p_i, wy, rtol=0.0, atol=1e-12)
            # conditional() keeps the same points, its marginal the weights'
            # sum times the fixed dimensions' normalization, and a KDE
            # rebuilt from the sample is the conditional estimate
            cd = kde.conditional(x0, 0.0, marg, bandwidth=bw, limitDims=lim)
            fixed = [d for d in range(4) if d not in marg and not np.isnan(x0[d])]
            s = np.linalg.inv(np.linalg.inv(m)[np.ix_(fixed, fixed)])
            norm = np.sqrt(np.linalg.det(s)) / np.pi ** (0.5 * len(fixed))
            assert cd.marginal() == pytest.approx(wts.sum() * norm, rel=1e-10)
            rebuilt = slug.KernelDensity(pts.copy(), wts.copy(), aux.copy())
            y = np.column_stack([np.linspace(-2.0, 2.0, 5)] * pts.shape[1])
            assert np.allclose(rebuilt.pdf(y, 0.0, 0.0, cd.bandwidth()), cd.pdf(y, 0.0, 0.0), rtol=1e-10)

    # None, omitted, all zeros, and limits only on unfixed dimensions are the same
    bw = slug.Bandwidth(kde_test_metric(4))
    x0 = np.array([0.5, nan, -0.3, 0.0])
    plain = kde.conditionalSample(x0, 1e-2, [3], bandwidth=bw)
    for lim in (None, [0, 0, 0, 0], np.array([0, 1, 0, -1], dtype=np.int32)):
        same = kde.conditionalSample(x0, 1e-2, [3], bandwidth=bw, limitDims=lim)
        assert all(np.array_equal(a, b) for a, b in zip(plain, same, strict=True))

    # A batch: limits shared by every point, or one row per point, each
    # as for its point alone, with and without errors
    q = np.array([[0.5, nan, -0.3, 0.0], [-0.6, nan, 0.2, 0.0], [1.0, nan, 0.8, 0.0]])
    per_point = np.array([[-1, 0, 1, 0], [0, 0, -1, 0], [1, 0, 0, 0]])
    cov = np.stack([0.01 * (i + 1) * np.eye(2) for i in range(3)])
    for lim in (np.array([-1, 0, 1, 0]), per_point):
        batch = kde.conditionalSample(q, 1e-2, [3], bandwidth=bw, limitDims=lim)
        batch_err = kde.conditionalSample(q, 1e-2, [3], bandwidth=bw, errDims=[0, 2], errCov=cov, limitDims=lim)
        cds = kde.conditional(q, 1e-2, [3], bandwidth=bw, limitDims=lim)
        for i in range(3):
            lim_i = lim if lim.ndim == 1 else lim[i]
            alone = kde.conditionalSample(q[i], 1e-2, [3], bandwidth=bw, limitDims=lim_i)
            full = np.zeros((4, 4))
            full[np.ix_([0, 2], [0, 2])] = cov[i]
            alone_err = kde.conditionalSample(q[i], 1e-2, [3], bandwidth=bw.convolveCov(full), limitDims=lim_i)
            assert all(np.array_equal(a, b) for a, b in zip(batch[i], alone, strict=True))
            assert all(np.array_equal(a, b) for a, b in zip(batch_err[i], alone_err, strict=True))
            assert cds[i].marginal() == kde.conditional(q[i], 1e-2, [3], bandwidth=bw, limitDims=lim_i).marginal()

    # Invalid limitDims
    for bad in ([-1, 0, 1], [2, 0, 0, 0], [0, -2, 0, 0], np.zeros((3, 4), dtype=int)):
        with pytest.raises(ValueError, match="limitDims"):
            kde.conditional(x0, limitDims=bad)
        with pytest.raises(ValueError, match="limitDims"):
            kde.conditionalSample(x0, limitDims=bad)
    with pytest.raises(ValueError, match="limitDims"):
        kde.conditional(q, limitDims=np.zeros((2, 4), dtype=int))  # wrong number of rows
    for bad in ([0.0, 0.5, 0.0, 0.0], np.array([0.0, -1.0, 0.0, 1.0])):
        with pytest.raises(TypeError, match="limitDims"):
            kde.conditional(x0, limitDims=bad)
    # Unsigned values that would wrap to -1 as int64 are rejected, and
    # valid unsigned ones accepted
    with pytest.raises(ValueError, match="limitDims"):
        kde.conditional(x0, limitDims=np.array([2**64 - 1, 0, 0, 0], dtype=np.uint64))
    same = kde.conditionalSample(x0, 1e-2, [3], bandwidth=bw, limitDims=np.array([0, 1, 0, 1], dtype=np.uint8))
    assert all(np.array_equal(a, b) for a, b in zip(plain, same, strict=True))
    # Shared limits are checked even for an empty batch, which is otherwise valid
    empty = np.empty((0, 4))
    assert kde.conditionalSample(empty, limitDims=[0, 0, 1, 0]) == []
    with pytest.raises(ValueError, match="limitDims"):
        kde.conditionalSample(empty, limitDims=[2, 0, 0, 0])


def test_neighbors_limits():
    """neighbors() with limitDims measures distances to points clamped to the limits, matching brute force."""
    nan = np.nan
    x, w = make_kde_points(1200, 4, 29)
    m = kde_test_metric(4)
    bw = slug.Bandwidth(m)
    tree = slug.KDTree(x)
    kde = slug.KernelDensity(x.copy(), w, leafSize=8)

    def brute(pts, qi, lim, mm, k):
        spec = ~np.isnan(qi)
        c = pts.copy()
        for d in np.flatnonzero(spec):
            if lim[d] < 0:
                c[:, d] = np.minimum(c[:, d], qi[d])
            elif lim[d] > 0:
                c[:, d] = np.maximum(c[:, d], qi[d])
        mr = np.linalg.inv(np.linalg.inv(mm)[np.ix_(spec, spec)])
        dd = c[:, spec] - qi[spec]
        return np.sort(np.einsum("ij,jk,ik->i", dd, mr, dd))[:k]

    rng = np.random.default_rng(30)
    q = rng.standard_normal((6, 4))
    q[3, 1] = nan
    lims = np.array([[-1, 0, 1, 0], [1, 1, 0, -1], [0, 0, 0, 0], [-1, 1, -1, 1], [-1, -1, -1, -1], [0, 0, 1, 0]])
    for obj, pts in ((tree, tree.x), (kde, kde.x)):
        for i in range(6):
            _, d2 = obj.neighbors(q[i], 9, bw, limitDims=lims[i])
            assert np.allclose(d2, brute(pts, q[i], lims[i], m, 9), rtol=1e-12, atol=1e-14)
        # A batch: one row of limits per point, or one shared by every point
        _, d2 = obj.neighbors(q, 9, bw, limitDims=lims)
        _, d2e = obj.neighbors(q, 9, limitDims=lims[0])
        for i in range(6):
            assert np.allclose(d2[i], brute(pts, q[i], lims[i], m, 9), rtol=1e-12, atol=1e-14)
            assert np.allclose(d2e[i], brute(pts, q[i], lims[0], np.eye(4), 9), rtol=1e-12, atol=1e-14)
        # With errors: each point's metric is convolved, then the points clamped
        cov = np.stack([0.02 * (i + 1) * np.eye(2) for i in range(6)])
        q_err = q.copy()
        q_err[3, 1] = 0.0
        _, d2c = obj.neighbors(q_err, 5, bw, errDims=[0, 2], errCov=cov, limitDims=lims)
        for i in range(6):
            full = np.zeros((4, 4))
            full[np.ix_([0, 2], [0, 2])] = cov[i]
            _, alone = obj.neighbors(q_err[i], 5, bw.convolveCov(full), limitDims=lims[i])
            assert np.allclose(d2c[i], alone, rtol=1e-10)
        # Lower limits below every point make every distance zero
        below = pts.min(axis=0) - 1.0
        _, d2z = obj.neighbors(below, 25, bw, limitDims=[-1, -1, -1, -1])
        assert np.array_equal(d2z, np.zeros(25))
        # None and all zeros are the same as no limits; a limit on a NaN
        # dimension has no effect
        plain = obj.neighbors(q[3], 9, bw)
        for lim in (None, [0, 0, 0, 0], [0, 1, 0, 0]):
            same = obj.neighbors(q[3], 9, bw, limitDims=lim)
            assert all(np.array_equal(a, b) for a, b in zip(plain, same, strict=True))
        # Invalid limitDims
        for bad in ([-1, 0, 1], [2, 0, 0, 0], np.zeros((3, 4), dtype=int)):
            with pytest.raises(ValueError, match="limitDims"):
                obj.neighbors(q[0], 3, bw, limitDims=bad)
        with pytest.raises(ValueError, match="limitDims"):
            obj.neighbors(q, 3, bw, limitDims=np.zeros((2, 4), dtype=int))
        with pytest.raises(TypeError, match="limitDims"):
            obj.neighbors(q[0], 3, bw, limitDims=[0.0, 1.0, 0.0, 0.0])
        # A limit at an infinite value is rejected (it would give NaN
        # distances); an infinite value that is not a limit is not
        q_inf = q[0].copy()
        q_inf[1] = -np.inf
        with pytest.raises(ValueError, match="finite"):
            obj.neighbors(q_inf, 3, bw, limitDims=[0, -1, 0, 0])
        obj.neighbors(q_inf, 3, bw, limitDims=[1, 0, 0, 0])
    with pytest.raises(ValueError, match="finite"):
        kde.conditional(np.array([np.inf, nan, 0.0, nan]), 0.0, bandwidth=bw, limitDims=[1, 0, 0, 0])


def test_get_file_path(tmp_path, monkeypatch):
    """getFilePath searches the working directory, SLUG_DIR, and SLUG_DATA_PATH, in that order."""
    # Found relative to the working directory, and with a prefix in the source tree
    assert slug.getFilePath(__file__) == pathlib.Path(__file__)
    imf = slug.getFilePath("chabrier.toml", "data/imfs")
    assert imf is not None and imf.name == "chabrier.toml" and imf.parent.name == "imfs"
    assert slug.getFilePath("no_such_file_anywhere.h5", "data/cluster_slug") is None

    # SLUG_DIR, then each SLUG_DATA_PATH directory, ahead of the source tree
    slug_dir = tmp_path / "slug_dir"
    first = tmp_path / "first"
    second = tmp_path / "second"
    for d in (slug_dir, first, second):
        (d / "data" / "imfs").mkdir(parents=True)
    (second / "data" / "imfs" / "test_only.toml").write_text("x = 1\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SLUG_DIR", str(slug_dir))
    monkeypatch.setenv("SLUG_DATA_PATH", os.pathsep.join([str(first), str(second)]))
    assert slug.getFilePath("test_only.toml", "data/imfs") == second / "data" / "imfs" / "test_only.toml"
    (first / "data" / "imfs" / "test_only.toml").write_text("x = 2\n")
    assert slug.getFilePath("test_only.toml", "data/imfs") == first / "data" / "imfs" / "test_only.toml"
    (slug_dir / "data" / "imfs" / "chabrier.toml").write_text("x = 3\n")
    assert slug.getFilePath("chabrier.toml", "data/imfs") == slug_dir / "data" / "imfs" / "chabrier.toml"
    # A file in the working directory comes first of all
    (tmp_path / "chabrier.toml").write_text("x = 4\n")
    assert slug.getFilePath("chabrier.toml", "data/imfs") == pathlib.Path("chabrier.toml")
