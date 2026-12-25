/**
 * @file testSpecsynLibWR.cpp
 * @author Mark Krumholz
 * @brief Unit tests for the SpecsynLibWR class.
 * @details
 * This file contains end-to-end unit tests for SpecsynLibWR::spec,
 * against the small POWR_test.h5/spectra.toml fixture stored under
 * tests/specsyn/assets. That fixture is entirely synthetic (not real
 * PoWR data, which is far too large to store in the repository): it
 * has two [Fe/H] groups (-1.0 and 0.0), each with a (log_teff, log_rt)
 * grid of exactly {4.6, 4.8} x {0.5, 1.0}, every one of whose 4 grid
 * points holds the same Gaussian SED (centered at 5000 Angstrom) and
 * the same logl = 5.5 and dinf = 1.0 -- see
 * data/tools/spectra/make_powr_test_fixture.py for exactly how it was built.
 * Sharing one SED and logl across every point removes any dependence
 * on the interpolation weights themselves from the expected result,
 * isolating what these tests actually care about: that spec() derives
 * a (FeH, logRt, logTeff) point that lands inside this small grid for
 * a plausible WNE star, classifies WRType and out-of-range feh/logTeff
 * as out of bounds, clamps an out-of-range logRt into the grid rather
 * than rejecting it, and rescales the result to the star's own
 * luminosity rather than the grid point's. The three POWR_WNL_H20/H40/
 * H60_test.h5 fixtures share this same grid shape but each has its own
 * distinct SED center (see make_powr_test_fixture.py), letting
 * testSpecWNLSuccess confirm a WNL star's own hSurf-derived H-bucket
 * (see getWRType) actually selects that bucket's own file.
 * @date 2026-07-23
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#include "../../src/feedback/FeedbackCommons.hpp"
#include "../../src/feedback/Winds.hpp"
#include "../../src/io/SimControls.hpp"
#include "../../src/specsyn/SpecsynLibWR.hpp"
#include "../../src/tracks/TrackCommons.hpp"
#include "../../src/utils/Constants.hpp"
#include "../../src/utils/MiscUtils.hpp"
#include "testSpecsynLibWR.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace
{
    const std::string registryName = "tests/specsyn/assets/spectra.toml";
    const std::string spectraName = "POWR_WNE_test";
    const std::string wnlH20SpectraName = "POWR_WNL_H20_test";
    const std::string wnlH40SpectraName = "POWR_WNL_H40_test";
    const std::string wnlH60SpectraName = "POWR_WNL_H60_test";
    constexpr double solarLuminosity = utils::Lsun;

    // Build a SimControls whose winds() uses the given WR wind model
    // (see feedback::Winds::vWindWR()). SimControls is neither copyable
    // nor movable, and a Winds holds a live reference back to it, so
    // each one is built in place, as a function-local static, rather
    // than returned by value.
    template <feedback::WRwindModel Model>
    auto controlsWithWinds() -> const io::SimControls&
    {
        static io::SimControls controls;
        if (controls.winds() == nullptr)
        {
            controls.setWRWindModel(Model);
            controls.setWinds(std::make_unique<feedback::Winds>(controls));
        }
        return controls;
    }

    // Every SpecsynLibWR constructor call in this file now needs an
    // explicit controls argument -- see testSpecsynLib.cpp's own
    // identical comment on testControls for why. Uses
    // WRwindModel::lOverc_, the single-scattering wind velocity
    // (mdot * vWind = L / c) that every logRt derivation quoted in this
    // file's own tests (and data/tools/spectra/make_powr_test_fixture.py's
    // own derivation notes) assumes -- see testRawLogRtWindModels() for
    // the other models.
    const io::SimControls& testControls = controlsWithWinds<feedback::WRwindModel::lOverc_>();

    // Expected raw log10(R_t) for a star under WRwindModel::lOverc_
    // with dinf = 1, following the same Todt et al. (2015) eq. 2 as
    // SpecsynLibWR::computeRawLogRt(): R from L and Teff by the
    // Stefan-Boltzmann law, and v = L / (mdot c). Built from utils's own
    // constants rather than hard-coded, so that the expected value
    // tracks whichever GSL slug was built against (utils::Msun and
    // utils::sigmaSB both come from GSL, and GSL 2.9 changed several of
    // its cgs constants from 2.8's).
    auto expectedLogRtLOverC(const double logL, const double logTeff, const double mdot) -> double
    {
        constexpr double pi = std::numbers::pi_v<double>;
        constexpr double vWindNorm = 2500.0e5; // 2500 km/s, in cm/s
        constexpr double mdotNorm = 1.0e-4;    // Msun/yr
        const double lumCgs = std::pow(10.0, logL) * utils::Lsun; // erg/s
        const double teff = std::pow(10.0, logTeff);               // K
        const double teff4 = teff * teff * teff * teff;
        const double rStarRsun =
            std::sqrt(lumCgs / (4.0 * pi * utils::sigmaSB * teff4)) / utils::Rsun;
        const double vWind = lumCgs / (mdot * utils::Msun / utils::yr * utils::c); // cm/s
        const double ratio = (vWind / vWindNorm) / (mdot / mdotNorm);
        return std::log10(rStarRsun * std::pow(ratio, 2.0 / 3.0));
    }

    /**
     * @brief Build a StarData for a Wolf-Rayet star
     * @details
     * heSurf, cSurf, and nSurf default to values that classify as
     * WRType::WNE (heSurf > 0.9, cSurf < nSurf) via getWRType,
     * matching POWR_WNE_test's own type_. hSurf defaults to 0.0
     * (WRType::WNLH20's own range), which only matters for a star
     * whose heSurf/logTeff otherwise puts it in one of the WNL
     * subtypes.
     */
    auto makeWRStarData(
        const double mass,
        const double logL,
        const double logTeff,
        const double mdot,
        const double heSurf = 0.98,
        const double cSurf = 0.0,
        const double nSurf = 0.01,
        const double hSurf = 0.0) -> specsyn::Specsyn::StarData
    {
        specsyn::Specsyn::StarData props{};
        props.at(static_cast<std::size_t>(tracks::FieldIdx::mass)) = mass;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::mdot)) = mdot;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::logL)) = logL;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::logTe)) = logTeff;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::heSurf)) = heSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::cSurf)) = cSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::nSurf)) = nSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::hSurf)) = hSurf;
        return props;
    }
} // namespace

// Check that spec() successfully interpolates a spectrum for a
// plausible WNE star (M = 20 Msun, L = 10^5.7 Lsun, Teff = 10^4.7 K,
// Mdot = 3e-5 Msun/yr) that works out (see
// data/tools/spectra/make_powr_test_fixture.py's own derivation notes) to
// logRt ~= 0.74, comfortably inside POWR_WNE_test's [0.5, 1.0] log_rt
// range; logTeff = 4.7 and feh = -0.5 similarly fall strictly between
// this fixture's grid points, so this exercises genuine (non-
// degenerate) trilinear interpolation along all three axes at once.
static auto testSpecWNESuccess() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.7, 4.7, 3e-5);

    std::vector<double> result;
    try
    {
        result = lib.spec(props, -0.5);
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: unexpected exception from spec() "
            "for an in-bounds WNE star: " << e.what() << "\n";
        return 1;
    }

    if (result.size() != lib.wl().size())
    {
        std::cerr << "testSpecsynLibWR: spec() returned " << result.size()
            << " values, expected " << lib.wl().size() << "\n";
        return 1;
    }

    // As with SpecsynLibNoWind's own tests, there is no independently-
    // computed expected spectrum to check against, so this is a sanity
    // check only: the peak of wl * spec(wl) should be within a few
    // orders of magnitude of the star's own luminosity (10^5.7 Lsun) --
    // not the fixture's own logl = 5.5, which spec() must rescale away.
    constexpr double starLuminosity = 501187.23362727246 * solarLuminosity; // 10^5.7 Lsun
    double maxWlSpec = 0.0;
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        maxWlSpec = std::max(maxWlSpec, result.at(i) * lib.wl().at(i));
    }
    if (maxWlSpec < 1e-3 * starLuminosity || maxWlSpec > 1e3 * starLuminosity)
    {
        std::cerr << "testSpecsynLibWR: max(wl * spec) = " << maxWlSpec
            << " erg/s is unreasonably far from the test star's own "
            "luminosity = " << starLuminosity << " erg/s\n";
        return 1;
    }

    return 0;
}

// Check that spec() treats a WRType mismatch as out of bounds: a star
// with heSurf = 0.2 (below the 0.4 threshold in getWRType) and
// logTeff = 4.0 (below getWRType's log10(50000) None/WNL boundary, so
// it isn't instead pulled into WRType::WNL for being hot enough to
// look WC/WO-like -- see getWRType's own comment) classifies as
// WRType::None, which can never match POWR_WNE_test's own
// WRType::WNE, regardless of any other property
static auto testSpecTypeMismatchThrow() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.7, 4.0, 3e-5, 0.2);

    try
    {
        [[maybe_unused]] const auto result = lib.spec(props, -0.5);
        std::cerr << "testSpecsynLibWR: expected spec() to throw for a "
            "WRType-mismatched star under OOBPolicy::raise, but it did not\n";
        return 1;
    }
    catch (const std::runtime_error&) { /* this is the expected outcome */ }

    return 0;
}

// Check that spec() silently returns an empty spectrum for the same
// WRType-mismatched star when instantiated with OOBPolicy::silent instead
static auto testSpecTypeMismatchSilent() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::silent> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.7, 4.0, 3e-5, 0.2);

    std::vector<double> result;
    try
    {
        result = lib.spec(props, -0.5);
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: unexpected exception from spec() "
            "under OOBPolicy::silent: " << e.what() << "\n";
        return 1;
    }

    if (!result.empty())
    {
        std::cerr << "testSpecsynLibWR: expected spec() to return an empty "
            "spectrum for a WRType-mismatched star under OOBPolicy::silent, "
            "got " << result.size() << " values\n";
        return 1;
    }

    return 0;
}

// Check that spec() clamps a derived logRt outside the grid to the
// grid's own edge, rather than treating it as out of bounds. M = 20
// Msun, L = 10^5.0 Lsun, Teff = 10^4.7 K, Mdot = 1e-4 Msun/yr works out
// to logRt ~= -0.77 (see data/tools/spectra/make_powr_test_fixture.py's own
// derivation notes), well outside POWR_WNE_test's [0.5, 1.0] log_rt
// range -- logRt is a single-scattering (mdot * vWind = L / c)
// estimate that a handful of real high-mdot/L Wolf-Rayet points push
// out of range this way (see SpecsynLibWR::spec()'s own comment on
// this), so this case is expected to occur for genuine stars and
// should still produce a spectrum rather than an out-of-bounds result.
static auto testSpecLogRtClamped() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.0, 4.7, 1e-4);

    std::vector<double> result;
    try
    {
        result = lib.spec(props, -0.5);
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: unexpected exception from spec() "
            "for a star whose logRt should be clamped into range: " <<
            e.what() << "\n";
        return 1;
    }

    if (result.size() != lib.wl().size())
    {
        std::cerr << "testSpecsynLibWR: spec() returned " << result.size()
            << " values, expected " << lib.wl().size() << "\n";
        return 1;
    }

    constexpr double starLuminosity = 1e5 * solarLuminosity; // 10^5.0 Lsun
    double maxWlSpec = 0.0;
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        maxWlSpec = std::max(maxWlSpec, result.at(i) * lib.wl().at(i));
    }
    if (maxWlSpec < 1e-3 * starLuminosity || maxWlSpec > 1e3 * starLuminosity)
    {
        std::cerr << "testSpecsynLibWR: max(wl * spec) = " << maxWlSpec
            << " erg/s is unreasonably far from the test star's own "
            "luminosity = " << starLuminosity << " erg/s\n";
        return 1;
    }

    return 0;
}

// Check that spec() still treats a derived logTeff outside the grid as
// out of bounds -- unlike logRt, logTeff is not clamped, since the
// crude-wind-velocity issue that motivates clamping logRt does not
// apply to it. Teff = 10^6.0 K falls well outside POWR_WNE_test's
// {4.6, 4.8} log_teff grid.
static auto testSpecTeffGridBoundsThrow() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.0, 6.0, 1e-4);

    try
    {
        [[maybe_unused]] const auto result = lib.spec(props, -0.5);
        std::cerr << "testSpecsynLibWR: expected spec() to throw for a star "
            "whose logTeff falls outside the grid under OOBPolicy::raise, "
            "but it did not\n";
        return 1;
    }
    catch (const std::runtime_error&) { /* this is the expected outcome */ }

    return 0;
}

// Check that spec() silently returns an empty spectrum for the same
// out-of-grid-range star when instantiated with OOBPolicy::silent instead
static auto testSpecTeffGridBoundsSilent() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::silent> lib(
        spectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.0, 6.0, 1e-4);

    std::vector<double> result;
    try
    {
        result = lib.spec(props, -0.5);
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: unexpected exception from spec() "
            "under OOBPolicy::silent: " << e.what() << "\n";
        return 1;
    }

    if (!result.empty())
    {
        std::cerr << "testSpecsynLibWR: expected spec() to return an empty "
            "spectrum for an out-of-grid-range star under OOBPolicy::silent, "
            "got " << result.size() << " values\n";
        return 1;
    }

    return 0;
}

// Check that spec() successfully interpolates a spectrum for a
// plausible WNL star of a given H-bucket (same mass/L/Teff/Mdot as
// testSpecWNESuccess; heSurf = 0.7 puts it in a WNL subtype, and
// hSurf -- via getWRType's own H20/H40/H60 subdivision -- selects
// which one), loading from that bucket's own POWR_WNL_H*_test
// fixture. Beyond the same in-range/luminosity sanity checks as
// testSpecWNESuccess, this also checks that the peak of wl * spec(wl)
// actually lands near that bucket's own fixture SED center (each of
// the three POWR_WNL_H*_test fixtures has a different one -- see
// data/tools/spectra/make_powr_test_fixture.py), confirming spec() loaded the
// H-bucket file matching this star's own hSurf, not some other one.
static auto testSpecWNLSuccess(
    const std::string& wnlSpectraName, const double hSurf,
    const double expectedPeakWl, const std::string& label) -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        wnlSpectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.7, 4.7, 3e-5, 0.7, 0.0, 0.01, hSurf);

    std::vector<double> result;
    try
    {
        result = lib.spec(props, -0.5);
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: unexpected exception from spec() "
            "for an in-bounds " << label << " star: " << e.what() << "\n";
        return 1;
    }

    if (result.size() != lib.wl().size())
    {
        std::cerr << "testSpecsynLibWR: spec() returned " << result.size()
            << " values, expected " << lib.wl().size() << "\n";
        return 1;
    }

    constexpr double starLuminosity = 501187.23362727246 * solarLuminosity; // 10^5.7 Lsun
    double maxWlSpec = 0.0;
    double peakWl = 0.0;
    for (std::size_t i = 0; i < result.size(); ++i)
    {
        const double wl = lib.wl().at(i);
        const double wlSpec = result.at(i) * wl;
        if (wlSpec > maxWlSpec)
        {
            maxWlSpec = wlSpec;
            peakWl = wl;
        }
    }
    if (maxWlSpec < 1e-3 * starLuminosity || maxWlSpec > 1e3 * starLuminosity)
    {
        std::cerr << "testSpecsynLibWR: " << label << ": max(wl * spec) = " <<
            maxWlSpec << " erg/s is unreasonably far from the test star's "
            "own luminosity = " << starLuminosity << " erg/s\n";
        return 1;
    }
    if (std::abs(peakWl - expectedPeakWl) > 2000.0)
    {
        std::cerr << "testSpecsynLibWR: " << label << ": peak of wl * spec() "
            "is at " << peakWl << " Angstrom, expected near " <<
            expectedPeakWl << " Angstrom -- did spec() load the wrong "
            "H-bucket fixture?\n";
        return 1;
    }

    return 0;
}

// Check that spec() treats a WRType mismatch as out of bounds for a
// WNL library too: a star with heSurf = 0.2 and logTeff = 4.0 (see
// testSpecTypeMismatchThrow's own comment for why logTeff must be
// below getWRType's log10(50000) None/WNL boundary here) classifies
// as WRType::None, which can never match wnlSpectraName's own
// WRType::WNLH20/WNLH40/WNLH60, regardless of any other property
static auto testSpecWNLTypeMismatchThrow(const std::string& wnlSpectraName) -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        wnlSpectraName, -3.0, 1.0, registryName, {}, testControls);

    const auto props = makeWRStarData(20.0, 5.7, 4.0, 3e-5, 0.2);

    try
    {
        [[maybe_unused]] const auto result = lib.spec(props, -0.5);
        std::cerr << "testSpecsynLibWR: expected spec() to throw for a "
            "WRType-mismatched star under OOBPolicy::raise, but it did not\n";
        return 1;
    }
    catch (const std::runtime_error&) { /* this is the expected outcome */ }

    return 0;
}

// Check getWRType's WNL surface-H subdivision directly, at and around
// its 0.3/0.5 boundaries (see its own doc comment): hSurf < 0.3 gives
// WRType::WNLH20, hSurf in [0.3, 0.5] gives WRType::WNLH40, and
// hSurf > 0.5 gives WRType::WNLH60. heSurf = 0.7 and logTeff = 4.7
// (comfortably inside the WNL heSurf/logTeff window, unrelated to
// hSurf) are held fixed throughout, so only hSurf varies. wnlRanges
// below stands in for what SpecsynLibChained would normally compute
// from every chained WNL library's own logTeff() -- {4.6, 4.8} is the
// actual log_teff range shared by every POWR_WNL_H*_test fixture (see
// this file's own top-level comment), so this exercises the same gate
// getWRType applies in real use, not a no-op stand-in.
static auto testGetWRTypeWNLHBuckets() -> int
{
    using WRType = specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::WRType;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN(); // no normal-grid ceiling known
    const std::array<std::pair<double, WRType>, 6> cases = {{
        { 0.0,  WRType::WNLH20 },
        { 0.29, WRType::WNLH20 },
        { 0.3,  WRType::WNLH40 },
        { 0.5,  WRType::WNLH40 },
        { 0.51, WRType::WNLH60 },
        { 1.0,  WRType::WNLH60 },
    }};
    const std::array<std::pair<double, double>, 3> wnlRanges = {{
        { 4.6, 4.8 }, { 4.6, 4.8 }, { 4.6, 4.8 },
    }};

    int result = 0;
    for (const auto& [hSurf, expected] : cases)
    {
        const auto props = makeWRStarData(20.0, 5.7, 4.7, 3e-5, 0.7, 0.0, 0.01, hSurf);
        const auto actual =
            specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::getWRType(props, wnlRanges, nan);
        if (actual != expected)
        {
            std::cerr << "testSpecsynLibWR: getWRType(hSurf = " << hSurf
                << ") returned the wrong WNL subtype\n";
            result = 1;
        }
    }
    return result;
}

// Check that a star whose surface composition matches a WNL bucket
// (heSurf = 0.7, hSurf = 0.4 -> WNLH40) but whose own log(Teff) = 4.08
// (~12000 K) falls outside that bucket's real grid coverage
// ({4.6, 4.8} here, standing in for a real WNL grid's own much hotter
// coverage) correctly falls through to WRType::None rather than being
// misclassified as WNLH40 -- this is the exact scenario that used to
// misclassify an ordinary, merely He-enriched evolved star as
// Wolf-Rayet purely because its composition happened to match, even
// though no real WNL spectrum exists anywhere near this cool. Also
// checks that an entirely unknown bucket range (NaN, e.g. because no
// WNLH20 library was ever chained) has the same effect for an
// otherwise-in-range star.
static auto testGetWRTypeOutOfRangeFallsThroughToNone() -> int
{
    using WRType = specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::WRType;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const std::array<std::pair<double, double>, 3> wnlRanges = {{
        { 4.6, 4.8 }, { 4.6, 4.8 }, { 4.6, 4.8 },
    }};
    const std::array<std::pair<double, double>, 3> unknownH20Range = {{
        { nan, nan }, { 4.6, 4.8 }, { 4.6, 4.8 },
    }};

    int result = 0;
    {
        const auto props = makeWRStarData(20.0, 5.0, 4.08, 3e-5, 0.7, 0.0, 0.01, 0.4);
        const auto actual =
            specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::getWRType(props, wnlRanges, nan);
        if (actual != WRType::None)
        {
            std::cerr << "testSpecsynLibWR: getWRType for a WNL-composition star "
                "whose logTeff falls outside its bucket's own grid should return "
                "WRType::None, not force a WNL classification\n";
            result = 1;
        }
    }
    {
        // logTeff = 4.65 here (not 4.7, as elsewhere in this file):
        // must stay below the log10(50000) = 4.69897 WNE/WC hot
        // threshold, or this star would legitimately fall through to
        // WRType::WNE via that branch instead, defeating the point of
        // checking that an unknown WNL range alone is what's forcing
        // WRType::None here.
        const auto props = makeWRStarData(20.0, 5.7, 4.65, 3e-5, 0.7, 0.0, 0.01, 0.1);
        const auto actual =
            specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::getWRType(props, unknownH20Range, nan);
        if (actual != WRType::None)
        {
            std::cerr << "testSpecsynLibWR: getWRType for a WNLH20-composition star "
                "with an unknown (NaN) WNLH20 range should return WRType::None\n";
            result = 1;
        }
    }
    return result;
}

// Check getWRType's hydrogen-rich guard (surface H mass fraction >
// 0.6) against each branch of its own rule, using a near-primordial
// surface (X = 0.7, Y = 0.28, C > N) that, above 50000 K, the log(Teff)
// escape hatch alone would call WC:
//   - at or below the ordinary-star grids' own ceiling (here
//     log10(55000 K), TLUSTY_O's): not WR;
//   - above it but within the WNLH60 grid: WNLH60;
//   - with no ceiling known (NaN): 50000 K stands in for it;
//   - with a ceiling below 50000 K: 50000 K still sets the cut, so
//     the guard never turns a star below 50000 K into a WR star, nor
//     a star above it into an ordinary one;
//   - hotter than the WNLH60 grid, or with that grid's own range
//     unknown: falls through to the pre-existing rule (WC here);
//   - X exactly at or below 0.6: guard does not apply at all.
static auto testGetWRTypeHRichGuard() -> int
{
    using WRType = specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::WRType;
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    const double tlustyOMax = std::log10(55000.0);
    const double coolMax = std::log10(40000.0);
    const std::array<std::pair<double, double>, 3> wnlRanges = {{
        { 4.4, 5.05 }, { 4.4, 5.05 }, { 4.4, 5.05 },
    }};
    const std::array<std::pair<double, double>, 3> unknownH60Range = {{
        { 4.4, 5.05 }, { 4.4, 5.05 }, { nan, nan },
    }};

    struct Case
    {
        const char* label_;
        double hSurf_;
        double heSurf_;
        double logTeff_;
        double normalLogTeffMax_;
        const std::array<std::pair<double, double>, 3>* ranges_;
        WRType expected_;
    };
    const std::array<Case, 8> cases{ {
        { "below ordinary-star ceiling", 0.7, 0.28, 4.72, tlustyOMax, &wnlRanges, WRType::None },
        { "above ordinary-star ceiling", 0.7, 0.28, 4.80, tlustyOMax, &wnlRanges, WRType::WNLH60 },
        { "no ceiling known", 0.7, 0.28, 4.72, nan, &wnlRanges, WRType::WNLH60 },
        { "ceiling below 50000 K, star above", 0.7, 0.28, 4.72, coolMax, &wnlRanges, WRType::WNLH60 },
        { "ceiling below 50000 K, star below", 0.7, 0.28, 4.65, coolMax, &wnlRanges, WRType::None },
        { "hotter than WNLH60 grid", 0.7, 0.28, 5.20, tlustyOMax, &wnlRanges, WRType::WC },
        { "WNLH60 range unknown", 0.7, 0.28, 4.80, tlustyOMax, &unknownH60Range, WRType::WC },
        { "X = 0.6, guard does not apply", 0.6, 0.39, 4.80, tlustyOMax, &wnlRanges, WRType::WC },
    } };

    int result = 0;
    for (const auto& c : cases)
    {
        const auto props = makeWRStarData(60.0, 6.0, c.logTeff_, 3e-6, c.heSurf_, 1e-4, 2.5e-5, c.hSurf_);
        const auto actual = specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>::getWRType(
            props, *c.ranges_, c.normalLogTeffMax_);
        if (actual != c.expected_)
        {
            std::cerr << "testSpecsynLibWR: testGetWRTypeHRichGuard (" << c.label_
                << "): getWRType returned WRType " << static_cast<int>(actual)
                << ", expected " << static_cast<int>(c.expected_) << "\n";
            result = 1;
        }
    }
    return result;
}

// Check that an explicit wl grid is used exactly as given, in place
// of the common grid a default (empty wl) construction derives from
// every populated grid point's own native grid
static auto testExplicitWl() -> int
{
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> libNative(
        spectraName, -3.0, 1.0, registryName, {}, testControls);
    const auto& wlNative = libNative.wl();

    const auto wlIn = utils::logspace(wlNative.front(), wlNative.back(), 37);
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> libExplicit(
        spectraName, -3.0, 1.0, registryName, wlIn, testControls);
    if (libExplicit.wl() != wlIn)
    {
        std::cerr << "testSpecsynLibWR: explicit wl grid was not used "
            "exactly as given\n";
        return 1;
    }

    return 0;
}

namespace
{
    // spec()'s out-of-bounds message for a star outside the grid's
    // logTeff range reports the raw (pre-snapping) logRt that
    // computeRawLogRt() derived -- the only place that private value
    // is observable from outside the class. Returns nullopt if spec()
    // does not throw, or its message has no "logRt = " field.
    auto rawLogRtFromOOBMessage(
        const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>& lib,
        const specsyn::Specsyn::StarData& props) -> std::optional<double>
    {
        try
        {
            [[maybe_unused]] const auto result = lib.spec(props, -0.5);
        }
        catch (const std::runtime_error& e)
        {
            const std::string msg = e.what();
            const std::string key = "logRt = ";
            const auto pos = msg.find(key);
            if (pos == std::string::npos) { return std::nullopt; }
            return std::stod(msg.substr(pos + key.size()));
        }
        return std::nullopt;
    }
} // namespace

// computeRawLogRt() must take its wind velocity from whichever model
// controls().winds() selects, and floor at the grid's own lowest logRt
// (0.5 for POWR_WNE_test) when that velocity is zero -- via either
// WRwindModel::none_ or a null winds() -- rather than returning -inf
// or NaN. Uses testSpecTeffGridBoundsThrow's own star (M = 20 Msun,
// L = 10^5.0 Lsun, Teff = 10^6.0 K, Mdot = 1e-4 Msun/yr), whose logTeff
// falls outside the grid so spec() throws and reports its raw logRt
// (see rawLogRtFromOOBMessage()). The l_over_c expected value comes
// from expectedLogRtLOverC(), built from slug's own (GSL-supplied)
// constants and this fixture's dinf = 1: about -3.3715 (vWind = 20.3
// km/s), with the exact value depending on the GSL version. The
// nugis_lamers_00 one, -1.749066, was computed independently (same
// formula), with vWind clamped to 5500 km/s.
static auto testRawLogRtWindModels() -> int
{
    const io::SimControls nullWindsControls; // winds() is null
    struct Case
    {
        const char* label_;
        const io::SimControls* controls_;
        double expected_;
    };
    const std::array<Case, 4> cases{ {
        { "null winds()", &nullWindsControls, 0.5 },
        { "none", &controlsWithWinds<feedback::WRwindModel::none_>(), 0.5 },
        { "l_over_c", &controlsWithWinds<feedback::WRwindModel::lOverc_>(),
          expectedLogRtLOverC(5.0, 6.0, 1e-4) },
        { "nugis_lamers_00", &controlsWithWinds<feedback::WRwindModel::nugisLamers00_>(), -1.749066 },
    } };

    const auto props = makeWRStarData(20.0, 5.0, 6.0, 1e-4);
    int result = 0;
    for (const auto& c : cases)
    {
        const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
            spectraName, -3.0, 1.0, registryName, {}, *c.controls_);
        const auto rawLogRt = rawLogRtFromOOBMessage(lib, props);
        if (!rawLogRt.has_value())
        {
            std::cerr << "testSpecsynLibWR: testRawLogRtWindModels (" << c.label_
                << "): spec() did not throw with a logRt in its message\n";
            result = 1;
            continue;
        }
        // 1e-5 absorbs the 6 decimal places std::to_string gives in
        // spec()'s own message
        if (!std::isfinite(rawLogRt.value()) ||
            std::abs(rawLogRt.value() - c.expected_) > 1e-5)
        {
            std::cerr << "testSpecsynLibWR: testRawLogRtWindModels (" << c.label_
                << "): raw logRt = " << rawLogRt.value() << ", expected "
                << c.expected_ << "\n";
            result = 1;
        }
    }
    return result;
}

// End to end: an in-grid WNE star (testSpecWNESuccess's own) with zero
// wind velocity -- via a null winds() or WRwindModel::none_ -- must
// still get a full, finite spectrum, since computeRawLogRt() floors its
// logRt at the grid's own lowest value rather than producing NaN
static auto testSpecZeroWindSucceeds() -> int
{
    const io::SimControls nullWindsControls; // winds() is null
    int result = 0;
    for (const auto* controls : { &nullWindsControls,
            &controlsWithWinds<feedback::WRwindModel::none_>() })
    {
        const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
            spectraName, -3.0, 1.0, registryName, {}, *controls);
        const auto props = makeWRStarData(20.0, 5.7, 4.7, 3e-5);
        std::vector<double> spectrum;
        try
        {
            spectrum = lib.spec(props, -0.5);
        }
        catch (const std::exception& e)
        {
            std::cerr << "testSpecsynLibWR: testSpecZeroWindSucceeds: unexpected "
                "exception from spec(): " << e.what() << "\n";
            result = 1;
            continue;
        }
        if (spectrum.size() != lib.wl().size() ||
            !std::ranges::all_of(spectrum, [](const double v) { return std::isfinite(v); }))
        {
            std::cerr << "testSpecsynLibWR: testSpecZeroWindSucceeds: expected a "
                "full-size, all-finite spectrum\n";
            result = 1;
        }
    }
    return result;
}

// A WC star (He > 0.9, C > N, hotter than 50000 K) whose surface X + Y
// exceeds 1 -- the case that produced all-NaN spectra in the 3.0.1
// validation run, from MIST tracks whose interpolated surface
// abundances overshoot 1 -- makes Z = 1 - X - Y negative, so the
// nugis_lamers_00 WC wind velocity (which takes log10(Z)) is NaN.
// spec() must throw rather than return a NaN spectrum, and must do so
// even under OOBPolicy::silent, since this is an invalid star rather
// than an out-of-bounds one. The same star with X + Y < 1 is a
// positive control: it must get a full, finite spectrum.
static auto testSpecNegativeZThrows() -> int
{
    const auto& nlControls = controlsWithWinds<feedback::WRwindModel::nugisLamers00_>();
    // He = 0.92, C = 0.02 > N = 0.001, X = 0.1: X + Y = 1.02
    const auto badProps = makeWRStarData(20.0, 5.7, 4.75, 3e-5, 0.92, 0.02, 0.001, 0.1);
    // Same star with X = 0, so Z = 0.08 > 0
    const auto goodProps = makeWRStarData(20.0, 5.7, 4.75, 3e-5, 0.92, 0.02, 0.001, 0.0);
    int result = 0;

    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        "POWR_WC_test", -3.0, 1.0, registryName, {}, nlControls);
    try
    {
        const auto spectrum = lib.spec(goodProps, -0.5);
        if (spectrum.size() != lib.wl().size() ||
            !std::ranges::all_of(spectrum, [](const double v) -> bool { return std::isfinite(v); }))
        {
            std::cerr << "testSpecsynLibWR: testSpecNegativeZThrows: positive control "
                "(X + Y < 1) expected a full-size, all-finite spectrum\n";
            result = 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: testSpecNegativeZThrows: positive control "
            "(X + Y < 1) threw unexpectedly: " << e.what() << "\n";
        result = 1;
    }

    const auto expectThrow = [&badProps](const auto& testLib, const char* label) -> int
    {
        try
        {
            const auto spectrum = testLib.spec(badProps, -0.5);
            std::cerr << "testSpecsynLibWR: testSpecNegativeZThrows (" << label
                << "): expected spec() to throw for a star with X + Y > 1, but it "
                "returned a spectrum of size " << spectrum.size() << "\n";
            return 1;
        }
        catch (const std::runtime_error& e)
        {
            if (!std::string_view(e.what()).contains("not finite"))
            {
                std::cerr << "testSpecsynLibWR: testSpecNegativeZThrows (" << label
                    << "): unexpected error message: " << e.what() << "\n";
                return 1;
            }
            return 0;
        }
    };
    result += expectThrow(lib, "raise");
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::silent> silentLib(
        "POWR_WC_test", -3.0, 1.0, registryName, {}, nlControls);
    result += expectThrow(silentLib, "silent");
    return result;
}

// A star with zero mass-loss rate but a finite, nonzero wind velocity
// (nugis_lamers_00 clamps its velocity into a finite range, so mdot =
// 0 alone does this) has an infinite transformed radius, so
// computeRawLogRt() returns log(R_t) = +inf. computeRawLogRt()'s own
// contract is that this is not an error: the caller moves it to the
// nearest populated grid value. Both spec() (for a star inside the
// log(Teff) grid) and specForce() (for one far outside it, as
// SpecsynLibChained calls it once every library has rejected the star)
// must honor that and return a full, finite spectrum at the star's own
// luminosity. specForce() used to throw instead ("no populated
// (log(R_t), log(Teff)) grid point found"), since every Euclidean
// distance to an infinite target is itself infinite, so none ever
// compared below its search's initial best distance of +inf.
static auto testSpecInfiniteLogRt() -> int
{
    const auto& nlControls = controlsWithWinds<feedback::WRwindModel::nugisLamers00_>();
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        spectraName, -3.0, 1.0, registryName, {}, nlControls);
    constexpr double starLuminosity = 501187.23362727246 * solarLuminosity; // 10^5.7 Lsun

    // A spectrum must be full size, all finite, and peak (in wl *
    // spec) within a few orders of magnitude of the star's own
    // luminosity, as in testSpecWNESuccess
    const auto checkSpectrum = [&lib, starLuminosity](
        const std::vector<double>& spectrum, const char* label) -> int
    {
        if (spectrum.size() != lib.wl().size() ||
            !std::ranges::all_of(spectrum, [](const double v) -> bool { return std::isfinite(v); }))
        {
            std::cerr << "testSpecsynLibWR: testSpecInfiniteLogRt (" << label
                << "): expected a full-size, all-finite spectrum\n";
            return 1;
        }
        double maxWlSpec = 0.0;
        for (std::size_t i = 0; i < spectrum.size(); ++i)
        {
            maxWlSpec = std::max(maxWlSpec, spectrum.at(i) * lib.wl().at(i));
        }
        if (maxWlSpec < 1e-3 * starLuminosity || maxWlSpec > 1e3 * starLuminosity)
        {
            std::cerr << "testSpecsynLibWR: testSpecInfiniteLogRt (" << label
                << "): max(wl * spec) = " << maxWlSpec << " erg/s is unreasonably "
                "far from the star's own luminosity = " << starLuminosity << " erg/s\n";
            return 1;
        }
        return 0;
    };

    int result = 0;
    // log(Teff) = 4.7 (inside the grid) for spec(); 6.0 (far outside
    // it) for specForce(), which is what SpecsynLibChained falls back
    // on for such a star
    const auto inGridProps = makeWRStarData(20.0, 5.7, 4.7, 0.0);
    const auto offGridProps = makeWRStarData(20.0, 5.7, 6.0, 0.0);
    try
    {
        result += checkSpectrum(lib.spec(inGridProps, -0.5), "spec()");
    }
    catch (const std::exception& e)
    {
        std::cerr << "testSpecsynLibWR: testSpecInfiniteLogRt: spec() threw "
            "unexpectedly: " << e.what() << "\n";
        result += 1;
    }
    for (const auto* props : { &inGridProps, &offGridProps })
    {
        try
        {
            result += checkSpectrum(lib.specForce(*props, -0.5), "specForce()");
        }
        catch (const std::exception& e)
        {
            std::cerr << "testSpecsynLibWR: testSpecInfiniteLogRt: specForce() threw "
                "unexpectedly: " << e.what() << "\n";
            result += 1;
        }
    }
    return result;
}

// testSpecInfiniteLogRt checks only that an infinite log(R_t) yields
// *a* spectrum; POWR_WNE_test's identical grid points can't show which
// one. POWR_WNE_SPARSE_test (see make_powr_test_fixture.py) gives every
// model its own SED peak wavelength and logl, and at [Fe/H] = -1 leaves
// its outermost log(R_t) = 1.5 row empty and omits the (log(R_t),
// log(Teff)) = (1.0, 4.7) point. So for a log(R_t) = +inf star at
// [Fe/H] = -1, specForce() must skip the empty row, use the log(R_t) =
// 1.0 row, and pick that row's populated log(Teff) nearest the star's:
// 4.8 for log(Teff) = 4.72 (4.7 being missing), and 4.6 for 4.62. The
// result must be that one model's SED, rescaled to the star's own
// luminosity: a Gaussian of width 500 Angstrom centered on the model's
// own peak wavelength, whose wl * F peaks at the star's luminosity.
static auto testSpecForceSelectsNearestPoint() -> int
{
    const auto& nlControls = controlsWithWinds<feedback::WRwindModel::nugisLamers00_>();
    const specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise> lib(
        "POWR_WNE_SPARSE_test", -3.0, 1.0, registryName, {}, nlControls);

    // The fixture's own solar luminosity and SED width (see
    // make_powr_test_fixture.py's SOLAR_LUM and SIGMA)
    constexpr double fixtureSolarLum = 3.828e33;
    constexpr double sigma = 500.0;
    constexpr double starLogL = 5.7;
    const double starLum = std::pow(10.0, starLogL) * fixtureSolarLum;

    struct Case
    {
        double logTeff_;
        double expectedWl0_; // peak wavelength of the model specForce() should pick
    };
    // sparse_model(-1, 1, 2) and sparse_model(-1, 1, 0), respectively
    const std::array<Case, 2> cases{ { { 4.72, 9500.0 }, { 4.62, 6500.0 } } };

    int result = 0;
    for (const auto& c : cases)
    {
        const auto props = makeWRStarData(20.0, starLogL, c.logTeff_, 0.0);
        std::vector<double> spectrum;
        try
        {
            spectrum = lib.specForce(props, -1.0);
        }
        catch (const std::exception& e)
        {
            std::cerr << "testSpecsynLibWR: testSpecForceSelectsNearestPoint (logTeff = "
                << c.logTeff_ << "): specForce() threw unexpectedly: " << e.what() << "\n";
            result += 1;
            continue;
        }
        const auto& wl = lib.wl();
        if (spectrum.size() != wl.size())
        {
            std::cerr << "testSpecsynLibWR: testSpecForceSelectsNearestPoint (logTeff = "
                << c.logTeff_ << "): spectrum has the wrong size\n";
            result += 1;
            continue;
        }
        const double amplitude = starLum / c.expectedWl0_;
        double maxErr = 0.0;
        for (std::size_t i = 0; i < wl.size(); ++i)
        {
            const double x = (wl.at(i) - c.expectedWl0_) / sigma;
            const double expected = amplitude * std::exp(-0.5 * x * x);
            maxErr = std::max(maxErr, std::abs(spectrum.at(i) - expected));
        }
        // The library resamples the fixture's coarse native wavelength
        // grid (~140 Angstrom spacing near these peaks, against a 500
        // Angstrom SED width) onto its own, which costs < 0.5% of the
        // peak. Any other model differs by far more: a neighboring peak
        // wavelength is 3 sigma away (~100% of the peak), and a wrong
        // logl rescaling is off by at least 10^0.1 (~26%).
        constexpr double tol = 0.02;
        if (maxErr > tol * amplitude)
        {
            std::cerr << "testSpecsynLibWR: testSpecForceSelectsNearestPoint (logTeff = "
                << c.logTeff_ << "): spectrum differs from the expected model's (peak "
                "wavelength " << c.expectedWl0_ << " Angstrom, rescaled to the star's "
                "luminosity) by up to " << maxErr / amplitude << " of its peak\n";
            result += 1;
        }
    }
    return result;
}

auto testSpecsynLibWR() -> int
{
    int result = 0;
    result += testSpecWNESuccess();
    result += testSpecTypeMismatchThrow();
    result += testSpecTypeMismatchSilent();
    result += testSpecLogRtClamped();
    result += testSpecTeffGridBoundsThrow();
    result += testSpecTeffGridBoundsSilent();
    result += testSpecWNLSuccess(wnlH20SpectraName, 0.1, 5000.0, "WNL-H20");
    result += testSpecWNLSuccess(wnlH40SpectraName, 0.4, 10000.0, "WNL-H40");
    result += testSpecWNLSuccess(wnlH60SpectraName, 0.6, 15000.0, "WNL-H60");
    result += testSpecWNLTypeMismatchThrow(wnlH20SpectraName);
    result += testGetWRTypeWNLHBuckets();
    result += testGetWRTypeOutOfRangeFallsThroughToNone();
    result += testGetWRTypeHRichGuard();
    result += testExplicitWl();
    result += testRawLogRtWindModels();
    result += testSpecZeroWindSucceeds();
    result += testSpecNegativeZThrows();
    result += testSpecInfiniteLogRt();
    result += testSpecForceSelectsNearestPoint();
    return result;
}
