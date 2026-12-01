/**
 * @file testSpecsynUtils.cpp
 * @author Mark Krumholz
 * @brief Unit tests for the SpecsynUtils functions.
 * @details
 * This file contains unit tests for the parseRegistry,
 * findMatchingSpectra, getMicroDefault, and refineWlGrid functions
 * declared in SpecsynUtils.hpp. The registry tests use a small
 * spectra registry and HDF5 file stored under
 * tests/specsyn/assets so that they can run without access to the
 * full-size BOSZ library under data/spectra, which is too large to
 * store in the repository.
 * @date 2026-07-20
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#include "../../src/specsyn/SpecsynUtils.hpp"
#include "../../src/utils/MiscUtils.hpp"
#include "testSpecsynUtils.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{
    const std::string registryName = "tests/specsyn/assets/spectra.toml";
    const std::string spectraName = "BOSZ_test";

    // The test fixture BOSZ_test.h5 has 14 feh groups, all sharing
    // afe = 0.0, cfe = 0.0, micro = 0.0, and r = 500
    const std::vector<double> allFeh =
        { -2.5, -2.25, -2.0, -1.75, -1.5, -1.25, -1.0, -0.75,
          -0.5, -0.25, 0.0, 0.25, 0.5, 0.75 };
} // namespace

/**
 * @brief Unit test for the parseRegistry function.
 * @return 0 if the test passes, 1 if it fails.
 * @details
 * This function tests that parseRegistry can successfully parse the
 * test registry tests/specsyn/assets/spectra.toml, and that it throws
 * an exception for a registry file that does not exist.
 */
static auto testParseRegistry() -> int
{
    try
    {
        auto [registry, registryPath] = specsyn::parseRegistry(registryName);

        const toml::array* spectraSets = registry["spectra_sets"].as_array();
        if (!spectraSets || spectraSets->empty() ||
            !registry.contains(spectraName))
        {
            std::cerr << "testParseRegistry: parsed registry "
                << registryName << " does not have the expected "
                "[spectra_sets] contents\n";
            return 1;
        }
        if (registryPath.filename() != "spectra.toml")
        {
            std::cerr << "testParseRegistry: unexpected registry path "
                << registryPath.string() << "\n";
            return 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "testParseRegistry: failed to parse " << registryName
            << ": " << e.what() << "\n";
        return 1;
    }

    // A registry file that does not exist should cause parseRegistry
    // to throw
    try
    {
        specsyn::parseRegistry("tests/specsyn/assets/no_such_registry.toml");
        std::cerr << "testParseRegistry: expected an exception for a "
            "nonexistent registry file, but none was thrown\n";
        return 1;
    }
    catch (const std::exception&) { /* this is the expected outcome */ }

    return 0;
}

/**
 * @brief Unit test for the findMatchingSpectra function.
 * @return 0 if the test passes, 1 if it fails.
 * @details
 * This function tests findMatchingSpectra against the test spectra
 * set BOSZ_test in tests/specsyn/assets/spectra.toml, which contains
 * 14 groups, all at afe = cfe = microTurb = 0.0 and r = 500, spanning
 * feh = -2.5 through 0.75 in steps of 0.25. It checks that the full
 * feh range returns all 14 groups, sorted from lowest to highest feh;
 * that a feh range not aligned with the grid returns the minimal
 * bracketing superset of groups (like findMatchingTracks, not just
 * the groups strictly inside it -- see findMatchingSpectra's own doc
 * comment for why); that mismatched afe, cfe, microTurb, or r values
 * each return no groups; and that requesting an unknown spectra set
 * throws an exception.
 */
static auto testFindMatchingSpectra() -> int
{
    try
    {
        // Full feh range, with afe/cfe/microTurb/r matching every group:
        // expect all 14 groups, sorted from lowest to highest feh
        auto [feh, names] = specsyn::findMatchingSpectra(
            spectraName, -3.0, 1.0, 0.0, 0.0, 0.0, 500, registryName);
        if (feh != allFeh || names.size() != allFeh.size())
        {
            std::cerr << "testFindMatchingSpectra: full feh range did "
                "not return the expected 14 groups\n";
            return 1;
        }
        if (!std::ranges::is_sorted(feh))
        {
            std::cerr << "testFindMatchingSpectra: returned feh values "
                "are not sorted\n";
            return 1;
        }

        // A feh range not aligned with the grid should return the
        // minimal bracketing superset of groups spanning it, the same
        // way findMatchingTracks does: the largest grid feh <= -0.9
        // (-1.0) through the smallest grid feh >= -0.1 (0.0), inclusive
        auto [fehSub, namesSub] = specsyn::findMatchingSpectra(
            spectraName, -0.9, -0.1, 0.0, 0.0, 0.0, 500, registryName);
        const std::vector<double> expectedSub = { -1.0, -0.75, -0.5, -0.25, 0.0 };
        if (fehSub != expectedSub || namesSub.size() != expectedSub.size())
        {
            std::cerr << "testFindMatchingSpectra: off-grid feh range "
                "did not return the expected bracketing superset of groups\n";
            return 1;
        }

        // Every group in this file has an afe attribute, so an afe
        // value that matches none of them should return no groups
        auto [fehNoAfe, namesNoAfe] = specsyn::findMatchingSpectra(
            spectraName, -3.0, 1.0, 1.0, 0.0, 0.0, 500, registryName);
        if (!namesNoAfe.empty() || !fehNoAfe.empty())
        {
            std::cerr << "testFindMatchingSpectra: expected no matches "
                "for a nonexistent afe value, got "
                << namesNoAfe.size() << "\n";
            return 1;
        }

        // Likewise for a mismatched cfe value
        auto [fehNoCfe, namesNoCfe] = specsyn::findMatchingSpectra(
            spectraName, -3.0, 1.0, 0.0, 1.0, 0.0, 500, registryName);
        if (!namesNoCfe.empty() || !fehNoCfe.empty())
        {
            std::cerr << "testFindMatchingSpectra: expected no matches "
                "for a nonexistent cfe value, got "
                << namesNoCfe.size() << "\n";
            return 1;
        }

        // Likewise for a mismatched microTurb value
        auto [fehNoMicro, namesNoMicro] = specsyn::findMatchingSpectra(
            spectraName, -3.0, 1.0, 0.0, 0.0, 5.0, 500, registryName);
        if (!namesNoMicro.empty() || !fehNoMicro.empty())
        {
            std::cerr << "testFindMatchingSpectra: expected no matches "
                "for a nonexistent microTurb value, got "
                << namesNoMicro.size() << "\n";
            return 1;
        }

        // Likewise for a mismatched r value
        auto [fehNoR, namesNoR] = specsyn::findMatchingSpectra(
            spectraName, -3.0, 1.0, 0.0, 0.0, 0.0, 100, registryName);
        if (!namesNoR.empty() || !fehNoR.empty())
        {
            std::cerr << "testFindMatchingSpectra: expected no matches "
                "for a nonexistent r value, got "
                << namesNoR.size() << "\n";
            return 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "testFindMatchingSpectra: unexpected exception: "
            << e.what() << "\n";
        return 1;
    }

    // Requesting an unknown spectra set should throw
    try
    {
        specsyn::findMatchingSpectra(
            "NoSuchSpectraSet", -3.0, 1.0, 0.0, 0.0, 0.0, 500, registryName);
        std::cerr << "testFindMatchingSpectra: expected an exception for "
            "an unknown spectra set, but none was thrown\n";
        return 1;
    }
    catch (const std::exception&) { /* this is the expected outcome */ }

    return 0;
}

/**
 * @brief Unit test for findMatchingSpectra with several groups tied at the same feh
 * @return 0 if the test passes, 1 if it fails.
 * @details
 * Unlike a track set's groups, a spectral library's groups are not
 * guaranteed to have distinct feh values -- TIEDFEH_test (see
 * data/tools/spectra/make_tied_feh_test_fixture.py) is a minimal fixture built
 * specifically to exercise this: two groups, both with feh = 0.0 and
 * no afe/cfe/micro/r attributes, so both always match regardless of
 * query parameters (mirroring a WR-type registry entry, which has no
 * such axes at all). Querying with fehMin == fehMax == 0.0 -- exactly
 * on that tied run -- exercises the case that once made the
 * minimal-bracketing-range computation invert (the last index <=
 * fehMin landing after the first index >= fehMax, both within the
 * same tied run), which previously produced an empty result instead
 * of the two tied groups this checks for.
 */
static auto testFindMatchingSpectraTiedFeh() -> int
{
    try
    {
        auto [feh, names] = specsyn::findMatchingSpectra(
            "TIEDFEH_test", 0.0, 0.0, tracks::defaultAFe,
            specsyn::defaultCFe, specsyn::defaultMicroTurb, specsyn::defaultR,
            registryName);
        if (feh.size() != 2 || names.size() != 2 ||
            !std::ranges::all_of(feh, [](const double f) -> bool { return f == 0.0; }))
        {
            std::cerr << "testFindMatchingSpectraTiedFeh: expected 2 groups "
                "tied at feh = 0.0, got " << feh.size() << " groups\n";
            return 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "testFindMatchingSpectraTiedFeh: unexpected exception: "
            << e.what() << "\n";
        return 1;
    }

    return 0;
}

/**
 * @brief Unit test for the getMicroDefault function.
 * @return 0 if the test passes, 1 if it fails.
 * @details
 * Checks that getMicroDefault returns each test fixture's own
 * micro_default value (0 for BOSZ_test, 10 for TLUSTY_test -- the same
 * values SpecsynLib resolves to when its own microTurb argument is
 * NaN), and that it throws for a spectra set not in the registry.
 */
static auto testGetMicroDefault() -> int
{
    try
    {
        const double boszMicroDefault = specsyn::getMicroDefault("BOSZ_test", registryName);
        if (boszMicroDefault != 0.0)
        {
            std::cerr << "testGetMicroDefault: expected BOSZ_test's micro_default "
                "to be 0, got " << boszMicroDefault << "\n";
            return 1;
        }

        const double tlustyMicroDefault = specsyn::getMicroDefault("TLUSTY_test", registryName);
        if (tlustyMicroDefault != 10.0)
        {
            std::cerr << "testGetMicroDefault: expected TLUSTY_test's micro_default "
                "to be 10, got " << tlustyMicroDefault << "\n";
            return 1;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << "testGetMicroDefault: unexpected exception: " << e.what() << "\n";
        return 1;
    }

    try
    {
        specsyn::getMicroDefault("NoSuchSpectraSet", registryName);
        std::cerr << "testGetMicroDefault: expected an exception for an "
            "unknown spectra set, but none was thrown\n";
        return 1;
    }
    catch (const std::exception&) { /* this is the expected outcome */ }

    return 0;
}

namespace
{
    // Number of points of wl in the closed interval [lo, hi]
    auto countInRange(const std::vector<double>& wl, const double lo, const double hi) -> std::size_t
    {
        return static_cast<std::size_t>(std::ranges::count_if(wl,
            [lo, hi](const double x) -> bool { return x >= lo && x <= hi; }));
    }

    // True if wl is strictly increasing
    auto strictlyIncreasing(const std::vector<double>& wl) -> bool
    {
        return std::ranges::adjacent_find(wl, std::greater_equal<>{}) == wl.end();
    }
} // namespace

/**
 * @brief Unit test for refineWlGrid's handling of a single range
 * @return Number of failed checks
 * @details
 * Checks that refineWlGrid: returns its input unchanged when
 * minPoints is 0, or when the range already holds enough points;
 * replaces the points in a range narrower than one grid cell with
 * exactly minPoints log-spaced points, landing exactly on the range's
 * own endpoints, without disturbing any point outside it; clips a
 * range that extends past either end of the grid (including one
 * starting at 0, like a Q(*) filter's) to the grid's own extent,
 * never extending the grid itself; ignores a range entirely outside
 * the grid; and rejects minPoints = 1.
 */
static auto testRefineWlGridSingle() -> int
{
    int result = 0;
    const auto wl = utils::logspace(1000.0, 10000.0, 21);

    // minPoints == 0: no refinement at all
    if (specsyn::refineWlGrid(wl, { { 6550.0, 6575.0 } }, 0) != wl)
    {
        std::cerr << "testSpecsynUtils: refineWlGrid changed the grid with minPoints = 0\n";
        ++result;
    }

    // A range already holding at least minPoints points: unchanged
    if (specsyn::refineWlGrid(wl, { { 2000.0, 8000.0 } }, 5) != wl)
    {
        std::cerr << "testSpecsynUtils: refineWlGrid changed the grid for a "
            "range that already held enough points\n";
        ++result;
    }

    // A narrow range inside a single grid cell: gets exactly
    // minPoints points, from lo to hi inclusive, and every point
    // outside it survives untouched
    constexpr double lo = 6550.0;
    constexpr double hi = 6575.0;
    constexpr std::size_t nMin = 12;
    const auto refined = specsyn::refineWlGrid(wl, { { lo, hi } }, nMin);
    if (countInRange(wl, lo, hi) != 0)
    {
        std::cerr << "testSpecsynUtils: test bug: expected no original grid "
            "point inside [" << lo << ", " << hi << "]\n";
        ++result;
    }
    if (countInRange(refined, lo, hi) != nMin || refined.size() != wl.size() + nMin ||
        std::ranges::find(refined, lo) == refined.end() ||
        std::ranges::find(refined, hi) == refined.end())
    {
        std::cerr << "testSpecsynUtils: refineWlGrid expected exactly " << nMin
            << " points in [" << lo << ", " << hi << "], including both "
            "endpoints, and " << wl.size() + nMin << " points in total; got "
            << countInRange(refined, lo, hi) << " and " << refined.size() << "\n";
        ++result;
    }
    if (!std::ranges::includes(refined, wl) || !strictlyIncreasing(refined))
    {
        std::cerr << "testSpecsynUtils: refineWlGrid did not preserve every "
            "point outside the refined range, or is not strictly increasing\n";
        ++result;
    }

    // Ranges reaching past either end of the grid, including one
    // starting at 0: clipped to the grid's own extent
    for (const auto& [rLo, rHi] : std::vector<std::pair<double, double>>{
             { 0.0, 1050.0 }, { 500.0, 1050.0 }, { 9600.0, 20000.0 } })
    {
        const auto clipped = specsyn::refineWlGrid(wl, { { rLo, rHi } }, nMin);
        const double cLo = std::max(rLo, wl.front());
        const double cHi = std::min(rHi, wl.back());
        if (clipped.front() != wl.front() || clipped.back() != wl.back() ||
            countInRange(clipped, cLo, cHi) != nMin || !strictlyIncreasing(clipped))
        {
            std::cerr << "testSpecsynUtils: refineWlGrid did not clip the range ["
                << rLo << ", " << rHi << "] to the grid's own extent\n";
            ++result;
        }
    }

    // A range entirely outside the grid: ignored
    if (specsyn::refineWlGrid(wl, { { 20000.0, 30000.0 } }, nMin) != wl)
    {
        std::cerr << "testSpecsynUtils: refineWlGrid changed the grid for a "
            "range entirely outside it\n";
        ++result;
    }

    // minPoints == 1 can't span a range
    try
    {
        [[maybe_unused]] const auto bad = specsyn::refineWlGrid(wl, { { lo, hi } }, 1);
        std::cerr << "testSpecsynUtils: expected refineWlGrid to throw for minPoints = 1\n";
        ++result;
    }
    catch (const std::invalid_argument&) { } // expected

    return result;
}

/**
 * @brief Unit test for refineWlGrid's handling of several overlapping ranges
 * @return Number of failed checks
 * @details
 * Uses one wide range, one narrow range nested entirely inside it,
 * and one narrow range only partly overlapping it, all narrower than
 * a single cell of the starting grid so that every one of them needs
 * refining. Checks that the result is the same whichever order the
 * ranges are given in (since refineWlGrid sorts them widest first),
 * that every range ends up holding at least minPoints points, and
 * that no gap between two consecutive points inside a range is
 * coarser than that range's own refined spacing,
 * ln(hi / lo) / (minPoints - 1) -- i.e. that a later, narrower range
 * never left an earlier, wider one with coarser sampling than it was
 * refined to.
 */
static auto testRefineWlGridOverlap() -> int
{
    int result = 0;
    const auto wl = utils::logspace(1000.0, 10000.0, 10);
    constexpr std::size_t nMin = 10;
    const std::pair<double, double> wide{ 3000.0, 3300.0 };
    const std::pair<double, double> nested{ 3100.0, 3120.0 };
    const std::pair<double, double> partial{ 3250.0, 3400.0 };

    const auto wideFirst = specsyn::refineWlGrid(wl, { wide, nested, partial }, nMin);
    const auto narrowFirst = specsyn::refineWlGrid(wl, { nested, partial, wide }, nMin);
    if (wideFirst != narrowFirst)
    {
        std::cerr << "testSpecsynUtils: refineWlGrid gave different grids for "
            "the same ranges in a different order\n";
        ++result;
    }
    if (!strictlyIncreasing(wideFirst))
    {
        std::cerr << "testSpecsynUtils: refineWlGrid of overlapping ranges is "
            "not strictly increasing\n";
        ++result;
    }

    for (const auto& [lo, hi] : { wide, nested, partial })
    {
        if (countInRange(wideFirst, lo, hi) < nMin)
        {
            std::cerr << "testSpecsynUtils: refineWlGrid left only "
                << countInRange(wideFirst, lo, hi) << " points in [" << lo
                << ", " << hi << "], fewer than " << nMin << "\n";
            ++result;
        }
        const double maxGap = std::log(hi / lo) / static_cast<double>(nMin - 1);
        for (std::size_t i = 0; i + 1 < wideFirst.size(); ++i)
        {
            const double a = wideFirst.at(i);
            const double b = wideFirst.at(i + 1);
            if (a >= lo && b <= hi && std::log(b / a) > maxGap * (1.0 + 1.0e-9))
            {
                std::cerr << "testSpecsynUtils: refineWlGrid left a gap of "
                    << std::log(b / a) << " in ln(wl) between " << a << " and "
                    << b << ", coarser than [" << lo << ", " << hi
                    << "]'s own refined spacing " << maxGap << "\n";
                ++result;
            }
        }
    }

    return result;
}

auto testSpecsynUtils() -> int
{
    int result = 0;
    result += testParseRegistry();
    result += testFindMatchingSpectra();
    result += testFindMatchingSpectraTiedFeh();
    result += testGetMicroDefault();
    result += testRefineWlGridSingle();
    result += testRefineWlGridOverlap();
    return result;
}
