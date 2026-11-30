/**
 * @file testCluster.cpp
 * @author Mark Krumholz
 * @brief Unit tests for the Cluster class.
 * @date 2026-07-15
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#include "../src/core/Cluster.hpp"
#include "../src/feedback/Winds.hpp"
#include "../src/interpolation/Interpolator1D.hpp"
#include "../src/io/SimControls.hpp"
#include "../src/nebular/Nebular.hpp"
#include "../src/nebular/NebularCommons.hpp"
#include "../src/phot/FilterCollection.hpp"
#include "../src/tracks/TrackCommons.hpp"
#include "../src/utils/Constants.hpp"
#include "../src/utils/HDF5Utils.hpp"
#include "../src/utils/MiscUtils.hpp"
#include "../src/utils/PDFIntegrator.hpp"
#include "../src/utils/RngThread.hpp"
#include "../src/yields/Yields.hpp"
#include "hdf5.h" // NOLINT(misc-include-cleaner) -- see HDF5Utils.hpp's own comment on including hdf5.h wholesale
#include "testCluster.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <toml.hpp>
#include <utility>
#include <vector>

static constexpr std::string_view inputFile = "tests/core/assets/testCluster.in";
static constexpr std::string_view inputFileMinStochMass =
    "tests/core/assets/testClusterMinStochMass.in";
static constexpr std::string_view inputFilePhot = "tests/core/assets/testClusterPhot.in";
static constexpr std::string_view inputFileLbol = "tests/core/assets/testClusterLbol.in";
static constexpr std::string_view inputFileExtinct = "tests/core/assets/testClusterExtinct.in";
static constexpr std::string_view yieldsRegistry = "tests/yields/assets/yields.toml";
static constexpr unsigned int rngSeed = 42;

// Verify that Cluster::starMasses() sums to within 5% of the target mass.
// Element-wise equality of two photometry vectors, treating NaN as
// equal to NaN -- extincted photometry is NaN for any filter whose
// passband runs past the extinction curve's edge (see
// FilterCollection::phot()'s three-argument overload), and NaN != NaN
static auto samePhot(const std::vector<double>& a, const std::vector<double>& b) -> bool
{
    return std::ranges::equal(a, b, [](const double x, const double y) -> bool
        { return x == y || (std::isnan(x) && std::isnan(y)); });
}

static auto testClusterConstruction() -> int
{
    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        const core::Cluster cluster(0, 1e4, 0.0, controls);

        const auto& masses = cluster.starMasses();
        const double totalMass = std::reduce(masses.begin(), masses.end(), 0.0);
        constexpr double targetMass = 1e4;
        constexpr double tolerance = 0.05;

        if (std::abs(totalMass - targetMass) / targetMass > tolerance)
        {
            std::cerr << "testCluster: construction: total mass " << totalMass
                << " deviates from target " << targetMass
                << " by more than " << tolerance * 100 << "%\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: construction test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that after advancing to 5 Myr, stars above the live mass range
// upper limit have been moved to deadStarMasses, and no stars below the
// live mass range lower limit have been incorrectly killed.
static auto testClusterAdvance() -> int
{
    constexpr double ageYr = 5e6;
    const double logAge = std::log10(ageYr);

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);

        cluster.advance(ageYr);

        // Obtain the expected live mass range from SimControls
        const auto lmr = controls.tracks()->liveMassRange(logAge, 0.0);
        if (lmr.empty())
        {
            std::cerr << "testCluster: advance: liveMassRange is empty at age "
                << ageYr << " yr; cannot proceed\n";
            return 1;
        }

        // Identify the extremes of the live mass range
        double mMaxAlive = lmr.front().second;
        double mMinAlive = lmr.front().first;
        for (const auto& [lo, hi] : lmr)
        {
            mMaxAlive = std::max(mMaxAlive, hi);
            mMinAlive = std::min(mMinAlive, lo);
        }

        // Verify that starMasses() contains no mass above mMaxAlive.
        // starMasses() is not documented to be sorted by mass (indeed,
        // internally it is now kept sorted by death time -- see
        // Cluster::tDeath_'s own comment), so check every element
        // rather than assuming any particular order.
        const auto& alive = cluster.starMasses();
        if (const auto it = std::ranges::max_element(alive); it != alive.end() && *it > mMaxAlive)
        {
            std::cerr << "testCluster: advance: starMasses() contains mass "
                << *it << " > mMaxAlive " << mMaxAlive
                << " at age " << ageYr << " yr\n";
            return 1;
        }

        // Verify that at least one star has died
        const auto& dead = cluster.deadStarMasses();
        if (dead.empty())
        {
            std::cerr << "testCluster: advance: deadStarMasses() is empty after "
                << ageYr << " yr; expected some massive stars to have died\n";
            return 1;
        }

        // Verify that every dead star is above mMaxAlive (so no star
        // below mMinAlive has been incorrectly killed)
        for (const double m : dead)
        {
            if (m <= mMaxAlive)
            {
                std::cerr << "testCluster: advance: deadStarMasses() contains mass "
                    << m << " <= mMaxAlive " << mMaxAlive
                    << " at age " << ageYr << " yr\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: advance test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::starDeathTimes() at construction (before advance()
// has ever run): one entry per starMasses() entry, in the same order,
// each equal to formTime() + this cluster's own tracks()' starLifetime
// at that mass, and the whole list sorted non-increasing (largest
// tDeath_ first, smallest last) -- see Cluster::tDeath_'s own comment
// for why. Masses outside the tracks' own tabulated mass grid (the
// IMF here extends below the tracks' own minimum -- see the
// "minimum mass in selected tracks" warning readTracks() itself
// prints) are treated specially: below the grid, "infinitely" long
// lived; above it, already dead -- mirrored here via the same
// clamping Cluster itself applies, computed independently through
// SimControls' own public tracks() accessor rather than by calling
// any private Cluster machinery.
static auto testClusterStarDeathTimes() -> int
{
    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);
        const auto tr = controls.tracks();

        utils::rng().seed(rngSeed);
        const core::Cluster cluster(0, 1e4, 0.0, controls);

        const auto& masses = cluster.starMasses();
        const auto& deathTimes = cluster.starDeathTimes();
        if (deathTimes.size() != masses.size())
        {
            std::cerr << "testCluster: starDeathTimes: size " << deathTimes.size() <<
                " does not match starMasses() size " << masses.size() << "\n";
            return 1;
        }

        if (!cluster.deadStarDeathTimes().empty())
        {
            std::cerr << "testCluster: starDeathTimes: expected deadStarDeathTimes() "
                "to be empty before advance() has ever run\n";
            return 1;
        }

        for (std::size_t i = 0; i < masses.size(); ++i)
        {
            const double m = masses[i];
            double expected = NAN;
            if (m < tr->mMin()) { expected = std::numeric_limits<double>::infinity(); }
            else if (m > tr->mMax()) { expected = -std::numeric_limits<double>::infinity(); }
            else { expected = cluster.formTime() + tr->starLifetime(m, cluster.feH()); }

            if (deathTimes[i] != expected)
            {
                std::cerr << "testCluster: starDeathTimes: starDeathTimes()[" << i << "] = " <<
                    deathTimes[i] << ", expected " << expected << " for mass " << m << "\n";
                return 1;
            }

            if (i > 0 && deathTimes[i] > deathTimes[i - 1])
            {
                std::cerr << "testCluster: starDeathTimes: not sorted non-increasing at index " <<
                    i << ": " << deathTimes[i - 1] << " then " << deathTimes[i] << "\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: starDeathTimes test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::deadStarDeathTimes() after advance(): matches
// deadStarMasses() one-for-one, every entry is < curTime (== ageYr,
// since formTime() is 0 here), and every remaining starDeathTimes()
// entry is >= curTime -- exactly the invariant updateLivingStars()'s
// own backward scan relies on.
static auto testClusterDeadStarDeathTimes() -> int
{
    constexpr double ageYr = 5e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);
        const auto tr = controls.tracks();

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        const auto& dead = cluster.deadStarMasses();
        const auto& tDied = cluster.deadStarDeathTimes();
        if (dead.empty())
        {
            std::cerr << "testCluster: deadStarDeathTimes: expected some dead stars at "
                << ageYr << " yr\n";
            return 1;
        }
        if (tDied.size() != dead.size())
        {
            std::cerr << "testCluster: deadStarDeathTimes: size " << tDied.size() <<
                " does not match deadStarMasses() size " << dead.size() << "\n";
            return 1;
        }

        for (std::size_t i = 0; i < dead.size(); ++i)
        {
            if (tDied[i] >= ageYr)
            {
                std::cerr << "testCluster: deadStarDeathTimes: deadStarDeathTimes()[" << i <<
                    "] = " << tDied[i] << " >= curTime " << ageYr << "\n";
                return 1;
            }
            const double expected = cluster.formTime() + tr->starLifetime(dead[i], cluster.feH());
            if (tDied[i] != expected)
            {
                std::cerr << "testCluster: deadStarDeathTimes: deadStarDeathTimes()[" << i <<
                    "] = " << tDied[i] << ", expected " << expected <<
                    " for mass " << dead[i] << "\n";
                return 1;
            }
        }

        for (const double t : cluster.starDeathTimes())
        {
            if (t < ageYr)
            {
                std::cerr << "testCluster: deadStarDeathTimes: starDeathTimes() contains " <<
                    t << " < curTime " << ageYr << " (should have been moved to "
                    "deadStarDeathTimes())\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: deadStarDeathTimes test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify min_stoch_mass behaviour: starMasses() should contain only stars at
// or above min_stoch_mass, and their total mass should be within 10% of the
// stochastic fraction of the target cluster mass.
static auto testClusterMinStochMass() -> int
{
    constexpr double targetMass = 1e4;
    constexpr double tolerance = 0.15;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFileMinStochMass);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        const core::Cluster cluster(0, targetMass, 0.0, controls);

        const double minStochMass = controls.minStochMass();
        const auto& masses = cluster.starMasses();

        // Every returned star must be at or above min_stoch_mass.
        // starMasses() is not documented to be sorted by mass -- see
        // testClusterAdvance()'s own identical comment -- so check
        // every element rather than assuming any particular order.
        if (const auto it = std::ranges::min_element(masses);
            it != masses.end() && *it < minStochMass)
        {
            std::cerr << "testCluster: minStochMass: starMasses() contains mass "
                << *it << " < minStochMass " << minStochMass << "\n";
            return 1;
        }

        // The total stochastic mass should be within tolerance of
        // fracStochMass * targetMass.
        const double stochTarget = controls.fracStochMass() * targetMass;
        const double totalMass = std::reduce(masses.begin(), masses.end(), 0.0);
        if (std::abs(totalMass - stochTarget) / stochTarget > tolerance)
        {
            std::cerr << "testCluster: minStochMass: stochastic mass " << totalMass
                << " deviates from stochastic target " << stochTarget
                << " by more than " << tolerance * 100 << "%\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: minStochMass test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::spec() is populated by advance() when a
// spectral synthesizer is available, from the individually-sampled
// stars alone (min_stoch_mass unset, so every star is drawn
// stochastically and there is no continuously-sampled part of the
// population to add).
static auto testClusterSpecFullyStochastic() -> int
{
    constexpr double ageYr = 1e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        const auto& spec = cluster.spec();
        if (spec.size() != controls.specsyn()->wl().size())
        {
            std::cerr << "testCluster: specFullyStochastic: spec() size "
                << spec.size() << " does not match wl() size "
                << controls.specsyn()->wl().size() << "\n";
            return 1;
        }
        if (std::reduce(spec.begin(), spec.end(), 0.0) <= 0.0)
        {
            std::cerr << "testCluster: specFullyStochastic: expected a "
                "non-zero spectrum from the individually-sampled stars\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: specFullyStochastic test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::spec() is a non-trivial, correctly-sized
// spectrum when there is a continuously-sampled (non-stochastic)
// part of the population (min_stoch_mass set)
static auto testClusterSpecContinuousPopulation() -> int
{
    constexpr double ageYr = 1e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFileMinStochMass);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        const auto& spec = cluster.spec();
        if (spec.size() != controls.specsyn()->wl().size())
        {
            std::cerr << "testCluster: specContinuousPopulation: spec() size "
                << spec.size() << " does not match wl() size "
                << controls.specsyn()->wl().size() << "\n";
            return 1;
        }
        if (std::reduce(spec.begin(), spec.end(), 0.0) <= 0.0)
        {
            std::cerr << "testCluster: specContinuousPopulation: expected a "
                "non-zero spectrum with a non-stochastic population present\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: specContinuousPopulation test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::phot() is populated by advance() when a filter
// collection is available (phot.filters given in the input deck), and
// that SimControls::readFilters's "Lbol" handling and
// SimControls::filters()->filterNames() come out as expected.
static auto testClusterPhot() -> int
{
    constexpr double ageYr = 1e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFilePhot);
        const io::SimControls controls(inputDeck);

        if (controls.filters() == nullptr)
        {
            std::cerr << "testCluster: phot: expected SimControls::filters() "
                "to be non-null\n";
            return 1;
        }
        if (!controls.computeLbol())
        {
            std::cerr << "testCluster: phot: expected SimControls::computeLbol() "
                "to be true (\"Lbol\" was in phot.filters)\n";
            return 1;
        }
        const auto& filterNames = controls.filters()->filterNames();
        const std::vector<std::string> expectedNames =
            { "SLUGTEST.CAM1.G500", "ideal_phot_700_1500" };
        if (filterNames != expectedNames)
        {
            std::cerr << "testCluster: phot: expected filterNames() == "
                "{SLUGTEST.CAM1.G500, ideal_phot_700_1500} (with \"Lbol\" "
                "popped out), got a different result\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        const auto& phot = cluster.phot();
        if (phot.size() != filterNames.size())
        {
            std::cerr << "testCluster: phot: phot() size " << phot.size()
                << " does not match filterNames() size " << filterNames.size() << "\n";
            return 1;
        }

        // Cross-check against an independent call to
        // FilterCollection::phot() on the same spectrum, to confirm
        // Cluster::advance() actually wires the two together
        // correctly. Both calls run the exact same deterministic
        // computation on the same (spec, wl) inputs, so the results
        // should be bitwise identical.
        const auto expectedPhot = controls.filters()->phot(controls.specsyn()->wl(), cluster.spec());
        for (std::size_t i = 0; i < phot.size(); ++i)
        {
            if (phot.at(i) != expectedPhot.at(i))
            {
                std::cerr << "testCluster: phot: phot()[" << i << "] = "
                    << phot.at(i) << ", but recomputing FilterCollection::phot() "
                    "on the same spectrum gives " << expectedPhot.at(i) << "\n";
                return 1;
            }
        }

        // Both filters should report a positive value for a genuine,
        // non-zero blackbody spectrum: SLUGTEST.CAM1.G500 is an
        // energy-flux filter (Flambda, the default phot.system, is
        // always >= 0 for a physical spectrum), and
        // ideal_phot_700_1500 is a photon-count filter (also always
        // >= 0)
        for (std::size_t i = 0; i < phot.size(); ++i)
        {
            if (!(phot.at(i) > 0.0))
            {
                std::cerr << "testCluster: phot: phot()[" << i << "] = "
                    << phot.at(i) << ", expected a positive value for filter "
                    << filterNames.at(i) << "\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: phot test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::phot() stays empty when no filter collection
// was requested (SimControls::filters() is null), mirroring
// testClusterSpecFullyStochastic's own check for spec()
static auto testClusterPhotAbsent() -> int
{
    constexpr double ageYr = 1e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);

        if (controls.filters() != nullptr)
        {
            std::cerr << "testCluster: phot: expected SimControls::filters() "
                "to be null for a deck with no [phot] section\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        if (!cluster.phot().empty())
        {
            std::cerr << "testCluster: phot: expected phot() to be empty "
                "when no filter collection was requested\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: photAbsent test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::aV(), Cluster::specExtinct() and
// Cluster::photExtinct() are populated by advance() when extinction is
// requested (extinct.AV/extinct.model given in the input deck). There's
// no reference output to check against yet (that comes with a later,
// dedicated commit) -- this just exercises the whole extinction code
// path end to end and checks the results are physically sane: aV()
// matches the deck's fixed AV, specExtinct() and photExtinct() are the
// right sizes, and extinction makes both dimmer than their unextincted
// counterparts.
static auto testClusterExtinct() -> int
{
    constexpr double ageYr = 1e6;
    constexpr double expectedAV = 1.0;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFileExtinct);
        const io::SimControls controls(inputDeck);

        if (controls.extinct() == nullptr)
        {
            std::cerr << "testCluster: extinct: expected SimControls::extinct() "
                "to be non-null\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);

        if (!utils::approxEqual(cluster.aV(), expectedAV))
        {
            std::cerr << "testCluster: extinct: expected aV() == " << expectedAV
                << ", got " << cluster.aV() << "\n";
            return 1;
        }

        cluster.advance(ageYr);

        // specExtinct() lives on extinct()->wl(), which is spec()'s own
        // wavelength grid (controls.specsyn()->wl()) clipped to the
        // extinction curve's native coverage -- generally narrower than
        // spec() itself, so align by locating where extinct()->wl()
        // starts within spec()'s own grid rather than assuming the two
        // are the same size
        const auto& spec = cluster.spec();
        const auto& specExtinct = cluster.specExtinct();
        const auto& fullWl = controls.specsyn()->wl();
        const auto& extWl = controls.extinct()->wl();
        if (specExtinct.size() != extWl.size())
        {
            std::cerr << "testCluster: extinct: specExtinct() size "
                << specExtinct.size() << " does not match extinct()->wl() size "
                << extWl.size() << "\n";
            return 1;
        }
        const auto offsetIt = std::ranges::find(fullWl, extWl.front());
        if (offsetIt == fullWl.end())
        {
            std::cerr << "testCluster: extinct: test bug: extinct()->wl() "
                "front is not on spec()'s own wavelength grid\n";
            return 1;
        }
        const auto offset = static_cast<std::size_t>(std::distance(fullWl.begin(), offsetIt));
        for (std::size_t i = 0; i < specExtinct.size(); ++i)
        {
            if (!(specExtinct.at(i) <= spec.at(offset + i)))
            {
                std::cerr << "testCluster: extinct: specExtinct()[" << i
                    << "] = " << specExtinct.at(i) << " should be <= spec()["
                    << offset + i << "] = " << spec.at(offset + i) << "\n";
                return 1;
            }
        }

        const auto& phot = cluster.phot();
        const auto& photExtinct = cluster.photExtinct();
        if (photExtinct.size() != phot.size())
        {
            std::cerr << "testCluster: extinct: photExtinct() size "
                << photExtinct.size() << " does not match phot() size "
                << phot.size() << "\n";
            return 1;
        }
        // ideal_phot_700_1500's passband runs past the 912 Angstrom
        // blue edge of testClusterExtinct.in's Calzetti_starburst
        // curve, so its extincted photometry is NaN; every other
        // filter is fully covered, and extinction can only dim it
        const auto filterNames = controls.filters()->filterNames();
        for (std::size_t i = 0; i < phot.size(); ++i)
        {
            if (filterNames.at(i) == "ideal_phot_700_1500")
            {
                if (!std::isnan(photExtinct.at(i)))
                {
                    std::cerr << "testCluster: extinct: photExtinct()[" << i
                        << "] (ideal_phot_700_1500) = " << photExtinct.at(i)
                        << ", expected NaN since its passband runs past the "
                        "extinction curve's edge\n";
                    return 1;
                }
                continue;
            }
            if (!(photExtinct.at(i) <= phot.at(i)))
            {
                std::cerr << "testCluster: extinct: photExtinct()[" << i
                    << "] = " << photExtinct.at(i) << " should be <= phot()["
                    << i << "] = " << phot.at(i) << "\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: extinct test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster::lbol() is populated by advance() when
// SimControls::computeLbol() is true. testClusterLbol.in has "Lbol" as
// the sole entry in phot.filters, so SimControls::filters() itself
// should stay null (see SimControls::readFilters()'s own comment) even
// though computeLbol() is true; it also sets min_stoch_mass, so
// birthNonStochMass_ > 0 and both the stochastic and
// continuously-sampled (utils::PDFIntegrator-based) code paths inside
// computeLbol() actually run.
static auto testClusterLbol() -> int
{
    constexpr double ageYr = 1e6;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFileLbol);
        const io::SimControls controls(inputDeck);

        if (!controls.computeLbol())
        {
            std::cerr << "testCluster: lbol: expected SimControls::computeLbol() "
                "to be true (\"Lbol\" was in phot.filters)\n";
            return 1;
        }
        if (controls.filters() != nullptr)
        {
            std::cerr << "testCluster: lbol: expected SimControls::filters() "
                "to be null when \"Lbol\" is the only entry in phot.filters\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);

        if (cluster.lbol() != 0.0)
        {
            std::cerr << "testCluster: lbol: expected lbol() to be 0 "
                "before advance() has ever run, got " << cluster.lbol() << "\n";
            return 1;
        }

        cluster.advance(ageYr);

        if (!std::isfinite(cluster.lbol()) || cluster.lbol() <= 0.0)
        {
            std::cerr << "testCluster: lbol: expected a finite, positive "
                "lbol() after advance(), got " << cluster.lbol() << "\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: lbol test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster's nebular extinction factor (SimControls::avNebFac(),
// from extinct.neb_factor): with neb_factor = 2, avNeb() is twice aV(),
// specNebExtinct()/lineLumExtinct() are extincted by avNeb() rather than
// aV(), and specExtinct() (the stellar spectrum) still by aV(). Also
// checks that the rng-state constructor replays avNeb() exactly when the
// factor is a genuine (non-delta) distribution, i.e. that both
// constructors draw it in the same position of the rng sequence.
static auto testClusterNebularExtinctFactor() -> int
{
    constexpr double ageYr = 1e7; // an exact hit on the nebular fixture's own tabulated cluster ages
    constexpr double nebFactor = 2.0;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFileExtinct);
        inputDeck.at_path("nebular").as_table()->insert_or_assign("compute_neb", true);
        inputDeck.at_path("nebular").as_table()->insert_or_assign(
            "table", std::string("tests/nebular/assets/nebular_test.h5"));
        inputDeck.at_path("extinct").as_table()->insert_or_assign("neb_factor", nebFactor);
        io::SimControls controls(inputDeck);
        const auto ext = controls.extinct();
        if (ext == nullptr || controls.nebular() == nullptr)
        {
            std::cerr << "testCluster: nebularExtinctFactor: test bug: expected "
                "extinct() and nebular() non-null\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        if (!utils::approxEqual(cluster.avNeb(), nebFactor * cluster.aV()) || cluster.aV() <= 0.0)
        {
            std::cerr << "testCluster: nebularExtinctFactor: expected avNeb() == "
                << nebFactor << " * aV() with aV() > 0, got aV() = " << cluster.aV()
                << ", avNeb() = " << cluster.avNeb() << "\n";
            return 1;
        }
        if (cluster.specExtinct() != ext->applyExtinction(cluster.aV(), cluster.spec()))
        {
            std::cerr << "testCluster: nebularExtinctFactor: expected specExtinct() "
                "to still be extincted by aV()\n";
            return 1;
        }
        if (cluster.specNebExtinct() != ext->applyExtinction(cluster.avNeb(), cluster.specNeb()) ||
            cluster.lineLumExtinct() != ext->applyExtinctionLines(cluster.avNeb(), cluster.lineLum()))
        {
            std::cerr << "testCluster: nebularExtinctFactor: expected specNebExtinct()/"
                "lineLumExtinct() to be extincted by avNeb()\n";
            return 1;
        }
        if (cluster.specNebExtinct() == ext->applyExtinction(cluster.aV(), cluster.specNeb()))
        {
            std::cerr << "testCluster: nebularExtinctFactor: expected specNebExtinct() "
                "to differ from extinction by aV() alone when neb_factor != 1\n";
            return 1;
        }

        // Rng-state replay with a non-delta factor distribution
        controls.setAVNebFac("tests/pdfs/assets/chabrier_imf.toml");
        utils::rng().seed(rngSeed);
        const core::Cluster original(1, 1e4, 0.0, controls);
        const core::Cluster replayed(1, 1e4, 0.0, controls, original.rngState());
        if (original.avNeb() != replayed.avNeb() ||
            original.starMasses() != replayed.starMasses())
        {
            std::cerr << "testCluster: nebularExtinctFactor: expected the rng-state "
                "constructor to replay avNeb() (" << original.avNeb() << " vs "
                << replayed.avNeb() << ") and the stellar masses exactly\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: nebularExtinctFactor test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster's nebular covering factor (Cluster::covFac(), drawn
// from SimControls::nebControls().covFac_): a quiet NaN when nebular
// emission is off; exactly nebular::defaultCovFac by default; with a
// non-delta nebular.cov_fac (uniform on [0.2, 0.8]), a draw within that
// distribution's support, varying from cluster to cluster, replayed
// exactly by the rng-state constructor, and actually used (rather than
// the distribution's mean) when computing lineLum()/specNeb().
static auto testClusterCovFac() -> int
{
    constexpr double ageYr = 1e7; // an exact hit on the nebular fixture's own tabulated cluster ages
    constexpr double covFacLo = 0.2; // support of covFacUniform.toml
    constexpr double covFacHi = 0.8;

    try
    {
        // Nebular emission off (testClusterExtinct.in sets compute_neb =
        // false): covFac() is NaN. Installing a grid afterward must make
        // nebular quantities throw rather than come out NaN.
        {
            io::SimControls controls(toml::parse_file(inputFileExtinct));
            utils::rng().seed(rngSeed);
            core::Cluster cluster(0, 1e3, 0.0, controls);
            if (!std::isnan(cluster.covFac()))
            {
                std::cerr << "testCluster: covFac: expected covFac() to be NaN with "
                    "nebular emission off, got " << cluster.covFac() << "\n";
                return 1;
            }
            // Compute (and cache) the spectra before the grid exists,
            // so the first round of checks below hits the cached path;
            // the second, after another advance(), the uncached one
            cluster.advance(ageYr);
            const auto specBefore = cluster.spec();
            (void)cluster.phot(); // caches photometry too, so photNeb()/photNebExtinct() hit the cached path
            controls.setNebular(std::make_unique<nebular::Nebular>(
                "tests/nebular/assets/nebular_test.h5", "MIST_test", controls));
            const auto nebularAccessorsAllThrow = [&cluster]() -> bool
            {
                const std::array<std::function<void()>, 6> accessors{
                    [&cluster]() -> void { (void)cluster.specNeb(); },
                    [&cluster]() -> void { (void)cluster.specNebExtinct(); },
                    [&cluster]() -> void { (void)cluster.lineLum(); },
                    [&cluster]() -> void { (void)cluster.lineLumExtinct(); },
                    [&cluster]() -> void { (void)cluster.photNeb(); },
                    [&cluster]() -> void { (void)cluster.photNebExtinct(); } };
                for (const auto& accessor : accessors)
                {
                    bool threw = false;
                    try { accessor(); }
                    catch (const std::runtime_error&) { threw = true; }
                    if (!threw) { return false; }
                }
                return true;
            };
            for (const bool cached : { true, false })
            {
                if (!cached) { cluster.advance(2.0 * ageYr); }
                if (!nebularAccessorsAllThrow())
                {
                    std::cerr << "testCluster: covFac: expected every nebular accessor to "
                        "throw for a cluster built before a nebular grid was installed ("
                        << (cached ? "cached" : "uncached") << " spectra)\n";
                    return 1;
                }
                if (cluster.spec().empty() || cluster.phot().empty() ||
                    (cached && cluster.spec() != specBefore))
                {
                    std::cerr << "testCluster: covFac: expected the stellar spec()/phot() "
                        "to stay usable (" << (cached ? "cached" : "uncached") << ")\n";
                    return 1;
                }
            }
        }

        toml::table inputDeck = toml::parse_file(inputFileExtinct);
        inputDeck.at_path("nebular").as_table()->insert_or_assign("compute_neb", true);
        inputDeck.at_path("nebular").as_table()->insert_or_assign(
            "table", std::string("tests/nebular/assets/nebular_test.h5"));

        // An rng state recorded with nebular emission off (no
        // covering-factor draw, standing in for a file written before
        // covering factors were drawn per cluster, when cov_fac could
        // only be a number) replays exactly into nebular-on controls
        // with a delta covering factor: drawing from a delta consumes
        // no rng state, so the draw sequence is unchanged
        {
            const io::SimControls controlsOff(toml::parse_file(inputFileExtinct));
            const io::SimControls controlsOn(inputDeck);
            utils::rng().seed(rngSeed);
            const core::Cluster original(2, 1e4, 0.0, controlsOff);
            const core::Cluster replayed(2, 1e4, 0.0, controlsOn, original.rngState());
            if (replayed.starMasses() != original.starMasses() ||
                replayed.birthMass() != original.birthMass() ||
                replayed.covFac() != nebular::defaultCovFac)
            {
                std::cerr << "testCluster: covFac: expected an rng state recorded with "
                    "nebular off to replay exactly into nebular-on controls, with covFac() = "
                    << nebular::defaultCovFac << ", got covFac() = " << replayed.covFac() << "\n";
                return 1;
            }
        }

        // Default: a delta distribution at nebular::defaultCovFac
        {
            const io::SimControls controls(inputDeck);
            utils::rng().seed(rngSeed);
            const core::Cluster cluster(0, 1e3, 0.0, controls);
            if (cluster.covFac() != nebular::defaultCovFac)
            {
                std::cerr << "testCluster: covFac: expected the default covFac() to be "
                    << nebular::defaultCovFac << ", got " << cluster.covFac() << "\n";
                return 1;
            }
        }

        // A genuine distribution
        inputDeck.at_path("nebular").as_table()->insert_or_assign(
            "cov_fac", std::string("tests/nebular/assets/covFacUniform.toml"));
        const io::SimControls controls(inputDeck);
        utils::rng().seed(rngSeed);
        constexpr int nCluster = 20;
        std::vector<double> covFacs;
        for (int i = 0; i < nCluster; ++i)
        {
            const core::Cluster cluster(static_cast<unsigned long>(i), 1e3, 0.0, controls);
            covFacs.push_back(cluster.covFac());
        }
        const auto [minIt, maxIt] = std::ranges::minmax_element(covFacs);
        if (*minIt < covFacLo || *maxIt > covFacHi || *minIt == *maxIt)
        {
            std::cerr << "testCluster: covFac: expected distinct covFac() draws within ["
                << covFacLo << ", " << covFacHi << "], got min " << *minIt
                << ", max " << *maxIt << "\n";
            return 1;
        }

        utils::rng().seed(rngSeed + 1);
        core::Cluster original(1, 1e4, 0.0, controls);
        const core::Cluster replayed(1, 1e4, 0.0, controls, original.rngState());
        if (original.covFac() != replayed.covFac() ||
            original.starMasses() != replayed.starMasses() ||
            original.aV() != replayed.aV())
        {
            std::cerr << "testCluster: covFac: expected the rng-state constructor to "
                "replay covFac() (" << original.covFac() << " vs " << replayed.covFac()
                << "), aV(), and the stellar masses exactly\n";
            return 1;
        }

        original.advance(ageYr);
        const auto& spec = original.spec();
        const auto [expectedSpecNeb, expectedLineLum] =
            controls.nebular()->getCluster(spec, original.feH(), ageYr, original.covFac());
        const auto [meanSpecNeb, meanLineLum] = controls.nebular()->getCluster(
            spec, original.feH(), ageYr, controls.nebControls().covFac_.expectationValue());
        if (original.specNeb() != expectedSpecNeb || original.lineLum() != expectedLineLum)
        {
            std::cerr << "testCluster: covFac: specNeb()/lineLum() do not match "
                "getCluster() evaluated at the cluster's own covFac()\n";
            return 1;
        }
        if (original.lineLum() == meanLineLum)
        {
            std::cerr << "testCluster: covFac: expected lineLum() to differ from "
                "getCluster() evaluated at the mean covering factor\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: covFac test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that Cluster's own specNeb()/specNebExtinct()/lineLum()/
// lineLumExtinct()/photNeb()/photNebExtinct() agree, bit-for-bit, with an independent
// recomputation via SimControls::nebular()'s own public getCluster(),
// applied to cluster.spec() at cluster.feH() and this test's own known
// age -- mirrors testClusterExtinct()'s own general shape, but for
// nebular emission rather than dust extinction. Reuses
// testClusterExtinct.in (already combining phot + extinct), overriding
// its own [nebular] table to point at tests/nebular/assets/
// nebular_test.h5 (see that fixture's own generator,
// data/tools/cloudy/make_nebular_test_fixture.py, for its schema),
// exactly as testGalaxy.cpp's own testFieldStarsExtinct() overrides
// [extinct] on its own base deck.
static auto testClusterNebular() -> int
{
    constexpr double ageYr = 1e7; // an exact hit on the fixture's own tabulated cluster ages

    try
    {
        toml::table inputDeck = toml::parse_file(inputFileExtinct);
        inputDeck.at_path("nebular").as_table()->insert_or_assign("compute_neb", true);
        inputDeck.at_path("nebular").as_table()->insert_or_assign(
            "table", std::string("tests/nebular/assets/nebular_test.h5"));
        const io::SimControls controls(inputDeck);

        if (controls.nebular() == nullptr)
        {
            std::cerr << "testCluster: nebular: expected SimControls::nebular() "
                "to be non-null\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, 1e4, 0.0, controls);
        cluster.advance(ageYr);

        // Force spec()/specExtinct() current before independently
        // recomputing from them, exactly as Cluster::computeSpec()
        // itself does internally (spec_ before specNeb_/specNebExtinct_)
        const auto& spec = cluster.spec();
        const auto [expectedSpecNeb, expectedLineLum] =
            controls.nebular()->getCluster(spec, cluster.feH(), ageYr, cluster.covFac());

        if (cluster.specNeb() != expectedSpecNeb)
        {
            std::cerr << "testCluster: nebular: specNeb() does not match the "
                "independently-recomputed getCluster() result\n";
            return 1;
        }
        if (cluster.lineLum() != expectedLineLum)
        {
            std::cerr << "testCluster: nebular: lineLum() does not match the "
                "independently-recomputed getCluster() result\n";
            return 1;
        }
        if (std::reduce(expectedSpecNeb.begin(), expectedSpecNeb.end(), 0.0) <= 0.0)
        {
            std::cerr << "testCluster: nebular: expected a non-zero specNeb()\n";
            return 1;
        }

        const auto ext = controls.extinct();
        if (ext == nullptr)
        {
            std::cerr << "testCluster: nebular: test bug: expected "
                "extinct() non-null\n";
            return 1;
        }
        const auto expectedSpecNebExtinct = ext->applyExtinction(cluster.avNeb(), cluster.specNeb());
        if (cluster.specNebExtinct() != expectedSpecNebExtinct)
        {
            std::cerr << "testCluster: nebular: specNebExtinct() does not match "
                "ext->applyExtinction(avNeb(), specNeb())\n";
            return 1;
        }
        const auto expectedLineLumExtinct = ext->applyExtinctionLines(cluster.avNeb(), cluster.lineLum());
        if (cluster.lineLumExtinct() != expectedLineLumExtinct)
        {
            std::cerr << "testCluster: nebular: lineLumExtinct() does not match "
                "ext->applyExtinctionLines(avNeb(), lineLum())\n";
            return 1;
        }

        if (controls.filters() == nullptr)
        {
            std::cerr << "testCluster: nebular: test bug: expected "
                "filters() non-null\n";
            return 1;
        }
        const auto expectedPhotNeb =
            controls.filters()->photNebular(controls.specsyn()->wlObs(), cluster.specNeb());
        if (cluster.photNeb() != expectedPhotNeb)
        {
            std::cerr << "testCluster: nebular: photNeb() does not match "
                "filters->phot(wlObs(), specNeb())\n";
            return 1;
        }
        const auto expectedPhotNebExtinct = controls.filters()->photNebular(
            ext->wlObs(), cluster.specNebExtinct(), controls.specsyn()->wlObs());
        if (!samePhot(cluster.photNebExtinct(), expectedPhotNebExtinct))
        {
            std::cerr << "testCluster: nebular: photNebExtinct() does not match "
                "filters->phot(ext->wlObs(), specNebExtinct(), specsyn()->wlObs())\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: nebular test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Unit test for Extinct's own line-luminosity extinction support
// (extinctLines_/applyExtinctionLines()/applyExtinctionCtsLines()),
// exercised through controls.extinct() directly rather than through
// Cluster (which does not yet apply extinction to line luminosities
// itself). Reuses the same testClusterExtinct.in + nebular-fixture-
// override combination as testClusterNebular() above, so both
// extinct() and nebular() are non-null. Independently re-derives the
// expected per-line extinction from the extinction curve's own raw
// HDF5 data (bypassing Extinct entirely, mirroring
// tests/extinct/testExtinct.hpp's own ground-truth strategy): both
// Extinct's internal interpolator and this test's own rawInterp are
// the exact same Interpolator1D<1> built from the exact same
// (wlRaw, kappaRaw), so they agree at any shared query point, not
// just the native grid's own nodes -- letting norm (the V-band
// normalization factor Extinct's own normalize() applies internally,
// otherwise unobservable) be recovered from a single reference point
// on controls.extinct()->wl()/extinct(), with no need to hit an exact
// native-grid wavelength.
static auto testClusterExtinctLines() -> int
{
    try
    {
        toml::table inputDeck = toml::parse_file(inputFileExtinct);
        inputDeck.at_path("nebular").as_table()->insert_or_assign("compute_neb", true);
        inputDeck.at_path("nebular").as_table()->insert_or_assign(
            "table", std::string("tests/nebular/assets/nebular_test.h5"));
        const io::SimControls controls(inputDeck);

        const auto ext = controls.extinct();
        if (ext == nullptr)
        {
            std::cerr << "testCluster: extinct lines: test bug: expected "
                "SimControls::extinct() to be non-null\n";
            return 1;
        }
        if (controls.nebular() == nullptr)
        {
            std::cerr << "testCluster: extinct lines: test bug: expected "
                "SimControls::nebular() to be non-null\n";
            return 1;
        }

        // Ground truth: the same curve's raw (wavelength, kappa) data,
        // read directly from the HDF5 file -- see
        // tests/extinct/testExtinct.hpp's own identical read, for the
        // same "Calzetti_starburst" curve testClusterExtinct.in itself
        // names as extinct.model
        // NOLINTBEGIN(misc-include-cleaner) -- see HDF5Utils.hpp's own comment
        const hid_t file = H5Fopen("data/extinct/extinct.h5", H5F_ACC_RDONLY, H5P_DEFAULT);
        const hid_t grp = H5Gopen2(file, "Calzetti_starburst", H5P_DEFAULT);
        const auto wlRaw = utils::readDataset1D(grp, "wavelength", "testCluster");
        const auto kappaRaw = utils::readDataset1D(grp, "kappa", "testCluster");
        H5Gclose(grp);
        H5Fclose(file);
        // NOLINTEND(misc-include-cleaner)
        const interp::Interpolator1D<1> rawInterp(wlRaw, kappaRaw);

        // Recover normalize()'s own scale factor from a single
        // reference point already on ext.wl()/ext.extinct() -- see
        // this function's own docstring for why any point works
        const double refWl = ext->wl().front();
        const double norm = ext->extinct().front() / rawInterp(refWl);

        const auto& lineWl = controls.nebular()->lineWl();
        std::vector<double> expectedExtinctLines(lineWl.size());
        std::vector<double> lineLum(lineWl.size());
        for (std::size_t ell = 0; ell < lineWl.size(); ++ell)
        {
            expectedExtinctLines.at(ell) =
                (lineWl.at(ell) >= rawInterp.xMin() && lineWl.at(ell) <= rawInterp.xMax()) ?
                norm * rawInterp(lineWl.at(ell)) : 0.0;
            lineLum.at(ell) = 1.0 + static_cast<double>(ell); // varied, easy-to-check values
        }

        // applyExtinctionLines(): each line multiplied by
        // exp(-A_V * expectedExtinctLines) at a known, single A_V
        constexpr double AV = 1.3; // NOLINT(readability-identifier-naming) -- see Extinct::applyExtinction()'s own identical NOLINT
        const auto result = ext->applyExtinctionLines(AV, lineLum);
        if (result.size() != lineWl.size())
        {
            std::cerr << "testCluster: extinct lines: applyExtinctionLines() "
                "returned " << result.size() << " lines, expected "
                << lineWl.size() << "\n";
            return 1;
        }
        for (std::size_t ell = 0; ell < lineWl.size(); ++ell)
        {
            const double expected = lineLum.at(ell) *
                std::exp(-AV * expectedExtinctLines.at(ell));
            if (!utils::approxEqual(result.at(ell), expected))
            {
                std::cerr << "testCluster: extinct lines: applyExtinctionLines() "
                    "line " << ell << " = " << result.at(ell) << ", expected "
                    << expected << "\n";
                return 1;
            }
        }

        // applyExtinctionCtsLines(): testClusterExtinct.in sets
        // extinct.AV but not extinct.AV_field, so avDistField() is a
        // valid delta at A_V = 0 (see SimControls::readExtinct()'s own
        // comment) -- computeExtinctionFacCtsLines() treats this as
        // the degenerate case A_V = 0, so every line should come back
        // completely unattenuated (exp(0) = 1), exactly like
        // testExtinctApplyExtinctionCtsInvalid()'s own analogous
        // finding for the spectral (non-line) case
        const auto ctsResult = ext->applyExtinctionCtsLines(lineLum);
        if (ctsResult.size() != lineWl.size())
        {
            std::cerr << "testCluster: extinct lines: applyExtinctionCtsLines() "
                "returned " << ctsResult.size() << " lines, expected "
                << lineWl.size() << "\n";
            return 1;
        }
        for (std::size_t ell = 0; ell < lineWl.size(); ++ell)
        {
            if (!utils::approxEqual(ctsResult.at(ell), lineLum.at(ell)))
            {
                std::cerr << "testCluster: extinct lines: applyExtinctionCtsLines() "
                    "line " << ell << " = " << ctsResult.at(ell) << ", expected "
                    "unattenuated " << lineLum.at(ell) << "\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: extinct lines test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::yields()'s stochastic (individually-sampled)
// contribution by comparing against an independent recomputation from
// deadStarMasses() and SimControls::yields()'s own yieldSum() --
// mirrors testClusterExtinctLines()'s own "bit-for-bit independent
// recomputation" style. Uses testCluster.in unmodified -- its own
// min_stoch_mass defaults to 0, so the whole population is stochastic,
// same as testClusterSpecFullyStochastic()'s own setup -- with a
// single ccsn/sukhbold_test yield channel added; at ageYr = 5e6,
// testClusterAdvance() (same base deck/mass/age) already confirms
// some stars have died, and the turnoff mass at that age (~70 Msun)
// lies within sukhbold_test's own native range ([18.2, 100]). Sets
// yields.no_decay = true: this test is about the accumulation logic
// (that every dead star's own yield ends up in yields_ exactly once),
// not about radioactive decay -- see testClusterYieldsStochasticDecay()
// for a dedicated test of the latter.
static auto testClusterYieldsStochastic() -> int
{
    constexpr double ageYr = 5e6;
    constexpr double clusterMass = 1e4;
    constexpr double tol = 1e-9;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "no_decay", true },
        });
        const io::SimControls controls(inputDeck);

        if (controls.yields() == nullptr)
        {
            std::cerr << "testCluster: yieldsStochastic: expected yields() non-null\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);

        if (std::reduce(cluster.yields().begin(), cluster.yields().end(), 0.0) != 0.0)
        {
            std::cerr << "testCluster: yieldsStochastic: expected yields() all zero "
                "before advance() has ever run\n";
            return 1;
        }

        cluster.advance(ageYr);

        const auto& dead = cluster.deadStarMasses();
        if (dead.empty())
        {
            std::cerr << "testCluster: yieldsStochastic: expected some dead stars at "
                << ageYr << " yr\n";
            return 1;
        }

        // Independently recompute the expected total by summing
        // controls.yields()->yieldSum() over every dead star
        const std::size_t niso = controls.yields()->isotopes().size();
        std::vector<double> expected(niso, 0.0);
        for (const double m : dead)
        {
            const auto sum = controls.yields()->yieldSum(m, cluster.feH());
            for (std::size_t j = 0; j < niso; ++j) { expected[j] += sum[j]; }
        }

        const auto& actual = cluster.yields();
        if (actual.size() != expected.size())
        {
            std::cerr << "testCluster: yieldsStochastic: yields() has size " <<
                actual.size() << ", expected " << expected.size() << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < niso; ++j)
        {
            if (std::abs(actual[j] - expected[j]) > tol * std::max(1.0, std::abs(expected[j])))
            {
                std::cerr << "testCluster: yieldsStochastic: yields()[" << j << "] = " <<
                    actual[j] << ", expected " << expected[j] << "\n";
                return 1;
            }
        }
        if (std::reduce(expected.begin(), expected.end(), 0.0) <= 0.0)
        {
            std::cerr << "testCluster: yieldsStochastic: expected a positive total yield\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsStochastic test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::yields()'s continuously-sampled (non-stochastic)
// contribution by comparing against an independent recomputation using
// the same live-mass-range-difference and utils::PDFIntegrator
// machinery Cluster::computeYields() itself uses internally. Sets
// min_stoch_mass to chabrier.toml's own maximum mass (120), exactly as
// tests/core/assets/testClusterSpecsynFullNonStoch.in's own comment
// describes, to force fracStochMass_ to exactly 0 -- the whole
// population ends up continuously-sampled, starMasses()/
// deadStarMasses() both staying empty throughout, isolating this path
// from testClusterYieldsStochastic()'s own. Sets yields.no_decay =
// true for the same reason testClusterYieldsStochastic() does -- see
// its own comment; testClusterYieldsNonStochasticDecay() covers decay
// for this (continuously-sampled) population specifically.
static auto testClusterYieldsNonStochastic() -> int
{
    constexpr double ageYr = 5e6;
    constexpr double clusterMass = 1e4;
    constexpr double tol = 1e-9;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "no_decay", true },
        });
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);

        if (!cluster.starMasses().empty())
        {
            std::cerr << "testCluster: yieldsNonStochastic: expected an empty "
                "starMasses() with min_stoch_mass at the IMF's own maximum\n";
            return 1;
        }

        cluster.advance(ageYr);

        if (!cluster.deadStarMasses().empty())
        {
            std::cerr << "testCluster: yieldsNonStochastic: expected an empty "
                "deadStarMasses(): no star should ever be individually sampled\n";
            return 1;
        }

        // Live mass range at birth and at ageYr, read from this
        // cluster's own tracks() -- exactly what computeYields()
        // itself queries (see its own comment). Both are single
        // intervals sharing the same lower bound for this track
        // fixture at these ages (only the upper "turnoff" bound
        // shrinks with age); verified below, rather than assumed,
        // since that is what lets a plain (turnoffNow, turnoffBirth]
        // stand in for the general (possibly multi-segment) set
        // difference computeYields() itself computes.
        const auto& tr = cluster.tracks();
        const auto birthRange = tr.liveMassRange(tr.logTMin());
        const auto nowRange = tr.liveMassRange(
            std::max(std::log10(ageYr), tr.logTMin()));
        if (birthRange.size() != 1 || nowRange.size() != 1 ||
            birthRange.front().first != nowRange.front().first)
        {
            std::cerr << "testCluster: yieldsNonStochastic: live mass range shape "
                "assumption violated -- test needs updating\n";
            return 1;
        }
        const double m0 = nowRange.front().second;
        const double m1 = std::min(birthRange.front().second, controls.minStochMass());
        if (m0 >= m1)
        {
            std::cerr << "testCluster: yieldsNonStochastic: expected a non-empty "
                "died-since-birth mass range at " << ageYr << " yr\n";
            return 1;
        }

        const std::size_t niso = controls.yields()->isotopes().size();
        const std::function<std::vector<double>(double)> integrand =
            [&controls, &cluster](const double m) -> std::vector<double>
            { return controls.yields()->yieldSum(m, cluster.feH()); };
        const utils::PDFIntegrator<std::function<std::vector<double>(double)>> integrator(
            controls.imf(), integrand, niso,
            false, controls.intMaxIter(), controls.intAbsTol(), controls.intRelTol());
        const auto integral = integrator.integrate(m0, m1);

        const auto& actual = cluster.yields();
        if (actual.size() != niso)
        {
            std::cerr << "testCluster: yieldsNonStochastic: yields() has size " <<
                actual.size() << ", expected " << niso << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < niso; ++j)
        {
            const double expected = integral[j] * clusterMass / controls.nonStochIMFMass(); // imf() is normalized by number, so the integral is per star
            if (std::abs(actual[j] - expected) > tol * std::max(1.0, std::abs(expected)))
            {
                std::cerr << "testCluster: yieldsNonStochastic: yields()[" << j << "] = " <<
                    actual[j] << ", expected " << expected << "\n";
                return 1;
            }
        }
        if (std::reduce(actual.begin(), actual.end(), 0.0) <= 0.0)
        {
            std::cerr << "testCluster: yieldsNonStochastic: expected a positive total yield\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsNonStochastic test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Regression test: verify that stochastic deaths from an earlier
// advance() call are not silently lost when yields() is never called
// in between two advance() calls. Before computeYields() was moved to
// run eagerly at the end of advance() itself (see lastYieldTime_'s own
// comment), mDead_ -- which only ever holds the deaths from the single
// most recently advance() call, see updateLivingStars()'s own comment
// -- would be overwritten by the second advance() call's own
// updateLivingStars() before ever being consumed into yields_, since
// nothing but a lazy yields() call used to trigger that consumption.
// Same base setup as testClusterYieldsStochastic(), but splits its own
// single advance(ageYr) into several steps (rather than guessing a
// single split point likely to straddle a death, which proved fragile
// against this rngSeed's own draw), deliberately never calling
// yields() until after all of them. Sets yields.no_decay = true for
// the same reason testClusterYieldsStochastic() does -- see its own
// comment: this test is about mDead_ accumulation across advance()
// calls, not decay.
static auto testClusterYieldsMultipleAdvanceCalls() -> int
{
    constexpr double ageYr = 5e6;
    constexpr std::size_t nSteps = 5;
    // 10x testClusterYieldsStochastic()'s own clusterMass: at this
    // rngSeed, that smaller cluster's own most massive stars turn out
    // to all die within the last of these steps (empirically, none
    // before it) -- a bigger cluster samples further into the IMF's
    // own tail, giving some stars massive (and so short-lived) enough
    // to have already died in an earlier step too.
    constexpr double clusterMass = 1e5;
    constexpr double tol = 1e-9;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "no_decay", true },
        });
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);

        const std::size_t niso = controls.yields()->isotopes().size();
        std::vector<double> expected(niso, 0.0);
        bool sawEarlyDeath = false;

        // Advance in nSteps equal steps, deliberately not calling
        // yields() until after the last one -- every step but the
        // last, having at least one death, is exactly the scenario
        // that used to lose that step's own mDead_ once yields() was
        // only ever computed lazily (see lastYieldTime_'s own comment)
        for (std::size_t s = 1; s <= nSteps; ++s)
        {
            cluster.advance(ageYr * static_cast<double>(s) / static_cast<double>(nSteps));
            const auto dead = cluster.deadStarMasses();
            if (!dead.empty() && s < nSteps) { sawEarlyDeath = true; }
            for (const double m : dead)
            {
                const auto sum = controls.yields()->yieldSum(m, cluster.feH());
                for (std::size_t j = 0; j < niso; ++j) { expected[j] += sum[j]; }
            }
        }
        if (!sawEarlyDeath)
        {
            std::cerr << "testCluster: yieldsMultipleAdvanceCalls: test bug: expected "
                "some dead stars before the last of " << nSteps << " advance() calls\n";
            return 1;
        }

        const auto& actual = cluster.yields();
        if (actual.size() != expected.size())
        {
            std::cerr << "testCluster: yieldsMultipleAdvanceCalls: yields() has size " <<
                actual.size() << ", expected " << expected.size() << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < niso; ++j)
        {
            if (std::abs(actual[j] - expected[j]) > tol * std::max(1.0, std::abs(expected[j])))
            {
                std::cerr << "testCluster: yieldsMultipleAdvanceCalls: yields()[" << j <<
                    "] = " << actual[j] << ", expected " << expected[j] <<
                    " -- deaths from the first advance() call may have been lost\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsMultipleAdvanceCalls test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::yields()'s stochastic contribution when radioactive
// decay is enabled (yields.no_decay left at its default, false) --
// same base setup as testClusterYieldsStochastic(), but independently
// recomputes the expected total using deadStarMasses()/
// deadStarDeathTimes() together, passing dtDecay = curTime - tDied to
// yieldSum() for each dead star, exactly as Cluster::computeYields()
// itself does (see its own comment). curTime is ageYr here, since
// formTime() is 0.
static auto testClusterYieldsStochasticDecay() -> int
{
    constexpr double ageYr = 5e6;
    constexpr double clusterMass = 1e4;
    constexpr double tol = 1e-9;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "min_isotope_lifetime", 0.0 }, // track Co56/Ni56 explicitly rather than skipping them
        });
        const io::SimControls controls(inputDeck);

        if (controls.noDecay())
        {
            std::cerr << "testCluster: yieldsStochasticDecay: test bug: expected "
                "noDecay() == false by default\n";
            return 1;
        }

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        cluster.advance(ageYr);

        const auto& dead = cluster.deadStarMasses();
        const auto& tDied = cluster.deadStarDeathTimes();
        if (dead.empty())
        {
            std::cerr << "testCluster: yieldsStochasticDecay: expected some dead stars at "
                << ageYr << " yr\n";
            return 1;
        }

        const std::size_t niso = controls.yields()->isotopes().size();
        std::vector<double> expected(niso, 0.0);
        for (std::size_t i = 0; i < dead.size(); ++i)
        {
            const double dtDecay = ageYr - tDied[i];
            const auto sum = controls.yields()->yieldSum(dead[i], cluster.feH(), dtDecay);
            for (std::size_t j = 0; j < niso; ++j) { expected[j] += sum[j]; }
        }

        const auto& actual = cluster.yields();
        if (actual.size() != expected.size())
        {
            std::cerr << "testCluster: yieldsStochasticDecay: yields() has size " <<
                actual.size() << ", expected " << expected.size() << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < niso; ++j)
        {
            if (std::abs(actual[j] - expected[j]) > tol * std::max(1.0, std::abs(expected[j])))
            {
                std::cerr << "testCluster: yieldsStochasticDecay: yields()[" << j << "] = " <<
                    actual[j] << ", expected " << expected[j] << "\n";
                return 1;
            }
        }

        // Sanity check that decay actually changed something relative
        // to the no-decay total, computed the same way but with
        // dtDecay = 0 -- otherwise this test could pass vacuously if,
        // e.g., dtDecay were silently always 0.
        std::vector<double> expectedNoDecay(niso, 0.0);
        for (const double m : dead)
        {
            const auto sum = controls.yields()->yieldSum(m, cluster.feH(), 0.0);
            for (std::size_t j = 0; j < niso; ++j) { expectedNoDecay[j] += sum[j]; }
        }
        bool anyDifference = false;
        for (std::size_t j = 0; j < niso; ++j)
        {
            if (std::abs(expected[j] - expectedNoDecay[j]) > tol) { anyDifference = true; break; }
        }
        if (!anyDifference)
        {
            std::cerr << "testCluster: yieldsStochasticDecay: decayed and undecayed "
                "totals are identical -- test is not exercising decay\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsStochasticDecay test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Largest per-isotope difference between two yield vectors: relative
// for entries above 1e-6 of ref's own largest magnitude, and absolute
// in units of that magnitude for the rest; infinite if got has any
// non-finite entry
static auto maxYieldDiff(const std::vector<double>& got, const std::vector<double>& ref) -> double
{
    const double scale = std::abs(std::ranges::max(ref, {}, [](const double v) -> double { return std::abs(v); }));
    double worst = 0.0;
    for (std::size_t i = 0; i < ref.size(); ++i)
    {
        if (!std::isfinite(got.at(i))) { return std::numeric_limits<double>::infinity(); }
        const double diff = std::abs(ref.at(i)) <= 1e-6 * scale ?
            std::abs(got.at(i) - ref.at(i)) / scale :
            std::abs((got.at(i) / ref.at(i)) - 1.0);
        worst = std::max(worst, diff);
    }
    return worst;
}

// Verify that the continuously-sampled population's yields are
// converged at the integrator's own default tolerances: with
// min_stoch_mass at the IMF's own maximum (so every star is
// continuously sampled) and ccsn + massive_star_winds yields, the
// yields after each of several steps must match a reference computed
// with tight tolerances to within a few times intRelTol(). Each step integrates
// over only the narrow range of masses that died since the last one,
// so the raw per-star integral is far below intAbsTol(); before its
// integrand was made dimensionless (see utils::integrateScaled()),
// the integrator accepted its first, unresolved estimate here.
// no_decay keeps the reference cheap to compute.
static auto testClusterYieldsConverged() -> int
{
    const std::vector<double> ages{ 4e6, 6e6, 1e7, 2e7, 5e7 };
    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "channel2", toml::table{ { "channel", "massive_star_winds" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "no_decay", true },
        });
        // intAbsTol() is left at its default -- that is what is under
        // test -- but intRelTol() is tightened, so that a properly
        // converged result is well within the threshold below while an
        // unresolved first estimate is well outside it
        io::SimControls controls(inputDeck);
        controls.setIntRelTol(1e-3);
        const double threshold = 3.0 * controls.intRelTol();
        io::SimControls tight(inputDeck);
        tight.setIntAbsTol(1e-8);
        tight.setIntRelTol(1e-6);
        tight.setIntMaxIter(2000);

        core::Cluster cluster(0, 1e4, 0.0, controls);
        core::Cluster reference(0, 1e4, 0.0, tight);
        for (const double age : ages)
        {
            cluster.advance(age);
            reference.advance(age);
            const double diff = maxYieldDiff(cluster.yields(), reference.yields());
            if (diff > threshold)
            {
                std::cerr << "testCluster: yieldsConverged: at age " << age << " yr, yields "
                    "differ from a tightly converged reference by up to " << diff << "\n";
                return 1;
            }
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsConverged test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify Cluster::yields()'s continuously-sampled contribution when
// radioactive decay is enabled -- same base setup as
// testClusterYieldsNonStochastic(), but independently recomputes the
// expected total using dtDecay(m) = curTime - formTime -
// tracks()->starLifetime(m, feH), exactly as Cluster::yieldStar()
// itself does (see its own comment). No mass-grid clamping is needed
// here (unlike testClusterStarDeathTimes()'s own): the mass range
// integrated over is always a subset of the tracks' own tabulated
// grid, by construction -- see computeYields()'s own comment.
static auto testClusterYieldsNonStochasticDecay() -> int
{
    constexpr double ageYr = 5e6;
    constexpr double clusterMass = 1e4;
    constexpr double tol = 1e-9;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        inputDeck.insert("yields", toml::table{
            { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "sukhbold_test" } } },
            { "registry", std::string(yieldsRegistry) },
            { "min_isotope_lifetime", 0.0 }, // track Co56/Ni56 explicitly rather than skipping them
        });
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        cluster.advance(ageYr);
        const auto& tr = cluster.tracks();

        if (!cluster.deadStarMasses().empty())
        {
            std::cerr << "testCluster: yieldsNonStochasticDecay: expected an empty "
                "deadStarMasses(): no star should ever be individually sampled\n";
            return 1;
        }

        // Same live-mass-range-difference setup as
        // testClusterYieldsNonStochastic() -- see its own comment
        const auto birthRange = tr.liveMassRange(tr.logTMin());
        const auto nowRange = tr.liveMassRange(std::max(std::log10(ageYr), tr.logTMin()));
        if (birthRange.size() != 1 || nowRange.size() != 1 ||
            birthRange.front().first != nowRange.front().first)
        {
            std::cerr << "testCluster: yieldsNonStochasticDecay: live mass range shape "
                "assumption violated -- test needs updating\n";
            return 1;
        }
        const double m0 = nowRange.front().second;
        const double m1 = std::min(birthRange.front().second, controls.minStochMass());
        if (m0 >= m1)
        {
            std::cerr << "testCluster: yieldsNonStochasticDecay: expected a non-empty "
                "died-since-birth mass range at " << ageYr << " yr\n";
            return 1;
        }

        const std::size_t niso = controls.yields()->isotopes().size();
        const std::function<std::vector<double>(double)> integrand =
            [&controls, &cluster, &tr](const double m) -> std::vector<double>
            {
                const double dtDecay = ageYr - cluster.formTime() - tr.starLifetime(m);
                return controls.yields()->yieldSum(m, cluster.feH(), dtDecay);
            };
        const utils::PDFIntegrator<std::function<std::vector<double>(double)>> integrator(
            controls.imf(), integrand, niso,
            false, controls.intMaxIter(), controls.intAbsTol(), controls.intRelTol());
        const auto integral = integrator.integrate(m0, m1);

        const auto& actual = cluster.yields();
        if (actual.size() != niso)
        {
            std::cerr << "testCluster: yieldsNonStochasticDecay: yields() has size " <<
                actual.size() << ", expected " << niso << "\n";
            return 1;
        }
        for (std::size_t j = 0; j < niso; ++j)
        {
            const double expected = integral[j] * clusterMass / controls.nonStochIMFMass(); // imf() is normalized by number, so the integral is per star
            if (std::abs(actual[j] - expected) > tol * std::max(1.0, std::abs(expected)))
            {
                std::cerr << "testCluster: yieldsNonStochasticDecay: yields()[" << j << "] = " <<
                    actual[j] << ", expected " << expected << "\n";
                return 1;
            }
        }

        // Sanity check that decay actually changed something relative
        // to the no-decay total -- see
        // testClusterYieldsStochasticDecay()'s own identical check
        const std::function<std::vector<double>(double)> integrandNoDecay =
            [&controls, &cluster](const double m) -> std::vector<double>
            { return controls.yields()->yieldSum(m, cluster.feH(), 0.0); };
        const utils::PDFIntegrator<std::function<std::vector<double>(double)>> integratorNoDecay(
            controls.imf(), integrandNoDecay, niso,
            false, controls.intMaxIter(), controls.intAbsTol(), controls.intRelTol());
        const auto integralNoDecay = integratorNoDecay.integrate(m0, m1);
        bool anyDifference = false;
        for (std::size_t j = 0; j < niso; ++j)
        {
            if (std::abs(integral[j] - integralNoDecay[j]) > tol) { anyDifference = true; break; }
        }
        if (!anyDifference)
        {
            std::cerr << "testCluster: yieldsNonStochasticDecay: decayed and undecayed "
                "totals are identical -- test is not exercising decay\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: yieldsNonStochasticDecay test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that the continuously-sampled (non-stochastic) and
// individually-sampled (stochastic) treatments of the same population
// agree: a fully continuous 1e5 Msun cluster (stars.min_stoch_mass at
// the IMF's own maximum) should have the same lbol() and total spectrum
// (summed over wavelength) as the mean of several fully stochastic ones
// (min_stoch_mass at the IMF's own minimum), to within their stochastic
// scatter (~3% per draw at this mass and age). This is a regression
// test for the continuous-population integrals omitting the IMF's own
// mean stellar mass (imf() is normalized by number, so an integral
// against it is per star, not per unit mass), which made the continuous
// population ~30% too faint.
static auto testClusterLbolContinuousMatchesStochastic() -> int
{
    constexpr double clusterMass = 1e5;
    constexpr double ageYr = 1e7;
    constexpr int nDraw = 4;
    constexpr double tol = 0.05;

    try
    {
        auto makeControls = [](const double minStochMass) -> io::SimControls {
            toml::table inputDeck = toml::parse_file(inputFileLbol);
            inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", minStochMass);
            return io::SimControls(inputDeck);
        };
        auto lbolAndSpecSum = [](core::Cluster& cluster) -> std::pair<double, double> {
            const auto& spec = cluster.spec();
            return { cluster.lbol(), std::reduce(spec.begin(), spec.end(), 0.0) };
        };

        const io::SimControls ctsControls = makeControls(120.0);
        utils::rng().seed(rngSeed);
        core::Cluster ctsCluster(0, clusterMass, 0.0, ctsControls);
        ctsCluster.advance(ageYr);
        const auto [ctsLbol, ctsSpec] = lbolAndSpecSum(ctsCluster);

        const io::SimControls stochControls = makeControls(0.08);
        double stochLbol = 0.0;
        double stochSpec = 0.0;
        for (int i = 0; i < nDraw; ++i)
        {
            core::Cluster stochCluster(static_cast<unsigned long>(i), clusterMass, 0.0, stochControls);
            stochCluster.advance(ageYr);
            const auto [l, s] = lbolAndSpecSum(stochCluster);
            stochLbol += l / nDraw;
            stochSpec += s / nDraw;
        }

        int result = 0;
        if (std::abs(ctsLbol / stochLbol - 1.0) > tol)
        {
            std::cerr << "testCluster: lbolContinuousMatchesStochastic: continuous lbol() "
                << ctsLbol << " vs mean stochastic " << stochLbol << "\n";
            result = 1;
        }
        if (std::abs(ctsSpec / stochSpec - 1.0) > tol)
        {
            std::cerr << "testCluster: lbolContinuousMatchesStochastic: continuous summed "
                "spec() " << ctsSpec << " vs mean stochastic " << stochSpec << "\n";
            result = 1;
        }
        return result;
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: lbolContinuousMatchesStochastic test failed: "
            << error.what() << "\n";
        return 1;
    }
}

// Verify that a newly constructed cluster, which has not yet been
// advanced in time, reports zero cumulative supernovae.
static auto testClusterCumSNeAtBirth() -> int
{
    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        const core::Cluster cluster(0, 1e4, 0.0, controls);

        if (cluster.cumSNe() != 0.0)
        {
            std::cerr << "testCluster: cumSNe at birth: expected 0, got "
                << cluster.cumSNe() << "\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: cumSNe at birth test failed: "
            << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify cumSNe() for a fully stochastic cluster: with SNe restricted
// to 8-40 Msun via feedback.sn_mass_range, the count at each time t
// should equal the number of stars sampled at birth with a mass in
// that range and a death time before t. advance() is called twice
// before cumSNe() is first read, since the stochastic count relies on
// deadStarMasses(), which each advance() call overwrites -- so this
// also checks that no deaths are lost when cumSNe() is not read after
// every advance() call.
static auto testClusterCumSNeStochastic() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr double snMin = 8.0;
    constexpr double snMax = 40.0;
    constexpr std::array<double, 3> times = { 5e6, 1e7, 3e7 };

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.insert("feedback", toml::table{
            { "sn_mass_range", toml::array{ snMin, snMax } } });
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);

        // Expected count of SNe by time t, from the stars sampled at
        // birth -- copied now, since advance() removes dead stars
        const std::vector<double> masses = cluster.starMasses();
        const std::vector<double> tDeath = cluster.starDeathTimes();
        auto expectedSNe = [&masses, &tDeath](const double t) -> double {
            double n = 0.0;
            for (std::size_t i = 0; i < masses.size(); ++i)
            {
                if (masses[i] >= snMin && masses[i] <= snMax && tDeath[i] < t) { n += 1.0; } // NOLINT(cppcoreguidelines-pro-bounds-avoid-unchecked-container-access) -- i < masses.size() == tDeath.size()
            }
            return n;
        };

        int result = 0;
        cluster.advance(times[0]);
        for (std::size_t k = 1; k < times.size(); ++k)
        {
            cluster.advance(times.at(k));
            const double expected = expectedSNe(times.at(k));
            if (cluster.cumSNe() != expected)
            {
                std::cerr << "testCluster: cumSNeStochastic: cumSNe() at t = " << times.at(k)
                    << " is " << cluster.cumSNe() << ", expected " << expected << "\n";
                result = 1;
            }
        }
        if (expectedSNe(times.back()) <= 0.0)
        {
            std::cerr << "testCluster: cumSNeStochastic: test bug: expected some SNe by t = "
                << times.back() << "\n";
            result = 1;
        }
        return result;
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: cumSNeStochastic test failed: " << error.what() << "\n";
        return 1;
    }
}

// Verify cumSNe() for a fully continuously-sampled cluster: with SNe
// restricted to 8-40 Msun via feedback.sn_mass_range, the count should
// equal the number of stars in the part of the mass range that has
// died since birth that lies within 8-40 Msun: the IMF's own integral
// there (a number fraction) times the cluster's own number of stars,
// its mass divided by nonStochIMFMass().
// As in testClusterCumSNeStochastic, advance() is called twice before
// cumSNe() is read, the first time at an age by which part of the
// 8-40 Msun range has already died, so that the second call's own
// increment must start from where the first left off.
static auto testClusterCumSNeNonStochastic() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr double snMin = 8.0;
    constexpr double snMax = 40.0;
    constexpr double ageYr = 2e7;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        inputDeck.insert("feedback", toml::table{
            { "sn_mass_range", toml::array{ snMin, snMax } } });
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        cluster.advance(0.5 * ageYr);
        cluster.advance(ageYr);

        // Mass range that has died since birth -- see
        // testClusterYieldsNonStochastic's own comment for why this is
        // a single interval (turnoffNow, turnoffBirth] here
        const auto& tr = cluster.tracks();
        const auto birthRange = tr.liveMassRange(tr.logTMin());
        const auto nowRange = tr.liveMassRange(std::log10(ageYr));
        if (birthRange.size() != 1 || nowRange.size() != 1 ||
            birthRange.front().first != nowRange.front().first)
        {
            std::cerr << "testCluster: cumSNeNonStochastic: live mass range shape "
                "assumption violated -- test needs updating\n";
            return 1;
        }
        const double m0 = std::max(nowRange.front().second, snMin);
        const double m1 = std::min({ birthRange.front().second, controls.minStochMass(), snMax });
        if (m0 >= m1)
        {
            std::cerr << "testCluster: cumSNeNonStochastic: test bug: expected the dead mass "
                "range at " << ageYr << " yr to overlap [" << snMin << ", " << snMax << "]\n";
            return 1;
        }

        // Number of stars in [m0, m1]: imf() is normalized by number,
        // so its integral over [m0, m1] is the fraction of stars there,
        // and the cluster holds clusterMass / nonStochIMFMass() stars
        // (every star being non-stochastic here) -- see
        // SimControls::nonStochIMFMass()'s own comment
        const double expected = controls.imf().integral(m0, m1) * clusterMass /
            controls.nonStochIMFMass();

        // cumSNe()'s own integrand is a step function (hasSN), so it
        // converges only to within the integrator's own tolerance
        const double tol = 2.0 * controls.intRelTol();
        if (std::abs(cluster.cumSNe() - expected) > tol * expected)
        {
            std::cerr << "testCluster: cumSNeNonStochastic: cumSNe() is " << cluster.cumSNe()
                << ", expected " << expected << "\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: cumSNeNonStochastic test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Add the synthetic gap_test ccsn yield model to an input deck -- masses
// 10-40 Msun, with all-zero yields (failed supernovae) at 20 and 30 Msun
// at [Fe/H] = 0, so that at testCluster.in's own [Fe/H] = 0, SNe occur
// for 10-20 and 30-40 Msun but not in between (see
// make_yields_test_fixture.py)
static void addGapYields(toml::table& inputDeck)
{
    inputDeck.insert("yields", toml::table{
        { "channel1", toml::table{ { "channel", "ccsn" }, { "model", "gap_test" } } },
        { "registry", std::string(yieldsRegistry) },
        { "no_decay", true },
    });
}

// Verify that cumSNe() for a fully stochastic cluster whose SNe are set
// by the gap_test ccsn yields (no explicit feedback.sn_mass_range)
// counts exactly the stars with hasSN(m, feH()) true -- excluding those
// in the 20-30 Msun failed-supernova gap, which the mass-only hasSN(m)
// would count
static auto testClusterCumSNeYieldGap() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr double ageYr = 3e7;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        addGapYields(inputDeck);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        const std::vector<double> masses = cluster.starMasses();
        const std::vector<double> tDeath = cluster.starDeathTimes();
        cluster.advance(0.5 * ageYr);
        cluster.advance(ageYr);

        double expected = 0.0;
        double nInGap = 0.0;
        for (std::size_t i = 0; i < masses.size(); ++i)
        {
            if (tDeath.at(i) >= ageYr) { continue; }
            if (controls.hasSN(masses.at(i), cluster.feH())) { expected += 1.0; }
            else if (controls.hasSN(masses.at(i))) { nInGap += 1.0; }
        }
        if (nInGap <= 0.0 || expected <= 0.0)
        {
            std::cerr << "testCluster: cumSNeYieldGap: test bug: expected some dead stars "
                "both inside and outside the failed-supernova gap\n";
            return 1;
        }
        if (cluster.cumSNe() != expected)
        {
            std::cerr << "testCluster: cumSNeYieldGap: cumSNe() is " << cluster.cumSNe()
                << ", expected " << expected << " (the mass-only hasSN() would give "
                << expected + nInGap << ")\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: cumSNeYieldGap test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Verify that cumSNe() for a fully continuously-sampled cluster whose
// SNe are set by the gap_test ccsn yields counts only the 10-20 and
// 30-40 Msun parts of its mass range, not the 20-30 Msun failed-supernova
// gap: at an age by which the turnoff mass mTO has fallen below 20 Msun
// (but, for this test track set, not below 10 Msun), it should equal the
// number of stars in [mTO, 20] plus [30, 40] -- the cluster's own number
// of stars, its mass divided by nonStochIMFMass(), times the IMF's own
// integral over those ranges
static auto testClusterCumSNeYieldGapNonStochastic() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr double ageYr = 3e7;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        addGapYields(inputDeck);
        const io::SimControls controls(inputDeck);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        cluster.advance(0.5 * ageYr);
        cluster.advance(ageYr);

        const auto& tr = cluster.tracks();
        const auto nowRange = tr.liveMassRange(std::log10(ageYr));
        const auto birthRange = tr.liveMassRange(tr.logTMin());
        const double mTO = nowRange.empty() ? 0.0 : nowRange.front().second;
        if (nowRange.size() != 1 || mTO <= 10.0 || mTO >= 20.0 ||
            birthRange.size() != 1 || birthRange.front().second <= 40.0)
        {
            std::cerr << "testCluster: cumSNeYieldGapNonStochastic: test bug: expected a turnoff "
                "mass between 10 and 20 Msun at " << ageYr << " yr\n";
            return 1;
        }

        // Number of stars in those ranges -- see
        // testClusterCumSNeNonStochastic()'s own identical computation
        const double expected = clusterMass / controls.nonStochIMFMass() *
            (controls.imf().integral(mTO, 20.0) + controls.imf().integral(30.0, 40.0));

        const double tol = 2.0 * controls.intRelTol();
        if (std::abs(cluster.cumSNe() - expected) > tol * expected)
        {
            std::cerr << "testCluster: cumSNeYieldGapNonStochastic: cumSNe() is "
                << cluster.cumSNe() << ", expected " << expected << "\n";
            return 1;
        }
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: cumSNeYieldGapNonStochastic test failed: " << error.what() << "\n";
        return 1;
    }
    return 0;
}

// Independent reference for a single star's wind mass, momentum, and
// energy fluxes (Msun/yr, g cm s^-2, erg s^-1), from its isochrone
// properties and controls.winds()->vWind()
static auto windRef(const double m, const core::Cluster::Segment& seg,
    const io::SimControls& controls, const double feH) -> std::array<double, 3>
{
    const auto props = seg(m);
    const double mDot = props.at(static_cast<std::size_t>(tracks::FieldIdx::mdot)); // Msun/yr
    const double v = controls.winds()->vWind(props, feH);                             // cm/s
    const double mDotCgs = mDot * utils::Msun / utils::yr;                            // g/s
    return { mDot, mDotCgs * v, 0.5 * mDotCgs * v * v };
}

// Check a cluster's mDotWind()/pDotWind()/eDotWind() against expected
// values, to relative tolerance tol
static auto checkWinds(core::Cluster& cluster, const std::array<double, 3>& expected,
    const double tol, const std::string_view label) -> int
{
    const std::array<std::pair<std::string_view, double>, 3> actual{ {
        { "mDotWind", cluster.mDotWind() },
        { "pDotWind", cluster.pDotWind() },
        { "eDotWind", cluster.eDotWind() },
    } };
    int result = 0;
    for (std::size_t i = 0; i < actual.size(); ++i)
    {
        const auto& [name, value] = actual.at(i);
        if (!(expected.at(i) > 0.0) || std::abs(value / expected.at(i) - 1.0) > tol)
        {
            std::cerr << "testCluster: " << label << ": " << name << "() = " << value
                << ", expected " << expected.at(i) << "\n";
            result = 1;
        }
    }
    return result;
}

// Verify mDotWind()/pDotWind()/eDotWind() for a fully stochastic
// cluster: all three must be 0 before advance() has run, and
// afterwards must equal the sum of windRef() over every living star
// (starMasses() after advance()), evaluated on the isochrone at the
// cluster's own age. Checked at two ages, so that the values are seen
// to be recomputed (not accumulated) on each advance()
static auto testClusterWindsStochastic() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr std::array<double, 2> times = { 3e6, 1e7 };
    constexpr double tol = 1e-10;

    try
    {
        const toml::table inputDeck = toml::parse_file(inputFile);
        const io::SimControls controls(inputDeck);
        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);

        int result = 0;
        if (cluster.mDotWind() != 0.0 || cluster.pDotWind() != 0.0 || cluster.eDotWind() != 0.0)
        {
            std::cerr << "testCluster: windsStochastic: expected all wind fluxes to be 0 "
                "before advance() has ever run\n";
            result = 1;
        }

        for (const double t : times)
        {
            cluster.advance(t);
            const auto& tr = cluster.tracks();
            const auto isochrone = tr.getIsochrone(std::max(std::log10(t), tr.logTMin()));
            std::array<double, 3> expected{};
            for (const double m : cluster.starMasses())
            {
                const auto seg = std::ranges::find_if(isochrone,
                    [m](const auto& s) -> bool { return m >= s->xMin() && m <= s->xMax(); });
                if (seg == isochrone.end()) { continue; }
                const auto w = windRef(m, **seg, controls, cluster.feH());
                for (std::size_t i = 0; i < w.size(); ++i) { expected.at(i) += w.at(i); }
            }
            result |= checkWinds(cluster, expected, tol,
                "windsStochastic, t = " + std::to_string(t));
        }
        return result;
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: windsStochastic test failed: " << error.what() << "\n";
        return 1;
    }
}

// Verify mDotWind()/pDotWind()/eDotWind() for a fully continuously
// sampled cluster (min_stoch_mass = 120 Msun): each must equal the
// IMF-weighted integral of windRef() over the living mass range,
// scaled by clusterMass / nonStochIMFMass() -- computed here
// independently of PDFIntegrator, by a fine trapezoidal rule in
// log(m) over each isochrone segment. The cluster's own integrator
// tolerance is tightened well below the default 1e-2 so that the
// comparison is meaningful
static auto testClusterWindsNonStochastic() -> int
{
    constexpr double clusterMass = 1e4;
    constexpr double ageYr = 3e6;
    constexpr double intRelTol = 1e-6;
    constexpr int nGrid = 20000;
    constexpr double tol = 1e-3;

    try
    {
        toml::table inputDeck = toml::parse_file(inputFile);
        inputDeck.at_path("stars").as_table()->insert_or_assign("min_stoch_mass", 120.0);
        io::SimControls controls(inputDeck);
        controls.setIntRelTol(intRelTol);

        utils::rng().seed(rngSeed);
        core::Cluster cluster(0, clusterMass, 0.0, controls);
        cluster.advance(ageYr);

        const auto& tr = cluster.tracks();
        const auto isochrone = tr.getIsochrone(std::log10(ageYr));
        const auto& imf = controls.imf();
        std::array<double, 3> expected{};
        for (const auto& seg : isochrone)
        {
            const double a = std::max(imf.getMin(), seg->xMin());
            const double b = std::min(controls.minStochMass(), seg->xMax());
            if (a >= b) { continue; }
            const double dlnm = std::log(b / a) / nGrid;
            for (int k = 0; k <= nGrid; ++k)
            {
                const double m = std::clamp(a * std::exp(k * dlnm), a, b);
                const double weight = ((k == 0 || k == nGrid) ? 0.5 : 1.0) * dlnm * imf(m) * m;
                const auto w = windRef(m, *seg, controls, cluster.feH());
                for (std::size_t i = 0; i < w.size(); ++i) { expected.at(i) += weight * w.at(i); }
            }
        }
        for (double& e : expected) { e *= clusterMass / controls.nonStochIMFMass(); }

        return checkWinds(cluster, expected, tol, "windsNonStochastic");
    }
    catch (const std::exception& error)
    {
        std::cerr << "testCluster: windsNonStochastic test failed: " << error.what() << "\n";
        return 1;
    }
}

auto testCluster() -> int
{
    int result = 0;
    result += testClusterConstruction();
    result += testClusterAdvance();
    result += testClusterStarDeathTimes();
    result += testClusterDeadStarDeathTimes();
    result += testClusterMinStochMass();
    result += testClusterSpecFullyStochastic();
    result += testClusterSpecContinuousPopulation();
    result += testClusterPhot();
    result += testClusterPhotAbsent();
    result += testClusterExtinct();
    result += testClusterNebularExtinctFactor();
    result += testClusterLbol();
    result += testClusterLbolContinuousMatchesStochastic();
    result += testClusterNebular();
    result += testClusterCovFac();
    result += testClusterExtinctLines();
    result += testClusterYieldsStochastic();
    result += testClusterYieldsNonStochastic();
    result += testClusterYieldsMultipleAdvanceCalls();
    result += testClusterYieldsStochasticDecay();
    result += testClusterYieldsNonStochasticDecay();
    result += testClusterYieldsConverged();
    result += testClusterCumSNeAtBirth();
    result += testClusterCumSNeStochastic();
    result += testClusterCumSNeNonStochastic();
    result += testClusterCumSNeYieldGap();
    result += testClusterCumSNeYieldGapNonStochastic();
    result += testClusterWindsStochastic();
    result += testClusterWindsNonStochastic();
    return result;
}
