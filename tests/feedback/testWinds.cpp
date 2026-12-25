/**
 * @file testWinds.cpp
 * @author Mark Krumholz
 * @brief Unit tests for the Winds class.
 * @details
 * Every expected value below was computed independently, by a small
 * Python script implementing the exact same documented formula (Nugis
 * & Lamers 2000, A&A, 360, 227) against the same GSL cgs constants
 * (GSL_CONST_CGSM_GRAVITATIONAL_CONSTANT, GSL_CONST_CGSM_SOLAR_MASS,
 * GSL_CONST_CGSM_STEFAN_BOLTZMANN_CONSTANT) and utils::Lsun that
 * Winds.cpp itself uses -- not by calling Winds::vWindWR() and
 * checking it against itself. The unclamped-velocity cases (mass,
 * logL, logTeff, hSurf, heSurf, cSurf, nSurf) are real snapshots taken
 * directly from data/tracks/mist.h5, found by sweeping its Wolf-Rayet-
 * classified points for representative WNE/WC/WNL-composition cases
 * whose raw (pre-clamp) velocity happens to already fall inside
 * [740, 5500] km/s, so those tests also exercise std::clamp's own
 * pass-through branch, not just its two boundary branches. The O/B
 * star (vWindOB()) expected values were computed the same way, from
 * the Vink et al. (2001) and Vink & Sander (2021) formulas -- see
 * OBCase's own comment.
 * @date 2026-09-30
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#include "../../src/feedback/FeedbackCommons.hpp"
#include "../../src/feedback/Winds.hpp"
#include "../../src/io/SimControls.hpp"
#include "../../src/specsyn/Specsyn.hpp"
#include "../../src/specsyn/SpecsynCommons.hpp"
#include "../../src/specsyn/SpecsynLibChained.hpp"
#include "../../src/specsyn/SpecsynLibWR.hpp"
#include "../../src/tracks/TrackCommons.hpp"
#include "../../src/utils/Constants.hpp"
#include "../../src/utils/MiscUtils.hpp"
#include "testWinds.hpp"
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <toml.hpp>
#include <utility>

namespace
{
    // Default-constructed: Winds does not yet read anything from
    // controls_ (see Winds.hpp's own comment), so this is sufficient
    // for every test in this file.
    const io::SimControls testControls;

    /**
     * @brief Build a StarData for a Wolf-Rayet wind velocity test
     * @details
     * mdot defaults to 0, since only the l_over_c model reads it
     */
    // Expected WRwindModel::lOverc_ wind velocity, v = L / (mdot c), in
    // cm/s, for a star of the given log10(L / Lsun) and mdot (Msun/yr).
    // Built from utils's own constants rather than hard-coded, so that
    // the expected value tracks whichever GSL slug was built against:
    // utils::Msun comes straight from GSL_CONST_CGSM_SOLAR_MASS, which
    // changed between GSL 2.8 and 2.9, shifting this velocity by ~0.03%.
    auto expectedVWindLOverC(const double logL, const double mdot) -> double
    {
        const double lumCgs = std::pow(10.0, logL) * utils::Lsun; // erg/s
        const double mdotCgs = mdot * utils::Msun / utils::yr;    // g/s
        return lumCgs / (mdotCgs * utils::c);                     // cm/s
    }

    auto makeStarData(
        const double mass,
        const double logL,
        const double logTeff,
        const double hSurf,
        const double heSurf,
        const double cSurf,
        const double nSurf,
        const double mdot = 0.0) -> specsyn::Specsyn::StarData
    {
        specsyn::Specsyn::StarData props{};
        props.at(static_cast<std::size_t>(tracks::FieldIdx::mass)) = mass;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::mdot)) = mdot;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::logL)) = logL;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::logTe)) = logTeff;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::hSurf)) = hSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::heSurf)) = heSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::cSurf)) = cSurf;
        props.at(static_cast<std::size_t>(tracks::FieldIdx::nSurf)) = nSurf;
        return props;
    }

    // Relative tolerance for the formula-derived (non-clamped) checks --
    // generous enough to absorb any floating-point operation-ordering
    // difference between this file's independently-computed expected
    // values and Winds.cpp's own arithmetic, while still catching a
    // wrong constant, sign, or exponent
    constexpr double relTol = 1e-4;

    auto checkApproxEqual(
        const double actual, const double expected, const std::string_view label) -> int
    {
        if (!utils::approxEqual(actual, expected, relTol * expected))
        {
            std::cerr << "testWinds: " << label << ": got " << actual
                << " cm/s, expected " << expected << " cm/s\n";
            return 1;
        }
        return 0;
    }

    /**
     * @brief Build a StarData for an O/B star wind velocity test
     * @details
     * Neither OB wind model reads anything beyond mass, logL, and
     * logTeff, so the surface abundances are given fixed, roughly
     * solar values, and mdot is left at 0
     */
    auto makeOBStarData(const double mass, const double logL, const double logTeff)
        -> specsyn::Specsyn::StarData
    {
        return makeStarData(mass, logL, logTeff, 0.7, 0.28, 0.002, 0.0007);
    }

    /**
     * @brief An O/B star wind test case: a star, its [Fe/H], and its
     *   expected velocity (cm/s) under each non-trivial OB wind model
     * @details
     * Every expected value was computed independently, by a small
     * Python script implementing the formulas documented in
     * Winds::vWindOB()'s own comment against the same GSL constants
     * and utils::Lsun Winds.cpp uses -- not by calling vWindOB()
     * itself. The bistability jump temperature is 25882.76 K at
     * [Fe/H] = 0 and 23580.25 K at [Fe/H] = -1.
     */
    struct OBCase
    {
        std::string_view label_;
        double mass_;    // Msun
        double logL_;    // log10(L/Lsun)
        double logTeff_; // log10(Teff/K)
        double feh_;
        double vink01_;       // cm/s
        double vinkSander21_; // cm/s
    };

    const std::array<OBCase, 5> obCases{ {
        // Hot O star (44.7 kK), well above the jump: hot-side formulas
        { "hot O star", 40.0, 5.35, 4.65, 0.0, 3.3409153218e8, 4.1399967482e8 },
        // Cool B supergiant (17.8 kK), well below the jump: cool-side formulas
        { "cool B supergiant", 20.0, 5.2, 4.25, 0.0, 4.9419941235e7, 5.8681336962e7 },
        // The hot O star at [Fe/H] = -1: still hot side, but checks
        // each model's own metallicity scaling
        { "hot O star, [Fe/H] = -1", 40.0, 5.35, 4.65, -1.0, 2.4766547434e8, 2.6730064087e8 },
        // A 24.5 kK star, which lies between the two jump temperatures
        // above: cool side at [Fe/H] = 0, but hot side at [Fe/H] = -1,
        // so these two together check that the jump temperature itself
        // moves with [Fe/H]
        { "24.5 kK star, [Fe/H] = 0", 25.0, 5.1, 4.3891660844, 0.0, 8.4354905590e7, 1.3588040631e8 },
        { "24.5 kK star, [Fe/H] = -1", 25.0, 5.1, 4.3891660844, -1.0, 1.2506631084e8, 1.7538114554e8 },
    } };
} // namespace

// A plausible WNE star (cSurf < nSurf), taken from a real MIST track
// (feh=0, afe=0, vvcrit=0, initial mass 48 Msun) whose predicted raw
// velocity already falls inside [740, 5500] km/s, so vWindWR() should
// return the unclamped formula result.
static auto testVWindWRWNEUnclamped() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(
        19.2440, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297);

    constexpr double expectedCgs = 1.0003508346e8; // 1000.35 km/s
    return checkApproxEqual(winds.vWindWR(props), expectedCgs, "testVWindWRWNEUnclamped");
}

// A plausible WC star (cSurf >= nSurf), taken from a real MIST track
// (feh=0, afe=0, vvcrit=0, initial mass 50 Msun), again unclamped.
static auto testVWindWRWCUnclamped() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(
        19.8360, 5.81330, 5.17038, 0.0, 0.23631528, 0.43523672, 0.00075809);

    constexpr double expectedCgs = 2.0027169059e8; // 2002.72 km/s
    return checkApproxEqual(winds.vWindWR(props), expectedCgs, "testVWindWRWCUnclamped");
}

// A WNL-composition star (heSurf = 0.87, inside getWRType's [0.4, 0.9]
// WNL window) but with cSurf < nSurf, taken from a real MIST track
// (feh=-0.75, afe=0, vvcrit=0, initial mass 180 Msun). Nugis & Lamers
// provide no separate WNL calibration, so vWindWR() must apply the WN
// formula here -- the WC formula would give a markedly different,
// still-unclamped answer (1857.96 km/s, computed by the same
// independent script) for these same inputs, so this test would catch
// a wrong formula selection, not just a wrong constant.
static auto testVWindWRWNLCompositionUsesWNFormula() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(
        21.2593, 5.74500, 5.10231, 0.00000002, 0.87078103, 0.00177230, 0.11921254);

    constexpr double expectedCgs = 8.9454507500e7; // 894.55 km/s (WN formula)
    return checkApproxEqual(
        winds.vWindWR(props), expectedCgs, "testVWindWRWNLCompositionUsesWNFormula");
}

// Gamma_e > 1 (super-Eddington) makes v_esc's own radicand negative --
// here mass = 20 Msun and logL = 7.0 together give Gamma_e ~= 7.68,
// comfortably over the boundary. Must return the clamp's own lower
// bound exactly, rather than propagating a NaN through the final
// std::clamp (see Winds.hpp's own comment).
static auto testVWindWRGammaEGreaterThanOne() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(20.0, 7.0, 4.7, 0.0, 1.0, 0.0, 0.01);

    constexpr double expectedCgs = 7.4e7; // 740 km/s, exactly
    const double actual = winds.vWindWR(props);
    if (actual != expectedCgs)
    {
        std::cerr << "testVWindWRGammaEGreaterThanOne: vWindWR() = " << actual
            << " cm/s, expected exactly " << expectedCgs << " cm/s\n";
        return 1;
    }
    return 0;
}

// A near-Eddington (but Gamma_e < 1) WNE star -- mass = 200 Msun,
// logL = 7.1 -- whose small (1 - Gamma_e) collapses v_esc, and
// therefore the raw formula velocity (48.06 km/s), far below the
// calibration sample's own 740 km/s floor. Must be clamped up to it.
static auto testVWindWRClampToLower() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(200.0, 7.1, 4.7, 0.033, 0.944, 0.0, 0.01);

    constexpr double expectedCgs = 7.4e7; // 740 km/s, exactly
    const double actual = winds.vWindWR(props);
    if (actual != expectedCgs)
    {
        std::cerr << "testVWindWRClampToLower: vWindWR() = " << actual
            << " cm/s, expected exactly " << expectedCgs << " cm/s\n";
        return 1;
    }
    return 0;
}

// A very luminous, very metal-poor (in the sense of a small surface Z)
// WC star -- mass = 280 Msun, logL = 7.06, heSurf = 0.07 -- whose raw
// formula velocity (26079 km/s) is pushed far above the calibration
// sample's own 5500 km/s ceiling by the WC formula's steep L
// dependence at extreme luminosity, well outside the (much lower)
// luminosity range Nugis & Lamers actually calibrated against. Must be
// clamped down to the ceiling.
static auto testVWindWRClampToUpper() -> int
{
    const feedback::Winds winds(testControls);
    const auto props = makeStarData(280.0, 7.06, 5.5, 0.0, 0.07, 0.5, 0.01);

    constexpr double expectedCgs = 5.5e8; // 5500 km/s, exactly
    const double actual = winds.vWindWR(props);
    if (actual != expectedCgs)
    {
        std::cerr << "testVWindWRClampToUpper: vWindWR() = " << actual
            << " cm/s, expected exactly " << expectedCgs << " cm/s\n";
        return 1;
    }
    return 0;
}

// The default wind model, for a SimControls that never set one, must
// be nugis_lamers_00 -- every test above relies on this, since
// testControls is default-constructed
static auto testWRWindModelDefault() -> int
{
    if (testControls.wrWindModel() != feedback::WRwindModel::nugisLamers00_)
    {
        std::cerr << "testWRWindModelDefault: default wrWindModel() is '"
            << feedback::wrWindModelToString(testControls.wrWindModel())
            << "', expected 'nugis_lamers_00'\n";
        return 1;
    }
    return 0;
}

// WRwindModel::none_ must give exactly zero, for any star -- including
// one the nugis_lamers_00 model would clamp up to its 740 km/s floor,
// so this also checks the clamp is not applied to the none_ case
static auto testVWindWRNone() -> int
{
    io::SimControls controls;
    controls.setWRWindModel(feedback::WRwindModel::none_);
    const feedback::Winds winds(controls);
    int result = 0;
    for (const auto& props : {
            makeStarData(19.2440, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297, 2e-5),
            makeStarData(200.0, 7.1, 4.7, 0.033, 0.944, 0.0, 0.01, 1e-4) })
    {
        const double actual = winds.vWindWR(props);
        if (actual != 0.0)
        {
            std::cerr << "testVWindWRNone: vWindWR() = " << actual << " cm/s, expected exactly 0\n";
            result = 1;
        }
    }
    return result;
}

// WRwindModel::lOverc_ must give v = L / (mdot c), unclamped -- the
// expected value (338.47 km/s, well below nugis_lamers_00's own 740
// km/s floor) was computed independently from logL = 5.7, mdot = 3e-5
// Msun/yr, and the same GSL constants Winds.cpp uses
static auto testVWindWRLOverC() -> int
{
    io::SimControls controls;
    controls.setWRWindModel(feedback::WRwindModel::lOverc_);
    const feedback::Winds winds(controls);
    const auto props = makeStarData(20.0, 5.7, 4.7, 0.0, 0.98, 0.0, 0.01, 3e-5);

    const double expectedCgs = expectedVWindLOverC(5.7, 3e-5); // ~338.5 km/s
    return checkApproxEqual(winds.vWindWR(props), expectedCgs, "testVWindWRLOverC");
}

// windFluxes() must return exactly zero fluxes, not NaN, for a star
// with mdot = 0 -- even under WRwindModel::lOverc_, whose v = L /
// (mdot c) is infinite there (checked first, so the test can't pass
// vacuously)
static auto testWindFluxesZeroMdotLOverC() -> int
{
    io::SimControls controls;
    controls.setWRWindModel(feedback::WRwindModel::lOverc_);
    const feedback::Winds winds(controls);
    const auto props = makeStarData(
        19.2440, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297, 0.0);

    if (!std::isinf(winds.vWind(props, 0.0)))
    {
        std::cerr << "testWindFluxesZeroMdotLOverC: expected vWind() to be infinite at mdot = 0, got "
            << winds.vWind(props, 0.0) << "\n";
        return 1;
    }
    const auto [mDot, pDot, eDot] = feedback::windFluxes(props, &winds, 0.0);
    if (mDot != 0.0 || pDot != 0.0 || eDot != 0.0)
    {
        std::cerr << "testWindFluxesZeroMdotLOverC: expected { 0, 0, 0 }, got { " << mDot << ", "
            << pDot << ", " << eDot << " }\n";
        return 1;
    }
    return 0;
}

// The wind model is read live from controls_ on every call, so
// changing it on the SimControls must change what the very same Winds
// object returns next, with no rebuild. Uses the same star as
// testVWindWRWNEUnclamped (plus mdot = 2e-5 Msun/yr, which only
// l_over_c reads), for which all three models give clearly distinct
// answers: 0, ~809.1 km/s (l_over_c, from expectedVWindLOverC()), and
// 1000.35 km/s (nugis_lamers_00). Cycles through them twice, so switching back to
// an earlier model is checked too.
static auto testVWindWRModelSwitchLive() -> int
{
    io::SimControls controls;
    const feedback::Winds winds(controls);
    const auto props = makeStarData(
        19.2440, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297, 2e-5);

    const double vLOverC = expectedVWindLOverC(5.90241, 2e-5); // cm/s

    struct Case
    {
        feedback::WRwindModel model_;
        double expected_; // cm/s
    };
    const std::array<Case, 6> cases{ {
        { feedback::WRwindModel::none_, 0.0 },
        { feedback::WRwindModel::lOverc_, vLOverC },
        { feedback::WRwindModel::nugisLamers00_, 1.0003508346e8 },
        { feedback::WRwindModel::lOverc_, vLOverC },
        { feedback::WRwindModel::none_, 0.0 },
        { feedback::WRwindModel::nugisLamers00_, 1.0003508346e8 },
    } };

    int result = 0;
    for (const auto& c : cases)
    {
        controls.setWRWindModel(c.model_);
        const double actual = winds.vWindWR(props);
        const bool ok = (c.expected_ == 0.0) ? (actual == 0.0) :
            utils::approxEqual(actual, c.expected_, relTol * c.expected_);
        if (!ok)
        {
            std::cerr << "testVWindWRModelSwitchLive: with wrWindModel() = '"
                << feedback::wrWindModelToString(c.model_) << "', vWindWR() = "
                << actual << " cm/s, expected " << c.expected_ << " cm/s\n";
            result = 1;
        }
    }
    return result;
}

// wrWindModelFromString()/wrWindModelToString() must round-trip every
// model through its input-deck name, and reject any other name
static auto testWRWindModelStrings() -> int
{
    int result = 0;
    for (const auto model : { feedback::WRwindModel::none_,
            feedback::WRwindModel::lOverc_, feedback::WRwindModel::nugisLamers00_ })
    {
        if (feedback::wrWindModelFromString(feedback::wrWindModelToString(model)) != model)
        {
            std::cerr << "testWRWindModelStrings: '" << feedback::wrWindModelToString(model)
                << "' did not round-trip\n";
            result = 1;
        }
    }
    for (const std::string_view bad : { "", "None", "nugis_lamers", "lOverc" })
    {
        try
        {
            static_cast<void>(feedback::wrWindModelFromString(bad));
            std::cerr << "testWRWindModelStrings: '" << bad << "' was accepted\n";
            result = 1;
        }
        catch (const std::invalid_argument&) { /* expected */ } // NOLINT(bugprone-empty-catch) -- the throw is the expected outcome
    }
    return result;
}

// The default OB wind model, for a SimControls that never set one,
// must be vink_sander_21
static auto testOBWindModelDefault() -> int
{
    if (testControls.obWindModel() != feedback::OBwindModel::vinkSander21_)
    {
        std::cerr << "testOBWindModelDefault: default obWindModel() is '"
            << feedback::obWindModelToString(testControls.obWindModel())
            << "', expected 'vink_sander_21'\n";
        return 1;
    }
    return 0;
}

// OBwindModel::none_ must give exactly zero, for every test star
static auto testVWindOBNone() -> int
{
    io::SimControls controls;
    controls.setOBWindModel(feedback::OBwindModel::none_);
    const feedback::Winds winds(controls);
    int result = 0;
    for (const auto& c : obCases)
    {
        const double actual = winds.vWindOB(makeOBStarData(c.mass_, c.logL_, c.logTeff_), c.feh_);
        if (actual != 0.0)
        {
            std::cerr << "testVWindOBNone: " << c.label_ << ": vWindOB() = " << actual
                << " cm/s, expected exactly 0\n";
            result = 1;
        }
    }
    return result;
}

// OBwindModel::vink01_ and vinkSander21_ must each match their
// independently computed values for every test star
static auto testVWindOBModels() -> int
{
    io::SimControls controls;
    const feedback::Winds winds(controls);
    int result = 0;
    for (const auto& c : obCases)
    {
        const auto props = makeOBStarData(c.mass_, c.logL_, c.logTeff_);
        controls.setOBWindModel(feedback::OBwindModel::vink01_);
        result |= checkApproxEqual(winds.vWindOB(props, c.feh_), c.vink01_,
            std::string("testVWindOBModels: vink_01: ") + std::string(c.label_));
        controls.setOBWindModel(feedback::OBwindModel::vinkSander21_);
        result |= checkApproxEqual(winds.vWindOB(props, c.feh_), c.vinkSander21_,
            std::string("testVWindOBModels: vink_sander_21: ") + std::string(c.label_));
    }
    return result;
}

// The OB wind model is read live from controls_ on every call, so
// changing it must change what the same Winds returns next, with no
// rebuild -- and independently of the WR wind model, which is set to
// none_ throughout to check that it does not leak into vWindOB()
static auto testVWindOBModelSwitchLive() -> int
{
    io::SimControls controls;
    controls.setWRWindModel(feedback::WRwindModel::none_);
    const feedback::Winds winds(controls);
    const auto& star = obCases.front();
    const auto props = makeOBStarData(star.mass_, star.logL_, star.logTeff_);

    struct Case
    {
        feedback::OBwindModel model_;
        double expected_; // cm/s
    };
    const std::array<Case, 6> cases{ {
        { feedback::OBwindModel::none_, 0.0 },
        { feedback::OBwindModel::vink01_, star.vink01_ },
        { feedback::OBwindModel::vinkSander21_, star.vinkSander21_ },
        { feedback::OBwindModel::vink01_, star.vink01_ },
        { feedback::OBwindModel::none_, 0.0 },
        { feedback::OBwindModel::vinkSander21_, star.vinkSander21_ },
    } };

    int result = 0;
    for (const auto& c : cases)
    {
        controls.setOBWindModel(c.model_);
        const double actual = winds.vWindOB(props, star.feh_);
        const bool ok = (c.expected_ == 0.0) ? (actual == 0.0) :
            utils::approxEqual(actual, c.expected_, relTol * c.expected_);
        if (!ok)
        {
            std::cerr << "testVWindOBModelSwitchLive: with obWindModel() = '"
                << feedback::obWindModelToString(c.model_) << "', vWindOB() = "
                << actual << " cm/s, expected " << c.expected_ << " cm/s\n";
            result = 1;
        }
    }
    return result;
}

// A super-Eddington star (Gamma_e ~ 16.4: 5 Msun, log L = 6.5) has no
// effective escape speed, so vink01_ must give exactly 0 for it,
// rather than NaN; vinkSander21_, which does not use the escape speed,
// must still give a positive, finite velocity
static auto testVWindOBVink01SuperEddington() -> int
{
    io::SimControls controls;
    const feedback::Winds winds(controls);
    const auto props = makeOBStarData(5.0, 6.5, 4.65);
    int result = 0;
    controls.setOBWindModel(feedback::OBwindModel::vink01_);
    if (const double actual = winds.vWindOB(props, 0.0); actual != 0.0)
    {
        std::cerr << "testVWindOBVink01SuperEddington: vink_01: vWindOB() = " << actual
            << " cm/s, expected exactly 0\n";
        result = 1;
    }
    controls.setOBWindModel(feedback::OBwindModel::vinkSander21_);
    if (const double actual = winds.vWindOB(props, 0.0); !(std::isfinite(actual) && actual > 0.0))
    {
        std::cerr << "testVWindOBVink01SuperEddington: vink_sander_21: vWindOB() = " << actual
            << " cm/s, expected positive and finite\n";
        result = 1;
    }
    return result;
}

// obWindModelFromString()/obWindModelToString() must round-trip every
// model through its input-deck name, and reject any other name
static auto testOBWindModelStrings() -> int
{
    int result = 0;
    for (const auto model : { feedback::OBwindModel::none_,
            feedback::OBwindModel::vink01_, feedback::OBwindModel::vinkSander21_ })
    {
        if (feedback::obWindModelFromString(feedback::obWindModelToString(model)) != model)
        {
            std::cerr << "testOBWindModelStrings: '" << feedback::obWindModelToString(model)
                << "' did not round-trip\n";
            result = 1;
        }
    }
    for (const std::string_view bad : { "", "None", "vink01", "vink_sander", "nugis_lamers_00" })
    {
        try
        {
            static_cast<void>(feedback::obWindModelFromString(bad));
            std::cerr << "testOBWindModelStrings: '" << bad << "' was accepted\n";
            result = 1;
        }
        catch (const std::invalid_argument&) { /* expected */ } // NOLINT(bugprone-empty-catch) -- the throw is the expected outcome
    }
    return result;
}

// The default AGB and other-star wind models, for a SimControls that
// never set them, must be slug2 and vesc
static auto testAGBOtherWindModelDefaults() -> int
{
    int result = 0;
    if (testControls.agbWindModel() != feedback::AGBwindModel::slug2_)
    {
        std::cerr << "testAGBOtherWindModelDefaults: default agbWindModel() is '"
            << feedback::agbWindModelToString(testControls.agbWindModel())
            << "', expected 'slug2'\n";
        result = 1;
    }
    if (testControls.otherWindModel() != feedback::OtherwindModel::vesc_)
    {
        std::cerr << "testAGBOtherWindModelDefaults: default otherWindModel() is '"
            << feedback::otherWindModelToString(testControls.otherWindModel())
            << "', expected 'vesc'\n";
        result = 1;
    }
    return result;
}

// AGBwindModel::slug2_ must match v = 9.4 km/s (L / 10^4 Lsun)^(1/4)
// (10^[Fe/H])^(1/2), with expected values computed independently. The
// first case is the normalization point itself (exactly 9.4 km/s); the
// others vary L and [Fe/H] in both directions. Only logL is read, so
// the other properties are arbitrary. AGBwindModel::none_ must give
// exactly 0 for every one of the same stars
static auto testVWindAGB() -> int
{
    struct AGBCase
    {
        double logL_;
        double feh_;
        double expected_; // cm/s
    };
    const std::array<AGBCase, 4> cases{ {
        { 4.0, 0.0, 9.4e5 },
        { 3.5, 0.0, 7.0490055677e5 },
        { 4.2, -0.5, 5.9309990381e5 },
        { 3.8, 0.3, 1.1833898871e6 },
    } };

    io::SimControls controls;
    const feedback::Winds winds(controls);
    int result = 0;
    for (const auto& c : cases)
    {
        const auto props = makeOBStarData(1.5, c.logL_, 3.5);
        const std::string label = "testVWindAGB: logL = " + std::to_string(c.logL_) +
            ", [Fe/H] = " + std::to_string(c.feh_);
        controls.setAGBWindModel(feedback::AGBwindModel::slug2_);
        result |= checkApproxEqual(winds.vWindAGB(props, c.feh_), c.expected_, label);
        controls.setAGBWindModel(feedback::AGBwindModel::none_);
        if (const double actual = winds.vWindAGB(props, c.feh_); actual != 0.0)
        {
            std::cerr << label << ": none: vWindAGB() = " << actual << " cm/s, expected exactly 0\n";
            result = 1;
        }
    }
    return result;
}

// OtherwindModel::vesc_ must give the surface escape speed
// sqrt(2 G M / R), with expected values computed independently: the
// Sun (617.7 km/s, its well-known escape speed, which also checks the
// factor of 2), a red giant, and an M dwarf. OtherwindModel::none_
// must give exactly 0 for every one of the same stars
static auto testVWindOther() -> int
{
    struct OtherCase
    {
        std::string_view label_;
        double mass_;     // Msun
        double logL_;     // log10(L/Lsun)
        double logTeff_;  // log10(Teff/K)
        double expected_; // cm/s
    };
    const std::array<OtherCase, 3> cases{ {
        { "Sun", 1.0, 0.0, 3.7613263224, 6.1769410538e7 },
        { "red giant", 1.2, 2.5, 3.6, 1.1067199979e7 },
        { "M dwarf", 0.5, -1.4, 3.58, 6.4406861476e7 },
    } };

    io::SimControls controls;
    const feedback::Winds winds(controls);
    int result = 0;
    for (const auto& c : cases)
    {
        const auto props = makeOBStarData(c.mass_, c.logL_, c.logTeff_);
        controls.setOtherWindModel(feedback::OtherwindModel::vesc_);
        result |= checkApproxEqual(winds.vWindOther(props), c.expected_,
            "testVWindOther: " + std::string(c.label_));
        controls.setOtherWindModel(feedback::OtherwindModel::none_);
        if (const double actual = winds.vWindOther(props); actual != 0.0)
        {
            std::cerr << "testVWindOther: " << c.label_ << ": none: vWindOther() = "
                << actual << " cm/s, expected exactly 0\n";
            result = 1;
        }
    }
    return result;
}

// Each wind method must read only its own model: setting every other
// model to none_ must not change what a given method returns
static auto testWindModelsIndependent() -> int
{
    io::SimControls controls;
    const feedback::Winds winds(controls);
    const auto props = makeOBStarData(1.0, 0.0, 3.7613263224);
    const double agbBefore = winds.vWindAGB(props, 0.0);
    const double otherBefore = winds.vWindOther(props);

    int result = 0;
    controls.setWRWindModel(feedback::WRwindModel::none_);
    controls.setOBWindModel(feedback::OBwindModel::none_);
    controls.setOtherWindModel(feedback::OtherwindModel::none_);
    if (winds.vWindAGB(props, 0.0) != agbBefore)
    {
        std::cerr << "testWindModelsIndependent: vWindAGB() changed when other models were set to none\n";
        result = 1;
    }
    controls.setOtherWindModel(feedback::OtherwindModel::vesc_);
    controls.setAGBWindModel(feedback::AGBwindModel::none_);
    if (winds.vWindOther(props) != otherBefore)
    {
        std::cerr << "testWindModelsIndependent: vWindOther() changed when other models were set to none\n";
        result = 1;
    }
    return result;
}

// agbWindModelFromString()/otherWindModelFromString() and their
// ToString() counterparts must round-trip every model through its
// input-deck name, and reject any other name
static auto testAGBOtherWindModelStrings() -> int
{
    int result = 0;
    for (const auto model : { feedback::AGBwindModel::none_, feedback::AGBwindModel::slug2_ })
    {
        if (feedback::agbWindModelFromString(feedback::agbWindModelToString(model)) != model)
        {
            std::cerr << "testAGBOtherWindModelStrings: '" << feedback::agbWindModelToString(model)
                << "' did not round-trip\n";
            result = 1;
        }
    }
    for (const auto model : { feedback::OtherwindModel::none_, feedback::OtherwindModel::vesc_ })
    {
        if (feedback::otherWindModelFromString(feedback::otherWindModelToString(model)) != model)
        {
            std::cerr << "testAGBOtherWindModelStrings: '" << feedback::otherWindModelToString(model)
                << "' did not round-trip\n";
            result = 1;
        }
    }
    for (const std::string_view bad : { "", "None", "slug", "vesc", "vink_01" })
    {
        try
        {
            static_cast<void>(feedback::agbWindModelFromString(bad));
            std::cerr << "testAGBOtherWindModelStrings: AGB model '" << bad << "' was accepted\n";
            result = 1;
        }
        catch (const std::invalid_argument&) { /* expected */ } // NOLINT(bugprone-empty-catch) -- the throw is the expected outcome
    }
    for (const std::string_view bad : { "", "None", "v_esc", "slug2", "vink_01" })
    {
        try
        {
            static_cast<void>(feedback::otherWindModelFromString(bad));
            std::cerr << "testAGBOtherWindModelStrings: other-star model '" << bad << "' was accepted\n";
            result = 1;
        }
        catch (const std::invalid_argument&) { /* expected */ } // NOLINT(bugprone-empty-catch) -- the throw is the expected outcome
    }
    return result;
}

namespace
{
    // Which per-type method Winds::vWind() should dispatch a star to
    enum class WindClass : std::uint8_t { wr, ob, agb, other };

    auto windClassName(const WindClass c) -> std::string_view
    {
        switch (c)
        {
            case WindClass::wr:    return "vWindWR";
            case WindClass::ob:    return "vWindOB";
            case WindClass::agb:   return "vWindAGB";
            case WindClass::other: return "vWindOther";
        }
        return "?";
    }

    /**
     * @brief Check that winds.vWind(props, feh) dispatches to the
     *   method expected, and to none of the other three
     * @details
     * vWind() must return exactly what the expected method returns.
     * So that a match is actually informative, each of the other
     * three methods must also give a different answer for the same
     * star (under default models, which are all non-trivial);
     * otherwise the test case itself is reported as ambiguous.
     */
    auto checkDispatch(const feedback::Winds& winds, const specsyn::Specsyn::StarData& props,
        const double feh, const WindClass expected, const std::string_view label) -> int
    {
        const std::array<std::pair<WindClass, double>, 4> perType{ {
            { WindClass::wr, winds.vWindWR(props) },
            { WindClass::ob, winds.vWindOB(props, feh) },
            { WindClass::agb, winds.vWindAGB(props, feh) },
            { WindClass::other, winds.vWindOther(props) },
        } };
        const double actual = winds.vWind(props, feh);
        const double expectedV = perType.at(static_cast<std::size_t>(expected)).second;
        int result = 0;
        for (const auto& [c, v] : perType)
        {
            if (c == expected && actual != v)
            {
                std::cerr << "testVWindDispatch: " << label << ": vWind() = " << actual
                    << " cm/s, but " << windClassName(c) << "() = " << v << " cm/s\n";
                result = 1;
            }
            else if (c != expected && v == expectedV)
            {
                std::cerr << "testVWindDispatch: " << label << ": vWind() matches "
                    << windClassName(c) << "() as well as " << windClassName(expected)
                    << "(); test case does not discriminate\n";
                result = 1;
            }
        }
        return result;
    }
} // namespace

// Winds::vWind() must dispatch, in order: Wolf-Rayet stars (per
// SpecsynLibWR::getWRType) to vWindWR, Teff > 11 kK to vWindOB,
// log g < 3.5 to vWindAGB, and everything else to vWindOther. The
// log g values quoted below were computed independently from (M, L,
// Teff), with the same constants Winds.cpp uses. The default
// SimControls has no specsyn, so only the WNE/WC branch of
// getWRType can classify a star as WR here -- see
// testVWindDispatchChainedWNL for the WNL branch
static auto testVWindDispatch() -> int
{
    const feedback::Winds winds(testControls);
    struct Case
    {
        std::string_view label_;
        specsyn::Specsyn::StarData props_;
        WindClass expected_;
    };
    const std::array<Case, 9> cases{ {
        // WNE (214 kK, X = 0, C < N), from a real MIST track -- the
        // same star testVWindWRWNEUnclamped uses
        { "WNE star", makeStarData(19.2440, 5.90241, 5.33139, 0.0, 0.98412906, 0.00017037, 0.01056297),
            WindClass::wr },
        // Hot, H-rich O star (44.7 kK, X = 0.7): getWRType's H-rich
        // guard keeps it out of WR
        { "hot O star", makeOBStarData(40.0, 5.35, 4.65), WindClass::ob },
        // Either side of the 11 kK boundary, both with log g ~ 4
        { "11.5 kK star", makeOBStarData(3.0, 2.0, 4.0606978404), WindClass::ob },
        { "10.5 kK star (log g = 3.95)", makeOBStarData(3.0, 2.0, 4.0211892991), WindClass::other },
        // Cool, low-gravity giants
        { "AGB star (log g = 0.07)", makeOBStarData(1.5, 3.5, 3.5), WindClass::agb },
        { "red giant (log g = 1.37)", makeOBStarData(1.2, 2.5, 3.6), WindClass::agb },
        // Either side of the log g = 3.5 boundary, at 5000 K
        { "log g = 3.45 star", makeOBStarData(1.0, 0.738670, 3.6989700043), WindClass::agb },
        { "log g = 3.55 star", makeOBStarData(1.0, 0.638670, 3.6989700043), WindClass::other },
        // The Sun (log g = 4.44)
        { "Sun", makeOBStarData(1.0, 0.0, 3.7613263224), WindClass::other },
    } };

    int result = 0;
    for (const auto& c : cases)
    {
        result |= checkDispatch(winds, c.props_, 0.0, c.expected_, c.label_);
    }
    return result;
}

// With a chained spectral library that includes a WNL grid, vWind()
// must pass that library's own wnlTeffRanges()/normalLogTeffMax() to
// getWRType, so a WNL-composition star inside the chained WNL grid's
// log(Teff) range is classified WR (vWindWR) -- whereas the very same
// star, under a SimControls with no specsyn, is not WR, and (being
// hotter than 11 kK) goes to vWindOB instead
static auto testVWindDispatchChainedWNL() -> int
{
    toml::table inputDeck = toml::parse_file("tests/core/assets/testCluster.in");
    auto* spectraTable = inputDeck.at_path("spectra").as_table();
    spectraTable->insert_or_assign("registry", std::string("tests/specsyn/assets/spectra.toml"));
    spectraTable->insert_or_assign("model", toml::array{ "POWR_WNL_H40_test", "TLUSTY_test" });

    int result = 0;
    try
    {
        const io::SimControls controls(inputDeck);
        const auto* chained = dynamic_cast<const specsyn::SpecsynLibChained*>(controls.specsyn().get());
        if (chained == nullptr)
        {
            std::cerr << "testVWindDispatchChainedWNL: specsyn() is not a SpecsynLibChained\n";
            return 1;
        }

        // A WNLH40-composition star (X = 0.4, Y = 0.58), inside the
        // chained WNLH40 grid's own log(Teff) range (4.6 to 4.8 for
        // this fixture) but below getWRType's log10(50000 K) = 4.699
        // WNE/WC threshold, so that only the WNL branch -- and hence
        // only the chained library's own range -- can make it WR
        constexpr double logTeff = 4.65;
        const auto [lo, hi] = chained->wnlTeffRanges()[1];
        if (!(lo <= logTeff && logTeff <= hi))
        {
            std::cerr << "testVWindDispatchChainedWNL: log(Teff) = " << logTeff
                << " is outside the chained WNLH40 range [" << lo << ", " << hi << "]\n";
            return 1;
        }
        const auto props = makeStarData(20.0, 5.8, logTeff, 0.4, 0.58, 0.0005, 0.01);

        result |= checkDispatch(*controls.winds(), props, 0.0, WindClass::wr, "WNLH40 star, chained specsyn");
        result |= checkDispatch(feedback::Winds(testControls), props, 0.0, WindClass::ob,
            "WNLH40 star, no specsyn");
    }
    catch (const std::exception& error)
    {
        std::cerr << "testVWindDispatchChainedWNL: threw: " << error.what() << "\n";
        return 1;
    }
    return result;
}

// Likewise for a standalone (unchained) WNL spectral library: vWind()
// must pass that library's own wnlTeffRanges() to getWRType, so the
// same WNLH40 star testVWindDispatchChainedWNL uses -- inside this
// grid's own log(Teff) range -- is classified WR (vWindWR), not O/B
static auto testVWindDispatchStandaloneWNL() -> int
{
    toml::table inputDeck = toml::parse_file("tests/core/assets/testCluster.in");
    auto* spectraTable = inputDeck.at_path("spectra").as_table();
    spectraTable->insert_or_assign("registry", std::string("tests/specsyn/assets/spectra.toml"));
    spectraTable->insert_or_assign("model", std::string("POWR_WNL_H40_test"));

    try
    {
        const io::SimControls controls(inputDeck);
        using WRLib = specsyn::SpecsynLibWR<specsyn::OOBPolicy::raise>;
        const auto* wrLib = dynamic_cast<const WRLib*>(controls.specsyn().get());
        if (wrLib == nullptr)
        {
            std::cerr << "testVWindDispatchStandaloneWNL: specsyn() is not a SpecsynLibWR\n";
            return 1;
        }

        constexpr double logTeff = 4.65;
        const auto [lo, hi] = wrLib->wnlTeffRanges()[1];
        if (!(lo <= logTeff && logTeff <= hi))
        {
            std::cerr << "testVWindDispatchStandaloneWNL: log(Teff) = " << logTeff
                << " is outside the standalone WNLH40 range [" << lo << ", " << hi << "]\n";
            return 1;
        }
        const auto props = makeStarData(20.0, 5.8, logTeff, 0.4, 0.58, 0.0005, 0.01);
        return checkDispatch(*controls.winds(), props, 0.0, WindClass::wr, "WNLH40 star, standalone WR specsyn");
    }
    catch (const std::exception& error)
    {
        std::cerr << "testVWindDispatchStandaloneWNL: threw: " << error.what() << "\n";
        return 1;
    }
}

// Winds retains a live reference to the SimControls it was
// constructed with, matching Specsyn's/Extinct's/Yields's own
// identical pattern -- checked here the same way
// testSpecsynLib.cpp checks Specsyn's own controls().
static auto testWindsControlsAccessor() -> int
{
    const feedback::Winds winds(testControls);
    if (&winds.controls() != &testControls)
    {
        std::cerr << "testWindsControlsAccessor: controls() did not return "
            "a reference to the SimControls this Winds was constructed with\n";
        return 1;
    }
    return 0;
}

auto testWinds() -> int
{
    int result = 0;
    result += testVWindWRWNEUnclamped();
    result += testVWindWRWCUnclamped();
    result += testVWindWRWNLCompositionUsesWNFormula();
    result += testVWindWRGammaEGreaterThanOne();
    result += testVWindWRClampToLower();
    result += testVWindWRClampToUpper();
    result += testWRWindModelDefault();
    result += testVWindWRNone();
    result += testVWindWRLOverC();
    result += testWindFluxesZeroMdotLOverC();
    result += testVWindWRModelSwitchLive();
    result += testWRWindModelStrings();
    result += testOBWindModelDefault();
    result += testVWindOBNone();
    result += testVWindOBModels();
    result += testVWindOBModelSwitchLive();
    result += testVWindOBVink01SuperEddington();
    result += testOBWindModelStrings();
    result += testAGBOtherWindModelDefaults();
    result += testVWindAGB();
    result += testVWindOther();
    result += testWindModelsIndependent();
    result += testAGBOtherWindModelStrings();
    result += testVWindDispatch();
    result += testVWindDispatchChainedWNL();
    result += testVWindDispatchStandaloneWNL();
    result += testWindsControlsAccessor();
    return result;
}
