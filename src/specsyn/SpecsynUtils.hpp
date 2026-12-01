/**
 * @file SpecsynUtils.hpp
 * @author Mark Krumholz
 * @brief Utility methods for dealing with spectral library files
 * @date 2026-07-20
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#ifndef SPECSYNUTILS_HPP
#define SPECSYNUTILS_HPP

#include "../tracks/TrackCommons.hpp"
#include "SpecsynCommons.hpp"
#include <cstddef>
#include <filesystem>
#include <string>
#include <toml.hpp>
#include <utility>
#include <vector>

namespace specsyn
{
    /**
     * @brief Read a spectral library registry file
     * @param registryName Name of the registry file
     * @returns A pair consisting of a toml table containing the
     *          contents of the registry a the path from which the
     *          table was read.
     * @details
     * This routine checks that registryName exists, is a valid toml
     * file, and that every entry it lists has at least a "file"
     * field. Unlike a track registry (see TrackUtils.cpp's own
     * parseRegistry(), which does require every entry to also have a
     * "Fe_H" field), a spectra registry's entries are not all
     * guaranteed to share the same [Fe/H]-parameterized shape -- e.g.
     * a white dwarf atmosphere grid (read by SpecsynLibWD) has no
     * [Fe/H] axis at all -- so "Fe_H" is not required upfront here;
     * any code that actually needs a specific entry's Fe_H values
     * (e.g. findMatchingSpectra) fails clearly on its own if that
     * entry doesn't have any, at the point it is actually used, rather
     * than this function rejecting the entire registry file just
     * because one entry in it happens not to need that field. Throws
     * a runtime error if any of the above conditions are not met.
     */
    auto parseRegistry(const std::string& registryName = defaultRegistry)
    -> std::pair<toml::table, std::filesystem::path>;

    /**
     * @brief Get list of HDF5 groups containing spectra matching given inputs
     * @param spectraName Name of the spectral model
     * @param fehMin Minimum [Fe/H] value
     * @param fehMax Maximum [Fe/H] value
     * @param afe Value of [alpha/Fe]
     * @param cfe Value of [C/Fe]
     * @param microTurb Microturbulent velocity, in km/s
     * @param r Spectral resolution
     * @param registryName Name of the spectral library registry file
     * @returns A pair consisting of a vector of [Fe/H] values and corresponding group names
     * @details
     * Among the groups in the spectral model's HDF5 file whose afe,
     * cfe, microTurb (stored as "micro" in the file), and r attributes
     * all match the corresponding input values (a group missing one of
     * these is treated as matching regardless of the corresponding
     * input value), this returns the minimal bracketing subset whose
     * feh values encompass [fehMin, fehMax] -- that is, the largest
     * available feh <= fehMin (or the smallest available feh, if none
     * is <= fehMin) through the smallest available feh >= fehMax (or
     * the largest available feh, if none is >= fehMax), inclusive --
     * mirroring TrackUtils::findMatchingTracks's identical bracketing
     * behavior (see its own comment for why: a query point exactly at
     * fehMin or fehMax, or a caller like SpecsynLibChained that passes
     * a star population's own [Fe/H] range straight through, still
     * needs a real bracketing grid point on each side to interpolate
     * from, not just whatever feh values happen to fall strictly
     * inside [fehMin, fehMax]). The returned vectors are sorted by
     * increasing [Fe/H].
     */
    auto findMatchingSpectra(
        const std::string& spectraName,
        double fehMin,
        double fehMax,
        double afe = tracks::defaultAFe,
        double cfe = defaultCFe,
        double microTurb = defaultMicroTurb,
        double r = defaultR,
        const std::string& registryName = defaultRegistry)
    -> std::pair<std::vector<double>, std::vector<std::string>>;

    /**
     * @brief Get a spectral library's default microturbulent velocity
     * @param spectraName Name of the spectral model
     * @param registryName Name of the spectral library registry file
     * @returns The library's micro_default value, in km/s, as recorded
     *   in its registry entry, or defaultMicroTurb if its entry has no
     *   micro_default field at all
     * @throws std::runtime_error if spectraName is not a spectra set in
     *   the registry
     * @details
     * Different libraries commonly warrant different default
     * microturbulent velocities -- e.g. hot, massive OB stars are
     * conventionally modeled with substantially more microturbulence
     * than cooler, lower-mass stars -- so unlike the other filtering
     * criteria (afe, cfe, r), this default is looked up per library
     * from the registry rather than sharing a single constant across
     * every library. A library with no microturbulence axis at all
     * (e.g. CK04) has no micro_default entry to look up in the first
     * place, rather than this being a mistake on the caller's part, so
     * that case falls back to defaultMicroTurb instead of throwing --
     * a harmless placeholder, since such a library's groups also carry
     * no "micro" attribute for findMatchingSpectra to ever actually
     * filter on.
     */
    auto getMicroDefault(
        const std::string& spectraName,
        const std::string& registryName = defaultRegistry) -> double;

    /**
     * @brief Return all [alpha/Fe] values present in a spectral library
     * @param spectraName Name of the spectral model
     * @param cfe Value of [C/Fe] (used to filter groups, matching findMatchingSpectra)
     * @param microTurb Microturbulent velocity in km/s (same filtering)
     * @param r Spectral resolution (same filtering)
     * @param registryName Name of the spectral library registry file
     * @returns Distinct afe values found on groups that match cfe, microTurb, and r
     *   (with a missing attribute treated as a wildcard, exactly as in
     *   findMatchingSpectra), sorted ascending. Returns an empty vector if no group
     *   in the file carries an afe attribute at all (e.g. TLUSTY).
     * @details
     * Used by SpecsynLibNoWind when the requested afe value has no exact match:
     * calling this first reveals what afe values are available, from which the
     * two bracketing values can be identified for interpolation.
     */
    auto findAfeValues(
        const std::string& spectraName,
        double cfe = defaultCFe,
        double microTurb = defaultMicroTurb,
        double r = defaultR,
        const std::string& registryName = defaultRegistry) -> std::vector<double>;

    /**
     * @brief Refine a wavelength grid so every given range contains at least a minimum number of points
     * @param wl The wavelength grid to refine, in Angstrom; must be
     *   strictly increasing and strictly positive, with at least 2
     *   points (not checked here -- see Specsyn::checkWlGrid)
     * @param ranges Wavelength ranges, {minimum, maximum} in Angstrom,
     *   each of which should end up containing at least minPoints
     *   points of the returned grid; typically the rest-frame
     *   supports of a set of photometric filters
     * @param minPoints The minimum number of grid points each range
     *   should contain; 0 disables refinement entirely, returning wl
     *   unchanged
     * @return The refined grid, still strictly increasing, and still
     *   spanning exactly [wl.front(), wl.back()]
     * @throws std::invalid_argument if minPoints is 1 -- at least two
     *   points are needed to span a range
     * @details
     * Every range is first clipped to [wl.front(), wl.back()], so
     * that the grid's own extent never changes, and a range with
     * zero width or no overlap with the grid at all after clipping
     * is dropped. The clipped ranges are then processed one at a
     * time: if a range's closed interval [lo, hi] already contains
     * at least minPoints grid points it is left alone; otherwise
     * every point inside it is removed and replaced by minPoints
     * points logarithmically spaced from lo to hi inclusive
     * (matching the logarithmic spacing of the default output grid).
     * Since the removed interval is closed, no inserted point can
     * duplicate a surviving one.
     *
     * Ranges are processed from widest to narrowest in log
     * wavelength, ln(hi / lo), not in the order given (ties keep
     * their order, so the result is deterministic). A refined
     * range's spacing in ln(wavelength) is ln(hi / lo) /
     * (minPoints - 1), so every range refined later in this order
     * is spaced at least as finely as any refined before it: where
     * a later range overlaps an earlier one, it can only ever
     * replace points with more finely spaced ones, never coarser.
     * Processing in the order given would not guarantee this -- a
     * wide range processed after a narrow one it partly overlaps
     * could replace part of the narrow range's refined points with
     * its own coarser ones.
     */
    auto refineWlGrid(std::vector<double> wl,
        const std::vector<std::pair<double, double>>& ranges,
        std::size_t minPoints) -> std::vector<double>;

} // namespace specsyn

#endif // SPECSYNUTILS_HPP
