/**
 * @file SpecsynBlackbody.hpp
 * @author Mark Krumholz
 * @brief A blackbody-spectrum specialization of Specsyn
 * @date 2026-07-18
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#ifndef SPECSYNBLACKBODY_HPP
#define SPECSYNBLACKBODY_HPP

#include "../io/SimControls.hpp"
#include "../utils/Constants.hpp"
#include "Specsyn.hpp"
#include <cstddef>
#include <vector>

namespace specsyn
{

    /**
     * @class SpecsynBlackbody
     * @brief An example Specsyn specialization, for testing and validation only
     * @details
     * This class is an example specialization of the Specsyn class,
     * provided for testing and validation of the spectral synthesis
     * architecture only; it should not be used in production
     * simulations. It treats every star as a perfect blackbody
     * radiating at its effective temperature, with a radius set by
     * its luminosity and temperature via the Stefan-Boltzmann law.
     */
    class SpecsynBlackbody : public Specsyn
    {
        // Physical constants, in cgs units, used by this class
        static constexpr double planckH = utils::h;       /**< Planck constant, erg s */
        static constexpr double speedOfLight = utils::c;   /**< Speed of light, cm/s */
        static constexpr double rydberg = utils::Ryd;      /**< Rydberg energy, erg */
        static constexpr double boltzmannK = utils::kB;    /**< Boltzmann constant, erg/K */

        // Default number of points in the wavelength grid, used when
        // the caller doesn't request a grid of their own -- see the
        // constructor
        static constexpr std::size_t nWlDefault = 1000;

    public:

        /**
         * @brief Construct a SpecsynBlackbody
         * @param wl Output wavelength grid, in Angstrom; must be
         *   empty, or else have at least 2 points, all strictly
         *   positive and strictly increasing (see
         *   Specsyn::checkWlGrid). An empty vector is a flag to fall
         *   back on this class's own default grid -- see @details
         * @param controls Simulation controls; forwarded unchanged to
         *   Specsyn's own constructor -- see its comment
         * @throws std::invalid_argument if wl is non-empty but fails
         *   Specsyn::checkWlGrid
         * @details
         * If wl is empty, wl_ is set to a grid of nWlDefault points,
         * logarithmically spaced from hc / (10 Ry) to hc / (0.01 Ry).
         * Otherwise wl_ is simply a copy of wl -- which need not be
         * uniformly spaced in either wavelength or log wavelength
         * (e.g. one refined around a set of narrowband filters, see
         * refineWlGrid).
         */
        explicit SpecsynBlackbody(const std::vector<double>& wl,
            const io::SimControls& controls);

        /**
         * @brief Compute the blackbody spectrum of a single star
         * @param props Stellar properties, as produced by evaluating
         *   the Interpolator1D returned by Tracks2D::getIsochrone at
         *   this star's mass
         * @param feh [Fe/H] value of the star; unused, since a
         *   blackbody spectrum depends only on temperature and radius
         * @return The star's spectrum, evaluated on the wavelength
         *   grid returned by wl(), in units of erg/s/Angstrom
         */
        [[nodiscard]] auto spec(const StarData& props, double feh) const -> std::vector<double> override;
    };

} // namespace specsyn

#endif // SPECSYNBLACKBODY_HPP
