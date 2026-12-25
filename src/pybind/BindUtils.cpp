/**
 * @file BindUtils.cpp
 * @author Mark Krumholz
 * @brief Python bindings for utils::getFilePath and slug's physical constants (utils/Constants.hpp)
 * @date 2026-10-24
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#include "Bindings.hpp"
#include "../utils/Constants.hpp"
#include "../utils/MiscUtils.hpp"
#include <filesystem>
#include <optional>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h> // NOLINT(misc-include-cleaner); needed for std::optional conversion
#include <pybind11/stl/filesystem.h> // NOLINT(misc-include-cleaner); needed for std::filesystem::path conversion
#include <string>
#include <string_view>

static constexpr std::string_view getFilePathDocstring =
    R"doc(Find a file the way slug finds its own data files.

Parameters
----------
fileName : str
    The file's name or path.
prefix : str, optional
    A directory, relative to each search directory below, in which to
    look for fileName (e.g. "data/imfs"); default none.

Returns
-------
path : pathlib.Path or None
    The first match found, searching in this order: fileName itself
    (relative to the current working directory, or absolute); and, if
    fileName is not absolute, prefix/fileName within the directory named
    by the SLUG_DIR environment variable, within each directory listed in
    the SLUG_DATA_PATH environment variable, in order (slugpy adds slug's
    per-user data directory and its own bundled data to it), and within
    the slug source tree this module was built from, if any. None if
    there is no match.)doc";

static constexpr std::string_view constantsDocstring =
    R"doc(Physical constants and unit conversions slug itself uses, in cgs units.

These are exactly the values in slug's C++ utils namespace
(src/utils/Constants.hpp): most come straight from the GSL slug was
built against (gsl_const_cgsm.h), so they can differ slightly between
GSL versions; the rest (yr, Rsun, Lsun, Jy) are exact definitions.

Attributes
----------
c : float
    Speed of light, cm/s.
h : float
    Planck's constant, erg s.
Ryd : float
    Rydberg energy, erg.
G : float
    Gravitational constant, cm^3/g/s^2.
pc : float
    Parsec, cm.
Angstrom : float
    Angstrom, cm.
sigmaSB : float
    Stefan-Boltzmann constant, erg/cm^2/s/K^4.
kB : float
    Boltzmann's constant, erg/K.
eV : float
    Electron volt, erg.
Msun : float
    Solar mass, g.
day : float
    Day, s.
yr : float
    Julian year (365.25 days), s.
Rsun : float
    Solar radius (IAU 2015 nominal value), cm.
Lsun : float
    Solar luminosity (IAU 2015 nominal value), erg/s.
Jy : float
    Jansky, erg/s/cm^2/Hz.)doc";

// Disable linting for includes -- the pybind macro magic seems to confuse
// the linter
// NOLINTBEGIN(misc-include-cleaner)
void bindUtils(py::module_& m)
{
    m.def("getFilePath",
            [](const std::string& fileName, const std::string& prefix) -> std::optional<std::filesystem::path>
            {
                auto path = utils::getFilePath(fileName, prefix);
                if (path.empty()) { return std::nullopt; }
                return path;
            },
            getFilePathDocstring.data(), py::arg("fileName"), py::arg("prefix") = "");

    auto constants = m.def_submodule("constants", constantsDocstring.data());
    constants.attr("c") = utils::c;
    constants.attr("h") = utils::h;
    constants.attr("Ryd") = utils::Ryd;
    constants.attr("G") = utils::G;
    constants.attr("pc") = utils::pc;
    constants.attr("Angstrom") = utils::Angstrom;
    constants.attr("sigmaSB") = utils::sigmaSB;
    constants.attr("kB") = utils::kB;
    constants.attr("eV") = utils::eV;
    constants.attr("Msun") = utils::Msun;
    constants.attr("day") = utils::day;
    constants.attr("yr") = utils::yr;
    constants.attr("Rsun") = utils::Rsun;
    constants.attr("Lsun") = utils::Lsun;
    constants.attr("Jy") = utils::Jy;
}
// NOLINTEND(misc-include-cleaner)
