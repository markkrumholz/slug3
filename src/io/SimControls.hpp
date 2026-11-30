/**
 * @file SimControls.hpp
 * @author Mark Krumholz
 * @brief Implements a class to control simulation flow and physics settings
 * @date 16-07-2026
 * @copyright Copyright (c) 2026 Mark Krumholz. All rights reserved.
 */

#ifndef SIMCONTROLS_HPP
#define SIMCONTROLS_HPP

#include "../extinct/Extinct.hpp"
#include "../feedback/FeedbackCommons.hpp"
#include "../feedback/Winds.hpp"
#include "../nebular/Nebular.hpp"
#include "../nebular/NebularCommons.hpp"
#include "../pdfs/PDF.hpp"
#include "../phot/FilterCollection.hpp"
#include "../specsyn/Specsyn.hpp"
#include "../specsyn/SpecsynCommons.hpp"
#include "../tracks/Tracks2D.hpp"
#include "../tracks/Tracks3D.hpp"
#include "../utils/ParseUtils.hpp"
#include "../utils/TrackedDeck.hpp"
#include "../yields/YieldCommons.hpp"
#include "../yields/Yields.hpp"
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <toml.hpp>
#include <utility>
#include <vector>

namespace io
{
    /**
     * @brief Prefix under which to resolve an IMF PDF file
     * @details
     * Shared by SimControls's constructor (reading stars.IMF via
     * utils::initPDFFromKey()) and SimControls::setIMF() (via
     * utils::initPDFFromString()), so both resolve an IMF file name
     * identically.
     */
    inline const std::string imfPrefix = // NOLINT(bugprone-throwing-static-initialization,cert-err58-cpp) -- built from fixed string literals, so the (theoretically throwing) path conversion can never actually throw here
        (std::filesystem::path("data") / std::filesystem::path("imfs")).string();

    /**
     * @class SimControls
     * @brief A class to hold simulation control flow information and physics settings
     * @details
     * Originally two separate classes -- SimControls (control flow:
     * IO, trial count, output timing) and SimPhysics (physics
     * choices: IMF, tracks, spectral synthesis) -- merged into one,
     * since in practice almost every consumer (Cluster, SimCluster,
     * OutputManager, every Specsyn-derived constructor) needed both
     * together anyway, and keeping them separate produced duplicated
     * state (e.g. the integrator tolerances below, which used to be
     * copied into Specsyn and Cluster independently at construction
     * time). Every object built by this class that itself needs the
     * integrator tolerances -- the spectral synthesizer built by
     * readSpectra() -- holds a live reference back to this object
     * (see Specsyn's own controls_ member) rather than a snapshot, so
     * this object is neither copyable nor movable: its address must
     * stay fixed for the lifetime of anything holding such a
     * reference.
     */
    class SimControls
    {
    public:

        /**
         * @brief An enum to hold output modes
         */
        enum class OutputMode : std::uint8_t {
            h5,         /**< HDF5 output, consolidated into a single file (see OutputManagerH5's own header comment on what this means when built with OpenMP) */
            h5divided,  /**< Same as h5, but skips the final consolidation step when built with OpenMP, leaving one HDF5 file per thread -- preferable for very large runs where consolidating into a single file would itself be costly */
            ascii       /**< ASCII output */
        };

        /**
         * @brief An enum to hold simulation types
         */
        enum class SimType : std::uint8_t {
            cluster, /**< Cluster simulation */
            galaxy,  /**< Galaxy simulation */
            none     /**< Dummy value */
        };

        /**
         * @brief Default-construct a SimControls with all defaults
         * @details
         * Produces a SimControls with every control-flow parameter at
         * its default value (simType = none, verbosity = 0, nTrial =
         * 1, etc.) and every physics setting left invalid/empty (no
         * IMF, no tracks, no spectral synthesizer, ...). Intended for
         * use where only the control-flow defaults (in particular the
         * integrator tolerances) matter, not the physics settings --
         * see io::defaultControls() in the Python bindings for the
         * shared instance used for exactly this purpose.
         */
        SimControls() = default;

        /**
         * @brief Initialize the simulation controls and physics settings from the input deck
         * @param inputDeck A toml table holding the input deck
         */
        explicit SimControls(const toml::table& inputDeck);

        // Non-copyable and non-movable: the spectral synthesizer
        // readSpectra() builds, and the nebular emission grid
        // readNebular() builds, each store a live reference back to
        // *this (see Specsyn's own controls_ member, and Nebular's own
        // simControls_ member) -- this object's address must never
        // change after construction for those references to stay
        // valid. (specsyn_/filters_/extinct_/nebular_/yields_/tracks_/
        // constFeHTracks_ are all held by shared_ptr, so none of them
        // force non-copyability/non-movability on their own the way an
        // owned non-copyable value member would -- the live
        // back-reference above is the only reason this class can't be
        // either.)
        SimControls(const SimControls&) = delete;
        auto operator=(const SimControls&) -> SimControls& = delete;
        SimControls(SimControls&&) = delete;
        auto operator=(SimControls&&) -> SimControls& = delete;
        ~SimControls() = default;

        // Getters for control flow

        /**
         * @brief Return simulation type
         * @return Simulation type
         */
        [[nodiscard]] auto simType() const { return simType_; }

        /**
         * @brief Return output mode
         * @return Output mode
         */
        [[nodiscard]] auto outputMode() const { return outputMode_; }

        /**
         * @brief Return model name
         * @return Model name
         */
        [[nodiscard]] auto modelName() const { return modelName_; }

        /**
         * @brief Return output directory
         * @return Output directory
         * @details
         * This is the directory into which output will be written.
         * An empty string (the default) means output will be written
         * into the current working directory.
         */
        [[nodiscard]] auto outDir() const { return outDir_; }

        /**
         * @brief Return verbosity level
         * @return Verbosity level
         */
        [[nodiscard]] auto verbosity() const { return verbosity_; }

        /**
         * @brief Return the random number seed given in the input deck
         * @return The top-level rng_seed key, or an empty optional if
         *   it was not given (in which case the random number
         *   generator is seeded from the operating system's own
         *   entropy source instead, and seedRng() does nothing)
         */
        [[nodiscard]] auto rngSeed() const -> std::optional<unsigned long> { return rngSeed_; }

        /**
         * @brief Seed the global random number generator from rng_seed, for one segment of a run
         * @param runSegment 0 for a fresh run, or, for a run resumed
         *   with --restart, the number of trials the run being
         *   restarted had already completed
         * @details
         * Does nothing if rng_seed was not given (see rngSeed()).
         * Otherwise seeds utils::rng() with rng_seed, putting each
         * thread's engine on its own pcg stream, chosen from this
         * process's MPI rank and runSegment via utils::rngStreamBase()
         * -- so that neither different MPI ranks, nor a resumed run and
         * the run it resumes, ever draw the same random sequence. The
         * constructor calls this with runSegment = 0; SimCluster::run()/
         * SimGalaxy::run() call it again when restarting, once they know
         * how many trials were already done. Const because it changes
         * only the process-wide random number generator, not this
         * object.
         */
        void seedRng(unsigned long runSegment) const;

        /**
         * @brief Whether an input-deck key that is never used is an error
         * @return The value of the optional top-level strict_input key,
         *   false by default. If false, such a key only produces a
         *   warning (see unusedKeys()).
         */
        [[nodiscard]] auto strictInput() const { return strictInput_; }

        /**
         * @brief Input-deck keys that were never used
         * @return One report per key, in path order: its path, its line
         *   in the deck (0 if the deck was not parsed from text), and a
         *   hint for what it may have been meant to be (empty if none).
         *   Empty for a deck with no stray keys. Filled in at the end of
         *   construction, and empty for a default-constructed SimControls.
         */
        [[nodiscard]] auto unusedKeys() const -> const std::vector<utils::DeckKeyReport>& { return unusedKeys_; }

        /**
         * @brief Input-deck keys that were valid but deliberately not read
         * @return One report per key, in path order, each with the reason
         *   it was skipped, e.g. "nebular.compute_neb is false". These
         *   are not stray: the key is fine, but nothing in this
         *   simulation uses it.
         */
        [[nodiscard]] auto ignoredKeys() const -> const std::vector<utils::DeckKeyReport>& { return ignoredKeys_; }

         /**
         * @brief Return number of trials in the simulation
         * @return Number of trials
         */
        [[nodiscard]] auto nTrial() const { return nTrial_; }

        /**
         * @brief Return the times at which output should occur
         * @return A vector of output times
         * @details
         * If explicit output times were specified in the input deck
         * (either directly, or as a uniformly- or log-spaced grid),
         * returns a copy of that array. If instead a distribution of
         * output times was specified, returns a single-element vector
         * containing one time drawn from that distribution.
         */
        [[nodiscard]] auto outTimes() const -> std::vector<double>
        {
            if (!outTimes_.empty()) { return outTimes_; }
            return { outTimeDist_.draw() };
        }

        /**
         * @brief Return the relative tolerance for PDF integration
         * @return Relative tolerance passed to PDFIntegrator (default 1e-2)
         */
        [[nodiscard]] auto intRelTol() const { return intRelTol_; }

        /**
         * @brief Return the absolute tolerance for PDF integration
         * @return Absolute tolerance passed to PDFIntegrator (default 1e-3)
         */
        [[nodiscard]] auto intAbsTol() const { return intAbsTol_; }

        /**
         * @brief Return the maximum number of bisection iterations for PDF integration
         * @return Max bisection iterations passed to PDFIntegrator (0 =
         *   unlimited; default 2^19 -- see intMaxIter_'s own comment
         *   for why); not a count of raw integrand evaluations, which
         *   each iteration costs several of -- see GKIntegrator::
         *   integrate()'s own comment
         */
        [[nodiscard]] auto intMaxIter() const { return intMaxIter_; }

        /**
         * @brief Return the redshift
         * @return Redshift applied by every Specsyn's and Extinct's
         *   own wlObs() (default 0, i.e. no redshift)
         */
        [[nodiscard]] auto z() const { return z_; }

        /**
         * @brief Return the minimum number of wavelength grid points requested across each filter
         * @return spectra.min_filter_points from the input deck, or
         *   specsyn::defaultMinFilterPoints if not given; 0 means no
         *   refinement
         * @details
         * Applied only once, when readSpectra() builds the output
         * wavelength grid at construction -- see that function's own
         * comment, and specsyn::refineWlGrid()'s. Changing the
         * filters or redshift afterward (setFilters()/setZ()) does not
         * re-refine the grid of a spectral synthesizer that already
         * exists.
         */
        [[nodiscard]] auto minFilterPoints() const { return minFilterPoints_; }

        /**
         * @brief Return the checkpoint interval, in trials
         * @return The number of trials between checkpoints; 0 (the
         *   default) means checkpointing is disabled. See
         *   OutputManagerH5::checkpoint()'s own comment for what a
         *   non-zero value actually does.
         */
        [[nodiscard]] auto checkpointInterval() const { return checkpointInterval_; }

        /**
         * @brief Return the input deck's own text
         * @return The toml table this SimControls was constructed
         *   from, re-serialized back to text -- not necessarily
         *   byte-identical to whatever text/file originally produced
         *   that table (toml++'s own operator<<, not the original
         *   source, does the formatting), but parses back to an
         *   equivalent table. Empty if this SimControls was built by
         *   the default constructor, with no input deck at all.
         * @details
         * Read by OutputManagerH5/OutputManagerAscii to record the
         * deck verbatim into the output file for provenance, so that a
         * SimControls built without a backing input deck at all (e.g.
         * from Python) still gives them something equivalent to record
         * -- unlike the six output.write_* flags (see writeCluster()
         * and its own siblings, just below), computed and cached once,
         * at construction, this has no corresponding setter: unlike
         * those flags, there is no legitimate reason for a caller to
         * override what deck actually built this SimControls.
         */
        [[nodiscard]] auto inputDeckStr() const -> const std::string& { return inputDeckStr_; }

        /**
         * @brief Whether the clusters group/file should be written
         * @return True (the default) unless output.write_cluster was
         *   set to false in the input deck; see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeCluster() const { return writeCluster_; }

        /**
         * @brief Whether the cluster_spectra group/file should be written
         * @return True (the default) unless output.write_cluster_spec
         *   was set to false in the input deck; see OutputManager's
         *   own constructor for how this is enforced
         */
        [[nodiscard]] auto writeClusterSpec() const { return writeClusterSpec_; }

        /**
         * @brief Whether the cluster_phot group/file should be written
         * @return True (the default) unless output.write_cluster_phot
         *   was set to false in the input deck; see OutputManager's
         *   own constructor for how this is enforced
         */
        [[nodiscard]] auto writeClusterPhot() const { return writeClusterPhot_; }

        /**
         * @brief Whether the galaxy group/file should be written
         * @return True (the default) unless output.write_galaxy was
         *   set to false in the input deck; only meaningful for a
         *   galaxy-type simulation -- see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeGalaxy() const { return writeGalaxy_; }

        /**
         * @brief Whether the galaxy_spectra group/file should be written
         * @return True (the default) unless output.write_galaxy_spec
         *   was set to false in the input deck; only meaningful for a
         *   galaxy-type simulation -- see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeGalaxySpec() const { return writeGalaxySpec_; }

        /**
         * @brief Whether the galaxy_phot group/file should be written
         * @return True (the default) unless output.write_galaxy_phot
         *   was set to false in the input deck; only meaningful for a
         *   galaxy-type simulation -- see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeGalaxyPhot() const { return writeGalaxyPhot_; }

        /**
         * @brief Whether the cluster_yields group/file should be written
         * @return True (the default) unless output.write_cluster_yields
         *   was set to false in the input deck; see OutputManager's
         *   own constructor for how this is enforced
         */
        [[nodiscard]] auto writeClusterYields() const { return writeClusterYields_; }

        /**
         * @brief Whether the galaxy_yields group/file should be written
         * @return True (the default) unless output.write_galaxy_yields
         *   was set to false in the input deck; only meaningful for a
         *   galaxy-type simulation -- see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeGalaxyYields() const { return writeGalaxyYields_; }

        /**
         * @brief Whether the cluster_feedback group/file should be written
         * @return True (the default) unless output.write_cluster_feedback
         *   was set to false in the input deck; see OutputManager's
         *   own constructor for how this is enforced
         */
        [[nodiscard]] auto writeClusterFeedback() const { return writeClusterFeedback_; }

        /**
         * @brief Whether the galaxy_feedback group/file should be written
         * @return True (the default) unless output.write_galaxy_feedback
         *   was set to false in the input deck; only meaningful for a
         *   galaxy-type simulation -- see OutputManager's own
         *   constructor for how this is enforced
         */
        [[nodiscard]] auto writeGalaxyFeedback() const { return writeGalaxyFeedback_; }

        /**
         * @brief Set the relative tolerance for PDF integration
         * @param tol New relative tolerance
         * @details
         * Any spectral synthesizer built by this SimControls (see
         * specsyn()) reads this value live, not a snapshot, so the
         * new tolerance takes effect the next time it integrates --
         * no need to rebuild the synthesizer or any Cluster built
         * from this SimControls.
         */
        void setIntRelTol(double tol) { intRelTol_ = tol; }

        /**
         * @brief Set the absolute tolerance for PDF integration
         * @param tol New absolute tolerance
         * @details
         * See setIntRelTol()'s own comment on live (not snapshotted) effect.
         */
        void setIntAbsTol(double tol) { intAbsTol_ = tol; }

        /**
         * @brief Set the maximum number of bisection iterations for PDF integration
         * @param n New maximum (0 = unlimited); not a count of raw
         *   integrand evaluations -- see intMaxIter_'s own comment
         * @details
         * See setIntRelTol()'s own comment on live (not snapshotted) effect.
         */
        void setIntMaxIter(std::size_t n) { intMaxIter_ = n; }

        /**
         * @brief Set the redshift
         * @param z New redshift
         * @details
         * Every Specsyn/Extinct built by this SimControls reads this
         * value live, not a snapshot (see z()), so the new redshift
         * takes effect the next time their own wlObs() is called --
         * no need to rebuild them.
         */
        void setZ(double z) { z_ = z; }

        /**
         * @brief Set the checkpoint interval, in trials
         * @param interval New checkpoint interval; 0 disables
         *   checkpointing
         * @details
         * Unlike setting output.checkpoint_interval in an input deck,
         * this plain setter does not check outputMode() -- a caller
         * (e.g. from Python) could use it to set up the same illegal
         * combination (a non-zero interval with ascii output) the
         * constructor rejects when parsing a real input deck. That
         * combination is instead caught defensively where it would
         * actually matter, by OutputManagerAscii::checkpoint()
         * throwing (see its own comment), rather than here.
         */
        void setCheckpointInterval(unsigned long interval) { checkpointInterval_ = interval; }

        /**
         * @brief Set the model name
         * @param name New model name (base name of output file(s))
         * @details
         * Like modelName_ itself, this is read by an OutputManager at
         * its own construction, not live, so assigning this only
         * affects an OutputManager built from this SimControls
         * afterward, not one already built from it.
         */
        void setModelName(std::string name) { modelName_ = std::move(name); }

        /**
         * @brief Set the output directory
         * @param dir New output directory path; empty string means the
         *   current working directory
         * @details
         * Like outDir_ itself, this is read by an OutputManager at
         * its own construction, not live, so assigning this only
         * affects an OutputManager built from this SimControls
         * afterward, not one already built from it.
         */
        void setOutDir(std::string dir) { outDir_ = std::move(dir); }

        /**
         * @brief Set the number of trials
         * @param n New number of trials
         */
        void setNTrial(unsigned long n) { nTrial_ = n; }

        /**
         * @brief Set the output mode
         * @param mode New output mode
         * @details
         * Like outputMode_ itself, this determines what kind of
         * OutputManager is built, so assigning this only affects an
         * OutputManager built from this SimControls afterward, not one
         * already built from it.
         */
        void setOutputMode(OutputMode mode) { outputMode_ = mode; }

        /**
         * @brief Set the verbosity level
         * @param verbosity New verbosity level (0 = no extra output)
         */
        void setVerbosity(unsigned int verbosity) { verbosity_ = verbosity; }

        /**
         * @brief Set the output times
         * @param times New output times, in years
         * @details
         * Replaces any times or time distribution set by the input deck.
         * Clears outTimeDist_ since outTimes_ and outTimeDist_ are
         * mutually exclusive: outTimes() returns the explicit vector
         * when non-empty, and draws from outTimeDist_ only when
         * outTimes_ is empty (see outTimes()'s own body).
         */
        void setOutTimes(std::vector<double> times)
        {
            if (times.empty())
            {
                throw std::invalid_argument(
                    "setOutTimes: output time list must not be empty");
            }
            outTimes_ = std::move(times);
            outTimeDist_ = pdfs::PDF();
        }

        /**
         * @brief Set whether the clusters group/file should be written
         * @param value New value for writeCluster()
         * @details
         * Lets a caller (e.g. from Python, where there is no
         * output.write_cluster input-deck entry to set this through)
         * enable or suppress cluster output on an already-constructed
         * SimControls. Unlike setIntRelTol()/setZ()/etc., this is not
         * read live by an already-built OutputManagerH5/
         * OutputManagerAscii: each one decides once, at its own
         * construction, which groups/files to create at all (see
         * OutputManager's own constructor), so this setter only
         * affects an OutputManagerH5/OutputManagerAscii built from
         * this SimControls afterward, not one already built from it.
         */
        void setWriteCluster(bool value) { writeCluster_ = value; }

        /**
         * @brief Set whether the cluster_spectra group/file should be written
         * @param value New value for writeClusterSpec()
         * @details
         * See setWriteCluster()'s own comment on when this does (and
         * does not) take effect.
         */
        void setWriteClusterSpec(bool value) { writeClusterSpec_ = value; }

        /**
         * @brief Set whether the cluster_phot group/file should be written
         * @param value New value for writeClusterPhot()
         * @details
         * See setWriteCluster()'s own comment on when this does (and
         * does not) take effect.
         */
        void setWriteClusterPhot(bool value) { writeClusterPhot_ = value; }

        /**
         * @brief Set whether the galaxy group/file should be written
         * @param value New value for writeGalaxy()
         * @details
         * Only meaningful for a galaxy-type simulation. See
         * setWriteCluster()'s own comment on when this does (and does
         * not) take effect.
         */
        void setWriteGalaxy(bool value) { writeGalaxy_ = value; }

        /**
         * @brief Set whether the galaxy_spectra group/file should be written
         * @param value New value for writeGalaxySpec()
         * @details
         * Only meaningful for a galaxy-type simulation. See
         * setWriteCluster()'s own comment on when this does (and does
         * not) take effect.
         */
        void setWriteGalaxySpec(bool value) { writeGalaxySpec_ = value; }

        /**
         * @brief Set whether the galaxy_phot group/file should be written
         * @param value New value for writeGalaxyPhot()
         * @details
         * Only meaningful for a galaxy-type simulation. See
         * setWriteCluster()'s own comment on when this does (and does
         * not) take effect.
         */
        void setWriteGalaxyPhot(bool value) { writeGalaxyPhot_ = value; }

        /**
         * @brief Set whether the cluster_yields group/file should be written
         * @param value New value for writeClusterYields()
         * @details
         * See setWriteCluster()'s own comment on when this does (and
         * does not) take effect.
         */
        void setWriteClusterYields(bool value) { writeClusterYields_ = value; }

        /**
         * @brief Set whether the galaxy_yields group/file should be written
         * @param value New value for writeGalaxyYields()
         * @details
         * Only meaningful for a galaxy-type simulation. See
         * setWriteCluster()'s own comment on when this does (and does
         * not) take effect.
         */
        void setWriteGalaxyYields(bool value) { writeGalaxyYields_ = value; }

        /**
         * @brief Set whether the cluster_feedback group/file should be written
         * @param value New value for writeClusterFeedback()
         * @details
         * See setWriteCluster()'s own comment on when this does (and
         * does not) take effect.
         */
        void setWriteClusterFeedback(bool value) { writeClusterFeedback_ = value; }

        /**
         * @brief Set whether the galaxy_feedback group/file should be written
         * @param value New value for writeGalaxyFeedback()
         * @details
         * Only meaningful for a galaxy-type simulation. See
         * setWriteCluster()'s own comment on when this does (and does
         * not) take effect.
         */
        void setWriteGalaxyFeedback(bool value) { writeGalaxyFeedback_ = value; }

        /**
         * @brief Set whether yields should be reported decomposed by channel
         * @param value New value for yieldsChannelDecomposed()
         * @details
         * Unlike setWriteCluster()/etc., this is read live by
         * Cluster::computeYields()/Galaxy::computeYields() (to decide
         * how many entries their own yields_/fieldYields_ accumulate)
         * and by OutputManagerH5::openClusterYieldsGroup()/
         * openGalaxyYieldsGroup() (to size the "yields" dataset's own
         * column count) every time each runs, not cached once -- so
         * this takes effect immediately, the same as setZ()/
         * setIntRelTol(), rather than only affecting an object built
         * afterward. Changing this on a SimControls with an
         * already-running simulation partway through a cluster's/
         * galaxy's own lifetime would leave that cluster's/galaxy's
         * own yields_ inconsistent with the new setting until its next
         * advance() call recomputes it from scratch -- not a concern
         * for the ordinary use case of setting this once, before a run
         * starts.
         */
        void setYieldsChannelDecomposed(bool value) { yieldsChannelDecomposed_ = value; }

        /**
         * @brief Set whether radioactive decay should be excluded from computed yields
         * @param value New value for noDecay()
         * @details
         * See noDecay()'s own comment for what this controls. Like
         * setYieldsChannelDecomposed(), this is read live by
         * Yields::yield()/yieldSum() every time either runs, not cached
         * once, so it takes effect immediately rather than only
         * affecting a Yields built afterward.
         */
        void setNoDecay(bool value) { noDecay_ = value; }

        /**
         * @brief Set the minimum isotope lifetime below which isotopes are treated as decaying instantly
         * @param value New value for minIsotopeLifetime(), in yr; any
         *   non-negative value, including +infinity (every unstable
         *   isotope decays instantly), is allowed
         * @throws std::invalid_argument if value is negative or NaN;
         *   this SimControls is then left unchanged
         * @details
         * Unlike setNoDecay(), this changes which isotopes yields()
         * tabulates, so if yields() is non-null it is rebuilt at once,
         * via Yields::rebuildYieldGrid(), passing that Yields' own
         * requestedIsotopes() so that any isotope restriction (e.g.
         * from yields.isotopes) is kept. If that rebuild throws (e.g.
         * because every requested isotope would now be skipped), the
         * old value is restored, yields() rebuilt with it, and the
         * exception rethrown. Clusters or galaxies already holding
         * yields computed on the old isotope list are not updated --
         * as with any rebuildYieldGrid() call, set this before a run
         * starts.
         */
        void setMinIsotopeLifetime(double value);

        // Getters for the physics settings
        /**
         * @brief Get simulation initial mass function
         * @return Pointer to the simulation initial mass function
         */
        [[nodiscard]] auto imf() const -> const auto& { return imf_; }

        /**
         * @brief Get simulation cluster mass function
         * @return Pointer to the simulation cluster mass function
         */
        [[nodiscard]] auto cmf() const -> const auto& { return cmf_; }

        /**
         * @brief Get simulation [Fe/H] distribution
         * @return Pointer to the simulation [Fe/H] distribution
         */
        [[nodiscard]] auto fehDist() const -> const auto& { return fehDist_; }

        /**
         * @brief Check whether the simulation has a spread in [Fe/H]
         * @return True if the simulation has a fixed value of [Fe/H]
         */
        [[nodiscard]] auto constFeH() const { return fehDist_.getMin() == fehDist_.getMax(); }

        /**
         * @brief Get simulation star formation rate
         * @return A const reference to the star formation rate, in
         *   Msun/yr as a function of time -- see buildConstantSFR()'s
         *   own comment for the exact meaning; invalid/empty if
         *   galaxy.sfr_dist was given instead of galaxy.sfr (see
         *   sfrDist()'s own comment)
         */
        [[nodiscard]] auto sfr() const -> const auto& { return sfr_; }

        /**
         * @brief Get the distribution from which a single, constant star formation rate is drawn
         * @return A const reference to the distribution requested via
         *   galaxy.sfr_dist; invalid/empty if galaxy.sfr was given
         *   instead (see sfr()'s own comment)
         * @details
         * Unlike sfr() itself (a rate as a function of time, in
         * general), this is a distribution over a single, scalar rate
         * value -- exactly one of galaxy.sfr/galaxy.sfr_dist is
         * required for a galaxy-type simulation (see the constructor's
         * own comment, in the .cpp file, for the exact rule). When
         * sfr_dist is the one given, no
         * SimControls-level rate exists at all: each Galaxy instead
         * draws its own, independent constant rate from this
         * distribution at construction, via buildConstantSFR() -- see
         * Galaxy::Galaxy()'s own comment.
         */
        [[nodiscard]] auto sfrDist() const -> const auto& { return sfrDist_; }

        /**
         * @brief Get simulation cluster lifetime function
         * @return Pointer to the simulation cluster lifetime function
         */
        [[nodiscard]] auto clf() const -> const auto& { return clf_; }

        /**
         * @brief Get the fraction of stellar mass formed in stochastically-treated clusters
         * @return The fraction of a galaxy simulation's stellar mass
         *   that forms in clusters treated stochastically (as
         *   individual Cluster objects); the remaining (1 - fCluster())
         *   is treated as a stellar population continuous in both mass
         *   and time. Defaults to 1.0 (every star forms in a
         *   stochastic cluster); only meaningful for, and only read
         *   from, a galaxy-type simulation's own clusters.f_cluster.
         */
        [[nodiscard]] auto fCluster() const { return fCluster_; }

        /**
         * @brief Get simulation stellar tracks
         * @return A shared_ptr to the simulation stellar tracks; null
         *   only if this SimControls was default-constructed (no input
         *   deck, e.g. io::defaultControls() in the Python bindings) --
         *   like specsyn()/extinct()/nebular()/yields(), no code is
         *   expected to call this on such an instance. Once built from
         *   an input deck, this is never null, and setTracks() does not
         *   accept null either. Returned by shared_ptr, not raw
         *   pointer/reference, so a caller that read this before a
         *   later setTracks() call keeps its own copy of the original
         *   tracks fully valid and usable, independent of whatever
         *   tracks_ points to afterward.
         */
        [[nodiscard]] auto tracks() const -> std::shared_ptr<const tracks::Tracks3D> { return tracks_; }

        /**
         * @brief Get the tracks sliced to this simulation's fixed [Fe/H]
         * @return A shared_ptr to a Tracks2D object sliced at
         *   fehDist_'s (single) value, or nullptr if constFeH() is
         *   false
         * @details
         * Only valid to call if constFeH() is true. This slice is
         * computed once, in the constructor, and cached for the
         * lifetime of this SimControls object, so that Cluster objects
         * sharing a single [Fe/H] value across a simulation can all
         * query it directly instead of each computing (or racing to
         * compute) their own copy. Returned by shared_ptr -- see
         * tracks()'s own comment on why.
         */
        [[nodiscard]] auto tracks2D() const -> std::shared_ptr<const tracks::Tracks2D> { return constFeHTracks_; }

        /**
         * @brief Get minimum mass for fully stochastic treatment
         * @return Minimum mass for fully stochastic treatment
         */
        [[nodiscard]] auto minStochMass() const { return minStochMass_; }

        /**
         * @brief Get fraction of stellar mass being treated stochastically
         * @return Fraction of stellar mass being treated stochastically:
         *   the fraction of the total mass of a population drawn from
         *   imf() that is in stars of mass >= minStochMass() -- see
         *   updateFracStochMass()'s own comment
         */
        [[nodiscard]] auto fracStochMass() const { return fracStochMass_; }

        /**
         * @brief Get the mass per star, averaged over the whole IMF, of the part of the IMF treated non-stochastically
         * @return The integral of m p(m) dm from imf().getMin() to
         *   minStochMass() (clamped to imf()'s own range), where p is
         *   imf() itself (normalized by number, so that p integrates to
         *   1 over imf()'s whole range); 0 if minStochMass() <=
         *   imf().getMin(), i.e. if nothing is treated
         *   non-stochastically. For a delta-function IMF at a mass m0
         *   below minStochMass(), this is m0 itself -- the range
         *   [m0, m0] has zero width, but contains the whole IMF
         * @details
         * This is the normalization that converts an integral of a
         * per-star quantity f(m) against imf() over the
         * non-stochastic mass range, int f(m) p(m) dm, into that
         * quantity per unit *mass* of non-stochastic stars: a
         * non-stochastic population of total mass M contains
         * M * p(m) dm / nonStochIMFMass() stars in [m, m + dm], so the
         * total of f over it is M * int f(m) p(m) dm /
         * nonStochIMFMass(). Equal to (1 - fracStochMass()) times the
         * mean stellar mass of the whole IMF.
         */
        [[nodiscard]] auto nonStochIMFMass() const -> double
        {
            const double mMin = imf_.getMin();
            if (minStochMass_ <= mMin) { return 0.0; }
            // If the whole IMF is non-stochastic, use its whole-range
            // integral and mean directly: PDF::integral(a, b) is 0 for
            // any zero-width [a, b], which would otherwise give 0 for a
            // delta-function IMF (zero-width support, but all of its
            // stars in it)
            if (minStochMass_ >= imf_.getMax()) { return imf_.expectationValue() * imf_.integral(); }
            return imf_.expectationValue(mMin, minStochMass_) * imf_.integral(mMin, minStochMass_);
        }

        /**
         * @brief Get the spectral synthesizer, if any
         * @return A shared_ptr to the spectral synthesizer requested
         *   via spectra.model, or nullptr if spectra.model was not
         *   given. Returned by shared_ptr, not raw pointer -- see
         *   tracks()'s own comment on why (a caller that read this
         *   before a later setSpecsyn() call keeps its own copy fully
         *   valid, independent of what specsyn_ points to afterward).
         */
        [[nodiscard]] auto specsyn() const -> std::shared_ptr<const specsyn::Specsyn> { return specsyn_; }

        /**
         * @brief Get the filter collection used to compute photometry, if any
         * @return A shared_ptr to the filter collection requested via
         *   phot.filters, or nullptr if phot.filters was not given --
         *   see tracks()'s own comment on why this is a shared_ptr
         */
        [[nodiscard]] auto filters() const -> std::shared_ptr<const phot::FilterCollection> { return filters_; }

        /**
         * @brief Get the distribution of V-band extinction for clustered stars, if any
         * @return A const reference to the A_V distribution requested
         *   via extinct.AV; if neither extinct.AV nor extinct.AV_field
         *   was given, an invalid/empty PDF. If extinct.AV_field was
         *   given but extinct.AV was not, a valid delta function PDF
         *   at 0 (see readExtinct()'s own comment for why) -- so
         *   avDist()/avDistField() are always either both valid or
         *   both invalid, never just one.
         */
        [[nodiscard]] auto avDist() const -> const auto& { return avDist_; }

        /**
         * @brief Get the distribution of V-band extinction for field stars, if any
         * @return A const reference to the A_V distribution requested
         *   via extinct.AV_field -- see avDist()'s own comment for the
         *   identical validity rules this mirrors (with extinct.AV_field/
         *   extinct.AV's own roles swapped)
         */
        [[nodiscard]] auto avDistField() const -> const auto& { return avDistField_; }

        /**
         * @brief Get the distribution of the ratio of nebular to stellar V-band extinction
         * @return A const reference to the distribution requested via
         *   the optional extinct.neb_factor key: the factor by which
         *   the V-band extinction applied to nebular emission exceeds
         *   that applied to the stellar light it accompanies (A_V,neb
         *   = f A_V), reflecting the observation that nebular
         *   emission is often more heavily extinguished than the
         *   starlight. Always valid: a delta function at 1 (nebular
         *   and stellar extinction equal) if extinct.neb_factor was
         *   not given, including when no extinction is applied at
         *   all. Always finite and never extends below 0 -- see
         *   setAVNebFac().
         */
        [[nodiscard]] auto avNebFac() const -> const auto& { return avNebFac_; }

        /**
         * @brief Get the distribution output times are drawn from
         * @return A const reference to the distribution requested via
         *   output.output_times, when that names a PDF; invalid/empty
         *   if output times were instead given as an explicit array
         *   (see outTimes())
         */
        [[nodiscard]] auto outTimeDist() const -> const auto& { return outTimeDist_; }

        /**
         * @brief List every PDF this SimControls holds, by name
         * @return One (name, PDF) pair per PDF-valued setting, named by
         *   its own accessor -- imf, cmf, fehDist, sfr, sfrDist, clf,
         *   avDist, avDistField, avNebFac, covFac (nebControls().covFac_),
         *   outTimeDist -- including
         *   ones that are invalid/unused for this simulation (check
         *   PDF::valid() before using them)
         * @details
         * The single list of this class's PDF members, for code that
         * needs to handle all of them uniformly, e.g. writing them to
         * an output file (see OutputManagerH5). The pointers are
         * non-owning and valid for as long as this SimControls is,
         * until the corresponding setting is changed.
         */
        [[nodiscard]] auto allPDFs() const -> std::vector<std::pair<std::string, const pdfs::PDF*>>
        {
            return {
                {"imf", &imf_},
                {"cmf", &cmf_},
                {"fehDist", &fehDist_},
                {"sfr", &sfr_},
                {"sfrDist", &sfrDist_},
                {"clf", &clf_},
                {"avDist", &avDist_},
                {"avDistField", &avDistField_},
                {"avNebFac", &avNebFac_},
                {"covFac", &nebControls_.covFac_},
                {"outTimeDist", &outTimeDist_},
            };
        }

        /**
         * @brief Get the extinction curve, if any
         * @return A shared_ptr to the extinction curve requested via
         *   extinct.model, or nullptr if neither extinct.AV nor
         *   extinct.AV_field was given -- see tracks()'s own comment
         *   on why this is a shared_ptr
         */
        [[nodiscard]] auto extinct() const -> std::shared_ptr<const extinct::Extinct> { return extinct_; }

        /**
         * @brief Get the yield channels requested via the input deck's own [yields] stanza
         * @return A const reference to the descriptors parsed from
         *   yields.channel1, yields.channel2, etc. (see readYields()'s
         *   own comment), empty if no yields.channelN table was found
         */
        [[nodiscard]] auto yieldChannels() const -> const std::vector<yields::YieldChannelDescriptor>&
        {
            return yieldChannels_;
        }

        /**
         * @brief Get the Yields built from yieldChannels(), if any
         * @return A shared_ptr to the Yields built from yieldChannels()
         *   and yields.registry (see readYields()), or nullptr if
         *   yieldChannels() is empty -- see tracks()'s own comment on
         *   why this is a shared_ptr
         */
        [[nodiscard]] auto yields() const -> std::shared_ptr<const yields::Yields> { return yields_; }

        /**
         * @brief Whether yields should be reported decomposed by channel, or summed over all channels
         * @return The value of the optional yields.channel_decomposed
         *   key (see readYields()), true by default
         * @details
         * Meaningful only if yields() is non-null. True means each
         * yield channel's own contribution should be kept separate
         * (one row per channel); false means every channel's
         * contribution should be summed together into one combined
         * total per isotope -- mirroring Yields::yield()'s own
         * per-channel rows versus Yields::yieldSum()'s combined total.
         */
        [[nodiscard]] auto yieldsChannelDecomposed() const { return yieldsChannelDecomposed_; }

        /**
         * @brief Whether radioactive decay should be excluded from computed yields
         * @return The value of the optional yields.no_decay key (see
         *   readYields()), false by default
         * @details
         * Meaningful only if yields() is non-null. False (the default)
         * means Yields::yield()/yieldSum() report the amount of each
         * isotope actually present at the requested output time,
         * including whatever radioactive decay has occurred since it
         * was produced; true means they instead report the cumulative
         * amount of each isotope ever produced, regardless of whether
         * some of it has since decayed into something else.
         */
        [[nodiscard]] auto noDecay() const { return noDecay_; }

        /**
         * @brief Minimum isotope lifetime below which isotopes are treated as decaying instantly
         * @return The value of the optional yields.min_isotope_lifetime
         *   key (see readYields()), in yr; yields::
         *   defaultMinIsotopeLifetime (1e4 yr) by default
         * @details
         * Meaningful only if yields() is non-null. Every unstable
         * isotope with a shorter lifetime is dropped from yields()'s
         * isotope list and treated as decaying the instant it is
         * produced -- see Yields::rebuildYieldGrid()'s own comment.
         * This is accurate for yields at times long compared to this
         * lifetime, and makes decay much cheaper to compute. 0 skips
         * nothing.
         */
        [[nodiscard]] auto minIsotopeLifetime() const { return minIsotopeLifetime_; }

        /**
         * @brief Get the stellar mass limits over which supernovae occur
         * @return The mass limits, in Msun: consecutive pairs
         *   (lower, upper) of limits, each pair giving one mass
         *   interval in which stars end their lives as supernovae --
         *   more than one pair describes disjoint intervals. Empty if
         *   no explicit limits were set, in which case hasSN() defers
         *   to yields() instead -- see its own comment
         */
        [[nodiscard]] auto snMassLimits() const -> const std::vector<double>& { return snMassLimits_; }

        /**
         * @brief Set the stellar mass limits over which supernovae occur
         * @param limits New mass limits, in Msun, in the format
         *   described in snMassLimits()'s own comment
         * @throws std::invalid_argument if limits has an odd number of
         *   elements, if any element is not finite and strictly
         *   positive, or if its elements are not strictly increasing;
         *   snMassLimits_ is left unchanged in this case
         * @details
         * An empty limits is valid, and means hasSN() defers to
         * yields() -- see its own comment.
         */
        void setSNMassLimits(std::vector<double> limits);

        /**
         * @brief Check whether a star of a given mass ends its life as a supernova
         * @param mass Stellar mass (Msun)
         * @return Whether a star of this mass ends its life as a
         *   supernova -- see @details for how this is decided
         * @details
         * If snMassLimits() is non-empty, returns true if mass lies
         * within any of its (lower, upper) intervals, inclusive of both
         * ends, and false otherwise, regardless of yields(). If
         * snMassLimits() is empty and yields() is non-null, returns
         * yields()->hasYield(mass, yields::Channel::ccsn_), i.e.
         * whether mass lies within the mass range of any core-collapse
         * supernova yield channel loaded. If snMassLimits() is empty
         * and yields() is null, returns false.
         */
        [[nodiscard]] auto hasSN(double mass) const -> bool;

        /**
         * @brief Check whether a star of a given mass and [Fe/H] ends its life as a supernova
         * @param mass Stellar mass (Msun)
         * @param feH [Fe/H] of the star
         * @return Whether a star of this mass and [Fe/H] ends its life
         *   as a supernova -- see @details for how this is decided
         * @details
         * Identical to hasSN(mass), including in giving snMassLimits(),
         * if non-empty, precedence over yields() (in which case feH is
         * ignored), except that when it defers to yields() it returns
         * yields()->hasYield(mass, feH, yields::Channel::ccsn_) rather
         * than yields()->hasYield(mass, yields::Channel::ccsn_) -- so it
         * also catches gaps within the core-collapse supernova yield
         * channels' own mass ranges where their tabulated yields are
         * zero for every isotope, i.e. failed supernovae (see
         * YieldChannel::hasYield(mass, feH)'s own comment).
         */
        [[nodiscard]] auto hasSN(double mass, double feH) const -> bool;

        /**
         * @brief Get the Wolf-Rayet wind velocity model
         * @return The model selected by the optional feedback.wr_winds
         *   key (see readFeedback()), or set via setWRWindModel();
         *   feedback::WRwindModel::nugisLamers00_ by default
         * @details
         * Read live by Winds::vWindWR() on every call -- see its own
         * comment for what each model does -- so changing it takes
         * effect immediately, with no need to rebuild winds().
         */
        [[nodiscard]] auto wrWindModel() const -> feedback::WRwindModel { return wrWindModel_; }

        /**
         * @brief Set the Wolf-Rayet wind velocity model
         * @param model The new model -- see wrWindModel()'s own comment
         */
        void setWRWindModel(const feedback::WRwindModel model) { wrWindModel_ = model; }

        /**
         * @brief Get the O and B star wind velocity model
         * @return The model selected by the optional feedback.ob_winds
         *   key (see readFeedback()), or set via setOBWindModel();
         *   feedback::OBwindModel::vinkSander21_ by default
         * @details
         * Read live by Winds::vWindOB() on every call -- see its own
         * comment for what each model does -- so changing it takes
         * effect immediately, with no need to rebuild winds().
         */
        [[nodiscard]] auto obWindModel() const -> feedback::OBwindModel { return obWindModel_; }

        /**
         * @brief Set the O and B star wind velocity model
         * @param model The new model -- see obWindModel()'s own comment
         */
        void setOBWindModel(const feedback::OBwindModel model) { obWindModel_ = model; }

        /**
         * @brief Get the AGB star wind velocity model
         * @return The model selected by the optional feedback.agb_winds
         *   key (see readFeedback()), or set via setAGBWindModel();
         *   feedback::AGBwindModel::slug2_ by default
         * @details
         * Read live by Winds::vWindAGB() on every call -- see its own
         * comment for what each model does -- so changing it takes
         * effect immediately, with no need to rebuild winds().
         */
        [[nodiscard]] auto agbWindModel() const -> feedback::AGBwindModel { return agbWindModel_; }

        /**
         * @brief Set the AGB star wind velocity model
         * @param model The new model -- see agbWindModel()'s own comment
         */
        void setAGBWindModel(const feedback::AGBwindModel model) { agbWindModel_ = model; }

        /**
         * @brief Get the wind velocity model for all stars not covered
         *   by wrWindModel(), obWindModel(), or agbWindModel()
         * @return The model selected by the optional
         *   feedback.other_winds key (see readFeedback()), or set via
         *   setOtherWindModel(); feedback::OtherwindModel::vesc_ by
         *   default
         * @details
         * Read live by Winds::vWindOther() on every call -- see its own
         * comment for what each model does -- so changing it takes
         * effect immediately, with no need to rebuild winds().
         */
        [[nodiscard]] auto otherWindModel() const -> feedback::OtherwindModel { return otherWindModel_; }

        /**
         * @brief Set the wind velocity model for all other stars
         * @param model The new model -- see otherWindModel()'s own comment
         */
        void setOtherWindModel(const feedback::OtherwindModel model) { otherWindModel_ = model; }

        /**
         * @brief Get the stellar wind calculator
         * @return A shared_ptr to the Winds built by readFeedback(), or
         *   later installed via setWinds(); nullptr for a SimControls
         *   built without an input deck, until one is installed -- see
         *   tracks()'s own comment on why this is a shared_ptr
         */
        [[nodiscard]] auto winds() const -> std::shared_ptr<const feedback::Winds> { return winds_; }

        /**
         * @brief Get the nebular emission control parameters
         * @return A const reference to the control parameters
         *   populated from the input deck's own [nebular] stanza (see
         *   readNebular()), or their own defaults for any key that
         *   was not given -- except computeNeb_, which defaults to
         *   true only if a spectral synthesizer is available (see
         *   readNebular()'s own comment)
         */
        [[nodiscard]] auto nebControls() const -> const nebular::NebularControls& { return nebControls_; }

        /**
         * @brief Get the nebular emission grid, if any
         * @return A shared_ptr to the nebular emission grid built from
         *   nebControls() and the [nebular] stanza's own table/track
         *   settings (see readNebular()), or nullptr if
         *   nebControls().computeNeb_ is false -- see tracks()'s own
         *   comment on why this is a shared_ptr
         */
        [[nodiscard]] auto nebular() const -> std::shared_ptr<const nebular::Nebular> { return nebular_; }

        /**
         * @brief Check whether the bolometric luminosity was requested as an output
         * @return True if "Lbol" was included in phot.filters
         */
        [[nodiscard]] auto computeLbol() const { return computeLbol_; }

        /**
         * @brief Set whether the bolometric luminosity should be computed as an output
         * @param value New value for computeLbol()
         * @details
         * Lets a caller (e.g. from Python, where there is no
         * phot.filters input-deck entry to set "Lbol" through) request
         * or suppress Lbol output on an already-constructed SimControls.
         */
        void setComputeLbol(bool value) { computeLbol_ = value; }

        // Physics-setting setters: thin wrappers around
        // utils::initPDFFromString(), letting a caller (e.g. from
        // Python, building a SimControls without an input deck at all)
        // set each physics PDF directly from a string playing the same
        // role as the corresponding toml key's value would in the
        // constructor -- a numerical value becomes a delta function,
        // anything else is interpreted as a PDF file name. See
        // utils::initPDFFromString()'s own comment for the exact rules.

        /**
         * @brief Set the initial mass function
         * @param imf A numerical value (interpreted as a delta-function
         *   IMF at that mass) or the name of an IMF PDF file, resolved
         *   relative to SLUG_DIR/REPO_DIR under data/imfs -- the same
         *   way stars.IMF is resolved by the constructor
         * @throws std::runtime_error if imf is not numeric and does
         *   not name a file that can be found
         * @throws std::invalid_argument if the new IMF's maximum mass
         *   exceeds the current stellar tracks' maximum mass, mMax();
         *   this SimControls is then left unchanged
         * @details
         * Like the constructor, also prints a warning (from the I/O
         * rank only) if the new IMF extends below the tracks' minimum
         * mass -- see checkIMFWithinTracks()'s own comment.
         */
        void setIMF(const std::string& imf);

        /**
         * @brief Set the cluster mass function
         * @param cmf A numerical value (interpreted as a delta-function
         *   CMF at that mass) or the name of a CMF PDF file
         * @throws std::runtime_error if cmf is not numeric and does
         *   not name a file that can be found
         */
        void setCMF(const std::string& cmf) { cmf_ = utils::initPDFFromString(cmf); }

        /**
         * @brief Set the [Fe/H] distribution
         * @param feH A numerical value (interpreted as a fixed
         *   [Fe/H]) or the name of a [Fe/H] PDF file
         * @throws std::runtime_error if feH is not numeric and does
         *   not name a file that can be found, or if its own
         *   [min, max] range is broader than tracks_'s own
         *   [fehMin(), fehMax()], or tracks_'s own range is NaN (a
         *   default-constructed Tracks3D), or it extends beyond the
         *   [requestedFehMin(), requestedFehMax()] range of the
         *   installed specsyn() or yields(), if any; this SimControls
         *   is then left unchanged
         * @details
         * Rejects (rather than accepts and later failing to
         * interpolate) any new distribution whose [min, max] range is
         * not a subset of tracks_'s own [fehMin(), fehMax()] -- the
         * range it was actually constructed to cover (via readTracks()),
         * which tracks_ retains regardless of how fehDist_ has been
         * amended since. Checking against tracks_ itself, rather than
         * against fehDist_'s own current range, matters because
         * fehDist_ may already have been narrowed by an earlier call
         * to this method: were the check against fehDist_'s current
         * range instead, a second amendment could be rejected for
         * being broader than the first one even though both are within
         * what tracks_ actually covers (e.g. narrow to [-1, 0], then
         * try to narrow again to the unrelated but still in-range
         * [-2, -1]). tracks_ is only ever loaded once, at construction,
         * never re-loaded afterward, so widening fehDist_ past what
         * tracks_ actually covers would risk interpolating it outside
         * its own data. Narrowing, or otherwise staying within, that
         * range is always safe and always accepted.
         *
         * If the new fehDist_ is fixed (constFeH() becomes true),
         * also recomputes tracks2D() (the [Fe/H]-sliced cache) from
         * the current tracks_, mirroring the constructor's own
         * post-readTracks() step.
         */
        void setFeH(const std::string& feH);

        /**
         * @brief Set the distribution of V-band extinction for clustered stars
         * @param avDist A numerical value (interpreted as a delta-
         *   function A_V at that value) or the name of an A_V PDF file
         * @throws std::runtime_error if avDist is not numeric and does
         *   not name a file that can be found
         * @details
         * If this SimControls already has an extinction curve
         * (extinct() is not null), also calls its own
         * Extinct::rebuildCache() -- avDist() itself is never actually
         * read by Extinct (only avDistField() is, via
         * applyExtinctionCts()/applyExtinctionCtsLines()), so this
         * call is harmless rather than strictly necessary, but kept
         * for symmetry with setAVDistField()'s own identical behavior,
         * where it is actually needed.
         */
        void setAVDist(const std::string& avDist);

        /**
         * @brief Set the distribution of V-band extinction for field stars
         * @param avDistField A numerical value (interpreted as a
         *   delta-function A_V at that value) or the name of an A_V
         *   PDF file
         * @throws std::runtime_error if avDistField is not numeric and
         *   does not name a file that can be found
         * @details
         * If this SimControls already has an extinction curve
         * (extinct() is not null), also calls its own
         * Extinct::rebuildCache(), so that its cached
         * extinctionFacCts()/extinctionFacCtsLines() (used by
         * applyExtinctionCts()/applyExtinctionCtsLines()) stay in sync
         * with the new avDistField() -- see Extinct::rebuildCache()'s
         * own comment for why those aren't simply recomputed on every
         * access instead. If that call throws, avDistField() is left
         * exactly as it was beforehand (rather than the new,
         * rejected value): rebuildCache() reads avDistField() live,
         * so avDistField_ must already hold the new value for that
         * call to have any effect, but since rebuildCache() is itself
         * failure-atomic, its own cache stays at its previous, valid
         * state on failure either way -- leaving avDistField_ at the
         * new value in that case would make it describe a
         * distribution extinct()'s own cache doesn't actually reflect.
         */
        void setAVDistField(const std::string& avDistField);

        /**
         * @brief Set the distribution of the ratio of nebular to stellar V-band extinction
         * @param avNebFac A numerical value (interpreted as a delta-
         *   function factor at that value) or the name of a PDF file
         *   -- see avNebFac()'s own comment for what this factor is
         * @throws std::runtime_error if avNebFac is not numeric and
         *   does not name a file that can be found, or if the
         *   resulting distribution extends below 0 (a negative
         *   extinction factor is unphysical) or is not finite (e.g.
         *   "nan" or "inf"); avNebFac() is left unchanged in either
         *   case
         * @details
         * If this SimControls already has an extinction curve
         * (extinct() is not null), also calls its own
         * Extinct::rebuildCache(), since its cached nebular extinction
         * factors (used by applyExtinctionCts() with nebular = true,
         * and applyExtinctionCtsLines()) depend on avNebFac() -- with
         * avNebFac() restored to its previous value if that call
         * throws, exactly as setAVDistField() does for avDistField().
         */
        void setAVNebFac(const std::string& avNebFac);

        /**
         * @brief Set the cluster lifetime function
         * @param clf A numerical value (interpreted as a delta-function
         *   CLF at that lifetime) or the name of a CLF PDF file
         * @throws std::runtime_error if clf is not numeric and does
         *   not name a file that can be found
         */
        void setCLF(const std::string& clf) { clf_ = utils::initPDFFromString(clf); }

        /**
         * @brief Set the star formation rate
         * @param sfr A numerical value (interpreted as a constant star
         *   formation rate, in Msun/yr) or the name of an SFR PDF file
         * @throws std::runtime_error if sfr is neither numeric nor
         *   names a file that can be parsed as a PDF descriptor
         * @details
         * Mirrors the special handling the constructor itself applies
         * to galaxy.sfr, unlike every setter above: a numerical value
         * is not interpreted as a delta function, but as the
         * normalization of a non-normalized PDF that is constant in
         * time (see the .cpp file for the exact construction). A file
         * name, unlike every setter above, is not resolved via
         * utils::getFilePath -- it is passed to
         * pdfs::parsePDFDescriptor() as-is, exactly mirroring the
         * constructor's own galaxy.sfr handling. Also clears sfrDist_
         * back to invalid -- see setSFRDist()'s own comment for why.
         */
        void setSFR(const std::string& sfr);

        /**
         * @brief Set the distribution from which a single, constant star formation rate is drawn
         * @param sfrDist A numerical value (interpreted as a delta
         *   function at that rate -- equivalent to just using setSFR()
         *   directly, but supported for consistency with every other
         *   PDF-valued setter) or the name of an SFR-distribution PDF
         *   file
         * @throws std::runtime_error if sfrDist is not numeric and
         *   does not name a file that can be found
         * @details
         * Unlike setSFR(), this is a plain PDF-valued setter (a
         * numerical value becomes a delta function, exactly as
         * setCLF()/setCMF()/etc. already work) -- see sfrDist()'s own
         * comment for why sfrDist_ is a genuine distribution, not
         * itself a rate as a function of time the way sfr_ is. Also
         * clears sfr_ back to invalid: only one of sfr_/sfrDist_ is
         * ever meant to be valid at a time (mirroring the exclusive-or
         * rule the constructor enforces between galaxy.sfr/
         * galaxy.sfr_dist when parsing a real input deck), so setting
         * one via its own setter invalidates the other, regardless of
         * which was set first.
         */
        void setSFRDist(const std::string& sfrDist)
        {
            sfrDist_ = utils::initPDFFromString(sfrDist);
            sfr_ = pdfs::PDF();
        }

        /**
         * @brief Build a PDF representing a fixed star formation rate, constant in time
         * @param sfr The (constant) star formation rate, in Msun/yr
         * @return A PDF over time (in yr) whose integral over any
         *   [a, b] gives sfr * (b - a) -- see the .cpp file's own
         *   comment for the exact construction
         * @details
         * Exposed as a public static method (rather than a private
         * implementation detail of the constructor's own galaxy.sfr
         * handling and setSFR(), which both use it internally) so that
         * Galaxy::Galaxy() can build the
         * same kind of PDF itself, from a rate it draws from
         * sfrDist() rather than one read directly from galaxy.sfr --
         * see its own comment.
         */
        [[nodiscard]] static auto buildConstantSFR(double sfr) -> pdfs::PDF;

        /**
         * @brief Set the fraction of stellar mass formed in stochastically-treated clusters
         * @param fCluster New fraction; see fCluster()'s own comment
         * @details
         * Unlike setCLF()/setSFR(), fCluster_ is a plain double (not a
         * pdfs::PDF), so this is a direct assignment, mirroring
         * setZ()'s/setIntRelTol()'s own simple setters rather than
         * setCLF()'s/setSFR()'s string-parsing ones.
         */
        void setFCluster(double fCluster) { fCluster_ = fCluster; }

        /**
         * @brief Set the nebular emission control parameters
         * @param nebControls New control parameters; see nebControls()'s
         *   own comment. Taken by value and moved from, since
         *   NebularControls holds a (move-only) pdfs::PDF.
         * @throws std::runtime_error if nebControls.covFac_'s support
         *   does not lie within [0, 1] (the same check setCovFac() and
         *   the nebular.cov_fac key apply); nebControls() is left
         *   unchanged in that case
         * @details
         * Like setFCluster(), a plain direct assignment for
         * logU_/covFac_/lineWidth_ -- all three are read live, so
         * updating them here takes effect the next time
         * Nebular::getCluster()/getGalaxy() runs (for covFac_, the
         * next time a Cluster is constructed, since each cluster draws
         * its own covering factor at birth), with no need to
         * rebuild anything. computeNeb_ is deliberately excluded from
         * that assignment and left at whatever this SimControls was
         * actually constructed with: unlike the other three fields,
         * computeNeb_ only ever takes effect once, at construction (it
         * decides whether readNebular() builds nebular_ at all --
         * see nebular()'s own comment), so nebular()'s own null-ness
         * cannot be changed after the fact by assigning here. Setting
         * it here without also rebuilding/discarding nebular_ would
         * silently desynchronize nebControls().computeNeb_ from
         * nebular() itself (e.g. reporting computeNeb_ == false while
         * nebular() stays non-null and Cluster/Galaxy keep computing
         * nebular products from it, since they gate on nebular() being
         * non-null, not on this flag).
         */
        void setNebControls(nebular::NebularControls nebControls);

        /**
         * @brief Set the distribution of the nebular covering factor
         * @param covFac Either a number (interpreted as a delta
         *   function at that value) or the name of a PDF file
         * @throws std::runtime_error if covFac is not numeric and does
         *   not name a file that can be parsed as a PDF descriptor, or
         *   if the resulting PDF's support does not lie within [0, 1];
         *   nebControls().covFac_ is left unchanged in either case
         * @details
         * Like the nebular.cov_fac input-deck key. Takes effect for
         * every Cluster constructed afterward (each one draws its own
         * covering factor at birth -- see core::Cluster::covFac()),
         * and immediately for Nebular::getGalaxy(), which reads
         * nebControls().covFac_'s expectation value live.
         */
        void setCovFac(const std::string& covFac);

        // Object-replacement setters: unlike the string-driven setters
        // above, these accept an already-built object -- e.g. from
        // Python, where Specsyn, FilterCollection, Tracks3D, Extinct,
        // and Nebular are all directly constructible -- and install it
        // in place of whatever this SimControls already holds. Of
        // these, Specsyn/Extinct/Nebular each store a live reference
        // to whichever SimControls they were built against (see each
        // class's own controls_/simControls_ comment), so their own
        // setters additionally validate that the object being
        // installed was actually built against *this, throwing
        // std::invalid_argument otherwise -- FilterCollection/
        // Tracks3D hold no such reference, so setFilters()/
        // setTracks() have nothing to validate.

        /**
         * @brief Set the spectral synthesizer
         * @param specsyn The spectral synthesizer to use; ownership is
         *   transferred to this SimControls. May be null, to remove
         *   the current one.
         * @throws std::invalid_argument if specsyn is not null and was
         *   constructed against a different SimControls than *this
         *   (see Specsyn::controls()'s own comment) -- a live
         *   reference bound elsewhere can't be re-bound after the
         *   fact, so installing it here would leave it reading that
         *   other SimControls's own tolerances/redshift live, not
         *   this one's -- or was constructed for a narrower [Fe/H]
         *   range than the current one (see checkSpecsynReplacement());
         *   this SimControls is then left unchanged
         * @details
         * Lets a caller replace this SimControls's spectral synthesizer
         * with its own, without needing an input deck. If this
         * SimControls already has an extinction curve (extinct() is
         * not null), also calls its own Extinct::rebuildCache() --
         * extinct_ reads controls_.specsyn()->wl() live every time it
         * rebuilds (see Extinct::rebuildCache()'s own comment on why
         * that isn't simply re-read on every access instead), so
         * without this, its cached wl()/extinct()/extinctionFacCts()/
         * extinctionFacCtsLines() would keep describing the previous
         * spectral synthesizer's own wavelength grid rather than this
         * new one's -- mirrors setAVDistField()'s own identical
         * amendment exactly.
         */
        void setSpecsyn(std::unique_ptr<specsyn::Specsyn> specsyn)
        {
            if (specsyn) { checkSpecsynReplacement(*specsyn); }

            if (!extinct_)
            {
                specsyn_ = std::move(specsyn);
                return;
            }

            auto oldSpecsyn = std::move(specsyn_);
            specsyn_ = std::move(specsyn);
            try
            {
                extinct_->rebuildCache();
            }
            catch (...)
            {
                specsyn_ = std::move(oldSpecsyn);
                throw;
            }
        }

        /**
         * @brief Set the photometric filter collection
         * @param filters The filter collection to use; ownership is
         *   transferred to this SimControls
         * @details
         * Lets a caller replace this SimControls's filter collection
         * with its own, without needing an input deck.
         */
        void setFilters(std::unique_ptr<phot::FilterCollection> filters) { filters_ = std::move(filters); }

        /**
         * @brief Set the stellar tracks
         * @param tracks The stellar tracks to use; ownership is
         *   transferred to this SimControls. Must not be null --
         *   unlike specsyn_/extinct_/nebular_/filters_/yields_,
         *   tracks_ is never null once this SimControls is fully
         *   constructed, and no code path anywhere in this codebase
         *   checks for a "no tracks" state, so this method preserves
         *   that invariant rather than accepting null to mean "remove."
         * @throws std::invalid_argument if tracks is null, or if its
         *   own [fehMin(), fehMax()] (the [Fe/H] range it was loaded
         *   over) does not cover fehDist()'s own [min, max], or is NaN
         *   (a default-constructed Tracks3D), or if its maximum mass,
         *   mMax(), is below the current IMF's maximum mass
         * @details
         * Lets a caller replace this SimControls's stellar tracks with
         * its own, without needing an input deck. Rejecting tracks that
         * do not cover fehDist() is the counterpart of setFeH()'s own
         * check: every [Fe/H] the simulation can ask the tracks about
         * is drawn from, or integrated over, fehDist(). On rejection,
         * this SimControls is left unchanged. If constFeH() is
         * true, also recomputes tracks2D() (the [Fe/H]-sliced cache)
         * from the new tracks, mirroring setFeH()'s own amendment (see
         * its comment) so the cache never goes stale relative to
         * whichever of tracks_/fehDist_ changed most recently.
         */
        void setTracks(std::unique_ptr<tracks::Tracks3D> tracks);

        /**
         * @brief Check that stellar tracks cover the current [Fe/H] distribution
         * @param tracks The stellar tracks to check
         * @throws std::invalid_argument if tracks' own [fehMin(),
         *   fehMax()] does not cover fehDist()'s own [min, max], or is
         *   NaN (a default-constructed Tracks3D)
         * @details
         * The check setTracks() applies before installing new tracks.
         * Public so that a caller can validate tracks it does not want
         * to give up ownership of on failure -- e.g. the Python
         * bindings, which would otherwise transfer a Tracks3D's
         * ownership into setTracks()'s own argument before the check
         * runs.
         */
        void checkTracksCoverFeH(const tracks::Tracks3D& tracks) const;

        /**
         * @brief Check that stellar tracks extend up to the current IMF's maximum mass
         * @param tracks The stellar tracks to check
         * @throws std::invalid_argument if the current IMF's maximum
         *   mass exceeds tracks.mMax()
         * @details
         * The IMF half of the check setTracks() applies before
         * installing new tracks, public for the same reason as
         * checkTracksCoverFeH(). Does nothing if no IMF has been set
         * yet, or if tracks is default-constructed (NaN [Fe/H] range,
         * no mass range at all), which checkTracksCoverFeH() rejects. Unlike setTracks() itself, prints no warning about the
         * IMF's minimum mass -- see checkIMFWithinTracks().
         */
        void checkTracksCoverIMF(const tracks::Tracks3D& tracks) const;

        /**
         * @brief Set the extinction curve
         * @param extinct The extinction curve to use; ownership is
         *   transferred to this SimControls. May be null, to remove
         *   the current one.
         * @throws std::invalid_argument if extinct is not null and was
         *   constructed against a different SimControls than *this
         *   (see Extinct::controls()'s own comment)
         * @details
         * Lets a caller replace this SimControls's extinction curve
         * with its own, without needing an input deck -- including
         * installing one for the first time on a SimControls whose
         * extinct() was previously null (neither extinct.AV nor
         * extinct.AV_field was given), or passing nullptr to remove
         * one already present.
         *
         * Like Specsyn (see setSpecsyn()'s own comment), an Extinct
         * stores a live reference to whichever SimControls it was
         * built against, for the rest of its lifetime, and this method
         * cannot re-bind it -- extinct must therefore already have
         * been constructed with its own controls argument equal to
         * *this (e.g. from Python, extinct::Extinct(name,
         * controls=this_same_sim_controls)), which this method
         * verifies (via Extinct::controls()) rather than letting its
         * cached quantities silently end up describing the wavelength
         * grid/nebular emission grid/A_V distribution of whatever
         * other SimControls it actually was built against.
         */
        void setExtinct(std::unique_ptr<extinct::Extinct> extinct)
        {
            if (extinct && &extinct->controls() != this)
            {
                throw std::invalid_argument(
                    "SimControls::setExtinct: extinct was constructed "
                    "against a different SimControls than this one -- "
                    "construct it with this same SimControls instead");
            }
            extinct_ = std::move(extinct);
        }

        /**
         * @brief Set the nebular emission grid
         * @param nebular The nebular emission grid to use; ownership
         *   is transferred to this SimControls. May be null, to
         *   remove the current one.
         * @throws std::invalid_argument if nebular is not null and was
         *   constructed against a different SimControls than *this
         *   (see Nebular::simControls()'s own comment)
         * @details
         * Lets a caller replace this SimControls's nebular emission
         * grid with its own, without needing an input deck --
         * including installing one for the first time on a
         * SimControls whose nebular() was previously null, or passing
         * nullptr to remove one already present. Does not touch
         * nebControls().computeNeb_ either way -- see
         * setNebControls()'s own comment on why that flag and
         * nebular()'s own null-ness can therefore end up disagreeing
         * if set independently.
         *
         * Like Specsyn/Extinct (see setSpecsyn()'s/setExtinct()'s own
         * comments), a Nebular stores a live reference to whichever
         * SimControls it was built against, for the rest of its
         * lifetime, and this method cannot re-bind it -- nebular must
         * therefore already have been constructed with its own
         * simControls argument equal to *this, which this method
         * verifies (via Nebular::simControls()) rather than letting
         * its cached quantities silently end up describing the
         * settings of whatever other SimControls it actually was
         * built against.
         */
        void setNebular(std::unique_ptr<nebular::Nebular> nebular)
        {
            if (nebular && &nebular->simControls() != this)
            {
                throw std::invalid_argument(
                    "SimControls::setNebular: nebular was constructed "
                    "against a different SimControls than this one -- "
                    "construct it with this same SimControls instead");
            }
            nebular_ = std::move(nebular);
        }

        /**
         * @brief Set the Yields built from yieldChannels()
         * @param yields The Yields to use; ownership is transferred to
         *   this SimControls. May be null, to remove the current one.
         * @throws std::invalid_argument if yields is not null and was
         *   constructed against a different SimControls than *this
         *   (see Yields::controls()'s own comment), or covers a
         *   narrower [Fe/H] range than the current one (see
         *   checkYieldsReplacement()); this SimControls is then left
         *   unchanged
         * @details
         * Lets a caller replace this SimControls's own Yields with its
         * own, without needing an input deck -- including installing
         * one for the first time on a SimControls whose yields() was
         * previously null, or passing nullptr to remove one already
         * present. Does not touch yieldChannels_ either way -- see
         * yieldChannels()'s own comment; yields() and yieldChannels()
         * can therefore end up disagreeing if set independently.
         *
         * Like Specsyn/Extinct/Nebular (see setSpecsyn()'s/
         * setExtinct()'s/setNebular()'s own comments), a Yields stores
         * a live reference to whichever SimControls it was built
         * against, for the rest of its lifetime, and this method
         * cannot re-bind it -- yields must therefore already have been
         * constructed with its own controls argument equal to *this,
         * which this method verifies (via Yields::controls()) rather
         * than letting its yieldChannels()/fehDist() be silently read
         * from whatever other SimControls it actually was built
         * against.
         */
        void setYields(std::unique_ptr<yields::Yields> yields)
        {
            if (yields) { checkYieldsReplacement(*yields); }
            yields_ = std::move(yields);
        }

        /**
         * @brief Set the stellar wind calculator
         * @param winds The Winds to use, or nullptr to remove the
         *   current one; ownership is transferred to this SimControls
         * @throws std::invalid_argument if winds is not null and was
         *   constructed against a different SimControls than *this --
         *   see checkWindsReplacement(); winds() is left unchanged in
         *   this case
         * @details
         * Lets a caller replace this SimControls's wind calculator with
         * its own, without needing an input deck. Like a Yields (see
         * setYields()'s own comment), a Winds stores a live reference
         * to whichever SimControls it was built against -- it reads
         * wrWindModel() from it on every call -- and this method cannot
         * re-bind it, so winds must already have been constructed with
         * its own controls argument equal to *this.
         */
        void setWinds(std::unique_ptr<feedback::Winds> winds)
        {
            if (winds) { checkWindsReplacement(*winds); }
            winds_ = std::move(winds);
        }

        /**
         * @brief Check that a spectral synthesizer may replace the current one
         * @param specsyn The candidate spectral synthesizer
         * @throws std::invalid_argument if specsyn was constructed
         *   against a different SimControls than *this (see
         *   setSpecsyn()'s own comment), or if its own
         *   [requestedFehMin(), requestedFehMax()] does not contain
         *   the current specsyn()'s own -- or, if there is no current
         *   one, fehDist()'s own [min, max] (no [Fe/H] check at all if
         *   fehDist() is not valid, e.g. a SimControls built without
         *   an input deck, since there is then no [Fe/H] to cover)
         * @details
         * The checks setSpecsyn() applies before installing specsyn.
         * The [Fe/H] check stops a synthesizer built for a narrower
         * range (e.g. while fehDist() was temporarily narrowed, or
         * from Python with its own explicit feh_min/feh_max) from
         * replacing one that covers every [Fe/H] the simulation can
         * ask about. Public so that a caller can validate a
         * synthesizer it does not want to give up ownership of on
         * failure -- e.g. the Python bindings, which would otherwise
         * transfer ownership into setSpecsyn()'s own argument before
         * the check runs.
         */
        void checkSpecsynReplacement(const specsyn::Specsyn& specsyn) const
        {
            if (&specsyn.controls() != this)
            {
                throw std::invalid_argument(
                    "SimControls::setSpecsyn: specsyn was constructed "
                    "against a different SimControls than this one -- "
                    "construct it with this same SimControls instead");
            }
            if (specsyn_)
            {
                checkFehRangeContains("SimControls::setSpecsyn", "spectral synthesizer",
                    specsyn.requestedFehMin(), specsyn.requestedFehMax(),
                    specsyn_->requestedFehMin(), specsyn_->requestedFehMax(),
                    "the current spectral synthesizer's own");
            }
            else if (fehDist_.valid())
            {
                checkFehRangeContains("SimControls::setSpecsyn", "spectral synthesizer",
                    specsyn.requestedFehMin(), specsyn.requestedFehMax(),
                    fehDist_.getMin(), fehDist_.getMax(), "the current [Fe/H] distribution");
            }
        }

        /**
         * @brief Check that a Yields may replace the current one
         * @param yields The candidate Yields
         * @throws std::invalid_argument if yields was constructed
         *   against a different SimControls than *this (see
         *   setYields()'s own comment), or if its own
         *   [requestedFehMin(), requestedFehMax()] does not contain
         *   the current yields()'s own -- or, if there is no current
         *   one and fehDist() is valid, fehDist()'s own [min, max]
         * @details
         * The checks setYields() applies before installing yields --
         * see checkSpecsynReplacement()'s own comment, which applies
         * here identically.
         */
        void checkYieldsReplacement(const yields::Yields& yields) const
        {
            if (&yields.controls() != this)
            {
                throw std::invalid_argument(
                    "SimControls::setYields: yields was constructed "
                    "against a different SimControls than this one -- "
                    "construct it with this same SimControls instead");
            }
            if (yields_)
            {
                checkFehRangeContains("SimControls::setYields", "Yields",
                    yields.requestedFehMin(), yields.requestedFehMax(),
                    yields_->requestedFehMin(), yields_->requestedFehMax(),
                    "the current Yields' own");
            }
            else if (fehDist_.valid())
            {
                checkFehRangeContains("SimControls::setYields", "Yields",
                    yields.requestedFehMin(), yields.requestedFehMax(),
                    fehDist_.getMin(), fehDist_.getMax(), "the current [Fe/H] distribution");
            }
        }

        /**
         * @brief Check that a Winds may replace the current one
         * @param winds The candidate Winds
         * @throws std::invalid_argument if winds was constructed
         *   against a different SimControls than *this (see
         *   setWinds()'s own comment)
         * @details
         * The check setWinds() applies before installing winds. Public
         * for the same reason as checkSpecsynReplacement() -- see its
         * own comment. Unlike it and checkYieldsReplacement(), there is
         * no [Fe/H] range to check: a Winds has no [Fe/H]-dependent
         * data of its own.
         */
        void checkWindsReplacement(const feedback::Winds& winds) const
        {
            if (&winds.controls() != this)
            {
                throw std::invalid_argument(
                    "SimControls::setWinds: winds was constructed "
                    "against a different SimControls than this one -- "
                    "construct it with this same SimControls instead");
            }
        }

        /**
         * @brief Set the minimum mass for fully stochastic treatment
         * @param minStochMass New minimum mass for fully stochastic
         *   treatment
         * @details
         * Also recomputes fracStochMass() via updateFracStochMass(),
         * exactly as the constructor does when stars.min_stoch_mass is
         * given.
         */
        void setMinStochMass(double minStochMass)
        {
            minStochMass_ = minStochMass;
            updateFracStochMass();
        }

    private:

        /**
         * @brief Throw unless a replacement object's requested [Fe/H] range contains a reference range
         * @param who Name of the calling method, for the error message
         * @param what Description of the object, for the error message
         * @param newMin The replacement's own requested minimum [Fe/H]
         * @param newMax The replacement's own requested maximum [Fe/H]
         * @param refMin Minimum [Fe/H] the replacement must cover
         * @param refMax Maximum [Fe/H] the replacement must cover
         * @param refWhat Description of the reference range, for the error message
         * @details
         * Used by checkSpecsynReplacement()/checkYieldsReplacement();
         * defined here, not in SimControls.cpp, since both are called
         * from the inline setSpecsyn()/setYields(), which targets not
         * linking SimControls.cpp still use.
         */
        static void checkFehRangeContains(const std::string& who, const std::string& what,
            const double newMin, const double newMax,
            const double refMin, const double refMax, const std::string& refWhat)
        {
            if (!(newMin <= refMin && refMax <= newMax)) // NOLINT(readability-simplify-boolean-expr) -- the De Morgan form would accept a NaN range, since every comparison with NaN is false
            {
                throw std::invalid_argument(
                    who + ": the new " + what + " was constructed for [Fe/H] in [" +
                    std::to_string(newMin) + ", " + std::to_string(newMax) + "], which "
                    "does not contain " + refWhat + ", [" + std::to_string(refMin) + ", " +
                    std::to_string(refMax) + "]. Construct it for a range covering that.");
            }
        }

        /**
         * @brief Check an IMF's mass range against stellar tracks' mass range
         * @param who Name of the calling method, for the error message
         * @param imf The IMF to check
         * @param tracks The stellar tracks to check it against
         * @throws std::invalid_argument if imf.getMax() > tracks.mMax()
         * @details
         * Stars above the tracks' maximum mass have no track data at
         * all, so rather than treat them case by case wherever the
         * code needs a lifetime or spectrum, such an IMF is rejected
         * outright. Stars below the tracks' minimum mass are instead
         * only warned about (from the I/O rank only, since every MPI
         * rank builds the same tracks and IMF and would otherwise
         * repeat it): they are long-lived and faint, and are treated
         * as having zero luminosity when spectra are computed (see
         * Cluster::computeSpec).
         */
        static void checkIMFWithinTracks(const std::string& who, const pdfs::PDF& imf,
            const tracks::Tracks3D& tracks);

        /**
         * @brief Recompute fracStochMass_ from imf_ and minStochMass_
         * @details
         * Sets fracStochMass_ to the fraction of the total mass of a
         * population drawn from imf_ that lies in stars of mass >=
         * minStochMass_: massStoch / massTot, where massTot is
         * imf_'s own mean mass over its whole range, and massStoch is
         * its mean mass over [minStochMass_, imf_.getMax()] times the
         * fraction (by number) of stars in that range. (imf_ is
         * normalized by number, so imf_.integral() alone gives a
         * fraction by number, not by mass.) 1 if minStochMass_ <=
         * imf_.getMin() and 0 if minStochMass_ >= imf_.getMax(), the
         * latter handled explicitly since PDF::expectationValue() over
         * an empty range is 0/0.
         */
        void updateFracStochMass()
        {
            const double mMin = imf_.getMin();
            const double mMax = imf_.getMax();
            if (minStochMass_ <= mMin) { fracStochMass_ = 1.0; return; }
            if (minStochMass_ >= mMax) { fracStochMass_ = 0.0; return; }
            const double massTot = imf_.expectationValue(mMin, mMax);
            const double massStoch = imf_.expectationValue(minStochMass_, mMax) *
                imf_.integral(minStochMass_, mMax);
            fracStochMass_ = massStoch / massTot;
        }

        /**
         * @brief Parse every control-flow setting from the input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * sim_type, verbosity, output mode/model name/directory,
         * n_trial, output timing (via setOutputTimes), the output
         * content flags (via readOutput()), the optional rng_seed, and
         * the integrator tolerances -- everything the original,
         * pre-merge SimControls class itself used to parse. Split out
         * of the constructor purely to keep its own cognitive
         * complexity down; see initPhysics() for the other half.
         */
        void initControlFlow(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Parse every physics setting from the input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * IMF, CMF, [Fe/H], the spectral synthesizer and photometric
         * filters (via readSpectra/readFilters), the galaxy-only CLF/
         * SFR, the stellar tracks (via readTracks) and their [Fe/H]-
         * sliced cache, and the minimum stochastic mass -- everything
         * the original, pre-merge SimPhysics class itself used to
         * parse. Must run after initControlFlow(), since the
         * galaxy-only CLF/SFR block depends on simType_. Split out of
         * the constructor purely to keep its own cognitive complexity
         * down; see initControlFlow() for the other half.
         */
        void initPhysics(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Compute output times
         * @param inputDeck A toml table holding the input deck
         */
        void setOutputTimes(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Parse the output content flags from the input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * Reads the ten optional output.write_cluster/
         * write_cluster_spec/write_cluster_phot/write_cluster_yields/
         * write_cluster_feedback/write_galaxy/write_galaxy_spec/
         * write_galaxy_phot/write_galaxy_yields/write_galaxy_feedback
         * keys (each defaulting to true) into
         * writeCluster_/writeClusterSpec_/writeClusterPhot_/
         * writeClusterYields_/writeClusterFeedback_/writeGalaxy_/
         * writeGalaxySpec_/writeGalaxyPhot_/writeGalaxyYields_/
         * writeGalaxyFeedback_. Formerly done
         * by OutputManager's own constructor directly from the input
         * deck; moved here so that a SimControls built without an
         * input deck at all (e.g. from Python) still carries these
         * settings, and an OutputManagerH5/OutputManagerAscii built
         * from it sees the same write_* values a real deck would have
         * produced, not just the all-true defaults -- see
         * OutputManager's own constructor, which now reads these via
         * writeCluster()/etc. instead of parsing them itself.
         */
        void readOutput(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load a set of tracks specified by input deck
         * @param inputDeck Name of input deck
         * @returns A Tracks3D object with the correct tracks loaded
         */
        void readTracks(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load the spectral synthesizer specified by input deck
         * @param inputDeck Name of input deck
         * @details
         * Reads spectra.model (and, if present, spectra.registry) and
         * sets specsyn_ accordingly; see the .cpp file for the exact
         * rules. Builds the output wavelength grid from spectra.wl_min/
         * wl_max/nwl, then, if spectra.min_filter_points is nonzero,
         * refines it across every filter in filters_ (see
         * filterRestFrameRanges() and specsyn::refineWlGrid()), so
         * readFilters() must already have run. spectra.model is optional, so specsyn_ is left null
         * if it is absent. The spectral synthesizer this builds stores
         * a live reference back to *this (for its own integrator
         * tolerances), so this must only ever be called from this
         * SimControls's own constructor, on an object that will not be
         * moved or destroyed before the synthesizer is.
         */
        void readSpectra(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load the photometric filter collection specified by input deck
         * @param inputDeck Name of input deck
         * @details
         * Reads phot.system, phot.filters, phot.registry, and
         * phot.vega, and sets filters_/computeLbol_ accordingly; see
         * the .cpp file for the exact rules. phot.filters is optional,
         * so filters_ is left null if it (or the non-"Lbol" remainder
         * of it) is empty.
         */
        void readFilters(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Get the rest-frame passband of every filter that has a finite upper end
         * @return One {minimum, maximum} wavelength pair, in Angstrom,
         *   per filter in filters_ (in filters_'s own order) whose
         *   Filter::wlSupport() has a finite maximum, each divided by
         *   (1 + z()) to convert it from the observed frame filters
         *   are applied in (see Specsyn::wlObs()) to the rest frame
         *   the wavelength grid is built in; empty if filters_ is null
         * @details
         * Used by readSpectra() to choose which parts of the output
         * wavelength grid spectra.min_filter_points refines. A filter
         * with no finite upper end (an ideal filter given "inf" as its
         * upper wavelength) is skipped entirely, since
         * a minimum number of points across an unbounded range is
         * meaningless; a minimum of 0 (e.g. a Q(*) filter, whose
         * passband starts at zero wavelength) is kept, and is clipped
         * to the grid's own extent by refineWlGrid() itself.
         */
        [[nodiscard]] auto filterRestFrameRanges() const -> std::vector<std::pair<double, double>>;

        /**
         * @brief Build the output wavelength grid every spectral synthesizer is constructed on
         * @param inputDeck The input deck
         * @return A grid of spectra.nwl points logarithmically spaced
         *   from spectra.wl_min to spectra.wl_max (each falling back
         *   to specsyn::defaultNWl/defaultWlMin/defaultWlMax if not
         *   given), refined across every filter's passband unless
         *   spectra.min_filter_points (default
         *   specsyn::defaultMinFilterPoints) is 0
         * @throws std::runtime_error if wl_min/wl_max are given
         *   without each other or without nwl, if nwl < 2, or if
         *   spectra.min_filter_points is 1
         * @details
         * Also sets minFilterPoints_. Called only by readSpectra(),
         * after z_ is set and after readFilters() has set filters_,
         * since the refinement (see filterRestFrameRanges() and
         * specsyn::refineWlGrid()) needs both. Factored out of
         * readSpectra() purely to keep its cognitive complexity down.
         */
        [[nodiscard]] auto buildOutputWlGrid(const utils::TrackedDeck& inputDeck) -> std::vector<double>;

        /**
         * @brief Load the extinction curve specified by input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * Reads extinct.AV, extinct.AV_field, extinct.neb_factor,
         * extinct.model, and extinct.registry, and sets avDist_/
         * avDistField_/avNebFac_/extinct_ accordingly; see the .cpp
         * file for the exact rules. avNebFac_ is a delta function at 1
         * unless extinct.neb_factor is given (see avNebFac()), and
         * keeps that default even when no extinction is applied at
         * all. Both
         * extinct.AV and extinct.AV_field are optional, and
         * avDist_/avDistField_/extinct_ are all left at their default/
         * null state if neither is given. If either is given,
         * extinct.model becomes mandatory, and whichever of the two
         * was not given is set to a valid delta function PDF at 0
         * (rather than left invalid) -- so avDist_/avDistField_ are
         * always either both valid or both invalid, and callers never
         * need to check one without the other. Requires a spectral
         * synthesizer to already be set (see readSpectra()), since the
         * extinction curve is interpolated onto its own wavelength
         * grid, and the nebular emission grid to already be set (see
         * readNebular(), called before this method for exactly that
         * reason), since the extinction curve is also interpolated
         * onto its own line wavelengths, if any (see Extinct's own
         * extinctLines_ member).
         */
        void readExtinct(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load the nucleosynthetic yield channels specified by input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * Looks for yields.channel1, yields.channel2, etc., stopping at
         * the first N for which yields.channelN is absent -- so
         * yieldChannels_ ends up empty if even yields.channel1 is
         * missing. Each yields.channelN table must have its own
         * yields.channelN.channel (one of the strings in channelStr;
         * an unrecognized one throws) and yields.channelN.model (not
         * itself validated here -- see YieldChannel::YieldChannel()'s
         * own comment for where that happens), and may have its own
         * yields.channelN.m_min/m_max, each independently optional.
         * One yields::YieldChannelDescriptor is built per table found,
         * in order, into yieldChannels_.
         *
         * If yieldChannels_ ends up non-empty, also reads the optional
         * yields.registry (falling back to yields::defaultRegistry),
         * and constructs yields_ from *this and that registry name --
         * left null if yieldChannels_ is empty, since there is nothing
         * for a Yields to chain together in that case.
         *
         * Once yields_ is built, also reads the optional yields.isotopes
         * -- an array of strings, each one an element symbol (matched
         * case-insensitively against elem::Symbols) immediately followed
         * by a mass number, e.g. "H1", "Na22", or "fe56" (but not "a2",
         * since "a" is not a valid symbol, nor bare "Na", since it has
         * no mass number); an entry failing to parse this way throws.
         * Each parses to a reference into the single, global
         * elem::isotopeTable(), and the resulting elem::IsotopeList is
         * passed to yields_->rebuildYieldGrid(), narrowing yields_'s
         * own isotopes() to those requested plus every isotope on a
         * decay chain between one of them and whatever the loaded
         * channels tabulate -- e.g. requesting Fe56 also gives Ni56 and
         * Co56, which decay into it, though requesting H1 or He4 does
         * not pull in every proton or alpha emitter (see
         * Yields::rebuildYieldGrid()'s own comment for the exact rules) -- left alone (every
         * tabulated isotope kept) if yields.isotopes is absent.
         *
         * Also reads the optional yields.channel_decomposed (default
         * true) into yieldsChannelDecomposed_, the optional
         * yields.no_decay (default false) into noDecay_, and the
         * optional yields.min_isotope_lifetime (default 1e4 yr; must be
         * non-negative) into minIsotopeLifetime_, regardless of
         * whether yieldChannels_ ends up empty -- see each one's own
         * observer's comment for what it controls.
         *
         * Finally, if yieldChannels_ ends up non-empty, checks that the
         * computed yields would actually be written somewhere: throws
         * if both writeClusterYields() and writeGalaxyYields() are
         * false (mirrors OutputManager's own sanity check for
         * phot.filters vs. writeClusterPhot()/writeGalaxyPhot()), or if
         * writeClusterYields() alone is false in a cluster-type
         * simulation, since writeGalaxyYields() is meaningless there
         * (there is no Galaxy, and so no galaxy_yields group/file, for
         * a cluster-type simulation) and so cannot rescue the yields
         * from going unwritten the way it could in a galaxy-type
         * simulation.
         */
        void readYields(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load the stellar feedback controls specified by input deck, and build winds_
         * @param inputDeck A toml table holding the input deck
         * @throws std::runtime_error if feedback.sn_mass_range is given
         *   but is not an array of numbers, or if any of
         *   feedback.wr_winds, feedback.ob_winds, feedback.agb_winds, or
         *   feedback.other_winds is given but is not a string
         * @throws std::invalid_argument if feedback.sn_mass_range is not
         *   a valid set of mass limits -- see setSNMassLimits() -- or if
         *   any of feedback.wr_winds, feedback.ob_winds,
         *   feedback.agb_winds, or feedback.other_winds is not one of
         *   its own model names (feedback::wrWindModelStr,
         *   obWindModelStr, agbWindModelStr, or otherWindModelStr,
         *   respectively)
         * @details
         * Reads five optional keys:
         *   - feedback.sn_mass_range: an array of stellar masses in Msun
         *     in the format described in snMassLimits()'s own comment,
         *     passed to setSNMassLimits(). If it is not given,
         *     snMassLimits_ is left empty, so hasSN() defers to
         *     yields().
         *   - feedback.wr_winds: the Wolf-Rayet wind velocity model,
         *     one of "none", "l_over_c", or "nugis_lamers_00" (see
         *     feedback::wrWindModelStr), stored in wrWindModel_. If it
         *     is not given, wrWindModel_ keeps its default,
         *     feedback::WRwindModel::nugisLamers00_.
         *   - feedback.ob_winds: the O and B star wind velocity model,
         *     one of "none", "vink_01", or "vink_sander_21" (see
         *     feedback::obWindModelStr), stored in obWindModel_. If it
         *     is not given, obWindModel_ keeps its default,
         *     feedback::OBwindModel::vinkSander21_.
         *   - feedback.agb_winds: the AGB star wind velocity model, one
         *     of "none" or "slug2" (see feedback::agbWindModelStr),
         *     stored in agbWindModel_. If it is not given, agbWindModel_
         *     keeps its default, feedback::AGBwindModel::slug2_.
         *   - feedback.other_winds: the wind velocity model for all
         *     other stars, one of "none" or "vesc" (see
         *     feedback::otherWindModelStr), stored in otherWindModel_.
         *     If it is not given, otherWindModel_ keeps its default,
         *     feedback::OtherwindModel::vesc_.
         * Then, whatever was given, builds winds_ against *this.
         */
        void readFeedback(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Load the nebular emission controls and grid specified by input deck
         * @param inputDeck A toml table holding the input deck
         * @details
         * Reads nebular.log_U, nebular.cov_fac, and nebular.line_width
         * into nebControls_, each left at its own nebular::defaultXxx value
         * (already NebularControls's own default member initializers;
         * for cov_fac, a delta distribution at nebular::defaultCovFac)
         * if its key was not given. nebular.cov_fac is PDF-valued, read
         * via the standard PDF-valued key pathway (a number is a delta
         * distribution, a string names a PDF file), and must have
         * support within [0, 1], or std::runtime_error is thrown -- so, unlike readSpectra()'s or
         * readExtinct()'s own all-or-nothing stanzas, every key here
         * is independently optional. Also reads nebular.table (falling
         * back to nebular::defaultTable), and stars.tracks/
         * stars.v_vcrit -- the same keys, read the same way, as
         * readTracks() -- and uses them to construct nebular_.
         *
         * Nebular emission is added to a synthesized spectrum, so it
         * requires a spectral synthesizer (specsyn_, already set by
         * readSpectra() by the time this runs). nebular.compute_neb
         * therefore defaults to nebular::defaultComputeNeb (true) if
         * specsyn_ is set, and to false (leaving nebular_ null, and
         * every other nebular.* key unread) if it is not. Explicitly
         * setting nebular.compute_neb = true with no spectral
         * synthesizer throws std::runtime_error, mirroring
         * readFilters()'s/readExtinct()'s own identical requirement;
         * explicitly setting it false is always allowed.
         */
        void readNebular(const utils::TrackedDeck& inputDeck);

        /**
         * @brief Record, and report, the input-deck keys that were never read
         * @param deck The deck every read went through, at the end of construction
         * @throws std::runtime_error if strict_input is set and some key was never used
         * @details
         * Stores utils::TrackedDeck::unused() and ignored() in unusedKeys_
         * and ignoredKeys_. Each unused key is reported as a
         * "slug: warning:" naming the key, its line in the deck, and a
         * hint if there is one; or, if strict_input is true, all of them
         * are instead listed in a thrown error. Keys that were
         * deliberately not read (marked ignored where that decision was
         * made, e.g. by readNebular() for nebular.log_U when
         * nebular.compute_neb is false) are reported only at
         * verbosity() >= 1, as a "slug: note:" giving the reason.
         */
        void reportUnusedKeys(const utils::TrackedDeck& deck);

        // Simulation control parameters
        SimType simType_ = SimType::none;              /**< Simulation type */
        unsigned int verbosity_ = 0;                   /**< Level of verbosity */
        std::optional<unsigned long> rngSeed_;         /**< Top-level rng_seed key, if given -- see rngSeed()/seedRng() */
        bool strictInput_ = false;                     /**< Whether an input-deck key that is never used is an error, not a warning; from the optional top-level strict_input key */
        std::vector<utils::DeckKeyReport> unusedKeys_;  /**< Input-deck keys that were never used; see unusedKeys() */
        std::vector<utils::DeckKeyReport> ignoredKeys_; /**< Input-deck keys that were deliberately not read; see ignoredKeys() */
        unsigned long nTrial_ = 1;                     /**< Number of trials */
        OutputMode outputMode_ = OutputMode::h5;       /**< Output mode */
        std::string modelName_ = "slug_sim";           /**< Name of this model */
        std::string outDir_;                           /**< Directory into which output will be written */
        std::vector<double> outTimes_;                 /**< Times to write output */
        pdfs::PDF outTimeDist_;                        /**< Distribution of output times */
        double intRelTol_ = 1e-2;                      /**< Relative tolerance for PDF integrator */
        /**
         * @brief Absolute tolerance for PDF integrator
         * @details
         * Nonzero by default (unlike a bare relative tolerance) because
         * a purely relative criterion is pathological wherever the
         * integrand's own true value passes near zero -- e.g.
         * Specsyn::continuousSpecIntegrand()'s per-wavelength flux,
         * which can be genuinely tiny at wavelengths a given stellar
         * population barely emits at -- forcing the integrator to keep
         * refining indefinitely chasing relative precision on a
         * near-zero quantity. 1e-3 is a sane floor at the same order as
         * intRelTol_'s own default, not a value tuned to any specific
         * integral.
         */
        double intAbsTol_ = 1e-3;
        /**
         * @brief Max bisection iterations for PDF integrator (0 = unlimited)
         * @details
         * Not a cap on raw evaluations of the integrand itself -- each
         * bisection iteration costs a small, fixed number of further
         * evaluations, not a growing one (see GKIntegrator::
         * integrate()'s own comment) -- but a cap on how many times
         * PDFIntegrator (see its own class comment; built on
         * GKIntegrator, an adaptive Gauss-Kronrod quadrature, since
         * replacing an earlier, cubature-package-based implementation)
         * is allowed to keep bisecting whichever subinterval currently
         * contributes the most error, chasing intRelTol_/intAbsTol_.
         * Nonzero by default: with 0 (unlimited), an integrand that is
         * slow to converge to the requested tolerance -- e.g.
         * Specsyn::continuousSpecIntegrand()'s own dead-star
         * discontinuity in (age, mass) space, whose exact effect on
         * convergence rate isn't knowable in advance for an arbitrary
         * track set/SFH -- has no cap on how long it can run. Unlike
         * the cubature-based implementation this replaced -- whose own
         * point cache could grow by a whole resolution *doubling* per
         * iteration, an inherently discontinuous jump in memory demand
         * that once caused a real memory blowup in this same codebase
         * -- each of GKIntegrator's own bisections adds at most one net
         * new subinterval, so its memory use grows linearly with
         * intMaxIter_, not exponentially; 2^19 (524288), inherited
         * unchanged from that earlier implementation's own tuning, has
         * not needed revisiting since.
         */
        std::size_t intMaxIter_ = 1UL << 19;
        double z_ = 0.0;                               /**< Redshift, read live by every Specsyn/Extinct built from this SimControls */
        unsigned long checkpointInterval_ = 0;         /**< Number of trials between checkpoints (0 = disabled); see checkpointInterval() */
        std::string inputDeckStr_;                     /**< The input deck's own text, re-serialized; see inputDeckStr() */

        // Output content flags, parsed by readOutput(); see
        // writeCluster()'s own comment and OutputManager's own
        // constructor for where these are enforced/consumed.
        bool writeCluster_ = true;      /**< Whether to write the clusters group/file; see writeCluster() */
        bool writeClusterSpec_ = true;  /**< Whether to write the cluster_spectra group/file; see writeClusterSpec() */
        bool writeClusterPhot_ = true;  /**< Whether to write the cluster_phot group/file; see writeClusterPhot() */
        bool writeGalaxy_ = true;       /**< Whether to write the galaxy group/file (galaxy-type simulations only); see writeGalaxy() */
        bool writeGalaxySpec_ = true;   /**< Whether to write the galaxy_spectra group/file (galaxy-type simulations only); see writeGalaxySpec() */
        bool writeGalaxyPhot_ = true;   /**< Whether to write the galaxy_phot group/file (galaxy-type simulations only); see writeGalaxyPhot() */
        bool writeClusterYields_ = true; /**< Whether to write the cluster_yields group/file; see writeClusterYields() */
        bool writeGalaxyYields_ = true; /**< Whether to write the galaxy_yields group/file (galaxy-type simulations only); see writeGalaxyYields() */

        // Physics settings
        pdfs::PDF imf_;            /**< The IMF to use for the simulation */
        pdfs::PDF cmf_;            /**< Cluster mass function */
        pdfs::PDF fehDist_;        /**< [Fe/H] distribution */
        pdfs::PDF sfr_;            /**< Star formation rate, as a function of time -- see sfr()'s own comment for when this is invalid */
        pdfs::PDF sfrDist_;        /**< Distribution from which a single, constant star formation rate is drawn -- see sfrDist()'s own comment */
        pdfs::PDF clf_;            /**< Cluster lifetime function */
        double fCluster_ = 1.0;    /**< Fraction of stellar mass formed in stochastically-treated clusters (galaxy sims only) */
        std::shared_ptr<tracks::Tracks3D> tracks_;  /**< Stellar tracks -- never null once construction completes; see tracks()'s own comment on why this is a shared_ptr */
        std::shared_ptr<tracks::Tracks2D> constFeHTracks_; /**< Tracks sliced at fehDist_'s value, if constFeH(); nullptr otherwise */
        double minStochMass_ = 0.0;   /**< Minimum mass for fully stochastic treatment */
        double fracStochMass_ = 1.0;  /**< Fraction of mass being treated stochastically */
        std::shared_ptr<specsyn::Specsyn> specsyn_; /**< Spectral synthesizer, or nullptr if spectra.model was not given */
        std::shared_ptr<phot::FilterCollection> filters_; /**< Photometric filters requested via phot.filters, or nullptr if none were given */
        bool computeLbol_ = false; /**< True if "Lbol" was included in phot.filters; see Cluster::computeLbol() for where it is actually computed */
        pdfs::PDF avDist_; /**< Distribution of V-band extinction (A_V) for clustered stars -- see avDist()'s own comment for exactly when this is valid/a delta at 0/invalid */
        pdfs::PDF avDistField_; /**< Distribution of V-band extinction (A_V) for field stars -- see avDistField()'s own comment */
        pdfs::PDF avNebFac_; /**< Distribution of the ratio of nebular to stellar V-band extinction -- see avNebFac()'s own comment; set by readExtinct() */
        std::shared_ptr<extinct::Extinct> extinct_; /**< Extinction curve requested via extinct.model, or nullptr if neither extinct.AV nor extinct.AV_field was given */
        nebular::NebularControls nebControls_; /**< Nebular emission control parameters, see nebControls() */
        std::shared_ptr<nebular::Nebular> nebular_; /**< Nebular emission grid requested via the [nebular] stanza */
        std::vector<yields::YieldChannelDescriptor> yieldChannels_; /**< Yield channels requested via yields.channel1, yields.channel2, etc. -- see readYields()'s own comment */
        std::shared_ptr<yields::Yields> yields_; /**< Yields built from yieldChannels_, or nullptr if yieldChannels_ is empty */
        bool yieldsChannelDecomposed_ = true; /**< Whether yields should be reported decomposed by channel (true) or summed over all channels (false) -- see yieldsChannelDecomposed()'s own comment; from the optional yields.channel_decomposed key, see readYields() */
        bool noDecay_ = false; /**< Whether radioactive decay should be excluded from computed yields -- see noDecay()'s own comment; from the optional yields.no_decay key, see readYields() */
        feedback::WRwindModel wrWindModel_ = feedback::WRwindModel::nugisLamers00_; /**< Wolf-Rayet wind velocity model -- see wrWindModel()'s own comment; from the optional feedback.wr_winds key, see readFeedback(). Declared here, beside the other one-byte members, rather than with snMassLimits_/winds_, so it fills existing alignment padding instead of adding more */
        feedback::OBwindModel obWindModel_ = feedback::OBwindModel::vinkSander21_; /**< O and B star wind velocity model -- see obWindModel()'s own comment; from the optional feedback.ob_winds key, see readFeedback(). Declared beside wrWindModel_ for the same alignment-padding reason */
        feedback::AGBwindModel agbWindModel_ = feedback::AGBwindModel::slug2_; /**< AGB star wind velocity model -- see agbWindModel()'s own comment; from the optional feedback.agb_winds key, see readFeedback(). Declared beside wrWindModel_ for the same alignment-padding reason */
        feedback::OtherwindModel otherWindModel_ = feedback::OtherwindModel::vesc_; /**< Wind velocity model for all other stars -- see otherWindModel()'s own comment; from the optional feedback.other_winds key, see readFeedback(). Declared beside wrWindModel_ for the same alignment-padding reason */
        // writeClusterFeedback_/writeGalaxyFeedback_ are output content
        // flags like writeCluster_ etc. above, parsed by readOutput(),
        // but declared here instead: the eight above exactly fill one
        // 8-byte word, while these two exactly fill the 2-byte gap left
        // by the six 1-byte members just above before the next double,
        // so declaring them alongside the others would add 8 bytes of
        // padding (and trip clang-analyzer-optin.performance.Padding)
        bool writeClusterFeedback_ = true; /**< Whether to write the cluster_feedback group/file; see writeClusterFeedback() */
        bool writeGalaxyFeedback_ = true; /**< Whether to write the galaxy_feedback group/file (galaxy-type simulations only); see writeGalaxyFeedback() */
        double minIsotopeLifetime_ = yields::defaultMinIsotopeLifetime; /**< Minimum isotope lifetime, in yr, below which isotopes are treated as decaying instantly -- see minIsotopeLifetime()'s own comment; from the optional yields.min_isotope_lifetime key, see readYields() */
        std::vector<double> snMassLimits_; /**< Stellar mass limits, in Msun, over which supernovae occur -- see snMassLimits()'s own comment; from the optional feedback.sn_mass_range key, see readFeedback() */
        std::shared_ptr<feedback::Winds> winds_; /**< Stellar wind calculator, built by readFeedback(), or nullptr for a SimControls built without an input deck */

        unsigned long minFilterPoints_ = specsyn::defaultMinFilterPoints; /**< spectra.min_filter_points: minimum number of output wavelength grid points across each filter's passband (0 = no refinement) -- see minFilterPoints() */
    };

} // namespace io

#endif // SIMCONTROLS_HPP
