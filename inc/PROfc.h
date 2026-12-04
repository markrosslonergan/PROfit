/**
 * @file PROfc.h
 * @brief Feldman-Cousins (FC) unified confidence interval infrastructure for PROfit.
 * @author PROfit Collaboration
 *
 * @details Defines the data structures and worker function used to perform
 * Feldman-Cousins frequentist coverage tests.  The fc_worker() function runs many
 * pseudo-experiment fits in parallel threads, filling the dchi2 distribution at a
 * given physics point.  The fc_args struct bundles all the read-only inputs so that
 * worker threads receive them by value and can run concurrently without locking.
 */
#ifndef PRO_FC_H
#define PRO_FC_H

#include "PROfitter.h"
#include "PROconfig.h"
#include "PROsyst.h"
#include "PROseed.h"
#include "PROmetric.h"
#include "PROcess.h"
#include "PROtocall.h"
#include "PROmetrics/PROchi_neyman.h"
#include "PROmetrics/PROchi_pearson.h"
#include "PROmetrics/PROchi_CNP.h"
#include "PROmetrics/PROpoisson.h"
#include "PROmetrics/PROmetricFactory.h"

#include <Eigen/Eigen>


namespace PROfit {

    /**
     * @brief Output record for a single Feldman-Cousins pseudo-experiment.
     */
    struct fc_out{
        float chi2_syst; ///< Best-fit chi-squared at the fixed physics point (systematics-only minimisation).
        float chi2_osc;  ///< Best-fit chi-squared from the free oscillation fit.
        /// Best-fit physics parameters from the oscillation fit, in the fitter's internal space
        /// (log10 where model->is_log10[i] is true).  Converted using model->param_names at output time.
        Eigen::VectorXf best_phys_osc;
        Eigen::VectorXf best_fit_syst; ///< Spline best fit of the syst-only (constrained) fit.
        Eigen::VectorXf best_fit_osc;  ///< Full best-fit parameter vector from the oscillation fit.
        Eigen::VectorXf syst_throw;    ///< Spline pulls thrown for this pseudo-experiment, one per spline in spline_names order (no physics).
        Eigen::VectorXf best_phys_syst;///< Physics best fit of the constrained fit, fitter space; differs from the truth only for profiled parameters.
    };

    /**
     * @brief Bundle of inputs passed by value to each fc_worker thread.
     * @details All members are copied so worker threads can run concurrently.  The
     * output pointers dchi2s and out point to pre-allocated per-thread storage.
     */
    struct fc_args {
        const size_t todo;               ///< Number of pseudo-experiments this thread should process.
        std::vector<float>* dchi2s;      ///< Output: delta-chi2 = chi2_syst - chi2_osc for each pseudo-experiment.
        std::vector<fc_out>* out;        ///< Output: full fc_out records for each pseudo-experiment.
        const PROconfig config;          ///< Analysis configuration (copied per thread).
        const PROpeller prop;            ///< MC event store (copied per thread).
        const PROsyst systs;             ///< Systematic object (copied per thread).
        std::string chi2;                ///< Name of the chi-squared type to use ("neyman", "pearson", "CNP", or "poisson"; legacy aliases accepted).
        const Eigen::VectorXf phy_params;///< Toy truth; its physics part is the tested point, with profiled parameters at their truth.
        const Eigen::MatrixXf R;         ///< Square root of the fractional covariance (CovarianceThrowRoot); scaled per throw by that throw's own prediction.
        PROfitterConfig fitconfig;       ///< Fitter configuration.
        uint32_t seed;                   ///< Random seed for this thread's pseudo-experiments.
        const int thread;                ///< Thread index (used to differentiate seeds).
        const bool binned;               ///< If true, use binned spectrum-filling mode.
        const bool gof_mode;             ///< Goodness-of-fit mode: only the constrained fit is run (physics pinned at phy_params); its chi2 is the statistic.
        const bool shape_only;           ///< Build every pseudo-experiment metric in shape-only mode (must match the data fit; --shapeonly).
        const bool throw_systematics;    ///< If true, fluctuate spline and covariance systematics in the pseudo-experiment.
        const bool throw_poisson;        ///< If true, apply a Poisson fluctuation to the pseudo-experiment.
        const Eigen::VectorXf phys_lb;   ///< Physics bounds of the free fit, carrying the setup's --fix / --syst-only pins.
        const Eigen::VectorXf phys_ub;   ///< Upper counterpart of phys_lb.
        FitTiming* timing;               ///< Output: this thread's fit timings (log only).
        /// Profile FC: 1 = this physics parameter floats in the constrained fit. Empty = all
        /// physics pinned at phy_params (the full-dimensional Neyman point).
        const std::vector<uint8_t> free_mask;
    };

    /**
     * @brief Worker function that runs @p arg.todo Feldman-Cousins pseudo-experiments.
     * @details For each pseudo-experiment: throws a systematic parameter vector from a
     * Gaussian distribution, generates a fake data spectrum, fits both a syst-only and
     * a full oscillation hypothesis, and records the delta-chi2.
     * @param arg         Bundle of inputs (passed by value for thread safety).
     * @param progressbar Reference to the shared progress bar for updating the UI.
     */
    void fc_worker(fc_args arg, MultiPROgressBar& progressbar);
}
#endif

