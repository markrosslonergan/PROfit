/**
 * @file PROmodel.h
 * @brief Abstract physics oscillation model interface for PROfit.
 * @author PROfit Collaboration
 *
 * @details Defines the abstract PROmodel base class and declares the
 * get_model_from_string factory (defined in src/PROmodel.cxx). Each model
 * exposes a get_probs() virtual method that returns oscillation probabilities
 * on the physics grid, and pre-builds H_combined matrices for fast GEMV-based
 * spectrum filling in FillSpectra.
 *
 * Concrete models live in family files; only the factory constructs them
 * (exception: NullModel, used directly by bin/PROfit.cxx):
 *   - inc/PROmodels/PROmodelSimple.h — NullModel, PROtemplate (non-oscillation).
 *   - inc/PROmodels/PROmodelSine.h   — PROsineModel + the recipe registry for every
 *     single-Delta-m^2 sine-kernel model: SBL_2flav_(numudis,nueapp,nuedis),
 *     SBL_3+1_(Usq,angles,sinsq2thee,sinsq2thmumu,sinsq2thmue), and the
 *     NC-disappearance models SBL_2flav_numudis_NC, SBL_2flav_nudis_NC and the
 *     _NC versions of the SBL_3+1 family.
 *   - inc/PROmodels/PROmodel2flav.h  — PROnumudisTEST (two-variable L,E validation model).
 *   - inc/PROmodels/PROmodel3p1.h    — PRO3p1_decay_invis (custom damped-oscillation kernel).
 *   - inc/PROmodels/PROmodel3p1decayvis.h — PRO3p1_decay_vis_model1/2 (3+1 with visible decay).
 *   - inc/PROmodels/PROmodel3p2.h    — PRO3p2.
 *   - inc/PROmodels/PROmodelLBL.h    — PROLBL (NuFastLBL three-flavour matter oscillations).
 *   - inc/PROmodels/PROmodelLBL3p1.h — PROLBL3p1 (exact 3+1 vacuum oscillations for LBL configs).
 */
#ifndef PROMODEL_H
#define PROMODEL_H

#include "PROconfig.h"
#include "PROpeller.h"

#include <Eigen/Eigen>
#include <Eigen/Sparse>

#include <cstdlib>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <unordered_map>

namespace PROfit {

/**
 * @brief Abstract base class representing a physics model for neutrino oscillation probability.
 * @details A PROmodel encapsulates:
 *   - the set of physics parameters (names, bounds, defaults),
 *   - the mapping from analysis variables to a flat physics grid,
 *   - per-event histogram matrices H_combined used for fast spectrum filling, and
 *   - the virtual get_probs() interface for computing oscillation probabilities.
 *
 * Derived classes implement specific oscillation hypotheses.  After construction,
 * build_hists_and_combined() must be called to pre-build the internal matrices from
 * the MC event store (PROpeller).
 */
class PROmodel {
public:
    size_t nparams; ///< Number of physics parameters for this model.
    /// Indices of the physics (grid) variables used by this model within the PROpeller variable list.
    /// For a 1-variable model this is e.g. {L/E_index}; for 2-variable {L_index, E_index}.
    /// n_phys_bins = product of their bin counts.
    std::vector<int> ivars;
    long int n_phys_bins = 0; ///< Total number of flat physics-grid points (product of ivar bin counts).
    std::vector<std::string> param_names;        ///< Internal parameter names used in the fitter.
    std::vector<std::string> pretty_param_names; ///< LaTeX-formatted parameter names for plots.
    std::vector<std::string> pretty_param_units; ///< Unit strings for plots (e.g., "eV^{2}").
    Eigen::VectorXf lb;          ///< Lower bounds for physics parameters in the fitter's internal space.
    Eigen::VectorXf ub;          ///< Upper bounds for physics parameters in the fitter's internal space.
    Eigen::VectorXf default_val; ///< Default (starting) values for physics parameters.
    /// Per-probability-type functions: model_functions[m](phys, x) returns the oscillation weight
    /// for physics parameters @p phys and kinematic variable value @p x.
    std::vector<std::function<float(const Eigen::VectorXf&, float)>> model_functions;
    std::function<int(const Eigen::VectorXf&)> model_constraint; ///< Optional parameter constraint function.
    /// Sparse storage for H_combined. Row-major (CSR) so the FillSpectra GEMV
    /// walks each reco row's non-zeros contiguously.
    using HMatrix = Eigen::SparseMatrix<float, Eigen::RowMajor>;
    /// Pre-binned event histograms, one matrix per reco variable v of shape
    /// (n_reco_v, n_phys_bins * J): component m's block is columns
    /// [m*n_phys_bins, (m+1)*n_phys_bins). Enables a single GEMV in FillSpectra.
    /// Stored sparse: a reco row only couples to the physics-grid block of its
    /// own mode/detector/subchannel, so almost all entries are structural zeros
    /// and the GEMV cost scales with the number of non-zeros, not rows x cols.
    std::vector<HMatrix> H_combined;

    std::vector<size_t> prob_types; ///< Probability-type indices, matching model_functions indices.

    /// Per-ivar grid sizes; phys_grid_sizes[k] = phys_axes[k].size().
    /// Filled by build_hists_and_combined; used by decay models for the flat-grid decomposition.
    std::vector<size_t> phys_grid_sizes;

    /// Per-ivar axis of the physics grid: the variable's global truth-bin midpoints
    /// (PROpeller::variable_midbin), then one underflow/overflow CELL per (subchannel block,
    /// side, sign) that holds events outside the variable's binning, at their |weight|-weighted
    /// mean. Without cells those events would be missing from every binned prediction. Built by
    /// build_hists_and_combined.
    std::vector<std::vector<float>> phys_axes;
    /// Same shape as phys_axes: 0 for truth bins (each model keeps its own convention there),
    /// sqrt(3)*sigma for a cell, the half-width of the uniform distribution with the cell's
    /// variance, for models that average fast oscillations over a grid point (bin_average).
    std::vector<std::vector<float>> phys_axes_hw;
    /// The flat row-major product of phys_axes (last ivar fastest), one vector per ivar of length
    /// n_phys_bins: what the binned FillSpectra passes to get_probs. A model can recognise the
    /// binned grid by address (&var_arrs == &phys_grid) and look up phys_axes_hw.
    std::vector<std::vector<float>> phys_grid;

    std::vector<bool> is_log10; ///< True for each parameter stored in log10 space; false for linear.

    /// Trivial models (e.g., NullModel) have no physics dependence: probabilities are identically 1.
    /// When true, FillSpectra skips var_arrs / get_probs / GEMV and reads the spectrum directly from
    /// H_combined. Also implies an empty `ivars` so events are binned per reco variable independently
    /// (no cross-variable validity coupling through a placeholder physics-grid variable).
    bool is_trivial = false;

    /// A linear combination sum_k c_k * value(param_k) of physical parameter values
    /// (10^x for a log10 parameter): the quantity a physics prior constrains.
    using PhysicsCombination = std::vector<std::pair<size_t, float>>;
    /// Named quantities a <model><prior> may constrain besides the parameters themselves,
    /// e.g. the LBL models' "dmsq_32" = dmsq_31 - dmsq_21.
    std::map<std::string, PhysicsCombination> derived_quantities;

    /// A resolved <model><prior> (see PhysicsPriorSpec).
    struct PhysicsPrior {
        std::string name;          ///< Parameter or derived-quantity name, as in the XML.
        PhysicsCombination terms;  ///< The constrained quantity.
        float center = 0;          ///< Mean, physical units.
        float sigma = 1;           ///< Width, physical units.
        bool abs = false;          ///< Constrain |quantity|.
    };
    /// Physics priors from the XML, set by get_model_from_string (so every fresh model, e.g.
    /// one per FC worker, carries them). The metrics add PROmetric::PhysicsPull.
    std::vector<PhysicsPrior> physics_priors;

    /**
     * @brief The quantity physics prior @p p constrains at physics vector @p phys (internal
     * space): its linear combination of physical values, the absolute value when abs.
     * @param dqdx  If non-null, d(quantity)/d(phys) is ADDED into it (size nparams; zero at
     *              quantity 0 under abs).
     */
    float physics_prior_quantity(const PhysicsPrior &p, const Eigen::VectorXf &phys, Eigen::VectorXf *dqdx = nullptr) const;

    /**
     * @brief Build H_combined from PROpeller event data.
     * @details Must be called after ivars and model_functions are set.  Iterates over all
     * events in @p prop, distributes them onto the flat physics grid, and constructs the
     * concatenated H_combined matrices used by FillSpectra. Variables the propeller only
     * carries along (!prop.IsBinnedVariable(v), see PROconfig::IsFilledVariable) get an empty
     * matrix: FillSpectra refuses a binned fill of them. Also builds phys_axes, phys_axes_hw,
     * phys_grid, phys_grid_sizes and n_phys_bins. An event whose kinematic variable lies outside
     * that variable's binning goes to its block's underflow/overflow cell (needs
     * prop.block_layout; see truth_overflow_cells); one with a non-finite value is dropped.
     * @param prop                 The MC event store.
     * @param filter_by_model_rule If true (default), each event is placed in the histogram
     *                             matrix corresponding to its model_rule; if false, all events
     *                             go into component 0 (appropriate for NullModel).
     * @param block_fn             Optional override for column (probability-type / component)
     *                             routing. When set, the column for event @p i in reco variable
     *                             @p v (whose reco bin is @p rbin) is block_fn(v, i, rbin); a
     *                             negative return drops the event. Used by normalization models
     *                             (e.g. template) that route by subchannel rather than by
     *                             model_rule. When empty, the model_rule logic above is used.
     *
     * @note Single pass over events per reco variable: each event lands in exactly one column,
     *       so this is equivalent to (and J times cheaper than) a per-column scan.
     */
    void build_hists_and_combined(const PROpeller &prop, bool filter_by_model_rule = true,
                                  const std::function<int(size_t, size_t, int)> &block_fn = {});

    /**
     * @brief Compute oscillation probabilities for all physics-grid points and all probability types.
     * @details Default implementation evaluates each model_function independently for every
     * grid point.  Derived classes may override for a vectorised, faster computation.
     * @param phys      Physics parameter vector in the fitter's internal space (log10 where applicable).
     * @param var_arrs  var_arrs[k] contains the value of ivars[k] for each flat grid point
     *                  (length = n_phys_bins).
     * @return Matrix of shape (n_phys_bins, n_prob_types) where each element is the oscillation
     *         weight for that grid point and probability type.
     */
    virtual Eigen::MatrixXf get_probs(const Eigen::VectorXf &phys, const std::vector<std::vector<float>> &var_arrs) const;

    /**
     * @brief Compute the truth-level MC population matrix N_truth(flat, j) = total added_weight
     *   of model_rule-j events at physics bin flat, regardless of reco.  Shape (n_phys_bins, J).
     * @details Only visible-decay models need this (their migration sum reads truth-level
     *   counts at bins other than the destination), so it is not built by default. Decay
     *   model constructors call this explicitly and store the result on their own N_truth
     *   member. Must be called after ivars, prob_types/model_functions, and
     *   build_hists_and_combined have been set up.
     */
    Eigen::MatrixXf compute_N_truth(const PROpeller &prop, bool filter_by_model_rule = true) const;

    /**
     * @brief Compute oscillated event counts for all physics-grid points and probability types.
     * @details For models with non-local effects (e.g. visible decay energy redistribution),
     *   this is the authoritative output; FillSpectra converts counts back to effective
     *   probabilities via counts / N_truth before the H_combined multiplication.
     * @param phys          Physics parameter vector in the fitter's internal space.
     * @param var_arrs      var_arrs[k] contains the value of ivars[k] for each flat grid point.
     * @param N_truth_vals  Truth-level event counts matrix of shape (n_phys_bins, J) to use
     *                      in the calculation. Callers pass either the model's own N_truth
     *                      member (for the baseline spectrum) or a pre-reweighted copy
     *                      (for pre-migration flux systematics: multiply each row by the
     *                      per-truth-E flux weight). Keeping this as an explicit argument —
     *                      rather than always reading this->N_truth — lets FillSpectra apply
     *                      a flux reweight at the parent energy before migration, without
     *                      threading the weight through every override in the class hierarchy.
     * @return Matrix of shape (n_phys_bins, J) of oscillated event counts.
     * Only called when uses_get_counts() returns true (the visible-decay models).
     */
    virtual Eigen::MatrixXf get_counts(const Eigen::VectorXf &, const std::vector<std::vector<float>> &,
                                       const Eigen::MatrixXf & /*N_truth_vals*/) const {
        return {};
    }

    /** @brief Whether FillSpectra should use get_counts() (with an explicit N_truth argument)
     *  rather than get_probs() to compute the spectrum. Returns true only for visible-decay
     *  models, where the flat-physics-grid N_truth enters non-locally via the migration sum. */
    virtual bool uses_get_counts() const { return false; }

    /** @brief Returns the truth-level event count matrix N_truth(flat, j), required by decay
     *  models for the migration sum and its counts -> probs normalization.
     *  Default: empty (non-decay models do not store N_truth). Decay models override to
     *  return their own stored matrix. Only meaningful when uses_get_counts() is true. */
    virtual const Eigen::MatrixXf& get_N_truth() const {
        static const Eigen::MatrixXf empty;
        return empty;
    }

    /**
     * @brief Derivatives of get_probs with respect to each physics parameter.
     * @details grads[p] has the same shape as get_probs' return (n_phys_bins x
     * n_prob_types) and holds d(prob)/d(phys_p) in the fitter's INTERNAL space
     * (i.e. the log10 chain factor is included for is_log10 parameters). The
     * base-class default computes a central finite difference on get_probs —
     * well-conditioned since probabilities are O(1) — so every model supports
     * the analytic-gradient chi² mode. All sterile-family models (2-flavour,
     * 3+1 and its reparametrisations, 3+1 invisible decay, 3+2, LBL 3+1 vacuum)
     * and the template model override with closed-form derivatives; PROLBL (external
     * NuFast solver, both matter and vacuum regimes) keeps the finite-difference
     * default.
     *
     * Conventions shared by all closed-form overrides:
     *  - Parameters arrive in the fitter's internal space θ. For a log10
     *    parameter the physical value is p = 10^θ, so d p/dθ = ln10 · p; for a
     *    linear parameter d p/dθ = 1. Each override computes d(prob)/d(physical
     *    p) and multiplies by this "chain factor" (named ddm, dss, dUe, ... in
     *    the code) to return d(prob)/dθ.
     *  - The oscillation phase is x = k · Δm² · (L/E) with k = 1.266932679
     *    (eV², km, GeV). Every probability is built from sin²x, and
     *    d(sin²x)/dx = 2 sin x cos x = sin 2x, so
     *    d(sin²x)/dΔm² = sin(2x) · k · (L/E); times the chain factor for Δm².
     *  - Where get_probs clamps a parameter (e.g. sin²2θ to [0,1]) the clamped
     *    value is locally constant, so its derivative is set to zero there.
     * @param phys      Physics parameter vector in the fitter's internal space.
     * @param var_arrs  Same flat-grid layout as get_probs.
     * @return One matrix per physics parameter.
     */
    virtual std::vector<Eigen::MatrixXf> get_probs_grad(const Eigen::VectorXf &phys, const std::vector<std::vector<float>> &var_arrs) const;

    /**
     * @brief Does get_probs_grad return CLOSED-FORM derivatives?
     * @details Every model can be run in the analytic-gradient chi² mode — the base
     * class supplies a central finite difference on get_probs — but only a model that
     * overrides get_probs_grad gets the exactness and the ~1-evaluation cost the mode
     * (and the grad-* fitter presets) are built around. A model relying on the
     * base-class FD pays 2·nparams extra get_probs calls per gradient and carries an
     * O(h²) truncation error, so callers that tune themselves to the analytic gradient
     * (see the preset resolution in bin/PROfit_setup.cxx) should treat it as absent.
     *
     * Default: true only when there are no physics parameters at all (the physics
     * jacobian is then empty, hence trivially exact — NullModel). Override returning
     * true in any model with hand-written derivatives.
     * @return true if get_probs_grad is closed-form for this model.
     */
    virtual bool has_analytic_gradient() const { return nparams == 0; }

    /**
     * @brief Should PROfitter precondition its L-BFGS-B descents for this model by default?
     * @details True for models whose physics parameters live in raw units of very
     * different size (the LBL models: Δm² in eV², linear sin²), where the χ² curvatures
     * span ~10 orders of magnitude and an unscaled L-BFGS-B stops far from the minimum.
     * Read only when the fit option `precondition` is left at its default (auto).
     */
    virtual bool wants_preconditioning() const { return false; }

    /**
     * @brief The physics parameters that are a mass splitting Δm² [eV²] oscillating as
     * sin²(1.267 Δm² L/E) on this model's kinematic L/E axis (ivars[0], km/GeV), where the
     * binned prediction samples each truth bin at its midpoint.
     * @details Midpoints spaced Δ apart alias at Δm² = π/(1.267 Δ): there every bin centre sits
     * at the same phase and the binned prediction is wrong by up to 100%. Read only by
     * le_sampling_check (bin/PROfit_setup.cxx), which warns when the fit can reach that range.
     * Default: none (no L/E axis, or the model averages over each bin).
     */
    virtual std::vector<size_t> midpoint_le_dmsq_params() const { return {}; }

    /**
     * @brief Physics points this model treats as discrete degeneracies of @p phys.
     * @details Used only by PROfitter's opt-in ordering × octant seeding (fit option
     * `ordering_octant_seeds`): every start point of a fit is also refined from these.
     * Default: none, so the option is a no-op for the model. The LBL models return the
     * mass-ordering mirror, the θ23-octant mirror and both (lbl_ordering_octant_variants).
     */
    virtual std::vector<Eigen::VectorXf> degenerate_variants([[maybe_unused]] const Eigen::VectorXf &phys) const { return {}; }

    std::unordered_map<std::string, size_t> param_name_to_index; ///< Fast lookup: parameter name -> index in param_names.

    /**
     * @brief Populate param_name_to_index from the current param_names vector.
     * @details Must be called after param_names is finalised in the derived constructor.
     */
    void build_param_index();

    /**
     * @brief Convert a named parameter from log10 to linear space if required.
     * @param param_name  The parameter name as listed in param_names.
     * @param value       The parameter value in the fitter's internal space.
     * @return The value in linear space: 10^value if is_log10[i] is true, otherwise value unchanged.
     * @details The const char* overload is the one string literals bind to; it does an
     * allocation-free linear scan over the (2-7 entry) name list — this runs inside
     * get_probs / model_constraint on every metric evaluation, where the previous
     * std::string temporary + hash lookup per call was measurable.
     */
    inline float maybe_convert_log(const char *param_name, float value) const {
        for(size_t i = 0; i < param_names.size(); ++i) {
            if(param_names[i] == param_name)
                return is_log10[i] ? std::pow(10.0f, value) : value;
        }
        log<LOG_ERROR>(L"%1% || Parameter name '%2%' not found in this model. Terminating.") % __func__ % param_name;
        exit(EXIT_FAILURE);
    }

    inline float maybe_convert_log(const std::string &param_name, float value) const {
        return maybe_convert_log(param_name.c_str(), value);
    }

    virtual ~PROmodel(){}

protected:
    /// Give events outside a kinematic variable's binning underflow/overflow cells (phys_axes).
    /// The visible-decay models set it false before build_hists_and_combined: their get_counts
    /// needs a uniform truth grid, so they keep dropping those events (with a warning).
    bool truth_overflow_cells = true;

private:
    /// Flat physics-grid index of every event (-1 = in no grid cell); builds the grid members.
    std::vector<long int> build_phys_grid(const PROpeller &prop);
};

/// sinc(h) = sin(h)/h and, if @p dS is given, its derivative; series below |h| = 1e-4. The bin
/// average of a fast phase: <cos(phi)> over phi uniform in [c-h, c+h] is cos(c) sinc(h).
inline double osc_sinc(double h, double *dS = nullptr) {
    if(std::fabs(h) < 1e-4) {
        if(dS) *dS = -h / 3;
        return 1 - h * h / 6;
    }
    const double S = std::sin(h) / h;
    if(dS) *dS = (std::cos(h) - S) / h;
    return S;
}

/**
 * @brief Factory function: construct a PROmodel subclass by name.
 * @details Reads `config.m_model_tag` to select the appropriate model and passes
 * `config.m_model_parameter_map` for variable-index lookup.
 * Canonical names follow regime_model_parameterization(_NC):
 * "null", "template", "numudisTEST",
 * "SBL_2flav_numudis", "SBL_2flav_nueapp", "SBL_2flav_nuedis",
 * "SBL_2flav_numudis_NC", "SBL_2flav_nudis_NC",
 * "SBL_3+1_Usq", "SBL_3+1_angles", "SBL_3+1_sinsq2thee", "SBL_3+1_sinsq2thmumu",
 * "SBL_3+1_sinsq2thmue" (each also with an "_NC" version),
 * "SBL_3+1+decay_invis", "SBL_3+1+decay_vis1", "SBL_3+1+decay_vis2",
 * "SBL_3+2_Usq", "LBL_3nu-matter_angles", "LBL_3nu-vacuum_angles", "LBL_3+1-vacuum_angles".
 * The LBL tags also read the numeric <model> attributes baseline=, density=,
 * electron_fraction=, n_newton= and bin_average= from config.m_model_options
 * (fatal on any other tag).
 * Every <model><prior> (config.m_model_physics_priors) is resolved here against the
 * model's param_names or derived_quantities into physics_priors; an unknown name is fatal.
 * Legacy pre-v3.1 tags (numudis, nueapp, 3+1, 3+1_3A, NCdisapp, LBL, nullmodel,
 * template_fit, ...) are accepted as deprecated aliases via canonicalize_model_tag
 * (src/PROmodel.cxx), which logs a one-time warning per tag.
 * Terminates with LOG_ERROR if the name is unrecognised.
 * @param config  Parsed configuration; provides the model tag and parameter map.
 * @param prop    MC event store used to build H_combined histograms.
 * @return        Owning pointer to the constructed PROmodel.
 */
std::unique_ptr<PROmodel> get_model_from_string(const PROconfig& config, const PROpeller &prop);

/**
 * @brief The model's physics priors as re-observed by a pseudo-experiment at physics truth
 * @p truth_phys (internal space), for PROdata::physics_prior_centers.
 * @details A prior is an external measurement, so each toy re-measures it: centre k is drawn
 * from N(q_k(truth), sigma_k), or is exactly q_k(truth) when @p fluctuate is false (the
 * analogue of unthrown splines sitting at their centres). Keeping the XML centre instead would
 * cancel the prior in a Neyman construction: at a tested point away from the centre the toys
 * would pay the same prior penalty as the data. Returns empty and draws nothing when the model
 * has no priors, so toy random streams are unchanged for configs without them.
 */
std::vector<float> ToyPhysicsPriorCenters(const PROmodel &model, const Eigen::VectorXf &truth_phys,
                                          bool fluctuate, std::mt19937 &rng);

}

#endif

