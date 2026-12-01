/**
 * @file PROplot.h
 * @brief Plotting utilities for PROfit spectra, covariance matrices, error bands, and MCMC posteriors.
 * @author PROfit Collaboration
 *
 * @details Provides functions and helper types for producing publication-quality ROOT-based
 * plots from PROfit analysis outputs.  Key capabilities include:
 *   - Stacked subchannel spectra with pre- and post-fit error bands (plot_channels),
 *   - Detector-ratio comparison plots (plot_detector_ratios),
 *   - Fractional systematic breakdown bar charts,
 *   - MCMC-derived posterior error bands (getMCMCErrorBand),
 *   - Spline graphs and covariance/correlation matrix heatmaps.
 *
 * Also defines PlotBounds (axis range control) and PlotOptions (bitmask flags for plot style).
 */
#ifndef PROPLOT_H
#define PROPLOT_H

// C++ include 
#include <algorithm>
#include <unordered_map>
#include <string>
#include <iomanip>
// PROfit include 
#include "PROlog.h"
#include "PROconfig.h"
#include "PROspec.h"
#include "PROsyst.h"
#include "PROMCMC.h"
#include "PROtocall.h"
#include "PROseed.h"
#include "PROcess.h"
#include "PROversion.h"

// Root includes
#include "TAttLine.h"
#include "TAttMarker.h"
#include "THStack.h"
#include "TStyle.h"
#include "TH1D.h"
#include "TH2D.h"
#include "TGraph.h"
#include "TGraphAsymmErrors.h"
#include "TGraphErrors.h"
#include "TCanvas.h"
#include "TFile.h"
#include "TRatioPlot.h"
#include "TPaveText.h"
#include "TTree.h"
#include "TLine.h"
namespace PROfit{

    /// @brief Classic ROOT ratio-plot label fix (the same trick TRatioPlot applies
    /// internally): with the upper pad's bottom margin at 0, its lowest y-axis label
    /// straddles the pad boundary and is half-covered by the ratio pad drawn below;
    /// the ratio pad's topmost label is likewise clipped at its own edge. Hide the
    /// upper frame's FIRST y label and the ratio frame's LAST y label. Safe to call
    /// any time after the frame-drawing object's axis exists (post-Draw for THStack).
    inline void hideFirstYLabel(TAxis *a) { if(a) a->ChangeLabel(1, -1.f, 0.f); }
    inline void hideLastYLabel(TAxis *a)  { if(a) a->ChangeLabel(-1, -1.f, 0.f); }

    /// @brief Format a chi^2 value for plot labels: ~4 significant figures, so an
    /// exact zero prints "0" and tiny values keep their magnitude ("3.1e-05")
    /// instead of the old fixed decimals rendering them as "0.000000".
    inline std::string chi2LabelValue(double chi2) {
        char buf[32];
        snprintf(buf, sizeof buf, "%.4g", chi2);
        return buf;
    }

    /**
     * @brief Axis range control for PROfit plots.
     * @details Default value of -9999 for any field means "let ROOT auto-range that axis".
     * Use Load() to populate from a named key-value map (e.g. from command-line options).
     */
    struct PlotBounds {
        float xmin   = -9999; ///< Minimum x-axis value (-9999 = auto).
        float xmax   = -9999; ///< Maximum x-axis value (-9999 = auto).
        float ymin   = -9999; ///< Minimum y-axis value (-9999 = auto).
        float ymax   = -9999; ///< Maximum y-axis value (-9999 = auto).
        float ratmin = -9999; ///< Minimum ratio-panel y value (-9999 = auto).
        float ratmax = -9999; ///< Maximum ratio-panel y value (-9999 = auto).

        int Load(std::map<std::string, float> bound_list){
            log<LOG_INFO>(L"%1% || Loading Bounds for plot_channels ") % __func__;
            for(const auto &[bound_name, value]: bound_list) {
                log<LOG_INFO>(L"%1% || --on bound %2% val %3% ") % __func__ % bound_name.c_str() % value;
                if(bound_name == "xmin") {
                    xmin=value;
                }else if(bound_name == "xmax") {
                    xmax=value;
                }else if(bound_name == "ymin") {
                    ymin=value;
                }else if(bound_name == "ymax") {
                    ymax=value;
                }else if(bound_name == "ratmin") {
                    ratmin=value;
                }else if(bound_name == "ratmax") {
                    ratmax=value;
                }else{
                    log<LOG_ERROR>(L"%1% || ERROR! you passed a plot-bounds string that is not allowed (%2%). Needs to be xmin,xmax,ymin,ymax,ratmin,ratmax. ") % __func__ % bound_name.c_str();
                    throw std::invalid_argument(std::string("Invalid plot-bounds ")+bound_name );
                }
            }
        return 1;
        };
        bool hasBound(std::string bound_name) const {
                if(bound_name == "xmin") {
                    return xmin!=-9999? true : false;
                }else if(bound_name == "xmax") {
                    return xmax!=-9999? true : false;
                }else if(bound_name == "ymin") {
                    return ymin!=-9999? true : false;
                }else if(bound_name == "ymax") {
                    return ymax!=-9999? true : false;
                }else if(bound_name == "ratmin") {
                    return ratmin!=-9999? true : false;
                }else if(bound_name == "ratmax") {
                    return ratmax!=-9999? true : false;
                }else{
                    log<LOG_ERROR>(L"%1% || ERROR! you passed a plot-bounds string that is not allowed (%2%). Needs to be ymax,ratmin,ratmax. ") % __func__ % bound_name.c_str();
                    throw std::invalid_argument(std::string("Invalid plot-bounds ")+bound_name );
                }
        return false;
        };
        float getBound(std::string bound_name) const {
                if(bound_name == "xmin") {
                    return xmin;
                }else if(bound_name == "xmax") {
                    return xmax;
                }else if(bound_name == "ymin") {
                    return ymin;
                }else if(bound_name == "ymax") {
                    return ymax;
                }else if(bound_name == "ratmin") {
                    return ratmin;
                }else if(bound_name == "ratmax") {
                    return ratmax;
                }else{
                    log<LOG_ERROR>(L"%1% || ERROR! you passed a plot-bounds string that is not allowed (%2%). Needs to be ymax,ratmin,ratmax. ") % __func__ % bound_name.c_str();
                    throw std::invalid_argument(std::string("Invalid plot-bounds ")+bound_name );
                }
        return -999;
        };
    };
    
    /**
     * @brief Bitmask flags controlling the style and content of plot_channels() output.
     * @details Flags can be combined with operator|.  Example:
     * @code
     *   plot_channels(..., PlotOptions::BinWidthScaled | PlotOptions::DataMCRatio);
     * @endcode
     */
    enum class PlotOptions {
        Default          = 0,       ///< Standard stacked histogram with no special options.
        CVasStack        = 1 << 0,  ///< Draw the CV prediction as a stacked (filled) histogram.
        AreaNormalized   = 1 << 1,  ///< Normalise all histograms to unit area before plotting.
        BinWidthScaled   = 1 << 2,  ///< Divide bin contents by bin width (events/unit).
        DataMCRatio      = 1 << 3,  ///< Show a data/MC ratio panel below the main plot.
        DataPostfitRatio = 1 << 4,  ///< Show a data/post-fit ratio panel below the main plot.
        LegendCounts     = 1 << 5,  ///< Append each stacked subchannel's integrated event count to its legend entry.
        ShapeOnly        = 1 << 6,  ///< Shape-only fit: tag the chi^2 label with a small grey "shape-only".
    };

    inline PlotOptions operator|(PlotOptions a, PlotOptions b) {
        return static_cast<PlotOptions>(static_cast<int>(a) | static_cast<int>(b));
    }

    inline PlotOptions operator|=(PlotOptions &a, PlotOptions b) {
        return a = a | b;
    }

    inline PlotOptions operator&(PlotOptions a, PlotOptions b) {
        return static_cast<PlotOptions>(static_cast<int>(a) & static_cast<int>(b));
    }

    inline PlotOptions operator&=(PlotOptions &a, PlotOptions b) {
        return a = a & b;
    }

    /** @brief Set a custom colour palette for 2D matrix plots (correlation/covariance). */
    void set_matrix_palette();

    /**
     * @brief Plot the spectrum of the ratio between each pair of detectors, one page per channel.
     * @param c                Canvas printing into an already-open multipage PDF.
     * @param config           Analysis configuration.
     * @param cv_coll          Collapsed CV prediction.
     * @param bf_coll          Optional collapsed best-fit prediction.
     * @param data_coll        Optional collapsed data spectrum.
     * @param errband          Optional pre-fit error band, whose covariance propagates the inter-detector correlation.
     * @param posterrband      Optional post-fit error band, used with bf_coll.
     * @param channel_offsets  Collapsed bin start of each mode/detector/channel, in loop order.
     * @param filename         Output PDF filename.
     * @param other_index      Variable index (default 0).
     * @param opt              Plot options; with AreaNormalized each block is normalised to unit
     *                         area before the ratio, matching the shape-only bands (--area-norm,
     *                         implied by --shapeonly).
     */
    void plot_detector_ratio_spectra(TCanvas &c, const PROconfig &config, const Eigen::VectorXf &cv_coll, const std::optional<Eigen::VectorXf> &bf_coll, const std::optional<Eigen::VectorXf> &data_coll, const std::optional<PROerrorbar> &errband, const std::optional<PROerrorbar> &posterrband, const std::vector<size_t> &channel_offsets, const std::string &filename, int other_index = 0, PlotOptions opt = PlotOptions{});
    void plot_channel_ratio_spectra(TCanvas &c, const PROconfig &config, const Eigen::VectorXf &cv_coll, const std::optional<Eigen::VectorXf> &bf_coll, const std::optional<Eigen::VectorXf> &data_coll, const std::optional<PROerrorbar> &errband, const std::optional<PROerrorbar> &posterrband, const std::vector<size_t> &channel_offsets, const std::string &filename, int other_index = 0, PlotOptions opt = PlotOptions{});

    /**
     * @brief Produce a multi-panel detector ratio comparison plot.
     * @param config       Analysis configuration.
     * @param data_hists   Data histograms, one per channel.
     * @param cv_hists     CV prediction histograms, one per channel.
     * @param errband      Optional pre-fit error band.
     * @param bf_hists     Best-fit prediction histograms, one per channel.
     * @param posterrband  Optional post-fit error band.
     * @param pre_corr     Pre-fit correlation matrix (TH2D) for labelling.
     * @param post_corr    Post-fit correlation matrix (TH2D) for labelling.
     * @param filename     Output PDF filename.
     * @param var_index    Variable index (default 0).
     */
    void plot_detector_ratios(const PROconfig &config, std::vector<TH1D> data_hists,  std::vector<TH1D> cv_hists, std::optional<PROerrorbar> errband, std::vector<TH1D> bf_hists, std::optional<PROerrorbar> posterrband, TH2D &pre_corr, TH2D &post_corr, std::string filename, int var_index = 0);

    /**
     * @brief Produce a stacked spectrum plot for all channels.
     * @param filename     Output filename (ROOT or PDF).
     * @param config       Analysis configuration.
     * @param cv           Optional CV prediction spectrum.
     * @param best_fit     Optional best-fit prediction spectrum.
     * @param data         Optional observed data spectrum.
     * @param errband      Optional pre-fit error band.
     * @param posterrband  Optional post-fit error band.
     * @param texts        Vector of TPaveText annotation boxes to overlay.
     * @param bounds       Axis range settings.
     * @param opt          Bitmask of PlotOptions flags.
     * @param var_index    Variable index (default 0).
     * @param ratio_bool   If true, add a ratio panel.
     * @param plot_channel_ratios   If true, plot the ratios across different channels.
     * @param skip_stack_subchannels  Optional global subchannel indices to omit from the
     *        CV stack and legend (used by --bkg-subtract; their contents are expected to
     *        already be zero in `cv`).
     */
    std::map<std::string, TObject *> plot_channels(const std::string &filename, const PROconfig &config, std::optional<PROspec> cv, std::optional<PROspec> best_fit, std::optional<PROdata> data, std::optional<PROerrorbar> errband, std::optional<PROerrorbar> posterrband, std::vector<TPaveText> &texts, const PlotBounds &bounds, PlotOptions opt = PlotOptions::Default, int var_index = 0, bool ratio_bool = false, bool plot_channel_ratios = false, const std::vector<size_t> *skip_stack_subchannels = nullptr, PROmetric *chi_metric = nullptr, const PROspec *chi_spec = nullptr);

    /**
     * @brief Return global subchannel indices whose `m_fullnames[i]` contains `pattern` as a substring.
     * @details Matches PROsyst's wildcard convention — substring match used by
     * CreateFlatMatrix in src/PROsyst.cxx. Useful for picking out a set of
     * "background" subchannels by name (e.g. "numu_bkg" matches every
     * detector's *_numu_bkg subchannel). Empty pattern returns an empty list.
     * @param config   Analysis configuration (uses config.m_fullnames).
     * @param pattern  Substring to match against each full subchannel name.
     * @return Vector of global subchannel indices matching the pattern; empty if none.
     */
    std::vector<size_t> find_subchannels_by_pattern(const PROconfig &config,
                                                    const std::string &pattern);

    /**
     * @brief Build a full-bin 0/1 indicator vector for the bins owned by
     * `matched_subchannel_indices`.
     * @details The returned vector has size config.m_num_variable_bins_total[var_index],
     * with 1 in every bin belonging to a matched subchannel and 0 elsewhere. Variable
     * index controls bin-start lookup via config.GetGlobalVariableBinStart.
     * @param config                       Analysis configuration.
     * @param matched_subchannel_indices   Global subchannel indices to mark.
     * @param var_index                    Variable index for bin-range lookup.
     * @return Full-bin 0/1 indicator vector.
     */
    Eigen::VectorXf build_subchannel_bin_mask(const PROconfig &config,
                                              const std::vector<size_t> &matched_subchannel_indices,
                                              int var_index);

    /**
     * @brief Build a full-bin vector that copies `spec`'s values only in the bins
     * owned by `matched_subchannel_indices`, zero elsewhere.
     * @details Thin wrapper over build_subchannel_bin_mask: returns
     * mask.cwiseProduct(spec.Spec()). Used by the --bkg-subtract plot path to mask
     * out only the bkg subchannel bins on the full-bin PROspec.
     * @param config                       Analysis configuration.
     * @param spec                         Source full-bin spectrum.
     * @param matched_subchannel_indices   Global subchannel indices to retain.
     * @param var_index                    Variable index for bin-range lookup.
     * @return Full-bin vector with spec's values in the matched subchannels' bins, 0 elsewhere.
     */
    Eigen::VectorXf build_subchannel_mask_spec(const PROconfig &config,
                                               const PROspec &spec,
                                               const std::vector<size_t> &matched_subchannel_indices,
                                               int var_index);

    /**
     * @brief Return a map of subchannel-name to 1D ROOT histogram from a PROspec.
     * @param spec       Input spectrum.
     * @param inconfig   Analysis configuration.
     * @param scale      If true, divide by bin width.
     * @param var_index  Variable index.
     * @return Map from subchannel full name to unique TH1D.
     */
    std::map<std::string, std::unique_ptr<TH1D>> getCV1DHists(const PROspec & spec, const PROconfig& inconfig, bool scale = false, int var_index = 0);

    /**
     * @brief Return a map of subchannel-name to 2D ROOT histogram from a PROspec.
     * @param spec       Input spectrum.
     * @param inconfig   Analysis configuration.
     * @param scale      If true, divide by bin area.
     * @param var_index  Variable index.
     * @return Map from subchannel full name to unique TH2D.
     */
    std::map<std::string, std::unique_ptr<TH2D>> getCV2DHists(const PROspec & spec, const PROconfig& inconfig, bool scale = false, int var_index = 0);

    /**
     * @brief Return per-systematic covariance and correlation matrix TH2D histograms.
     * @param syst    The PROsyst containing all systematics.
     * @param config  Analysis configuration.
     * @param cv      CV spectrum used to convert fractional to absolute covariance.
     * @return Map from systematic name to unique TH2D.
     */
    std::map<std::string, std::unique_ptr<TH2D>> covarianceTH2D(const PROsyst &syst, const PROconfig &config, const PROspec &cv);

    /**
     * @brief Return TGraph pairs (CV ± 1 sigma) for all spline systematics.
     * @param systs   The PROsyst containing all splines.
     * @param config  Analysis configuration.
     * @return Map from spline name to a vector of (down, up) TGraph pairs per bin.
     */
    std::map<std::string, std::vector<std::pair<std::unique_ptr<TGraph>,std::unique_ptr<TGraph>>>> getSplineGraphs(const PROsyst &systs, const PROconfig &config);

    /**
     * @brief Compute a pre-fit error band from systematic throws.
     * @param config      Analysis configuration.
     * @param prop        MC event store.
     * @param syst        Systematic object.
     * @param model       Physics model.
     * @param cv_spec     CV predicted spectrum.
     * @param cvparams    CV physics parameter vector.
     * @param other_index Variable index.
     * @param nthrows     Number of systematic throws (default 2500).
     * @param shape_norm  Area-normalised plots: rescale every throw per channel onto the CV's
     *                    channel integral, so the band carries shape uncertainty only.
     * @return PROerrorbar with asymmetric per-bin uncertainties. Every field (error_up/down,
     *         error_point, center_shift AND covariance) is in RAW collapsed counts; bin-width
     *         and area-normalisation conversion happens at draw time inside plot_channels
     *         (drawnUnitConversion), so all consumers see one unit.
     */
    PROerrorbar getErrorBand(const PROconfig &config, const PROpeller &prop, const PROsyst &syst, const PROmodel &model, const PROspec &cv_spec, const Eigen::VectorXf &cvparams, int other_index=0, size_t nthrows=2500, bool shape_norm=false);

    /**
     * @brief Statistical variance C used to condition the covariance systematics on data.
     * @details The fit metric's own (PROmetric::GetStatVariances: neyman the data, pearson the
     * prediction, CNP the blend) when @p var_index is its fitting variable; otherwise, or with
     * no metric, the Neyman convention (the data). Bins with C <= 0 do not constrain.
     */
    inline Eigen::VectorXf conditioningStatVariances(const PROmetric *metric, const PROconfig &config, int var_index, const Eigen::VectorXf &collapsed_prediction, const Eigen::VectorXf &data_spec, const Eigen::VectorXf &param) {
        if(metric && var_index == (int)config.i_prime)
            return metric->GetStatVariances(collapsed_prediction, data_spec, param);
        return data_spec;
    }

    /**
     * @brief Off-diagonal-aware statistical covariance among @p contrib, or empty when diagonal.
     * @details Shared events of overlapping analyses (PROoverlap.h) correlate the
     * statistical term; the metric returns the exact matrix its chi2 uses (PROmetric::
     * GetStatCovariance). Empty for no overlap, a non-fit variable or no metric: callers keep
     * their diagonal algebra (conditioningStatVariances).
     */
    inline Eigen::MatrixXd conditioningStatCovariance(const PROmetric *metric, const PROconfig &config, int var_index, const Eigen::VectorXf &data_spec, const std::vector<int> &contrib) {
        if(!metric || var_index != (int)config.i_prime) return Eigen::MatrixXd();
        return metric->GetStatCovariance(data_spec, contrib).cast<double>();
    }

    /**
     * @brief Compute an error band analytically from the covariance-type systematics alone.
     * @details Exact replacement for getMCMCErrorBand when the sampling chain has zero
     * free parameters (no spline nuisances, or all of them --fix'd): the chain never
     * moves, so its band reduces to Gaussian throws of the collapsed scaled covariance
     * around a single spectrum, whose 16/84 quantiles are exactly ±sqrt(diag).  Symmetric
     * by construction; `covariance` is the collapsed scaled covariance itself.
     * @param config    Analysis configuration.
     * @param prop      MC event store.
     * @param syst      Systematic object (only covariance-type systs contribute).
     * @param model     Physics model.
     * @param params    Parameter vector at which to evaluate the spectrum (e.g. best fit).
     * @param var_index Variable index.
     * @return PROerrorbar with symmetric per-bin uncertainties and the bin covariance (raw counts, see getErrorBand).
     */
    /** @brief Analytic error band from the summed covariance (no MCMC). With an empty
     *  @p data_spec this is the prior band sqrt(diag(Sigma)) about the prediction. When a
     *  collapsed data spectrum is given, the band is the data-constrained posterior of the
     *  covariance systematics (Putnam SBN note Eqs. 7-8): center shifted by
     *  Sigma(C+Sigma)^-1 u and covariance Sigma - Sigma(C+Sigma)^-1 Sigma, restricted to
     *  active bins with C > 0, C = diag of @p metric's statistical variance
     *  (conditioningStatVariances; the data when @p metric is null), or the fit's full
     *  matrix for overlapping analyses (conditioningStatCovariance). Exact when the
     *  covariance systs are the only free parameters (the post-fit degenerate-chain path).
     *  @p shape_fit (shape-only fit, with data) conditions as the metric does: prediction
     *  rescaled onto the data, Sigma at that scale and projected onto shape before the
     *  conditioning. @p shape_norm (area-normalised display) projects the final band
     *  covariance onto shape (ShapeProjectorCollapsed). */
    PROerrorbar getCovarianceOnlyErrorBand(const PROconfig &config, const PROpeller &prop, const PROsyst &syst, const PROmodel &model, const Eigen::VectorXf &params, int var_index=0, const Eigen::VectorXf &data_spec = Eigen::VectorXf(), bool shape_norm=false, bool shape_fit=false, const PROmetric *metric = nullptr);

    /**
     * @brief Result of getErrorBandBkgSubtracted: a signal-only error band plus the
     * background pieces needed to correct the data points.
     * @details `band` follows getErrorBand's conventions (every field in raw collapsed
     * counts). The three bkg vectors are likewise unscaled counts because they feed
     * PROdata, which is width/area scaled later inside plot_channels.
     */
    struct PROsubtractedErrorBand {
        PROerrorbar band;                         ///< Signal-only band; error_point = (CV - bkg_CV), raw counts.
        Eigen::VectorXf bkg_cv_collapsed;         ///< Collapsed bkg CV, unscaled counts.
        Eigen::VectorXf bkg_sigma_collapsed;      ///< Per-bin sqrt(Var) of the bkg systematic throws, unscaled.
        Eigen::VectorXf bkg_mcstat_var_collapsed; ///< Collapsed sum of squared MC-stat errors in bkg bins, unscaled.
        PROsubtractedErrorBand(size_t n) : band(n), bkg_cv_collapsed(Eigen::VectorXf::Zero(n)),
            bkg_sigma_collapsed(Eigen::VectorXf::Zero(n)), bkg_mcstat_var_collapsed(Eigen::VectorXf::Zero(n)) {}
    };

    /**
     * @brief Background-subtracted pre-fit error band, publication convention.
     * @details Each of the nthrows (default 2500) systematic throws is split into signal and background
     * pieces (FillSystRandomThrowSplit) and the throw's OWN background is subtracted, so
     * background systematic variations cancel out of the band: the band shows
     * signal-only systematics around the subtracted CV. The background's per-bin
     * systematic sigma (from the same throws) and MC-stat variance are returned so the
     * caller can inflate the data errors to sqrt(N + sigma_bkg_syst^2 + sigma_bkg_MCstat^2).
     * Note: the signal-background systematic correlation is retained in the band (via the
     * per-throw cancellation) but discarded in the data error — inherent to this convention.
     * @param config          Analysis configuration.
     * @param prop            MC event store.
     * @param syst            Systematic object.
     * @param model           Physics model.
     * @param cv_spec         CV predicted spectrum (full binning, UNsubtracted).
     * @param cvparams        CV physics parameter vector.
     * @param bkg_subchannels Global subchannel indices to subtract (from find_subchannels_by_pattern).
     * @param other_index     Variable index.
     * @param nthrows         Number of systematic throws (default 2500).
     * @return PROsubtractedErrorBand (see struct docs).
     */
    PROsubtractedErrorBand getErrorBandBkgSubtracted(const PROconfig &config, const PROpeller &prop, const PROsyst &syst, const PROmodel &model, const PROspec &cv_spec, const Eigen::VectorXf &cvparams, const std::vector<size_t> &bkg_subchannels, int other_index=0, size_t nthrows=2500);

    /**
     * @brief Produce a bar chart showing fractional prior uncertainty per systematic.
     * @param config       Analysis configuration.
     * @param spec         CV spectrum used for fractional normalisation.
     * @param allsplinesyst PROsyst containing all spline systematics.
     * @param filename     Output filename.
     * @param var_index    Variable index (default 0).
     * @return 0 on success.
     */
    int plotPriorFractionalSystematicBreakdown(const PROconfig &config, const PROspec &spec, const PROsyst &allsplinesyst, std::string filename, int var_index = 0);

    /**
     * @brief Produce a ratio plot of prior fractional uncertainties across systematics.
     * @param config       Analysis configuration.
     * @param spec         CV spectrum.
     * @param allsplinesyst PROsyst containing all spline systematics.
     * @param filename     Output filename.
     * @param other_index  Variable index.
     * @return 0 on success.
     */
    int plotPriorFractionalSystematicRatios(const PROconfig &config, const PROspec &spec, const PROsyst &allsplinesyst, std::string filename, int other_index);
    int plotPriorFractionalSystematicChannelRatios(const PROconfig &config, const PROspec &spec, const PROsyst &allsplinesyst, std::string filename, int other_index);

    /**
     * @brief Produce a multi-page diagnostic PDF for every covariance_to_spline systematic.
     * @details For each parent systematic the PDF includes: a summary page, the original vs.
     * reconstructed fractional covariance with residual, the per-bin fractional uncertainty
     * (sqrt of the diagonal) original vs. reconstructed, the eigenvalue scree plot and the
     * cumulative variance, an eigenvector heatmap of the kept modes, per-knob bin-response
     * panels, per-knob CV ± 1σ bands, and an aggregate CV band built from the original
     * covariance vs. summed over the synthesized knobs.  Only writes the file if at least
     * one covariance_to_spline systematic was processed.
     * @param config    Analysis configuration.
     * @param cv        CV spectrum (used for the ±1σ band overlays).
     * @param syst      PROsyst whose cov2spline_debug_info map will be iterated.
     * @param filename  Output PDF path.
     * @param var_index Variable (binning) index.
     * @return 0 on success, 1 if there were no covariance_to_spline systematics.
     */
    int plotCov2SplineChecks(const PROconfig &config, const PROspec &cv, const PROsyst &syst, const std::string &filename, int var_index);

    /**
     * @brief Plot the data-constrained posterior pulls of the covariance-type systematics.
     * @details Covariance-type systematics are not fit parameters — they are marginalized
     * analytically in the chi^2 — but conditioning on data gives them a Gaussian posterior
     * (G. Putnam, "How to Obtain Pull Terms for Systematic Uncertainties Embedded in a
     * Covariance Matrix", SBN note, May 2026), the same conditional that shifts and shrinks
     * the post-fit error band. This draws that posterior, putting the covariance systematics
     * on equal footing with the spline pull plots. Two sections, each paginated with a
     * fixed number of entries per page so labels stay full-size (ROOT's TPDF hardcodes
     * A4 pages, so a single very wide canvas would shrink to an unreadable strip):
     * first the pull and posterior width of each SVD mode of the collapsed total
     * covariance (the modes have prior sigma = 1 by construction, so the values are already
     * in pre-fit sigma units; labeled by index and share of total variance, sorted
     * descending); then the per-bin conditional shift divided by the pre-fit bin
     * sigma, with the posterior/pre-fit width ratio as the bar height (bins outside the fit
     * — inactive, or zero statistical variance, i.e. zero data under neyman — are hatched).
     * Last come the per-systematic pages, the total covariance split back into its named
     * sources (PROsyst::CovarianceNames, mcstat included): the pull of each source's leading
     * eigenmode with its posterior width (the pull it would get as a floated knob when the
     * source is one mode, i.e. at least 90% of its variance; otherwise the share that mode
     * carries is printed at the bar, and below 50% (e.g. mcstat) the source is left off these
     * pages; positive raises the summed prediction), and each source's share
     * u^T W Sigma_i W u of the covariance pull chi^2 against its expectation tr(Sigma_i W).
     * Everything is evaluated analytically at the best fit, matching PROerrorbar::center_shift.
     * C is the fit metric's statistical variance (conditioningStatVariances), or its full
     * matrix for overlapping analyses (conditioningStatCovariance).
     * @param config     Analysis configuration.
     * @param prop       MC event store.
     * @param syst       Systematics (must have covariance-type entries to plot anything).
     * @param model      Physics model.
     * @param best_fit   Full best-fit parameter vector (physics then splines).
     * @param data_spec  Collapsed data spectrum for @p var_index.
     * @param filename   Output PDF path (multi-page).
     * @param var_index  Variable (binning) index.
     * @param drawn_objs Optional map to receive named clones of the drawn graphs for
     *                   persistence in the output ROOT file, plus the per-systematic TTree
     *                   "covsource_pulls".
     * @param metric     Fit metric supplying C; null = Neyman (the data).
     * @return 0 if the PDF was drawn, 1 if skipped (no covariance systematics, mismatched
     *         data, or nothing to constrain).
     */
    int plotCovariancePosteriorPulls(const PROconfig &config, const PROpeller &prop, const PROsyst &syst, const PROmodel &model, const Eigen::VectorXf &best_fit, const Eigen::VectorXf &data_spec, const std::string &filename, int var_index, std::map<std::string, TObject*> *drawn_objs = nullptr, bool shape_fit = false, const PROmetric *metric = nullptr);

    /**
     * @brief Compute a posterior error band using Markov Chain Monte Carlo sampling.
     * @details Runs spec.nchains() independent adaptive-Metropolis chains with target
     * Target{metric} from @p best_fit (runMetropolisChains: burn-in + kept steps each, in
     * parallel), the parameters in spec.fixed held. Each kept step gives a spectrum (a rejected
     * step reuses the previous one); asymmetric 1-sigma error bars are derived from the 16th and
     * 84th percentiles of the per-bin sample distributions. Posterior distributions for each
     * spline parameter and the per-bin histogram covariance are also accumulated. Samples are
     * merged in chain order, so the result does not depend on the thread count.
     * @tparam Target    Metropolis target density type (simple_target, prior_only_target).
     * @param spec       Chain settings: fixed parameters, proposal seed, burn-in, kept steps, seeds.
     * @param config     Analysis configuration.
     * @param prop       MC event store.
     * @param metric     The PROmetric providing access to model and systematics.
     * @param best_fit   Best-fit parameter vector (used as the starting point and as reference).
     * @param posteriors Output vector of TH1D histograms for each spline nuisance parameter.
     * @param post_covar Output post-fit parameter covariance matrix (splines only).
     * @param var_index  Variable index (default 0).
     * @param pbar       Optional progress bar, following chain 0 (spec.chainSteps(0) kept steps).
     * @param data_spec  Optional collapsed data spectrum. When empty (default), the band
     *                   includes prior throws of the covariance-type systematics. When given,
     *                   each MCMC sample instead receives the data-constrained posterior pull
     *                   of the covariance systematics (G. Putnam, "How to Obtain Pull Terms
     *                   for Systematic Uncertainties Embedded in a Covariance Matrix", SBN
     *                   note, May 2026), shrinking the post-fit band. C is @p metric's own
     *                   statistical variance (conditioningStatVariances), re-evaluated per
     *                   sample so pearson's prediction-valued C follows the chain (the full
     *                   matrix for overlapping analyses, conditioningStatCovariance). center_shift
     *                   then reports the ANALYTIC pull Sigma(C+Sigma)^-1 (d - cv) at the best
     *                   fit (exactly 0 for Asimov), not the sample median. Pass this only
     *                   for post-fit bands; the pre-fit/prior band must stay unconstrained.
     * @param shape_norm Area-normalised plots: every finished sample is renormalised per channel
     *                   onto the band centre's channel integral (display only). Independently,
     *                   when @p metric is shape-only and @p data_spec is given, the conditioning
     *                   itself follows the fit: best fit and samples rescaled onto the data and
     *                   the covariance projected onto shape (ShapeProjectorCollapsed).
     * @param chains_out Optional: receives every chain's kept steps (full parameter vectors).
     * @return PROerrorbar with per-bin asymmetric uncertainties and the histogram covariance.
     */
    template<class Target>
        PROerrorbar getMCMCErrorBand(const MCMCChainSpec &spec, const PROconfig &config, const PROpeller &prop, PROmetric &metric, const Eigen::VectorXf &best_fit, std::vector<TH1D> &posteriors, Eigen::MatrixXf &post_covar, Eigen::VectorXf &param_err_lo, Eigen::VectorXf &param_err_hi, int var_index=0, PROgressBar *pbar = nullptr, const Eigen::VectorXf &data_spec = Eigen::VectorXf(), bool shape_norm = false, std::vector<std::vector<Eigen::VectorXf>> *chains_out = nullptr) {
            for(size_t i = 0; i < metric.GetSysts().GetNSplines(); ++i)
                posteriors.emplace_back("", (";"+config.m_mcgen_variation_plotname_map.at(metric.GetSysts().spline_names[i])).c_str(), 60, -3, 3);

            Eigen::VectorXf cv = FillSpectra(config, prop, metric.GetSysts(), metric.GetModel(), best_fit, true, var_index).Spec();

            // The data constraint only makes sense in this variable's collapsed
            // space; a mismatched spectrum (e.g. from another variable) would
            // index out of range below. Ignore it loudly rather than crash.
            bool use_data = data_spec.size() != 0;
            if(use_data && (size_t)data_spec.size() != config.m_num_variable_bins_total_collapsed[var_index]) {
                log<LOG_ERROR>(L"%1% || data_spec has %2% bins but variable %3% has %4% collapsed bins; ignoring the data constraint.") % __func__ % data_spec.size() % var_index % config.m_num_variable_bins_total_collapsed[var_index];
                use_data = false;
            }
            // Shape-only fit: condition exactly as the metric does — on the prediction
            // rescaled onto the data per channel, with the covariance taken at that scale
            // and projected onto shape (residual d - r*P, not d - P).
            const bool shape_fit = metric.ShapeOnly() && use_data;
            if(shape_fit) cv = ShapeRescaleToData(config, cv, data_spec, var_index);

            for (int i = 0; i < cv.size(); ++i) {
                if (cv(i) <= 0.0f) {
                    cv(i) = 1e-6f; // Floor zero-count / inactive subchannels
                }
            }

            Eigen::VectorXf cv_coll = CollapseMatrix(config, cv);
            const Eigen::Index nbins = cv_coll.size();
            Eigen::MatrixXf L;
            if(metric.GetSysts().GetNCovar() > 0) L = metric.GetSysts().DecomposeFractionalCovariance(config, cv);
            else L = Eigen::MatrixXf::Zero(config.m_num_variable_bins_total_collapsed[var_index], config.m_num_variable_bins_total_collapsed[var_index]);
            if(shape_fit) L = Eigen::MatrixXf(ShapeProjectorCollapsed(config, cv_coll, var_index) * L);
            // Collapsed (and under a shape-only fit rescaled) sample spectrum from an uncollapsed
            // binned prediction. Reads shared const state only, so every chain's thread can call it.
            auto sample_from_full = [&](const Eigen::VectorXf &full) {
                Eigen::VectorXf s = CollapseMatrix(config, full);
                if(shape_fit) s = s.cwiseProduct(ChannelNormFactors(config, s, data_spec, var_index));
                return s;
            };
            auto fill_spec = [&](const Eigen::VectorXf &value) {
                return sample_from_full(FillSpectra(config, prop, metric.GetSysts(), metric.GetModel(), value, true,var_index).Spec());
            };
            // Area-normalised display: every finished sample is renormalised per channel
            // onto the band centre's totals, so the band carries shape uncertainty only.
            auto display = [&](const Eigen::VectorXf &s) {
                return shape_norm ? Eigen::VectorXf(s.cwiseProduct(ChannelNormFactors(config, s, cv_coll, var_index))) : s;
            };

            // One spectrum per kept step; a rejected step repeats the previous point and its spectrum.
            const size_t nchains = std::max<size_t>(1, spec.nchains());
            std::vector<std::vector<Eigen::VectorXf>> chain_specs(nchains);
            for(size_t c = 0; c < nchains; ++c) chain_specs[c].reserve(spec.chainSteps(c));
            // An accepted step was just evaluated by the chain's metric: reuse that prediction
            // (fitting variable only; the metric predicts nothing else).
            MCMCChainSpec run_spec = spec;
            run_spec.remember_spectrum = var_index == (int)config.i_prime;
            std::vector<size_t> n_reused(nchains, 0), n_filled(nchains, 0);
            std::vector<MCMCChainOut> chains = runMetropolisChains<Target>(metric, best_fit, run_spec,
                [&](size_t c, const Eigen::VectorXf &value, bool moved, PROmetric &chain_metric) {
                    std::vector<Eigen::VectorXf> &cs = chain_specs[c];
                    if(!moved && !cs.empty()) {
                        cs.push_back(cs.back());
                        return;
                    }
                    const Eigen::VectorXf *full = run_spec.remember_spectrum ? chain_metric.LastSpectrum(value) : nullptr;
                    cs.push_back(full ? sample_from_full(*full) : fill_spec(value));
                    ++(full ? n_reused : n_filled)[c];
                }, pbar);
            log<LOG_INFO>(L"%1% || Moved steps: %2% spectra reused from the metric, %3% recomputed.") % __func__
                % std::accumulate(n_reused.begin(), n_reused.end(), (size_t)0) % std::accumulate(n_filled.begin(), n_filled.end(), (size_t)0);

            std::vector<Eigen::VectorXf> specs, values;
            size_t naccept = 0, nsteps_total = 0;
            for(size_t c = 0; c < nchains; ++c) {
                for(auto &sp : chain_specs[c]) specs.push_back(std::move(sp));
                if(chains_out) chains_out->push_back(chains[c].values);
                for(auto &v : chains[c].values) values.push_back(std::move(v));
                naccept += chains[c].naccept;
                nsteps_total += chains[c].nsteps;
            }
            chain_specs.clear();
            chains.clear();
            const size_t nsteps = specs.size();
            if(nsteps == 0) throw std::runtime_error("getMCMCErrorBand: the chains kept no samples (MCMC-Iterations = 0?)");

            const int nspline = metric.GetSysts().GetNSplines();
            const int nphys = metric.GetModel().nparams;
            const Eigen::VectorXf splines_bf = best_fit.segment(nphys, nspline);
            std::vector<std::vector<float>> param_samples(nspline, std::vector<float>(nsteps));
            Eigen::MatrixXf spline_diff(nspline, (Eigen::Index)nsteps);
            for(size_t ai = 0; ai < nsteps; ++ai) {
                for(int i = 0; i < nspline; ++i) {
                    posteriors[i].Fill(values[ai](i+nphys));
                    param_samples[i][ai] = values[ai](i+nphys);
                }
                spline_diff.col((Eigen::Index)ai) = values[ai].segment(nphys, nspline) - splines_bf;
            }
            post_covar = Eigen::MatrixXf::Zero(nspline, nspline);
            post_covar.selfadjointView<Eigen::Lower>().rankUpdate(spline_diff);
            post_covar = Eigen::MatrixXf(post_covar.selfadjointView<Eigen::Lower>()) / (float)nsteps;

            std::normal_distribution<float> nd;
            // MAP-consistent covariance pull: Sigma(C+Sigma)^-1 (d - cv_bf) at the
            // best fit, matching the analytic getCovarianceOnlyErrorBand (exactly 0
            // for Asimov). The sample median is NOT used for center_shift — it
            // carries the posterior-median-vs-MAP offset plus MCMC noise.
            Eigen::VectorXf analytic_shift = Eigen::VectorXf::Zero(nbins);
            if (!use_data) {
                // Prior covariance throws, drawn in sample order from the global stream.
                Eigen::VectorXf throws(nbins);
                for(size_t ai = 0; ai < nsteps; ++ai) {
                    for(Eigen::Index i = 0; i < nbins; ++i) throws(i) = nd(PROseed::global_rng);
                    specs[ai] = display(specs[ai] + L*throws);
                }
            } else {
                // Constrained posterior pull for covariance-type systematics,
               // the collapsed systematic covariance is
                // Sigma = L*L^T (L = U*sqrt(S) from DecomposeFractionalCovariance)
                // and the spectrum shift is L*alpha (matchs the note's R = L^T)
                // Keep this algebra in sync with plotCovariancePosteriorPulls
                // (PROplot.cxx), which re-derives the same conditional to plot
                // the mode pulls.
            
                // C is the fit metric's statistical variance; only the bins the fit used
                // (active, C > 0) constrain, so PROjector-masked bins (and zero-data bins
                // under neyman) never pull on alpha.
                const Eigen::VectorXf stat_bf = conditioningStatVariances(&metric, config, var_index, cv_coll, data_spec, best_fit);
                std::vector<int> contrib;
                for(int i = 0; i < data_spec.size(); ++i)
                    if(config.IsBinActive(var_index, i) && stat_bf(i) > 0)
                        contrib.push_back(i);

                std::vector<int> modes;
                for(int j = 0; j < L.cols(); ++j)
                    if(L.col(j).squaredNorm() > 0) modes.push_back(j);

                if(!contrib.empty() && !modes.empty()) {
                    const size_t k = modes.size(), nb = contrib.size();
                    Eigen::MatrixXd L_shift(L.rows(), k);
                    for(size_t j = 0; j < k; ++j)
                        L_shift.col(j) = L.col(modes[j]).cast<double>();
                    Eigen::MatrixXd L_red(nb, k);
                    for(size_t i = 0; i < nb; ++i)
                        L_red.row(i) = L_shift.row(contrib[i]);

                    // A sample's C <= 0 drops that bin, as it would in the metric.
                    auto inv_stat = [&](const Eigen::VectorXf &stat) {
                        Eigen::VectorXd c_inv(nb);
                        for(size_t i = 0; i < nb; ++i)
                            c_inv(i) = stat(contrib[i]) > 0 ? 1.0 / stat(contrib[i]) : 0.0;
                        return c_inv;
                    };
                    // Statistical overlap: a full C (neyman only, so constant along the chain,
                    // one run below). Its precision W then replaces diag(c_inv) throughout.
                    const Eigen::MatrixXd C_full = conditioningStatCovariance(&metric, config, var_index, data_spec, contrib);
                    const Eigen::MatrixXd W = C_full.size() ? OverlapStatPrecision(C_full) : Eigen::MatrixXd();
                    auto factorise = [&](const Eigen::VectorXd &c_inv) {
                        Eigen::MatrixXd inner;
                        if(W.size()) inner = Eigen::MatrixXd::Identity(k, k) + L_red.transpose() * W * L_red;
                        else         inner = Eigen::MatrixXd::Identity(k, k) + L_red.transpose() * c_inv.asDiagonal() * L_red;
                        Eigen::LLT<Eigen::MatrixXd> llt(inner);
                        if(llt.info() != Eigen::Success) {
                            // inner is PD by construction. any failures here are float math noise from L. Clamp eigenvalues and retry.
                            log<LOG_WARNING>(L"%1% || LLT of posterior pull matrix failed; clamping eigenvalues.") % __func__;
                            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(inner);
                            inner = es.eigenvectors()
                                  * es.eigenvalues().cwiseMax(1e-12).asDiagonal()
                                  * es.eigenvectors().transpose();
                            llt.compute(inner);
                        }
                        return llt;
                    };

                    // Conditional pull at the best fit: L*alpha_min(d - cv) equals
                    // Sigma[:,contrib] (C+Sigma)^-1 (d - cv) by the push-through identity.
                    {
                        const Eigen::VectorXd c_inv = inv_stat(stat_bf);
                        const Eigen::LLT<Eigen::MatrixXd> llt = factorise(c_inv);
                        Eigen::VectorXd u_bf(nb);
                        for(size_t i = 0; i < nb; ++i)
                            u_bf(i) = data_spec(contrib[i]) - cv_coll(contrib[i]);
                        const Eigen::VectorXd cinv_u_bf = W.size() ? Eigen::VectorXd(W * u_bf) : Eigen::VectorXd(c_inv.asDiagonal() * u_bf);
                        analytic_shift = (L_shift * llt.solve(L_red.transpose() * cinv_u_bf)).cast<float>();
                    }

                    // Each sample's alpha ~ N(alpha_min, inner^-1): alpha_min + U^-1 g with
                    // inner = U^T U. All throws g first, in sample order from the global stream.
                    Eigen::MatrixXd throws_k(k, (Eigen::Index)nsteps);
                    for(size_t ai = 0; ai < nsteps; ++ai)
                        for(size_t i = 0; i < k; ++i)
                            throws_k((Eigen::Index)i, (Eigen::Index)ai) = nd(PROseed::global_rng);

                    // Samples sharing C share the factorisation: consecutive runs (pearson, CNP: one
                    // per accepted step; neyman: one run), cut into blocks solved in parallel.
                    struct Block { size_t begin, end, run; };
                    constexpr size_t kMaxBlock = 512;
                    std::vector<Eigen::VectorXd> run_cinv;
                    std::vector<Block> blocks;
                    for(size_t ai = 0; ai < nsteps; ++ai) {
                        Eigen::VectorXd c_inv = inv_stat(conditioningStatVariances(&metric, config, var_index, specs[ai], data_spec, values[ai]));
                        if(run_cinv.empty() || c_inv != run_cinv.back()) {
                            run_cinv.push_back(std::move(c_inv));
                            blocks.push_back({ai, ai + 1, run_cinv.size() - 1});
                        } else if(blocks.back().end - blocks.back().begin >= kMaxBlock) {
                            blocks.push_back({ai, ai + 1, run_cinv.size() - 1});
                        } else {
                            blocks.back().end = ai + 1;
                        }
                    }
                    parallel_for(blocks.size(), spec.nthreads, [&](size_t bi) {
                        const Block &blk = blocks[bi];
                        const Eigen::VectorXd &c_inv = run_cinv[blk.run];
                        const Eigen::LLT<Eigen::MatrixXd> llt = factorise(c_inv);
                        const Eigen::Index m = (Eigen::Index)(blk.end - blk.begin);
                        Eigen::MatrixXd weighted_residual(nb, m);
                        if(W.size()) {
                            for(Eigen::Index j = 0; j < m; ++j)
                                for(size_t i = 0; i < nb; ++i)
                                    weighted_residual((Eigen::Index)i, j) = data_spec(contrib[i]) - specs[blk.begin + j](contrib[i]);
                            weighted_residual = W * weighted_residual;
                        } else {
                            for(Eigen::Index j = 0; j < m; ++j)
                                for(size_t i = 0; i < nb; ++i)
                                    weighted_residual((Eigen::Index)i, j) = c_inv(i) * (data_spec(contrib[i]) - specs[blk.begin + j](contrib[i]));
                        }
                        Eigen::MatrixXd alpha_hat = llt.solve(L_red.transpose() * weighted_residual);
                        alpha_hat += llt.matrixU().solve(throws_k.middleCols((Eigen::Index)blk.begin, m));
                        const Eigen::MatrixXf shift = (L_shift * alpha_hat).cast<float>();
                        for(Eigen::Index j = 0; j < m; ++j)
                            specs[blk.begin + j] = display(specs[blk.begin + j] + shift.col(j));
                    });
                } else {
                    // Nothing to constrain.
                    for(size_t ai = 0; ai < nsteps; ++ai) specs[ai] = display(specs[ai]);
                }
            }

            // Band covariance about the sample MEAN, not the best-fit CV: the data-pull
            // displacement lives in center_shift, and projected band widths built from this
            // covariance must not absorb it. Matches the analytic getCovarianceOnlyErrorBand.
            Eigen::MatrixXf hist_diff(nbins, (Eigen::Index)nsteps);
            for(size_t ai = 0; ai < nsteps; ++ai) hist_diff.col((Eigen::Index)ai) = specs[ai] - cv_coll;
            const Eigen::VectorXf hist_diff_mean = hist_diff.rowwise().sum() / (float)nsteps;
            Eigen::MatrixXf post_hist_covar = Eigen::MatrixXf::Zero(nbins, nbins);
            post_hist_covar.selfadjointView<Eigen::Lower>().rankUpdate(hist_diff);
            hist_diff.resize(0, 0);
            post_hist_covar = Eigen::MatrixXf(post_hist_covar.selfadjointView<Eigen::Lower>()) / (float)nsteps;
            post_hist_covar -= hist_diff_mean * hist_diff_mean.transpose();

            // Order statistic at index n of v (same value as sorting v first).
            auto order_stat = [](std::vector<float> &v, size_t n) {
                std::nth_element(v.begin(), v.begin() + n, v.end());
                return v[n];
            };
            param_err_lo = Eigen::VectorXf::Zero(nspline);
            param_err_hi = Eigen::VectorXf::Zero(nspline);
            for(int i = 0; i < nspline; ++i) {
                auto &v = param_samples[i];
                float bf_val = best_fit(nphys + i);
                param_err_lo(i) = std::abs(bf_val - order_stat(v, int(0.160f * v.size())));
                param_err_hi(i) = std::abs(order_stat(v, int(0.840f * v.size())) - bf_val);
            }
            log<LOG_INFO>(L"%1% || Acceptance rate %2% (%3% chain(s), %4% kept samples)") % __func__ % ((float)naccept / nsteps_total) % nchains % nsteps;

            cv = CollapseMatrix(config, cv);
            PROerrorbar ebar(cv.size());
            ebar.constrained = use_data;
            for(int i = 0; i < cv.size(); ++i) {
                std::vector<float> binconts(specs.size());
                for(size_t j = 0; j < specs.size(); ++j) {
                    binconts[j] = specs[j](i);
                }
                // Percentile widths about the sample MEDIAN, not cv: for the
                // data-constrained band the sample cloud is pulled toward the
                // data, and |quantile - cv| would fold a thin displaced band
                // into a fat one straddling the best fit. The displacement is
                // reported separately in center_shift; error_point stays the
                // best-fit spectrum (plot code uses it for unit conversion).
                // Raw counts throughout (see getErrorBand); unit conversion is done at draw time.
                float med = order_stat(binconts, int(0.500*specs.size()));
                float ehi = (order_stat(binconts, int(0.840*specs.size())) - med);
                float elo = (med - order_stat(binconts, int(0.160*specs.size())));
                ebar.error_up(i) =  ehi;
                ebar.error_down(i) =  elo;
                ebar.error_point(i) = cv(i);
                ebar.center_shift(i) = use_data ? analytic_shift(i)
                                                : (med - cv(i));
                log<LOG_INFO>(L"%1% || ErrorBand bin %2% %3% %4% %5% shift %6%") % __func__ % i % cv(i) % ehi % elo % ebar.center_shift(i);
            }
            ebar.covariance = post_hist_covar;

            // =========================================================================
            //  DIAGNOSTIC SANITY CHECK LOOP
            // =========================================================================
            log<LOG_INFO>(L"%1% || Running pre-return sanity checks on PROerrorbar...") % __func__;

            for (int i = 0; i < ebar.error_point.size(); ++i) {
                float pt  = ebar.error_point(i);
                float eup = ebar.error_up(i);
                float elo = ebar.error_down(i);

                if (std::isnan(pt) || std::isinf(pt)) {
                    log<LOG_ERROR>(L"%1% || CRITICAL ERROR: error_point bin %2% is invalid (value: %3%)") % __func__ % i % pt;
                    throw std::runtime_error("PROerrorbar error_point contains NaN or Inf at bin " + std::to_string(i));
                }
                if (std::isnan(eup) || std::isinf(eup)) {
                    log<LOG_ERROR>(L"%1% || CRITICAL ERROR: error_up bin %2% is invalid (value: %3%)") % __func__ % i % eup;
                    throw std::runtime_error("PROerrorbar error_up contains NaN or Inf at bin " + std::to_string(i));
                }
                if (std::isnan(elo) || std::isinf(elo)) {
                    log<LOG_ERROR>(L"%1% || CRITICAL ERROR: error_down bin %2% is invalid (value: %3%)") % __func__ % i % elo;
                    throw std::runtime_error("PROerrorbar error_down contains NaN or Inf at bin " + std::to_string(i));
                }
                float shf = ebar.center_shift(i);
                if (std::isnan(shf) || std::isinf(shf)) {
                    log<LOG_ERROR>(L"%1% || CRITICAL ERROR: center_shift bin %2% is invalid (value: %3%)") % __func__ % i % shf;
                    throw std::runtime_error("PROerrorbar center_shift contains NaN or Inf at bin " + std::to_string(i));
                }
            }

            // Check covariance matrix dimensions and values
            if (ebar.covariance.rows() != cv.size() || ebar.covariance.cols() != cv.size()) {
                log<LOG_ERROR>(L"%1% || CRITICAL ERROR: Covariance matrix dimension mismatch! Expected (%2%x%3%), got (%4%x%5%)") 
                    % __func__ % cv.size() % cv.size() % ebar.covariance.rows() % ebar.covariance.cols();
                throw std::runtime_error("PROerrorbar covariance matrix dimension mismatch!");
            }

            for (int r = 0; r < ebar.covariance.rows(); ++r) {
                for (int c = 0; c < ebar.covariance.cols(); ++c) {
                    float val = ebar.covariance(r, c);
                    if (std::isnan(val) || std::isinf(val)) {
                        log<LOG_ERROR>(L"%1% || CRITICAL ERROR: Covariance matrix element (%2%, %3%) is invalid (value: %4%)") 
                            % __func__ % r % c % val;
                        throw std::runtime_error("PROerrorbar covariance contains NaN or Inf at (" + std::to_string(r) + ", " + std::to_string(c) + ")");
                    }
                }
            }

            log<LOG_INFO>(L"%1% || Sanity check passed successfully!") % __func__;
            // =========================================================================


            return ebar;
        }

    /**
     * @brief Produce a 1-sigma summary plot from MCMC results only (no profile scan).
     * @details Mirrors the post-MCMC pieces of PROfile::Plot's "_1sigma_detailed.pdf":
     * a gray ±1 prior band, blue post-fit MCMC bars centered on @p best_fit (widths
     * from @p param_err_lo / @p param_err_hi), red squares for the global best-fit, and
     * orange diamonds for any injected truth values. Intended to be called between the
     * MCMC error-band step and the (slow) profile scan.
     * @param filename     Output prefix; final file is @p filename + "_1sigmaMCMC.pdf".
     * @param config       Analysis configuration (used for parameter pretty names).
     * @param systs        PROsyst (provides spline names and count).
     * @param model        Physics model.
     * @param best_fit     Best-fit parameter vector (length nphys + nspline).
     * @param param_err_lo Per-spline lower 1σ from MCMC quantiles (length nspline).
     * @param param_err_hi Per-spline upper 1σ from MCMC quantiles (length nspline).
     * @param with_osc     If true, also plot physics parameters; if false, splines only.
     * @param true_params  Optional injected truth values.
     */
    void plot_mcmc_1sigma(const std::string &filename, const PROconfig &config, const PROsyst &systs, const PROmodel &model, const Eigen::VectorXf &best_fit, const Eigen::VectorXf &param_err_lo, const Eigen::VectorXf &param_err_hi, bool with_osc = false, const Eigen::VectorXf &true_params = Eigen::VectorXf());

    /**
     * @brief Publication-style vertical pull plot of the NUISANCE (spline) parameters
     * from the profile scan.
     * @details One compact row per spline on a single tall page: pretty plotname on the
     * y axis, black dot at the (possibly scan-updated) global best fit with asymmetric
     * horizontal 1σ bars whose endpoints are the Δχ²=1 crossings of that parameter's
     * profile curve (PROfile::values1_down / values1_up). Grey ±1 prior band, dashed
     * zero line, dotted ±1 guides, alternating row shading, and a right-hand numeric
     * column "bf +ehi/-elo". Canvas height scales with the number of splines; error
     * bars past the (±5-clamped) symmetric x-range get an off-scale arrow. Physics
     * parameters are never drawn. Call it twice to get both orderings.
     * @param filename     Output prefix; final file is @p filename +
     *                     "_vertical_pullordered.pdf" (sort_by_pull) or
     *                     "_vertical_xmlorder.pdf".
     * @param config       Analysis configuration (spline pretty names).
     * @param systs        PROsyst (spline names and count).
     * @param model        Physics model (only nparams is used, for the offset).
     * @param best_fit     FULL best-fit vector (nphys + nspline when with_osc) — pass
     *                     it AFTER any newglob adoption so the dots sit at the
     *                     genuinely lowest minimum found.
     * @param values1_down PROfile absolute lower 1σ crossing per parameter, full-length
     *                     ([physics..., splines...] when with_osc).
     * @param values1_up   PROfile absolute upper 1σ crossing per parameter, ditto.
     * @param with_osc     True when the profile vectors carry physics entries first
     *                     (they are skipped, never plotted).
     * @param sort_by_pull False: spline_names (XML) order. True: sorted by |best fit|
     *                     descending, largest pull at the TOP of the page.
     */
    void plot_profile_vertical_pulls(const std::string &filename, const PROconfig &config, const PROsyst &systs, const PROmodel &model, const Eigen::VectorXf &best_fit, const std::vector<float> &values1_down, const std::vector<float> &values1_up, bool with_osc, bool sort_by_pull);

};

#endif
