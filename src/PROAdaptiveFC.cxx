/**
 * @file PROAdaptiveFC.cxx
 * @brief Adaptive Feldman-Cousins pipeline — top-level mode dispatcher.
 *
 * run_adaptive_fc() routes each AdaptiveFCMode (build-mesh, init-bank,
 * print-bank, asimov, brazil) to the pipeline stages implemented in the
 * sibling translation units:
 *   - src/PROAdaptiveFCmesh.cxx  — throws, Wilks AMR prepass, meta-mesh
 *   - src/PROAdaptiveFCbank.cxx  — serialisation, PE worker/scheduler,
 *                                  asimov observables, classification
 *   - src/PROAdaptiveFCplot.cxx  — ROOT PDF / artifact output
 * Cross-TU internals are declared in inc/PROAdaptiveFCinternal.h
 * (namespace PROfit::afc). The AMR per-point fit body and the mesh drawing
 * are shared with PROsurf via inc/PROmeshEval.h and inc/PROmeshPlot.h.
 */
#include "PROAdaptiveFC.h"
#include "PROAdaptiveFCinternal.h"

#include "PROlog.h"
#include "PROmodel.h"
#include "PROspec.h"
#include "PROcess.h"
#include "PROtocall.h"
#include "MurmurHash3.h"

#include <Eigen/Eigen>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace PROfit {

using namespace afc;

// ====================================================================
//  Helpers — axis name → parameter/spline index resolution.
// ====================================================================

// An axis name the user typed must exist; the unmatched built-in default
// (sinsq2thmm, absent from most models) keeps its historic fallback.
static std::optional<size_t> resolve_axis_index(const std::string &name, bool explicit_name,
                                                const PROmodel &model,
                                                const PROsyst  &systs,
                                                const PROconfig &config,
                                                size_t fallback)
{
    if (auto idx = ResolveParamIndex(name, model, systs, config)) return idx;
    if (explicit_name) {
        log<LOG_ERROR>(L"%1% || axis variable '%2%' is neither a physics parameter nor a spline.")
            % __func__ % name.c_str();
        return std::nullopt;
    }
    log<LOG_WARNING>(L"%1% || resolve_axis_index: axis variable '%2%' not found; falling back to %3%.")
        % __func__ % name.c_str() % fallback;
    return fallback;
}

// What a freq-cls bank's toys depend on beyond the config, model, metric and
// --shapeonly recorded separately: the null point, every pinned physics value,
// the axes, binned vs event-by-event, the covariance options, and the systematics
// actually in the fit (--syst-list / --exclude-systs / --projector change them).
// profile_per_fit (profiled parameters refitted per dataset) adds a marker, so
// pinned-mode artifacts keep their fingerprint and the two never mix.
static uint64_t cls_setup_fingerprint(const Eigen::VectorXf &null_phys,
                                      const Eigen::VectorXf &pin_val,
                                      size_t xaxis_idx, size_t yaxis_idx,
                                      bool binned,
                                      const PROconfig::CovarianceOptions &cov,
                                      const PROsyst &systs,
                                      const std::string &mcstat_name,
                                      bool profile_per_fit)
{
    std::vector<float> buf;
    buf.push_back((float)null_phys.size());
    buf.insert(buf.end(), null_phys.data(), null_phys.data() + null_phys.size());
    buf.insert(buf.end(), pin_val.data(), pin_val.data() + pin_val.size());
    buf.push_back((float)xaxis_idx);
    buf.push_back((float)yaxis_idx);
    buf.push_back(binned ? 1.0f : 0.0f);
    buf.push_back(cov.fixed() ? 1.0f : 0.0f);
    buf.push_back(cov.lndet ? 1.0f : 0.0f);
    buf.insert(buf.end(), cov.reference.begin(), cov.reference.end());
    buf.insert(buf.end(), systs.spline_priors.data(), systs.spline_priors.data() + systs.spline_priors.size());
    buf.insert(buf.end(), systs.spline_centers.data(), systs.spline_centers.data() + systs.spline_centers.size());
    if (systs.has_external_prior_cov)
        buf.insert(buf.end(), systs.external_prior_cov.data(), systs.external_prior_cov.data() + systs.external_prior_cov.size());
    if (profile_per_fit) buf.push_back(-1.0f);
    uint64_t h[2] = {0, 0};
    MurmurHash3_x64_128(buf.data(), (int)(buf.size() * sizeof(float)), 0xC15u, h);
    // Names, not covariance values: spline_to_covariance matrices come from random throws.
    std::string names;
    for (const auto &n : systs.spline_names) names += n + '\n';
    names += "|covariance|";
    for (const auto &n : systs.covar_names) names += n + '\n';
    names += systs.HasSyst(mcstat_name) ? "|mcstat" : "|no-mcstat";
    uint64_t hn[2] = {0, 0};
    MurmurHash3_x64_128(names.data(), (int)names.size(), 0xC15u, hn);
    return h[0] ^ h[1] ^ (hn[0] * 0x9E3779B97F4A7C15ULL) ^ hn[1];
}

// ====================================================================
//  Section 5b — Brazil throw aggregation (shared by brazil / brazil-cleanup)
// ====================================================================

namespace {
    /// Everything derived from (bank, archive) by re-classification:
    /// per-throw verdicts, the closed-contour filter decisions, and the
    /// per-cell inclusion fractions over kept throws.
    struct BrazilAggregation {
        std::vector<std::vector<std::vector<uint8_t>>> per_throw_verdicts; ///< [t][cl][cell]
        std::vector<std::vector<uint8_t>> throw_kept;                      ///< [cl][t]
        std::vector<std::vector<float>>   inclusion_frac;                  ///< [cl][cell]
        std::vector<int> n_kept_per_cl;
        std::vector<int> n_dropped_per_cl;
    };
    constexpr float kUndecidedSentinel = -1.0f;
}

// Re-classify every archived throw against the bank, apply the
// closed-contour filter, and aggregate per-cell inclusion fractions over
// kept throws. Pure function of (bank, archive, cl_targets, min_pes) — no
// RNG, no fits — used by --mode brazil (band outputs) and
// --mode brazil-cleanup (contour-targeted mesh refinement).
//
// Details preserved from the original in-line brazil implementation:
//  * `included` and `decidable` are tracked separately per throw so the
//    aggregation can distinguish "throw said outside" from "bank too sparse
//    to say" — treating undecidable as "outside" paints a phantom band ring
//    at the AMR refined↔baseline boundary.
//  * crit_dchi2/decidable depend only on the bank, so they are computed ONCE
//    (one sort per cell, compute_bank_crits) and each throw reduces to a
//    comparison; throws are classified in parallel (no RNG, disjoint writes
//    — bitwise deterministic for any thread count).
//  * Closed-contour filter: the band represents the spread of *exclusion
//    boundaries*; a throw whose allowed region is a closed island (the
//    bottom-left no-oscillation corner itself excluded) answers a different
//    question and is dropped for that CL. Decidability of the corner cell
//    depends only on its PE count, so the filter is fully active or — bank
//    too sparse there — fully inactive with a warning.
static BrazilAggregation aggregate_brazil_throws(
    const PEBank &bank,
    const BrazilArchive &arc,
    const std::vector<float> &cl_targets,
    int min_pes,
    int nthreads)
{
    const int n_total = (int)arc.per_throw_dchi2.size();
    const int n_cells = bank.n_cells;
    const int n_cl    = (int)cl_targets.size();

    BrazilAggregation agg;
    agg.per_throw_verdicts.assign(
        (size_t)n_total,
        std::vector<std::vector<uint8_t>>(
            (size_t)n_cl, std::vector<uint8_t>((size_t)n_cells, 0)));
    std::vector<std::vector<std::vector<uint8_t>>> per_throw_decidable(
        (size_t)n_total,
        std::vector<std::vector<uint8_t>>(
            (size_t)n_cl, std::vector<uint8_t>((size_t)n_cells, 0)));
    {
        const auto bank_crits = compute_bank_crits(bank, cl_targets, min_pes);
        std::atomic<int> next_throw{0};
        auto classify_worker = [&]() {
            while (true) {
                const int t = next_throw.fetch_add(1);
                if (t >= n_total) break;
                const auto &dchi2 = arc.per_throw_dchi2[(size_t)t];
                for (int k = 0; k < n_cl; ++k) {
                    for (int c = 0; c < n_cells; ++c) {
                        const auto &v = bank_crits[(size_t)k][(size_t)c];
                        per_throw_decidable[(size_t)t][(size_t)k][(size_t)c] = v.decidable ? 1 : 0;
                        agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)c] =
                            (v.decidable && dchi2[(size_t)c] <= v.crit_dchi2) ? 1 : 0;
                    }
                }
            }
        };
        const int n_workers = std::max(1, std::min(nthreads, n_total));
        std::vector<std::thread> pool;
        pool.reserve((size_t)n_workers);
        for (int i = 0; i < n_workers; ++i) pool.emplace_back(classify_worker);
        for (auto &th : pool) th.join();
    }

    // Closed-contour filter (see block comment above).
    int corner_cell = -1;
    for (int c = 0; c < n_cells; ++c) {
        if (bank.cell_i_bl[(size_t)c] == 0 && bank.cell_j_bl[(size_t)c] == 0) {
            corner_cell = c;
            break;
        }
    }
    agg.throw_kept.assign((size_t)n_cl, std::vector<uint8_t>((size_t)n_total, 1));
    agg.n_kept_per_cl.assign((size_t)n_cl, n_total);
    agg.n_dropped_per_cl.assign((size_t)n_cl, 0);
    if (corner_cell < 0) {
        log<LOG_WARNING>(L"%1% || brazil: no meta-cell anchored at grid corner (0,0); closed-contour filter inactive.")
            % __func__;
    } else if (n_total > 0 && n_cl > 0
               && !per_throw_decidable[0][0][(size_t)corner_cell]) {
        log<LOG_WARNING>(L"%1% || brazil: corner cell %2% is undecidable (< %3% PEs in bank); closed-contour filter inactive -- top up the bank to enable it.")
            % __func__ % corner_cell % min_pes;
    } else {
        for (int k = 0; k < n_cl; ++k) {
            for (int t = 0; t < n_total; ++t) {
                if (!agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)corner_cell]) {
                    agg.throw_kept[(size_t)k][(size_t)t] = 0;
                    ++agg.n_dropped_per_cl[(size_t)k];
                }
            }
            agg.n_kept_per_cl[(size_t)k] = n_total - agg.n_dropped_per_cl[(size_t)k];
            log<LOG_INFO>(L"%1% || brazil closed-contour filter CL=%2%: kept %3% / %4% throws (%5% dropped -- corner excluded, closed allowed contour).")
                % __func__ % cl_targets[(size_t)k]
                % agg.n_kept_per_cl[(size_t)k] % n_total % agg.n_dropped_per_cl[(size_t)k];
            if (agg.n_kept_per_cl[(size_t)k] == 0) {
                log<LOG_WARNING>(L"%1% || brazil: ALL %2% throws dropped at CL=%3% -- the band for this CL will be empty.")
                    % __func__ % n_total % cl_targets[(size_t)k];
            }
        }
    }

    // Aggregate inclusion fractions across kept throws only. Sentinel:
    // inclusion_frac < 0 marks a cell where no kept throw was ever decidable;
    // build_inclusion_th2d skips such cells from the IDW interpolation.
    agg.inclusion_frac.assign(
        (size_t)n_cl, std::vector<float>((size_t)n_cells, kUndecidedSentinel));
    int total_undecidable_cells = 0;
    for (int k = 0; k < n_cl; ++k) {
        int undecidable_this_cl = 0;
        for (int c = 0; c < n_cells; ++c) {
            int n_in = 0, n_decided = 0;
            for (int t = 0; t < n_total; ++t) {
                if (!agg.throw_kept[(size_t)k][(size_t)t]) continue;
                if (per_throw_decidable[(size_t)t][(size_t)k][(size_t)c]) {
                    ++n_decided;
                    if (agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)c]) ++n_in;
                }
            }
            if (n_decided > 0) {
                agg.inclusion_frac[(size_t)k][(size_t)c] = (float)n_in / (float)n_decided;
            } else {
                agg.inclusion_frac[(size_t)k][(size_t)c] = kUndecidedSentinel;
                ++undecidable_this_cl;
            }
        }
        log<LOG_INFO>(L"%1% || brazil aggregation CL=%2%: %3% / %4% cells undecidable (bank too sparse).")
            % __func__ % cl_targets[(size_t)k] % undecidable_this_cl % n_cells;
        total_undecidable_cells += undecidable_this_cl;
    }
    if (total_undecidable_cells > 0) {
        log<LOG_INFO>(L"%1% || brazil: %2% undecidable (cell, CL) entries skipped from IDW interpolation; "
                      L"deep-basin / sparse-bank regions are filled by neighbouring decided cells.")
            % __func__ % total_undecidable_cells;
    }
    return agg;
}

// freq-cls counterpart of aggregate_brazil_throws: every archived null throw is
// classified with CLs = p1/p0 at its own statistic, p1 from the cell's bank and p0
// from the whole null archive, so the inclusion fraction of a cell is the fraction
// of 3nu experiments that do NOT exclude it. There is no closed-contour filter:
// CLs never excludes where the experiment has no sensitivity.
static BrazilAggregation aggregate_cls_throws(
    const PEBank &bank,
    const BrazilArchive &arc,
    const std::vector<float> &cl_targets,
    int min_alt,
    int min_null,
    int nthreads)
{
    const int n_total = (int)arc.per_throw_dchi2.size();
    const int n_cells = bank.n_cells;
    const int n_cl    = (int)cl_targets.size();

    BrazilAggregation agg;
    agg.per_throw_verdicts.assign(
        (size_t)n_total,
        std::vector<std::vector<uint8_t>>((size_t)n_cl, std::vector<uint8_t>((size_t)n_cells, 0)));
    const ClsTables tables = build_cls_tables(bank, &arc);
    std::vector<uint8_t> decidable((size_t)n_cells, 0);
    for (int c = 0; c < n_cells; ++c)
        decidable[(size_t)c] = (int)tables.alt[(size_t)c].size() >= min_alt
                            && (int)tables.null[(size_t)c].size() >= min_null;

    // [t][cl][cell]: 1 where the throw's verdict is decided (see cls_verdict), 2 where the
    // throw was not evaluated at the cell (--cell-list, NaN in the archive).
    std::vector<std::vector<std::vector<uint8_t>>> decided(
        (size_t)n_total,
        std::vector<std::vector<uint8_t>>((size_t)n_cl, std::vector<uint8_t>((size_t)n_cells, 0)));
    std::atomic<int> next_throw{0};
    auto worker = [&]() {
        while (true) {
            const int t = next_throw.fetch_add(1);
            if (t >= n_total) break;
            const auto &dchi2 = arc.per_throw_dchi2[(size_t)t];
            for (int c = 0; c < n_cells; ++c) {
                if (!decidable[(size_t)c]) continue;
                if (!std::isfinite(dchi2[(size_t)c])) {
                    for (int k = 0; k < n_cl; ++k) decided[(size_t)t][(size_t)k][(size_t)c] = 2;
                    continue;
                }
                const ClsValue v = cls_at(tables, c, dchi2[(size_t)c], min_alt, min_null);
                for (int k = 0; k < n_cl; ++k) {
                    const int verdict = cls_verdict(v, cl_targets[(size_t)k]);
                    agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)c] = verdict == 1 ? 0 : 1;
                    decided[(size_t)t][(size_t)k][(size_t)c] = verdict >= 0 ? 1 : 0;
                }
            }
        }
    };
    const int n_workers = std::max(1, std::min(nthreads, n_total));
    std::vector<std::thread> pool;
    for (int i = 0; i < n_workers; ++i) pool.emplace_back(worker);
    for (auto &th : pool) th.join();

    agg.throw_kept.assign((size_t)n_cl, std::vector<uint8_t>((size_t)n_total, 1));
    agg.n_kept_per_cl.assign((size_t)n_cl, n_total);
    agg.n_dropped_per_cl.assign((size_t)n_cl, 0);
    agg.inclusion_frac.assign((size_t)n_cl, std::vector<float>((size_t)n_cells, kUndecidedSentinel));
    const int n_undecidable = n_cells - (int)std::count(decidable.begin(), decidable.end(), (uint8_t)1);
    // A throw whose verdict at a cell is undecidable is left out of that cell's fraction.
    int n_undecided_verdicts = 0;
    // A throw not evaluated at a cell takes the verdict the evaluated throws there agree on
    // (--cell-list leaves out only cells where they all agree); counted when they do not.
    int64_t n_filled = 0;
    int n_mixed_cells = 0;
    float max_minority = 0.0f;
    for (int k = 0; k < n_cl; ++k) {
        for (int c = 0; c < n_cells; ++c) {
            if (!decidable[(size_t)c] || n_total == 0) continue;
            int n_in = 0, n_dec = 0, n_skipped = 0;
            for (int t = 0; t < n_total; ++t) {
                const uint8_t d = decided[(size_t)t][(size_t)k][(size_t)c];
                if (d == 2) { ++n_skipped; continue; }
                if (!d) { ++n_undecided_verdicts; continue; }
                ++n_dec;
                n_in += agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)c];
            }
            if (n_skipped > 0 && n_dec > 0) {
                const uint8_t majority = 2 * n_in >= n_dec ? 1 : 0;
                const int minority = majority ? n_dec - n_in : n_in;
                if (minority > 0) {
                    ++n_mixed_cells;
                    max_minority = std::max(max_minority, (float)minority / (float)n_dec);
                }
                for (int t = 0; t < n_total; ++t)
                    if (decided[(size_t)t][(size_t)k][(size_t)c] == 2) agg.per_throw_verdicts[(size_t)t][(size_t)k][(size_t)c] = majority;
                n_in += majority * n_skipped;
                n_dec += n_skipped;
                n_filled += n_skipped;
            } else if (n_skipped > 0) {
                n_undecided_verdicts += n_skipped;
            }
            if (n_dec > 0) agg.inclusion_frac[(size_t)k][(size_t)c] = (float)n_in / (float)n_dec;
        }
    }
    if (n_filled > 0)
        log<LOG_INFO>(L"%1% || freq-cls band: %2% (throw, cell, CL) verdicts of throws not evaluated at the cell "
                      L"(--cell-list) take the verdict of the throws evaluated there.") % __func__ % (long long)n_filled;
    if (n_mixed_cells > 0)
        log<LOG_WARNING>(L"%1% || freq-cls band: at %2% (cell, CL) the throws evaluated there disagree (largest minority "
                         L"%3%), yet other throws skipped the cell: those took the majority verdict. Add those cells to "
                         L"the --cell-list (or use --cell-list auto).") % __func__ % n_mixed_cells % max_minority;
    if (n_undecided_verdicts > 0)
        log<LOG_INFO>(L"%1% || freq-cls band: %2% (throw, cell, CL) verdicts undecidable (beyond every 4nu toy with "
                      L"too few toys to exclude) and left out of their cell's fraction.")
            % __func__ % n_undecided_verdicts;
    log<LOG_INFO>(L"%1% || freq-cls band: %2% null throws, %3% / %4% cells undecidable (fewer than %5% bank toys "
                  L"or %6% null throws).")
        % __func__ % n_total % n_undecidable % n_cells % min_alt % min_null;
    return agg;
}

// Band PDF + ROOT artifacts from an aggregated (bank, archive) pair —
// the shared output tail of --mode brazil and --mode merge-brazil.
static void emit_brazil_outputs(
    const PEBank &bank,
    const std::string &bank_in,
    const BrazilArchive &arc,
    const BrazilAggregation &agg,
    const AdaptiveFCConfig &acfg,
    const PROmodel &model,
    size_t xaxis_idx, size_t yaxis_idx,
    const Eigen::VectorXf &fakeDataParams)
{
    const bool cls = acfg.statistic == AFCStatistic::CLs;
    const std::string brazil_pdf  = acfg.output_tag + (cls ? "_cls_band.pdf" : "_brazil_band.pdf");
    const std::string brazil_root = acfg.output_tag + (cls ? "_cls_band.root" : "_brazil.root");
    const bool xlog_axis = (xaxis_idx < model.is_log10.size()) ? model.is_log10[xaxis_idx] : acfg.logx;
    const bool ylog_axis = (yaxis_idx < model.is_log10.size()) ? model.is_log10[yaxis_idx] : acfg.logy;
    const std::string xlabel = xaxis_idx < model.nparams
        ? model.pretty_param_names.at(xaxis_idx) : std::string("x");
    const std::string ylabel = yaxis_idx < model.nparams
        ? model.pretty_param_names.at(yaxis_idx) : std::string("y");
    const float truth_x_phys = xlog_axis
        ? std::pow(10.0f, fakeDataParams((int)xaxis_idx))
        : fakeDataParams((int)xaxis_idx);
    const float truth_y_phys = ylog_axis
        ? std::pow(10.0f, fakeDataParams((int)yaxis_idx))
        : fakeDataParams((int)yaxis_idx);

    // A CLs band is the expectation under the null: there is no injected truth to mark.
    plot_brazil_band_pdf(bank, agg.inclusion_frac, acfg.cl_targets, brazil_pdf, bank_in,
                          xlabel, ylabel, acfg.logx, acfg.logy,
                          xlog_axis, ylog_axis,
                          /*draw_truth_marker=*/ !cls,
                          truth_x_phys, truth_y_phys,
                          agg.n_kept_per_cl, agg.n_dropped_per_cl,
                          acfg.band_flag, nullptr, cls);

    save_brazil_root(bank, agg.per_throw_verdicts, arc.per_throw_dchi2,
                      arc.per_throw_global_chi2, agg.inclusion_frac, agg.throw_kept,
                      acfg.cl_targets, brazil_root, xlog_axis, ylog_axis);
}

// ====================================================================
//  Section 6 — run_adaptive_fc (top-level dispatcher)
// ====================================================================

AdaptiveFCResult run_adaptive_fc(
    const PROconfig &config,
    const PROpeller &prop,
    const PROsyst   &systs,
    const PROfitterConfig &fitconfig,
    PROseed         &proseed,
    const Eigen::VectorXf &fakeDataParams,
    const PROdata   &data,
    const AdaptiveFCConfig &acfg,
    int nthreads,
    MultiPROgressBar &progress)
{
    AdaptiveFCResult res;

    log<LOG_INFO>(L"%1% || mode=%2%, throws=%3%, p_thresh=%4%, baseline_level=%5%, "
                  L"prepass=%6%x%7%/levels=%8%, stat_only=%9%.")
        % __func__ % (int)acfg.mode % acfg.n_throws % acfg.p_thresh % acfg.baseline_level
        % acfg.prepass_amr_initial_x % acfg.prepass_amr_initial_y % acfg.prepass_amr_levels
        % (int)acfg.stat_only_throws;

    std::unique_ptr<PROmodel> model = get_model_from_string(config, prop);

    // The fresh model carries the XML bounds; restore the setup chain's physics
    // pins (--fix / --syst-only) so every fit below honours them.
    if (acfg.phys_lb.size() == (Eigen::Index)model->nparams && acfg.phys_ub.size() == (Eigen::Index)model->nparams) {
        model->lb = acfg.phys_lb;
        model->ub = acfg.phys_ub;
    }

    // Resolve axis names → indices using the same lookup the surface command uses.
    const auto xaxis_opt = resolve_axis_index(acfg.xvar, acfg.xvar_explicit, *model, systs, config, 1);
    const auto yaxis_opt = resolve_axis_index(acfg.yvar, acfg.yvar_explicit, *model, systs, config, 0);
    if (!xaxis_opt || !yaxis_opt) {
        res.ok = false;
        return res;
    }
    const size_t xaxis_idx = *xaxis_opt;
    const size_t yaxis_idx = *yaxis_opt;
    log<LOG_INFO>(L"%1% || resolved xvar='%2%' -> idx=%3%; yvar='%4%' -> idx=%5%.")
        % __func__ % acfg.xvar.c_str() % (int)xaxis_idx % acfg.yvar.c_str() % (int)yaxis_idx;

    // --profile-params: non-axis physics profiled with the NOvA construction.
    std::vector<int> profile_idx;
    for (const auto &name : acfg.profile_params) {
        const auto idx = ResolveParamIndex(name, *model, systs, config);
        if (!idx || *idx >= model->nparams || *idx == xaxis_idx || *idx == yaxis_idx) {
            log<LOG_ERROR>(L"%1% || --profile-params: '%2%' is not a non-axis physics parameter of %3%.")
                % __func__ % name.c_str() % config.m_model_tag.c_str();
            res.ok = false;
            return res;
        }
        if (model->lb(*idx) == model->ub(*idx)) {
            log<LOG_WARNING>(L"%1% || --profile-params: %2% is --fix'd, so it stays pinned.") % __func__ % name.c_str();
            continue;
        }
        if (std::find(profile_idx.begin(), profile_idx.end(), (int)*idx) == profile_idx.end())
            profile_idx.push_back((int)*idx);
    }
    std::sort(profile_idx.begin(), profile_idx.end());
    if (!profile_idx.empty() && acfg.legacy_nuisance_pin) {
        log<LOG_ERROR>(L"%1% || --profile-params and --legacy-nuisance-pin are contradictory.") % __func__;
        res.ok = false;
        return res;
    }
    const NuisanceSpec spec = make_nuisance_spec(*model, profile_idx);
    // What a bank built by this run is for; classification modes require the bank to match.
    ProfileManifest run_manifest;
    if (!profile_idx.empty()) {
        run_manifest.truth_source = (uint8_t)TruthSource::ConditionalFit;
        run_manifest.profile_idx  = profile_idx;
        run_manifest.data_fp      = DataFingerprint(data);
        run_manifest.config_hash  = config.hash;
        run_manifest.model_tag    = config.m_model_tag;
        run_manifest.chi2         = acfg.chi2;
        run_manifest.shape_only   = acfg.shape_only ? 1 : 0;
    }
    // Toys thrown with the MC statistical overlap are a different distribution (any truth source).
    if (prop.overlap) run_manifest.overlap_fp = OverlapFingerprint(*prop.overlap);

    // freq-cls: H1 = (cell, pinned physics) and H0 = the null. Artifacts get their
    // own file names, so one -o can hold an FC and a CLs construction on the same
    // mesh. --profile-params: each profiled parameter is fitted to the dataset once
    // per cell (the bank's cell_truth_phys), where that cell's toys are thrown, and
    // refitted in every fit at the cell (data, bank toys, null throws). With
    // --profile-mode pinned it is held at the dataset's fit instead (cls_spec).
    const bool cls = acfg.statistic == AFCStatistic::CLs;
    Eigen::VectorXf null_phys = model->default_val;
    const NuisanceSpec cls_spec = make_nuisance_spec(*model, {});
    const NuisanceSpec &cls_fit_spec = acfg.cls_profile_pinned ? cls_spec : spec;
    if (cls) {
        if (acfg.legacy_nuisance_pin) {
            log<LOG_ERROR>(L"%1% || freq-cls: --legacy-nuisance-pin does not apply; --fix or --profile-params every "
                           L"physics parameter that is not an axis.") % __func__;
            res.ok = false;
            return res;
        }
        for (const auto &[name, value] : acfg.cls_null_point) {
            const auto idx = ResolveParamIndex(name, *model, systs, config);
            if (!idx || *idx >= model->nparams) {
                log<LOG_ERROR>(L"%1% || --null: '%2%' is not a physics parameter of %3%.")
                    % __func__ % name.c_str() % config.m_model_tag.c_str();
                res.ok = false;
                return res;
            }
            if (model->is_log10[*idx] && !(value > 0.0f)) {
                log<LOG_ERROR>(L"%1% || --null: %2% is fitted in log10 and needs a positive value; leave it out to use "
                               L"the model default (%3%).")
                    % __func__ % name.c_str() % std::pow(10.0f, model->default_val(*idx));
                res.ok = false;
                return res;
            }
            null_phys(*idx) = model->is_log10[*idx] ? std::log10(value) : value;
        }
        std::string null_desc;
        for (size_t i = 0; i < model->nparams; ++i) {
            char val[32];
            std::snprintf(val, sizeof(val), "%.4g", model->is_log10[i] ? std::pow(10.0f, null_phys(i)) : null_phys(i));
            null_desc += (i ? ", " : "") + model->param_names[i] + " = " + val;
        }
        log<LOG_INFO>(L"%1% || freq-cls null hypothesis (physical units): %2%.") % __func__ % null_desc.c_str();
        run_manifest.statistic   = (uint8_t)AFCStatistic::CLs;
        run_manifest.config_hash = config.hash;
        run_manifest.model_tag   = config.m_model_tag;
        run_manifest.chi2        = acfg.chi2;
        run_manifest.shape_only  = acfg.shape_only ? 1 : 0;
        run_manifest.setup_fp    = cls_setup_fingerprint(null_phys, spec.pin_val, xaxis_idx, yaxis_idx,
                                                         acfg.binned, config.m_covariance_options, systs,
                                                         config.m_mcstat_systname,
                                                         spec.active() && !acfg.cls_profile_pinned);
    }
    // Toy truth of the CLs null throws: the null physics, splines as for the data.
    Eigen::VectorXf null_params = fakeDataParams;
    if (null_params.size() >= (Eigen::Index)model->nparams) null_params.head(model->nparams) = null_phys;
    const std::string bank_file   = acfg.output_tag + (cls ? "_cls_bank.bin"  : "_bank.bin");
    const std::string throws_file = acfg.output_tag + (cls ? "_cls_null.bin"  : "_brazil.bin");
    const std::string band_root   = acfg.output_tag + (cls ? "_cls_band.root" : "_brazil.root");
    const std::string bank_stem   = acfg.output_tag + (cls ? "_cls_bank"      : "_bank");
    const char *throws_mode = cls ? "null-throws" : "brazil";
    const int min_null = 10;
    auto profiled_columns = [&](const ProfileManifest &m) {
        std::vector<std::tuple<std::string, int, bool>> cols;
        for (int i : m.profile_idx)
            cols.emplace_back(model->param_names[(size_t)i], i, (bool)model->is_log10[(size_t)i]);
        return cols;
    };

    // Physics that is not an axis needs an explicit treatment in every fitting
    // mode: the bank and asimov pin it while the Wilks prepass profiles it, so
    // leaving it free silently mixes a 3D slice with a 2D profiled mesh.
    const bool fits_physics = acfg.mode == AdaptiveFCMode::BuildMesh || acfg.mode == AdaptiveFCMode::InitBank
                           || acfg.mode == AdaptiveFCMode::Asimov    || acfg.mode == AdaptiveFCMode::Brazil;
    if (fits_physics) {
        for (size_t i = 0; i < model->nparams; ++i) {
            if ((i == xaxis_idx || i == yaxis_idx) && model->lb(i) == model->ub(i)) {
                log<LOG_ERROR>(L"%1% || axis parameter %2% is --fix'd; it cannot be scanned.")
                    % __func__ % model->param_names[i].c_str();
                res.ok = false;
                return res;
            }
        }
        std::string loose;
        for (size_t i = 0; i < model->nparams; ++i)
            if (i != xaxis_idx && i != yaxis_idx && model->lb(i) < model->ub(i) && !spec.free_mask[i])
                loose += (loose.empty() ? "" : ", ") + model->param_names[i];
        if (cls && !loose.empty()) {
            log<LOG_ERROR>(L"%1% || physics parameter(s) %2% are neither axes, fixed nor profiled. Every freq-cls hypothesis "
                           L"is a fixed physics point: --fix them (at their CV), or --profile-params them (at the data's "
                           L"best fit in each cell, MicroBooNE's construction).")
                % __func__ % loose.c_str();
            res.ok = false;
            return res;
        }
        if (!loose.empty() && !acfg.legacy_nuisance_pin) {
            if (model->nparams > 2) {
                log<LOG_ERROR>(L"%1% || physics parameter(s) %2% are neither axes, fixed nor profiled. The bank would pin "
                               L"them at their default while the Wilks prepass profiles them, which is not a 2D "
                               L"construction. Profile them with --profile-params <name> (NOvA profile construction), "
                               L"pin them with --fix <name> (an FC slice at that value), or pass --legacy-nuisance-pin "
                               L"to reproduce the old behaviour.")
                    % __func__ % loose.c_str();
                res.ok = false;
                return res;
            }
            log<LOG_WARNING>(L"%1% || physics parameter(s) %2% are neither axes nor fixed: the bank pins them at their "
                             L"default while the Wilks prepass profiles them.")
                % __func__ % loose.c_str();
        }
    }

    // One map per profiled parameter of a per-cell physics vector (model space),
    // drawn in physical units: the bank's toy truths, or a dataset's conditional best fits.
    auto plot_profiled_maps = [&](const PEBank &bank, const std::vector<std::vector<float>> &cell_phys,
                                  const std::string &what, const std::string &file_stem) {
        const bool xlog_axis = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog_axis = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        const std::string xlabel = xaxis_idx < model->nparams ? model->pretty_param_names.at(xaxis_idx) : std::string("x");
        const std::string ylabel = yaxis_idx < model->nparams ? model->pretty_param_names.at(yaxis_idx) : std::string("y");
        for (int i : bank.manifest.profile_idx) {
            std::vector<float> vals((size_t)bank.n_cells, 0.0f);
            for (int c = 0; c < bank.n_cells; ++c) {
                if ((size_t)c >= cell_phys.size() || (size_t)i >= cell_phys[(size_t)c].size()) continue;
                const float v = cell_phys[(size_t)c][(size_t)i];
                vals[(size_t)c] = model->is_log10[(size_t)i] ? std::pow(10.0f, v) : v;
            }
            plot_cell_value_map_pdf(bank, vals, what + " of " + model->pretty_param_names[(size_t)i],
                                    acfg.output_tag + "_" + file_stem + "_" + model->param_names[(size_t)i] + ".pdf",
                                    xlabel, ylabel, model->pretty_param_names[(size_t)i],
                                    acfg.logx, acfg.logy, xlog_axis, ylog_axis);
        }
    };

    auto bank_cell_keys = [](const PEBank &bank) {
        std::vector<uint64_t> keys((size_t)bank.n_cells);
        for (int c = 0; c < bank.n_cells; ++c)
            keys[(size_t)c] = cell_footprint_key(bank.cell_i_bl[(size_t)c], bank.cell_j_bl[(size_t)c], bank.cell_step[(size_t)c]);
        return keys;
    };

    // A bank (or archive) must have been built with the same profiled
    // parameters, model, metric and config as this classification run.
    auto check_manifest = [&](const ProfileManifest &m, const std::string &what) -> bool {
        if (m.statistic != run_manifest.statistic) {
            auto name = [](uint8_t s) { return s == (uint8_t)AFCStatistic::CLs ? "freq-cls" : "fc-adaptive"; };
            log<LOG_ERROR>(L"%1% || %2% is a %3% artifact but this is a %4% run; their toys record different statistics.")
                % __func__ % what.c_str() % name(m.statistic) % name(run_manifest.statistic);
            return false;
        }
        if (m.cls() && (m.config_hash != run_manifest.config_hash || m.model_tag != run_manifest.model_tag
                        || m.chi2 != run_manifest.chi2 || m.shape_only != run_manifest.shape_only)) {
            log<LOG_ERROR>(L"%1% || %2% was built for another config, model, metric (-c) or --shapeonly setting.")
                % __func__ % what.c_str();
            return false;
        }
        if (m.cls() && m.setup_fp != run_manifest.setup_fp) {
            log<LOG_ERROR>(L"%1% || %2% was built for another null hypothesis (--null), physics --fix values, axes, "
                           L"--event-by-event setting, covariance mode (--fixed-cov / --lndet / --cov-reference), "
                           L"--profile-mode or systematic selection (--syst-list / --exclude-systs / --projector).")
                % __func__ % what.c_str();
            return false;
        }
        if (m.overlap_fp != run_manifest.overlap_fp) {
            const char *how = m.overlap_fp == 0 ? "without the MC statistical overlap this run uses"
                            : run_manifest.overlap_fp == 0 ? "with MC statistical overlap, which this run does not use"
                            : "with a different MC statistical overlap";
            log<LOG_ERROR>(L"%1% || %2% was thrown %3% (overlap_matching_vars); regenerate it.")
                % __func__ % what.c_str() % how;
            return false;
        }
        if (m.profile_idx != profile_idx) {
            log<LOG_ERROR>(L"%1% || %2% was built %3% profiled parameters than this run's --profile-params; "
                           L"pass the same --profile-params to every fc-adaptive stage.")
                % __func__ % what.c_str() % (m.profile_idx.empty() ? "with no" : "with other");
            return false;
        }
        if (m.profiled() && (m.config_hash != run_manifest.config_hash || m.model_tag != run_manifest.model_tag
                             || m.chi2 != run_manifest.chi2 || m.shape_only != run_manifest.shape_only)) {
            log<LOG_ERROR>(L"%1% || %2% was built for another config, model, metric or --shapeonly setting.")
                % __func__ % what.c_str();
            return false;
        }
        return true;
    };

    // ---- Mode: merge-mesh ---------------------------------------------------
    // Union-merge >= 2 mesh binaries (--merge-input, filenames or globs
    // expanded by the CLI) into <tag>_mesh.bin. No fitting; typical use is
    // combining meshes produced independently (e.g. grid jobs) before
    // merge-bank + init-bank top-up.
    if (acfg.mode == AdaptiveFCMode::MergeMesh) {
        if (acfg.merge_inputs.size() < 2) {
            log<LOG_ERROR>(L"%1% || merge-mesh: need >= 2 --merge-input mesh binaries, got %2%.")
                % __func__ % (int)acfg.merge_inputs.size();
            res.ok = false;
            return res;
        }
        std::vector<MetaMesh> inputs(acfg.merge_inputs.size());
        for (size_t m = 0; m < acfg.merge_inputs.size(); ++m) {
            if (!load_mesh(inputs[m], acfg.merge_inputs[m])) {
                log<LOG_ERROR>(L"%1% || merge-mesh: failed to load %2%.")
                    % __func__ % acfg.merge_inputs[m].c_str();
                res.ok = false;
                return res;
            }
            log<LOG_INFO>(L"%1% || merge-mesh input %2%: %3% (%4% cells, finest=%5%x%6%, max_levels=%7%).")
                % __func__ % (int)m % acfg.merge_inputs[m].c_str()
                % (int)inputs[m].cells.size() % inputs[m].finest_nx
                % inputs[m].finest_ny % inputs[m].max_levels;
        }
        const MetaMesh &mref = inputs.front();
        for (size_t m = 1; m < inputs.size(); ++m) {
            const MetaMesh &mm2 = inputs[m];
            if (mm2.finest_nx != mref.finest_nx || mm2.finest_ny != mref.finest_ny
                || mm2.x_lo != mref.x_lo || mm2.x_hi != mref.x_hi
                || mm2.y_lo != mref.y_lo || mm2.y_hi != mref.y_hi) {
                log<LOG_ERROR>(L"%1% || merge-mesh: %2% has an incompatible grid "
                               L"(finest %3%x%4% box [%5%,%6%]x[%7%,%8%] vs reference %9%x%10% [%11%,%12%]x[%13%,%14%]). "
                               L"Meshes must share finest resolution and bounds; refusing to merge.")
                    % __func__ % acfg.merge_inputs[m].c_str()
                    % mm2.finest_nx % mm2.finest_ny % mm2.x_lo % mm2.x_hi % mm2.y_lo % mm2.y_hi
                    % mref.finest_nx % mref.finest_ny % mref.x_lo % mref.x_hi % mref.y_lo % mref.y_hi;
                res.ok = false;
                return res;
            }
        }

        MetaMesh merged = merge_meta_meshes(inputs, acfg.baseline_level);
        if (merged.cells.empty()) {
            log<LOG_ERROR>(L"%1% || merge-mesh: merge failed (see errors above).") % __func__;
            res.ok = false;
            return res;
        }
        const std::string mesh_out = acfg.output_tag + "_mesh.bin";
        if (save_mesh(merged, mesh_out)) {
            log<LOG_INFO>(L"%1% || merge-mesh: wrote %2% (%3% cells). "
                          L"Next: --mode merge-bank with the input banks, then --mode init-bank to top up.")
                % __func__ % mesh_out.c_str() % (int)merged.cells.size();
        }
        res.n_meta_cells     = (int)merged.cells.size();
        res.n_baseline_cells = merged.n_baseline_cells;
        res.n_refined_cells  = merged.n_refined_cells;
        return res;
    }

    // ---- Mode: merge-bank ---------------------------------------------------
    // Harvest PEs from >= 1 bank binaries (--merge-input) onto this tag's
    // <tag>_mesh.bin (produced by merge-mesh). A PE is a Δχ² sample thrown at
    // a cell CENTER, so it is carried over only where a merged-mesh cell has
    // the exact same footprint (i_bl, j_bl, step) — same footprint ⇒ same
    // center ⇒ same truth point ⇒ poolable. PEs from cells that changed
    // refinement are unusable at the new centers and are dropped (reported).
    // Bitwise-identical PEs (same per-PE seed AND dchi2 — i.e. two banks
    // generated with the same --seed) are deduplicated: pooling correlated
    // duplicates would silently inflate the effective statistics.
    //
    // NOTE: mesh/bank binaries carry no XML/fit-config provenance, so this
    // CANNOT verify the input banks came from the same config, metric,
    // preset, and grad-mode. Pooling banks with mismatched fit settings
    // mixes different Δχ² distributions — that discipline is on the caller.
    if (acfg.mode == AdaptiveFCMode::MergeBank) {
        if (acfg.merge_inputs.empty()) {
            log<LOG_ERROR>(L"%1% || merge-bank: need >= 1 --merge-input bank binaries.") % __func__;
            res.ok = false;
            return res;
        }
        const std::string mesh_in = acfg.output_tag + "_mesh.bin";
        MetaMesh mm;
        if (!load_mesh(mm, mesh_in)) {
            log<LOG_ERROR>(L"%1% || merge-bank: required mesh artifact %2% not found. "
                           L"Run --mode merge-mesh (or build-mesh) first.")
                % __func__ % mesh_in.c_str();
            res.ok = false;
            return res;
        }

        const bool xlog = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        std::vector<float> cell_x_model, cell_y_model;
        compute_cell_centers(mm, xlog, ylog, cell_x_model, cell_y_model);

        PEBank bank;
        bank.finest_nx  = mm.finest_nx;
        bank.finest_ny  = mm.finest_ny;
        bank.max_levels = mm.max_levels;
        bank.x_lo = mm.x_lo; bank.x_hi = mm.x_hi;
        bank.y_lo = mm.y_lo; bank.y_hi = mm.y_hi;
        bank.n_cells = (int)mm.cells.size();
        bank.cell_center_x = cell_x_model;
        bank.cell_center_y = cell_y_model;
        bank.cell_pes.assign(mm.cells.size(), {});
        std::unordered_map<uint64_t, int> footprint_to_idx;
        footprint_to_idx.reserve(mm.cells.size());
        auto footprint_key = [](int i_bl, int j_bl, int step) -> uint64_t {
            return ((uint64_t)(uint32_t)i_bl << 42)
                 | ((uint64_t)(uint32_t)j_bl << 21)
                 |  (uint64_t)(uint32_t)step;
        };
        for (size_t c = 0; c < mm.cells.size(); ++c) {
            const auto &mc = mm.cells[c];
            bank.cell_i_bl.push_back(mc.i_bl);
            bank.cell_j_bl.push_back(mc.j_bl);
            bank.cell_step.push_back(mc.step);
            bank.cell_level.push_back(mc.level);
            footprint_to_idx[footprint_key(mc.i_bl, mc.j_bl, mc.step)] = (int)c;
        }

        // Per-cell dedupe keys: (PE seed, bit pattern of dchi2).
        std::vector<std::unordered_set<uint64_t>> seen(mm.cells.size());
        auto pe_key = [](const PEBankRecord &r) -> uint64_t {
            uint32_t bits;
            std::memcpy(&bits, &r.dchi2, sizeof(bits));
            return ((uint64_t)r.seed << 32) | (uint64_t)bits;
        };

        int64_t total_carried = 0, total_dups = 0, total_dropped = 0;
        bool first_input = true;
        for (const auto &path : acfg.merge_inputs) {
            PEBank in;
            if (!load_bank(in, path)) {
                log<LOG_ERROR>(L"%1% || merge-bank: failed to load %2%.") % __func__ % path.c_str();
                res.ok = false;
                return res;
            }
            // CLs toys pool only with toys of the same statistic and setup.
            if ((cls || in.manifest.cls()) && !check_manifest(in.manifest, path)) {
                res.ok = false;
                return res;
            }
            // Profile banks pool only with banks built for the same dataset and setup.
            if (first_input) {
                bank.manifest = in.manifest;
                if (bank.manifest.profiled()) bank.cell_truth_phys.assign(mm.cells.size(), {});
                first_input = false;
            } else if (in.manifest != bank.manifest) {
                log<LOG_ERROR>(L"%1% || merge-bank: %2% was built with a different profile manifest (profiled parameters, "
                               L"dataset, config, metric or statistical overlap) than %3%; refusing to merge.")
                    % __func__ % path.c_str() % acfg.merge_inputs.front().c_str();
                res.ok = false;
                return res;
            }
            if (in.finest_nx != mm.finest_nx || in.finest_ny != mm.finest_ny
                || in.x_lo != mm.x_lo || in.x_hi != mm.x_hi
                || in.y_lo != mm.y_lo || in.y_hi != mm.y_hi) {
                log<LOG_ERROR>(L"%1% || merge-bank: %2% has an incompatible grid footprint; refusing to merge.")
                    % __func__ % path.c_str();
                res.ok = false;
                return res;
            }
            int64_t carried = 0, dups = 0, dropped_pes = 0;
            int matched_cells = 0, dropped_cells = 0;
            for (int c = 0; c < in.n_cells; ++c) {
                const auto it = footprint_to_idx.find(
                    footprint_key(in.cell_i_bl[(size_t)c], in.cell_j_bl[(size_t)c],
                                  in.cell_step[(size_t)c]));
                const auto &pes = in.cell_pes[(size_t)c];
                if (it == footprint_to_idx.end()) {
                    ++dropped_cells;
                    dropped_pes += (int64_t)pes.size();
                    continue;
                }
                ++matched_cells;
                const int mi = it->second;
                if (bank.manifest.profiled() && (size_t)c < in.cell_truth_phys.size() && !in.cell_truth_phys[(size_t)c].empty()) {
                    auto &truth = bank.cell_truth_phys[(size_t)mi];
                    if (truth.empty()) {
                        truth = in.cell_truth_phys[(size_t)c];
                    } else if (truth != in.cell_truth_phys[(size_t)c]) {
                        log<LOG_ERROR>(L"%1% || merge-bank: cell (%2%,%3%,step %4%) has a different toy truth in %5%; "
                                       L"its PEs were thrown elsewhere. Build the truths once (init-bank --n-pe-min 0) and "
                                       L"share that bank with every job.")
                            % __func__ % in.cell_i_bl[(size_t)c] % in.cell_j_bl[(size_t)c] % in.cell_step[(size_t)c] % path.c_str();
                        res.ok = false;
                        return res;
                    }
                }
                for (const auto &pe : pes) {
                    if (seen[(size_t)mi].insert(pe_key(pe)).second) {
                        bank.cell_pes[(size_t)mi].push_back(pe);
                        ++carried;
                    } else {
                        ++dups;
                    }
                }
            }
            log<LOG_INFO>(L"%1% || merge-bank input %2%: cells matched=%3% dropped=%4%; "
                          L"PEs carried=%5%, duplicate-seed dropped=%6%, unmatched-cell dropped=%7%.")
                % __func__ % path.c_str() % matched_cells % dropped_cells
                % (long long)carried % (long long)dups % (long long)dropped_pes;
            if (dups > 0) {
                log<LOG_WARNING>(L"%1% || merge-bank: %2% bitwise-identical PEs dropped from %3% -- "
                                 L"input banks share RNG seeds. Generate grid banks with distinct --seed values.")
                    % __func__ % (long long)dups % path.c_str();
            }
            const long long n_in = (long long)(carried + dups + dropped_pes);
            if (n_in > 0 && (double)dropped_pes > 0.1 * (double)n_in) {
                log<LOG_WARNING>(L"%1% || merge-bank: %2% of %3% PEs in %4% (%5%%%) sit in cells this -o's mesh does not "
                                 L"have, and were dropped. Was the input built on another mesh? To keep toys from a "
                                 L"cleanup mesh, merge that mesh in first (merge-mesh --merge-input <old>_mesh.bin "
                                 L"<cleanup>_mesh.bin), then merge-bank.")
                    % __func__ % (long long)dropped_pes % n_in % path.c_str()
                    % (int)std::lround(100.0 * (double)dropped_pes / (double)n_in);
            }
            total_carried += carried; total_dups += dups; total_dropped += dropped_pes;
        }

        int empty_cells = 0;
        for (const auto &v : bank.cell_pes) if (v.empty()) ++empty_cells;
        const std::string bank_out = bank_file;
        if (save_bank(bank, bank_out)) {
            res.bank_path = bank_out;
            log<LOG_INFO>(L"%1% || merge-bank: wrote %2% -- %3% cells, %4% PEs carried "
                          L"(%5% duplicates + %6% unmatched dropped), %7% cells still empty. "
                          L"Next: --mode init-bank -o %8% to top up to criterion.")
                % __func__ % bank_out.c_str() % bank.n_cells % (long long)total_carried
                % (long long)total_dups % (long long)total_dropped % empty_cells
                % acfg.output_tag.c_str();
        }
        res.n_meta_cells = bank.n_cells;
        res.total_pes_generated = total_carried;
        res.mean_pes_per_cell = bank.n_cells > 0 ? (float)total_carried / (float)bank.n_cells : 0.0f;
        return res;
    }

    // ---- Mode: merge-brazil -------------------------------------------------
    // Union throws from >= 1 brazil archives (--merge-input) produced by
    // independent --mode brazil runs (e.g. grid jobs) into <tag>_brazil.bin,
    // then re-classify everything against this tag's <tag>_bank.bin and emit
    // the band PDF + ROOT — the same outputs as --mode brazil, with zero fits.
    //
    // Unlike merge-bank there is no per-cell harvesting: a throw is a full
    // per-cell dchi2 vector tied to the cell ORDERING of the mesh it was
    // computed on, so each input archive must match the current bank's
    // footprint (finest grid + n_cells) exactly or it is refused whole.
    //
    // Dedupe: the archive stores no per-throw RNG seed, but throws are driven
    // by PROseed::global_rng, so two runs launched with the same --seed
    // produce bitwise-identical observable rows. The dedupe key is therefore
    // the bitwise fingerprint of (global chi2, dchi2 vector) — hash plus an
    // exact byte compare on hash match — the direct analogue of merge-bank's
    // (seed, dchi2) key. Generate grid archives with distinct --seed values;
    // duplicates are dropped here with a warning.
    //
    // NOTE: like merge-bank, archives carry no XML/fit-config provenance, so
    // pooling throws from mismatched configs/metrics/presets is on the caller.
    if (acfg.mode == AdaptiveFCMode::MergeBrazil) {
        if (acfg.merge_inputs.empty()) {
            log<LOG_ERROR>(L"%1% || merge-brazil: need >= 1 --merge-input brazil archives.") % __func__;
            res.ok = false;
            return res;
        }
        const std::string bank_in    = bank_file;
        const std::string brazil_bin = throws_file;
        PEBank bank;
        if (!load_bank(bank, bank_in)) {
            log<LOG_ERROR>(L"%1% || merge-brazil: failed to load %2%. "
                           L"Run --mode merge-bank / init-bank (same -o) first.")
                % __func__ % bank_in.c_str();
            res.ok = false;
            return res;
        }
        if (cls && !check_manifest(bank.manifest, bank_in)) {
            res.ok = false;
            return res;
        }
        const int n_cells = bank.n_cells;

        // The output archive is built from the inputs ONLY (mirrors
        // merge-bank). If this tag already has an archive that isn't among
        // the inputs, its throws would be silently replaced — warn.
        {
            std::ifstream test(brazil_bin, std::ios::binary);
            if (test.is_open()
                && std::find(acfg.merge_inputs.begin(), acfg.merge_inputs.end(),
                             brazil_bin) == acfg.merge_inputs.end()) {
                log<LOG_WARNING>(L"%1% || merge-brazil: existing %2% is NOT among the --merge-input files and will be overwritten; "
                                 L"add it to --merge-input to keep its throws.")
                    % __func__ % brazil_bin.c_str();
            }
        }

        BrazilArchive merged;
        merged.finest_nx = bank.finest_nx;
        merged.finest_ny = bank.finest_ny;
        merged.n_cells   = n_cells;
        merged.manifest  = bank.manifest;
        if (cls) merged.cell_fp = CellFootprintHash(bank);

        // Dedupe: hash -> accepted throw indices with that hash; exact byte
        // compare on match so a hash collision can never drop a real throw.
        std::unordered_map<uint64_t, std::vector<size_t>> seen;
        auto throw_fingerprint = [](float global_chi2, const std::vector<float> &dchi2) -> uint64_t {
            uint64_t h[2] = {0, 0};
            MurmurHash3_x64_128(dchi2.data(), (int)(dchi2.size() * sizeof(float)),
                                BrazilArchive::MAGIC, h);
            uint32_t gbits;
            std::memcpy(&gbits, &global_chi2, sizeof(gbits));
            return h[0] ^ (h[1] << 1) ^ ((uint64_t)gbits * 0x9E3779B97F4A7C15ULL);
        };
        auto identical_throw = [&merged](size_t prev, float g, const std::vector<float> &d) -> bool {
            if (std::memcmp(&merged.per_throw_global_chi2[prev], &g, sizeof(float)) != 0)
                return false;
            const auto &pd = merged.per_throw_dchi2[prev];
            return pd.size() == d.size()
                && std::memcmp(pd.data(), d.data(), d.size() * sizeof(float)) == 0;
        };

        int64_t total_carried = 0, total_dups = 0;
        for (const auto &path : acfg.merge_inputs) {
            BrazilArchive in;
            if (!load_brazil_archive(in, path)) {
                log<LOG_ERROR>(L"%1% || merge-brazil: failed to load %2%.") % __func__ % path.c_str();
                res.ok = false;
                return res;
            }
            if (in.finest_nx != bank.finest_nx || in.finest_ny != bank.finest_ny
                || in.n_cells != n_cells
                || in.per_throw_global_chi2.size() != in.per_throw_dchi2.size()) {
                log<LOG_ERROR>(L"%1% || merge-brazil: %2% has an incompatible footprint "
                               L"(finest %3%x%4%, n_cells=%5% vs bank %6%x%7%, n_cells=%8%). "
                               L"Throws are tied to the mesh's cell set; refusing to merge.")
                    % __func__ % path.c_str()
                    % in.finest_nx % in.finest_ny % in.n_cells
                    % bank.finest_nx % bank.finest_ny % n_cells;
                res.ok = false;
                return res;
            }
            if (in.manifest != bank.manifest) {
                log<LOG_ERROR>(L"%1% || merge-brazil: %2% was thrown against a bank with a different profile manifest; refusing to merge.")
                    % __func__ % path.c_str();
                res.ok = false;
                return res;
            }
            if (cls && in.cell_fp != merged.cell_fp) {
                log<LOG_ERROR>(L"%1% || merge-null: %2% was evaluated on another cell list than %3%; its per-cell values "
                               L"would land on the wrong cells. Throw it against this bank.")
                    % __func__ % path.c_str() % bank_in.c_str();
                res.ok = false;
                return res;
            }
            int64_t carried = 0, dups = 0;
            for (size_t t = 0; t < in.per_throw_dchi2.size(); ++t) {
                const auto &d = in.per_throw_dchi2[t];
                if ((int)d.size() != n_cells) {
                    log<LOG_ERROR>(L"%1% || merge-brazil: %2% throw %3% has %4% cells (expected %5%) -- corrupt archive; refusing to merge.")
                        % __func__ % path.c_str() % (int)t % (int)d.size() % n_cells;
                    res.ok = false;
                    return res;
                }
                const float g = in.per_throw_global_chi2[t];
                auto &bucket = seen[throw_fingerprint(g, d)];
                bool dup = false;
                for (size_t prev : bucket) {
                    if (identical_throw(prev, g, d)) { dup = true; break; }
                }
                if (dup) { ++dups; continue; }
                bucket.push_back(merged.per_throw_dchi2.size());
                merged.per_throw_global_chi2.push_back(g);
                merged.per_throw_dchi2.push_back(d);
                if (merged.manifest.profiled())
                    merged.per_throw_phys_hat.push_back(t < in.per_throw_phys_hat.size() ? in.per_throw_phys_hat[t] : std::vector<float>{});
                ++carried;
            }
            log<LOG_INFO>(L"%1% || merge-brazil input %2%: throws carried=%3%, duplicate dropped=%4%.")
                % __func__ % path.c_str() % (long long)carried % (long long)dups;
            if (dups > 0) {
                log<LOG_WARNING>(L"%1% || merge-brazil: %2% bitwise-identical throws dropped from %3% -- "
                                 L"input archives share RNG seeds. Generate grid archives with distinct --seed values.")
                    % __func__ % (long long)dups % path.c_str();
            }
            total_carried += carried; total_dups += dups;
        }
        const int n_total = (int)merged.per_throw_dchi2.size();
        if (n_total == 0) {
            log<LOG_ERROR>(L"%1% || merge-brazil: no throws survived the merge; nothing written.") % __func__;
            res.ok = false;
            return res;
        }

        save_brazil_archive(merged, brazil_bin);

        // Re-classify all merged throws against the current bank and emit the
        // band outputs — same tail as --mode brazil (see aggregate_brazil_throws).
        const int min_pes = std::max(10, acfg.n_pe_min);
        BrazilAggregation agg = cls
            ? aggregate_cls_throws(bank, merged, acfg.cl_targets, min_pes, min_null, nthreads)
            : aggregate_brazil_throws(bank, merged, acfg.cl_targets, min_pes, nthreads);
        emit_brazil_outputs(bank, bank_in, merged, agg, acfg, *model,
                            xaxis_idx, yaxis_idx, fakeDataParams);

        // Populate result.
        res.bank_path     = bank_in;
        res.n_meta_cells  = n_cells;
        res.n_throws_done = n_total;
        int64_t total_pes = 0;
        for (const auto &v : bank.cell_pes) total_pes += (int64_t)v.size();
        res.total_pes_generated = total_pes;
        res.mean_pes_per_cell   = n_cells > 0 ? (float)total_pes / (float)n_cells : 0.0f;

        log<LOG_INFO>(L"%1% || merge done: %2% throws carried from %3% archive(s) "
                      L"(%4% duplicates dropped) across %5% cells; outputs %6%, %7% and its PDF.")
            % __func__ % (long long)total_carried % (int)acfg.merge_inputs.size()
            % (long long)total_dups % n_cells
            % brazil_bin.c_str() % band_root.c_str();
        return res;
    }

    // ---- Mode: print-mesh ---------------------------------------------------
    // Plot mesh binaries as PDFs. No fitting. With --merge-input, plots each
    // given file (e.g. a _cleanup_mesh.bin or a merged mesh); otherwise plots
    // this tag's <tag>_mesh.bin. PDF name = input filename with .bin → .pdf.
    if (acfg.mode == AdaptiveFCMode::PrintMesh) {
        std::vector<std::string> mesh_files = acfg.merge_inputs;
        if (mesh_files.empty()) mesh_files.push_back(acfg.output_tag + "_mesh.bin");
        int n_plotted = 0;
        for (const auto &path : mesh_files) {
            MetaMesh mm;
            if (!load_mesh(mm, path)) {
                log<LOG_ERROR>(L"%1% || print-mesh: failed to load %2%.") % __func__ % path.c_str();
                continue;
            }
            std::string pdf = path;
            if (pdf.size() > 4 && pdf.compare(pdf.size() - 4, 4, ".bin") == 0)
                pdf.resize(pdf.size() - 4);
            pdf += ".pdf";
            // n_throws <= 0: a loaded mesh carries no reliable throw/p_thresh
            // provenance (and derived merge/cleanup meshes have none at all).
            plot_metamesh_pdf(mm, *model, pdf, /*n_throws=*/0, acfg.p_thresh,
                              acfg.baseline_level, acfg.logx, acfg.logy,
                              xaxis_idx, yaxis_idx);
            res.n_meta_cells     = (int)mm.cells.size();
            res.n_baseline_cells = mm.n_baseline_cells;
            res.n_refined_cells  = mm.n_refined_cells;
            ++n_plotted;
        }
        log<LOG_INFO>(L"%1% || print-mesh: plotted %2% / %3% mesh file(s).")
            % __func__ % n_plotted % (int)mesh_files.size();
        if (n_plotted == 0) res.ok = false;
        return res;
    }

    // ---- Mode: print-bank ---------------------------------------------------
    // Loads an existing bank artifact and writes a summary PDF. No fitting.
    if (acfg.mode == AdaptiveFCMode::PrintBank) {
        const std::string bank_in = bank_file;
        PEBank bank;
        if (!load_bank(bank, bank_in)) {
            log<LOG_ERROR>(L"%1% || print-bank: failed to load %2%.") % __func__ % bank_in.c_str();
            res.ok = false;
            return res;
        }

        const std::string out_pdf = bank_stem + "_summary.pdf";
        const bool xlog_axis = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog_axis = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        const std::string xlabel = xaxis_idx < model->nparams
            ? model->pretty_param_names.at(xaxis_idx) : std::string("x");
        const std::string ylabel = yaxis_idx < model->nparams
            ? model->pretty_param_names.at(yaxis_idx) : std::string("y");

        plot_pebank_summary_pdf(bank, out_pdf, bank_in, xlabel, ylabel,
                                acfg.logx, acfg.logy, xlog_axis, ylog_axis);

        const std::string per_cell_pdf = bank_stem + "_per_cell.pdf";
        plot_pebank_pes_multipage_pdf(bank, per_cell_pdf, xlabel, ylabel,
                                      xlog_axis, ylog_axis);
        if (bank.manifest.cls())
            log<LOG_INFO>(L"%1% || print-bank: freq-cls bank; per PE, chi2_syst = 4nu fit at the cell, chi2_osc = fit at the null.")
                % __func__;
        if (bank.manifest.profiled()) {
            log<LOG_INFO>(L"%1% || print-bank: profile bank (NOvA construction), %2% profiled parameter(s), dataset fingerprint %3%.")
                % __func__ % (int)bank.manifest.profile_idx.size() % bank.manifest.data_fp;
            plot_profiled_maps(bank, bank.cell_truth_phys, "Toy truth", "bank_truth");
        }

        // Populate result for the caller (no PE generation in this mode).
        res.bank_path        = bank_in;
        res.n_meta_cells     = bank.n_cells;
        int64_t total_pes = 0;
        for (const auto &v : bank.cell_pes) total_pes += (int64_t)v.size();
        res.total_pes_generated = total_pes;
        res.mean_pes_per_cell   = bank.n_cells > 0 ? (float)total_pes / (float)bank.n_cells : 0.0f;
        return res;
    }

    // ---- Mode: asimov -------------------------------------------------------
    // Loads an existing bank, builds the asimov dataset from fakeDataParams
    // (noise-free expected counts under the injected truth — same convention
    // as surface/fc/profile), classifies every cell against the bank's
    // per-cell critical Δχ² at each requested CL, and writes a verdict PDF.
    // No PE generation. Bank is read-only.
    //
    // freq-cls takes this branch below as --mode observed: the data's statistic
    // chi2(cell) - chi2(null) at every cell, p1 from the cell's bank toys, p0 from
    // the null throws, CLs = p1/p0.
    if (cls && acfg.mode == AdaptiveFCMode::Asimov) {
        PEBank bank;
        if (!load_bank(bank, bank_file)) {
            log<LOG_ERROR>(L"%1% || observed: failed to load %2%. Run --mode init-bank (same -o) first.")
                % __func__ % bank_file.c_str();
            res.ok = false;
            return res;
        }
        if (!check_manifest(bank.manifest, bank_file)) {
            res.ok = false;
            return res;
        }
        BrazilArchive arc;
        if (!load_brazil_archive(arc, throws_file)) {
            log<LOG_ERROR>(L"%1% || observed: failed to load %2%. Run --mode null-throws (same -o) first: the null "
                           L"throws give p0.") % __func__ % throws_file.c_str();
            res.ok = false;
            return res;
        }
        if (arc.n_cells != bank.n_cells || arc.finest_nx != bank.finest_nx || arc.finest_ny != bank.finest_ny
            || arc.manifest != bank.manifest || arc.cell_fp != CellFootprintHash(bank)) {
            log<LOG_ERROR>(L"%1% || observed: %2% does not belong to %3% (other mesh or setup).")
                % __func__ % throws_file.c_str() % bank_file.c_str();
            res.ok = false;
            return res;
        }
        const int n_null = (int)arc.per_throw_dchi2.size();
        if (n_null < min_null) {
            log<LOG_ERROR>(L"%1% || observed: only %2% null throws in %3%; run --mode null-throws for at least %4% "
                           L"(a few hundred for a usable p0).") % __func__ % n_null % throws_file.c_str() % min_null;
            res.ok = false;
            return res;
        }
        if (n_null < 100)
            log<LOG_WARNING>(L"%1% || observed: %2% null throws; p0 and the band are coarse below a few hundred.")
                % __func__ % n_null;
        // A profiled bank's hypotheses are the conditional best fits to ONE dataset.
        if (bank.manifest.profiled() && DataFingerprint(data) != bank.manifest.data_fp) {
            if (!acfg.force) {
                log<LOG_ERROR>(L"%1% || observed: %2% was profiled on a different dataset; its per-cell hypotheses "
                               L"(--profile-params at that dataset's best fit) do not belong to this one. Build the bank "
                               L"with the same data options, or pass --force.")
                    % __func__ % bank_file.c_str();
                res.ok = false;
                return res;
            }
            log<LOG_WARNING>(L"%1% || observed: classifying a dataset other than the bank's (--force).") % __func__;
        }

        progress.finish_all(false);
        std::vector<std::pair<int, std::string>> ob_cfg{{bank.n_cells, "freq-cls observed cells"}};
        MultiPROgressBar ob_progress(ob_cfg);
        ob_progress.initialize_display();
        ob_progress.start_display_thread();
        const std::vector<uint64_t> cell_keys = bank_cell_keys(bank);
        AsimovObs obs = compute_asimov_obs(
            config, prop, systs, *model, fitconfig, data,
            acfg.chi2, acfg.binned, acfg.shape_only, xaxis_idx, yaxis_idx,
            bank.cell_center_x, bank.cell_center_y,
            proseed, nthreads, ob_progress, 0,
            cls_fit_spec, &cell_keys, &bank.cell_truth_phys, false, &null_phys);
        ob_progress.finish_all(true);
        // The data's own z-hat: refitted here per cell, else the bank's pinned truths.
        const auto &obs_zhat = obs.cell_phys_hat.empty() ? bank.cell_truth_phys : obs.cell_phys_hat;

        const int min_alt = std::max(10, acfg.n_pe_min);
        const ClsTables tables = build_cls_tables(bank, &arc);
        std::vector<ClsValue> values((size_t)bank.n_cells);
        for (int c = 0; c < bank.n_cells; ++c)
            values[(size_t)c] = cls_at(tables, c, obs.dchi2_obs[(size_t)c], min_alt, min_null);
        std::vector<std::vector<float>> field(acfg.cl_targets.size(), std::vector<float>((size_t)bank.n_cells));
        for (size_t k = 0; k < acfg.cl_targets.size(); ++k)
            for (int c = 0; c < bank.n_cells; ++c)
                field[k][(size_t)c] = cls_contour_field(values[(size_t)c], acfg.cl_targets[k]);

        const bool xlog_axis = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog_axis = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        const std::string xlabel = xaxis_idx < model->nparams ? model->pretty_param_names.at(xaxis_idx) : std::string("x");
        const std::string ylabel = yaxis_idx < model->nparams ? model->pretty_param_names.at(yaxis_idx) : std::string("y");

        plot_cls_contour_pdf(bank, field, acfg.cl_targets, acfg.output_tag + "_cls_observed.pdf",
                             xlabel, ylabel, acfg.logx, acfg.logy, xlog_axis, ylog_axis);
        std::vector<float> log_cls((size_t)bank.n_cells, 0.0f);
        for (int c = 0; c < bank.n_cells; ++c)
            if (values[(size_t)c].decidable)
                log_cls[(size_t)c] = std::log10(std::max(values[(size_t)c].beyond_null ? values[(size_t)c].p1
                                                                                         : values[(size_t)c].cls, 1e-4f));
        plot_cell_value_map_pdf(bank, log_cls, "Observed CL_{s} (beyond all 3#nu toys: lower bound p_{1}; beyond all 4#nu toys: upper bound; too few toys: 0)",
                                acfg.output_tag + "_cls_observed_map.pdf", xlabel, ylabel, "log_{10} CL_{s}",
                                acfg.logx, acfg.logy, xlog_axis, ylog_axis);
        save_cls_observed_root(bank, obs, tables, values, acfg.cl_targets, field,
                               acfg.output_tag + "_cls_observed.root", xlog_axis, ylog_axis);
        {
            // Same per-cell table as text, axes in physical units.
            const std::string txt = acfg.output_tag + "_cls_observed.txt";
            if (FILE *f = std::fopen(txt.c_str(), "w")) {
                std::fprintf(f, "# freq-cls observed: chi2 at the null = %g, %d null throws\n", obs.chi2_osc_global, n_null);
                std::fprintf(f, "# x_phys y_phys dchi2_obs p0 p1 cls cls_err n_alt n_null mean_alt mean_null sd_alt sd_null");
                for (float cl : acfg.cl_targets) std::fprintf(f, " excluded_%.4f", cl);
                for (int i : bank.manifest.profile_idx) std::fprintf(f, " zhat_%s", model->param_names[(size_t)i].c_str());
                std::fprintf(f, "\n");
                for (int c = 0; c < bank.n_cells; ++c) {
                    const ClsValue &v = values[(size_t)c];
                    const auto moments = [](const std::vector<float> &x) {
                        double s = 0.0, s2 = 0.0;
                        for (float y : x) { s += y; s2 += (double)y * y; }
                        if (x.empty()) return std::make_pair(0.0, 0.0);
                        const double m = s / (double)x.size();
                        return std::make_pair(m, std::sqrt(std::max(0.0, s2 / (double)x.size() - m * m)));
                    };
                    const auto ma = moments(tables.alt[(size_t)c]), mn = moments(tables.null[(size_t)c]);
                    const float xm = bank.cell_center_x[(size_t)c], ym = bank.cell_center_y[(size_t)c];
                    std::fprintf(f, "%.6g %.6g %.6g %.6g %.6g %.6g %.4g %d %d %.6g %.6g %.6g %.6g",
                                 xlog_axis ? std::pow(10.0f, xm) : xm, ylog_axis ? std::pow(10.0f, ym) : ym,
                                 obs.dchi2_obs[(size_t)c], v.p0, v.p1, v.cls, v.cls_err, v.n_alt, v.n_null,
                                 ma.first, mn.first, ma.second, mn.second);
                    for (float cl : acfg.cl_targets)
                        std::fprintf(f, " %d", cls_verdict(v, cl));
                    for (int i : bank.manifest.profile_idx) {
                        const auto &t = obs_zhat[(size_t)c];
                        const float z = (size_t)i < t.size() ? t[(size_t)i] : 0.0f;
                        std::fprintf(f, " %.6g", model->is_log10[(size_t)i] ? std::pow(10.0f, z) : z);
                    }
                    std::fprintf(f, "\n");
                }
                std::fclose(f);
            }
        }

        if (bank.manifest.profiled())
            plot_profiled_maps(bank, obs_zhat, "Profiled (data best fit)", "cls_observed_zhat");

        // The headline figure: the expected band from the null throws with the observed line on top.
        const BrazilAggregation agg = aggregate_cls_throws(bank, arc, acfg.cl_targets, min_alt, min_null, nthreads);
        plot_brazil_band_pdf(bank, agg.inclusion_frac, acfg.cl_targets, acfg.output_tag + "_cls_band_observed.pdf",
                             bank_file, xlabel, ylabel, acfg.logx, acfg.logy, xlog_axis, ylog_axis,
                             /*draw_truth_marker=*/ false, 0.0f, 0.0f,
                             agg.n_kept_per_cl, agg.n_dropped_per_cl, acfg.band_flag, &field, true);

        // Per-cell distributions where the verdict is close: within a factor 3 of the
        // first CL's threshold, nearest first.
        if (!acfg.cl_targets.empty()) {
            const float alpha = 1.0f - acfg.cl_targets.front();
            std::vector<std::pair<float, int>> near;
            for (int c = 0; c < bank.n_cells; ++c) {
                const auto &v = values[(size_t)c];
                if (!v.decidable || v.beyond_null || v.beyond_alt) continue;
                const float d = std::abs(std::log10(std::max(v.cls, 1e-6f)) - std::log10(alpha));
                if (d < std::log10(3.0f)) near.emplace_back(d, c);
            }
            std::sort(near.begin(), near.end());
            std::vector<int> cells;
            for (size_t i = 0; i < near.size() && i < 40; ++i) cells.push_back(near[i].second);
            plot_cls_cell_distributions_pdf(bank, tables, obs.dchi2_obs, values, cells,
                                            acfg.output_tag + "_cls_observed_cells.pdf",
                                            xlabel, ylabel, xlog_axis, ylog_axis);
        }

        int n_beyond = 0;
        for (const auto &v : values) n_beyond += v.beyond_null ? 1 : 0;
        int64_t n_alt_total = 0;
        for (const auto &p : bank.cell_pes) n_alt_total += (int64_t)p.size();
        log<LOG_INFO>(L"%1% || observed: chi2 at the null = %2%; %3% bank toys per cell (mean), %4% null throws.")
            % __func__ % obs.chi2_osc_global
            % (bank.n_cells > 0 ? (float)n_alt_total / (float)bank.n_cells : 0.0f) % n_null;
        for (size_t k = 0; k < acfg.cl_targets.size(); ++k) {
            const float alpha = 1.0f - acfg.cl_targets[k];
            int n_ex = 0, n_ok = 0, n_und = 0, n_marginal = 0;
            for (const auto &v : values) {
                const int verdict = cls_verdict(v, acfg.cl_targets[k]);
                if (verdict < 0) { ++n_und; continue; }
                if (verdict == 1) ++n_ex; else ++n_ok;
                if (!v.beyond_null && !v.beyond_alt && std::abs(v.cls - alpha) < 2.0f * v.cls_err) ++n_marginal;
            }
            log<LOG_INFO>(L"%1% || observed CLs %2%%%: excluded=%3%, allowed=%4%, undecidable=%5%; %6% decided cells "
                          L"lie within 2 sigma (toy statistics) of CLs = %7% -- top up the bank there if they matter.")
                % __func__ % (acfg.cl_targets[k] * 100.0f) % n_ex % n_ok % n_und % n_marginal % alpha;
        }
        if (acfg.write_topup_list > 0.0f) {
            // Cells where more toys can move the observed line or a band line: feed the file to
            // init-bank (and null-throws) --cell-list.
            const std::vector<uint8_t> topup = cls_topup_cells(tables, obs.dchi2_obs, acfg.cl_targets, min_alt, min_null,
                                                               acfg.write_topup_list);
            const std::string list_out = acfg.output_tag + "_cls_topup.txt";
            char head[200];
            std::snprintf(head, sizeof(head), "freq-cls observed --write-topup-list %g: CLs within %g sigma of 1 - CL "
                          "(observed or a band quantile), or undecidable", acfg.write_topup_list, acfg.write_topup_list);
            if (write_cell_list(list_out, bank, topup, head))
                log<LOG_INFO>(L"%1% || observed: %2% of %3% cells need more toys (within %4% sigma); written to %5%. Next: "
                              L"init-bank --cell-list %5% (more 4nu toys) and/or null-throws --cell-list %5% (more p0 there).")
                    % __func__ % (int)std::count(topup.begin(), topup.end(), (uint8_t)1) % bank.n_cells
                    % acfg.write_topup_list % list_out.c_str();
        }
        if (n_beyond > 0)
            log<LOG_WARNING>(L"%1% || observed: at %2% cells the data lie beyond every null throw (p0 = 0), so CLs is "
                             L"unknown there: such a cell is allowed if p1 alone exceeds 1 - CL (CLs >= p1), otherwise "
                             L"undecidable. More null throws resolve it.") % __func__ % n_beyond;

        res.bank_path    = bank_file;
        res.n_meta_cells = bank.n_cells;
        res.n_throws_done = n_null;
        return res;
    }

    if (acfg.mode == AdaptiveFCMode::Asimov) {
        const std::string bank_in = acfg.output_tag + "_bank.bin";
        PEBank bank;
        if (!load_bank(bank, bank_in)) {
            log<LOG_ERROR>(L"%1% || asimov: failed to load %2%.") % __func__ % bank_in.c_str();
            res.ok = false;
            return res;
        }

        // Use the data spectrum PROfit assembled — that's where --inject,
        // --use-fake-data, --poisson-throw, --pseudo-experiment, and real data
        // all flow into via bin/PROfit.cxx:993 (`data = variable_data[i_prime]`).
        // Classifying against that here gives the user "FC contour for whatever
        // dataset is in the chain". For null-asimov use, the user runs PROfit
        // with --use-fake-data and no --inject (so data == CV-spectrum
        // collapsed).
        const PROdata &asimov_data = data;
        log<LOG_INFO>(L"%1% || asimov: classifying %2% cells against bank %3%; data nbins=%4%.")
            % __func__ % bank.n_cells % bank_in.c_str() % (int)asimov_data.Spec().size();
        if (!check_manifest(bank.manifest, bank_in)) {
            res.ok = false;
            return res;
        }
        // A profile bank's toys sit at the conditional best fit to ONE dataset.
        if (bank.manifest.profiled() && DataFingerprint(asimov_data) != bank.manifest.data_fp) {
            if (!acfg.force) {
                log<LOG_ERROR>(L"%1% || asimov: %2% is a profile bank built for a different dataset; its toy truths do not "
                               L"apply to this one. Build a bank for this dataset (init-bank with the same data options), "
                               L"or pass --force.")
                    % __func__ % bank_in.c_str();
                res.ok = false;
                return res;
            }
            log<LOG_WARNING>(L"%1% || asimov: classifying a dataset other than the bank's (--force).") % __func__;
        }
        const std::vector<uint64_t> cell_keys = bank_cell_keys(bank);

        // Outer throws bar wasn't displayed in asimov mode (see PROfit.cxx),
        // so finish_all(false) — no display refresh on a never-shown bar.
        progress.finish_all(false);
        std::vector<std::pair<int, std::string>> ab_cfg;
        ab_cfg.push_back({bank.n_cells, "AFC asimov cells"});
        MultiPROgressBar asimov_progress(ab_cfg);
        asimov_progress.initialize_display();
        asimov_progress.start_display_thread();

        AsimovObs obs = compute_asimov_obs(
            config, prop, systs, *model, bank.manifest.profiled() ? acfg.data_fitconfig : fitconfig, asimov_data,
            acfg.chi2, acfg.binned, acfg.shape_only, xaxis_idx, yaxis_idx,
            bank.cell_center_x, bank.cell_center_y,
            proseed, nthreads, asimov_progress, 0,
            spec, &cell_keys, &bank.cell_truth_phys, /*snap_to_default=*/ true);

        asimov_progress.finish_all(true);
        if (bank.manifest.profiled()) {
            // On the bank's own dataset these are the bank truths again.
            for (int i : bank.manifest.profile_idx) {
                float max_diff = 0.0f;
                for (int c = 0; c < bank.n_cells; ++c) {
                    if (bank.cell_truth_phys[(size_t)c].size() <= (size_t)i) continue;
                    max_diff = std::max(max_diff, std::abs(obs.cell_phys_hat[(size_t)c][(size_t)i] - bank.cell_truth_phys[(size_t)c][(size_t)i]));
                }
                log<LOG_INFO>(L"%1% || asimov: max |conditional best fit - bank truth| of %2% over cells: %3%.")
                    % __func__ % model->param_names[(size_t)i].c_str() % max_diff;
            }
            plot_profiled_maps(bank, obs.cell_phys_hat, "Conditional best fit", "asimov_zhat");
        }

        // Classify against the bank for every requested CL.
        const int min_pes_for_decision = std::max(10, acfg.n_pe_min);
        std::vector<std::vector<CellVerdict>> verdicts =
            classify_against_bank(bank, obs, acfg.cl_targets, min_pes_for_decision);

        // PDF (multipage, one page per CL).
        const std::string out_pdf = acfg.output_tag + "_asimov_verdict.pdf";
        const bool xlog_axis = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog_axis = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        const std::string xlabel = xaxis_idx < model->nparams
            ? model->pretty_param_names.at(xaxis_idx) : std::string("x");
        const std::string ylabel = yaxis_idx < model->nparams
            ? model->pretty_param_names.at(yaxis_idx) : std::string("y");
        plot_asimov_verdict_pdf(bank, obs, acfg.cl_targets, verdicts, out_pdf, bank_in,
                                xlabel, ylabel, acfg.logx, acfg.logy, xlog_axis, ylog_axis);

        // Clean publication-style contour overlay — the main asimov deliverable.
        // Inject-truth marker: pulled from fakeDataParams in model space, mapped
        // to physical for the canvas (same convention as the bank summary).
        const float truth_x_phys = xlog_axis
            ? std::pow(10.0f, fakeDataParams((int)xaxis_idx))
            : fakeDataParams((int)xaxis_idx);
        const float truth_y_phys = ylog_axis
            ? std::pow(10.0f, fakeDataParams((int)yaxis_idx))
            : fakeDataParams((int)yaxis_idx);
        const std::string contour_pdf = acfg.output_tag + "_asimov_contour.pdf";
        plot_asimov_contour_pdf(bank, obs, acfg.cl_targets, verdicts, contour_pdf,
                                xlabel, ylabel, acfg.logx, acfg.logy,
                                xlog_axis, ylog_axis,
                                /*draw_truth_marker=*/ true,
                                truth_x_phys, truth_y_phys);

        // ROOT artifact: contour TGraphs + per-cell TTree for downstream use.
        const std::string asimov_root = acfg.output_tag + "_asimov_contours.root";
        save_asimov_root(bank, obs, acfg.cl_targets, verdicts, asimov_root,
                         xlog_axis, ylog_axis, profiled_columns(bank.manifest));

        // Populate result.
        res.bank_path     = bank_in;
        res.n_meta_cells  = bank.n_cells;
        int64_t total_pes = 0;
        for (const auto &v : bank.cell_pes) total_pes += (int64_t)v.size();
        res.total_pes_generated = total_pes;
        res.mean_pes_per_cell   = bank.n_cells > 0 ? (float)total_pes / (float)bank.n_cells : 0.0f;
        // Summary log lines per CL.
        for (size_t k = 0; k < acfg.cl_targets.size(); ++k) {
            int n_in = 0, n_out = 0, n_undec = 0;
            for (const auto &v : verdicts[k]) {
                if (!v.decidable) ++n_undec;
                else if (v.included) ++n_in;
                else ++n_out;
            }
            log<LOG_INFO>(L"%1% || asimov verdict CL=%2%: inside=%3%, outside=%4%, undecidable=%5%.")
                % __func__ % acfg.cl_targets[k] % n_in % n_out % n_undec;
        }
        return res;
    }

    // ---- Mode: brazil -------------------------------------------------------
    // Additive Brazil-band construction. Each invocation:
    //   1. Loads <tag>_brazil.bin if it exists and matches the bank footprint.
    //   2. Generates --n-brazil-throws NEW throws, appending observables to the
    //      archive (chi2_osc_global + per-cell dchi2_obs per throw).
    //   3. Saves the merged archive.
    //   4. Re-classifies ALL throws (old + new) against the current bank +
    //      cl_targets to derive per-throw verdicts. The archive deliberately
    //      stores only observables, not verdicts, so growing the bank or
    //      changing CLs between brazil runs reuses existing throw data.
    //   5. Aggregates per-cell inclusion fractions across all throws and emits
    //      the brazil-band PDF + ROOT TGraphs.
    //
    // (Substage 2 — adaptive bank top-up triggered by undecidable verdicts —
    // is a separate slice on top of this.)
    // freq-cls runs this as --mode null-throws: the throws are thrown at the null and
    // record chi2(cell) - chi2(null); they are p0's distribution and the expected band.
    if (acfg.mode == AdaptiveFCMode::Brazil) {
        const std::string bank_in = bank_file;
        const std::string brazil_bin = throws_file;
        PEBank bank;
        if (!load_bank(bank, bank_in)) {
            log<LOG_ERROR>(L"%1% || %2%: failed to load %3%.") % __func__ % throws_mode % bank_in.c_str();
            res.ok = false;
            return res;
        }

        if (!check_manifest(bank.manifest, bank_in)) {
            res.ok = false;
            return res;
        }
        const bool profiled = bank.manifest.profiled();
        if (profiled && cls) {
            if (acfg.cls_profile_pinned)
                log<LOG_WARNING>(L"%1% || null-throws: profiled bank, --profile-mode pinned. Each cell's 4nu hypothesis has "
                                 L"the profiled parameters at the bank dataset's best fit, for every throw (not refitted per "
                                 L"throw), so the expected band belongs to that dataset.") % __func__;
            else
                log<LOG_INFO>(L"%1% || null-throws: profiled bank; the profiled parameters are refitted in every throw's "
                              L"fit at each cell.") % __func__;
        } else if (profiled) {
            log<LOG_WARNING>(L"%1% || brazil: profile bank. Every throw is classified against toys thrown at the bank "
                             L"dataset's conditional best fit, not at its own: the NOvA-style approximate band.") % __func__;
        }
        if (profiled) {
            if (DataFingerprint(data) != bank.manifest.data_fp)
                log<LOG_WARNING>(L"%1% || brazil: the bank was built for a different dataset than this run's; its toy truths "
                                 L"are that dataset's conditional best fits.") % __func__;
        }
        const std::vector<uint64_t> cell_keys = bank_cell_keys(bank);

        const int n_new    = std::max(1, acfg.n_brazil_throws);
        const int n_cells  = bank.n_cells;
        const int n_cl     = (int)acfg.cl_targets.size();
        const int min_pes  = std::max(10, acfg.n_pe_min);

        // (1) Load existing archive if compatible. Otherwise initialise fresh.
        BrazilArchive arc;
        arc.finest_nx = bank.finest_nx;
        arc.finest_ny = bank.finest_ny;
        arc.n_cells   = n_cells;
        arc.manifest  = bank.manifest;
        if (cls) arc.cell_fp = CellFootprintHash(bank);
        {
            std::ifstream test(brazil_bin, std::ios::binary);
            if (test.is_open()) {
                test.close();
                BrazilArchive existing;
                if (load_brazil_archive(existing, brazil_bin)
                    && existing.n_cells   == n_cells
                    && existing.finest_nx == bank.finest_nx
                    && existing.finest_ny == bank.finest_ny
                    && existing.manifest  == bank.manifest
                    && existing.cell_fp   == arc.cell_fp) {
                    arc.per_throw_global_chi2 = std::move(existing.per_throw_global_chi2);
                    arc.per_throw_dchi2       = std::move(existing.per_throw_dchi2);
                    arc.per_throw_phys_hat    = std::move(existing.per_throw_phys_hat);
                    log<LOG_INFO>(L"%1% || %2%: loaded existing archive %3% (%4% prior throws).")
                        % __func__ % throws_mode % brazil_bin.c_str() % (int)arc.per_throw_dchi2.size();
                } else {
                    log<LOG_WARNING>(L"%1% || %2%: existing archive %3% has mismatched footprint; ignoring and starting fresh.")
                        % __func__ % throws_mode % brazil_bin.c_str();
                }
            }
        }
        const int n_existing = (int)arc.per_throw_dchi2.size();
        const int n_total    = n_existing + n_new;

        log<LOG_INFO>(L"%1% || %2%: bank=%3% (%4% cells, %5% CLs, min_pes=%6%); existing=%7% throws, new=%8%, total after=%9%.")
            % __func__ % throws_mode % bank_in.c_str() % n_cells % n_cl % min_pes
            % n_existing % n_new % n_total;

        // Reserve room for new throws so we can index by absolute throw_idx.
        arc.per_throw_global_chi2.resize((size_t)n_total, 0.0f);
        arc.per_throw_dchi2.resize((size_t)n_total);
        if (profiled) arc.per_throw_phys_hat.resize((size_t)n_total);
        for (int t = n_existing; t < n_total; ++t) {
            arc.per_throw_dchi2[(size_t)t].assign((size_t)n_cells, std::numeric_limits<float>::quiet_NaN());
        }

        // --cell-list: each throw is fitted at the listed cells only; the others stay NaN and,
        // in the band, take the verdict the throws evaluated there agree on. "auto" first
        // evaluates --null-full-throws throws everywhere, then lists the cells where they
        // disagree (plus --cell-list-halo neighbours).
        std::vector<uint8_t> cell_mask;  // empty: every cell
        const bool auto_list = acfg.cell_list == "auto";
        int full_quota = 0;              // auto: new throws still evaluated everywhere
        bool list_derived = false;
        if (!acfg.cell_list.empty()) {
            if (!cls) {
                log<LOG_ERROR>(L"%1% || --cell-list applies to freq-cls only.") % __func__;
                res.ok = false;
                return res;
            }
            int n_full = 0;
            (void)uncertain_band_cells(bank, arc, {}, min_pes, min_null, n_full);
            if (auto_list) {
                full_quota = std::max(0, acfg.null_full_throws - n_full);
                log<LOG_INFO>(L"%1% || --cell-list auto: %2% throws in the archive were evaluated at every cell; %3% more "
                              L"will be, then the rest only where those disagree.") % __func__ % n_full % full_quota;
            } else {
                int n_unknown = 0;
                if (!read_cell_list(acfg.cell_list, bank, cell_mask, n_unknown)) {
                    res.ok = false;
                    return res;
                }
                if (n_unknown > 0)
                    log<LOG_WARNING>(L"%1% || %2% cells of %3% are not in this mesh; skipped.")
                        % __func__ % n_unknown % acfg.cell_list.c_str();
                if (n_full == 0) {
                    log<LOG_ERROR>(L"%1% || --cell-list: no throw in %2% was evaluated at every cell, so the cells left out "
                                   L"would have no null throws at all. Run null-throws without --cell-list first (a few "
                                   L"hundred), or use --cell-list auto.") % __func__ % brazil_bin.c_str();
                    res.ok = false;
                    return res;
                }
                if (n_full < acfg.null_full_throws)
                    log<LOG_WARNING>(L"%1% || --cell-list: only %2% throws were evaluated at every cell; the cells left out "
                                     L"take their verdicts and p0 from them alone (--null-full-throws %3%).")
                        % __func__ % n_full % acfg.null_full_throws;
                list_derived = true;
            }
        }
        auto derive_auto_list = [&](int n_thrown) {
            BrazilArchive done = arc;
            done.per_throw_dchi2.resize((size_t)n_thrown);
            int n_full = 0;
            cell_mask = uncertain_band_cells(bank, done, acfg.cl_targets, min_pes, min_null, n_full);
            const int n_uncertain = (int)std::count(cell_mask.begin(), cell_mask.end(), (uint8_t)1);
            dilate_cell_list(bank, cell_mask, acfg.cell_list_halo);
            const int n_listed = (int)std::count(cell_mask.begin(), cell_mask.end(), (uint8_t)1);
            const std::string list_out = acfg.output_tag + "_cls_null_cells.txt";
            write_cell_list(list_out, bank, cell_mask, "freq-cls --cell-list auto: cells where the " + std::to_string(n_full)
                            + " null throws evaluated everywhere disagree, + " + std::to_string(acfg.cell_list_halo) + " halo");
            log<LOG_INFO>(L"%1% || --cell-list auto: %2% of %3% cells uncertain from %4% full throws, %5% with the halo "
                          L"(written to %6%); the remaining throws fit those only (%7%%% of the cell fits).")
                % __func__ % n_uncertain % n_cells % n_full % n_listed % list_out.c_str()
                % (int)std::lround(100.0 * n_listed / std::max(1, n_cells));
            list_derived = true;
        };

        // (2) Run new throws. Outer bar wasn't displayed for brazil mode
        // (see PROfit.cxx), so finish_all(false) — no spurious refresh.
        progress.finish_all(false);
        std::vector<std::pair<int, std::string>> bar_cfg;
        bar_cfg.push_back({n_new, cls ? "Null throws (new)" : "Brazil throws (new)"});
        MultiPROgressBar brazil_progress(bar_cfg);
        brazil_progress.initialize_display();
        brazil_progress.start_display_thread();

        std::vector<std::pair<int, std::string>> silent_cfg;
        silent_cfg.push_back({n_cells, "_silent"});
        MultiPROgressBar silent_progress(silent_cfg);

        // Throw-invariant fractional-covariance root, hoisted out of the per-throw loop.
        const Eigen::MatrixXf brazil_frac_root = CovarianceThrowRoot(config, systs);
        const SplinePriorSampler brazil_prior_sampler(config, systs);

        // The listed cells' centres, keys and toy truths, in bank order.
        std::vector<int> sub_cells;
        std::vector<float> sub_x, sub_y;
        std::vector<uint64_t> sub_keys;
        std::vector<std::vector<float>> sub_truth;
        auto build_subset = [&]() {
            sub_cells.clear(); sub_x.clear(); sub_y.clear(); sub_keys.clear(); sub_truth.clear();
            for (int c = 0; c < n_cells; ++c) {
                if (!cell_mask.empty() && !cell_mask[(size_t)c]) continue;
                sub_cells.push_back(c);
                sub_x.push_back(bank.cell_center_x[(size_t)c]);
                sub_y.push_back(bank.cell_center_y[(size_t)c]);
                sub_keys.push_back(cell_keys[(size_t)c]);
                if ((int)bank.cell_truth_phys.size() == n_cells) sub_truth.push_back(bank.cell_truth_phys[(size_t)c]);
            }
        };
        build_subset();

        int n_thrown = n_new;
        for (int t_new = 0; t_new < n_new; ++t_new) {
            const int t_abs = n_existing + t_new;
            if (auto_list && !list_derived && t_new >= full_quota) {
                derive_auto_list(t_abs);
                build_subset();
                if (sub_cells.empty()) {
                    log<LOG_INFO>(L"%1% || --cell-list auto: every full throw agrees at every cell; the band needs no more "
                                  L"throws, stopping after %2%.") % __func__ % t_abs;
                    n_thrown = t_new;
                    break;
                }
            }
            if (!sub_cells.empty() && (int)sub_cells.size() < n_cells && t_new == 0 && !auto_list)
                log<LOG_INFO>(L"%1% || --cell-list: %2% of %3% cells fitted per throw.") % __func__ % (int)sub_cells.size() % n_cells;
            PROdata throw_data = generate_pseudo_experiment_data(
                config, prop, systs, *model, cls ? null_params : fakeDataParams, acfg.binned,
                brazil_frac_root, brazil_prior_sampler, proseed);

            AsimovObs obs = compute_asimov_obs(
                config, prop, systs, *model, fitconfig, throw_data,
                acfg.chi2, acfg.binned, acfg.shape_only, xaxis_idx, yaxis_idx,
                sub_x, sub_y,
                proseed, nthreads, silent_progress, 0,
                cls ? cls_fit_spec : spec, &sub_keys, &sub_truth, false, cls ? &null_phys : nullptr);

            arc.per_throw_global_chi2[(size_t)t_abs] = obs.chi2_osc_global;
            for (size_t k = 0; k < sub_cells.size(); ++k) {
                arc.per_throw_dchi2[(size_t)t_abs][(size_t)sub_cells[k]] = obs.dchi2_obs[k];
            }
            if (profiled && !cls) {  // CLs archives do not store per-throw phys_hat
                auto &phat = arc.per_throw_phys_hat[(size_t)t_abs];
                for (size_t c = 0; c < sub_cells.size(); ++c)
                    for (int i : bank.manifest.profile_idx)
                        phat.push_back(obs.cell_phys_hat[c][(size_t)i]);
            }

            log<LOG_INFO>(L"%1% || %2% throw %3%/%4% (abs=%5%): %6%=%7%.")
                % __func__ % throws_mode % (t_new + 1) % n_new % t_abs
                % (cls ? "chi2_null" : "chi2_osc_global") % obs.chi2_osc_global;
            brazil_progress.increment_bar(0);
        }
        brazil_progress.finish_all(true);
        if (n_thrown < n_new) {
            arc.per_throw_global_chi2.resize((size_t)(n_existing + n_thrown));
            arc.per_throw_dchi2.resize((size_t)(n_existing + n_thrown));
            if (profiled) arc.per_throw_phys_hat.resize((size_t)(n_existing + n_thrown));
        }

        // (3) Persist the merged archive.
        save_brazil_archive(arc, brazil_bin);

        // (4)+(5) Re-classify ALL throws (existing + new) against the current
        //     bank, apply the closed-contour filter, and aggregate per-cell
        //     inclusion fractions — shared with --mode brazil-cleanup, see
        //     aggregate_brazil_throws above for the details.
        BrazilAggregation agg = cls
            ? aggregate_cls_throws(bank, arc, acfg.cl_targets, min_pes, min_null, nthreads)
            : aggregate_brazil_throws(bank, arc, acfg.cl_targets, min_pes, nthreads);

        // Outputs.
        const std::string brazil_pdf  = acfg.output_tag + (cls ? "_cls_band.pdf" : "_brazil_band.pdf");
        const std::string brazil_root = band_root;
        emit_brazil_outputs(bank, bank_in, arc, agg, acfg, *model,
                            xaxis_idx, yaxis_idx, fakeDataParams);

        // Populate result.
        res.bank_path    = bank_in;
        res.n_meta_cells = n_cells;
        int64_t total_pes = 0;
        for (const auto &v : bank.cell_pes) total_pes += (int64_t)v.size();
        res.total_pes_generated = total_pes;
        res.mean_pes_per_cell   = n_cells > 0 ? (float)total_pes / (float)n_cells : 0.0f;

        log<LOG_INFO>(L"%1% || brazil done: %2% new + %3% existing = %4% total throws across %5% cells; outputs %6%, %7%, %8%.")
            % __func__ % n_thrown % n_existing % (n_existing + n_thrown) % n_cells
            % brazil_bin.c_str() % brazil_pdf.c_str() % brazil_root.c_str();
        return res;
    }

    // ---- Mode: brazil-cleanup ----------------------------------------------
    // Post-brazil mesh refinement targeting the Brazil ±2σ band edges, which
    // often fall in coarse baseline cells (the Wilks prepass only refined
    // around the Asimov contour, not the throw spread). Reads THIS tag's
    // <tag>_bank.bin (grid geometry only) + <tag>_brazil.root, takes the
    // SAVED band-edge contour TGraphs (--cleanup-quantiles, default
    // 0.025 / 0.975 — the exact curves the band PDF drew; nothing is
    // recomputed, so mesh and plot cannot disagree), and writes
    // <tag>_cleanup_mesh.bin: finest cells along the curves (± --cleanup-halo
    // bins), coarsest tiling elsewhere. Same finest grid + bounds as the
    // bank, so it union-merges with the mesh that made the band:
    //
    //   ... -o orig --mode brazil-cleanup
    //   ... -o v2   --mode merge-mesh --merge-input orig_mesh.bin orig_cleanup_mesh.bin
    //   ... -o v2   --mode merge-bank --merge-input orig_bank.bin
    //   ... -o v2   --mode init-bank  ...   (top up the new fine cells)
    //   ... -o v2   --mode brazil     ...   (re-throw; archives are per-mesh)
    if (acfg.mode == AdaptiveFCMode::BrazilCleanup) {
        const std::string bank_in     = bank_file;
        const std::string brazil_root = band_root;
        PEBank bank;
        if (!load_bank(bank, bank_in)) {
            log<LOG_ERROR>(L"%1% || brazil-cleanup: failed to load %2%.") % __func__ % bank_in.c_str();
            res.ok = false;
            return res;
        }
        if (acfg.cleanup_quantiles.empty()) {
            log<LOG_ERROR>(L"%1% || brazil-cleanup: empty --cleanup-quantiles.") % __func__;
            res.ok = false;
            return res;
        }
        log<LOG_INFO>(L"%1% || brazil-cleanup: bank=%2% (%3% cells, grid geometry), contours from %4%, "
                      L"%5% CLs requested, %6% quantile levels, halo=%7%.")
            % __func__ % bank_in.c_str() % bank.n_cells % brazil_root.c_str()
            % (int)acfg.cl_targets.size() % (int)acfg.cleanup_quantiles.size()
            % acfg.cleanup_halo;

        const int W = bank.finest_nx, H = bank.finest_ny;
        const bool xlog_axis = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog_axis = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;
        int n_curves_used = 0;
        std::vector<uint8_t> flags = flag_bins_from_saved_brazil_contours(
            bank, brazil_root, acfg.cl_targets, acfg.cleanup_quantiles,
            xlog_axis, ylog_axis, acfg.cleanup_halo, n_curves_used);
        if (acfg.cleanup_observed) {
            if (!cls) {
                log<LOG_ERROR>(L"%1% || --cleanup-observed applies to freq-cls only.") % __func__;
                res.ok = false;
                return res;
            }
            int n_obs = 0;
            const std::string obs_root = acfg.output_tag + "_cls_observed.root";
            const std::vector<uint8_t> obs_flags = flag_bins_from_observed_verdicts(bank, obs_root, acfg.cl_targets,
                                                                                    acfg.cleanup_halo, n_obs);
            if (n_obs == 0) {
                log<LOG_ERROR>(L"%1% || band-cleanup: --cleanup-observed found no observed verdicts for the requested --cl "
                               L"in %2%.") % __func__ % obs_root.c_str();
                res.ok = false;
                return res;
            }
            const int n_obs_flagged = (int)std::count(obs_flags.begin(), obs_flags.end(), (uint8_t)1);
            for (size_t b = 0; b < flags.size() && b < obs_flags.size(); ++b) flags[b] |= obs_flags[b];
            log<LOG_INFO>(L"%1% || band-cleanup: %2% finest bins flagged along the observed line(s) of %3%.")
                % __func__ % n_obs_flagged % obs_root.c_str();
            n_curves_used += n_obs;
        }
        if (n_curves_used == 0) {
            log<LOG_ERROR>(L"%1% || brazil-cleanup: no matching contour TGraphs in %2% "
                           L"(need brazil_cl_<CL>_<q>_seg* for the requested --cl / --cleanup-quantiles). "
                           L"Run --mode %3% (same -o) first, and check the CLs match.")
                % __func__ % brazil_root.c_str() % throws_mode;
            res.ok = false;
            return res;
        }
        log<LOG_INFO>(L"%1% || brazil-cleanup: %2% saved contour curve(s) used.")
            % __func__ % n_curves_used;
        const int n_flagged = (int)std::count(flags.begin(), flags.end(), (uint8_t)1);
        if (n_flagged == 0) {
            log<LOG_WARNING>(L"%1% || brazil-cleanup: no quantile crossings found "
                             L"(band edges undecidable everywhere, or outside the grid); no mesh written.")
                % __func__;
            return res;
        }
        log<LOG_INFO>(L"%1% || brazil-cleanup: %2% / %3% finest bins flagged around the contours.")
            % __func__ % n_flagged % (W * H);

        MetaMesh cleanup = build_mesh_from_flags(
            W, H, bank.max_levels,
            bank.x_lo, bank.x_hi, bank.y_lo, bank.y_hi,
            flags, acfg.baseline_level);
        const std::string mesh_out = acfg.output_tag + "_cleanup_mesh.bin";
        if (save_mesh(cleanup, mesh_out)) {
            log<LOG_INFO>(L"%1% || brazil-cleanup: wrote %2% (%3% cells). Next: "
                          L"--mode merge-mesh -o <new> --merge-input %4%_mesh.bin %2%; "
                          L"--mode merge-bank -o <new> --merge-input %5%; "
                          L"--mode init-bank -o <new>; --mode %6% -o <new>.")
                % __func__ % mesh_out.c_str() % (int)cleanup.cells.size()
                % acfg.output_tag.c_str() % bank_in.c_str() % throws_mode;
        }
        res.n_meta_cells     = (int)cleanup.cells.size();
        res.n_baseline_cells = cleanup.n_baseline_cells;
        res.n_refined_cells  = cleanup.n_refined_cells;
        return res;
    }

    const std::string mesh_path = acfg.output_tag + "_mesh.bin";
    const std::string bank_path = bank_file;

    // ---- Mode: build-mesh ---------------------------------------------------
    // Wilks prepass + meta-mesh + diagnostics. Saves <tag>_mesh.bin and the
    // slice-1 PDFs. Does NOT generate PEs. Always rebuilds — running this mode
    // is the explicit request to (re)compute the mesh. freq-cls throws the
    // prepass at the null: the mesh should resolve where 3nu experiments
    // exclude, wherever -i puts the data.
    if (acfg.mode == AdaptiveFCMode::BuildMesh) {
        // freq-cls --prepass-target gauss-cls[-observed]: the Gaussian-CLs prediction of the
        // lines replaces the Wilks throws; a cell is refined where either prediction refines it.
        const bool gauss = cls && acfg.prepass_target != "wilks";
        AdaptiveFCConfig mesh_cfg = acfg;
        std::vector<PROmesh::AMRResult> per_throw_meshes;
        if (gauss) {
            per_throw_meshes = gauss_cls_prepass(config, prop, systs, *model, fitconfig, null_params,
                                                 acfg.prepass_target == "gauss-cls-observed" ? &data : nullptr,
                                                 acfg, nthreads, xaxis_idx, yaxis_idx);
            mesh_cfg.p_thresh = 0.5f;
        } else {
            per_throw_meshes = generate_throws(config, prop, systs, *model, fitconfig, proseed,
                                               cls ? null_params : fakeDataParams, acfg, nthreads, xaxis_idx, yaxis_idx, progress);
        }
        res.n_throws_done = (int)per_throw_meshes.size();
        res.leaves_per_throw.reserve(per_throw_meshes.size());
        for (const auto &amr : per_throw_meshes) res.leaves_per_throw.push_back((int)amr.leaves.size());

        MetaMesh mm = build_meta_mesh(per_throw_meshes, mesh_cfg.p_thresh, acfg.baseline_level);
        res.n_meta_cells     = (int)mm.cells.size();
        res.n_baseline_cells = mm.n_baseline_cells;
        res.n_refined_cells  = mm.n_refined_cells;

        write_slice1_diagnostics(per_throw_meshes, mm, *model, systs, mesh_cfg,
                                 xaxis_idx, yaxis_idx, res);
        save_mesh(mm, mesh_path);

        progress.finish_all(true);
        log<LOG_INFO>(L"%1% || build-mesh done: cells=%2% (baseline=%3%, refined=%4%), saved %5%. "
                      L"Next step: --mode init-bank.")
            % __func__ % (int)mm.cells.size() % mm.n_baseline_cells % mm.n_refined_cells
            % mesh_path.c_str();
        return res;
    }

    // ---- Mode: init-bank ----------------------------------------------------
    // Loads <tag>_mesh.bin and generates the PE bank. Errors out if the mesh
    // doesn't exist — the user is expected to run --mode build-mesh first.
    if (acfg.mode == AdaptiveFCMode::InitBank) {
        MetaMesh mm;
        if (!load_mesh(mm, mesh_path)) {
            log<LOG_ERROR>(L"%1% || init-bank: required mesh artifact %2% not found. "
                           L"Run --mode build-mesh first.") % __func__ % mesh_path.c_str();
            progress.finish_all(false);
            res.ok = false;
            return res;
        }
        log<LOG_INFO>(L"%1% || init-bank: loaded meta-mesh from %2% (cells=%3%).")
            % __func__ % mesh_path.c_str() % (int)mm.cells.size();
        res.n_meta_cells     = (int)mm.cells.size();
        res.n_baseline_cells = mm.n_baseline_cells;
        res.n_refined_cells  = mm.n_refined_cells;

        if (mm.cells.empty()) {
            log<LOG_WARNING>(L"%1% || empty meta-mesh; nothing to bank.") % __func__;
            progress.finish_all(false);
            return res;
        }

        const bool xlog = (xaxis_idx < model->is_log10.size()) ? model->is_log10[xaxis_idx] : acfg.logx;
        const bool ylog = (yaxis_idx < model->is_log10.size()) ? model->is_log10[yaxis_idx] : acfg.logy;

        std::vector<float> cell_x_model, cell_y_model;
        compute_cell_centers(mm, xlog, ylog, cell_x_model, cell_y_model);

        // Fractional-covariance root, built once and shared by all cells and PEs;
        // each PE scales it by its own prediction (ThrowCovarianceShift).
        const Eigen::MatrixXf frac_root = CovarianceThrowRoot(config, systs);

        log<LOG_INFO>(L"%1% || init-bank: starting PE generation for %2% cells "
                      L"(n_pe_min=%3%, n_pe_max=%4%, wilson_eps=%5%).")
            % __func__ % (int)mm.cells.size() % acfg.n_pe_min % acfg.n_pe_max % acfg.wilson_eps;

        PEBank bank;
        bank.finest_nx = mm.finest_nx;
        bank.finest_ny = mm.finest_ny;
        bank.max_levels = mm.max_levels;
        bank.x_lo = mm.x_lo; bank.x_hi = mm.x_hi;
        bank.y_lo = mm.y_lo; bank.y_hi = mm.y_hi;
        bank.n_cells = (int)mm.cells.size();
        bank.cell_center_x = cell_x_model;
        bank.cell_center_y = cell_y_model;
        bank.cell_i_bl.reserve(mm.cells.size());
        bank.cell_j_bl.reserve(mm.cells.size());
        bank.cell_step.reserve(mm.cells.size());
        bank.cell_level.reserve(mm.cells.size());
        for (const auto &c : mm.cells) {
            bank.cell_i_bl.push_back(c.i_bl);
            bank.cell_j_bl.push_back(c.j_bl);
            bank.cell_step.push_back(c.step);
            bank.cell_level.push_back(c.level);
        }
        bank.manifest = run_manifest;

        // Top-up: try to carry forward an existing <tag>_bank.bin if its mesh
        // footprint matches. Each cell's PE list is preserved; schedule_pes
        // only generates additional PEs for cells not yet at the criterion.
        {
            std::ifstream test(bank_path, std::ios::binary);
            if (test.is_open()) {
                test.close();
                PEBank existing;
                if (load_bank(existing, bank_path)
                    && existing.n_cells   == bank.n_cells
                    && existing.finest_nx == bank.finest_nx
                    && existing.finest_ny == bank.finest_ny
                    && existing.max_levels == bank.max_levels) {
                    // Never mix toys thrown at different truths into one cell.
                    if (existing.manifest != bank.manifest) {
                        log<LOG_ERROR>(L"%1% || init-bank: existing %2% was built with a different profile manifest "
                                       L"(profiled parameters, dataset, config, metric, statistical overlap or freq-cls setup). Use another -o, or delete it.")
                            % __func__ % bank_path.c_str();
                        progress.finish_all(false);
                        res.ok = false;
                        return res;
                    }
                    bank.cell_pes = std::move(existing.cell_pes);
                    bank.cell_truth_phys = std::move(existing.cell_truth_phys);
                    int64_t existing_total = 0;
                    for (const auto &v : bank.cell_pes) existing_total += (int64_t)v.size();
                    log<LOG_INFO>(L"%1% || init-bank top-up: loaded existing bank %2% (%3% PEs / %4% cells). Generating additional PEs to meet criterion.")
                        % __func__ % bank_path.c_str() % (long long)existing_total % bank.n_cells;
                } else {
                    log<LOG_WARNING>(L"%1% || init-bank: existing bank at %2% has mismatched footprint; ignoring and regenerating.")
                        % __func__ % bank_path.c_str();
                }
            }
        }

        // Toy truths. Legacy: the pins with the axes at the cell. Profile bank:
        // the profiled parameters at their conditional best fit to this run's
        // dataset (NOvA construction), computed once per cell and kept for good.
        std::vector<std::vector<float>> cell_truth =
            pinned_cell_truths(spec, xaxis_idx, yaxis_idx, cell_x_model, cell_y_model);
        if (bank.manifest.profiled()) {
            if ((int)bank.cell_truth_phys.size() != bank.n_cells) bank.cell_truth_phys.assign((size_t)bank.n_cells, {});
            std::vector<int> missing;
            for (int c = 0; c < bank.n_cells; ++c)
                if (bank.cell_truth_phys[(size_t)c].empty()) missing.push_back(c);
            if (!missing.empty()) {
                std::vector<float> mx, my;
                std::vector<uint64_t> mkeys;
                for (int c : missing) {
                    mx.push_back(cell_x_model[(size_t)c]);
                    my.push_back(cell_y_model[(size_t)c]);
                    mkeys.push_back(cell_footprint_key(bank.cell_i_bl[(size_t)c], bank.cell_j_bl[(size_t)c], bank.cell_step[(size_t)c]));
                }
                log<LOG_INFO>(L"%1% || init-bank: profile bank; fitting the dataset at %2% cells for their toy truths.")
                    % __func__ % (int)missing.size();
                std::vector<std::pair<int, std::string>> tcfg{{(int)missing.size(), "AFC toy truths"}};
                MultiPROgressBar truth_progress(tcfg);
                AsimovObs tobs = compute_asimov_obs(
                    config, prop, systs, *model, acfg.data_fitconfig, data,
                    acfg.chi2, acfg.binned, acfg.shape_only, xaxis_idx, yaxis_idx,
                    mx, my, proseed, nthreads, truth_progress, 0,
                    spec, &mkeys, nullptr, /*snap_to_default=*/ true);
                truth_progress.finish_all(false);
                for (size_t k = 0; k < missing.size() && k < tobs.cell_phys_hat.size(); ++k)
                    bank.cell_truth_phys[(size_t)missing[k]] = tobs.cell_phys_hat[k];
            }
            for (const auto &t : bank.cell_truth_phys) {
                if (t.size() != model->nparams) {
                    log<LOG_ERROR>(L"%1% || init-bank: the toy-truth fits failed for some cells (see errors above).") % __func__;
                    progress.finish_all(false);
                    res.ok = false;
                    return res;
                }
            }
            cell_truth = bank.cell_truth_phys;
        }

        // Stop the throws progress bar (never displayed in init-bank). Launch a
        // PE-counted bar: bar size = total PEs to be added across all cells.
        // Updating per-PE (rather than per-cell) makes the bar smooth on
        // large meshes where each cell takes minutes.
        // --cell-list: only the listed cells get PEs this run.
        std::vector<uint8_t> cell_mask;
        if (!acfg.cell_list.empty()) {
            int n_unknown = 0;
            if (acfg.cell_list == "auto") {
                log<LOG_ERROR>(L"%1% || init-bank: --cell-list auto applies to null-throws; give init-bank a file (e.g. "
                               L"observed's --write-topup-list output).") % __func__;
                progress.finish_all(false);
                res.ok = false;
                return res;
            }
            if (!read_cell_list(acfg.cell_list, bank, cell_mask, n_unknown)) {
                progress.finish_all(false);
                res.ok = false;
                return res;
            }
            if (n_unknown > 0)
                log<LOG_WARNING>(L"%1% || init-bank: %2% cells of %3% are not in this mesh; skipped.")
                    % __func__ % n_unknown % acfg.cell_list.c_str();
            log<LOG_INFO>(L"%1% || init-bank: --cell-list %2%: %3% of %4% cells get PEs.")
                % __func__ % acfg.cell_list.c_str() % (int)std::count(cell_mask.begin(), cell_mask.end(), (uint8_t)1) % bank.n_cells;
        }

        progress.finish_all(false);
        int total_pes_to_add = 0;
        for (int c = 0; c < bank.n_cells; ++c) {
            if (!cell_mask.empty() && !cell_mask[(size_t)c]) continue;
            const int level = bank.cell_level[(size_t)c];
            // Mirror compute_to_add's level eligibility: only_layer >= 0 wins.
            if (acfg.only_layer >= 0) {
                if (level != acfg.only_layer) continue;
            } else {
                if (level < acfg.update_layer) continue;
            }
            const int n_existing = (c < (int)bank.cell_pes.size())
                ? (int)bank.cell_pes[(size_t)c].size() : 0;
            if (n_existing >= acfg.n_pe_max) continue;
            int to_add_raw;
            if (acfg.only_layer >= 0) {
                to_add_raw = acfg.n_pe_min;  // no doubling in only-layer mode
            } else {
                const int delta = std::max(0, level - acfg.update_layer);
                to_add_raw = (delta > 20)
                    ? acfg.n_pe_max
                    : (int)((int64_t)acfg.n_pe_min << delta);
            }
            total_pes_to_add += std::min(to_add_raw, acfg.n_pe_max - n_existing);
        }
        log<LOG_INFO>(L"%1% || init-bank: will add %2% PEs total across %3% cells.")
            % __func__ % total_pes_to_add
            % (cell_mask.empty() ? bank.n_cells : (int)std::count(cell_mask.begin(), cell_mask.end(), (uint8_t)1));
        std::vector<std::pair<int, std::string>> cells_bar_cfg;
        cells_bar_cfg.push_back({std::max(1, total_pes_to_add), "AFC PEs added"});
        MultiPROgressBar cells_progress(cells_bar_cfg);
        cells_progress.initialize_display();
        cells_progress.start_display_thread();

        schedule_pes(acfg, config, prop, systs, *model, fitconfig, proseed, frac_root,
                     spec, cell_truth, bank, nthreads, cells_progress, 0, res, cls ? &null_phys : nullptr,
                     cell_mask.empty() ? nullptr : &cell_mask);

        cells_progress.finish_all(true);

        if (save_bank(bank, bank_path)) {
            res.bank_path = bank_path;
        }

        // Auto-print bank summary + per-cell PDFs.
        {
            const std::string summary_pdf = bank_stem + "_summary.pdf";
            const bool xlog_axis = xlog;
            const bool ylog_axis = ylog;
            const std::string xlabel = xaxis_idx < model->nparams
                ? model->pretty_param_names.at(xaxis_idx) : std::string("x");
            const std::string ylabel = yaxis_idx < model->nparams
                ? model->pretty_param_names.at(yaxis_idx) : std::string("y");
            plot_pebank_summary_pdf(bank, summary_pdf, bank_path, xlabel, ylabel,
                                    acfg.logx, acfg.logy, xlog_axis, ylog_axis);

            const std::string per_cell_pdf = bank_stem + "_per_cell.pdf";
            plot_pebank_pes_multipage_pdf(bank, per_cell_pdf, xlabel, ylabel,
                                          xlog_axis, ylog_axis);
            if (bank.manifest.profiled())
                plot_profiled_maps(bank, bank.cell_truth_phys, "Toy truth", "bank_truth");
        }

        return res;
    }

    // Classify / unknown — not yet implemented.
    log<LOG_ERROR>(L"%1% || mode '%2%' is not yet implemented.")
        % __func__ % (int)acfg.mode;
    progress.finish_all(false);
    res.ok = false;
    return res;
}

} // namespace PROfit
