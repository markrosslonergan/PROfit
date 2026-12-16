#include "PROfit_common.h"

// fc-adaptive and freq-cls drive the same adaptive pipeline (mesh, per-cell toy
// bank, throw archive, merges); only the test statistic and the stage names differ.
static void run_adaptive(const PROconfig &config, const PROpeller &prop, PROmetric &metric, const PROdata &data, const Eigen::VectorXf &fakeDataParams, const PROfitterConfig &fitConfig, const PROfitterConfig &scanFitConfig, const PROpt &options, PROseed &myseed, bool cls) {
    using PROfit::AdaptiveFCMode;
    const char *command = cls ? "freq-cls" : "fc-adaptive";
    CLI::App *cmd = cls ? options.cls_command : options.afc_command;
    const std::string &mode_str = cls ? options.cls_mode_str : options.afc_mode_str;

    // freq-cls names: observed = asimov (classify the data), null-throws = brazil
    // (toys at the null), merge-null = merge-brazil, band-cleanup = brazil-cleanup.
    const std::map<std::string, AdaptiveFCMode> modes = cls
        ? std::map<std::string, AdaptiveFCMode>{
            {"build-mesh", AdaptiveFCMode::BuildMesh}, {"init-bank", AdaptiveFCMode::InitBank},
            {"print-bank", AdaptiveFCMode::PrintBank}, {"observed", AdaptiveFCMode::Asimov},
            {"null-throws", AdaptiveFCMode::Brazil}, {"merge-mesh", AdaptiveFCMode::MergeMesh},
            {"merge-bank", AdaptiveFCMode::MergeBank}, {"merge-null", AdaptiveFCMode::MergeBrazil},
            {"band-cleanup", AdaptiveFCMode::BrazilCleanup}, {"print-mesh", AdaptiveFCMode::PrintMesh}}
        : std::map<std::string, AdaptiveFCMode>{
            {"build-mesh", AdaptiveFCMode::BuildMesh}, {"init-bank", AdaptiveFCMode::InitBank},
            {"print-bank", AdaptiveFCMode::PrintBank}, {"asimov", AdaptiveFCMode::Asimov},
            {"brazil", AdaptiveFCMode::Brazil}, {"merge-mesh", AdaptiveFCMode::MergeMesh},
            {"merge-bank", AdaptiveFCMode::MergeBank}, {"merge-brazil", AdaptiveFCMode::MergeBrazil},
            {"brazil-cleanup", AdaptiveFCMode::BrazilCleanup}, {"print-mesh", AdaptiveFCMode::PrintMesh}};
    PROfit::AdaptiveFCConfig acfg;
    const auto mode_it = modes.find(mode_str);
    if (mode_it == modes.end()) {
        // The CLI already restricts --mode; this guards any other caller.
        log<LOG_ERROR>(L"%1% || %2%: unknown --mode '%3%'.") % __func__ % command % mode_str.c_str();
        exit(EXIT_FAILURE);
    }
    acfg.mode = mode_it->second;
    acfg.statistic = cls ? PROfit::AFCStatistic::CLs : PROfit::AFCStatistic::FC;
    acfg.n_throws = options.afc_n_throws;
    if (options.afc_prepass_initial.size() == 1) {
        acfg.prepass_amr_initial_x = options.afc_prepass_initial[0];
        acfg.prepass_amr_initial_y = options.afc_prepass_initial[0];
    } else if (options.afc_prepass_initial.size() >= 2) {
        acfg.prepass_amr_initial_x = options.afc_prepass_initial[0];
        acfg.prepass_amr_initial_y = options.afc_prepass_initial[1];
    }
    acfg.prepass_amr_levels    = options.afc_prepass_levels;
    acfg.prepass_delta_widen   = options.afc_prepass_delta;
    acfg.prepass_contour_levels = cls ? options.cls_prepass_contour_levels : options.afc_prepass_contour_levels;
    acfg.p_thresh        = options.afc_p_thresh;
    acfg.baseline_level  = options.afc_baseline_level;
    acfg.stat_only_throws = options.afc_stat_only_throws;
    acfg.xvar = options.afc_xvar;
    acfg.yvar = options.afc_yvar;
    acfg.xvar_explicit = cmd->get_option("--xvar")->count() > 0;
    acfg.yvar_explicit = cmd->get_option("--yvar")->count() > 0;
    acfg.phys_lb = metric.GetModel().lb;
    acfg.phys_ub = metric.GetModel().ub;
    if (!cls) acfg.legacy_nuisance_pin = options.afc_legacy_nuisance_pin;
    acfg.profile_params = options.afc_profile_params;
    acfg.cls_null_point = options.cls_null_point;
    acfg.cls_profile_pinned = cls && options.cls_profile_mode == "pinned";
    if (cls) {
        acfg.cell_list        = options.cls_cell_list;
        acfg.null_full_throws = options.cls_null_full_throws;
        acfg.cell_list_halo   = options.cls_cell_list_halo;
        acfg.write_topup_list = options.cls_write_topup_list;
        acfg.cleanup_observed = options.cls_cleanup_observed;
        acfg.prepass_target   = options.cls_prepass_target;
    }
    acfg.force = options.force;
    acfg.data_fitconfig = fitConfig;
    acfg.x_lo = options.afc_xlo; acfg.x_hi = options.afc_xhi;
    acfg.y_lo = options.afc_ylo; acfg.y_hi = options.afc_yhi;
    acfg.logx = options.afc_logx; acfg.logy = options.afc_logy;
    acfg.output_tag = options.final_output_tag;
    acfg.chi2 = options.chi2;
    acfg.binned = !options.eventbyevent;
    acfg.shape_only = options.shapeonly;
    acfg.cl_targets = cls ? options.cls_cl_targets : options.afc_cl_targets;
    acfg.wilson_eps = options.afc_wilson_eps;
    acfg.n_pe_min = options.afc_n_pe_min;
    acfg.n_pe_max = options.afc_n_pe_max;
    acfg.update_layer = options.afc_update_layer;
    acfg.only_layer = options.afc_only_layer;
    acfg.n_brazil_throws = cls ? options.cls_n_null_throws : options.afc_n_brazil_throws;
    acfg.band_flag = options.afc_flag;
    const bool draws_band = acfg.mode == AdaptiveFCMode::Brazil || acfg.mode == AdaptiveFCMode::MergeBrazil
                         || (cls && acfg.mode == AdaptiveFCMode::Asimov);
    if (!options.afc_flag.empty() && !draws_band) {
        log<LOG_WARNING>(L"%1% || %2%: --flag %3% only styles the band PDF; ignored for --mode %4%.")
            % __func__ % command % options.afc_flag.c_str() % mode_str.c_str();
    }
    acfg.roi_band = options.afc_roi_band;
    acfg.cleanup_quantiles = options.afc_cleanup_quantiles;
    acfg.cleanup_halo      = options.afc_cleanup_halo;
    if (cls) {
        for (float cl : acfg.cl_targets) {
            if (!(cl > 0.0f && cl < 1.0f)) {
                log<LOG_ERROR>(L"%1% || freq-cls: --cl takes fractions in (0, 1), e.g. 0.95; got %2%.") % __func__ % cl;
                exit(EXIT_FAILURE);
            }
        }
    }

    // Expand --merge-input entries: each may be a literal filename or a
    // glob pattern (quoted through the shell, e.g. 'run*_mesh.bin').
    // Unmatched patterns are kept verbatim so the merge modes report a
    // clean per-file load error instead of silently shrinking the list.
    for (const auto &pattern : options.afc_merge_inputs) {
        glob_t g;
        const int rc = glob(pattern.c_str(), GLOB_TILDE, nullptr, &g);
        if (rc == 0 && g.gl_pathc > 0) {
            for (size_t p = 0; p < g.gl_pathc; ++p)
                acfg.merge_inputs.push_back(g.gl_pathv[p]);
        } else {
            acfg.merge_inputs.push_back(pattern);
        }
        globfree(&g);
    }
    // Dedupe while preserving order (a glob plus an explicit filename can
    // both match the same artifact).
    {
        std::set<std::string> seen_inputs;
        std::vector<std::string> uniq;
        for (auto &f : acfg.merge_inputs)
            if (seen_inputs.insert(f).second) uniq.push_back(f);
        acfg.merge_inputs = std::move(uniq);
    }
    if (!acfg.merge_inputs.empty()) {
        log<LOG_INFO>(L"%1% || %2%: %3% merge input(s) after glob expansion.")
            % __func__ % command % (int)acfg.merge_inputs.size();
    }

    // Outer "AFC throws" bar is only meaningful for build-mesh (the prepass
    // throws each tick this bar via generate_throws). Other modes (init-bank,
    // print-bank, asimov, brazil) create their own dedicated bars sized for
    // the work they actually do — they don't use this one. Starting its
    // display in those modes leaves "AFC throws X/N_throws" frozen above
    // the real bar and looks like overcounting. So: skip display for
    // non-BuildMesh and skip the round-up at finish.
    const bool needs_outer_throws_bar =
        (acfg.mode == AdaptiveFCMode::BuildMesh);
    std::vector<std::pair<int, std::string>> afc_PB_configs;
    afc_PB_configs.push_back({
        needs_outer_throws_bar ? acfg.n_throws : 1,
        "AFC throws"});
    MultiPROgressBar afc_progress(afc_PB_configs);
    if (needs_outer_throws_bar) {
        afc_progress.initialize_display();
        afc_progress.start_display_thread();
    }

    PROfit::AdaptiveFCResult ares = PROfit::run_adaptive_fc(
        config, prop, metric.GetSysts(), scanFitConfig,
        myseed, fakeDataParams, data, acfg, options.nthread, afc_progress);

    if (needs_outer_throws_bar) afc_progress.finish_all();
    else                         afc_progress.finish_all(false);
    log<LOG_INFO>(L"%1% || %2% done: throws=%3%, meta_cells=%4% (baseline=%5%, refined=%6%), "
                  L"diag=%7%, bank=%8% (pes=%9%, mean/cell=%10%, topped_up=%11%, capped=%12%).")
        % __func__ % command % ares.n_throws_done % ares.n_meta_cells
        % ares.n_baseline_cells % ares.n_refined_cells % ares.diag_root_path.c_str()
        % (ares.bank_path.empty() ? "<not written>" : ares.bank_path.c_str())
        % (int64_t)ares.total_pes_generated % ares.mean_pes_per_cell
        % ares.cells_topped_up % ares.cells_hit_n_pe_max;

    if (!ares.ok) {
        log<LOG_ERROR>(L"%1% || %2% --mode %3% failed (see errors above).")
            % __func__ % command % mode_str.c_str();
        exit(EXIT_FAILURE);
    }
}

void run_afc(const PROconfig &config, const PROpeller &prop, PROmetric &metric, const PROdata &data, const Eigen::VectorXf &fakeDataParams, const PROfitterConfig &fitConfig, const PROfitterConfig &scanFitConfig, const PROpt &options, PROseed &myseed) {
    run_adaptive(config, prop, metric, data, fakeDataParams, fitConfig, scanFitConfig, options, myseed, false);
}

void run_cls(const PROconfig &config, const PROpeller &prop, PROmetric &metric, const PROdata &data, const Eigen::VectorXf &fakeDataParams, const PROfitterConfig &fitConfig, const PROfitterConfig &scanFitConfig, const PROpt &options, PROseed &myseed) {
    run_adaptive(config, prop, metric, data, fakeDataParams, fitConfig, scanFitConfig, options, myseed, true);
}
