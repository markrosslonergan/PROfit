#include "PROfit_common.h"
#include "TROOT.h"

log_level_t GLOBAL_LEVEL = LOG_INFO;
log_level_t FILE_LEVEL = LOG_INFO;

std::wostream *OSTREAM = &wcout;

std::wofstream LOG_FILE_STREAM;
bool LOGGING_TO_FILE = false;

int main(int argc, char* argv[])
{
    auto start_time = std::chrono::high_resolution_clock::now();

    gStyle->SetOptStat(0);

    // Define options
    PROpt options(argc, argv);

    // Canonicalize the metric name once, right here: every downstream consumer
    // (metric dispatch, resolve_fit_presets, PROjector, FC/AFC workers) sees the
    // canonical spelling (neyman/pearson/CNP/poisson); legacy aliases
    // (PROchi/PROCNP/Poisson) warn once and map.
    options.chi2 = PROmetric::canonicalizeMetricName(options.chi2);
    // Several stages open files and build TTreeFormulas from worker threads (DetVar processing).
    ROOT::EnableThreadSafety();
    PROsyst::spline2cov_throws = options.syst_throws;
    PROsyst::spline2cov_nthreads = options.nthread;

    log<LOG_WARNING>(L" %1% ") % getIcon().c_str();

    // Grid submission dispatches here, BEFORE PROconfig/CAF/syst setup: it
    // only needs the XML path and tags, not the loaded analysis.
    if(*options.proletariat_command) return run_proletariat(options);

    log<LOG_WARNING>(L"%1% || ##################################################################") % __func__  ;
    log<LOG_WARNING>(L"%1% || ####################### PROfit version v%2% ######################") % __func__ % PROJECT_VERSION_STR ;
    log<LOG_WARNING>(L"%1% || ##################################################################") % __func__  ;
    log<LOG_WARNING>(L"%1% || PROfit commandline input arguments. xml: %2%, tag: %3%, output %4%, nthread: %5% ") % __func__ % options.xmlname.c_str() % options.analysis_tag.c_str() % options.output_tag.c_str() % options.nthread ;
    log<LOG_WARNING>(L"%1% || PROfit chi2 metric: %2% (%3%)") % __func__ % options.chi2.c_str() % (options.chi2_user_set ? "-c" : "default");

    //Initilize configuration from the XML;
    // fit_variable (-1 unless --fit-variable was given) overrides the XML's fit="true" binning.
    // XML validation throws std::invalid_argument: report it as an input error, not a crash.
    std::unique_ptr<PROconfig> config_owner;
    try {
        config_owner = std::make_unique<PROconfig>(options.xmlname, options.rateonly, options.fit_variable);
    } catch(const std::exception &e) {
        log<LOG_ERROR>(L"%1% || Invalid configuration %2%: %3%") % __func__ % options.xmlname.c_str() % e.what();
        return EXIT_FAILURE;
    }
    PROconfig &config = *config_owner;

    // Process input files, save in prop and systsstructs
    PROpeller prop;
    std::vector<std::vector<SystStruct>> systsstructs;
    run_process(prop, systsstructs, config, options);

    //Before building, if we fixed a nuisence parameter to a value, lets shift to that value.
    for(auto &sys: options.fixed_params){
           float def = config.m_mcgen_variation_prior_centers.count(sys) ? config.m_mcgen_variation_prior_centers[sys] : 0.0;
           config.m_mcgen_variation_prior_centers[sys]= options.cv_injected_systs.count(sys) ? options.cv_injected_systs.at(sys) : def ;
    }

    // Build internal objects: PROseed, PROmodel, and PROsyst
    PROseed myseed(options.nthread, options.global_seed);
    std::unique_ptr<PROmodel> model = get_model_from_string(config, prop);
    std::vector<PROsyst> variable_systs;
    for(size_t i = 0; i < config.m_num_variables; ++i){
        if(config.m_channel_variable_plot_bool.at(i) || i == config.i_prime){ 
            variable_systs.emplace_back(prop, config, systsstructs.at(i), options.shapeonly, i, model.get(), nullptr);
        }else{
            variable_systs.emplace_back();
        }
    }

    // Setup parameter vectors pre-exclusion/subset of PROsyst (needed to make fake data)
    Eigen::VectorXf fake_data_osc_param_vector = model->default_val;
    Eigen::VectorXf fakedataparams = make_fakedata_params(fake_data_osc_param_vector, config, options, *model, variable_systs[config.i_prime]);

    // variable_data is data for all variable, data is data for i_prime
    std::vector<PROdata> variable_data;
    bool use_real_data = (!options.data_xml.empty() || config.m_has_data_section) && !options.use_fake_data;
    PROdata data = construct_data(variable_data, use_real_data, config, prop, *model, variable_systs, fakedataparams, options);
    stat_overlap_check(options, prop, *model, data, use_real_data);

    // Leave this after creating fake data so we can make fake data using systs that aren't
    // included in the fit.
    const std::vector<std::string> all_spline_names = variable_systs[config.i_prime].spline_names;
    include_or_exclude_systs(variable_systs, config, options);
    poisson_covariance_check(options, config, variable_systs[config.i_prime]);
    prior_correlation_check(config, variable_systs[config.i_prime], all_spline_names);
    norm_binning_check(config, variable_systs[config.i_prime]);
    // fakedataparams (the profile's injected-truth markers) must follow the fitted layout.
    fakedataparams = remap_spline_params(fakedataparams, model->nparams, all_spline_names, variable_systs[config.i_prime].spline_names);

    //***********************************************************************
    //******************** PROjector pre-fit / projected fit ****************
    //***********************************************************************
    // Everything PROjector changes about the inputs (covariance->spline promotion, data
    // masking, prior installation, physics fixing) happens inside this one helper so it
    // is in place before CVParams sizing, the bounds/--fix section, and the metric
    // construction below. See inc/PROjector.h for the scheme.
    options.projector_config.force = options.force;
    options.projector_config.shape_only = options.shapeonly;
    options.projector_config.lndet = options.lndet;
    options.projector_config.frozen_cov = options.cov_mode == PROconfig::CovarianceMode::Fixed;
    if(options.projector_config.active()) {
        if(!PROjectorSetup(options.projector_config, config, variable_systs[config.i_prime],
                    variable_data, data, fakedataparams, options.fixed_params, *model, options.chi2))
            exit(1);
    }

    // Fit region: same placement rules as PROjector (mask before any metric exists,
    // physics names into fixed_params before the bounds section). See inc/PROfitRegion.h.
    if(options.fit_region_config.active()) {
        // Physics is fixed at CV only where the constraint is evaluated (global, plot); profile,
        // surface, fc, ... scan or float their physics parameters as in any other fit.
        if(!*options.global_command && !*options.proplot_command) options.fit_region_config.float_physics = true;
        if(!FitRegionSetup(options.fit_region_config, config, variable_data, data, options.fixed_params, *model))
            exit(1);
    }

    empty_bin_check(config, options, prop, *model, variable_systs[config.i_prime], data, use_real_data);

    //Pysics parameter input
    //Spline CV  injection studies [NEED TO GO AFTER the remove exclude systs]
    Eigen::VectorXf fakeDataParams = Eigen::VectorXf::Constant(model->nparams + variable_systs[config.i_prime].GetNSplines(), 0);
    Eigen::VectorXf CVParams = Eigen::VectorXf::Constant(model->nparams + variable_systs[config.i_prime].GetNSplines(), 0);
    make_param_vectors(fakeDataParams, CVParams, config, options, *model, variable_systs[config.i_prime], fake_data_osc_param_vector);


    // Presets depend on the metric AND the model (analytic gradient availability), so
    // resolve them here, once both exist, rather than at command-line parse time.
    resolve_fit_presets(options, config, *model);

    log<LOG_INFO>(L"%1% || Starting from fit preset :  %2%.")% __func__ % options.fit_preset;
    for(auto &fit_pre: options.fit_preset){
        if (options.allowed_preset.find(fit_pre) == options.allowed_preset.end()) {
            log<LOG_ERROR>(L"%1% || ERROR allowed fit_presets are good, fast, sensitivity, overkill, grad-fast, grad-good, grad-deep or grad-overkill. You entred : %2%.")% __func__ % fit_pre.c_str();
            exit(1);
        }
    }
    //Some global minimizer params
    // This runs for the single best gobal fit
    PROfitterConfig fitConfig(options.global_fit_options, options.fit_preset.front(), false);



    //Some Scan minimizer params.
    // This runs lots during PROfile and surface.
    PROfitterConfig scanFitConfig(options.scan_fit_options, options.fit_preset.back(), true);

    // Apply --grad-mode to BOTH fit configurations. PROfitter::Fit calls
    // metric.setGradientMode(...) at the start of every fit, so the same flag
    // controls global fits, profile fits, surface fits, and FC fits uniformly.
    // An empty string (the default) keeps the PROfitterConfig default (analytic).
    // The double-parse here detects an unrecognised token: the parser returns
    // the fallback for unknown input, so calling it with two different
    // sentinels and comparing flags any input that wasn't matched against
    // either of them.
    if (!options.gradient_mode_str.empty()) {
        const PROmetric::GradientMode gmode_a =
            PROmetric::parseGradientMode(options.gradient_mode_str, PROmetric::GradientAnalytic);
        const PROmetric::GradientMode gmode_b =
            PROmetric::parseGradientMode(options.gradient_mode_str, PROmetric::GradientOneSidedFull);
        if (gmode_a != gmode_b) {
            log<LOG_WARNING>(L"%1% || Unknown --grad-mode '%2%'; using the default (analytic).")
                % __func__ % options.gradient_mode_str.c_str();
        }
        fitConfig.gradient_mode     = gmode_a;
        scanFitConfig.gradient_mode = gmode_a;
    }
    if ((options.ordering_octant_seeds || options.ordering_octant_polish)
        && model->degenerate_variants(model->default_val).empty())
        log<LOG_WARNING>(L"%1% || --ordering-octant-seeds/--ordering-octant-polish: model %2% has no ordering/octant mirrors (LBL models only); the flags do nothing here.")
            % __func__ % config.m_model_tag.c_str();
    if (options.ordering_octant_seeds) {
        fitConfig.ordering_octant_seeds = true;
        scanFitConfig.ordering_octant_seeds = true;
    }
    if (options.ordering_octant_polish) {
        fitConfig.ordering_octant_polish = true;
        scanFitConfig.ordering_octant_polish = true;
    }
    if (options.profile_nuisances) {
        if (options.chi2 != "poisson")
            log<LOG_WARNING>(L"%1% || --profile-nuisances is implemented for -c poisson only so far; with %2% the fits use the normal descent.")
                % __func__ % options.chi2.c_str();
        fitConfig.profile_nuisances = true;
        scanFitConfig.profile_nuisances = true;
    }
    log<LOG_INFO>(L"%1% || Gradient mode: %2% (global) / %3% (scan)") % __func__
        % PROmetric::gradientModeName(fitConfig.gradient_mode)
        % PROmetric::gradientModeName(scanFitConfig.gradient_mode);

    size_t N_params = model->nparams+variable_systs[config.i_prime].GetNSplines();
    Eigen::VectorXf global_lb = Eigen::VectorXf::Constant(N_params, -3.0);
    Eigen::VectorXf global_ub = Eigen::VectorXf::Constant(N_params, 3.0);
    std::vector<int> global_fixed(N_params, 0); 
    // Before set_global_bounds: the reference check reads the model's XML ranges, not --fix pins.
    set_covariance_options(config, options, *model, variable_systs[config.i_prime]);
    set_global_bounds(global_lb, global_ub, global_fixed, config, options, *model, variable_systs[config.i_prime], CVParams);
    prior_sampler_check(config, variable_systs);

    //Metric Time
    //Metrics are for i_prime only for now
    // MakeMetric is the single construction point shared with every
    // pseudo-experiment path, so fc/brazil/fc-adaptive metrics carry the same
    // options (incl. --shapeonly) as this data-fit metric.
    PROmetric *metric = MakeMetric(options.chi2, config, prop, &(variable_systs[config.i_prime]), *model, data,
                                   options.eventbyevent ? PROmetric::EventByEvent : PROmetric::BinnedChi2,
                                   options.shapeonly).release();
    if(!metric) abort();

    // Set color palette for covar and correlation matrices
    set_matrix_palette();

    //***********************************************************************
    //***********************************************************************
    //********************     Run Subcommands    ***************************
    //***********************************************************************
    //***********************************************************************
    
    Eigen::VectorXf global_fit_result;
    float global_fit_chi2 = -1;

    if(*options.proplot_command){
        run_plot(config, prop, *metric, *model, variable_systs, CVParams, fakeDataParams, fake_data_osc_param_vector, variable_data, global_fixed, options);
    }
    if(*options.global_command){
        run_global(global_fit_chi2, global_fit_result, config, prop, *metric, data, CVParams, global_lb, global_ub, global_fixed, fitConfig, options);
    }
    if(*options.profile_command){
        run_profile(global_fit_chi2, global_fit_result, config, prop, *metric, data, CVParams, fakedataparams, global_lb, global_ub, global_fixed, fitConfig, scanFitConfig, options, myseed);
    }
    if(*options.surface_command ){
        run_surface(global_fit_chi2, global_fit_result, config, prop, *metric, data, CVParams, fakeDataParams, global_lb, global_ub, global_fixed, fitConfig, scanFitConfig, options, myseed);
    }
    if(*options.profc_command) {
        run_fc(config, prop, *metric, data, CVParams, fakeDataParams, global_lb, global_ub, global_fixed, fitConfig, scanFitConfig, options, myseed);
    }
    if(*options.afc_command) {
        run_afc(config, prop, *metric, data, fakeDataParams, fitConfig, scanFitConfig, options, myseed);
    }
    if(*options.mcmc_command) {
        run_mcmc(config, *metric, global_lb, global_ub, fitConfig, options, myseed);
    }
    if(*options.bench_command) {
        run_bench(config, prop, *metric, data, fakeDataParams, fitConfig, options);
    }
    if(*options.protest_command){
        run_test(config, prop, *metric, data, CVParams);
    }

    print_global_fit_results(global_fit_chi2, global_fit_result, config, options, *metric);

    delete metric;
    auto stop_time = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::seconds>(stop_time - start_time);
    log<LOG_INFO>(L"%1% || Total run time: %2% seconds") % __func__ % duration.count();

    return 0;
}
