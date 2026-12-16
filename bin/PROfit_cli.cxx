#include "PROfit_common.h"

PROpt::PROpt(int argc, char **argv) {
        //Global Arguments for all PROfit enables subcommands.
        app.add_option("-x,--xml", xmlname, "Input PROfit XML configuration file.")->required();
        app.add_option("-t,--tag", analysis_tag, "Analysis Tag used for output identification.")->default_str("PROfit");
        app.add_option("-v,--verbosity", GLOBAL_LEVEL, "Verbosity Level [1-4]->[Error,Warning,Info,Debug].")->default_val(GLOBAL_LEVEL);
        app.add_option("-l,--log", log_file, "File to save log to. Warning: Will overwrite this file.");
        app.add_option("-w,--file-verbosity", FILE_LEVEL, "File (log) Verbosity Level [1-4]->[Error,Warning,Info,Debug].")->default_val(static_cast<log_level_t>(-1));
        app.add_flag("-b,--progress", progress_bar, "Use a progress bar when applicable.");
        app.add_option("-o,--output", output_tag,"Additional output filename quantifier")->default_str("v1");
        app.add_option("--required-version", required_version, "Refuse to run unless this is exactly this PROfit version, e.g. v3.0.5 or 3.0.5-dev (leading v optional). A -dev build only matches its full -dev string. Useful in --config run cards.");
        app.add_option("-n, --nthread", nthread, "Number of threads to parallelize over.")->default_val(1);
        app.add_option("-m,--max", maxevents, "Currently unused. To limit the events read, use <MCFile maxevents=> or partial_load_frac= in the XML.");
        app.add_option("--syst-throws", syst_throws, "Number of random throws per spline when converting splines to covariance matrices (spline_to_covariance systematics, and the plot fractional-systematics/covariance breakdowns). Only used where the conversion has no closed form (visible-decay models, quadratic spline groups); every other spline is converted exactly. Default 500.")->check(CLI::PositiveNumber);
        CLI::Option *chi2_opt = app.add_option("-c, --chi2", chi2,"Which chi2 function to use. Options: CNP (default; stat cov = 3/(1/data + 2/prediction)), neyman (stat cov = diag(data)), pearson (stat cov = diag(prediction)), poisson. Legacy aliases PROchi, PROCNP, Poisson accepted.")->default_str("CNP");
        app.add_option("-d, --data", data_xml, "Load real data from a separate data XML instead of the Asimov/injected fake data. Used by every subcommand; takes precedence over an embedded <data> section.")->default_str("");
        app.add_option("-i, --inject", fake_data_osc_params, "Physics parameters to inject as fake-data true signal. Example: dmsq 3 sinsq2thmm 0.25")->expected(-1);
        app.add_option("--inject-data", inject_data_osc_params, "Physics parameters to inject into real data by reweighting it with the data config's own <model> (a <model> inside <data>, or <data inherit_model=\"true\">). Requires real data (-d/--data or an embedded <data> section) and cannot be used with fc, fc-adaptive or freq-cls. Example: dmsq 3 sinsq2thmm 0.25")->expected(-1);
        app.add_option("--inject-cv", cv_osc_params, "Physics parameters to inject as CV. Example: dmsq 3 sinsq2thmm 0.25")->expected(-1);
        app.add_option("--fix", fixed_params, "Fix Certain Physics or Systematics parameters. Fixed to CV.");
        app.add_option("-s, --seed", global_seed, "A global seed for PROseed rng. Default to -1 for hardware rng seed.")->default_val(-1);
        CLI::Option *preset_opt = app.add_option("-p,--preset", fit_preset, "Preset fitting params. Available `fast`, `good`, `overkill`, `sensitivity`, plus the analytic-gradient presets `grad-fast`, `grad-good`, `grad-deep`, `grad-overkill`. Takes up to a vector of 2, first for global. 2nd for scan. Defaults to `grad-good` for both when the analytic gradient is available, and to `good` for both when it is not (--event-by-event, or a model without closed-form get_probs_grad such as LBL).");
        app.add_option("--fit-options", global_fit_options, "Parameters for single, detailed global best fit LBFGSB. See PROfitter.h or run --fit-help for available settings.");
        app.add_option("--scan-fit-options", scan_fit_options, "Parameters for simpier, multiple best fits in PROfile/surface LBFGSB.");
        app.add_flag("--fit-help", show_fit_help, "Show detailed help for all fitting parameters (L-BFGS-B, PSO, MCMC, etc.)");
        app.add_option("--grad-mode", gradient_mode_str,
                       "Gradient evaluation strategy passed to the metric. One of: "
                       "central-full (central FD on full chi^2; most accurate FD, slowest), "
                       "one-sided-full (forward FD on full chi^2; ~2x faster, O(h)), "
                       "central-lin (central FD on delta only, M frozen at base; Gauss-Newton, ~5-10x), "
                       "one-sided-lin (forward FD on delta only, M frozen at base; ~10-20x), "
                       "analytic (DEFAULT; exact closed-form gradient incl. the dM/dtheta term; no FD truncation, "
                       "no extra spectrum fills; binned strategies only — the event-by-event strategy falls back to "
                       "central-lin (pearson and CNP event-by-event to one-sided-full), with a warning). "
                       "Applies to every fit (global, scan, FC).")
            ->default_str("");

        app.add_option("--inject-systs", injected_systs, "Systematic shifts to inject. Map of name and shift value in sigmas. Only spline systs are supported right now.");
        app.add_option("--inject-systs-cv", cv_injected_systs, "Systematic shifts to inject.  as CV Map of name and shift value in sigmas. Only spline systs are supported right now.");
        app.add_option("--syst-list", syst_list, "Override list of systematics to use (note: all systs must be in the xml).");
        app.add_option("--exclude-systs", systs_excluded, "List of systematics to exclude.")->excludes("--syst-list"); 

        app.add_flag("--use-fake-data", use_fake_data, "Ignore any data XML or embedded <data> section and use fake (MC) data instead.");
        app.add_flag("--poisson-throw", poisson_throw, "Do a Poisson stats throw of fake data.");
        app.add_flag("--pseudo-experiment", pseudo_experiment,
            "Generate a true FC-style pseudo-experiment as fake data: spline Gaussian pulls (rejection-sampled "
            "within each spline's restrict bounds) + covariance-systematic bin shifts via Cholesky factor of the "
            "total covariance + Poisson stats variation. Combines with --inject (the injection sets the underlying "
            "truth signal) and --inject-systs (those splines are held at their injected value, all others are thrown). "
            "Applied only to the i_prime variable. Mutually informative with --poisson-throw, but "
            "the pseudo-experiment already includes its own Poisson step — passing both is redundant.");
        app.add_flag("--scale-by-width", binwidth_scale, "Scale histgrams by 1/(bin width).");
        app.add_flag("--data-mc-ratio", data_mc_ratio, "Ratio panels of the global and profile spectra show data over pre-fit MC instead of data over the best fit.");
        app.add_option("--scale", scale_arg, "Scale detector POT by a given value: <pattern> <factor> pairs, pattern matched against subchannel fullnames as an unanchored regex (plain substrings work).");
        app.add_option("--plot-bounds", bound_list, "Plot bounds, set by  string float pairs. Available strings are ymax,ratmin,ratmax."); 
        app.add_flag("--plot-ratios", plot_channel_ratios,
            "Also draw channel-to-channel ratio spectra within each detector (plot, "
            "global and profile). The two channels must share the same binning for the "
            "ratio to be defined; pairs with different binning are skipped and logged "
            "as a warning.");

        app.add_flag("--event-by-event", eventbyevent, "Do you want to weight event-by-event?");
        app.add_flag("--statonly", statonly, "Run a stats only surface instead of fitting systematics");
        app.add_flag("--force", force,"Force loading binary data even if hash is incorrect (Be Careful!)");
        app.add_flag("--no-xrootd", noxrootd,"Read /pnfs paths as local files instead of rewriting them to XRootD URLs (the rewriting is on by default).");
        app.add_flag("--syst-only", systs_only, "Force fitting over nuisance parameters only, currently just --fix's them");
        app.add_flag("--area-norm", area_normalized, "Make area normalized histograms.");
        app.add_flag("--legend-counts", legend_counts, "Append each stacked subchannel's integrated event count to its legend entry (plot, global and profile stacks).");

        // PROjector: two-stage pre-fit / projected fit (see inc/PROjector.h for the scheme).
        CLI::Option *projector_prefit_opt = app.add_option("--projector-prefit", projector_config.prefit_pattern,
            "PROjector stage 1: wildcard (unanchored regex; plain substrings work, quote it in the shell) matching the subchannels to PRE-FIT (whole "
            "channels only, e.g. a detector name). Covariance systematics are promoted to "
            "eigenmode splines, the data is masked to the matched channels, physics parameters "
            "are fixed at CV, and running the 'global' subcommand writes the nuisance posterior "
            "to <tag>_<output>_PROjector_constraint.bin.");
        app.add_option("--projector", projector_config.constraint_file,
            "PROjector stage 2: path to a constraint file from --projector-prefit. The pre-fit "
            "channels are masked OUT and the saved nuisance posterior is used as a correlated "
            "prior; any subcommand (global, profile, surface, plot, ...) then runs the projected "
            "fit. Requires the same XML/binaries and systematic selection as the pre-fit.")
            ->excludes(projector_prefit_opt);
        app.add_option("--projector-knobs", projector_config.num_decomp_knobs,
            "PROjector: number of covariance eigenmodes promoted to spline knobs in the pre-fit "
            "(-1 = every mode above 1e-4 of the largest). Smaller modes are never dropped: they stay "
            "in the fit as the residual covariance PROjector_cov_resid_cov. Stored in the constraint file and "
            "reused automatically in stage 2.")->default_val(-1);
        app.add_option("--projector-keep-cov", projector_config.keep_covariance,
            "PROjector: covariance systematics to NOT promote (they stay as unconstrained "
            "covariance in both stages, e.g. detector-local systematics with no near/far correlation).");
        app.add_flag("--projector-drop-residual", projector_config.drop_residual,
            "PROjector pre-fit: drop the covariance modes that are not promoted to knobs instead of keeping them as "
            "the residual covariance PROjector_cov_resid_cov. Needed for -c poisson, which has no covariance term. "
            "The log states the share of the variance dropped. Stored in the constraint file and reused in stage 2.");
        app.add_flag("--projector-float-physics", projector_config.float_physics,
            "PROjector pre-fit: float the physics parameters instead of fixing them at CV; the "
            "saved posterior is then the physics-marginalized nuisance covariance.");

        auto* shape_flag = app.add_flag("--shapeonly,--shape-only", shapeonly,
                "Shape-only analysis: the prediction is rescaled onto the data's integral in every channel before the chi2 "
                "(data untouched), and every systematic (splines and all covariance sources) is projected onto per-channel shape. "
                "Implies --area-norm for the plots. fc / brazil / fc-adaptive inherit the flag.");
        const bool variable_default = PROconfig::kDefaultCovarianceMode == PROconfig::CovarianceMode::Variable;
        auto *variable_cov_flag = app.add_flag("--variable-cov", variable_cov,
                std::string("Covariance mode (neyman / pearson / CNP): rebuild the covariance M from the prediction at every tested "
                "point")+(variable_default ? " (the default)." : ".")+" Exclusive with --fixed-cov.");
        app.add_flag("--fixed-cov,--frozen-cov", fixed_cov,
                std::string("Covariance mode (neyman / pearson / CNP): hold the whole covariance M (statistical + systematic) at its "
                "value at the --cov-reference prediction for every tested point")+(variable_default ? "." : " (the default).")
                +" Exclusive with --variable-cov.")
            ->excludes(variable_cov_flag);
        app.add_flag("--lndet", lndet,
                "Add ln det M to chi2 (neyman / pearson / CNP), the term -2 ln L of a Gaussian carries; in either covariance mode, "
                "though with --fixed-cov it is a constant. Without it a variable M leans the fit towards larger predictions. "
                "Reported relative to ln det M at --cov-reference.");
        app.add_option("--cov-reference", cov_reference,
                "Reference point for --fixed-cov and the --lndet offset: name/value pairs (physics in physical units, splines in "
                "sigma). Unlisted physics at the model defaults, splines at their prior centres. Example: dmsq_31 2.5e-3 sinsqt23 0.55")
            ->expected(-1);
        app.add_option("--cov-reference-file", cov_reference_file,
                "Take the --fixed-cov / --lndet reference point from a <tag>_<out>_global_fit.txt written by an earlier fit "
                "(values as written there: physics in the fit's own units, log10 where the model uses log10; splines by name or "
                "plotname). --cov-reference pairs given alongside override single parameters.")
            ->check(CLI::ExistingFile);
        app.add_flag("--ordering-octant-seeds", ordering_octant_seeds,
                "LBL models only: start every fit (global, profile, surface, adaptive mesh, fc) also from the four mass-ordering x "
                "theta23-octant variants of each of its start points (every seed and the best Latin/swarm point), and polish every "
                "harmonic-scan minimum from its variants. No effect on other models. Same as --fit-options/--scan-fit-options "
                "ordering_octant_seeds 1.");
        app.add_flag("--ordering-octant-polish", ordering_octant_polish,
                "LBL models only: after its usual descents, every fit (global, profile, surface, adaptive mesh, fc) refines once "
                "more from the three mass-ordering x theta23-octant variants of its best point (3 extra descents per fit). "
                "Independent of --ordering-octant-seeds: use either or both. No effect on other models. Same as "
                "--fit-options/--scan-fit-options ordering_octant_polish 1.");
        app.add_flag("--profile-nuisances", profile_nuisances,
                "-c poisson only (so far): every local descent runs L-BFGS-B over the free physics parameters only and, at "
                "each physics point, solves the nuisances by damped Gauss-Newton steps on the full Hessian. For many "
                "nuisances whose data constraints mix them. Default off. Same as --fit-options/--scan-fit-options "
                "profile_nuisances 1.");
        auto* rate_flag = app.add_flag("--rateonly", rateonly, "Run a rate only analysis");
        app.add_option("--fit-variable", fit_variable,
                "Index of the variable to fit, overriding the XML's fit=\"true\" binning. Variables are numbered from 0 within a channel, <bins2D> first then <bins>. No re-`process` is needed: all variables are already in the cached binaries.");
        shape_flag->excludes(rate_flag);

        //PROcess, into binary data [Do this once first!]
        process_command = app.add_subcommand("process", "PROcess the MC and systematics in root files into binary data for future rapid loading.");

        //PROsurf, make a 2D surface scan of physics parameters
        surface_command = app.add_subcommand("surface", "Make a 2D surface scan of two physics parameters, profiling over all others.");
        surface_command->add_option("-g, --grid", grid_size, "Set grid size. If one dimension passed, grid assumed to be square, else rectangular")->expected(0, 2)->default_val(40);
        surface_command->add_option("--xvar", xvar, "Name of variable to put on x-axis")->default_val("sinsq2thmm");
        surface_command->add_option("--yvar", yvar, "Name of variable to put on x-axis")->default_val("dmsq");
        xlim_opt = surface_command->add_option("--xlims", xlims, "Limits for x-axis");
        ylim_opt = surface_command->add_option("--ylims", ylims, "Limits for y-axis");
        surface_command->add_option("--xlo", xlo, "Lower limit for x-axis")->excludes(xlim_opt)->default_val(1e-4);
        surface_command->add_option("--xhi", xhi, "Upper limit for x-axis")->excludes(xlim_opt)->default_val(1);
        surface_command->add_option("--ylo", ylo, "Lower limit for y-axis")->excludes(ylim_opt)->default_val(1e-2);
        surface_command->add_option("--yhi", yhi, "Upper limit for y-axis")->excludes(ylim_opt)->default_val(1e2);
        surface_command->add_option("--xlabel", xlabel, "X-axis label");
        surface_command->add_option("--ylabel", ylabel, "Y-axis label");
        surface_command->add_flag("--logx,!--linx", logx, "Specify if x-axis is logarithmic or linear (default log)");
        surface_command->add_flag("--logy,!--liny", logy, "Specify if y-axis is logarithmic or linear (default log)");
        surface_command->add_flag("--brazil-band", run_brazil, "Run throws of stats+systs for a Brazil band: per-cell delta chi2 quantiles (TH2Ds surf02/16/50/84/98) and each throw (brazil_throw_surf_<i>) are written to _surf.root; nothing is drawn. Throws use the dense -g grid, also with --surface-amr");
        surface_command->add_option("--n-brazil-throws", n_brazil_throws, "Number of throws for the Brazil band")->needs("--brazil-band")->default_val(1000);
        surface_command->add_flag("--stat-throws", statonly_brazil, "Only do stat throws for the Brazil band")->needs("--brazil-band");
        surface_command->add_flag("--single-throw", single_brazil, "Only run a single iteration of the Brazil band")->needs("--brazil-band");
        surface_command->add_flag("--only-throw", only_brazil, "Only run Brazil band throws and not the nominal surface")->needs("--brazil-band");
        surface_command->add_option("--from-many", brazil_throws, "Make the Brazil band from many _surf.root files, reading brazil_throw_surf_0 from each (make them with --single-throw --only-throw, one --seed/-o per job)")->needs("--brazil-band");
        surface_command->add_option("--curve-mode", procurve_points , "Make a PROcurve plot from param A to param B.");
        surface_command->add_flag("--surface-amr", use_surface_amr, "Use adaptive-mesh-refinement (PROmesh) instead of the fixed dense grid. Concentrates fits near the target chi^2 contour for ~6-8x wall-time win on equivalent contour quality.");
        surface_command->add_option("--amr-initial", amr_initial, "AMR coarsest grid size (NxN). Default 10.")->default_val(10);
        surface_command->add_option("--amr-levels", amr_levels, "AMR refinement depth. Effective resolution along the contour is amr_initial * 2^amr_levels. Default 3.")->default_val(3);
        surface_command->add_option("--amr-delta", amr_delta, "AMR straddle-band widening (chi^2 units). Refines a cell if any corner is within delta of any contour level. Default 0.5.")->default_val(0.5f);
        surface_command->add_option("--amr-levels-chi2", amr_contour_levels, "Vector of Delta-chi^2 target levels for AMR contour finding. Default {4.61} = 90% CL at 2 dof. Pass e.g. --amr-levels-chi2 2.30 5.99 11.83 for 1/2/3 sigma in one pass.");

        //PROfile, make N profile'd chi^2 for each physics and nuisence parameters
        profile_command = app.add_subcommand("profile", "Make a 1D profiled chi2 for each physics and nuisence parameter.");
        profile_command->add_flag("--mcmc-prefit", MCMC_prefit_errors, "Use MCMC to sample the systematic priors for the pre-fit error band.");
        profile_command->add_flag("--mcmc-correlations", mcmc_correlations,
            "Also run the post-fit MCMC over every free parameter, physics included, for the "
            "post-fit correlation matrix (_postfit_correlation_matrix.pdf), its autocorrelation PDF "
            "and the _mcmc_chain TTree. Off by default: it is about half the post-fit MCMC time. The "
            "post-fit band, spline posteriors and nuisance-only correlations come from the band chain "
            "and are always made.");
        profile_command->add_flag("--legacy-postfit-error", legacy_postfit_errors,
            "Legacy (pre-v3.0) post-fit error band: posterior MCMC throws of the spline nuisances "
            "around the best fit, but with PRIOR (unconstrained) throws of the covariance-type "
            "systematics instead of the data-constrained posterior pull, and no center shift. "
            "The legacy curve and band are drawn green instead of the usual post-fit red. "
            "Not statistically correct; for studies and reproducing old plots.");
        profile_command->add_flag("--probe", use_probe, "Use PRObe adaptive importance sampling instead of the legacy 18-uniform scan.");
        profile_command->add_option("--probe-chunks", n_probe_chunks, "When --probe is set, split each physics parameter scan into N parallel chunks. Default 1 (no chunking). Useful only when physics scans are the wall-time bottleneck and you have spare threads beyond nuisance work. Hard-capped at nthreads.")->default_val(1);
        profile_command->add_flag("--profile-timing", profile_timing, "Emit a scan-timing summary at end of PROfile (per-fit cost, parallel efficiency, latin/PSO/LBFGS breakdown). Diagnostic only.");

        //PROplot, plot things
        proplot_command = app.add_subcommand("plot", "Make plots of CV, or injected point with error bars and covariance.");
        proplot_command->add_flag("--with-splines", with_splines, "Include graphs of splines in output.");
        proplot_command->add_flag("--with-subcovar", with_subcovar,
            "As --with-covar, plus the uncollapsed (per-subchannel) matrices: <tag>_PROplot_Covar.pdf "
            "then holds every matrix. Off by default: slow to build, and the PDF gets very large.");
        proplot_command->add_flag("--with-covar", with_covar,
            "Generate the collapsed covariance/correlation matrix plots (<tag>_PROplot_Covar.pdf and the "
            "Covariance directory in the ROOT output). Off by default: with many "
            "bins/systematics these are slow to build and produce very large PDFs.");
        proplot_command->add_flag("--no-frac-syst", no_frac_syst,
            "Skip the fractional-systematics breakdown/ratio PDFs. When combined with the "
            "absence of --with-covar this also skips the slow spline->covariance conversion "
            "entirely, and the chi2/ndf labels on the error-band plots are dropped.");
        proplot_command->add_option("--band-throws", band_throws,
            "Number of random systematic throws used to build the error band (default 1250).")
            ->check(CLI::PositiveNumber);
        proplot_command->add_option("--bkg-subtract", bkg_subtract_pattern,
            "Wildcard (unanchored regex; plain substrings work, quote it in the shell) matching one or more subchannel names; that "
            "background's central-value prediction is subtracted from data and CV "
            "at plot time (publication convention). The error band shows "
            "signal-only systematics: each systematic throw's own background is "
            "subtracted, so background variations cancel out of the band. The "
            "background's uncertainty moves onto the data points instead, which "
            "become N - bkg_CV with errors sqrt(N + sigma_bkg_syst^2 + "
            "sigma_bkg_MCstat^2). Note the signal-background systematic "
            "correlation is retained in the band but not in the data errors. "
            "Example: --bkg-subtract numu_bkg matches every <detector>_numu_bkg "
            "subchannel.");
            
        //PROfc, Feldmand-Cousins
        profc_command = app.add_subcommand("fc", "Run Feldman-Cousins for this injected signal");
        profc_command->add_option("-u,--universes", nuniv, "Number of Feldman Cousins universes to throw")->default_val(1000);
        profc_command->add_flag("--gof", gof_pvalue, "Goodness-of-fit p-value of the tested point (-i / --fc-point; no oscillation by default): the chi^2 with physics pinned there and the nuisances fitted, for the data and for every toy.");
        profc_command->add_flag("--reuse", reuse_dist, "Reuse existing <tag>_<out>_FC.root file for pvalue calculation instead of throwing new universes.");
        profc_command->add_flag("--pval", pvalue, "Get FC pvalue")->excludes("--gof");

        auto *fc_stat_only_throws_opt = profc_command->add_flag(
            "--stat-only-throws", fc_stat_only_throws,
            "Generate FC toys with Poisson fluctuations only (no systematic truth throws).");

        auto *fc_syst_only_throws_opt = profc_command->add_flag(
            "--syst-only-throws", fc_syst_only_throws,
            "Generate FC toys with systematic truth throws only (no Poisson fluctuations).");

        fc_stat_only_throws_opt->excludes(fc_syst_only_throws_opt);
        fc_syst_only_throws_opt->excludes(fc_stat_only_throws_opt);

        profc_command->add_option("--profile-params", fc_profile_params,
            "Physics parameters to profile at the tested point (NOvA profile construction): they float "
            "in the constrained fit, so the test statistic is the profiled delta chi^2 of the remaining "
            "parameters. Example for a 3+1 appearance plane: --profile-params xi")->expected(-1)->excludes("--gof");
        profc_command->add_option("--profile-truth", fc_profile_truth,
            "Toy truth of the profiled parameters. data: their conditional best fit to the analysed dataset "
            "at the tested point (profile construction). inject: the -i / --fc-point value (the FC "
            "distribution at a fixed true value).")->check(CLI::IsMember({"data", "inject"}))->default_val("data");
        profc_command->add_option("--fc-point", fc_point,
            "Physics point to test, if different from the -i point that builds the fake data. "
            "Example: --fc-point dmsq 2 sinsq2thmue 0.003")->expected(-1);

        // PROAdaptiveFC, adaptive FC pipeline. Slice 1: Wilks prepass + meta-mesh + diagnostics.
        afc_command = app.add_subcommand("fc-adaptive",
            "Adaptive Feldman-Cousins. Sub-modes (--mode): build-mesh, init-bank, "
            "print-bank, asimov, brazil, merge-mesh, merge-bank, merge-brazil, brazil-cleanup, "
            "print-mesh. Each mode reads/writes <output_tag>-prefixed artifacts. "
            "Typical workflow: build-mesh -> init-bank -> print-bank / asimov -> brazil.");
        cls_command = app.add_subcommand("freq-cls",
            "Frequentist CLs (the MicroBooNE method) on the fc-adaptive mesh and toy machinery. Every hypothesis "
            "is a fixed physics point: the statistic is Delta chi^2 = chi^2(cell) - chi^2(null), nuisances fitted "
            "in both, and CLs = p1/p0 with p1 = P(Delta chi^2 >= observed | cell true) from toys at each cell "
            "(init-bank) and p0 = P(Delta chi^2 >= observed | null true) from toys at the null (null-throws). A "
            "cell is excluded at CL when CLs <= 1 - CL. The null throws are also the expected-sensitivity band. "
            "Sub-modes (--mode): build-mesh, init-bank, null-throws, observed, print-bank, merge-mesh, merge-bank, "
            "merge-null, band-cleanup, print-mesh. Typical workflow: build-mesh -> init-bank -> null-throws -> "
            "observed. The mesh (<tag>_<out>_mesh.bin) is shared with fc-adaptive; the CLs bank and null throws are "
            "<tag>_<out>_cls_bank.bin and <tag>_<out>_cls_null.bin. Non-axis physics parameters must be --fix'd or "
            "--profile-params'd (toys thrown at the data's per-cell fit, refitted in every fit; see --profile-mode).");
        afc_command->add_option("--mode", afc_mode_str,
            "Pipeline mode: build-mesh, init-bank, print-bank, asimov, brazil, merge-mesh, merge-bank, "
            "merge-brazil, brazil-cleanup, print-mesh (anything else is refused). "
            "build-mesh: Wilks prepass -> <tag>_mesh.bin + diagnostic PDFs. "
            "init-bank: requires <tag>_mesh.bin, generates <tag>_bank.bin. "
            "print-bank: load <tag>_bank.bin and write summary PDFs. "
            "asimov: load <tag>_bank.bin and write FC contour + verdict PDFs. "
            "brazil: throw --n-brazil-throws pseudo-datasets, classify each against <tag>_bank.bin and "
            "write the band PDF + <tag>_brazil.root; throws are appended to <tag>_brazil.bin. "
            "merge-mesh: union-merge >=2 --merge-input mesh binaries into <tag>_mesh.bin. "
            "merge-bank: harvest PEs from >=1 --merge-input bank binaries onto <tag>_mesh.bin. "
            "merge-brazil: union throws from >=1 --merge-input brazil archives into <tag>_brazil.bin, "
            "re-classify against <tag>_bank.bin and emit the band PDF + ROOT (no fits; "
            "bitwise-duplicate throws from same---seed runs are dropped). "
            "brazil-cleanup: mesh densified at the Brazil +-2sigma contours -> <tag>_cleanup_mesh.bin. "
            "print-mesh: plot <tag>_mesh.bin (or --merge-input mesh files) as PDFs.")
            ->default_str("init-bank")
            ->check(CLI::IsMember({"build-mesh", "init-bank", "print-bank", "asimov", "brazil",
                                   "merge-mesh", "merge-bank", "merge-brazil", "brazil-cleanup", "print-mesh"}));
        cls_command->add_option("--mode", cls_mode_str,
            "Pipeline mode. build-mesh: Wilks prepass thrown at the null -> <tag>_mesh.bin (the same mesh file "
            "fc-adaptive uses). init-bank: --n-pe-min toys at every cell (4nu true), each fitted with physics at the "
            "cell and at the null -> <tag>_cls_bank.bin. null-throws: --n-null-throws toys at the null, each fitted at "
            "the null and at every cell -> appended to <tag>_cls_null.bin; writes the expected band "
            "<tag>_cls_band.pdf/.root. observed: the data's statistic at every cell against both -> CLs map, "
            "contours, band with the observed exclusion (<tag>_cls_band_observed.pdf), per-cell distributions and "
            "<tag>_cls_observed.root / .txt. print-bank: summary PDFs of <tag>_cls_bank.bin. merge-mesh / merge-bank / "
            "merge-null: union-merge --merge-input meshes / banks / null archives from separate (grid) runs. "
            "band-cleanup: mesh densified at the band's +-2sigma contours -> <tag>_cleanup_mesh.bin. "
            "print-mesh: plot mesh files.")
            ->default_str("init-bank")
            ->check(CLI::IsMember({"build-mesh", "init-bank", "null-throws", "observed", "print-bank",
                                   "merge-mesh", "merge-bank", "merge-null", "band-cleanup", "print-mesh"}));
        // Mesh, bank, axis and merge options common to both subcommands.
        auto add_adaptive_options = [this](CLI::App *cmd, bool cls) {
            cmd->add_option("--merge-input", afc_merge_inputs,
                cls ? "Input artifact filenames for merge-mesh / merge-bank / merge-null "
                      "(repeatable; glob patterns like 'run*_cls_null.bin' are expanded). Output "
                      "goes to the normal <output_tag>-prefixed artifacts."
                    : "Input artifact filenames for merge-mesh / merge-bank / merge-brazil "
                      "(repeatable; glob patterns like 'run*_mesh.bin' are expanded). Output "
                      "goes to the normal <output_tag>-prefixed artifacts.")->expected(-1);
            cmd->add_option("--cleanup-quantiles", afc_cleanup_quantiles,
                std::string(cls ? "band-cleanup" : "brazil-cleanup") + ": inclusion-fraction quantile levels whose contour "
                "crossings get finest refinement (default 0.025 0.975 = the Brazil "
                "+-2sigma band edges).")->expected(-1);
            cmd->add_option("--cleanup-halo", afc_cleanup_halo,
                std::string(cls ? "band-cleanup" : "brazil-cleanup") + ": dilate the flagged contour path by this many finest "
                "bins so the mesh brackets the curve on both sides.")->default_val(1);
            cmd->add_option("--throws", afc_n_throws,
                "Number of Wilks pre-pass throws (each produces one AMR mesh).")->default_val(200);
            cmd->add_option("--prepass-amr-initial", afc_prepass_initial,
                "AMR coarsest grid size (one or two ints; default 10 10).")->expected(0, 2);
            cmd->add_option("--prepass-amr-levels", afc_prepass_levels,
                "AMR refinement depth for the Wilks pre-pass.")->default_val(3);
            cmd->add_option("--prepass-delta-widen", afc_prepass_delta,
                "AMR straddle-band widening (chi^2 units). Default 0.05: with per-throw global-fit "
                "warm-starts, only cells whose corner range strictly brackets the contour need refinement; "
                "the small non-zero default just absorbs floating-point edge cases. Bump if you want a "
                "visual halo of refined cells around the contour polyline.")->default_val(0.05f);
            cmd->add_option("--p-thresh", afc_p_thresh,
                "Refine cell in meta-mesh if fraction of throws refining it >= p_thresh.")->default_val(0.05f);
            cmd->add_option("--baseline-level", afc_baseline_level,
                "Levels strictly below baseline-level are always kept in the meta-mesh.")->default_val(2);
            cmd->add_flag("--stat-only-throws", afc_stat_only_throws,
                "Use only statistical throws (no systematic throws).");
            cmd->add_option("--xvar", afc_xvar, "Name of x-axis variable.")->default_str("sinsq2thmm");
            cmd->add_option("--yvar", afc_yvar, "Name of y-axis variable.")->default_str("dmsq");
            cmd->add_option("--xlo", afc_xlo, "Lower x-axis limit.")->default_val(1e-4f);
            cmd->add_option("--xhi", afc_xhi, "Upper x-axis limit.")->default_val(1.0f);
            cmd->add_option("--ylo", afc_ylo, "Lower y-axis limit.")->default_val(1e-2f);
            cmd->add_option("--yhi", afc_yhi, "Upper y-axis limit.")->default_val(1e2f);
            cmd->add_flag("--logx,!--linx", afc_logx, "x-axis log/linear (default log).");
            cmd->add_flag("--logy,!--liny", afc_logy, "y-axis log/linear (default log).");
            // PE-bank generation knobs (used by --mode init-bank; consumed by asimov/classify too).
            cmd->add_option("--n-pe-min", afc_n_pe_min,
                "PEs ADDED to each cell on this run, at level == update-layer. Doubles per deeper level: "
                "--n-pe-min 50 adds 50/100/200/400 to L=0/1/2/3 cells. Re-running adds another batch on top.");
            cmd->add_option("--n-pe-max", afc_n_pe_max,
                "Hard total-per-cell cap. No cell ever exceeds this PE count, even across repeated init-bank runs.");
            cmd->add_option("--update-layer", afc_update_layer,
                "Only add to cells at AMR level >= update-layer (default 0 = all). Layer L gets n-pe-min PEs added, "
                "deeper layers double. Cells below update-layer keep whatever PEs they already have, untouched.");
            cmd->add_option("--update-only-layer", afc_only_layer,
                "Only add to cells at AMR level == update-only-layer (no doubling, no other layers). "
                "Default -1 = disabled. Overrides --update-layer when >= 0. "
                "Example: --update-only-layer 2 --n-pe-min 100 adds exactly 100 PEs to L=2 cells, nothing to L=0/1/3.");
            cmd->add_option("--flag", afc_flag,
                cls ? "Draw the band PDFs (null-throws, merge-null, observed) styled after a national flag. "
                      "america: +-1sigma blue with white stars, +-2sigma red/white horizontal stripes. "
                      "ireland: alternating green/off-white/orange/off-white vertical stripes (+-2sigma paler)."
                    : "Draw the --mode brazil band PDF styled after a national flag (same <tag>_brazil.bin archive). "
                      "america: +-1sigma blue with white stars, +-2sigma red/white horizontal stripes. "
                      "ireland: alternating green/off-white/orange/off-white vertical stripes (+-2sigma paler).")
                ->check(CLI::IsMember({"america", "ireland"}));
        };
        add_adaptive_options(afc_command, false);
        add_adaptive_options(cls_command, true);
        afc_command->add_option("--prepass-contour-levels", afc_prepass_contour_levels,
            "Wilks Delta-chi^2 targets per CL (default 2.30 5.99 for 1sigma, 2sigma at 2 dof).");
        afc_command->add_option("--profile-params", afc_profile_params,
            "Non-axis physics parameters to profile (NOvA profile construction): they float in every "
            "constrained fit, and init-bank throws each cell's toys at their conditional best fit to the "
            "analysed dataset, so the bank belongs to that dataset. Pass the same list to every stage. "
            "Example for a 3+1 appearance plane: --profile-params xi")->expected(-1);
        afc_command->add_flag("--legacy-nuisance-pin", afc_legacy_nuisance_pin,
            "Physics parameters that are not axes: reproduce pre-v3.1 banks, which pin them at the "
            "model default in the bank/asimov fits while the Wilks prepass profiles them. Without "
            "this flag every non-axis physics parameter must be --fix'd.");
        afc_command->add_option("--cl", afc_cl_targets, "Target CLs (one or more).");
        afc_command->add_option("--wilson-eps", afc_wilson_eps,
            "Reserved for a future classification mode: no current mode uses it (init-bank only echoes it in its log).");
        afc_command->add_option("--n-brazil-throws", afc_n_brazil_throws,
            "Number of pseudo-experiment throws for --mode brazil. Each throw is one FC-style realisation "
            "(syst+stat) classified against the bank. Aggregated into per-cell inclusion fractions and "
            "median +/- 1sigma / +/- 2sigma Brazil-band contours.");
        afc_command->add_option("--roi-band", afc_roi_band, "Reserved for a future classification mode: currently has no effect.");
        cls_command->add_option("--prepass-contour-levels", cls_prepass_contour_levels,
            "build-mesh: Wilks Delta-chi^2 levels the prepass refines around (default 3 6 15). The prepass measures "
            "Delta chi^2 from each throw's global minimum, about 2 below the null on a 3nu throw, so these bracket the "
            "Gaussian-CLs band edges and median (Delta chi^2 from the null ~ 1.1, 3.8, 13.4). The mesh only steers "
            "where toys go; band-cleanup refines at the band the toys actually give.")->expected(1, -1);
        cls_command->add_option("--cl", cls_cl_targets,
            "Confidence levels as fractions (default 0.95): a cell is excluded at CL when CLs <= 1 - CL.")->expected(1, -1);
        cls_command->add_option("--n-null-throws", cls_n_null_throws,
            "null-throws: number of toys thrown at the null this run (appended to <tag>_cls_null.bin). Each costs one "
            "fit at the null plus one per cell. They give p0 for every cell and the expected band; a few hundred at "
            "least.")->default_val(200)->check(CLI::PositiveNumber);
        cls_command->add_option("--profile-params", afc_profile_params,
            "Non-axis physics parameters to profile: each is fitted to the analysed dataset once per cell (init-bank), "
            "where that cell's toys are thrown, and refitted in every fit at the cell, for the data, each bank toy and "
            "each null throw (the profile-likelihood statistic of the ATLAS/CMS CLs procedure). The bank then belongs to "
            "that dataset: pass the same data options and the same list to every stage (observed refuses another "
            "dataset). Example for a 3+1 appearance plane: --profile-params xi")->expected(-1);
        cls_command->add_option("--profile-mode", cls_profile_mode,
            "per-fit (default): profiled parameters are refitted for every dataset. pinned: they are held at the "
            "dataset's per-cell fit in every toy and observed fit (the original freq-cls statistic). Must be the same in every "
            "stage; banks and null throws of the other mode are refused.")
            ->check(CLI::IsMember({"per-fit", "pinned"}))->default_str("per-fit");
        cls_command->add_option("--cell-list", cls_cell_list,
            "init-bank / null-throws: work only on the cells in this file, one per line as \"i_bl j_bl step\" (the "
            "cell's footprint on the finest grid; '#' comments). init-bank adds PEs to those cells only (e.g. observed's "
            "--write-topup-list output). null-throws fits each new throw at those cells only; the others are stored as "
            "not evaluated (NaN), get p0 from the throws evaluated there, and in the band take the verdict those throws "
            "agree on (cells where they disagree are logged). 'auto' (null-throws): throws are evaluated everywhere "
            "until --null-full-throws of them exist, then only at the cells where those disagree, plus "
            "--cell-list-halo neighbours; the list is written to <tag>_cls_null_cells.txt. Default: every cell.");
        cls_command->add_option("--null-full-throws", cls_null_full_throws,
            "--cell-list: null throws evaluated at every cell (auto throws them first; a file list warns below it). "
            "The cells left out take their verdicts and p0 from these.")->default_val(300)->check(CLI::PositiveNumber);
        cls_command->add_option("--cell-list-halo", cls_cell_list_halo,
            "--cell-list auto: rings of neighbouring cells added around the cells where the full throws "
            "disagree.")->default_val(1)->check(CLI::NonNegativeNumber);
        cls_command->add_option("--write-topup-list", cls_write_topup_list,
            "observed: write <tag>_cls_topup.txt, the cells whose CLs at the observed statistic or at any band quantile "
            "(2.5/16/50/84/97.5% of the cell's null throws) lies within this many binomial sigma of 1 - CL, or is "
            "undecidable: where more toys move a line. Feed it to init-bank --cell-list (and null-throws). 0 = off "
            "(default).")->default_val(0)->check(CLI::NonNegativeNumber);
        cls_command->add_flag("--cleanup-observed", cls_cleanup_observed,
            "band-cleanup: also refine along the observed CLs = 1 - CL line (from <tag>_cls_observed.root; run observed "
            "first), not only the band quantile contours.");
        cls_command->add_option("--prepass-target", cls_prepass_target,
            "build-mesh: where the mesh is refined. wilks (default): around the Wilks contours "
            "(--prepass-contour-levels) of --throws null-thrown datasets. gauss-cls: around the five expected band lines "
            "predicted by Gaussian CLs on the null Asimov (one adaptive scan, no throws; a symmetric statistic with "
            "delta chi^2_1 = -delta chi^2_0). gauss-cls-observed: also around the predicted observed line, which reads "
            "the data (not blind).")
            ->check(CLI::IsMember({"wilks", "gauss-cls", "gauss-cls-observed"}))->default_str("wilks");
        cls_command->add_option("--null", cls_null_point,
            "Null (3-flavour) hypothesis as name value pairs, physics in physical units. Unlisted parameters sit at "
            "the model default (no oscillation for the SBL models). Must be the same in every stage.")->expected(-1);

        //PROglobal
        global_command = app.add_subcommand("global", "Just do a single global fit.");
        global_command->add_flag("--mcmc-correlations", mcmc_correlations,
            "Also run the post-fit MCMC over every free parameter, physics included, for the "
            "post-fit correlation matrix (_postfit_correlation_matrix.pdf), its autocorrelation PDF "
            "and the _mcmc_chain TTree. Off by default: it is about half the post-fit MCMC time. The "
            "post-fit band, spline posteriors and nuisance-only correlations come from the band chain "
            "and are always made.");
        global_command->add_flag("--legacy-postfit-error", legacy_postfit_errors,
            "Legacy (pre-v3.0) post-fit error band: posterior MCMC throws of the spline nuisances "
            "around the best fit, but with PRIOR (unconstrained) throws of the covariance-type "
            "systematics instead of the data-constrained posterior pull, and no center shift. "
            "The legacy curve and band are drawn green instead of the usual post-fit red. "
            "Not statistically correct; for studies and reproducing old plots.");

        mcmc_command = app.add_subcommand("mcmc", "Standalone MCMC posteriors. Work in progress and not fully functional yet: not for results.");
        mcmc_command->add_option("--vars", mcmc_vars, "Not implemented yet: accepted but ignored (chains are written for every parameter).");
        mcmc_command->add_option("--nchains", mcmc_chains, "Number of Metropolis chains to run.")->default_val(1);
        mcmc_command->add_flag("--hmc", hmc, "Use the experimental Hamiltonian (NUTS) sampler instead of Metropolis.");

        //PROtest, test things
        protest_command = app.add_subcommand("protest", "Testing ground for rapid quick tests.");

        //PRObench, scaling/timing benchmarks. Loud greppable LOG output via [SCALETEST] tag.
        // Uses the live PROmetric built by the main chain (PROchi/PROCNP/PROpoisson)
        // — no separate metric-class flag needed here.
        bench_command = app.add_subcommand("scale-test", "Run timing benchmarks for FillSpectra / metric / fit hot paths and emit greppable [SCALETEST] LOG lines.");
        bench_command->add_option("-N,--n", bench_N, "Base call count: FillSpectra=N, metric=N/10, fit=N/100.")->default_val(1000);
        bench_command->add_option("--tests", bench_tests_str, "Comma-separated subset of {a..r} or {fillspectra,metric,metricgrad,fit,pseudo,collapse,mcmc,all,gradcheck,gradmodes,grad,priorthrow,cov2spline}. Default 'all'. gradcheck (o) validates every gradient mode vs central-full FD; gradmodes (p) runs N/100 full fits per (fit preset x gradient mode) with matched seeds and emits [GRADBENCH] lines; priorthrow (q) validates the spline-prior sampler on synthetic correlated priors ([PRIORTHROW] lines, 100 N draws per case); cov2spline (r) checks on synthetic covariances that covariance_to_spline knobs plus the residual reproduce the input ([COV2SPLINE] lines). None of these is in 'all'.")->default_val("all");
        bench_command->add_option("--grad-presets", bench_grad_presets, "Comma-separated preset names restricting the gradmodes (p) benchmark grid, e.g. 'grad-fast,grad-good'. Empty = all presets. Universes/seeds depend only on the fixed rng seed, so a filtered run's CSV rows can be concatenated with an earlier full run's.")->default_val("");
        bench_command->add_flag("--throw-systs", bench_throw_systs, "gradmodes (p) benchmark: generate universes as FC-style pseudo-experiments (thrown spline pulls + covariance shift + Poisson) instead of Poisson-only fluctuations. CSV name gains a _syst suffix.");
        bench_command->add_flag("--throw-phys", bench_throw_phys, "gradmodes (p) benchmark: draw each universe's truth physics point uniformly within the fit bounds (per-universe truth columns added to the CSV). CSV name gains a _phys/_systphys suffix.");

        //PROletariat, stage+tar+submit grid jobs (replaces grid/maketar_submit_v2.4.sh)
        proletariat_command = app.add_subcommand("proletariat",
            "Stage the PROfit binary, XML and analysis artifacts into grid_dir.tar and submit N grid jobs running a worker script via jobsub_submit. Replaces grid/maketar_submit_v2.4.sh.");
        proletariat_command->add_option("--script", grid_opts.script,
            "Worker script executed on each grid node (e.g. grid/runFC_v2.4_v4_AL9.sh, which handles both AL9/Spack and SL7/UPS).")->required();
        proletariat_command->add_option("-N,--n-jobs", grid_opts.njobs, "Number of grid jobs.")->default_val(2);
        proletariat_command->add_option("--lifetime", grid_opts.lifetime, "Expected job lifetime (3d is the FermiGrid ceiling).")->default_str("2d");
        proletariat_command->add_option("--memory", grid_opts.memory_mb, "Requested memory in MB.")->default_val(4000);
        proletariat_command->add_option("--disk", grid_opts.disk_mb, "Requested scratch disk in MB.")->default_val(10000);
        proletariat_command->add_option("--input", grid_opts.extra_inputs,
            "Extra file(s) to bundle into the tarball (repeatable). A missing file is a hard error. The XML and any <tag>_prop.bin/_syst.bin/_data.bin/_overlap_mc.bin/_overlap_data.bin and <tag>_<output>_mesh.bin/_bank.bin/_cls_bank.bin in the current directory are bundled automatically.");
        proletariat_command->add_flag("--dry-run", grid_opts.dry_run,
            "Stage and build the tarball, print the exact jobsub_submit command, do not submit.");
        proletariat_command->add_option("--backend", grid_backend_str, "Scheduler backend: jobsub or slurm (slurm not yet implemented).")->default_str("jobsub");
        proletariat_command->add_option("--group", grid_opts.group, "jobsub experiment group (-G).")->default_str("sbnd");
        proletariat_command->add_option("--role", grid_opts.role, "jobsub --role.")->default_str("Analysis");
        CLI::Option *grid_image_opt = proletariat_command->add_option("--singularity-image", grid_opts.singularity_image,
            "Apptainer/Singularity image path (default: the AL9 image " + std::string(PROletariatOptions::kImageAL9) + "; see also --sl7).");
        proletariat_command->add_flag("--sl7", grid_sl7,
            "Submit with the legacy SL7 container image instead of the default AL9 (el9) one. Worker scripts detect the OS at runtime and use UPS (SL7) or Spack (AL9) setup.")->excludes(grid_image_opt);
        proletariat_command->add_option("--resource-provides", grid_opts.resource_provides, "jobsub --resource-provides usage model.");
        proletariat_command->add_option("--lines", grid_opts.condor_lines,
            "Condor classad --lines entries. REPLACES the FERMIHTC defaults when given; to append instead, use --jobsub-arg.");
        proletariat_command->add_option("--jobsub-arg", grid_opts.extra_jobsub_args, "Extra raw argument passed through to jobsub_submit verbatim (repeatable).");
        proletariat_command->add_option("--profit-bin", grid_opts.profit_bin, "Override the PROfit binary to ship (default: this executable, via /proc/self/exe).");

        app.set_config("--config");
        surface_command->configurable(true);
        process_command->configurable(true);
        profile_command->configurable(true);
        protest_command->configurable(true);
        global_command->configurable(true);
        profc_command->configurable(true);
        afc_command->configurable(true);
        cls_command->configurable(true);
        proplot_command->configurable(true);
        mcmc_command->configurable(true);
        bench_command->configurable(true);
        proletariat_command->configurable(true);

        // This is an ugly hack to deal with CLI11_PARSE using return for --help
        // We could always just run CLI11_PARSE in the main function to avoid this.
        try {
            int r = [this, argc, argv](){
                //Parse inputs. 
                CLI11_PARSE(app, argc, argv);
                throw std::runtime_error("");
            }();
            exit(r);
        } catch(std::runtime_error &e) {
            // ignore, we parsed params correctly
        }

        if(show_fit_help) {
            PROfit::PROfitterConfig::PrintHelp();
            exit(0);
        }

        if(log_file != "") {

            if(FILE_LEVEL == static_cast<log_level_t>(-1)) {
                FILE_LEVEL = GLOBAL_LEVEL;
            }

            log_impl::EnableFileLogging(log_file, FILE_LEVEL);
        }

        if(!required_version.empty()) {
            std::string wanted = required_version;
            if(wanted[0] == 'v' || wanted[0] == 'V') wanted.erase(0, 1);
            const std::string running = PROJECT_VERSION_STR;
            if(wanted != running) {
                log<LOG_ERROR>(L"%1% || This is PROfit v%2%, but --required-version asks for v%3%. Terminating.") % __func__ % running.c_str() % wanted.c_str();
                if(running.rfind(wanted + "-", 0) == 0)
                    log<LOG_ERROR>(L"%1% || A v%2% build is not the v%3% release. To accept this build, pass --required-version v%2%.") % __func__ % running.c_str() % wanted.c_str();
                exit(1);
            }
        }

        // The grad-* preset defaults only make sense when the analytic gradient is
        // actually available; that also depends on the MODEL, which does not exist yet
        // here, so the decision is made in resolve_fit_presets() once it does. All this
        // records is whether the user chose a preset themselves (which is always honoured).
        preset_user_set = preset_opt->count() > 0;
        chi2_user_set = chi2_opt->count() > 0;

        // FC throws its toys around the -i/--inject truth point; data reweighted by
        // --inject-data is not that ensemble, so the two cannot be combined.
        if(!inject_data_osc_params.empty() && (*profc_command || *afc_command || *cls_command)) {
            log<LOG_ERROR>(L"%1% || --inject-data cannot be used with the toy-based subcommands (%2%). Terminating.") % __func__ % (*profc_command ? "fc" : *afc_command ? "fc-adaptive" : "freq-cls");
            exit(1);
        }

        if(shapeonly) area_normalized = true;

        if(fixed_cov) cov_mode = PROconfig::CovarianceMode::Fixed;
        else if(variable_cov) cov_mode = PROconfig::CovarianceMode::Variable;

        pbounds.Load(bound_list);
        final_output_tag = analysis_tag +"_"+ output_tag;
}
