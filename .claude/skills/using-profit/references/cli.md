# PROfit CLI reference

> Written for v3.0.6-dev. **When in doubt, check the code**: options and defaults are in
> `bin/PROfit_cli.cxx` and `bin/PROfit_common.h`; `--help` is the quick check. If either
> disagrees with this file, the code wins.

Generated from `PROfit --help` / `PROfit <sub> --help` of v3.0.6-dev, regrouped and
annotated.

## Contents
1. Invocation rules
2. Global options (by purpose)
3. Subcommands and their options
4. Run cards (`--config`)
5. Output files by subcommand
6. Fit options (`--fit-options` / `--scan-fit-options`)

---

## 1. Invocation rules

```bash
PROfit -x cfg.xml -t TAG [GLOBAL OPTIONS] SUBCOMMAND [SUBCOMMAND OPTIONS]
```

- Global options must precede the subcommand; subcommand options follow it.
- Several subcommands can be chained in one call (`... global surface ...`); they run
  in a fixed internal order (plot → global → profile → surface → fc → …). `profile` and
  `fc` run their own global fit; `surface` reuses an earlier best-fit point but not its
  harmonic seeds. Separate invocations are easier to reason about.
- `-x` is required for everything, even `proletariat` (which only stages files).
- Exit code is non-zero on fatal configuration errors ("Invalid configuration").

## 2. Global options

### Identity, logging, threads
| Option | Meaning |
|---|---|
| `-x,--xml FILE` | XML config (required) |
| `-t,--tag TEXT` [PROfit] | analysis tag → `TAG_prop.bin`, `TAG_syst.bin` in cwd |
| `-o,--output TEXT` [v1] | result label → `TAG_OUT_*` files |
| `-v,--verbosity 1-4` [3] | terminal: Error/Warning/Info/Debug |
| `-l,--log FILE` | also write log to FILE (overwrites) |
| `-w,--file-verbosity 1-4` | log-file verbosity (use `-w 3` to keep INFO when `-v 1`) |
| `-b,--progress` | progress bars (messy with high verbosity) |
| `-n,--nthread N` [1] | threads for fits/scans/FC/MCMC/process |
| `-m,--max N` | unused; limit events with `<MCFile maxevents=>` or `partial_load_frac=` |
| `-s,--seed N` [-1 = hardware RNG] | global seed; `-n 1 --seed N` ⇒ bit-reproducible |
| `--required-version vX.Y.Z` | refuse to run on another version (a `-dev` build only matches its full `-dev` string) |
| `--config FILE` | TOML/INI run card (section 4) |
| `--force` | load caches (and reuse FC/PROjector files) despite a hash/metadata mismatch — dangerous; never rebuilds. To rebuild caches run the `process` subcommand, which always re-reads the ROOT files and overwrites them |
| `--no-xrootd` | read `/pnfs` paths as local files instead of XRootD URLs |

### Data and fake data
| Option | Meaning |
|---|---|
| `-i,--inject NAME VAL …` | physics truth of the fake data, **linear units** (`-i dmsq 1 sinsq2thme 0.01`) |
| `--inject-systs NAME σ …` | shift spline systematics in the fake data |
| `--inject-cv NAME VAL …` / `--inject-systs-cv …` | shift the *prediction's* CV instead (e.g. oscillated null hypothesis) |
| `--inject-data NAME VAL …` | reweight *real* data with the data config's own `<model>` (needs `<data inherit_model="true">` or a `<model>` inside `<data>`); not with fc/fc-adaptive |
| `--poisson-throw` | Poisson-fluctuate the fake data |
| `--pseudo-experiment` | full FC-style toy: spline prior throw + covariance shift at the toy's own prediction + Poisson. Splines named in `--inject-systs` are held. Excluded systematics are still thrown into the data (pull distributions widen by design) |
| `-d,--data FILE` | real data from a separate data XML, for every subcommand (wins over an embedded `<data>`) |
| `--use-fake-data` | ignore real data (embedded `<data>` or `-d`) |
| `--scale PATTERN FACTOR …` | scale POT of matching subchannels at run time (exposure projections). Caveat: only events inside variable 0's range are scaled |

### Systematics and parameters
| Option | Meaning |
|---|---|
| `--syst-list NAMES…` | use only these systematics (XML name, plotname or tag; parents expand to children). MC-stat only if listed |
| `--exclude-systs NAMES…` | drop these; MC-stat kept unless named (the XML's `<allowlist type="mcstat">` name, e.g. `MCStat`) |
| `--fix NAMES…` | pin physics or spline params at CV (exact names; spline children like `free_flux_bin3`, `X_decomp_knob_0`) |
| `--syst-only` | pin all physics (nuisance-only fit) |
| `--statonly` | `surface` only (incl. its Brazil throws): stat-only scan → `statonly_surface.txt`; ignored by every other subcommand |
| `--shapeonly` / `--shape-only` | shape-only analysis (statistics.md §3); implies `--area-norm` |
| `--rateonly` | single-bin rate analysis (breaks a 2D fit variable); rewrites the hashed bin edges, so `process` it under its own `-t` |
| `--fit-variable N` | fit variable index (overrides `fit="true"`). Systematics without `binning=` stay on the variable fitted at `process` time — pass it to `process` too (SKILL.md gotcha 9) |
| `--event-by-event` | oscillate per event (exact, much slower; drops the analytic gradient) |
| `--syst-throws N` [500] | throws for spline→covariance conversions without closed form (visible-decay models, `spline_cross_quad`) |

### Metric, covariance, fitter
| Option | Meaning |
|---|---|
| `-c,--chi2` [CNP] | `CNP` \| `neyman` \| `pearson` \| `poisson` (legacy `PROchi`/`PROCNP`/`Poisson` alias with a warning) |
| `--variable-cov` / `--fixed-cov` (`--frozen-cov`) | covariance mode (exclusive; default variable) |
| `--lndet` | add ln det M − ln det M(ref) (studies only) |
| `--cov-reference NAME VAL …` | reference point: physics physical units, splines σ |
| `--cov-reference-file TAG_OUT_global_fit.txt` | reference from an earlier fit (fit-space values as written); `--cov-reference` pairs override |
| `-p,--preset GLOBAL [SCAN]` | presets; one value sets both. Defaults `grad-good grad-good` (fall back to `good good` with `--event-by-event` or a model without a closed-form gradient: `LBL_3nu-*`, `SBL_3+1+decay_vis1/vis2`) |
| `--fit-options KEY VAL …` | global-fit knobs (section 6) |
| `--scan-fit-options KEY VAL …` | scan-fit knobs (profile/surface/FC fits) |
| `--fit-help` | annotated list of all fit knobs (needs any `-x`) |
| `--grad-mode` | `analytic` (default, alias `exact`) \| `central-full` \| `one-sided-full` \| `central-lin` \| `one-sided-lin`. Reproduce pre-v3.0 numbers with `-p good fast --grad-mode central-lin` |
| `--ordering-octant-seeds` / `--ordering-octant-polish` | LBL models only: also start/refine from mass-ordering × θ23-octant mirrors |
| `--profile-nuisances` | `-c poisson` only: L-BFGS-B over physics, Gauss-Newton solve of nuisances |

### PROjector
| Option | Meaning |
|---|---|
| `--projector-prefit PATTERN` | stage 1 with `global`: fit only matched whole channels, write `TAG_OUT_PROjector_constraint.bin` |
| `--projector FILE` | stage 2: mask those channels out, use the saved posterior as correlated prior; works with any subcommand |
| `--projector-knobs N` [-1] | eigenmodes promoted per covariance (-1 = all above 1e-4 of the largest) |
| `--projector-keep-cov NAMES…` | covariances not to promote |
| `--projector-drop-residual` | drop unpromoted modes (needed for `-c poisson`) |
| `--projector-float-physics` | float physics in the pre-fit |

### Plot appearance (plot, global, profile)
`--area-norm`, `--scale-by-width`, `--plot-bounds ymax V ratmin V ratmax V`,
`--plot-ratios` (channel ratio pages), `--legend-counts`, `--data-mc-ratio` (ratio panel
data/pre-fit MC instead of data/best fit).

## 3. Subcommands

### `process`
No options. **Always** re-reads every ROOT file and (over)writes `TAG_prop.bin`,
`TAG_syst.bin` (plus `TAG_data.bin`, `TAG_detvar_props.bin`, overlap files when
relevant) — this is how to refresh stale caches. Any other subcommand runs it
automatically only if the caches are missing. Global options given to `process` that
are baked into caches matter: `--fit-variable N` decides the variable of every
systematic without an explicit `binning=`.

### `plot`
| Option | Meaning |
|---|---|
| `--with-splines` | per-bin response spline PDFs (best debugging view of multisigma inputs) |
| `--with-covar` | collapsed covariance/correlation PDFs + ROOT `Covariance/` (off by default since v3.0; slow) |
| `--with-subcovar` | also uncollapsed per-subchannel matrices (very large) |
| `--no-frac-syst` | skip fractional-systematics PDFs; with no `--with-covar` also skips the slow spline→cov conversion |
| `--band-throws N` [1250] | pre-fit band throws (`global`/`profile` always use 2500) |
| `--bkg-subtract PATTERN` | publication convention: subtract matched bkg CV from data and MC; band = signal-only systs; bkg uncertainty moves onto data errors |

### `global`
| Option | Meaning |
|---|---|
| `--mcmc-correlations` | extra MCMC with physics free → full post-fit correlation matrix + `_mcmc_chain` TTree (≈ +50% post-fit time) |
| `--legacy-postfit-error` | pre-v3.0 post-fit band (green; not statistically correct) |

### `profile`
Runs the global fit first, then scans every parameter (physics and each spline).
| Option | Meaning |
|---|---|
| `--probe` | PRObe adaptive scan (quadratic surrogate + bisection to Δχ²=1) instead of the 18-point grid |
| `--probe-chunks N` | split each physics scan across N threads |
| `--profile-timing` | timing summary |
| `--mcmc-prefit`, `--mcmc-correlations`, `--legacy-postfit-error` | as for global/band |

### `surface`
| Option | Meaning |
|---|---|
| `-g,--grid N [M]` [40] | dense grid size |
| `--xvar`, `--yvar` [sinsq2thmm, dmsq] | axis parameters (**set them for non-numudis models**) |
| `--xlo --xhi --ylo --yhi` / `--xlims --ylims` | axis ranges, physical units [1e-4..1, 1e-2..1e2] |
| `--logx/--linx`, `--logy/--liny` | axis scaling (default log) |
| `--xlabel`, `--ylabel` | labels |
| `--surface-amr` | adaptive mesh refinement instead of dense grid |
| `--amr-initial N` [10], `--amr-levels L` [3] | coarse grid; effective resolution N·2^L along contours |
| `--amr-delta D` [0.5] | refine cells within D of a level |
| `--amr-levels-chi2 V…` [4.61, 90% CL at 2 dof] | target Δχ² levels, e.g. `2.30 4.61 5.99 11.83` |
| `--curve-mode y0 x0 y1 x1` | PROcurve: straight path in fit space (log10 where the parameter is log10) from (x0,y0) to (x1,y1) — note **y first**; pulls along it; `-g` = points |
| `--brazil-band` (+ `--n-brazil-throws N` [1000], `--stat-throws`, `--single-throw`, `--only-throw`, `--from-many FILES…`) | Wilks sensitivity throws on the dense `-g` grid (even with `--surface-amr`); output for external band making. `--from-many` reads only `brazil_throw_surf_0` of each file, so split jobs use `--single-throw --only-throw` with their own `--seed`/`-o` |

### `fc`
| Option | Meaning |
|---|---|
| `-u,--universes N` [1000] | toys |
| `--pval` | p-value of the data's Δχ² at the tested point |
| `--gof` | goodness-of-fit of the tested point (physics pinned for data and toys; excludes `--pval`, `--profile-params`) |
| `--reuse` | recompute p-values from an existing `TAG_OUT_FC.root` (no new throws; `-u` ignored; refuses `fc_meta` mismatch unless `--force`) |
| `--stat-only-throws` / `--syst-only-throws` | throw only Poisson / only systematics |
| `--profile-params Z…` | profile non-axis physics at the tested point (NOvA profile construction) |
| `--profile-truth data\|inject` [data] | toy truth of profiled params |
| `--fc-point NAME VAL …` | tested point if different from `-i` |

### `fc-adaptive`
`--mode`: `build-mesh` | `init-bank` | `print-bank` | `print-mesh` | `asimov` | `brazil` |
`merge-mesh` | `merge-bank` | `merge-brazil` | `brazil-cleanup`. Default `init-bank`
(older `--help` shows `build-mesh`). Always pass `--mode`. Since 2026-12-07 an unknown mode
is refused at once; older builds only warned and ran build-mesh, overwriting `TAG_OUT_mesh.bin`.

| Option | Meaning |
|---|---|
| `--xvar --yvar --xlo --xhi --ylo --yhi --logx/--linx --logy/--liny` | axes (same defaults as surface — set them) |
| `--throws N` [200] | Wilks prepass throws (build-mesh) |
| (asimov) | classifies the data the run loaded: real data, or `--use-fake-data` [+ `-i`] for an Asimov — observed and expected contours need two runs (see workflows §6) |
| `--prepass-amr-initial N [M]` [10 10], `--prepass-amr-levels L` [3] | prepass mesh |
| `--prepass-contour-levels V…` [2.30 5.99], `--prepass-delta-widen D` [0.05] | prepass refinement targets |
| `--p-thresh F` [0.05] | fraction of throws that must refine a cell for the meta-mesh |
| `--baseline-level L` [2] | levels always kept |
| `--n-pe-min N` [50], `--n-pe-max N` [5000] | init-bank: PEs added per cell this run (N at level 0, doubling per deeper level) / hard cap per cell. **Also used by `asimov`, `brazil`, `merge-brazil`**: a cell needs max(10, N) PEs to be decidable, so pass the bank's value there or a thin bank is undecidable everywhere |
| `--update-layer L`, `--update-only-layer L` | which levels receive new PEs on a re-run |
| `--cl V…` [0.683 0.90 0.954] | target CLs as **fractions**; values > 1 are clamped to 1 (`--cl 90` = 100%) |
| `--n-brazil-throws N` [100] | brazil pseudo-experiments, generated at the `-i` truth (default no oscillation); re-running appends to the archive |
| `--stat-only-throws` | Poisson-only toys |
| `--profile-params Z…` | profile construction (same list on every stage). With > 2 physics parameters every non-axis one must be listed here or `--fix`'d, else fatal |
| `--legacy-nuisance-pin` | reproduce pre-v3.1 banks that pinned non-axis physics at defaults |
| `--merge-input FILES/GLOBS…` | inputs for merge-*/print-mesh |
| `--cleanup-quantiles` [0.025 0.975], `--cleanup-halo` [1] | brazil-cleanup |
| `--flag america\|ireland` | novelty band styling |
| `--wilson-eps`, `--roi-band` | reserved, no effect |

### `freq-cls`
Frequentist CLs (MicroBooNE): per cell, Δχ² = χ²(cell) − χ²(null) with physics pinned in both
and nuisances fitted; CLs = p1/p0, p1 = P(Δχ² ≥ obs | cell) from the bank, p0 = P(Δχ² ≥ obs |
null) from the null throws; excluded when CLs ≤ 1 − CL. p1 = (k+1)/(n+1) (conservative: a cell
needs ≈ 40 toys before it can be excluded at 95%). Data beyond every toy of one kind can make a
cell undecidable (contours interpolate it; the band leaves it out), never wrongly excluded or allowed. Same mesh/bank/merge machinery and
options as fc-adaptive (axes, `--throws`, `--prepass-*`, `--p-thresh`, `--baseline-level`,
`--n-pe-min/max`, `--update-*layer`, `--merge-input`, `--cleanup-*`, `--flag`), and the
same `TAG_OUT_mesh.bin`; its bank and throws are separate files that fc-adaptive refuses.

| Option | Meaning |
|---|---|
| `--mode` | `build-mesh` (prepass thrown at the null) \| `init-bank` (toys at each cell) \| `null-throws` (toys at the null; appends; writes the expected band) \| `observed` (classify the loaded data; needs bank + null throws) \| `print-bank` \| `merge-mesh` \| `merge-bank` \| `merge-null` \| `band-cleanup` \| `print-mesh` |
| `--cl V…` [0.95] | fractions; values outside (0,1) refused |
| `--n-null-throws N` [200] | null toys this run; each = 1 fit at the null + 1 per cell |
| `--null NAME VALUE…` | null hypothesis, physical units; default = model defaults (no oscillation for SBL) |
| `--prepass-contour-levels` [3 6 15] | Wilks levels for build-mesh (≈ the Gaussian-CLs band edges + 2) |
| `--profile-params Z…` | profile non-axis physics: toys thrown at the data's per-cell fit, z refitted in every fit (same list and data options on every stage) |
| `--profile-mode per-fit\|pinned` [per-fit] | pinned = z held at the data's per-cell fit in every fit (the earlier statistic); same on every stage |
| `--cell-list FILE\|auto` | init-bank: PEs only for the listed cells (`i_bl j_bl step` per line). null-throws: fit only those cells (others NaN; p0 from the throws fitted there, band verdict = what those throws agree on); `auto` = fit the first `--null-full-throws` everywhere, then only where their decided verdicts disagree (+ halo), list → `cls_null_cells.txt` |
| `--null-full-throws N` [300] | `--cell-list`: throws fitted at every cell first (auto) / expected in the archive (file) |
| `--cell-list-halo N` [1] | `--cell-list auto`: rings of neighbouring cells added |
| `--write-topup-list K` [0=off] | observed: write `cls_topup.txt`, cells with CLs within K σ of 1 − CL at the observed or any band quantile (or undecidable observed / too few toys) — feed to init-bank / null-throws `--cell-list` |
| `--cleanup-observed` | band-cleanup: also refine along the observed verdict edge (needs `cls_observed.root`) |
| `--prepass-target wilks\|gauss-cls\|gauss-cls-observed` [wilks] | build-mesh: refine around Wilks contours of null throws, or around the Gaussian-CLs band lines (null-Asimov Δχ² at 13.4/7.44/3.84/1.99/1.11 for 95%; one scan, no throws); `-observed` adds the observed line (reads the data) |

Non-axis physics must be `--fix`'d or profiled (`--profile-params z`: z fitted to the data once
per cell at init-bank, where that cell's toys are thrown, and refitted in every fit at the cell —
data, bank toys, null throws — as in the ATLAS/CMS CLs procedure; the bank then belongs to that
dataset, `observed` refuses another). The bank records `-c`, `--shapeonly`, config, model, the
null, the `--fix` values, axes, `--event-by-event` and the covariance options; every later
stage refuses a mismatch.

Speed: profiled toy fits accept `--scan-fit-options n_latin_points 0` (descend from the seeds
only: cell ẑ, z's default, the ladder minima) — same toys on the fake 3+1, ~1.5× faster.
`profile_ladder_scan 0` drops the ladder too, but only when z's profile has one minimum
(ξ at small mixing has two branches: toy means moved by 2.3). The other speed-ups are the
`--cell-list`, `--write-topup-list`, `--cleanup-observed` and `--prepass-target` options above.

### `mcmc` (work in progress — not for results)
`--nchains N`, `--hmc` (experimental), `--vars` (ignored). Writes
`TAG_OUT_PROMCMC_chains.root`. The post-fit MCMC inside `global`/`profile` is the
supported one.

### `scale-test`
`-N,--n N` [1000] base count; `--tests` letters a..r or groups `fillspectra, metric,
metricgrad, fit, pseudo, collapse, mcmc, all` (timing) and opt-in checks `gradcheck`
(o), `gradmodes` (p, + `--grad-presets`, `--throw-systs`, `--throw-phys`),
`priorthrow` (q), `cov2spline` (r). Greppable lines: `[SCALETEST]`, `[GRADCHECK]`,
`[GRADBENCH]`, `[PRIORTHROW]`, `[COV2SPLINE]`.

### `proletariat` (grid staging/submission; runs before XML parsing)
`--script FILE` (required), `-N,--n-jobs` [2], `--lifetime` [2d; 3d max on FermiGrid],
`--memory MB` [4000], `--disk MB` [10000], `--input FILE…` (extra files), `--dry-run`,
`--group` [sbnd], `--role` [Analysis], `--singularity-image` / `--sl7` (AL9 default),
`--resource-provides`, `--lines` (replaces defaults), `--jobsub-arg` (append raw),
`--profit-bin`, `--backend jobsub|slurm` (slurm is a stub). Auto-bundles from cwd:
`TAG_prop.bin`, `TAG_syst.bin`, `TAG_data.bin`, overlap files, `TAG_OUT_mesh.bin`,
`TAG_OUT_bank.bin`. Not bundled — pass with `--input`: `TAG_detvar_props.bin`,
PROjector constraint files, `--cov-reference-file` files.

### `protest`
Developer scratch pad. Ignore.

## 4. Run cards (`--config`)

TOML (or INI). Keys are long option names without the leading `--`, inner hyphens kept
(`file-verbosity`; `file_verbosity` is silently ignored); flags take `true/false`;
multi-value options take arrays. Global options at the top, subcommand options under
`[subcommand]` — **a `[subcommand]` section also runs that subcommand**. Command-line
values override the file. **Misspelled keys are silently ignored** (`nthreads = 8`
leaves you on one thread) — check the first log lines, which echo the xml, tag, output
and nthread actually used. Example: `assets/run_card_example.toml`.

## 5. Output files (prefix `TAG_OUT_`)

| Subcommand | Files |
|---|---|
| process | `TAG_prop.bin`, `TAG_syst.bin` (+ `_data.bin`, `_detvar_props.bin`, `_overlap_mc.bin`, `_overlap_data.bin`) |
| plot | `PROplot_Variable_<i>_CV.pdf`, `_ErrorBand.pdf`, `PROplot_Osc.pdf` (with `-i`), `PROplot_Spline.pdf` (`--with-splines`), `PROplot_Covar.pdf` (`--with-covar`), `fractional_systematics.pdf`, `ratio_fractional_systematics.pdf`, `PROplot.root` |
| global | `global_fit.txt`, `PROglobal_hists.pdf`, `PROglobal_postfit_posteriors.pdf`, `PROglobal_postfit_correlation_matrix_nuisance_only.pdf`, `PROglobal_postfit_covariance_pulls.pdf`, `PROglobal_postfit_pull_distributions.pdf`, `PROglobal_postfit_band_mcmc_autocorrelation.pdf`, `PROglobal_Harmonic_Scan.pdf`, `PROglobal.root`; with `--mcmc-correlations` also `PROglobal_postfit_correlation_matrix.pdf`, `_corrmat_mcmc_autocorrelation.pdf`, `_mcmc_chain` TTree |
| profile | `PROfile.pdf` (Δχ² per parameter), `PROfile_1sigma.pdf`, `_1sigma_detailed.pdf`, `_1sigmaMCMC.pdf`, `PROfile_vertical_*.pdf`, `PROfile_points.txt`, `PROfile_hists.pdf`, post-fit PDFs as global, `PROfile.root`, `global_fit.txt` |
| surface | `surface.txt` (dense) or `surface_amr.txt` + `amr_mesh.pdf` (AMR), `surf.root` (Δχ² TH2D + `BestFitTree`; with `--brazil-band` the TH2Ds `surf02 surf16 surf50 surf84 surf98` + `brazil_throw_surf_<i>`, nothing drawn), `surface.pdf`, `PROcurve.pdf` (curve mode, which exits before `global_fit.txt`), `statonly_surface.txt` (`--statonly`), `global_fit.txt` |
| fc | `FC.root` (TTree + `fc_meta`), `FC.csv`, `FC_meta.txt` |
| fc-adaptive | `mesh.bin`, `bank.bin`, `brazil.bin`, `brazil.root`, `cleanup_mesh.bin`, `afc_slice1.root` (build-mesh), `asimov_contours.root` (contour TGraphs + per-cell `cells` TTree, physical units), PDFs: `metamesh`, `throws`, `bank_summary`, `bank_per_cell`, `asimov_contour`, `asimov_verdict`, `brazil_band`, `bank_truth_<z>` / `asimov_zhat_<z>` (profile banks) |
| freq-cls | `mesh.bin` (shared with fc-adaptive), `cls_bank.bin`, `cls_null.bin`, `cls_band.pdf/.root` (expected band), `cls_observed.pdf` (contour), `cls_observed_map.pdf`, `cls_band_observed.pdf` (band + observed), `cls_observed_cells.pdf` (toy distributions near the threshold), `cls_observed.root` (`cells` TTree: dchi2_obs, p0, p1, cls, cls_err, toy counts, means and widths) and `cls_observed.txt` (same, physical units), `cls_bank_summary.pdf`, `cls_bank_per_cell.pdf` |
| PROjector stage 1 | `PROjector_constraint.bin` |
| proletariat | `grid_dir.tar` in cwd |

Every rendered page carries a "PROfit vX.Y.Z" watermark, which identifies the build
that made a plot.

## 6. Fit options

Set with `--fit-options KEY VAL …` (global fit) or `--scan-fit-options` (profile,
surface, FC, mesh fits). `PROfit -x any.xml --fit-help` prints all of them.

| Key | Meaning |
|---|---|
| `n_latin_points`, `latin_diversity_factor`, `latin_phys_only` | Latin-hypercube start points (grad-* presets: physics only); `n_latin_points 0` = no LHS or swarm, descend from the fit's seeds only (one LHS point if it has none) |
| `profile_ladder_scan` [40], `profile_ladder_keep` [3] | `--profile-params` fits: ladder evaluations over each profiled range / minima kept as seeds (0 = no ladder) |
| `n_localfit`, `localfit_warm_nuisance`, `n_max_local_retries` | L-BFGS-B multistarts |
| `use_bkg_seed` [1] | include the background-only seed (physics at model defaults) |
| `precondition` [-1 auto] | Gauss-Newton diagonal scaling of descents (auto = on for LBL models) |
| `ordering_octant_seeds`, `ordering_octant_polish`, `profile_nuisances` | as the CLI flags |
| `n_swarm_particles`, `n_swarm_iterations`, `swarm_*` | particle swarm (classic presets) |
| `MCMC-Iterations`, `MCMC-Burnin`, `MCMC-Chains` [0 = one per thread] | post-fit MCMC |
| `harmonic_*` | Δm² harmonic seed scan (e.g. `harmonic_dense_lo/hi`, `harmonic_scan_mode`) |
| `m`, `epsilon`, `epsilon_rel`, `past`, `delta`, `max_iterations`, `max_linesearch`, `min_step`, `max_step`, `ftol`, `wolfe` | L-BFGS-B |
