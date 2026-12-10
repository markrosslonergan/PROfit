---
name: using-profit
description: Run, configure, debug and validate PROfit (the Elephant_Vanishes repo), the C++ neutrino-oscillation fitting framework for SBN/ICARUS/SBND and long-baseline studies. Covers the PROfit XML config, the `PROfit` CLI and its subcommands (process, plot, global, profile, surface, fc, fc-adaptive, freq-cls, PROjector, proletariat, scale-test), choosing metrics, covariance modes and fit presets, Feldman-Cousins and Brazil bands, reading outputs, the regression test suite, and the gotchas that silently give wrong answers. Use this skill whenever the user mentions PROfit, PROfit XML, `_prop.bin`/`_syst.bin` caches, `fc-adaptive`, PROjector, sterile-neutrino or 3+1 sensitivity contours made with PROfit, Δχ² surfaces/profiles from CAF ntuples, or asks to write or fix a PROfit config, run a PROfit fit, interpret PROfit output, or change PROfit source code — even if they don't name the skill.
---

# Using PROfit

PROfit is a frequentist fitting framework for short-baseline (and long-baseline)
neutrino-oscillation and BSM analyses. One XML file describes the whole analysis
(MC files, selections, binnings, oscillation model, systematics); one binary,
`PROfit`, turns it into spectra, covariances, response splines, fits, profiles,
2D surfaces and Feldman-Cousins (FC) confidence regions.

This skill reflects PROfit **v3.0.6-dev** (branch `project-SBN-dev`, December 2026).
PROfit changes quickly, so this skill, the tutorial and even `--help` can lag behind
the code.

## When in doubt, check the code

**The source code is the authority.** If this skill, the docs, `--help` or your own
expectation disagree, or a result looks surprising, or the answer decides a physics
result (a default, which events a systematic touches, what a file records, what a mode
classifies), read the code for the build in use before answering or acting. Say what you
checked and where (`file:line`). Don't guess and don't present a skill statement as
verified when it isn't.

- **Get the right source.** Inside the repo, use the working tree that built the binary
  (`scripts/profit_env.sh` warns if sources are newer than the binary). With only a
  binary, clone `https://github.com/markrosslonergan/Elephant_Vanishes` and check out the
  tag or commit matching the `PROfit version v…` line at the top of any log.
- **Find where a message comes from**: `grep -rn "distinctive text" bin src inc`.
- **Where things live**:

  | Question | Look in |
  |---|---|
  | Flags, defaults, which options exist | `bin/PROfit_cli.cxx`, defaults in `bin/PROfit_common.h` |
  | Setup order, what a subcommand actually does | `bin/PROfit.cxx`, `bin/PROfit_setup.cxx`, `bin/PROfit_<subcommand>.cxx` (`_afc` = fc-adaptive) |
  | XML elements/attributes, validation, what is hashed | `src/PROconfig.cxx` (`inc/PROconfig.h`) |
  | How MC and systematics are filled | `src/PROcreate.cxx`, `src/PROcess.cxx` |
  | Splines, covariances, decompositions | `src/PROsyst.cxx` |
  | χ², gradients, ndf | `src/PROcovariance.cxx`, `src/PROmetrics/`, `inc/PROmetric.h` |
  | Models, tags, parameters, bounds, rules | `src/PROmodel.cxx`, `src/PROmodels/`, `inc/PROmodels/` |
  | Fitter, presets, fit options | `src/PROfitter.cxx`, `inc/PROfitter.h` |
  | FC, fc-adaptive and freq-cls | `src/PROfc.cxx`, `bin/PROfit_fc.cxx`, `bin/PROfit_afc.cxx`, `src/PROAdaptiveFC*.cxx` |
  | Plots, bands, pulls | `src/PROplot.cxx`, `inc/PROplot.h`, `src/PROpulls.cxx` |

- **Or test it.** A few-second run on a small config (`-n 1 --seed N --preset fast`, an
  Asimov `global`, `--inject-systs X 2` to see whether X moves anything) settles many
  behavioural questions faster than reading. This is how several gotchas below were found.
- When the code and this skill disagree, follow the code and tell the user, so the skill
  can be fixed.

Inside the source repo, a root-level `CLAUDE.md` (if present) and
`docs/tutorials/PROfit_Tutorial_v2.md` are the most detailed written references after
the code itself.

## First moves on any PROfit task

1. **Locate the binary and environment.** Run `scripts/profit_env.sh [path/to/PROfit]`
   (bundled with this skill). It finds the binary, the ROOT install (ROOT is often
   *not* on `PATH`), the version, and lists the `<tag>_*.bin` caches in the cwd.
2. **Identify the XML and the tag** (`-x`, `-t`). Caches are `<tag>_prop.bin` and
   `<tag>_syst.bin` in the *current directory*; run PROfit from where they live.
3. **Know what is cheap and what is expensive** before you launch anything (Cost
   column of "Choosing a workflow"). Profiles, surfaces and FC can take hours; try a
   small grid / few toys first, and run long jobs in the background with a log.
4. **Always pass `--log run.log`** (plus `-w 3` for an INFO-level file log) and a
   `--seed`. The log records the version, `-x/-t/-o/-n` (not the full command line),
   the χ² metric (`PROfit chi2 metric: …`; builds before 2026-12-04 omit it), the
   resolved fitter config, the covariance mode and the best-fit tables. Keep the exact
   command with every result. `scripts/summarize_log.py run.log` pulls out the lines
   that matter.

## Command shape (get this right first)

```bash
PROfit -x cfg.xml -t TAG [GLOBAL OPTIONS] SUBCOMMAND [SUBCOMMAND OPTIONS]
```

- **Global options go before the subcommand name; subcommand options after it.**
  `PROfit -x c.xml -t T global --seed 3` fails ("arguments were not expected").
- `-t TAG` names one *processing* of the ROOT files → `TAG_prop.bin`, `TAG_syst.bin`.
  The first run of any subcommand creates them (no explicit `process` needed).
- `-o OUT` (default `v1`) labels *results* only: every output is `TAG_OUT_*`. Use a
  new `-o` per study to avoid overwriting; it never touches the caches.
- Vector options (`-i`, `-p`, `--fix`, `--exclude-systs`, `--fit-options`, …) take
  following bare words. A subcommand name ends them, but put a flag between a vector
  option and anything ambiguous if parsing looks wrong.
- Long command lines can live in a TOML run card: `PROfit --config card.toml`
  (template in `assets/run_card_example.toml`; misspelled keys are silently ignored).

## Core concepts (needed to read anything else)

- **Fullnames**: every subchannel is `mode_detector_channel_subchannel`
  (`nu_FD_numu_signal`). Never put `_` inside a name. Every *pattern* in PROfit
  (`--scale`, `--bkg-subtract`, `--projector-prefit`, `norm`/`flat` systs,
  `apply_to_subchannel=`, template `subchannels=`) is an **unanchored regex** on
  fullnames — plain substrings work (`_ND_`), anchor with `^…$`. **`--fix`,
  `--syst-list`, `--exclude-systs` are exact names, not patterns.**
- **Variables**: each `<bins>` is a variable, numbered from 0 (`<bins2D>` first). One
  is the *fitting variable* (`fit="true"`, or `--fit-variable N`, default 0). The
  true-L/E (or E) variable feeds the oscillation model.
- **Parameter vector** = `[physics params, one per spline systematic]`. Most SBL
  physics params are fitted in **log10**. Inputs take **physical (linear) values**:
  `-i/--inject`, `--inject-cv`, `--fc-point`, `--cov-reference`, `--xlo/--xhi/--ylo/--yhi`.
  **Fit-space** values (log10 where the parameter is fitted in log10): `_global_fit.txt`,
  best-fit tables, surface `xval/yval`, `--cov-reference-file` input, `--curve-mode`
  points. FC.csv `best_*`/`cbest_*` and `FC_meta` `test_*` are physical.
  `--fix NAME` pins at the CV (no value). Spline params are in **σ units**.
  Covariance-type systematics are *not* parameters (marginalised in the χ² covariance).
- **Data**: unless told otherwise, the "data" is the Asimov CV. `-i` injects a signal
  into fake data; `--inject-cv` changes the *prediction* instead; `--poisson-throw`
  and `--pseudo-experiment` fluctuate it; real data come from a `<data>` section in the
  XML (or `-d data.xml`, for every subcommand) — then `-i` no longer changes the data;
  `--use-fake-data` ignores real data.
- **χ²** (default `CNP` since 2026-12-08; `neyman` before): `rᵀM⁻¹r + spline pulls`,
  `M = stat + (fractional cov scaled by the prediction)`. Metrics: `CNP` | `neyman` |
  `pearson` | `poisson`.

## Choosing a workflow

| Goal | Command (add `-n N --seed S --log f.log -o OUT`) | Cost |
|---|---|---|
| Build caches from ROOT files | `process` | once per XML change; minutes |
| Look at CV, bands, splines | `plot` (`--with-splines`, `--with-covar`, `--bkg-subtract PAT`) | ~minute |
| Does a signal show up? | `-i dmsq 1 sinsq2thme 0.01 plot` | ~minute |
| Best fit + post-fit plots | `global` | 1–few min (most is the error band/MCMC) |
| 1D Δχ² per parameter | `profile` (`--probe` adaptive) | ~18 fits × every parameter |
| 2D Wilks contour | `surface --xvar … --yvar … --surface-amr` | hundreds–thousands of fits |
| FC critical value at one point | `-i … fc -u 1000` | (2 fits + harmonic Δm² scan) × universes |
| FC-corrected contour / Brazil band | `fc-adaptive --mode build-mesh → init-bank → asimov → brazil` (publication + grid recipe: `references/workflows.md` §6.1) | the big one; grid jobs |
| CLs exclusion (MicroBooNE frequentist CLs) + expected band | `freq-cls --mode build-mesh → init-bank → null-throws → observed` (`references/workflows.md` §6.2) | 2 nuisance-only fits per toy, no physics search; seconds with covariance-only systematics |
| ND constraint as prior for FD | `--projector-prefit "_ND_" global`, then `--projector file.bin <any>` | 2 stages |
| Sensitivity band (Wilks) | `surface … --brazil-band` | ~1000× a surface |
| Grid submission | `proletariat --script worker.sh -N 500 --dry-run` | — |
| Timing / gradient self-checks | `scale-test --tests gradcheck` | minutes |

Full recipes with every flag: `references/workflows.md`. CLI reference:
`references/cli.md`.

## Recommended settings

| Setting | Fast (development, scans) | Accurate (results) |
|---|---|---|
| Metric `-c` | `neyman` | `CNP` (default), checked with `fc` at a few points |
| Covariance mode | see below | see below |
| Gradient | `analytic` (default) | same |
| Presets `-p GLOBAL SCAN` | `grad-good grad-good` (default) | `grad-deep grad-deep`; confirm vs `grad-overkill` |
| 2D contours | Wilks (2 dof) with `surface --surface-amr` | Feldman-Cousins (`fc-adaptive`) |
| AMR | `--amr-initial 10 --amr-levels 2–3` | `--amr-initial 14 --amr-levels 4` |
| FC toys per point | ~100/(1−CL) (1000 at 90%) | 300–500/(1−CL) |
| Pre-fit band throws | `plot --band-throws 1250` (default) | 2500, check vs 10000 |
| Reproducibility | `--seed N` | `--seed N --required-version vX.Y.Z` in every script |

**Covariance mode.** The default `--variable-cov` rebuilds M from the prediction at
every point without ln det M, which biases fits toward *larger predictions*
(disappearance limits too strong, appearance pushed toward signal; Asimov unaffected).
`--fixed-cov` holds M at a reference point and is the recommended mode for physics:
for **disappearance**, fix at no-oscillation (conservative), ideally with the splines
at their fitted values (`--cov-reference-file TAG_OUT_global_fit.txt --cov-reference
sinsq2thmm 1e-10`); for **appearance, never fix at no-oscillation** — the signal then
carries no systematic (a toy rejected the true point 47% of the time instead of 10%);
fix at the global best fit near an excess. Avoid `--lndet` except for studies (it
breaks Asimov). Always quote the mode with a result (log line `Covariance M: …`).
Details and evidence: `references/statistics.md`.

## The gotchas that bite most

Each of these has produced silently wrong results. Full list with explanations,
plus a troubleshooting table by symptom/error: `references/gotchas.md`.

1. **Nothing checks the code version, and the hash only sees the XML text.** After a
   PROfit update that fixes physics, old `_prop/_syst.bin`, FC.root, `fc-adaptive`
   `_mesh/_bank/_brazil.bin` and PROjector constraints still load silently. Two cases:
   - **Caches** (`_prop/_syst.bin`) are stale after code fixes to processing, new files
     matching a wildcard, or a MC ROOT file edited in place → re-run the `process`
     subcommand (it always rebuilds).
   - **Results/artifacts** (FC.root, AFC `.bin`, PROjector constraints) are stale after
     physics code fixes or any change to `<model>` (tag, attributes, `<prior>`s),
     `<correlation>`s, metric/covariance options or fit variable → delete and rerun them.
     Caches stay valid for these. Dated fix list: `references/gotchas.md` §1.
2. **`--force` only skips the hash/metadata check**; it never rebuilds anything.
3. **Determinism needs `-n 1 --seed N`.** Multithreaded runs are statistically
   equivalent, not bitwise identical; `-n` also shifts the global RNG stream.
4. **`surface`/`fc-adaptive` default axes are `sinsq2thmm`/`dmsq`** (νμ disappearance;
   a default missing from the model falls back to parameter 1 (x) / 0 (y), warned). For
   any other model pass `--xvar/--yvar` and ranges explicitly.
5. **`fc` on a 3-physics-parameter model (3+1) tests the full 3D point** (3 dof)
   unless you pass `--profile-params z`; `fc-adaptive` refuses to run until every
   non-axis physics parameter is in `--profile-params` or `--fix`'d.
6. **All `fc-adaptive` stages of one study must share `-o`** (artifacts are keyed by
   it), and grid jobs must use **distinct `--seed`s** (duplicates are dropped at merge;
   `hadd`ed FC files are never deduplicated).
7. **`-c poisson` refuses any covariance systematic, MC-stat included** — exclude them
   (`--exclude-systs`) or promote them to splines.
8. **True-L/E binning must cover the oscillating events and be fine enough.** Heed the
   "raise the upper edge of variable N's <bins>" WARNING; never scan within 10% of the
   alias Δm² = π/(1.267·Δ) (Δ = L/E bin width in km/GeV). Recipe in `references/xml.md`.
9. **Switching the fit variable properly means re-processing with it.** `--help` says
   `--fit-variable` needs no re-`process`, but every systematic without an explicit
   `binning=` (splines *and* norms) stays on the variable that was fitted when `process`
   ran. To fit variable N: put `fit="true"` on it in the XML (or pass `--fit-variable N`
   to `process` and to every later run), run `process`, then rerun fits/scans/FC (old FC
   and AFC artifacts don't record the fit variable). Flipping a variable to `plot="true"`
   also needs a fresh `process`.
10. **`fc-adaptive --cl` takes fractions** (`--cl 0.9`; default 0.683 0.90 0.954).
    `--cl 90` is silently clamped to CL = 100%. `--n-pe-min` (default 50) must also be
    passed to `asimov`/`brazil`/`merge-brazil` or thin banks are undecidable everywhere.
11. **Benign log noise** — don't chase it: L-BFGS-B "line search step became smaller
    than minimum", "Fit summary: refinement threw … benign", "A lower global best fit
    was found during PROfile" with a tiny relative difference (a large one means the
    global preset was too weak). More in `references/gotchas.md` §5.
12. **Trust the MCMC post-fit outputs, not the L-BFGS Hessian**; the standalone `mcmc`
    subcommand is work-in-progress. Old model tags (`nueapp`, `3+1`, …) still work as
    aliases of the canonical `SBL_…` tags.
13. **Wilks is not enough for headline contours** (physical boundary at zero mixing,
    Δm² undefined there). Spot-check with `fc`, publish with `fc-adaptive`.
14. **`incl_systematics="false"` subchannels (cosmics, beam-off) ignore every
    weight-based systematic, `type="norm"` included** — a norm matching only them is a
    fit parameter that does nothing. Use `norm_to_covariance` or `flat` for them.
15. **`<variable>` order in each `<branch>` must match the `<bins>` order.** A swap
    between similar-range variables (true E vs true L/E) is silent and wrong.

## Reading results

- `TAG_OUT_global_fit.txt`: `Global best fit: chi2 = …`, then `name : value` in
  **fit space** (log10 only where the model fits log10; splines in σ, by plotname).
- Dense `TAG_OUT_surface.txt`: header (`Dimensions`, `Fixed indices`, `Parameters`),
  then `xval yval chi2 p0 p1 …`: `chi2` is **Δχ²** from the minimum, x/y fit-space
  (log10 iff the parameter is, whatever `--logx/--linx`). AMR `TAG_OUT_surface_amr.txt`:
  `x_phys y_phys delta_chi2 chi2_abs` per mesh point (x/y fit-space despite the name)
  plus a `# delta_chi2 baseline` line.
- `TAG_OUT_FC.csv`: per universe `chi2_osc` (free fit), `chi2_syst` (fit at the tested
  point) → Δχ² = `chi2_syst − chi2_osc` (`--gof`: `chi2_osc` = −999, statistic `chi2_syst`).
  `TAG_OUT_FC_meta.txt` records the tested point, metric, seed, version. fc-adaptive
  `TAG_OUT_asimov_contours.root`: contour TGraphs per CL + per-cell `cells` TTree (physical).
- Bundled helpers (pure Python, no ROOT needed):
  - `scripts/summarize_log.py LOG` — version, covariance mode, best-fit χ², ndf,
    FC quantiles, observed FC/GOF values and p-values, warning/error counts.
  - `scripts/surface_contours.py FILE --levels 2.30 5.99 [--raster] [--png out.png]`
    — contour crossings per row, optional raster (1-dof per Δm² row) limits and plot.
  - `scripts/fc_quantiles.py TAG_OUT_FC.csv [--observed X]` — critical values with
    binomial errors vs Wilks, and the p-value of an observed Δχ².
- ROOT files hold everything as objects; `TTree::Draw` on `map<string,float>` branches
  (FC `syst_throw`, surface `BestFitTree`) returns garbage — read them in a macro or
  use the CSV/text outputs. Output-file catalogue: `references/cli.md`.

## Validating a new or edited XML

1. `--legend-counts plot`: subchannel stacks and counts match the analysis note.
2. `-i <large signal> plot`: only the intended subchannels move (`model_rule`).
3. Binned vs `--event-by-event` at no oscillation and a few signal points.
4. Asimov `global` at no oscillation: χ² ≈ 0, all pulls 0.
5. `plot --with-splines`: no wild spline shapes.
6. Fractional-systematics breakdown by tag matches expectations.
7. `scale-test --tests gradcheck` (judge `mean_norm_rel`, ≲0.05 for analytic).
8. A few `--pseudo-experiment` globals: pull distributions look N(0,1).
9. `fc` at a few points vs Wilks.
10. Re-run with the same `--seed` and `-n 1`: identical `_global_fit.txt`.

## Working on the PROfit source code

Read `CLAUDE.md` at the repo root first if it exists, then
`references/developing.md` (architecture, conventions, how to add a model or metric)
and `references/testing.md` (the deterministic regression suite: run it before and
after any physics-touching change and compare). Leave commits to the user unless
asked. When the user specifies how a feature should behave, implement that; propose
alternatives with evidence rather than substituting them.

## Reference map

| Read this | When |
|---|---|
| `references/cli.md` | Exact flags for any subcommand, run cards, output files |
| `references/xml.md` | Writing/editing an XML: every element, systematic types, POT rule, binning rules, DetVar/HistVar, data, overlap |
| `references/models.md` | Model tags, parameters, bounds, rules, LBL inputs, template fits, physics priors |
| `references/statistics.md` | Metrics, covariance modes, ln det, shape-only, ndf, fitter/presets/gradients, priors, Wilks vs FC, post-fit bands, pulls |
| `references/workflows.md` | Copy-paste recipes for every workflow incl. fc-adaptive merges, profile FC, PROjector, grid |
| `references/gotchas.md` | Stale-artifact rules, traps, benign messages, known open issues, troubleshooting by symptom |
| `references/testing.md` | Regression suite, determinism, A/B recipes, self-checks, validation |
| `references/developing.md` | Code architecture and conventions for modifying PROfit |
| `assets/template_config.xml` | Annotated starting XML (modern syntax) |
| `assets/run_card_example.toml` | `--config` run card |
