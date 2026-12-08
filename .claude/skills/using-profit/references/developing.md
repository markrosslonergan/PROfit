# Developing PROfit (source-code changes)

> Written for v3.0.6-dev. **When in doubt, check the code** (where to look: SKILL.md,
> "When in doubt, check the code"); if it disagrees with this file, the code wins.

If the repo has a root `CLAUDE.md`, read it first: it is the maintained orientation
file with the full architecture table and every hard-won gotcha. This file is the
portable summary.

## Contents
1. Layout and build
2. Data flow and key classes
3. Conventions that keep results correct
4. Adding a model
5. Adding a metric or fit feature
6. Serialization, hashing and compatibility
7. Working etiquette

---

## 1. Layout and build

- `inc/` — **all** headers (none in `src/`); internal-only headers marked `@internal`.
- `src/` — library `PROfitLib`; models in `src/PROmodels/` (+ `inc/PROmodels/`),
  metrics in `src/PROmetrics/` (+ `inc/PROmetrics/`).
- `bin/` — the single `PROfit` executable: `PROfit_cli.cxx` (all options, `PROpt`),
  `PROfit.cxx` (`main()`, the shared setup chain: config → caches → model → systs → data/
  injection → PROjector hook → CV params → bounds/`--fix` → metric), `PROfit_setup.cxx`
  (the helpers that chain calls), `PROfit_fit.cxx`
  (`run_global_fit`, `draw_fit_result`), one `PROfit_<subcmd>.cxx` per subcommand,
  `PROfit_common.h` (private to bin/). Keep new features as thin calls into library code
  hooked into the setup chain.
- `tests/` — suite scripts and ROOT macros; `docs/tutorials/` — the user tutorial
  (update it with user-facing changes); `grid/` — worker scripts.
- Build: `cmake --build build --target PROfit -jN` (lower N if the link OOMs).
  Version: `project(VERSION)` + `PROFIT_VERSION_SUFFIX` in `CMakeLists.txt` → generated
  `inc/PROversion.h`.
- A new library `.cxx` goes into **both** `add_library(PROfitLib …)` lists in
  `src/CMakeLists.txt` (the MPI and non-MPI branches); a new `bin/` source into
  `bin/CMakeLists.txt`. Headers in `inc/` are globbed.

## 2. Data flow and key classes

XML → `PROconfig` (owns all bin indexing; hash) → `PROcess_CAFAna` reads MC →
`PROpeller` (per-event store) + `SystStruct`s per variable → cached `_prop/_syst.bin` →
`PROsyst` per variable (splines + fractional covariances; fits use `variable_systs[i_prime]`)
→ metric (`PROcovariance` engine with neyman/pearson/CNP subclasses; `PROpoisson`)
binds config, propeller, systs, model, data → `PROfitter` (LHS → PSO → L-BFGS-B,
harmonic seeds, preconditioning) / `PROfile` + `PRObe` (profiles) / `PROsurf` +
`PROmesh` (surfaces, AMR) / `PROfc` and `PROAdaptiveFC*` (FC) / `PROjector` →
ROOT/PDF/text outputs via `PROplot`, `PROpulls`.

| Class | Role / key facts |
|---|---|
| `PROconfig` | parses XML; bin layout `[mode][detector][channel][subchannel][bin]` per variable; collapse matrices (subchannels → channels, `M' = TᵀMT`); `i_prime` = fit variable; runtime fit-region mask `SetActiveBins`; runtime covariance options; regex helpers `CompilePattern/PatternMatches/MatchNames` |
| `PROpeller` | per-event weights, bin indices per variable, pre-binned matrices, MC-stat; `scale()` |
| `PROcreate` | ROOT → `SystStruct` (all systematic modes, DetVar, HistVar) |
| `PROsyst` | spline evaluation, covariance sums, cov↔spline (`DecomposeCovariance`), `subset/excluding` (preserve parameter order), `ApplySubchannelScopes` |
| `PROmodel` | `param_names`, `lb/ub`, `default_val`, `is_log10`, `get_probs`, `get_probs_grad`, `model_constraint`, physics grid incl. under/overflow cells |
| `PROmetric` / `PROcovariance` | value + gradient (5 modes) + Pull + reduction to active∧variance>0 bins; `Clone()`; `GetNdof()` |
| `PROfitter` | `Fit(metric, seeds, fixed_seeds)`; `localMinimize`; `calcFreqSeedPoints` |
| `PROsplinePrior` | `SplinePriorCovariance` (the one prior) and `SplinePriorSampler` (the one thrower) |
| `PROoverlap` | statistical overlap; `MakeToyData` is the single toy-data step |

Data (`PROdata`) is always collapsed; MC (`PROspec`) is uncollapsed until χ²/plot time.

## 3. Conventions that keep results correct

- **Parameter order is load-bearing**: `[physics, splines in spline_names order]`;
  seeds, banks, constraints index by it.
- **`PROmetric`'s copy constructor does not copy the bounds** — `lb/ub` and `is_fixed` do
  not survive copies (active bins and physics priors do). Use `Clone()`.
- The fit-region mask and covariance options live on `PROconfig` and are **snapshotted
  by metric constructors** — set them before any metric exists; that is how they reach
  FC/AFC/brazil workers, which build fresh metrics.
- New fresh-metric sites go through `MakeMetric` (`inc/PROmetrics/PROmetricFactory.h`).
- Code that builds its own model must copy the setup's physics bounds (`--fix`, `--syst-only`)
  into it — `calcFreqSeedPoints` reads ranges from the model, not the metric.
- After a fit, rebuild bounds from `metric.LowerBound()/UpperBound()`; spline bounds are
  `has_restrict ? restrict : knob range` everywhere.
- Any prior throw uses `SplinePriorSampler`; any toy covariance shift uses
  `ThrowCovarianceShift` at the toy's own prediction; toy data via `MakeToyData`.
- Any new loop summing per-event weights into bins uses `PROspecAccumulator` (double sums,
  float storage) — never `PROspec::Fill/QuickFill`.
- `FillSpectra`'s `var_index` has no default: pass `config.i_prime` wherever the default
  `CollapseMatrix(config, …)` is also used.
- Carried-only variables have no binned storage (`RequireBinnedVariable` throws).
- Any hand-built child XML string (DetVar/data configs) passes values through `XmlEscape`.
- Every rendered canvas save calls `drawVersionWatermark(&canvas[, BottomRight])` right
  before `Print/SaveAs` (not on the `"["`/`"]"` open/close calls).
- Pattern matching uses the shared regex helpers (unanchored `regex_search`).
- Parse-time errors: log + `exit(EXIT_FAILURE)`/`std::invalid_argument` caught as
  "Invalid configuration" — never an uncaught throw (core dump).
- Comments: brief and human; a comment earns its place by stating a constraint, unit or
  reason the code can't. Keep doxygen blocks and tutorial prose complete.

## 4. Adding a model

- Single-Δm² sine-kernel models are *recipes* in `PROmodels/PROmodelSine.{h,cxx}`
  evaluated by `PROsineModel` (amplitude + Jacobian lambdas). Converted recipes copy the
  legacy floating-point expression order verbatim for bitwise identity — don't tidy them.
- Otherwise subclass `PROmodel` (see `PROmodelLBL3p1` for a full example). The
  constructor sets `nparams`, `ivars`, `param_names`, `pretty_param_names`,
  `pretty_param_units`, `lb/ub`, `default_val`, `is_log10`, `prob_types`/`model_functions`,
  calls `build_param_index()` and `build_hists_and_combined()` (set
  `truth_overflow_cells = false` first if the model needs a uniform truth grid). Implement
  `get_probs`, and ideally a closed-form `get_probs_grad` — then override
  `has_analytic_gradient()` to return true (the base returns `nparams == 0`), enabling the
  grad-* presets. Put the fast-oscillating Δm² at parameter index 0
  (harmonic seed scan). Optional: `model_constraint`, `derived_quantities` (priors),
  `degenerate_variants` (seeding), `wants_preconditioning()`.
- Register the tag in `construct_model` (src/PROmodel.cxx; sine recipes in
  `find_sine_recipe`'s registry, PROmodelSine.cxx), add it to that function's
  "Unrecognized model name" list and the tag list in `get_model_from_string`'s doxygen
  (inc/PROmodel.h), and, for renames, to `canonicalize_model_tag`.
- Validate: probabilities vs an independent calculation, binned vs `--event-by-event`,
  `scale-test --tests gradcheck`, recovery of an injected Asimov point; add a suite test
  and a tutorial Appendix B entry.

## 5. Adding a metric or fit feature

- Covariance metrics: subclass `PROcovariance`, implement `Clone()` (pure virtual; the
  existing metrics re-run their constructor), override `statisticalVariances` (and,
  for prediction-dependent variances, `statisticalVariancesDependOnPrediction`,
  `statisticalVarianceSlope` for the analytic gradient, `singleChannelStatVariances`,
  `analyticFallbackMode`). Register the canonical name in `canonicalizeMetricName` and
  `MakeMetric`.
- New gradient paths: verify with `scale-test --tests gradcheck` (mean_norm_rel) and a
  fit A/B against `--grad-mode central-full`.
- New fit options: `PROfitterConfig` + `--fit-help` text + presets if relevant; keep
  defaults bitwise-identical unless the change is intended and documented.
- New CLI flags: `bin/PROfit_cli.cxx` with full `--help` text; mention in the tutorial.

## 6. Serialization, hashing and compatibility

- Caches are boost binary archives (`_prop`, `_syst`, `_data`, AFC `_mesh/_bank/_brazil`,
  PROjector constraints) with Eigen serializers in `inc/PROserial.h`. When adding fields,
  bump `BOOST_CLASS_VERSION` (SystStruct, PROpeller, PROjectorConstraint) — the AFC
  mesh/bank/brazil files carry their own `MAGIC` + `VERSION` header instead — and keep old
  versions loadable.
- Members that are serialized must be initialised (uninitialised memory makes caches
  non-deterministic).
- The hash covers XML only: a change to what a cache *means* silently invalidates old
  caches. Document such changes (CLAUDE.md gotchas, tutorial) and, for artifacts that
  record provenance (`fc_meta`, PROjector constraint versions, AFC manifests), record the
  new setting so mismatches are refused.
- Runtime options deliberately not hashed (model attributes, covariance mode, fit
  variable) must be recorded in result metadata where they matter.

## 7. Working etiquette (what maintainers expect)

- Don't commit or push unless asked; the maintainer reviews and commits.
- Build exactly the behaviour the user specified. Do suggest alternatives — with
  measurements and trade-offs — but implement them only after approval (they often run
  larger configurations than you can see).
- Before/after any physics-touching change: run the suite on both and compare; explain
  every difference.
- Speedups may change bits if you prove correctness (derivation + independent numeric
  check against the real code) and state what changes and by how much.
- When fixing a bug that changes results, say which existing artifacts become stale.
- Update `--help`, the tutorial and CLAUDE.md alongside user-facing changes.
