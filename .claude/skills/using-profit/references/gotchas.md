# Gotchas, stale artifacts, known issues, troubleshooting

> Written for v3.0.6-dev. **When in doubt, check the code** (where to look: SKILL.md,
> "When in doubt, check the code"); if it disagrees with this file, the code wins.

State as of PROfit v3.0.6-dev (2026-12-04). Dated entries tell you whether an old result
or artifact was produced before a fix.

## Contents
1. The stale-artifact rule and its table
2. Configuration traps
3. Command-line traps
4. Interpretation traps
5. Benign messages
6. Known open issues and limitations
7. Troubleshooting by symptom

---

## 1. The stale-artifact rule

The cache hash covers **the XML text only**. Code changes, and several XML-adjacent
settings, never invalidate anything: old `_prop/_syst.bin`, `FC.root`, fc-adaptive
`_mesh/_bank/_brazil.bin` and PROjector constraint files **load silently**. Regenerate
them yourself whenever the list below applies. Caches: re-run the `process` subcommand
(it always rebuilds; `--force` does **not**). FC/AFC/PROjector artifacts: delete them and
rerun with a new `-o`.

- you changed `<model>` (tag, attributes, template parameters, `<prior>`s), a
  `<correlation>`, a MC ROOT file in place, or added files to a wildcard;
- PROfit was updated with a fix that touches what the artifact contains. Fixes that
  changed physics, newest first:

| Date (fixed) | Affected | Regenerate |
|---|---|---|
| 2026-12-03 | `<WeightMaps>` parsed but never applied (now refused at parse) | configs that used it: move to `weight_N`/`include_only_weights` and re-`process` |
| 2026-12-03 | `surface --surface-amr` Δχ² measured from the mesh minimum (too-loose contours on fluctuated data) | AMR surfaces of real/fluctuated data |
| 2026-12-03 | covariance→spline dropped small eigenmodes; knob definitions changed | anything with `covariance_to_spline*`/PROjector; old constraints are refused; knob values in old `_global_fit.txt`/FC.csv don't carry over |
| 2026-12-02 | `fc --gof` compared the free fit for data vs pinned fits for toys (p biased high) | old GOF p-values (`--gof --reuse` on the old file gives the corrected value) |
| 2026-12-01 | process-time sums in float (≈1% drift at ~1e6 events/bin; Σw² overflow without `pot=`) | `_prop/_syst.bin` of large samples (re-`process`) |
| 2026-11-24 | correlated spline priors (XML `<correlation>`, PROjector) fitted but thrown marginally; poisson ignored the PROjector prior | FC/AFC/brazil/pseudo-experiment results of such configs; all pre-fit bands changed |
| 2026-11-23 | `CNP` μ was the physics-only CV; no analytic gradient | every CNP result, FC.root, AFC artifact, PROjector constraint |
| 2026-11-19 | binned predictions **dropped events outside the kinematic binning** (FD lowest bins up to ~65% low on the test config) | binned results of configs with uncovered events |
| 2026-11-04 | post-fit MCMC sampling box floored an unbounded log10 mixing at −5, so a no-signal best fit (at its default, −8/−10) sat outside it and the Correlations chain accepted nothing | post-fit correlation matrices and `_mcmc_chain` trees of no-signal fits (bands were fine) |
| 2026-10-13 | `fc` and `fc-adaptive` ignored physics `--fix`/`--syst-only`; fc-adaptive banks of 3-parameter models pinned z at its default while the prepass profiled it (`--profile-params` added; `fc` still tests the 3D point without it) | those runs |
| 2026-10-08 | `restrict=` ignored by the global fit; `--fix` didn't pin restricted splines (every norm) | results with restricted or `--fix`'d restricted splines |
| 2026-10-06 | toy covariance thrown at one fixed spectrum (fc, surface brazil, AFC bank) | FC.root, AFC `_bank/_brazil.bin`, surface-brazil results |
| 2026-10-06 | covariance square root for throws was a float SVD with a 1e-8 cutoff, dropping real low-count-bin variance | every covariance throw (FC, AFC, brazil, `--pseudo-experiment`, bands); old throws are not reproducible |
| 2026-10-05 | uniform-prior splines thrown as truncated N(0,1); FC.root `syst_throw` labels shifted by nphys | FC/AFC of configs with uniform splines; old FC label columns are mislabelled |
| 2026-09-30 | PROjector Hessian on one-sided (DetVar) splines → posteriors ~100σ wide | constraints with one-sided splines |
| 2026-09-11 / 09-24 | `--shapeonly` rewritten (old one rescaled data; then a build-time rescale erased beam-vs-cosmic shape) | every `--shapeonly` result/FC/AFC/constraint |
| 2026-08-31 | norm response wrong for non-fit variables (and the fit when the fit variable ≠ 0) | `_syst.bin` (re-`process`) |
| Aug 2026 | `SBL_3+1_angles` νμ disappearance 4× too weak | all results/artifacts with that model |
| Aug 2026 window | `norm` systematics matched zero subchannels (constrained nothing) | `_syst.bin` from that window |
| 2026-07-15 | MC-stat used √N instead of N_eff (anti-conservative with varying weights) | `_prop.bin` |
| v3.0.4 | LBL took one `L/E` parameter read as E at 1300 km | LBL configs must migrate inputs |
| v3.0 (Aug 2026) | default gradient analytic (was central-lin), default presets grad-* | reproduce old numbers with `-p good fast --grad-mode central-lin` |

**Which fixes does my artifact predate?** Release tags: v2.3.0 2026-04-12, v3.0.0
2026-09-02, v3.0.1 09-04, v3.0.2 09-15, v3.0.3 09-16, v3.0.4 09-29, v3.0.5 10-06. v3.0.5
has the 2026-10-06 float-SVD fix but not the 2026-10-06 toy-covariance fix; that and
everything later is only in v3.0.6-dev builds (check the git commit date of the build).
Find the version that made an artifact from its run's log header (`PROfit version v…`),
any PDF watermark, or `FC_meta.txt` (`version:`). fc-adaptive `.bin` files record no
version — use the log of the run that wrote them, or the file date as an upper bound.

`fc --reuse` checks `fc_meta` (point, params, metric, model, config hash, covariance
mode, priors, overlap) and refuses a mismatch; fc-adaptive plain (non-profile) banks and
meshes are **not** checked against config hash, metric, shape-only or covariance mode,
and merges cannot check XML/metric/preset/grad-mode. Keep a README per study recording
the exact command lines and version.

## 2. Configuration traps

- **`<variable>` order must match `<bins>` order** in every `<branch>`. Swapping true E
  and true L/E with similar ranges is silent (an older ICARUS tutorial XML copy had this).
- Underscores inside mode/detector/channel/subchannel names break fullname matching.
- Patterns are unanchored: `numu` matches `numubar`. Anchor (`^nu_FD_numu_`).
- True-L/E binning too narrow (overflow-cell WARNING) or too coarse (aliasing near
  π/(1.267Δ)) — see xml.md §11.
- A spline `binning=` other than the fit variable is averaged through the *unoscillated*
  migration — wrong under oscillation. Default (`reco`) freezes to the fit variable **at
  process time**: re-`process` after changing `fit="true"`/`--fit-variable`.
- Norm systematics in another variable than the fit variable are diluted (WARNING).
- Knob range = parameter bounds and throw range unless `restrict=` is set (±1σ-only knobs
  clamp at ±1). One-sided knobs (0, 1) put the CV on a bound.
- HistVar `<subchannel>` names are exact and unchecked (a typo disables the syst).
- Missing `<MCFile pot=>` ⇒ weights ≈ detector POT (warns); extreme weights can then
  overflow the covariance build ("not positive semi-definite").
- Same-process production splits across files: each `pot=` must be the **combined**
  exposure. Wildcards: `pot=` = sum over matched files.
- Weight branches written by uproot/awkward are not `std::vector<double>` → crash.
- `apply_to_subchannel` cannot exempt one of two files sharing a subchannel.
- `incl_systematics="false"` events in a subchannel shared with systematic-carrying
  files dilute the other file's fractional systematic (correct behaviour, but know it).
- A `type="norm"` systematic whose pattern matches only `incl_systematics="false"`
  subchannels (cosmics, beam-off) is a fit parameter that **does nothing** — the events
  never receive any weight-based response. Use `norm_to_covariance` or `flat` for them
  (both verified to act on such bins).
- Changing a `plot="false"` variable to `plot="true"` needs a fresh `process`.
- LBL per-event `L`+`E` with fine truth binning ⇒ tens of GB (OOM).
- `fc`/`fc-adaptive` build one model per thread: memory = threads × response matrix.
- `<correlation>` + `--projector` is fatal; correlated blocks of one-sided splines can be
  unsamplable (fatal up front).
- `--inject-systs` with an unknown spline name logs an ERROR and **ignores** it (not fatal).

## 3. Command-line traps

- Global options after the subcommand name are rejected.
- `--syst-list`, `--exclude-systs`, `--fix` are exact names (or tags/plotnames for the
  first two); everything else pattern-like is a regex.
- `--syst-list` drops MC-stat unless listed; `--exclude-systs` keeps it unless named.
- `-c poisson` with any covariance systematic selected (incl. MC-stat) is fatal.
- `surface`/`fc-adaptive` default to `--xvar sinsq2thmm --yvar dmsq`; other models need
  explicit axes (an unknown name is fatal; a wrong-but-valid one gives a meaningless scan).
- `fc` on a 3-physics-parameter model without `--profile-params` tests the 3D point;
  `fc-adaptive` refuses to run until every non-axis parameter is profiled or `--fix`'d.
- `fc-adaptive` stages need the same `-o`, axes and mesh options; `--n-pe-min` matters at
  the `asimov`, `brazil` and `merge-brazil` stages too.
- `fc-adaptive --cl` takes fractions (`0.9`); `--cl 90` is silently clamped to CL = 1.0.
  (The repo's reference grid worker passes `--cl 90`, harmless only because `init-bank`
  doesn't classify.)
- `fc-adaptive --mode asimov` classifies whatever data is loaded: real data if the XML has
  `<data>`; add `--use-fake-data` for the expected (null Asimov) contour.
- The fit variable is not recorded in `fc_meta` or AFC banks, so `fc --reuse` and AFC
  merges/top-ups will not catch a `--fit-variable` change — rerun them from scratch.
- `-n` changes results (thread seeds shift the global RNG); compare runs at equal `-n`.
- Run cards: misspelled keys silently ignored; a `[subcommand]` section runs it.
- Logs from builds before 2026-12-04 do not state which χ² metric (`-c`) was used;
  newer ones print `PROfit chi2 metric: <name> (-c|default)` at the top. `fc_meta` and
  PROjector constraints always store it.
- `--force` only skips the hash/metadata checks; it never rebuilds. `process` always
  rebuilds.
- `--event-by-event` switches off the analytic gradient and grad-* presets (slow).
- `--scale` only scales events inside variable 0's range; `--rateonly` breaks 2D fit
  variables.
- `--pseudo-experiment --exclude-systs X` still throws X into the toy data (by design).
- `--legacy-postfit-error` is deliberately not statistically correct.

## 4. Interpretation traps

- Physics values in outputs are fit-space (log10); inputs are physical.
- Raw Wilks contours on real data can be badly off near zero mixing — FC for results.
- The post-fit band agreeing with data is partly by construction.
- Under `--variable-cov` real-data fits lean to larger predictions; quote the mode.
- `--lndet` on Asimov can give χ²_min < 0 and spurious minima.
- `fc --gof` at the data's own best fit overstates p by ~nphys dof.
- Shape-only discards the ND/FD rate ratio.
- One pseudo-experiment shows nothing about bias — use medians over many.
- On Asimov data all metrics agree at the best fit; metric choice shows on fluctuated
  data only.
- Pull histograms of correlated pulls are *narrower* than N(0,1) when everything is right.
- The L-BFGS Hessian is not the post-fit covariance.
- Kinks in profile curves are local minima of single scan fits, not physics.

## 5. Benign messages

- `line search step became smaller than minimum` (L-BFGS-B, routine near optima).
- `Fit summary: refinement threw on N/M start points … benign, pre-refinement candidate
  chi2s retained`.
- `A lower global best fit was found during PROfile, but less than relatively 1e-3 …`
  (worry only at "Adopting it as the global best fit" with a large difference).
- `TCling::LoadPCM … PROfit_dict_rdict.pcm file does not exist` (binary copied without
  its `.pcm`).
- Deprecated-alias warnings for old model tags and metric names.
- `A harmonic seed (…) beat the first-pass global fit; adopting it` — the harmonic Δm²
  scan doing its job.
- `the fit at the tested point (chi^2 …) beat the global fit (…)` in `fc` — harmless when
  the two χ² differ at the 1e-6 level (Asimov); a sizeable gap means the global preset
  is too weak.
- Default-CV low-stat bin warnings (`… expected events (<1)`): informational; consider
  coarser bins under neyman.
- Result lines (`FC Corrected pval …` in `fc`, `AMR done …` in `surface`) are printed at
  ERROR level on purpose so they show at `-v 1`.
- "Unclaimed subchannel" WARNING (a subchannel no branch fills) — check it's intended.

## 6. Known open issues and limitations (2026-12-04)

- LBL physics FD step is a fixed raw 1e-3: `LBL_3nu-*` Δm² gradients (no closed form) and
  preconditioner scales are unreliable; gradcheck references for LBL masses too.
- Covariance metrics build and factorise M in float; with ~1e6-event bins and large
  systs the stat part is resolved to ~0.1% (no problem observed yet).
- PROjector + `-c poisson` pre-fit dies in the band step ("All eigenvalues are below
  tolerance") once the residual is dropped.
- fc-adaptive plain banks/meshes not validated against config hash/metric/covariance mode.
- hist1d/hist2d: a value exactly on the histogram's upper edge takes the overflow content.
- Under/overflow cell means use events valid in any variable, so the binned prediction can
  depend (few %) on other declared variables; only wider L/E binning fixes edge bias.
- Event-matching variables are stored as float (run/event numbers > 2^24 lose precision).
- 2D variables as model kinematic input are not rejected but use only x edges.
- `mcmc` subcommand is work in progress; HMC is experimental.
- The default metric changed from `neyman` to `CNP` on 2026-12-08. Results made without `-c`
  before then are neyman. FC files and PROjector constraints record the metric and refuse a
  mismatch; fc-adaptive meshes/banks/brazil archives do not (except in profile mode), so
  continue an older AFC run with `-c neyman` or it mixes the two statistics silently.
- Statistical overlap: neyman only (`-c neyman`; the default CNP is refused); MC-stat off-diagonals and cross-stage PROjector
  sharing not included.
- `fc --fixed-cov` uses one run-wide reference (by design); "fixed at each tested point"
  for appearance exclusions is not implemented.

## 7. Troubleshooting by symptom

| Symptom / message | Likely cause | Fix |
|---|---|---|
| hash mismatch ERROR loading `TAG_*.bin` | XML edited since `process` | `process` again (or new `-t`); `--force` only if you know the change is irrelevant |
| `The following arguments were not expected` | global option after the subcommand, or a typo | move global options before the subcommand; check `--help` |
| "Invalid configuration", exit 1 at parse | a parse-time refusal (xml.md §13) | read the ERROR line above it |
| `Cannot find source file …PROfit_dict.cxx` at cmake | `rootcling` not on PATH at configure | put ROOT's `bin` on PATH, reconfigure |
| `root: command not found` | ROOT not on PATH | `scripts/profit_env.sh` finds it; source `thisroot.sh` |
| segfault / heap corruption reading MC | weight branches not `std::vector<double>`, or friend trees misaligned | rewrite branches as real vectors; check entry counts |
| zero-match / invalid regex fatal | pattern typo or unescaped `&`/`<` in XML | fix pattern; escape |
| "raise the upper edge of variable N's <bins> …" | true-L/E range too small | widen as told, re-`process` |
| "not positive semi-definite" building covariances | absurd weights (missing `pot=`) or broken universes | add `pot=`; inspect universes with `plot --with-covar` |
| poisson refuses to run | covariance syst (incl. MC-stat) selected | `--exclude-systs` them, MC-stat included (by its XML name, e.g. `MCStat`); `covariance_to_spline`/PROjector promotion still leaves a `…_resid_cov` unless `include_resid_cov="false"` / `--projector-drop-residual`, and never promotes MC-stat |
| fit result changes with `-n` | expected (RNG streams) | compare at equal `-n`; `-n 1 --seed N` for bitwise |
| global χ² not ~0 on Asimov null | model_rule wrong, injected point mismatched, prior centres off, `--inject-cv` used | check with `-i … plot`, `summarize_log.py` |
| profile finds much lower minimum | global preset too weak / degenerate minima | `-p grad-deep`, check harmonic scan PDF |
| LBL fit lands in wrong ordering/octant | multimodal | `--ordering-octant-polish` and/or `--ordering-octant-seeds`; not `-p fast` |
| contour looks jagged / misses islands | coarse AMR initial grid or levels | raise `--amr-initial`/`--amr-levels`; check `amr_mesh.pdf` |
| AFC stage "required mesh artifact … not found" | different `-o` between stages | same `-o` everywhere |
| AFC asimov/brazil: cells undecidable (grey) | those cells have fewer PEs than that stage's `--n-pe-min` (default 50, floor 10) | pass the bank's `--n-pe-min` at the asimov/brazil stage, or top up |
| merge-bank keeps few PEs | footprints changed or same-seed duplicates | merge meshes first; distinct seeds |
| `fc --reuse` refuses | `fc_meta` mismatch | rerun with matching options, or `--force` if you're sure |
| PROjector stage 2 refuses constraint | different XML/systs/metric/shape/cov flags, or pre-2026-12-03 knobs | rerun stage 1 with the same options |
| "A correlated block of N spline prior(s) … keeps only … joint draws inside its fit box (acceptance … < 1e-3)" fatal | correlated one-sided splines in tight boxes | widen `restrict=` or loosen correlations |
| plots and ROOT outputs disagree in units | `--scale-by-width`/`--area-norm` are draw-time only | ROOT error bars are raw counts |
| `TTree::Draw` of `best_fit`/`syst_throw` gives garbage | split `map<string,float>` branches | read in a macro or use CSV/text outputs |
| memory blow-up / OOM-kill | fine kinematic binning × subchannels × threads; LBL L×E grids; `-j` builds | `plot="false"` on model-only variables, leaner truth bins, fewer threads |
