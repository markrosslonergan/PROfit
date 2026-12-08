# Statistics in PROfit: metrics, covariance, fitter, confidence regions

> Written for v3.0.6-dev. **When in doubt, check the code**: `src/PROcovariance.cxx`,
> `src/PROmetrics/`, `src/PROfitter.cxx`, `src/PROfc.cxx`, `src/PROAdaptiveFC*.cxx`,
> `src/PROplot.cxx`. If they disagree with this file, the code wins.

## Contents
1. The χ² and the four metrics
2. Covariance mode: variable, fixed, ln det
3. Shape-only fits
4. Degrees of freedom
5. Priors on nuisances and physics
6. The fitter: pipeline, presets, gradients, seeds
7. Fake data and toys
8. Confidence regions: Wilks, raster, Feldman-Cousins
9. Post-fit bands, constrained best fit, MCMC
10. Pull distributions

---

## 1. The χ² and the four metrics

Covariance metrics: χ² = rᵀM⁻¹r + Pull(θ), r = data − prediction (collapsed to
channels), M = stat + Tᵀ·diag(p)·F·diag(p)·T, F = the summed fractional covariance
(covariance-type systs + MC-stat), p = the *current* prediction. Pull = Σ((θ−c)/σ)²
over Gaussian-prior splines, or (θ−c)ᵀΣ⁻¹(θ−c) when correlated; uniform-prior splines
contribute zero. Only bins that are active (fit-region mask) **and** have positive
variance enter.

| `-c` | Stat variance | Zero-data bins | Notes |
|---|---|---|---|
| `neyman` (class PROchi; the default before 2026-12-08) | data d | **drop out** (Gaussian marginalisation) | fast; biased low-count; only metric supporting statistical overlap |
| `pearson` | prediction μ | kept | |
| `CNP` (default) | 3/(1/d + 2/μ), μ/2 at d=0 (Ji et al.) | kept | smallest low-count bias of the three χ² forms. Since 2026-11-23 μ is the full current prediction (older CNP results are not comparable) |
| `poisson` | Baker–Cousins likelihood ratio, computed in double | kept | **no covariance term: refuses any covariance syst incl. MC-stat** |

All four have the analytic gradient (binned mode). Legacy spellings `PROchi`, `PROCNP`,
`Poisson` alias to `neyman`, `CNP`, `poisson`.

Consequences:
- "Excluding" bins by zeroing data only works for neyman; the metric-independent tool
  is the active-bins mask (what PROjector uses).
- Low-count Asimov bins with 0 < n ≪ 1 get small CNP variances (σ² ≤ 3n) — CNP is not
  a Poisson likelihood there.
- On Asimov data, neyman/pearson/CNP coincide at the best fit (d = μ); metric
  differences only appear on fluctuated data.

## 2. Covariance mode: variable, fixed, ln det

For Gaussian data −2 ln L = rᵀM⁻¹r + ln det M. The covariance metrics drop ln det M.

- **`--variable-cov` (default)**: M rebuilt from the prediction at every point. Then
  ln det M depends on θ and dropping it biases fits toward **larger predictions**
  (E[∂χ²/∂θ] = −∂ ln det M/∂θ; the known "dynamic covariance scaling" bias). Size ≈
  tr(M⁻¹Σ)·σ_c²: big when many syst-dominated bins and a normalisation live in the
  *covariance* (e.g. flux multisims as covariances, ND-like statistics); small when the
  big systematics are splines. Effects: disappearance limits too strong, appearance
  fits pushed toward signal, toy medians/Brazil bands/pulls shifted; Asimov essentially
  unaffected; FC keeps coverage but loses power. Neyman removes only the stat half;
  pearson is fully exposed. Likely the cause of the +0.56σ mean offset of
  ND-normalisation spline pulls seen on null toys.
- **`--fixed-cov` (alias `--frozen-cov`)**: the whole M (stat by the metric's own
  convention + syst) evaluated once at the reference and kept. Unbiased to first order,
  exact on Asimov, robust to a mis-sized covariance, faster (one Cholesky), analytic
  gradient for every metric. M is only right near the reference:
  - reference default = model defaults (no oscillation for SBL) with splines at prior
    centres; set with `--cov-reference name value …` (physical units, splines σ) and/or
    `--cov-reference-file TAG_OUT_global_fit.txt` (fit-space values; pairs override);
  - **disappearance**: no-oscillation reference is conservative; best is splines at the
    fitted values with physics reset to null:
    `--cov-reference-file T_O_global_fit.txt --cov-reference sinsq2thmm 1e-10`;
  - **appearance: never at no-oscillation** (the signal has zero prediction there and
    so no systematic; a toy rejected the truth 47% of the time at nominal 10%). Near a
    real excess, fix at the global best fit. "Fixed at each tested point" is the right
    construction for an appearance exclusion and is not implemented;
  - if the data pull knobs up, a centres-reference M is too small → anti-conservative;
  - `fc --fixed-cov` keeps the run-wide reference for every toy (a valid fixed
    statistic, by design); `--cov-reference` at the tested point is available.
- **`--lndet`**: adds ln det M − ln det M(ref) (reported in the log and first line of
  `_global_fit.txt`). Wrong whenever the covariance is mis-sized and breaks Asimov
  (χ²_min < 0, spurious minima from every spline moving slightly). Studies only.
  With `--fixed-cov` it is a constant (warned). Lin gradient modes are promoted to full
  FD under it.
- Toy *generation* and post-fit band conditioning stay physical/dynamic in all modes.
  `poisson` refuses `--fixed-cov`/`--lndet`. The log line `Covariance M: <mode>
  (flag|default), ln det M …` records the choice; quote it with results. `fc_meta`
  records it and `fc --reuse` refuses a mismatch; fc-adaptive artifacts do not.

## 3. Shape-only fits (`--shapeonly`)

Per collapsed (mode, detector, channel) block, at every evaluation: (1) the
**prediction** is rescaled onto the data's integral (data untouched; χ² exactly
invariant under P → kP; handles splines and physics), (2) the covariance is projected
onto shape about the current prediction (MiniBooNE M_shape). Systematics stay physical;
`fc`/brazil/`fc-adaptive` inherit the flag. One dof lost per channel. Because blocks are
per detector, **the ND/FD rate ratio carries no information** — usually most of the
νμ-disappearance power; decide if that is intended. Implies `--area-norm` for plots
(bands become shape bands; ratio pages area-normalise each block). `spline_cross_quad`
groups are not supported. `--area-norm` alone keeps an absolute fit (plots tagged
"absolute χ²"). Old (pre-2026-09-24) shape-only results used a different, biased
convention — regenerate.

## 4. Degrees of freedom

`ndf = bins entering χ² − free physics − free uniform-prior splines − (channels under
--shapeonly)`; Gaussian-prior splines and physics priors net zero; covariance systs
count zero; neyman drops zero-data bins. Log line: `ndf = 100 bins - 2 phys - 0 uniform
- 0 shape = 98`. Only the global post-fit label is χ²/ndf; per-channel labels are
χ²/nbins at a fixed point.

## 5. Priors

- Spline priors: Gaussian N(center, prior) by default; `prior_type="uniform"` (no pull,
  thrown flat over `restrict`); `<correlation>` pairs or a PROjector constraint make
  them correlated (one prior covariance used by every metric's pull and every throw).
- Throws of the prior (FC, fc-adaptive, brazil, `--pseudo-experiment`, pre-fit band)
  use one sampler: pinned (`--fix`) splines keep their value (`--pseudo-experiment`
  runs before `--fix` and holds only `--inject-systs` splines); correlated blocks are
  drawn jointly from the conditional, with exact rejection against the boxes; a block
  with < 1e-3 acceptance is fatal. Validation: `scale-test --tests priorthrow`.
- Physics priors: `<model><prior>` (models.md §6).

## 6. The fitter

Every fit: Latin-hypercube start points → (particle swarm) → L-BFGS-B local descents
from the best points and every seed; the best result wins. Each seed's own χ² is kept
as a candidate, so L-BFGS-B "line search step became smaller than minimum" throws are
benign (30–45% of scan refinements throw).

- **Presets** `-p GLOBAL SCAN` (one value sets both):
  `grad-fast/grad-good/grad-deep/grad-overkill` (defaults `grad-good` global,
  `grad-fast` scan): physics-only LHS, PSO effectively off, ~8/16/50/100 L-BFGS-B
  multistarts, deeper two warm-start nuisances. Classic `fast/good/overkill/sensitivity`
  LHS→PSO→L-BFGS-B are used automatically when the analytic gradient is unavailable
  (`--event-by-event`, `LBL_3nu-*`, `SBL_3+1+decay_vis1/vis2`). An explicit `-p` is
  always honoured.
- **Gradient** `--grad-mode`: `analytic` (default, exact incl. the dM/dθ term, ~1
  evaluation) for binned neyman/pearson/CNP/poisson — exact only for models with
  closed-form probability derivatives; `LBL_3nu-*` and the visible-decay models
  differentiate their probabilities by finite differences (h = 1e-3, badly scaled for
  LBL Δm², see models.md §4); `--event-by-event` falls back to
  `central-lin` (pearson/CNP to `one-sided-full`). The lin (Gauss-Newton) modes drop a
  term that is *not* zero on fluctuated data — they can stop above the minimum.
  `central-full` is the FD gold standard for cross-checks. Pre-v3.0 numbers:
  `-p good fast --grad-mode central-lin`.
- **Harmonic seeds**: after the global fit, a frequency scan in log Δm² (physics
  parameter 0) finds degenerate minima; they seed every later profile/surface/FC fit.
  It reads ranges from the model bounds and replaces the free fit when lower.
- **Background-only seed**: every global/profile fit also tries physics at the model
  defaults (`use_bkg_seed 0` disables).
- **Preconditioning** (`precondition`, auto = on for LBL): descents run in units where
  every parameter has Gauss-Newton curvature ≈ 1 (needed for raw-unit LBL Δm²).
- Post-fit covariance: trust the MCMC outputs, not the L-BFGS Hessian.
- Profile scans can find a lower minimum than the global fit; a large difference
  ("Adopting it as the global best fit") means the global preset was too weak.

## 7. Fake data and toys

- Asimov (default): data = prediction at the injected truth (or CV).
- `--poisson-throw`: Poisson fluctuation only.
- `--pseudo-experiment`: spline priors thrown, covariance shift drawn at the toy's own
  prediction (T·(p_toy ∘ R·α), R = √F), Poisson. This is exactly what FC/AFC/brazil toys
  do. Physics priors re-observe their centres.
- Throw realisations depend on the eigen-decomposition of F, so any change to the
  inputs re-randomises toys (compare toy-based results statistically, not bitwise).

## 8. Confidence regions

Wilks critical values Δχ²:

| dof | 68.27% | 90% | 95% | 99% | 3σ |
|---|---|---|---|---|---|
| 1 | 1.00 | 2.71 | 3.84 | 6.63 | 9.00 |
| 2 | 2.30 | 4.61 | 5.99 | 9.21 | 11.83 |
| 3 | 3.53 | 6.25 | 7.81 | 11.34 | 14.16 |

- 1D profile: 1 dof (not the projection of a 2D contour).
- 2D **global scan** (`surface`): Δχ² from the global minimum, 2 dof. A **raster scan**
  (per Δm² row, Δχ² from that row's minimum, 1 dof) is not built in;
  `scripts/surface_contours.py --raster` derives it from a dense surface. Label raster
  results as raster.
- Wilks fails at the physical boundary (zero mixing) and where Δm² becomes undefined —
  use **Feldman-Cousins** for headline contours:
  - `fc`: at one tested point, toys → Δχ² = χ²(tested) − χ²(free) distribution;
    `--pval` gives the data's p-value. Toys needed ≈ 100/(1−CL) for ~100 beyond the
    critical value (1000 at 90%, 2000 at 95%, ~37,000 at 3σ); accurate: ≥ 300–500/(1−CL).
  - `fc --gof`: is the data compatible with a point chosen *beforehand* (physics pinned
    for data and toys)? At the data's own best fit the p-value is too high by ~nphys dof.
  - 3-parameter models: `--profile-params z` = NOvA profile construction (z profiled in
    the statistic, toys at ẑ(μ) from the data; `--profile-truth inject` for fixed z).
    Without it the 3D point is tested (3 dof). `fc-adaptive` refuses to run until every
    non-axis physics parameter is in `--profile-params` or `--fix`'d.
  - `fc-adaptive`: concentrates toys near the contour (mesh + PE bank), gives the
    FC-corrected Asimov contour and an FC Brazil band (workflows.md).
- Several Wilks levels in one `surface --surface-amr` pass:
  `--amr-levels-chi2 2.30 4.61 5.99 11.83`.

## 9. Post-fit bands, constrained best fit, MCMC

- **Pre-fit band**: throws of the priors (+ covariance), `plot --band-throws`; picture of
  the priors only.
- **Post-fit band** (global/profile): MCMC over free splines with physics fixed at the
  best fit, plus for each sample the exact Gaussian conditional of the covariance-mode
  pulls given the data, with C = the fit metric's own stat variance. Narrower than the
  pre-fit band; its centre (the red **"Constrained Best-Fit"**) is BF + Σ(C+Σ)⁻¹(d−cv),
  exactly 0 shift for Asimov. Agreement of data with the post-fit band is partly by
  construction — goodness of fit comes from the χ², not the plot.
- MCMC chains: `MCMC-Chains` (default one per `-n` thread), burn-in 5000 seeded,
  20,000 kept samples total; check `_postfit_band_mcmc_autocorrelation.pdf` and the
  logged τ/ESS per spline (a few hundred ESS is enough for a band; raise
  `--fit-options MCMC-Iterations` otherwise). `--mcmc-correlations` adds the
  physics-free chain for the full correlation matrix.
- `--legacy-postfit-error`: pre-v3.0 recipe (prior covariance throws, no shift, green) —
  not statistically correct.

## 10. Pull distributions (`_postfit_pull_distributions.pdf`)

Plotted pull z = (θ̂ − θ₀)/√(σ²_prior − σ²_post) (Demortier–Lyons), which is N(0,1) when
the model is right (the raw (θ̂−θ₀)/σ_prior is narrower). Pages: (1) Gaussian splines with
range ⊇ ±3σ, (2) covariance eigenmodes, (3) splines bounded inside 3σ (at-bound =
censored), (4) uniform-prior splines; weakly constrained ones (< 5% variance reduction)
are omitted. Compare with the side panel's "if the model is right" mean/width (correlated
pulls give a *narrower* histogram and a scattered mean) and quote the whitened χ²
p-value. An Asimov fit has all pulls 0 — use `--pseudo-experiment` toys, and pool many
via the `postfit_pulls` TTree (`TChain ch("postfit_pulls"); ch.Draw("pull",
"used && category==1")`). `--pseudo-experiment` with `--exclude-systs` keeps excluded
systs in the toy data, so pulls widen by design.
