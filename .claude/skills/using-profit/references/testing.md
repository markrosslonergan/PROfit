# Testing and validating PROfit

> Written for v3.0.6-dev. **When in doubt, check the code** (where to look: SKILL.md,
> "When in doubt, check the code"); if it disagrees with this file, the code wins.

## Contents
1. The deterministic regression suite
2. Comparing two runs (and its blind spots)
3. A/B testing a code change
4. Built-in self-checks (`scale-test`)
5. Closure tests worth knowing
6. Validating an analysis config
7. Scratch-space hygiene

---

## 1. The regression suite

```bash
tests/run_short_tests.sh ref            # baseline build; outputs in tests/runs/ref/
# ...rebuild with the change...
tests/run_short_tests.sh mine
tests/compare_tags.sh ref mine          # → tests/runs/compare_ref_vs_mine.md
```

- ~220 short seeded tests covering every workflow (process, global × metrics, profile,
  surface ± AMR, plot variants, fc incl. profile FC and `--reuse`, the full fc-adaptive
  chain on one `-o`, PROjector, systematic selection, apply_to_subchannel, DetVar,
  regex patterns, LBL models, template, statistical overlap, priors, gradient checks,
  covariance modes, parse-time refusals). Roughly 20–25 min single-threaded. Exit code =
  number of failures; `tests/runs/<TAG>/summary.txt` has PASS/FAIL, `logs/` per test.
- Input: the **fake two-detector SBN MC** (`fake_sbn_v2.xml` + `fake_sbn_mc_{ND,FD}.root`,
  ~1 GB each). These are *not* in the git repo — ask on the #profit Slack channel. The
  default path is `working_dir/Neutrino2026/fake_sbn_v2.xml`; the script rewrites the
  XML's hard-coded MC paths to `PROFIT_TEST_MCDIR` (default: the XML's directory).
- Environment: `PROFIT_BIN` (default `build/bin/PROfit`), `PROFIT_TEST_MCDIR`,
  `PROFIT_TEST_OUTDIR`, `PROFIT_TEST_TIMEOUT` (1800 s/test), `ROOTEXE`.
- Everything runs with `-n 1 --seed 405 --preset fast` ⇒ identical code gives
  byte-identical `.bin`/`.txt` and semantically identical ROOT files. Never raise `-n`.
- Comparisons are only valid on the same machine with the same MC directory (the
  localised path enters the config hash).
- Many sections say "fails by design on binaries predating feature X" — a reference
  binary older than a feature fails those tests; that is expected.
- `tests/README.md` describes every test.
- Two standalone unit tests need neither ROOT nor the MC: `tests/test_CSRDoubleProduct.cxx`
  (build line in tests/README.md) and `tests/test_PROsmooth.cxx` (build line in its
  header). Compile and run them by hand; the suite does not.

## 2. Comparing runs

`compare_tags.sh A B` does `cmp` on `.bin/.txt/.xml`, semantic diffs of ROOT files via
`tests/dump_root.C`, PASS/FAIL comparison of summaries; PDFs are never compared. Known
blind spots and false positives:

- `dump_root.C` prints TGraph points without error bars: post-fit **band widths** are
  invisible to the compare — check `*posterrband` graphs' EYhigh/EYlow directly.
- `TTree::Draw` on split `map<string,float>` leaves returns garbage; the dumper skips them.
- Tag names are substituted with plain `sed`: short tags that are substrings of object
  names (`ref` ⊂ `prefit`, `refine_count`) and differently-sorting tags create spurious
  DIFFERs. Use collision-free tags of equal length (`tagA`/`tagB`) or verify with a
  tag-scrubbed `LC_ALL=C sort` multiset diff.
- The `postfit_corr_nuis` histogram can differ at ~1e-6 between runs of the *same*
  binary when the machine is loaded (even at `-n 1`). Check which object differs before
  blaming a change; `_global_fit.txt` stays identical. Don't run two suites or a build
  concurrently with a reference suite if you want clean compares.
- Toy-based tests (`--pseudo-experiment`, fc, fc-adaptive, brazil) are **not**
  float-comparable after *any* change to the inputs (spline values, covariances): the
  covariance throw root V√Λ re-randomises. Judge such changes on the deterministic tests
  (Asimov globals, profiles, surfaces, caches) and on toy *distributions*.
- Tests new in B show up as EXTRA (the compare iterates over A's files).

## 3. A/B testing a code change

- Reference binary: build the base commit in a separate `git worktree` (needs ROOT's
  `bin` on PATH at configure; offline builds can point
  `FETCHCONTENT_SOURCE_DIR_{EIGEN,LBFGSPP,TINYXML2}` at the main build's `_deps` with
  `FETCHCONTENT_FULLY_DISCONNECTED=ON`, and copy `_deps/sbnanaobj-src` and
  `_deps/highfive-src` into the new build dir first — those two are plain `git clone`s
  run at configure time, not FetchContent), or copy `build/bin/PROfit` **and**
  `PROfit_dict_rdict.pcm` aside before rebuilding; run the suite with `PROFIT_BIN=`.
- Bitwise identity is a tool, not the goal: a numerical change may move bits if its
  correctness is demonstrated (derivation plus an independent numerical check). Pure
  refactors and threading changes should stay bitwise identical at `-n 1`.
- Quick targeted A/B: symlink an existing `T_prop.bin`/`T_syst.bin` and its XML into a
  scratch dir (PROfit loads them by tag, no MC needed), run both binaries with
  `-n 1 --seed N --preset fast`, `cmp` the `.txt`/`.bin` outputs, dump ROOT objects.
- fc-adaptive determinism: `-n 1` is required (warm-start order depends on scheduling);
  `--preset fast` makes all five stages run in about a minute on a small config.

## 4. Built-in self-checks (`scale-test`)

```bash
PROfit -x cfg.xml -t T --seed 1 scale-test --tests gradcheck     # every gradient mode vs central-full FD
PROfit -x cfg.xml -t T --seed 1 scale-test --tests gradmodes -N 1000 --grad-presets grad-fast,grad-good
PROfit -x cfg.xml -t T --seed 1 scale-test --tests priorthrow    # prior sampler
PROfit -x cfg.xml -t T --seed 1 scale-test --tests cov2spline    # knobs + residual reproduce covariance
PROfit -x cfg.xml -t T scale-test                                 # timing: [SCALETEST] lines
```

- gradcheck: judge `mean_norm_rel` (per-point |g−g_ref|/|g_ref|): analytic ~0.005–0.015,
  lin modes ~0.15–0.2; `< 0.05` is the suite's bar. `mean_rel` blows up when a reference
  component is ~0 — not a gradient bug.
- FD-noise traps (the float central-FD *reference* is noise, not the analytic gradient
  wrong): huge χ² at random spline draws (poisson, `--fixed-cov`, templates scaling big
  subchannels) — pin the splines with `--fix` or narrow the box; physics priors with
  `abs="true"` have a kink the FD step straddles; LBL Δm² (fixed raw step).
- `gradmodes` with `--throw-systs`/`--throw-phys` compares presets on realistic toys
  (`[GRADBENCH]` lines).

## 5. Closure tests worth knowing

- Asimov global at no oscillation: χ² = 0, pulls 0, constrained best fit = best fit.
- Injected signal recovered by `global` on Asimov.
- Binned vs `--event-by-event` agree at no oscillation (~1e-4); at oscillated points
  they also need the kinematic binning to cover every event (the under/overflow cells
  are approximate).
- PROjector: projected Asimov global χ² = 0; systematics invisible to the pre-fit
  channels keep posterior width exactly 1.
- Fixing every parameter (`--fix` all physics and splines, values via `--inject-cv`/
  `--inject-systs-cv`) turns `global` into a single χ² evaluation — exact comparisons of
  two config forms.
- `--fixed-cov`/`--lndet`: pearson, stat-only, template scale pinned at 2 vs Asimov at 1,
  reference 1 ⇒ ln det term = N ln 2 and fixed χ² = 2 × variable.
- Representation independence: a covariance vs the same covariance as
  `covariance_to_spline` (knobs + residual) gives nearly the same χ² — deterministic, not
  noise: suite t88 has 71.10 vs 71.05.
- `_NC` model with nothing on rules 4–7 = its sibling, bitwise.
- `LBL_3+1-vacuum_angles` at zero sterile mixing with `bin_average="0"` =
  `LBL_3nu-vacuum_angles`.

## 6. Validating an analysis config

The 10-step checklist in SKILL.md, plus: `fc` coverage at 3–5 points for the chosen
metric/covariance mode; Wilks vs FC critical values over the plane before relying on
Wilks; stability of the global minimum against `grad-overkill`; band stability at
10000 throws for 95% bands.

## 7. Scratch-space hygiene

- PROfit binaries are hundreds of MB and caches tens of MB: keep A/B copies and run
  outputs on real disk (the repo's `tests/claude_runs/<session>/` is gitignored for
  this), not in a RAM-backed `/tmp`. Delete them when done.
- `tests/runs/` belongs to the suite; don't put other runs there.
- Give each sub-agent its own scratch subdirectory and say it may delete only that one.
