# Workflow recipes

> Written for v3.0.6-dev. **When in doubt, check the code** (where to look: SKILL.md,
> "When in doubt, check the code"); if it disagrees with this file, the code wins.

All examples use `cfg.xml`, tag `T`, and assume the binary is `PROfit` on PATH (else
`build/bin/PROfit`). Add `-n <threads>` to anything that fits; add `--log X.log -w 3`
always. Axes shown are for the νe-appearance model; adapt names to your model.
`scripts/…` paths are this skill's helper scripts (`.claude/skills/using-profit/scripts/`),
not repo paths.

```bash
AXES="--xvar sinsq2thme --yvar dmsq --xlo 1e-4 --xhi 1 --ylo 1e-2 --yhi 1e2"
```

## Contents
0. Building PROfit
1. First look: process and plot
2. Global fits
3. Profiles
4. Surfaces (dense, AMR, comparisons, PROcurve, Wilks Brazil band)
5. Feldman-Cousins at points (`fc`)
6. Adaptive FC (`fc-adaptive`), merging, grid production; 6.2 frequentist CLs (`freq-cls`)
7. PROjector two-stage fits
8. Grid submission (`proletariat`)
9. Special cases: 3+1 profile FC, LBL, template fits, statistical overlap, exposure projections, systematic budgets
10. Pseudo-experiment ensembles

---

## 0. Building

```bash
git clone https://github.com/markrosslonergan/Elephant_Vanishes.git && cd Elephant_Vanishes
# needs ROOT, Boost, HDF5, CMake; rootcling must be on PATH at configure time
cmake -S . -B build && cmake --build build --target PROfit -j4    # → build/bin/PROfit
```
- FNAL AL9 gpvms: `source /cvmfs/larsoft.opensciencegrid.org/spack-packages/setup-env.sh`
  then `spack load gcc@12.2.0 cmake@3.27.7 boost/iylabz2 hdf5@1.14.3 root@6.28.12`.
- A fresh build dir failing with "Cannot find source file …/PROfit_dict.cxx" means
  `rootcling` was not on PATH at configure time (`export PATH=<root>/bin:$PATH`; pass
  `-DROOT_DIR=<root>/cmake` if needed).
- The link step is memory-hungry: lower `-j` on small machines. The binary is ~560 MB,
  almost all of it debug info (`-gdwarf-4` in CMakeLists.txt).
- If you copy the binary elsewhere, copy `PROfit_dict_rdict.pcm` next to it, or every
  run logs a harmless `TCling::LoadPCM` error.

## 1. First look

```bash
PROfit -x cfg.xml -t T --log process.log process            # caches; minutes, once
PROfit -x cfg.xml -t T -o cv  --seed 1 --legend-counts plot  # stacks + pre-fit band
PROfit -x cfg.xml -t T -o spl --seed 1 plot --with-splines   # per-bin splines (debug inputs)
PROfit -x cfg.xml -t T -o cov --seed 1 plot --with-covar     # covariance/correlation PDFs (slow)
PROfit -x cfg.xml -t T -o inj --seed 1 -i dmsq 1 sinsq2thme 0.01 plot   # + _PROplot_Osc.pdf
PROfit -x cfg.xml -t T -o sh  --seed 1 -i dmsq 1 sinsq2thme 0.01 --inject-systs Flux1 1 plot
PROfit -x cfg.xml -t T -o bs  --seed 1 plot --bkg-subtract background   # publication bkg-subtraction
```
Compare runs by eye with fixed axes: `--plot-bounds ymax 1800 ratmin 0.5 ratmax 1.5`.
`--scale-by-width`, `--area-norm`, `--plot-ratios` change presentation only.

## 2. Global fits

```bash
PROfit -x cfg.xml -t T -o g1 --seed 405 -n 8 --log g1.log global                  # Asimov null
PROfit -x cfg.xml -t T -o g2 --seed 405 -n 8 -i dmsq 1 sinsq2thme 0.01 global      # recover a signal
PROfit -x cfg.xml -t T -o g3 --seed 405 -n 8 --pseudo-experiment global            # one toy
PROfit -x cfg.xml -t T -o g4 --seed 405 -n 8 -c CNP global                         # metric choice
PROfit -x cfg.xml -t T -o g5 --seed 405 -n 8 --syst-only global                    # nuisances only
```
Fixed covariance, disappearance (splines at their fitted values, physics at null):
```bash
PROfit -x cfg.xml -t T -o dyn --seed 405 global
PROfit -x cfg.xml -t T -o fix --seed 405 --fixed-cov \
    --cov-reference-file T_dyn_global_fit.txt --cov-reference sinsq2thmm 1e-10 global
```
Fixed covariance, appearance near an excess: reference = the global best fit
(`--cov-reference-file T_dyn_global_fit.txt` alone).
Read: first line of `T_g1_global_fit.txt`; `scripts/summarize_log.py g1.log`.
Asimov at no oscillation must give χ² ≈ 0 and all pulls 0 — a quick sanity check.

## 3. Profiles

```bash
PROfit -x cfg.xml -t T -o p1 --seed 405 -n 8 -i dmsq 1 sinsq2thme 0.01 profile          # 18-pt grid
PROfit -x cfg.xml -t T -o p2 --seed 405 -n 8 -i dmsq 1 sinsq2thme 0.01 profile --probe  # adaptive
PROfit -x cfg.xml -t T -o p3 --seed 405 -n 8 --syst-only profile --probe                # constraints only
```
Cost ≈ (physics + splines) × ~18 fits. In `T_p1_PROfile.pdf` each nuisance's black
profile vs dashed red prior: narrower ⇒ constrained by data; on top ⇒ insensitive (an
injected shift won't be recovered — physics, not a bug); shifted minimum ⇒ pulled. A
lone kink is a scan fit in a local minimum (a stronger scan preset smooths it).
`--probe-chunks 4` (with `--probe` only; capped at `-n`) parallelises the physics scans.

## 4. Surfaces

```bash
PROfit -x cfg.xml -t T -o s1 --seed 405 -n 8 surface -g 30 $AXES                         # dense 900 fits
PROfit -x cfg.xml -t T -o s2 --seed 405 -n 8 surface $AXES --surface-amr \
    --amr-initial 10 --amr-levels 3 --amr-levels-chi2 2.30 4.61 5.99                     # ~6–8× cheaper
PROfit -x cfg.xml -t T -o sstat   --seed 405 -n 8 --statonly surface -g 30 $AXES           # comparisons
PROfit -x cfg.xml -t T -o snoflux --seed 405 -n 8 --exclude-systs flux surface -g 30 $AXES # by tag
PROfit -x cfg.xml -t T -o c1 --seed 405 -n 8 surface $AXES -g 20 --curve-mode -1 -3 1 -1  # pulls along a path: y0 x0 y1 x1 in log10
```
- AMR effective resolution along contours = initial × 2^levels; features narrower than
  one initial cell can be missed (raise `--amr-initial` for narrow structures). Speed
  levers: fewer levels, more threads, larger `--amr-delta` only if needed.
- Δχ² is measured from the global fit `surface` runs first (AMR too, since 2026-12-03;
  older AMR surfaces on fluctuated data could be too loose).
- Contours/raster from the text output: `scripts/surface_contours.py T_s1_surface.txt
  --levels 2.30 5.99 --raster --png s1.png`. PROfit's own PDF is a quick look; make
  publication plots externally from the `.txt`.
- `--brazil-band [--n-brazil-throws N] [--stat-throws]` runs Wilks throws for an external
  sensitivity band; every throw is a dense `-g` surface, also under `--surface-amr`. Nothing
  is drawn: `T_<out>_surf.root` gets the per-cell Δχ² quantiles as TH2Ds `surf02 surf16
  surf50 surf84 surf98` plus each throw as `brazil_throw_surf_<i>`. To split across jobs,
  run one throw per job with its own `--seed` and `-o`, then merge under a new `-o` with the
  same `-g` and axes (`--from-many` reads only `brazil_throw_surf_0` from each file):
  ```bash
  PROfit -x cfg.xml -t T -o bt$i --seed $i surface $AXES -g 30 --brazil-band --single-throw --only-throw
  PROfit -x cfg.xml -t T -o bb surface $AXES -g 30 --brazil-band --only-throw --from-many T_bt*_surf.root
  ```

## 5. Feldman-Cousins at points

```bash
PROfit -x cfg.xml -t T -o fc1 --seed 405 -n 8 -i dmsq 1 sinsq2thme 0.01 fc -u 1000
scripts/fc_quantiles.py T_fc1_FC.csv                       # critical values ± error vs Wilks
PROfit -x cfg.xml -t T -o fc1 --seed 405 -i dmsq 1 sinsq2thme 0.01 fc --pval --reuse   # data p-value, no new toys
PROfit -x cfg.xml -t T -o gof --seed 405 -n 8 fc -u 1000 --gof     # GOF of no-oscillation
```
- Tested point = `-i` (or `--fc-point …`); `--reuse` must match `fc_meta` (point, fixed/
  profiled params, metric, model, config hash, covariance mode, priors) or it refuses.
- Pooling jobs: run N jobs with **distinct `--seed`** and different `-o`, then
  `hadd` the FC.root files or concatenate CSVs. Never mix `--gof`-only files into a
  `--pval` pool.

## 6. Adaptive FC

Small local run (all five stages; bump the numbers for real studies, see §6.1):
```bash
AFC="fc-adaptive $AXES --throws 25 --prepass-amr-initial 8 8 --prepass-amr-levels 2"
PROfit -x cfg.xml -t T -o afc --seed 405 -n 8 $AFC --mode build-mesh                 # Wilks prepass → meta-mesh
PROfit -x cfg.xml -t T -o afc --seed 406 -n 8 $AFC --mode init-bank --n-pe-min 25 --n-pe-max 400
PROfit -x cfg.xml -t T -o afc --seed 405 -n 8 $AFC --mode print-bank                 # occupancy PDFs
PROfit -x cfg.xml -t T -o afc --seed 405 -n 8 $AFC --mode asimov --n-pe-min 25       # FC contour of the loaded data
PROfit -x cfg.xml -t T -o afc --seed 407 -n 8 $AFC --mode brazil --n-pe-min 25 --n-brazil-throws 50
```
- **Same `-o`, axes and mesh options on every stage** (artifacts `T_afc_{mesh,bank,brazil}.bin`
  are found by `-o`). Re-running `init-bank` adds PEs (capped by `--n-pe-max`, default
  5000); `--update-layer`/`--update-only-layer` target levels. Re-running `brazil` appends
  throws to the archive.
- **Always pass `--mode`.** Without it the mode is `init-bank`. An unknown mode is refused
  (builds before 2026-12-07 warned and ran `build-mesh`, overwriting `T_afc_mesh.bin`).
- **`--n-pe-min` [default 50] matters at every classifying stage** (`asimov`, `brazil`,
  `merge-brazil`): a cell needs max(10, n-pe-min) PEs to be decidable. Pass the value the
  bank was built with, or cells holding fewer PEs than that (level 0 first) are undecidable.
- **`--cl` takes fractions** (default `0.683 0.90 0.954`); values above 1 are clamped to 1
  (`--cl 90` means CL = 100%). `--prepass-contour-levels` (default `2.30 5.99`, Wilks
  2 dof) decides where build-mesh refines: include the Wilks value of your target CL and its
  neighbours, e.g. `2.30 4.61 5.99` for a 90% result, since the FC contour can sit off the
  Wilks one.
- **What `asimov` classifies**: whatever data the run loaded — real data from `<data>`/`-d`,
  or with `--use-fake-data` the null Asimov (plus `-i` for a signal Asimov). Observed and
  expected contours from one bank need two runs; give the second its own `-o` by
  symlinking the artifacts: `ln -s T_afc_bank.bin T_afcexp_bank.bin; ln -s T_afc_mesh.bin
  T_afcexp_mesh.bin`, then `-o afcexp --use-fake-data … --mode asimov`.
- **What `brazil` throws**: pseudo-experiments generated at the `-i` truth (no
  oscillation by default), each classified against the bank → the expected (sensitivity)
  band.
- Every non-axis physics parameter must be `--fix`ed or `--profile-params`'d (3+1).
- Merging (grid jobs, mesh updates, combining studies):
  ```bash
  PROfit -x cfg.xml -t T -o m $AFC --mode merge-mesh --merge-input T_a_mesh.bin T_b_mesh.bin
  PROfit -x cfg.xml -t T -o m $AFC --mode merge-bank --merge-input 'T_fc_*_bank.bin'
  PROfit -x cfg.xml -t T -o m --seed 406 $AFC --mode init-bank --n-pe-min 400 --n-pe-max 400   # top up
  PROfit -x cfg.xml -t T -o m $AFC --mode merge-brazil --n-pe-min 50 --merge-input T_x_brazil.bin T_y_brazil.bin
  ```
  `merge-brazil` replaces `T_m_brazil.bin` with the union of its inputs (list the
  existing archive as an input to keep its throws) and re-classifies with no fits.
  PEs carry over only for cells with an identical footprint; inputs must share axis
  bounds and finest resolution; bitwise-identical PEs (same seed) are deduped — so
  distinct seeds per job. Merges cannot check that inputs used the same XML, metric,
  preset, grad-mode or fit variable, and plain (non-profile) banks are not checked against
  the config hash, metric, shape-only or covariance mode at all — keep that discipline
  yourself (one options string reused verbatim, see §6.1).
- Sharpen band edges: `--mode brazil-cleanup` (no fits) → `T_afc_cleanup_mesh.bin` →
  merge-mesh with the original → merge-bank → top-up init-bank → brazil again.
- Inspect any mesh: `--mode print-mesh [--merge-input file.bin]`.
- Determinism: `-n 1` + fixed seed is bitwise reproducible.

### 6.1 Publication recipe: FC contour + Brazil band with grid-produced banks

Example: 90% CL νμ-disappearance exclusion, tag `ICA`. Rules of thumb, not laws:
PEs per contour cell ≈ 100/(1−CL) to start (1000 at 90%), 300–500/(1−CL) for the final
result; brazil throws ≈ 1000 for a publication band (~25 beyond each ±2σ edge).

```bash
# 0. One options string for EVERY stage and EVERY grid job (nothing checks consistency)
X="-x ica.xml -t ICA --required-version vX.Y.Z"   # the version you validated; every stage and grid job checks it
STAT="-c CNP --fixed-cov --cov-reference-file ICA_dyn_global_fit.txt --cov-reference sinsq2thmm 1e-10"
AXES="--xvar sinsq2thmm --yvar dmsq --xlo 1e-3 --xhi 1 --ylo 1e-2 --yhi 1e2"
AFC="fc-adaptive $AXES --cl 0.9 --prepass-contour-levels 2.30 4.61 5.99 --prepass-amr-initial 14 14 --prepass-amr-levels 3"

# 1. Validate the config (SKILL.md checklist), then the covariance reference fit
PROfit $X -o dyn -c CNP --seed 405 -n 8 --log dyn.log -w 3 global
# 2. Wilks look + FC spot checks at 3-5 points along the expected contour
PROfit $X -o wilks $STAT --seed 405 -n 8 surface $AXES --surface-amr --amr-initial 14 --amr-levels 4 --amr-levels-chi2 4.61
PROfit $X -o fcA $STAT --seed 11 -n 8 -i dmsq 2 sinsq2thmm 0.05 fc -u 1000 && scripts/fc_quantiles.py ICA_fcA_FC.csv
# 3. Mesh, locally
PROfit $X -o afc90 $STAT --seed 405 -n 16 --log mesh.log -w 3 $AFC --throws 300 --mode build-mesh
# 4. Ship it: auto-bundles ica.xml, ICA_prop.bin, ICA_syst.bin, ICA_afc90_mesh.bin; add the reference file
PROfit $X -o afc90 proletariat -N 200 --script worker_bank.sh --input ICA_dyn_global_fit.txt \
    --group icarus --lifetime 2d --dry-run            # read the printed tarball list, then drop --dry-run
# 5. Fetch outputs, merge, inspect, top up if needed
PROfit $X -o afc90m $STAT $AFC --mode merge-mesh --merge-input 'ICA_fc_*_mesh.bin'
PROfit $X -o afc90m $STAT $AFC --mode merge-bank --merge-input 'ICA_fc_*_bank.bin'
PROfit $X -o afc90m $STAT $AFC --mode print-bank     # PEs in contour cells? otherwise top up (new seeds)
# 6. Contours: observed (real data loaded) and expected (null Asimov) from the same bank
PROfit $X -o afc90m $STAT --seed 1 -n 8 $AFC --mode asimov --n-pe-min $NPE
ln -s ICA_afc90m_bank.bin ICA_afc90exp_bank.bin; ln -s ICA_afc90m_mesh.bin ICA_afc90exp_mesh.bin
PROfit $X -o afc90exp $STAT --use-fake-data --seed 1 -n 8 $AFC --mode asimov --n-pe-min $NPE
# 7. Brazil band (local is usually fine; or ship the merged bank to workers running --mode brazil
#    and combine their archives with merge-brazil)
PROfit $X -o afc90m $STAT --seed 2 -n 16 $AFC --mode brazil --n-pe-min $NPE --n-brazil-throws 1000
```

Worker script (`worker_bank.sh`): start from the repo's `grid/runFC_v2.4_v4_AL9.sh`
(environment setup for AL9/Spack and SL7/UPS, `ldd`/`--help` sanity checks, `ifdh cp`
back to `/pnfs`) and **edit it** — it hard-codes the XML name, the tag `GRID`, `--cl 90`,
`NTHROWS=1` (its `--n-pe-min`), `--n-pe-max 6000` and an SBND `/pnfs` `OUTDIR`, and passes
no axis options (so the defaults `sinsq2thmm`/`dmsq` apply). Its contract:
- copy `$INPUT_TAR_DIR_LOCAL/grid_dir/*` into `$_CONDOR_SCRATCH_DIR` and run there;
- `SEED=$(( (CLUSTER % 1000000) * 1000 + PROCESS ))`, `OTAG=fc_${CLUSTER}_$((PROCESS+1))`,
  `-n 1` — `$PROCESS` restarts at 0 every submission, so seeds and names must include
  `$CLUSTER`;
- rename the shipped mesh to `<TAG>_${OTAG}_mesh.bin` (the script does this) so that
  `init-bank` under `-o $OTAG` finds it; `-t` must be the tag of the shipped caches
  (`ICA`), otherwise the job tries to re-process from ROOT files it doesn't have;
- run `./PROfit $X -o $OTAG -s $SEED -n 1 $STAT $AFC --mode init-bank
  --n-pe-min K --n-pe-max BIG`, with exactly the local `$X`/`$STAT`/`$AFC`;
- copy back `ICA_${OTAG}_*` (mesh + bank + log).

Per-job `--n-pe-min K`: PEs added are K at level 0, doubling per level, summed over jobs,
so K ≈ target_PEs / (2^levels × N_jobs) for the deepest (contour) cells. Set
`--n-pe-max` at or above the target. `$NPE` in steps 6–7 = the per-cell minimum you
want for a decision (≥ 50 default; e.g. the level-0 total).

Report with the result: version (log header / plot watermark), metric, covariance mode
and reference, presets, CL, PEs per cell, number of brazil throws, and the commands.

### 6.2 Frequentist CLs exclusion (`freq-cls`, MicroBooNE method)

```bash
O="-x cfg.xml -t T -n 8 --log cls.log -w 3"
CLS="freq-cls --xvar sinsq2thme --yvar dmsq --xlo 1e-4 --xhi 1 --ylo 1e-2 --yhi 1e2 --throws 25 --prepass-amr-initial 8 8 --prepass-amr-levels 2"
PROfit $O -o cls --seed 1 $CLS --mode build-mesh
PROfit $O -o cls --seed 2 $CLS --mode init-bank --n-pe-min 100 --n-pe-max 2000
PROfit $O -o cls --seed 3 $CLS --mode null-throws --n-null-throws 500 --n-pe-min 100   # expected band
PROfit $O -o cls --seed 4 -d data.xml $CLS --mode observed --n-pe-min 100              # observed CLs
```

- Everything before `observed` is data-independent (pre-unblinding). Pass the bank's
  `--n-pe-min` to the classifying modes (decidability floor, as fc-adaptive).
- 3+ physics parameters: `--fix` the non-axis ones, or `--profile-params z` for MicroBooNE's
  construction (z fitted to the data per cell, then held). Profiled banks are data-dependent:
  build them with the analysed data loaded (`-d data.xml`) and keep the same data options and
  `--profile-params` on every stage; the expected band then also uses the data's ẑ.
- Read `observed`'s log: cells within 2σ (toy statistics) of CLs = 1 − CL need more bank
  toys (`init-bank` again / `--update-only-layer`); "beyond every null throw" needs more
  null throws.
- Grid: as §6.1 with `merge-bank` for the bank and `merge-null` for null throws (ship the
  merged `_cls_bank.bin`; it is auto-bundled). Distinct seeds per job.
- Do not swap in Gaussian CLs (mean ±Δχ²_Asimov, σ = 2√|Δχ²_Asimov|) with the default
  prediction-scaled covariance: the toys sit off the Asimov value (see the `mean_alt`/
  `mean_null` columns of `TAG_OUT_cls_observed.txt`), which made MicroBooNE drop it.

## 7. PROjector

```bash
PROfit -x cfg.xml -t T -o pj --seed 405 -n 8 --projector-prefit "_ND_" global   # → T_pj_PROjector_constraint.bin
PROfit -x cfg.xml -t T -o pjg --seed 405 -n 8 --projector T_pj_PROjector_constraint.bin global
PROfit -x cfg.xml -t T -o pjs --seed 405 -n 8 --projector T_pj_PROjector_constraint.bin surface --surface-amr $AXES
```
- Stage 1 fits only the matched **whole channels**, promotes covariances to eigenmode
  splines (`--projector-knobs`, residual kept unless `--projector-drop-residual`), physics
  fixed (`--projector-float-physics` to float), saves (θ̂, Σ). Stage 2 masks those channels
  and uses (θ̂, Σ) as a correlated prior in any subcommand.
- Same XML, caches, systematic selection, metric, shape-only and covariance flags in both
  stages (checked). Approximations: Gaussian posterior, no oscillation in the pre-fit
  channels.
- Closure checks: projected Asimov global χ² = 0; systs the pre-fit channels can't see
  keep posterior width exactly 1.
- `-c poisson` needs `--projector-knobs -1 --projector-drop-residual` and no MC-stat;
  that pre-fit currently dies in the band step (known open bug). PROjector + XML
  `<correlation>` is fatal. Constraints from before 2026-12-03 with `_decomp_knob_`
  parameters are refused (re-run stage 1).

## 8. Grid submission (`proletariat`)

```bash
PROfit -x cfg.xml -t T -o afc proletariat -N 500 --script worker.sh \
    --input extra_file.txt --lifetime 2d --memory 4000 --disk 10000 --dry-run   # inspect, then drop --dry-run
```
- Run from the directory holding the XML and caches: it auto-bundles `T_prop.bin`,
  `T_syst.bin`, `T_data.bin`, overlap files and `T_<out>_mesh.bin`/`_bank.bin` for the
  given `-t/-o`; anything else (e.g. a `--cov-reference-file`) needs `--input`.
- `--group` defaults to `sbnd`; `--dry-run` works anywhere, submission needs a jobsub
  client (GPVM with a valid token).
- Match the container (AL9 default, `--sl7` legacy) to the script's setup (Spack vs UPS).
  The tarball is at least the binary (~560 MB) plus the caches.
- Worker-script contract and a full bank campaign: §6.1.

## 9. Special cases

**3+1 with three physics parameters, FC in a 2D plane (profile construction):**
```bash
PROfit -x cfg_3p1.xml -t T3 -o pfc --seed 405 -n 8 --use-fake-data \
    fc -u 1000 --profile-params xi --pval --fc-point sinsq2thmue 0.01 dmsq 1
for m in build-mesh init-bank asimov brazil; do
  PROfit -x cfg_3p1.xml -t T3 -o pafc --seed 405 -n 8 --use-fake-data \
    fc-adaptive --xvar sinsq2thmue --yvar dmsq --xlo 1e-4 --xhi 0.3 --profile-params xi --mode $m
done
```
Profile banks belong to **one dataset** (fingerprinted): `asimov` refuses other data; real
data needs its own bank. `--fix xi` instead gives an FC slice at fixed ξ.

**LBL** (E-only fixed baseline): `<model tag="LBL_3nu-matter_angles" baseline="1300"
density="2.848">` with `<parameter name="E" …>`. Fix what you don't fit (`--fix
dmsq_21 sinsqt12`), give `--cov-reference` a physical 3ν point, consider
`--ordering-octant-polish`, and don't use `-p fast` for ordering-sensitive results.

**Template signal strength**: `<model tag="template"><parameter name="mu"
subchannels="_oscnue$" min="0" max="50" default="0"/></model>`; then `-i mu 1 global`
(nominal-signal Asimov), `surface --xvar mu --linx …` or `profile`.

**Statistical overlap** (two analyses sharing events): add `overlap_matching_vars` to
data and MC MCFiles (xml.md §9); neyman only, so pass `-c neyman`. Expect Asimov exactness and FC calibrated;
fluctuated-data Δχ² is slightly noisier than either analysis alone.

**Exposure projections**: `--scale _ICARUS_ 2` (pattern + factor, repeatable).

**Systematic budgets**: overlay surfaces/profiles made with `--exclude-systs <tag>`,
`--syst-list <tag>` and the full set, plus a `--statonly` surface (only `surface` reads
that flag); the fractional-systematics PDFs from `plot` group by `tag`.

## 10. Pseudo-experiment ensembles

```bash
for s in $(seq 1 30); do
  PROfit -x cfg.xml -t T -o pe$s --seed $s -n 1 --pseudo-experiment --syst-only global
done
```
Pool `postfit_pulls` TTrees across `T_pe*_PROglobal.root`; compare the best-fit χ²
distribution with the ndf; for bias studies use medians over many toys (one toy cannot
show a bias).
