# The PROfit XML

> Written for v3.0.6-dev. **When in doubt, check the code**: parsing, accepted attributes
> and validation are in `src/PROconfig.cxx`; filling in `src/PROcreate.cxx`. If it
> disagrees with this file, the code wins.

One file describes the whole analysis. A full annotated starting point is
`assets/template_config.xml`; the tutorial config is `docs/tutorials/fake_sbn_v2.xml`
in the repo (fake two-detector SBN sample, *not* for physics).

## Contents
1. Top-level elements and naming
2. Mode, detector, channel, bins, subchannel
3. `<model>`
4. `<MCFile>`, `<friend>`, `<branch>` and event weights
5. Systematics: `<variation_list>`/`<systematics>`, every type, every attribute
6. `<correlation>`
7. DetVar (`<DetVarFiles>`) and HistVar (`<HistVarFiles>`)
8. Real data: `<data>`
9. Statistical overlap between analyses
10. POT and normalisation rules
11. Choosing binnings (fit variable, true L/E range and width)
12. What the cache hash covers
13. Parse-time refusals worth knowing

---

## 1. Top-level elements and naming

Allowed top-level elements: `mode`, `detector`, `channel`, `MCFile`, `model`,
`variation_list` (or its synonym `systematics`), `correlation`, `data`, `DetVarFiles`,
`HistVarFiles`, `varied_spectrum`, `plotpot`, `ShapeOnlyUncertainty` (parsed and
ignored with a warning). `<WeightMaps>` is **refused** (replaced by `weight_N`).

- Fullname = `mode_detector_channel_subchannel`. **No underscores inside any name**;
  choose names that are safe substrings (`numu` also matches `numubar`, `numu1p`).
- XML escaping: write `&amp;` and `&lt;` inside attributes and text (e.g. cuts
  `a &lt; 5 &amp;&amp; b`). Everything else, including regex metacharacters, passes through.
- Unknown attributes are fatal on almost every element (check the spelling). A leftover
  `use="true"` only warns; `use="false"` is fatal — delete the element instead.

## 2. Mode, detector, channel, bins, subchannel

```xml
<mode name="nu"/>
<detector name="ND" pot="1e+21"/>      <!-- target exposure for this detector -->
<detector name="FD" pot="1e+21"/>
<channel name="nue" plotname="CC #nu_{e} Selection">
  <bins unit="Reco E [GeV]" min="0.1" max="3.0" nbins="16" fit="true"/>
  <bins unit="True L/E [km/GeV]" min="0" max="3" nbins="300" plot="false"/>
  <bins unit="Reco E [GeV]" edges="0.2 0.4 0.6 1.0 2.0 3.0"/>   <!-- non-uniform -->
  <subchannel name="intrinsic" plotname="Intrinsic #nu_{e}" color="#34A853"/>
  <subchannel name="fullosc"   plotname="#nu_{#mu}#rightarrow#nu_{e}" color="#4285F4"/>
</channel>
```

- `mode` and `detector` are bookkeeping labels; they never change physics (a "detector"
  can be a run period). Every channel is replicated **with the same binning** in every
  detector. Different binnings per detector ⇒ separate channels inside one dummy
  detector, with the relative POT handled in `scale=`.
- Each `<bins>` is a variable numbered from 0 in order; `<bins2D>` entries
  (`edgesx/edgesy` or `minx/maxx/nbinsx` + y) are numbered **first** and must be
  **written first** (a `<bins2D>` after a `<bins>` is fatal). Those indices are what
  `variable_index=`, `binning="varN"`, `xvar=/yvar=` and `--fit-variable` mean.
- `fit="true"` marks the fitting variable (at most one per channel; all channels must
  agree). No marker ⇒ variable 0. A model kinematic input (`variable_index` of a
  `<parameter>`) cannot be the fit variable.
- `plot="false"` on a variable that is neither the fit variable nor any systematic's
  binning makes it **carried-only**: per-event values kept (all the model needs), no
  binned matrices → much smaller caches and model memory. Flipping it to
  `plot="true"` later needs a fresh `process` (PROfit refuses the old cache).
- 2D model kinematic inputs are not supported (only the x edges would be used).
- Subchannel `plotname`/`color` only affect plots. Subchannel split rules are in §11.

## 3. `<model>`

```xml
<model tag="SBL_2flav_nueapp">
  <rule index="0" name="No Osc"/>
  <rule index="1" name="Nue Appearance"/>
  <parameter name="L/E" variable_index="1"/>   <!-- which variable holds true L/E -->
</model>
```

`tag` selects the physics (see `models.md` for every tag, parameter, rule and the LBL
inputs). Rule 0 is always "no oscillation". A missing `tag=` means `null` (no physics).
`<model>` also hosts LBL attributes (`baseline=`, `density=`, …), template
`<parameter subchannels= default= min= max=>` and physics `<prior>`s. **Nothing in
`<model>` is hashed** — editing it reuses `_prop/_syst.bin` (correct, the caches
contain no probabilities) but silently invalidates FC/AFC/PROjector artifacts.

## 4. `<MCFile>`, `<friend>`, `<branch>`

```xml
<MCFile treename="events/selected" filename="/path/mc_ND_*.root" pot="2.0e20" scale="1.0">
  <friend treename="events/multisigmaTree"/>     <!-- aligned by entry order -->
  <friend treename="events/multisimTree"/>
  <branch associated_subchannel="nu_ND_nue_intrinsic" model_rule="0"
          weight_1="(category == 0)" weight_2="cv_tune_weight">
    <variable>reco_E</variable>                                  <!-- var0 -->
    <variable>true_baseline/(1000*true_E)</variable>             <!-- var1: L/E km/GeV -->
  </branch>
  <branch associated_subchannel="nu_ND_nue_cosmic" model_rule="0" incl_systematics="false"
          weight_1="(category == 10)">
    <variable>reco_E</variable>
    <variable>0</variable>
  </branch>
</MCFile>
```

- `filename`: one file, a **TChain wildcard** (any name containing `.root` is globbed;
  zero matches is fatal), or a **text filelist**. `/pnfs` paths in MC and DetVar files are
  rewritten to XRootD unless `--no-xrootd`, and do not glob.
- `pot`: the **generated** exposure of the file — for a wildcard/filelist the **sum**
  over all matched files. Missing `pot=` defaults to 1 (weights ≈ detector POT) and warns.
- `<friend treename=…>`: systematic weight trees, aligned by entry, read from the
  MCFile's own file(s) (a `filename=` is accepted but ignored).
- `<branch>`: fills one subchannel. One `<variable>` formula per `<bins>` variable,
  **in the same order** (a wrong count is fatal; a wrong order is silent and wrong: e.g.
  true E read as L/E). `model_rule` picks the oscillation weight (a missing or
  out-of-range rule silently drops the event from oscillation-model predictions).
  `weight_1` (alias `additional_weight`), `weight_2`, … are TTreeFormulas multiplied
  together — selections are just 0/1 weights.
  `incl_systematics="false"` (cosmics, beam-off): no systematic responses at all —
  **including `type="norm"` patterns that match them** (verified: a `_cosmic:0.05` norm
  injected at +2σ leaves the prediction unchanged). Give such samples a
  `norm_to_covariance` (fully correlated normalisation) or `flat` (bin-uncorrelated)
  entry, which do act on them.
- Several `<branch>`es (across any MCFiles) may fill one subchannel. Then: every file
  filling a systematic-covered subchannel must carry the same weight branches with the
  same universe count and knob grid (fatal otherwise), and production splits of the
  **same process** must each carry the **combined** `pot=` (disjoint populations keep
  their own).
- Systematic weight-branch format: spline (multisigma) branch `NAME` = vector of weights
  at the knobs, `NAME_sigma` = knob values (or give `knobvals=`); covariance (multisim)
  branch `NAME` = vector of N universe weights. A non-finite universe weight, or one
  above 30, is replaced by 1 (warned). **Branches must be genuine
  `std::vector<double>`** — uproot/awkward jagged arrays (counted `Double_t` leaves)
  crash or corrupt memory; write them with a ROOT C++ macro.
- Development-only attributes: `maxevents`, `partial_load_frac` (keep them out of
  physics XMLs).

## 5. Systematics

Inside `<variation_list>` (entries `<allowlist>`) or `<systematics>` (entries
`<systematic>`) — identical semantics. Entry text (or `name=`) is the systematic name.

| `type` | Source | Becomes | Fit parameter? |
|---|---|---|---|
| `spline` | multisigma knob universes | per-bin cubic response spline | yes, σ units |
| `covariance` | multisim universes | fractional covariance | no (in M) |
| `mcstat` | finite MC (N_eff = (Σw)²/Σw² per bin) | diagonal covariance | no — keep it on |
| `norm` | XML text `PATTERN:fraction` | one flat-normalisation spline on every matching subchannel, 100% correlated across all of them (write one entry per independent sample/detector). Bounds [max(−3, −1/f), 3]: keep f < 1/3 so the full ±3σ is available; larger f is allowed but the lower bound tightens to −1/f (no negative weights). **No effect on `incl_systematics="false"` subchannels** | yes |
| `flat` | XML `PATTERN:fraction` | diagonal (bin-uncorrelated) covariance; acts on `incl_systematics="false"` subchannels too | no — worst-case studies |
| `norm_to_covariance` | `PATTERN:fraction` | fully correlated normalisation covariance across all matched subchannels (one entry per independent sample); acts on `incl_systematics="false"` subchannels too | no |
| `spline_to_covariance` | knob universes | covariance from thrown splines | no |
| `covariance_to_spline` | multisim universes + optional `num_decomp_knobs=N` (default: every mode above 1e-4 of the largest) | eigenmode knobs (`NAME_decomp_knob_k`, Gaussian) + `NAME_resid_cov` | yes, N |
| `covariance_to_spline_uniform` | sum of `covariance` entries matched by `sources="regex"` + `num_decomp_knobs=N` (both mandatory) | N **un-pulled** leading-mode knobs inside `restrict` (default ±10σ) + residual cov; sources are not built separately | yes, N |
| `binned_unconstrained` | nothing (linear) | one free, un-pulled scale per bin of `binning` (`NAME_bin<j>`, value = scale−1, box from `scale_range` [0,10]) shared by matched subchannels | yes, N |
| `spline_cross_quad` | branch with CV + one universe per member pair | exact η_iη_j cross terms for the `splines="A, B, …"` group | no (couples members) |
| `hist1d` / `hist2d` | ratio histogram(s) looked up in `xvar=`/`yvar=` | spline (mirrored ±1σ, or N knobs via `<HistVarFiles>`) | yes |
| `explicit_spline` | `weights=`: one numeric scale factor per knob (a flat normalisation at each knob; give as many as knobs, 7 by default) | spline | yes |
| `external_covariance` / `external_covariance_to_spline` | matrix read from `filename=` | covariance / knobs | no / yes |

Common attributes:

| Attribute | Meaning |
|---|---|
| `plotname` | label on plots (and the name used in `_global_fit.txt`) |
| `tag` | group label: `--syst-list/--exclude-systs` by tag, and the fractional-systematics breakdown panels. Give every systematic one from a fixed list (flux, xsec, det, other, …) |
| `binning` | `varN`; default `reco` = the fit variable **at process time**. Keep splines in the fit variable (a spline in true E is averaged through the unoscillated migration — wrong under oscillation). Exceptions: parameters defined in another variable (`binned_unconstrained` free flux in true E), and flux splines of the visible-decay models |
| `knobvals="-3 -2 -1 0 1 2 3"` | knob values; when given they always override the file's `NAME_sigma`. **Extreme knobvals become the fit bounds and throw range** unless `restrict=` is set: ±1σ-only inputs clamp the parameter to [−1, 1] |
| `force_0_cv="true"` | the 0σ point is the CV (response 1) |
| `prior=` / `center=` | Gaussian prior width/centre (default N(0,1)) |
| `prior_type="uniform"` | `type="spline"` only. No pull; floats freely inside **mandatory** `restrict="lo,hi"`; thrown flat; no prior/center/correlation allowed |
| `restrict="lo,hi"` | parameter box (honoured everywhere since 2026-10-08) |
| `apply_to_subchannel="regex"` | restrict ANY type to matching subchannels (non-matching: response exactly 1 / zero cov rows). The per-detector mechanism (`"_ICARUS_"`): the weight branch is only required (or read) in MCFiles that fill a matching subchannel, so the other detector's files need not carry it. Keyed by subchannel: cannot exempt one of two files sharing a subchannel (use `incl_systematics="false"`). Zero matches is fatal |
| `include_only_weights="1,3"` | build this systematic's universes with only those `weight_N` factors (e.g. keep a CV tune already inside the universe weights out). Only `spline`, `spline_to_covariance`, `explicit_spline`, `spline_cross_quad` and `<DetVarSection>` use it; other types silently ignore it |
| `inflate=` | scale the response |
| `smooth="sigma"` | Gaussian smoothing (in bins) of variation/CV ratios per subchannel (spline, spline_to_covariance, hist1d/2d) — for MC-noisy DetVars. Applied at run time: not hashed, no re-`process` needed |
| `num_decomp_knobs`, `include_resid_cov` | eigenmode decomposition controls, both optional (a mode becomes a knob above 1e-4 of the largest eigenvalue; nothing is dropped unless `include_resid_cov="false"`, which warns) |
| `scale_range`, `sources`, `splines`, `mirror`, `xvar`, `yvar`, `filename`, `weights` | type-specific, see table above |

`PATTERN:fraction` is split on the **last** colon, so regex syntax like `(?:…)` or
`[[:digit:]]` in the pattern is fine.

Norm systematics should be binned in the fit variable (a WARNING fires otherwise: their
response is diluted by events outside that variable's range). `spline_cross_quad`
members must be `type="spline"`, same binning, evenly spaced knobvals,
`force_0_cv="true"`, same `apply_to_subchannel` and `include_only_weights`, no
`inflate` or `smooth`; not supported with `--shapeonly`.

Selection on the command line: `--syst-list`/`--exclude-systs` accept XML names,
plotnames or tags; a `covariance_to_spline`/`_uniform`/`binned_unconstrained`/
`spline_cross_quad` parent expands to its children; `--fix`/`--inject-systs` take the
child names. An unknown name is fatal.

## 6. `<correlation>`

```xml
<correlation>SplineA SplineB 0.33</correlation>   <!-- top level, one per pair -->
```

Makes the spline priors a multivariate Gaussian. Validated at parse: |ρ| < 1, no self
or duplicate pairs, both names Gaussian-prior `spline`/`norm`/`hist1d`/`hist2d`/
`explicit_spline` with σ > 0, matrix positive definite. Acts in every metric's pull,
in every throw (FC, AFC, brazil, `--pseudo-experiment`, pre-fit band — drawn jointly
with exact rejection inside the boxes, conditional on `--fix`'d partners), and in the
plot covariance. A block whose boxes keep < 0.1% of its prior is **fatal** (typical
cause: one-sided [0,1] splines in a correlated block — widen `restrict=`).
Not hashed (no re-process needed). **Fatal together with `--projector`.**

## 7. DetVar and HistVar

```xml
<DetVarFiles>
  <DetVarSection treename="tree" scale="1.0" cv_variation_matching_vars="run,subrun,event"
                 include_only_weights="1">
    <cv filename="cv.root" pot="6.9e20"/>
    <variation name="SCE" filename="sce.root" pot="1"/>   <!-- matched events: pot irrelevant -->
    <friend treename="othertree"/>
    <subchannel>nu_uBooNE_numuCC_signal</subchannel>          <!-- exact fullnames -->
  </DetVarSection>
</DetVarFiles>
<systematics>
  <systematic name="SCE" type="spline_to_covariance" plotname="SCE" tag="DetVar"/>
</systematics>
```

- Each `<variation>` name must also appear as a systematic entry (spline, or
  `spline_to_covariance`). Event matching via `cv_variation_matching_vars` (stored as
  float: run/subrun/event numbers above 2^24 lose precision).
- One DetVar name repeated across several sections is **one** systematic: each section
  supplies the response for its own subchannels; overlapping sections are averaged by
  POT-normalised CV. Every section must give the same knobvals.
- `<variation knobval=…>` (default 1; unique per name within a section) — several
  `<variation>`s with one name and different knobvals make a multi-knob response. A
  `filename=`/`treename=` on `<DetVarSection>` applies to its `<cv>` and every
  `<variation>`; otherwise each gives its own. `extra_weight="formula"` on the section
  multiplies every event of that section's files.
- DetVar caches: `TAG_detvar_props.bin`; one-sided DetVars (knob 0 and +1 only) sit on
  their lower bound at the CV — relevant for PROjector Hessians and pull pages.

```xml
<variation_list>
  <allowlist type="hist1d" xvar="var0" mirror="false">my_asym_syst</allowlist>
</variation_list>
<HistVarFiles>
  <HistVarSection name="my_asym_syst">
    <variation filename="dn.root" histname="ratio_m1" knobval="-1"/>
    <variation filename="up.root" histname="ratio_p1" knobval="1"/>
    <subchannel>nu_ICARUS_numu_signal</subchannel>   <!-- optional, EXACT fullname -->
  </HistVarSection>
</HistVarFiles>
```

`mirror="false"` is required with more than one variation; knobvals must be unique
(fatal otherwise); the extreme knobvals bound the parameter. `<subchannel>` names are
exact and **not checked** — a typo silently disables the systematic. Out-of-range events
get weight 1; a value exactly on the upper edge takes the overflow content. The hash
covers filenames, knobvals and (since 2026-12-07) the histogram contents.

## 8. Real data: `<data>`

```xml
<data>                          <!-- or <data inherit_model="true"> for --inject-data -->
  <MCFile treename="tree" filename="data_run1.root" pot="4.0e19">
    <branch associated_subchannel="nu_ND_nue_data" model_rule="0" weight_1="(sel==1)">
      <variable>reco_E</variable>
      <variable>0</variable>
    </branch>
  </MCFile>
</data>
```

Each channel gets one `data` subchannel (`mode_det_channel_data`). Set each data
`<MCFile pot=>` to the detector POT (or `-1`) so every data event weighs 1; an embedded
`<data>` inherits the MC's `<detector pot=>`, a separate data XML must repeat it exactly.
`partial_load_frac` is refused on data. Cached as `TAG_data.bin`. `--use-fake-data`
ignores it; `-d data.xml` supplies data from a separate XML instead (every subcommand;
it wins over an embedded `<data>`). With real data, `-i` is ignored for the data (use
`--inject-data` to reweight real data through a `<model>` inside `<data>`).

## 9. Statistical overlap between analyses

When two analyses in one XML share events, add `overlap_matching_vars="run,subrun,evt,slc"`
to the **data** MCFiles (observed shared counts → off-diagonal stat covariance) **and**
the **MC** MCFiles (expected overlap for toys/Asimov), optionally `overlap_common="cut"`
on MC to mark the commonly processed subset. The key must identify one *interaction*
(include a slice/neutrino id). Neyman only — pass `-c neyman` to every command, `process` included; the default CNP is refused
(as are the other metrics, scale-test and visible-decay models); real data with MC overlap but no data overlap is fatal. Writes
`TAG_overlap_mc.bin`/`_overlap_data.bin`; hashed. Without the attributes nothing changes.
PROjector stage 2 counts cross-stage shared events as exclusive (warned); MC-stat
off-diagonals are not included.

## 10. POT and normalisation

Event weight = `POT_detector / POT_file × scale / partial_load_frac × Π weight_N`,
with POT_detector from the `<detector>` of the filled subchannel and POT_file the
MCFile's `pot=`.

- Target exposure on `<detector pot=>`, generated exposure on `<MCFile pot=>`.
- Keep exposure out of `weight_N`; use `scale=` only for genuine extra factors
  (prescale), with a comment.
- Beam-off/cosmics: convert spills/triggers to a POT-equivalent and put it in `pot=`.
  `pot="-1"` ("leave unscaled") works only for data files; on an MC `<MCFile>` it gives
  negative weights.
- Exposure projections: `--scale _ICARUS_ 2` at run time (no re-process; note it only
  scales events inside variable 0's range).

## 11. Choosing binnings

**Subchannels.** Split only when events need a different `model_rule` (mandatory), a
different systematic treatment (`incl_systematics="false"`, `apply_to_subchannel`), or
— for disappearance with knobs acting on part of a subchannel — by interaction mode.
Every split grows every matrix; don't split for cosmetics.

**Fit variable.** Bin width ≳ resolution; avoid very-low-count bins under neyman
(zero-data bins drop out); use `edges=` for non-uniform bins; watch MC N_eff per bin.
A bin with no expected events at the CV is fatal (`--force` overrides; not recommended).

**True L/E range** (models evaluate probabilities per true-L/E bin, at midpoints, in the
default binned mode; events outside the range go into one under/overflow cell per
subchannel — a safety net that can still bias edge reco bins by several percent):
- Lower edge 0; per-event true baseline (decay point to interaction) in km over true E
  in GeV.
- Upper edge ≈ L_max/E_min (e.g. ICARUS ~0.6 km: 3 km/GeV for E ≥ 0.2 GeV, 6 for
  ≥ 0.1 GeV; SBND ~0.11 km). Then run any subcommand: a WARNING appears when > 0.1% of
  any subchannel's MC weight is out of range, naming the subchannel, the edge and the
  value to move past. It matters only for oscillating subchannels (rule 0 has P = 1).

**True L/E bin width Δ** (uniform bins). Midpoints alias at
Δm²_alias = π/(1.267 Δ): never scan within 10% of it, keep the scan top below half.
- Fast: Δ ≤ min(1.24/Δm²_max, 0.0125) km/GeV (≲1% ICARUS, ≲3% SBND error).
- Accurate: Δ ≤ min(0.62/Δm²_max, 0.006) km/GeV; confirm with `--event-by-event`.
- Example: scans to 100 eV² over 0–3 km/GeV → 242 bins (fast), 500 bins (accurate).
- Cost: response matrix ≈ 4 B × N_reco(uncollapsed) × N_L/E × N_components per model,
  and `fc`/`fc-adaptive` build one model per thread.

LBL models with per-event `L` and `E`: keep both truth binnings ~10 bins (the grid is
n_L × n_E global bins × components × reco bins — 200×20 OOMs).

## 12. What the cache hash covers

`PROconfig::CalcHash`: a MurmurHash of every XML input `process` bakes into the caches —
structure, bin edges, `<detector pot>`, each `<MCFile>`'s filename (pattern as written),
treename, pot, scale, maxevents and partial_load_frac, branch weights/variables/model_rule/
incl_systematics, and each systematic's type, explicit `binning=`, knobvals, restrict,
scale/inflate and other stored options, overlap attributes, and HistVar
filenames, knobvals and histogram contents. Before 2026-12-07 pot/scale/filename, type,
knobvals, restrict and the HistVar inputs were missing, so editing them reused stale
caches silently. **Not hashed**: anything in `<model>` (tags, options, priors, template
parameters), `<correlation>`, prior/center, plotname/tag, `smooth=`, plot flags (`plot=` —
but a missing matrix is refused), the settings of systematics `process` does not build
(`covariance_to_spline_uniform`, the MC-stat entry, DetVar systematics: their inputs are in
the separate DetVar hash), the fit variable choice, files newly matching a wildcard, MC
ROOT file contents, and *code changes*. A hash mismatch is an ERROR: re-run `process` (or change
the tag). `--force` loads anyway. The `process` subcommand always rebuilds, hash match or
not — it is the way to refresh caches after a code fix or a change the hash can't see.

## 13. Parse-time refusals worth knowing

Fatal at parse (exit 1, often after "Invalid configuration"): `<bins2D>` after `<bins>`,
`<WeightMaps>`, unknown attributes, typo'd `associated_subchannel`, duplicate HistVar
knobvals, invalid `<correlation>`s, `fit="true"` disagreements, template `subchannels=`
matching nothing. Fatal only later — during `process` (after the CAFs are read) or when
the systematics/model are built at the start of each run: zero-match or invalid
`norm`/`flat`/`apply_to_subchannel` patterns, a template subchannel claimed twice, LBL
attributes on non-LBL tags, `<prior>` on an unknown name, an unknown model tag.
Unclaimed subchannels only WARN.
