# Physics models

> Written for v3.0.6-dev. **When in doubt, check the code**: parameter names, bounds,
> defaults and rules are defined in `src/PROmodel.cxx`, `src/PROmodels/` and
> `inc/PROmodels/`. If they disagree with this file, the code wins.

`<model tag="…">` picks one. Tags follow `regime_model_parameterization(_NC)`; every
legacy pre-v3.1 tag still works as a deprecated alias (one-time warning; table in
`canonicalize_model_tag`, `src/PROmodel.cxx`). Parameter names are what `-i`,
`--inject-cv`, `--fix`, `--fc-point`, `--xvar/--yvar`, `--profile-params` take.
`-i` values are physical (linear); "log10" params are fitted and printed as log10.
Rule 0 is always no oscillation. Code: `inc/PROmodel.h`, `inc/PROmodels/`.

## Contents
1. Short-baseline 2-flavour models
2. Short-baseline 3+1 family (+ `_NC`)
3. Decay and 3+2 models
4. Long-baseline models
5. `template` (normalisation / signal-strength fits) and `null`
6. Physics priors `<prior>`
7. Choosing a model

---

## 1. SBL 2-flavour (`<parameter name="L/E" variable_index=…/>`)

| Tag (legacy) | Params (all log10) | Rules |
|---|---|---|
| `SBL_2flav_numudis` (`numudis`) | `dmsq` [1e-2,1e2], `sinsq2thmm` [0,1] default 1e-10 | 1 = νμ survival |
| `SBL_2flav_nueapp` (`nueapp`) | `dmsq`, `sinsq2thme` [1e-10,1] | 1 = νμ→νe appearance (fullosc subchannel) |
| `SBL_2flav_nuedis` (`nuedis`) | `dmsq`, `sinsq2thee` | 1 = νe survival |
| `SBL_2flav_numudis_NC` (`NCnumudisapp`) | `dmsq`, `sinsq2thms` | 1 = NC deficit |
| `SBL_2flav_nudis_NC` (`NCdisapp`) | `dmsq`, `sinsq2thms`, `sinsq2thes` | 1 = νμ NC deficit, 2 = νe NC deficit |

P = sin²2θ · sin²(1.267 Δm² L/E). `dmsq` default 1e-2 eV². `numudisTEST` is a dev
twin of numudis using separate `L` and `E` parameters.

## 2. SBL 3+1 family (rules 0 none, 1 νμ→νμ, 2 νμ→νe, 3 νe→νe)

| Tag (legacy) | Params | Notes |
|---|---|---|
| `SBL_3+1_Usq` (`3+1`) | `dmsq`, `Ue4^2`, `Um4^2` (log10, default 1e-8) | unitarity |Ue4|²+|Uμ4|² < 1 |
| `SBL_3+1_angles` (`3+1_angles`) | `dmsq`, `sinsq2th14`, `sinsqth24` | ⚠ results/FC/AFC/PROjector artifacts from before 2026-08-26 (fixed in v3.0.0) used a 4× too weak νμ disappearance — regenerate |
| `SBL_3+1_sinsq2thee` (`3+1_3A`) | `dmsq`, `sinsq2thee`, `sinsqth24` | νe-dis amplitude as an axis |
| `SBL_3+1_sinsq2thmumu` (`3+1_3B`) | `dmsq`, `sinsq2thmumu`, `sB` | νμ-dis amplitude as an axis; unitarity |
| `SBL_3+1_sinsq2thmue` (`3+1_3C`) | `dmsq`, `sinsq2thmue`, `xi` (**linear**, [−10,10], default 0) | appearance amplitude as an axis; ξ = ½ log(|Ue4|²/|Uμ4|²) |

`_NC` versions (`SBL_3+1_Usq_NC`, `_angles_NC`, `_sinsq2thee_NC`, `_sinsq2thmumu_NC`,
`_sinsq2thmue_NC`) add rules 4 = νμ→νs (NC deficit), 5 = νe→νs, 6 = νμ→ντ, 7 = νe→ντ and
one sterile/tau split parameter: `cosq34` (linear [0,1], default 1 = all sterile) for
angles/sinsq2thee/sinsq2thmumu, `Uta4sq` (log10) for Usq/sinsq2thmue. An `_NC` model
with no branch on rules 4–7 reproduces its sibling's spectra exactly.

**Three physics parameters**: the third (z = `xi`, `sB`, `sinsqth24`, …) is a nuisance
for a 2D plot. Surfaces profile it automatically; **`fc` must be told**
`--profile-params z` (otherwise it tests the 3D point), and `fc-adaptive` refuses to run
until z is in `--profile-params` or `--fix`'d. Near-degenerate branches exist
(e.g. |Ue4|² below/above ½), so ẑ can jump between neighbouring cells.

**Remap `model_rule` when switching from a 2-flavour config to a 3+1 tag**: e.g. for
`SBL_3+1_sinsq2thmue`: fullosc → 2, νμ CC signal → 1, intrinsic νe → 3. Only changing
the tag leaves the wrong channels oscillating.

## 3. Decay and 3+2

- `SBL_3+1+decay_invis` (`3+1_decay_invis`): `dmsq`, `Ue4^2`, `Um4^2`, `g2` (linear
  [0,10], default 0); rules 0–3.
- `SBL_3+1+decay_vis1` (`3+1_decay_vis_model1`, coupling `g_phi`, paired osc/decay
  subchannels) and `SBL_3+1+decay_vis2` (`3+1_decay_vis_model2`, `g_e`); both need
  separate `L` and `E` parameters. They need a uniform truth grid: events outside the
  kinematic binning are dropped (warned). Their flux splines must be binned in true E.
  No closed-form gradient: presets fall back to `good` (global and scan).
- `SBL_3+2_Usq` (`3+2`): `dmsq41`, `dmsq51` (log10, [1e-2, 1e2] eV², defaults 0.1 and
  1), `Ue4sq`, `Um4sq`, `Ue5sq`, `Um5sq` (log10, [1e-5, ~0.977], default 1e-4), `phi54`
  (linear [0, 2π]); rules 0–3 and 4 = ν̄μ→ν̄e (give the antineutrino fullosc branch
  rule 4). Unitarity + row-orthogonality constraints.

## 4. Long-baseline

### `LBL_3nu-matter_angles` (`LBL`) and `LBL_3nu-vacuum_angles`
NuFast-LBL, all parameters **linear**: `dmsq_21` [6e-5, 9e-5], `dmsq_31` [−3e-3, 3e-3]
(default 1e-3 — not physical), `sinsqt12` [0.2,0.4], `sinsqt13` [0.01,0.04],
`sinsqt23` [0.3,0.7], `delta_CP` [−π,π]. Rules: 0 none, 1 Pee, 2 Peμ, 3 Peτ, 4 Pμe,
5 Pμμ, 6 Pμτ, 7 Pτe, 8 Pτμ, 9 Pττ.

Kinematic inputs (E always **signed**: negative = antineutrino):

| `<parameter>`s | matter | vacuum | `baseline=` |
|---|---|---|---|
| `L` [km] + `E` [GeV] per event | exact 2D | yes | fatal |
| `E` only | 1D at fixed L | yes | **required** [km] |
| signed `L/E` only | fatal | exact 1D | fatal |

E-only + `baseline=` is what most fixed-baseline experiments want. With `L`+`E` keep
both truth binnings ~10 bins (memory). Matter attributes: `density=` [3 g/cm³; use
≈2.6 T2K/HK, 2.84 NOvA, 2.848 DUNE], `electron_fraction=` [0.5], `n_newton=` [0; 1 for
precision]. Constant density only (no PREM). The matter solver is singular in a narrow
band near Δm²₃₁ = 0 / Δm²ee = 0, rejected by a model constraint. Pre-v3.0.4 LBL configs
(one `L/E` parameter read as E at 1300 km) must migrate.

Caveats: no closed-form gradient → presets fall back to `good` (global and scan), and the FD step
(h = 1e-3 raw) is badly scaled for Δm² in eV² — Δm² gradients and preconditioner scales
are unreliable; LBL fits with `-p fast` can land in the wrong mass ordering; truth bins
are sampled at midpoints (badly biased on coarse low-E bins at 1300 km — refine the truth
binning or use `LBL_3+1-vacuum_angles` with `bin_average`).

### `LBL_3+1-vacuum_angles`
Exact 4-flavour vacuum, closed-form gradient. Sterile parameters **first** (the harmonic
seed scan uses parameter 0): `dmsq_41` (log10, [1e-4, 1e3], default 1), `sinsqt14`,
`sinsqt24`, `sinsqt34` (log10, default 1e-8), `delta_14`, `delta_24` (linear), then the
six 3ν names with wider bounds (`dmsq_31` ±6e-3, `sinsqt23` [1e-4, 1−1e-4]). Rules 0,
1–9 as the 3ν layout (a 3ν config switches by changing the tag), 10/11/12 = NC weight
1 − P(α→s) for α = e/μ/τ. Inputs as the vacuum 3ν model; with detectors at different
baselines use per-event `L`+`E` (`baseline=` is one number for all, warned).
`bin_average=` [1] filters fast oscillations over each truth bin (keep it on;
`"0"` only to reproduce `LBL_3nu-vacuum_angles` numbers). No matter effects.

LBL fitting helpers: preconditioning is on by default for LBL; `--ordering-octant-seeds`
and/or `--ordering-octant-polish` try the four mass-ordering × θ23-octant minima (seeds:
every start point, ~2–4× cost; polish: 3 extra descents per fit; they recover different
stuck fits, so either or both). `--cov-reference` for LBL needs a physical 3ν point.

## 5. `template` and `null`

`null` (`nullmodel`): no physics; also the default with no `tag=`.

`template` (`template_fit`): each `<parameter>` is a linear scale on subchannels (no L/E
variable; `model_rule` ignored).

```xml
<model tag="template">
  <!-- one signal strength driving every matching subchannel -->
  <parameter name="mu_signal" subchannels="^(nu|nubar)_MB_nue_oscnue$" min="0" max="50" default="0"/>
  <!-- legacy form: name IS the exact subchannel fullname -->
  <parameter name="nu_MB_numu_background" min="0.5" max="2"/>
</model>
```

`default=` (must lie in [min,max] or the parse fails; omitted ⇒ 1; `min`/`max` default
to 0/10) sets the CV, the background-only seed, the `--fix` pin and the default Asimov —
`default="0"` makes no-signal the null; `-i mu_signal 1` gives the nominal-signal Asimov. Zero-match patterns, a subchannel claimed twice,
duplicate names, and these attributes on non-template tags are fatal.

## 6. Physics priors

```xml
<model tag="LBL_3nu-vacuum_angles" baseline="1300">
  <parameter name="E" variable_index="2"/>
  <prior name="dmsq_32" center="0.0025" sigma="0.0005" abs="true"/>
  <prior name="sinsqt13" center="0.0220" sigma="0.0007"/>
</model>
```

Adds ((q − center)/sigma)² with q the **physical** value (10^x for log10 params);
`abs="true"` constrains |q|. `name` may be a model-derived quantity (LBL: `dmsq_32` =
`dmsq_31 − dmsq_21` — use it for |Δm²₃₂|, not `dmsq_31`). Net zero ndf. Real/Asimov data
use the XML centre — inject a consistent truth or the prior pulls the fit. Toys
re-observe the centre N(q(truth), σ). `fc_meta` records priors; AFC artifacts do not
(regenerate after changing one).

## 7. Choosing a model

- **Fit in the parameter you plot.** For a contour in an effective amplitude use the
  `SBL_3+1_sinsq2th*` tag whose axis it is, not a 3D grid projected down (expensive,
  irregular, and an FC global minimum may not be on the grid).
- `_NC` tags are safe to adopt before an NC sample exists (identical spectra), but
  parameter count — and hence fit trajectories — differ.
- Check every `model_rule` by injecting a large signal in `plot` and confirming only
  the intended subchannels move.
