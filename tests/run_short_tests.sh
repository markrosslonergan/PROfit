#!/usr/bin/env bash
#
# PROfit short test suite.
#
# Runs `process` and then one short instance of every major PROfit workflow
# (global fits in all three metrics, profile, surface incl. AMR, plot variants,
# FC, the full adaptive-FC pipeline, MCMC, benchmarks, and the PROjector
# two-stage pre-fit/projected fit) against a fixed fake ND+FD SBN config.
# Everything is seeded and single-threaded so two runs of the same code are
# bit-reproducible and two tags can be compared with compare_tags.sh.
#
# Usage:
#   tests/run_short_tests.sh <TAG> [XML]
#
#   TAG   Analysis tag; all outputs land in tests/runs/<TAG>/.
#   XML   Config to use. Default:
#         working_dir/Neutrino2026/fake_sbn_v2.xml
#
# Environment overrides:
#   PROFIT_BIN            PROfit executable   (default: <repo>/build/bin/PROfit)
#   PROFIT_TEST_MCDIR     Directory holding fake_sbn_mc_{ND,FD}.root referenced
#                         by the XML (default: directory containing the XML).
#                         The XML's hardcoded /exp/... path is rewritten to it.
#   PROFIT_TEST_OUTDIR    Where run directories go (default: <repo>/tests/runs)
#   PROFIT_TEST_TIMEOUT   Per-test timeout in seconds (default: 1800)
#
# Exit code: number of failed tests (0 = all passed).

set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

TAG="${1:?usage: run_short_tests.sh <TAG> [XML]}"
XML_IN="${2:-$REPO/working_dir/Neutrino2026/fake_sbn_v2.xml}"
BIN="${PROFIT_BIN:-$REPO/build/bin/PROfit}"
MCDIR="${PROFIT_TEST_MCDIR:-$(cd "$(dirname "$XML_IN")" && pwd)}"
OUTBASE="${PROFIT_TEST_OUTDIR:-$REPO/tests/runs}"
TIMEOUT="${PROFIT_TEST_TIMEOUT:-1800}"
RUNDIR="$OUTBASE/$TAG"

[ -x "$BIN" ]    || { echo "ERROR: PROfit binary not found/executable: $BIN"; exit 99; }
[ -f "$XML_IN" ] || { echo "ERROR: XML not found: $XML_IN"; exit 99; }

mkdir -p "$RUNDIR/logs"
cd "$RUNDIR"

# Localize the XML: the reference config points its MCFile entries at a fixed
# /exp/... path; rewrite that directory to wherever the fake MC actually lives.
# Both tags of a comparison must use the same MCDIR or the config hash differs.
sed "s|/exp/uboone/data/users/markross|$MCDIR|g" "$XML_IN" > local_test.xml

for f in "$MCDIR/fake_sbn_mc_ND.root" "$MCDIR/fake_sbn_mc_FD.root"; do
    [ -f "$f" ] || { echo "ERROR: fake MC file missing: $f (set PROFIT_TEST_MCDIR)"; exit 99; }
done

# Fixed, deterministic base arguments. -n 1 is REQUIRED for bit-reproducibility
# (thread scheduling changes AMR warm-start ordering); --preset fast keeps every
# individual fit sub-second (a single value sets both the global and scan
# presets; do NOT pass two values — CLI11's greedy vector parsing would eat the
# subcommand name).
COMMON=(-x local_test.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)

# Physics axes for the nueapp model of this config.
AXES=(--xvar sinsq2thme --yvar dmsq --xlo 1e-4 --xhi 1 --ylo 1e-2 --yhi 1e2)

PASS=0; FAIL=0
SUMMARY="$RUNDIR/summary.txt"
: > "$SUMMARY"

note() { echo "$*" | tee -a "$SUMMARY"; }

# run_test <name> <args...>  — expects exit 0.
run_test() {
    local name="$1"; shift
    local t0=$SECONDS
    if timeout "$TIMEOUT" "$BIN" "${COMMON[@]}" -o "$name" "$@" > "logs/$name.log" 2>&1; then
        local nerr; nerr=$(grep -c "ERROR" "logs/$name.log" || true)
        note "PASS  $name  ($((SECONDS-t0))s, ${nerr} ERROR lines)"
        PASS=$((PASS+1))
    else
        local rc=$?
        note "FAIL  $name  ($((SECONDS-t0))s, exit $rc) -- see logs/$name.log"
        tail -n 5 "logs/$name.log" | sed 's/^/        /'
        FAIL=$((FAIL+1))
    fi
}

# run_test_tag <name> <otag> <args...> — run_test with an explicit -o, for
# multi-stage workflows whose artifacts are keyed by -o (fc-adaptive).
run_test_tag() {
    local name="$1" otag="$2"; shift 2
    local t0=$SECONDS
    if timeout "$TIMEOUT" "$BIN" "${COMMON[@]}" -o "$otag" "$@" > "logs/$name.log" 2>&1; then
        local nerr; nerr=$(grep -c "ERROR" "logs/$name.log" || true)
        note "PASS  $name  ($((SECONDS-t0))s, ${nerr} ERROR lines)"
        PASS=$((PASS+1))
    else
        local rc=$?
        note "FAIL  $name  ($((SECONDS-t0))s, exit $rc) -- see logs/$name.log"
        tail -n 5 "logs/$name.log" | sed 's/^/        /'
        FAIL=$((FAIL+1))
    fi
}

# expect_fail <name> <args...> — passes only if PROfit exits NONzero (validation
# paths must refuse bad input loudly, not limp on).
expect_fail() {
    local name="$1"; shift
    if timeout "$TIMEOUT" "$BIN" "${COMMON[@]}" -o "$name" "$@" > "logs/$name.log" 2>&1; then
        note "FAIL  $name  (expected a refusal but PROfit exited 0)"
        FAIL=$((FAIL+1))
    else
        note "PASS  $name  (correctly refused)"
        PASS=$((PASS+1))
    fi
}

# expect_fail_tag <name> <otag> <args...> — expect_fail with an explicit -o.
expect_fail_tag() {
    local name="$1" otag="$2"; shift 2
    if timeout "$TIMEOUT" "$BIN" "${COMMON[@]}" -o "$otag" "$@" > "logs/$name.log" 2>&1; then
        note "FAIL  $name  (expected a refusal but PROfit exited 0)"
        FAIL=$((FAIL+1))
    else
        note "PASS  $name  (correctly refused)"
        PASS=$((PASS+1))
    fi
}

note "PROfit short test suite"
note "  tag: $TAG"
note "  xml: $XML_IN"
note "  bin: $BIN"
note "  git: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown) $(git -C "$REPO" diff --quiet 2>/dev/null || echo '(dirty)')"
note "  date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
note "----------------------------------------------------------------------"

# --- 0. MC processing (creates <TAG>_prop.bin / <TAG>_syst.bin) --------------
run_test t00process process
[ -f "${TAG}_prop.bin" ] || { note "FATAL t00process produced no ${TAG}_prop.bin; aborting."; exit 98; }

# --- 1. Global fits across metrics and data options --------------------------
run_test t01global        --use-fake-data global
# The physics-free post-fit correlation chain is opt-in; keep it exercised.
run_test t01bglobalcorr   --use-fake-data global --mcmc-correlations
# t01 runs the default metric (CNP); t02 runs neyman through its legacy spelling.
run_test t02globalney     --use-fake-data -c PROchi global
# Poisson has no covariance term: it refuses covariance systs (incl. MCStat) unless excluded.
run_test t03globalpoisson --use-fake-data -c Poisson --exclude-systs MCStat RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES global
expect_fail t03cpoissoncov --use-fake-data -c poisson global
run_test t03bglobalpearson --use-fake-data -c pearson global
run_test t04statonly      --use-fake-data --statonly global
run_test t05inject        --use-fake-data -i dmsq 1 sinsq2thme 0.01 global
run_test t06pseudoexp     --use-fake-data --pseudo-experiment global

# --- 2. Profile (legacy 18-point scan, and the PRObe adaptive scan) -----------
run_test t07profile       --use-fake-data profile
run_test t07probe         --use-fake-data profile --probe

# --- 3. Surfaces --------------------------------------------------------------
run_test t08surface       --use-fake-data surface -g 4 "${AXES[@]}"
run_test t09surfaceamr    --use-fake-data surface -g 4 "${AXES[@]}" --surface-amr --amr-initial 4 --amr-levels 1

# --- 4. Plotting variants -----------------------------------------------------
# t10 opts into the covariance plots (off by default since --with-covar);
# t11/t12 run the default (no Covar.pdf / ROOT Covariance dir).
run_test t10plot          --use-fake-data plot --with-splines --with-covar
run_test t11plotwidth     --use-fake-data --scale-by-width plot
run_test t12plotbkgsub    --use-fake-data plot --bkg-subtract background

# --- 4b. Shape-only (prediction rescaled onto the data per channel; every
# systematic shape-projected). Covers all three chi2 families that differ in
# their statistical term, the scan warm-start path, FC (flag must reach the
# per-universe metrics), and the width+area plot combination.
run_test t12sglobal       --use-fake-data --shapeonly global
run_test t12sglobalney    --use-fake-data --shapeonly -c neyman global
run_test t12sglobalpois   --use-fake-data --shapeonly -c poisson --exclude-systs MCStat RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES global
run_test t12sprofile      --use-fake-data --shapeonly profile
run_test t12sfc           --use-fake-data --shapeonly fc -u 2
run_test t12splotwidth    --use-fake-data --shapeonly --scale-by-width plot

# --- 5. Feldman-Cousins -------------------------------------------------------
run_test t13fc            --use-fake-data fc -u 2

# --- 6. Adaptive FC pipeline (stages share -o so artifacts chain together) ----
AFC=(fc-adaptive --throws 2 --prepass-amr-initial 4 4 --prepass-amr-levels 1
     --p-thresh 0.33 --baseline-level 1 "${AXES[@]}")
run_test_tag t14afcmesh   t14afc --use-fake-data "${AFC[@]}" --mode build-mesh
run_test_tag t14afcbank   t14afc --use-fake-data "${AFC[@]}" --mode init-bank --n-pe-min 1 --n-pe-max 2
run_test_tag t14afcprint  t14afc --use-fake-data "${AFC[@]}" --mode print-bank
run_test_tag t14afcasimov t14afc --use-fake-data "${AFC[@]}" --mode asimov
run_test_tag t14afcbrazil t14afc --use-fake-data "${AFC[@]}" --mode brazil --n-brazil-throws 2

# --- 7. MCMC + benchmark smoke ------------------------------------------------
run_test t15mcmc          --use-fake-data mcmc --nchains 1
run_test t16scaletest     --use-fake-data scale-test -N 50 --tests fillspectra,metric

# --- 7b. Systematic selection (--exclude-systs / --syst-list) -----------------
# By name + tag (MC-stat must stay in the fit), by plotname (drops MC-stat on
# request), a tag-based --syst-list, and a typo'd name, which must be refused.
run_test t40exclude       --use-fake-data --poisson-throw --exclude-systs RPA_CCQE flux global
run_test t40bexclmcstat   --use-fake-data --poisson-throw --exclude-systs "MC Stats" global
run_test t41systlist      --use-fake-data --poisson-throw --syst-list xsec MCStat global
expect_fail t42excltypo   --use-fake-data --exclude-systs NotASyst global

# --- 8. PROjector two-stage pre-fit / projected fit ---------------------------
run_test t17pjprefit      --use-fake-data --projector-prefit "_ND_" global
CONSTRAINT="${TAG}_t17pjprefit_PROjector_constraint.bin"
if [ -f "$CONSTRAINT" ]; then
    run_test t18pjglobal  --use-fake-data --projector "$CONSTRAINT" global
    run_test t19pjfc      --use-fake-data --projector "$CONSTRAINT" fc -u 2
else
    note "FAIL  t18pjglobal (missing $CONSTRAINT)"; FAIL=$((FAIL+1))
    note "FAIL  t19pjfc     (missing $CONSTRAINT)"; FAIL=$((FAIL+1))
fi
# Partial-channel pattern (fullosc is one subchannel of the nue channel) and a
# match-everything pattern must both be refused.
expect_fail t20pjpartial  --use-fake-data --projector-prefit "fullosc" global
expect_fail t21pjall      --use-fake-data --projector-prefit "nu_" global

# --- 9. apply_to_subchannel (per-subchannel systematic scoping) ---------------
# DetSys1 (spline) restricted to ND, RPA_CCQE (covariance) restricted to FD.
# process must not require (or read) their weight branches in non-matching
# files; outside the match splines are flat at 1 and covariance blocks exactly
# zero — asserted numerically by check_applyto.C on the t23 plot output.
# Also: a flat systematic restricted to FD and a norm_to_covariance restricted to
# the ND numu channel (both matrix-only types, scoped by the post-build stage
# PROsyst::ApplySubchannelScopes rather than at fill time).
sed -e 's|plotname="DetSys1" tag="det"|plotname="DetSys1" tag="det" apply_to_subchannel="_ND_"|' \
    -e 's|plotname="RPA_CCQE" tag="QE-MEC"|plotname="RPA_CCQE" tag="QE-MEC" apply_to_subchannel="_FD_"|' \
    local_test.xml \
  | awk '{print} /FiducialVol_FD/ && !d {print "    <allowlist type=\"flat\" plotname=\"FlatFD\" tag=\"other\" apply_to_subchannel=\"_FD_\">nu_:0.05</allowlist>"; print "    <allowlist type=\"norm_to_covariance\" plotname=\"NormCovNDnumu\" tag=\"other\" apply_to_subchannel=\"_ND_numu\">nu_:0.03</allowlist>"; d=1}' \
  > local_applyto.xml
SAVED_COMMON=("${COMMON[@]}")
COMMON=(-x local_applyto.xml -t "${TAG}apt" -n 1 -v 2 --seed 405 --preset fast)
run_test t22aptprocess process
# --with-covar: t26aptzero asserts on the Covariance dir in this ROOT file.
run_test t23aptplot   --use-fake-data plot --with-splines --with-covar
run_test t24aptglobal --use-fake-data global
# A wildcard matching no subchannel fullname must be refused loudly.
sed 's|apply_to_subchannel="_ND_"|apply_to_subchannel="_TYPO_"|' local_applyto.xml > local_applyto_typo.xml
COMMON=(-x local_applyto_typo.xml -t "${TAG}apttypo" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t25apttypo    process
COMMON=("${SAVED_COMMON[@]}")
# Numeric assertion: non-matching covariance blocks exactly zero, non-matching
# splines exactly flat (needs root; skipped silently if unavailable).
ROOTEXE="${ROOTEXE:-$(command -v root || true)}"
[ -z "$ROOTEXE" ] && [ -x /usr/local/root/root/bin/root ] && ROOTEXE=/usr/local/root/root/bin/root
if [ -n "$ROOTEXE" ]; then
    # ND numu block = bins [64,166): nue 4x16 then numu 3x34 in the ND half.
    if "$ROOTEXE" -l -b -q "$REPO/tests/check_applyto.C(\"${TAG}apt_t23aptplot_PROplot.root\",\"RPA_CCQE;cov;FD,DetSys1;spline;ND,nu_:0.05;cov;FD,nu_:0.03;cov;64-166\")" > logs/t26aptzero.log 2>&1; then
        note "PASS  t26aptzero  (non-matching cov blocks zero, splines flat)"
        PASS=$((PASS+1))
    else
        note "FAIL  t26aptzero -- see logs/t26aptzero.log"
        FAIL=$((FAIL+1))
    fi
else
    note "SKIP  t26aptzero  (no root executable for the numeric assertion)"
fi

# --- 9b. apply_to_subchannel: every type, DetVar, and branch order --------------
# (a) EVERY systematic (splines, covariances, mcstat, norm, flat, norm_to_covariance)
#     restricted to _FD_: the TOTAL fractional covariance must have an exactly-zero
#     ND block. mcstat is not plotted on its own, so this is what covers it.
sed 's|\(<allowlist [^>]*\)>|\1 apply_to_subchannel="_FD_">|' local_test.xml \
  | awk '{print} /FiducialVol_FD/ && !d {print "    <allowlist type=\"flat\" plotname=\"FlatFD\" tag=\"other\" apply_to_subchannel=\"_FD_\">nu_:0.05</allowlist>"; print "    <allowlist type=\"norm_to_covariance\" plotname=\"NormCovFD\" tag=\"other\" apply_to_subchannel=\"_FD_\">nu_:0.03</allowlist>"; d=1}' \
  > local_applyto_fd.xml
COMMON=(-x local_applyto_fd.xml -t "${TAG}aptfd" -n 1 -v 2 --seed 405 --preset fast)
run_test t26bfdprocess process
run_test t26cfdplot    --use-fake-data plot --with-splines --with-covar
if [ -n "$ROOTEXE" ]; then
    if "$ROOTEXE" -l -b -q "$REPO/tests/check_applyto.C(\"${TAG}aptfd_t26cfdplot_PROplot.root\",\"total_frac_cov;total;FD,nu_:0.05;cov;FD,nu_:0.03;cov;FD,Flux1;spline;FD\")" > logs/t26dfdzero.log 2>&1; then
        note "PASS  t26dfdzero  (all-FD scope: total covariance ND block exactly zero)"
        PASS=$((PASS+1))
    else
        note "FAIL  t26dfdzero -- see logs/t26dfdzero.log"
        FAIL=$((FAIL+1))
    fi
fi
# (b) DetVar systematic: the same ND file as CV and as a variation at half the POT
#     (ratio 2 everywhere the section covers), restricted to the ND nue channel via
#     apply_to_subchannel: spline varying only in bins [0,64), flat everywhere else.
awk -v mc="$MCDIR" '
  /<variation_list>/ && !dv {
    print "<DetVarFiles>";
    print "  <DetVarSection treename=\"events/selected\" scale=\"1.0\">";
    print "    <cv filename=\"" mc "/fake_sbn_mc_ND.root\" pot=\"1e+21\"/>";
    print "    <variation name=\"DetVarTest\" filename=\"" mc "/fake_sbn_mc_ND.root\" pot=\"5e+20\"/>";
    print "    <subchannel>nu_ND_nue_intrinsic</subchannel>";
    print "    <subchannel>nu_ND_nue_background</subchannel>";
    print "    <subchannel>nu_ND_nue_fullosc</subchannel>";
    print "    <subchannel>nu_ND_numu_signal</subchannel>";
    print "    <subchannel>nu_ND_numu_background</subchannel>";
    print "  </DetVarSection>";
    print "</DetVarFiles>";
    dv=1 }
  {print}
  /FiducialVol_FD/ && !sy { print "    <allowlist type=\"spline\" name=\"DetVarTest\" plotname=\"DetVarTest\" tag=\"det\" apply_to_subchannel=\"_ND_nue_\"/>"; sy=1 }
' local_applyto.xml > local_applyto_detvar.xml
COMMON=(-x local_applyto_detvar.xml -t "${TAG}aptdv" -n 1 -v 2 --seed 405 --preset fast)
run_test t26edvprocess process
run_test t26fdvplot    --use-fake-data plot --with-splines --with-covar
if [ -n "$ROOTEXE" ]; then
    if "$ROOTEXE" -l -b -q "$REPO/tests/check_applyto.C(\"${TAG}aptdv_t26fdvplot_PROplot.root\",\"DetVarTest;spline;0-64,RPA_CCQE;cov;FD\")" > logs/t26gdvzero.log 2>&1; then
        note "PASS  t26gdvzero  (DetVar systematic scoped to the ND nue channel)"
        PASS=$((PASS+1))
    else
        note "FAIL  t26gdvzero -- see logs/t26gdvzero.log"
        FAIL=$((FAIL+1))
    fi
fi
# (c) Branch order: an incl_systematics="false" branch listed FIRST in a file whose
#     later branches carry systematics (zero-weight, so the physics is unchanged).
#     The friend-tree weight binding used to be decided by that first branch and
#     every later branch then died at fill time; the fit must match t24aptglobal.
awk '/<friend treename="events\/variationTree" \/>/ && !d { print;
       print "    <branch associated_subchannel=\"nu_ND_nue_cosmic\" incl_systematics=\"false\" model_rule=\"0\" additional_weight=\"0.0*mcweight\">";
       print "        <variable>reco_visible_energy</variable>";
       print "        <variable>true_baseline/(1000*true_neutrino_energy)</variable>";
       print "        <variable>true_neutrino_energy</variable>";
       print "        <variable>random_value</variable>";
       print "    </branch>"; d=1; next } {print}' local_applyto.xml > local_applyto_order.xml
COMMON=(-x local_applyto_order.xml -t "${TAG}aptord" -n 1 -v 2 --seed 405 --preset fast)
run_test t26hordprocess process
run_test t26iordglobal  --use-fake-data global
if cmp -s "${TAG}aptord_t26iordglobal_global_fit.txt" "${TAG}apt_t24aptglobal_global_fit.txt"; then
    note "PASS  t26jordsame  (cosmic-first branch order gives the identical global fit)"
    PASS=$((PASS+1))
else
    note "FAIL  t26jordsame  (global fit differs from t24aptglobal)"
    FAIL=$((FAIL+1))
fi
# (d) Escaped characters in a DetVar-inherited branch: tinyxml2 decodes &lt;/&amp; on
#     parse, and the DetVar child XML used to be written back unescaped, so a '<' in a
#     <variable> broke the child parse. Both cuts are no-ops (category is an integer,
#     random_value lies in [0,1)).
sed -e '0,/5\*mcweight\*(category == 0)/s//5*mcweight*(category \&gt; -1 \&amp;\&amp; category \&lt; 1)/' \
    -e '0,/<variable>reco_visible_energy<\/variable>/s//<variable>reco_visible_energy*(random_value \&lt; 2 \&amp;\&amp; random_value \&gt; -1)<\/variable>/' \
    local_applyto_detvar.xml > local_applyto_detvar_esc.xml
COMMON=(-x local_applyto_detvar_esc.xml -t "${TAG}aptesc" -n 1 -v 2 --seed 405 --preset fast)
run_test t26kescprocess process
# (e) One DetVar name in several <DetVarSection>s is ONE systematic: each section gives the
#     response in its own subchannels, and where sections overlap their responses average,
#     weighted by each section's POT-normalised CV. Section A (event-matched, all ND, same
#     file: ratio 1, CV at 5e20 POT = weight 2), B (FD, ratio 4) and C (ND numu only,
#     ratio 4, weight 1) give ND nue 1, ND numu (2*1+1*4)/3 = 2, FD 4. This used to build
#     three same-named parameters, each from the last section's variation file.
dvs_section() {  # <ND|FD> <cv pot> <var pot> <knobval> <event-matched 0|1> <subchannel>...
    local det=$1 cvpot=$2 varpot=$3 knob=$4 match=$5; shift 5
    printf '  <DetVarSection treename="events/selected" scale="1.0"%s>\n' "$([ "$match" = 1 ] && echo ' cv_variation_matching_vars="Run,Subrun,Evt"')"
    printf '    <cv filename="%s/fake_sbn_mc_%s.root" pot="%s"/>\n' "$MCDIR" "$det" "$cvpot"
    printf '    <variation name="DetVarShared" filename="%s/fake_sbn_mc_%s.root" pot="%s" knobval="%s"/>\n' "$MCDIR" "$det" "$varpot" "$knob"
    printf '    <subchannel>%s</subchannel>\n' "$@"
    printf '  </DetVarSection>\n'
}
dvs_xml() {  # <out.xml> <knobval of the FD section>
    local nd="nu_ND_nue_intrinsic nu_ND_nue_background nu_ND_nue_fullosc nu_ND_numu_signal nu_ND_numu_background"
    local blk
    blk="<DetVarFiles>
$(dvs_section ND 5e+20 2.5e+20 +1 1 $nd)
$(dvs_section FD 1e+21 2.5e+20 "$2" 0 ${nd//_ND_/_FD_})
$(dvs_section ND 1e+21 2.5e+20 +1 0 nu_ND_numu_signal nu_ND_numu_background)
</DetVarFiles>"
    awk -v blk="$blk" '/<variation_list>/ && !dv { print blk; dv=1 } {print}
      /FiducialVol_FD/ && !sy { print "    <allowlist type=\"spline\" name=\"DetVarShared\" plotname=\"DetVarShared\" tag=\"det\"/>"; sy=1 }' \
      local_applyto.xml > "$1"
}
dvs_xml local_detvar_shared.xml +1
dvs_xml local_detvar_shared_knobs.xml -1
COMMON=(-x local_detvar_shared.xml -t "${TAG}dvs" -n 1 -v 2 --seed 405 --preset fast)
run_test t26ldvsprocess process
run_test t26mdvsplot    --use-fake-data plot --with-splines
if [ -n "$ROOTEXE" ]; then
    if "$ROOTEXE" -l -b -q "$REPO/tests/check_spline_response.C(\"${TAG}dvs_t26mdvsplot_PROplot.root\",\"DetVarShared;0-48;1,DetVarShared;64-132;2,DetVarShared;166-214;4,DetVarShared;230-298;4\")" > logs/t26ndvsresp.log 2>&1; then
        note "PASS  t26ndvsresp  (shared DetVar name: per-section responses, CV-weighted overlap)"
        PASS=$((PASS+1))
    else
        note "FAIL  t26ndvsresp -- see logs/t26ndvsresp.log"
        FAIL=$((FAIL+1))
    fi
fi
# ...and a shared name must carry the same knob values in every section.
COMMON=(-x local_detvar_shared_knobs.xml -t "${TAG}dvsk" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t26odvsknobs process
COMMON=("${SAVED_COMMON[@]}")

# --- 10. regex wildcards (patterns are unanchored ECMAScript regexes) ---------
# Plain substrings keep their old meaning (every test above covers that); here
# a genuine regex alternation must be accepted end-to-end. NAME:percent splits
# on the LAST colon, so regex constructs containing ':' survive too.
sed 's#>nu_ND_numu:0.02<#>nu_(ND|FD)_numu:0.02<#' local_test.xml > local_regex.xml
SAVED_COMMON=("${COMMON[@]}")
COMMON=(-x local_regex.xml -t "${TAG}rgx" -n 1 -v 2 --seed 405 --preset fast)
run_test t27regexprocess process
run_test t28regexglobal --use-fake-data global
# An invalid regex must be refused loudly (CompilePattern fatal)...
sed 's#>nu_ND:0.01<#>*bad:0.01<#' local_test.xml > local_regex_bad.xml
COMMON=(-x local_regex_bad.xml -t "${TAG}rgxbad" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t29badregex   process
# ...and so must a valid regex that matches no subchannel (zero-match fatal).
sed 's#>nu_ND:0.01<#>^nomatch$:0.01<#' local_test.xml > local_regex_none.xml
COMMON=(-x local_regex_none.xml -t "${TAG}rgxnone" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t30nomatch    process
COMMON=("${SAVED_COMMON[@]}")

# --- 11. LBL 3nu models (matter + vacuum) -------------------------------------
# Matter needs per-event L and E <parameter>s, so its XML replaces the L/E
# variable with a true-baseline one (hash changes -> own tag + process). The
# L/E and E binnings are cut down hard: the model grid is n_L x n_E GLOBAL bins
# x 10 components x every variable's reco bins, which OOMs at the base 200x20.
# Vacuum's single signed L/E swaps only the model block (not hashed) and reuses
# the t00 caches. Binaries predating the vacuum tag fail t31c by design.
sed -e 's|<bins unit="True L/E \[km/GeV\]" min="0" max="2.5" nbins="200" plot="false"/>|<bins unit="True Baseline [km]" min="0" max="1" nbins="4" plot="false"/>|' \
    -e 's|<bins unit="True Neutrino Energy \[GeV\]" min="0" max="3" nbins="20" />|<bins unit="True Neutrino Energy [GeV]" min="0" max="3" nbins="5" />|' \
    -e 's|<variable>true_baseline/(1000\*true_neutrino_energy)</variable>|<variable>true_baseline/1000</variable>|' \
    -e 's|<model tag="nueapp">|<model tag="LBL_3nu-matter_angles">|' \
    -e 's|<parameter name="L/E" variable_index="1"/>|<parameter name="L" variable_index="1"/><parameter name="E" variable_index="2"/>|' \
    local_test.xml > local_lbl_matter.xml
sed 's|tag="LBL_3nu-matter_angles"|tag="LBL_3nu-matter_angles" density="3" electron_fraction="0.5" n_newton="0"|' local_lbl_matter.xml > local_lbl_explicit.xml
sed 's|<model tag="nueapp">|<model tag="LBL_3nu-vacuum_angles">|' local_test.xml > local_lbl_vacuum.xml
sed -e 's|<model tag="nueapp">|<model tag="LBL_3nu-matter_angles" baseline="1300">|' \
    -e 's|<parameter name="L/E" variable_index="1"/>|<parameter name="E" variable_index="2"/>|' \
    local_test.xml > local_lbl_eonly.xml
sed 's|<model tag="nueapp">|<model tag="nueapp" density="3">|'    local_test.xml > local_lbl_sblopt.xml
COMMON=(-x local_lbl_matter.xml -t "${TAG}lbl" -n 1 -v 2 --seed 405 --preset fast)
run_test t31lblprocess process
run_test t31almatter   --use-fake-data global
COMMON=(-x local_lbl_explicit.xml -t "${TAG}lbl" -n 1 -v 2 --seed 405 --preset fast)
run_test t31blexplicit --use-fake-data global
# Explicit legacy-default attributes must be bitwise identical to no attributes.
if cmp -s "${TAG}lbl_t31almatter_global_fit.txt" "${TAG}lbl_t31blexplicit_global_fit.txt"; then
    note "PASS  t31dlbldefault  (explicit default attributes bitwise-identical)"
    PASS=$((PASS+1))
else
    note "FAIL  t31dlbldefault  (explicit LBL defaults changed the fit)"
    FAIL=$((FAIL+1))
fi
COMMON=(-x local_lbl_vacuum.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t31clvacuum   --use-fake-data global
# E-only + baseline= (fixed-baseline mode, 1D grid; also reuses the t00 caches).
COMMON=(-x local_lbl_eonly.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t31eleonly    --use-fake-data global
# Model options on a non-LBL tag must be refused loudly.
COMMON=(-x local_lbl_sblopt.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t32lbadopt  --use-fake-data global
COMMON=("${SAVED_COMMON[@]}")

# --- 12. template model: shared subchannels= parameter + default= -------------
# The <model> block is not hashed, so every variant reuses the t00 caches. One
# subchannels= regex drives several subchannels with a single scale (the use
# case: one signal strength over nu+nubar); here "mu" floats the ND and FD nue
# fullosc templates together, against the legacy form (one exact-name parameter
# per subchannel). With EVERY parameter pinned (--fix at --inject-cv /
# --inject-systs-cv) a global fit is one chi2 evaluation, and the two forms at
# the same scale are the same prediction, so their chi2 must agree; unpinned,
# the shared fit must recover the injected mu. Binaries predating subchannels=
# fail t33*.
tmpl_xml() {  # <out.xml> <model tag> <parameter element>...
    local out=$1 tag=$2; shift 2
    awk -v tag="$tag" -v p="$(printf '    %s\n' "$@")" '
        /<model tag="nueapp">/ { print "<model tag=\"" tag "\">"; print p; skip=1; next }
        skip { if (/<\/model>/) { print; skip=0 } next }
        { print }' local_test.xml > "$out"
}
TSEP=('<parameter name="nu_ND_nue_fullosc" min="0" max="1"/>' '<parameter name="nu_FD_nue_fullosc" min="0" max="1"/>')
TSH='<parameter name="mu" subchannels="^nu_(ND|FD)_nue_fullosc$" min="0" max="1" default="0"/>'
tmpl_xml local_tmpl_sep.xml      template "${TSEP[@]}"
tmpl_xml local_tmpl_shared.xml   template "$TSH"
tmpl_xml local_tmpl_grad.xml     template '<parameter name="mu" subchannels="^nu_(ND|FD)_nue_fullosc$" min="0.045" max="0.055" default="0.05"/>'
tmpl_xml local_tmpl_none.xml     template '<parameter name="mu" subchannels="^nu_(ND|FD)_nue_nomatch$" min="0" max="1"/>'
tmpl_xml local_tmpl_twice.xml    template "$TSH" "${TSEP[0]}"
tmpl_xml local_tmpl_baddef.xml   template '<parameter name="mu" subchannels="fullosc" min="0" max="1" default="2"/>'
tmpl_xml local_tmpl_nontmpl.xml  nueapp   '<parameter name="L/E" variable_index="1" subchannels="fullosc"/>'

# global_chi2 <test name>: the INFO-level best-fit chi2 from the test's file log.
global_chi2() { sed -n 's/.*Global Best Fit chi^2: *\([-+0-9.eE]*\).*/\1/p' "logs/$1.full.log" | tail -n 1; }
chi2_equal() {  # <check name> <test A> <test B> <what is compared>
    local a b; a=$(global_chi2 "$2"); b=$(global_chi2 "$3")
    if [ -n "$a" ] && [ -n "$b" ] && awk -v a="$a" -v b="$b" 'BEGIN { d=a-b; if (d<0) d=-d; m=(a<0?-a:a); exit !(d <= 1e-5*(m>1?m:1)) }'; then
        note "PASS  $1  ($4, all pinned, chi2: $a vs $b)"
        PASS=$((PASS+1))
    else
        note "FAIL  $1  ($4 pinned chi2 differ: '$a' vs '$b')"
        FAIL=$((FAIL+1))
    fi
}
# grad_norm_check <check name> <log>: the analytic gradient against central-full by the
# scale-free per-point error |g - g_ref| / |g_ref|, averaged over points (scale-test
# gradcheck's mean_norm_rel). The per-component mean_rel blows up wherever one reference
# component is near zero (e.g. a spline whose gradient vanishes at some draws), while
# this one only grows when the gradient is off: the linearised modes, which drop a real
# term, sit at ~0.15-0.2; the analytic gradient at ~0.005-0.015.
grad_norm_check() {
    local name="$1" log="$2" r
    r=$(sed -n 's/.*\[GRADCHECK\] mode=analytic .*mean_norm_rel=\([-+0-9.eE]*\).*/\1/p' "$log" | tail -n 1)
    if [ -n "$r" ] && awk -v r="$r" 'BEGIN { exit !(r < 0.05) }' && ! grep -q "falling back" "$log"; then
        note "PASS  $name  (analytic vs central-full mean_norm_rel $r)"
        PASS=$((PASS+1))
    else
        note "FAIL  $name  (analytic vs central-full mean_norm_rel '$r', want < 0.05 and no fallback)"
        FAIL=$((FAIL+1))
    fi
}
SEPNAMES=(nu_ND_nue_fullosc nu_FD_nue_fullosc)
SPLINES=(CrossSection1 CrossSection2 CrossSection3 CrossSection4 DetSys1 DetSys2 DetSys3
         Flux1 Flux2 Flux3 FiducialVol_FD FluxNorm_FD FiducialVol_ND FluxNorm_ND)
SPLINE_CV=(--inject-systs-cv CrossSection1 0.7 CrossSection2 -1.1 DetSys1 0.4 Flux2 -0.3 FluxNorm_ND 0.9)
COMMON=(-x local_tmpl_sep.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t33atmplsep02    -l logs/t33atmplsep02.full.log -w 3 --use-fake-data --fix "${SEPNAMES[@]}" "${SPLINES[@]}" "${SPLINE_CV[@]}" \
    -i nu_ND_nue_fullosc 0.05 nu_FD_nue_fullosc 0.05 --inject-cv nu_ND_nue_fullosc 0.02 nu_FD_nue_fullosc 0.02 global
run_test t33ctmplsep08    -l logs/t33ctmplsep08.full.log -w 3 --use-fake-data --fix "${SEPNAMES[@]}" "${SPLINES[@]}" "${SPLINE_CV[@]}" \
    -i nu_ND_nue_fullosc 0.05 nu_FD_nue_fullosc 0.05 --inject-cv nu_ND_nue_fullosc 0.8 nu_FD_nue_fullosc 0.8 global
COMMON=(-x local_tmpl_shared.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t33btmplshared02 -l logs/t33btmplshared02.full.log -w 3 --use-fake-data --fix mu "${SPLINES[@]}" "${SPLINE_CV[@]}" \
    -i mu 0.05 --inject-cv mu 0.02 global
run_test t33dtmplshared08 -l logs/t33dtmplshared08.full.log -w 3 --use-fake-data --fix mu "${SPLINES[@]}" "${SPLINE_CV[@]}" \
    -i mu 0.05 --inject-cv mu 0.8 global
chi2_equal t33etmplequal02 t33atmplsep02 t33btmplshared02 "shared vs separate"
chi2_equal t33ftmplequal08 t33ctmplsep08 t33dtmplshared08 "shared vs separate"
run_test t33gtmplrecover  --use-fake-data -i mu 0.05 global
mu_fit=$(sed -n 's/^mu : *//p' "${TAG}_t33gtmplrecover_global_fit.txt" 2>/dev/null)
if [ -n "$mu_fit" ] && awk -v m="$mu_fit" 'BEGIN { d=m-0.05; if (d<0) d=-d; exit !(d < 1e-3) }'; then
    note "PASS  t33htmplmu  (shared mu recovered: $mu_fit, injected 0.05)"
    PASS=$((PASS+1))
else
    note "FAIL  t33htmplmu  (shared mu not recovered: '$mu_fit', injected 0.05)"
    FAIL=$((FAIL+1))
fi
# gradcheck draws mu uniformly in [min,max] around an Asimov at default=: keep the box
# tight, since the fullosc template is so large that a wide box puts every point at a
# chi2 where the float central-FD reference itself is noise.
COMMON=(-x local_tmpl_grad.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t33itmplgrad     -l logs/t33itmplgrad.full.log -w 3 --use-fake-data scale-test --tests gradcheck -N 200
grad_norm_check t33itmplgradrel logs/t33itmplgrad.full.log
# Refused: zero-match pattern, a subchannel claimed twice, default= outside [min,max],
# and subchannels= on a non-template model.
COMMON=(-x local_tmpl_none.xml    -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t33jtmplnomatch  --use-fake-data global
COMMON=(-x local_tmpl_twice.xml   -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t33ktmpltwice    --use-fake-data global
COMMON=(-x local_tmpl_baddef.xml  -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t33ltmplbaddef   --use-fake-data global
COMMON=(-x local_tmpl_nontmpl.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t33mtmplnontmpl  --use-fake-data global
COMMON=("${SAVED_COMMON[@]}")

# --- 13. 3+1 FC: three physics parameters, two of them axes -------------------
# The appearance parameterisation (dmsq, sinsq2thmue, xi) with the fake sample
# routed through the 3+1 rules: fullosc -> mue (2), numu signal -> mumu (1),
# nue intrinsic -> ee (3). model_rule is hashed, so this config has its own
# process step. Keep xhi <= 0.3: the unitarity constraint sqrt(s)*cosh(xi) < 1
# walls off larger sinsq2thmue. AFC needs an explicit treatment of the
# non-axis xi: without one it is refused, with --fix xi it runs the xi slice.
sed 's|<model tag="nueapp">|<model tag="SBL_3+1_sinsq2thmue">|' local_test.xml | awk '
  /associated_subchannel/ { r = /_nue_fullosc"/ ? 2 : /_numu_signal"/ ? 1 : /_nue_intrinsic"/ ? 3 : -1 }
  /model_rule/ && r >= 0 { sub(/"[0-9]+"/, "\"" r "\"") } { print }' > local_3p1.xml
AX3=(--xvar sinsq2thmue --yvar dmsq --xlo 1e-4 --xhi 0.3 --ylo 1e-2 --yhi 1e2)
AFC3=(fc-adaptive --throws 2 --prepass-amr-initial 3 3 --prepass-amr-levels 1
      --p-thresh 0.33 --baseline-level 1 "${AX3[@]}")
COMMON=(-x local_3p1.xml -t "${TAG}3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t50p3process process
run_test t51p3fc      --use-fake-data -i dmsq 1 sinsq2thmue 0.01 fc -u 2
expect_fail t52p3afcpin --use-fake-data "${AFC3[@]}" --mode build-mesh
run_test_tag t53p3afcmesh   t53p3afc --use-fake-data --fix xi "${AFC3[@]}" --mode build-mesh
run_test_tag t53p3afcbank   t53p3afc --use-fake-data --fix xi "${AFC3[@]}" --mode init-bank --n-pe-min 1 --n-pe-max 1
run_test_tag t53p3afcasimov t53p3afc --use-fake-data --fix xi "${AFC3[@]}" --mode asimov
run_test_tag t53p3afcbrazil t53p3afc --use-fake-data --fix xi "${AFC3[@]}" --mode brazil --n-brazil-throws 2
# Profile FC (xi profiled at the tested point): toy truth from the data's
# conditional best fit (+ the observed statistic for --pval), and from -i.
run_test t54p3fcprof    --use-fake-data -i dmsq 1 sinsq2thmue 0.01 fc -u 2 --profile-params xi --profile-truth data --pval
run_test t55p3fcprofinj --use-fake-data -i dmsq 1 sinsq2thmue 0.01 xi 0.3 fc -u 2 --profile-params xi --profile-truth inject
# A --fix'd parameter cannot be profiled: --profile-params must then fall back to
# the plain FC, bitwise.
run_test t56afcfixxi     --use-fake-data --fix xi -i dmsq 1 sinsq2thmue 0.01 fc -u 2
run_test t56bfcfixxiprof --use-fake-data --fix xi -i dmsq 1 sinsq2thmue 0.01 fc -u 2 --profile-params xi
if cmp -s "${TAG}3p1_t56afcfixxi_FC.csv" "${TAG}3p1_t56bfcfixxiprof_FC.csv"; then
    note "PASS  t56cfcfixsame  (--profile-params of a --fix'd parameter gives the plain FC)"
    PASS=$((PASS+1))
else
    note "FAIL  t56cfcfixsame  (--fix xi FC changed when xi is also listed in --profile-params)"
    FAIL=$((FAIL+1))
fi
# Adaptive profile FC: xi profiled, each cell's toys at the conditional best fit
# to the fake data. The bank is tied to that dataset, so asimov on other data
# (a different -i) must be refused.
AFC3P=("${AFC3[@]}" --profile-params xi)
run_test_tag t57p3afcpmesh   t57p3afcp --use-fake-data "${AFC3P[@]}" --mode build-mesh
run_test_tag t57p3afcpbank   t57p3afcp --use-fake-data "${AFC3P[@]}" --mode init-bank --n-pe-min 1 --n-pe-max 1
run_test_tag t57p3afcpasimov t57p3afcp --use-fake-data "${AFC3P[@]}" --mode asimov
run_test_tag t57p3afcpbrazil t57p3afcp --use-fake-data "${AFC3P[@]}" --mode brazil --n-brazil-throws 2
expect_fail_tag t58p3afcpfp t57p3afcp --use-fake-data -i dmsq 1 sinsq2thmue 0.01 "${AFC3P[@]}" --mode asimov
COMMON=("${SAVED_COMMON[@]}")

# --- 14. Statistical overlap between analyses (overlap_matching_vars) ----------
# nueB is the (oscillating) nue channel again at half weight, from the same MC
# entries, so it carries no information nue lacks: with the overlap declared, the
# stat-only Asimov surface must equal the plain config's exactly. The key adds
# category so an offbeam entry never matches a beam entry with the same Run/Subrun/Evt.
# Overlap is neyman-only and the default metric is CNP, so every run here passes -c neyman,
# process included (every subcommand builds the data and a metric). t68 too: the t69
# closure compares its surface with t65's.
awk '
    /<channel name="nue"/ { inb=1; blk="" }
    inb { blk = blk $0 "\n"; if ($0 ~ /<\/channel>/) { printf "%s", blk; b=blk; gsub(/name="nue"/, "name=\"nueB\"", b); printf "%s", b; inb=0 }; next }
    /<MCFile / { sub(/>$/, " overlap_matching_vars=\"Run,Subrun,Evt,category\">") }
    /<branch/ { inbr=1; br="" }
    inbr { br = br $0 "\n"; if ($0 ~ /<\/branch>/) { printf "%s", br; if (br ~ /_nue_/) { c=br; gsub(/_nue_/, "_nueB_", c); sub(/additional_weight *= *"/, "&0.5*(", c); sub(/0\.5\*\([^"]*/, "&)", c); printf "%s", c }; inbr=0 }; next }
    { print }' local_test.xml > local_overlap.xml
sed 's| overlap_matching_vars="Run,Subrun,Evt,category"||' local_overlap.xml > local_overlap_none.xml
SAVED_COMMON=("${COMMON[@]}")
COMMON=(-x local_overlap.xml -t "${TAG}ov" -n 1 -v 2 --seed 405 --preset fast)
run_test t60ovprocess -c neyman process
run_test t61ovglobal  --use-fake-data -c neyman global
run_test t62ovpe      --use-fake-data -c neyman --pseudo-experiment global
run_test t63ovfc      --use-fake-data -c neyman -i dmsq 1 sinsq2thme 0.01 fc -u 2
expect_fail t64ovcnp  --use-fake-data -c CNP global
run_test t65ovsurf    --use-fake-data -c neyman --statonly surface -g 4 "${AXES[@]}"
AFCOV=(-c neyman fc-adaptive --throws 2 --prepass-amr-initial 3 3 --prepass-amr-levels 1
       --p-thresh 0.33 --baseline-level 1 "${AXES[@]}")
run_test_tag t66ovafcmesh   t66ovafc --use-fake-data "${AFCOV[@]}" --mode build-mesh
run_test_tag t66ovafcbank   t66ovafc --use-fake-data "${AFCOV[@]}" --mode init-bank --n-pe-min 1 --n-pe-max 1
run_test_tag t66ovafcbrazil t66ovafc --use-fake-data "${AFCOV[@]}" --mode brazil --n-brazil-throws 2
COMMON=(-x local_overlap_none.xml -t "${TAG}ovn" -n 1 -v 2 --seed 405 --preset fast)
run_test t67ovnsurf   --use-fake-data -c neyman --statonly surface -g 4 "${AXES[@]}"
COMMON=("${SAVED_COMMON[@]}")
run_test t68asurf     --use-fake-data -c neyman --statonly surface -g 4 "${AXES[@]}"
# A+B with the overlap matches A alone (float noise); without it, it does not.
surf_match() {
    awk 'FNR==1{f++} FNR>10{k=$1"_"$2; v[f,k]=$3; keys[k]=1}
         END{bad=0; for(k in keys){d=v[1,k]-v[2,k]; if(d<0)d=-d; if(d > 1e-4 + 1e-3*v[1,k]) bad++} exit bad>0}' "$1" "$2"
}
if surf_match "${TAG}_t68asurf_statonly_surface.txt" "${TAG}ov_t65ovsurf_statonly_surface.txt" \
   && ! surf_match "${TAG}_t68asurf_statonly_surface.txt" "${TAG}ovn_t67ovnsurf_statonly_surface.txt"; then
    note "PASS  t69ovclosure  (overlap A+B surface equals A alone; ignoring the overlap does not)"
    PASS=$((PASS+1))
else
    note "FAIL  t69ovclosure  (A+B with overlap differs from A alone, or ignoring it does not)"
    FAIL=$((FAIL+1))
fi

# --- 15. LBL 3+1 vacuum model --------------------------------------------------
# LBL_3+1-vacuum_angles with the fake sample routed through its active-flavour
# columns (fullosc -> Pmue 4, numu signal -> Pmumu 5, nue intrinsic -> Pee 1).
# model_rule is hashed, so this config has its own process step; the E-only and
# 3nu variants change only the (unhashed) model block and reuse it. At the
# sample's L/E < 2.5 km/GeV the 3nu block is flat, and theta_34 and the sterile
# phases need NC events or a long baseline, so the L/E tests pin them.
# Binaries predating LBL_3+1-vacuum_angles fail t70-t74 by design.
sed 's|<model tag="nueapp">|<model tag="LBL_3+1-vacuum_angles">|' local_test.xml | awk '
  /associated_subchannel/ { r = /_nue_fullosc"/ ? 4 : /_numu_signal"/ ? 5 : /_nue_intrinsic"/ ? 1 : -1 }
  /model_rule/ && r >= 0 { sub(/"[0-9]+"/, "\"" r "\"") } { print }' > local_lbl3p1.xml
lbl_eonly_xml() {  # <out.xml> <model attributes>: E-only at a fixed 1300 km
    sed -e "s|<model tag=\"LBL_3+1-vacuum_angles\">|<model $2>|" \
        -e 's|<parameter name="L/E" variable_index="1"/>|<parameter name="E" variable_index="2"/>|' local_lbl3p1.xml > "$1"
}
lbl_eonly_xml local_lbl3p1_eonly.xml  'tag="LBL_3+1-vacuum_angles" baseline="1300"'
lbl_eonly_xml local_lbl3p1_eonly0.xml 'tag="LBL_3+1-vacuum_angles" baseline="1300" bin_average="0"'
lbl_eonly_xml local_lbl3nu_eonly.xml  'tag="LBL_3nu-vacuum_angles" baseline="1300"'
NU3=(dmsq_21 dmsq_31 sinsqt12 sinsqt13 sinsqt23 delta_CP)
FLAT=(sinsqt34 delta_14 delta_24)
COMMON=(-x local_lbl3p1.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t70l3p1process process
# Asimov at a sterile point. dmsq_41 is physics parameter 0, so the harmonic
# seed scan runs over it and lifts the fit out of the wrong Delta m^2 basin.
run_test t71al3p1asimov --fix "${NU3[@]}" "${FLAT[@]}" -i dmsq_41 2 sinsqt14 0.03 sinsqt24 0.05 global
fit_val() { sed -n "s/^$2 : *//p" "${TAG}l3p1_$1_global_fit.txt" 2>/dev/null; }
dm_fit=$(fit_val t71al3p1asimov dmsq_41); s24_fit=$(fit_val t71al3p1asimov sinsqt24)
if [ -n "$dm_fit" ] && [ -n "$s24_fit" ] && awk -v d="$dm_fit" -v s="$s24_fit" \
        'BEGIN { a=d-0.30103; b=s+1.30103; exit !(a*a < 1e-4 && b*b < 4e-4) }'; then
    note "PASS  t71bl3p1recover  (log10 dmsq_41 $dm_fit, log10 sinsqt24 $s24_fit; injected 0.301, -1.301)"
    PASS=$((PASS+1))
else
    note "FAIL  t71bl3p1recover  (sterile point not recovered: log10 dmsq_41 '$dm_fit', log10 sinsqt24 '$s24_fit')"
    FAIL=$((FAIL+1))
fi
run_test t72al3p1grad -l logs/t72al3p1grad.full.log -w 3 --use-fake-data --fix "${NU3[@]}" "${FLAT[@]}" \
    scale-test --tests gradcheck -N 200
grad_rel=$(sed -n 's/.*\[GRADCHECK\] mode=analytic .*mean_rel=\([-+0-9.eE]*\).*/\1/p' logs/t72al3p1grad.full.log | tail -n 1)
if [ -n "$grad_rel" ] && awk -v r="$grad_rel" 'BEGIN { exit !(r < 0.2) }'; then
    note "PASS  t72bl3p1gradrel  (analytic vs central-full mean_rel $grad_rel)"
    PASS=$((PASS+1))
else
    note "FAIL  t72bl3p1gradrel  (analytic vs central-full mean_rel '$grad_rel', want < 0.2)"
    FAIL=$((FAIL+1))
fi
# E-only at 1300 km with truth-bin averaging: the sterile block and the
# atmospheric parameters float.
COMMON=(-x local_lbl3p1_eonly.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t73l3p1eonly --use-fake-data --fix dmsq_21 sinsqt12 "${FLAT[@]}" global
# Every parameter pinned: at zero sterile mixing (default 1e-8) and midpoint
# sampling the 3+1 model is the 3nu vacuum model, here with large 3nu
# oscillations (pinned NO point vs IO data at 1300 km).
PIN=(--use-fake-data "${SPLINE_CV[@]}"
     --inject-cv dmsq_21 7.5e-5 dmsq_31 2.5e-3 sinsqt12 0.3 sinsqt13 0.022 sinsqt23 0.55 delta_CP 1.2
     -i dmsq_21 7.4e-5 dmsq_31 -2.45e-3 sinsqt12 0.31 sinsqt13 0.022 sinsqt23 0.45 delta_CP -1.6)
COMMON=(-x local_lbl3nu_eonly.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t74al3nupin -l logs/t74al3nupin.full.log -w 3 "${PIN[@]}" --fix "${NU3[@]}" "${SPLINES[@]}" global
COMMON=(-x local_lbl3p1_eonly0.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t74bl3p1pin -l logs/t74bl3p1pin.full.log -w 3 "${PIN[@]}" \
    --fix "${NU3[@]}" dmsq_41 sinsqt14 sinsqt24 "${FLAT[@]}" "${SPLINES[@]}" global
chi2_equal t74cl3p1equal t74al3nupin t74bl3p1pin "3nu vacuum vs 3+1 at zero sterile mixing"
COMMON=("${SAVED_COMMON[@]}")


# --- 16. Physics priors, carried-only variables --------------------------------
# <model><prior>: a Gaussian on a physics parameter's physical value (|value|
# with abs="true"). The <model> block is not hashed, so the variants reuse the
# t70 (LBL) and t00 (SBL) caches. With the data equal to the pinned prediction
# the chi2 is the prior term alone: |-2.4e-3| vs 2.5e-3 +- 5e-4 is 0.04 with
# abs, 96.04 signed; the LBL derived quantity dmsq_32 = dmsq_31 - dmsq_21 gives
# |-2.474e-3| -> 0.002704; 10^log10(2) vs 1 +- 0.2 on SBL dmsq is 25.
prior_xml() {  # <in.xml> <out.xml> <model open tag> <prior element>
    sed "s|$3|&\n    $4|" "$1" > "$2"
}
LBLOPEN='<model tag="LBL_3nu-vacuum_angles" baseline="1300">'
prior_xml local_lbl3nu_eonly.xml local_prior_abs.xml    "$LBLOPEN" '<prior name="dmsq_31" center="0.0025" sigma="0.0005" abs="true"/>'
prior_xml local_lbl3nu_eonly.xml local_prior_signed.xml "$LBLOPEN" '<prior name="dmsq_31" center="0.0025" sigma="0.0005"/>'
prior_xml local_lbl3nu_eonly.xml local_prior_d32.xml    "$LBLOPEN" '<prior name="dmsq_32" center="0.0025" sigma="0.0005" abs="true"/>'
prior_xml local_lbl3nu_eonly.xml local_prior_badname.xml "$LBLOPEN" '<prior name="dmsq_41" center="1" sigma="1"/>'
prior_xml local_test.xml local_prior_log.xml '<model tag="nueapp">' '<prior name="dmsq" center="1.0" sigma="0.2"/>'
prior_chi2() {  # <check> <test> <expected chi2>
    local c; c=$(global_chi2 "$2")
    if [ -n "$c" ] && awk -v c="$c" -v e="$3" 'BEGIN { d=c-e; if (d<0) d=-d; exit !(d <= 1e-5 + 1e-4*e) }'; then
        note "PASS  $1  (pinned chi2 = prior term: $c, expected $3)"
        PASS=$((PASS+1))
    else
        note "FAIL  $1  (pinned chi2 '$c', expected the prior term $3)"
        FAIL=$((FAIL+1))
    fi
}
IO3=(dmsq_21 7.4e-5 dmsq_31 -2.4e-3 sinsqt12 0.31 sinsqt13 0.022 sinsqt23 0.45 delta_CP -1.6)
PINP=(--use-fake-data -i "${IO3[@]}" --inject-cv "${IO3[@]}" --fix "${NU3[@]}" "${SPLINES[@]}")
COMMON=(-x local_prior_abs.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t75apriorabs -l logs/t75apriorabs.full.log -w 3 "${PINP[@]}" global
prior_chi2 t75bpriorabschi2 t75apriorabs 0.04
COMMON=(-x local_prior_signed.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t75cpriorsigned -l logs/t75cpriorsigned.full.log -w 3 "${PINP[@]}" global
prior_chi2 t75dpriorsignedchi2 t75cpriorsigned 96.04
COMMON=(-x local_prior_d32.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
run_test t75gpriord32 -l logs/t75gpriord32.full.log -w 3 "${PINP[@]}" global
prior_chi2 t75hpriord32chi2 t75gpriord32 0.002704
COMMON=(-x local_prior_log.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t75epriorlog -l logs/t75epriorlog.full.log -w 3 --use-fake-data -i dmsq 2 sinsq2thme 0.01 \
    --inject-cv dmsq 2 sinsq2thme 0.01 --fix dmsq sinsq2thme "${SPLINES[@]}" global
prior_chi2 t75fpriorlogchi2 t75epriorlog 25
# FC toys re-observe the prior about their truth; fc_meta records it, so --reuse
# without the prior is refused. A prior on a non-parameter is refused.
COMMON=(-x local_prior_abs.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
FCP=(--use-fake-data -i "${IO3[@]}" --fix dmsq_21 sinsqt12 sinsqt13 sinsqt23 delta_CP)
run_test t76apriorfc "${FCP[@]}" fc -u 2
COMMON=(-x local_lbl3nu_eonly.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
expect_fail_tag t76bpriorreuse t76apriorfc "${FCP[@]}" fc --reuse
COMMON=(-x local_prior_badname.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t76cpriorbadname --use-fake-data global
# plot="false" variables are carried along only: process stores no pre-binned
# matrices with them, so plotting the L/E variable on the t00 cache is refused.
sed 's| plot="false"||' local_test.xml > local_plot_le.xml
COMMON=(-x local_plot_le.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t77plotcarried --use-fake-data global
COMMON=("${SAVED_COMMON[@]}")

# --- 17. Pearson analytic gradient ---------------------------------------------
# Pearson's prediction-valued stat variance is differentiated in closed form: the
# analytic mode must track central-full (the lin modes, which drop that term, are
# off by ~1e3) and must not have fallen back to finite differences.
grad_rel_check() {
    local name="$1" log="$2" r
    r=$(sed -n 's/.*\[GRADCHECK\] mode=analytic .*mean_rel=\([-+0-9.eE]*\).*/\1/p' "$log" | tail -n 1)
    if [ -n "$r" ] && awk -v r="$r" 'BEGIN { exit !(r < 0.2) }' && ! grep -q "falling back" "$log"; then
        note "PASS  $name  (analytic vs central-full mean_rel $r)"
        PASS=$((PASS+1))
    else
        note "FAIL  $name  (analytic vs central-full mean_rel '$r', want < 0.2 and no fallback)"
        FAIL=$((FAIL+1))
    fi
}
run_test t78apearsongrad -l logs/t78apearsongrad.full.log -w 3 --use-fake-data -c pearson \
    scale-test --tests gradcheck -N 200
grad_rel_check t78bpearsongradrel logs/t78apearsongrad.full.log
run_test t78cpearsonshgrad -l logs/t78cpearsonshgrad.full.log -w 3 --use-fake-data -c pearson --shapeonly \
    scale-test --tests gradcheck -N 200
grad_norm_check t78dpearsonshgradrel logs/t78cpearsonshgrad.full.log

# --- 18. Preconditioned L-BFGS-B descents (fit option precondition) -----------
# LBL raw-unit parameters (dmsq_31 in eV^2, linear sin^2) have chi2 curvatures
# ~10 orders of magnitude apart: unscaled descents stop partway down the valley.
# Same pseudo-experiment, preconditioning off vs auto (on for LBL): auto must
# reach a clearly lower minimum. SBN with it forced on (shape-only exercises the
# Gauss-Newton rescale chain rule) is a smoke test; a bad value is refused.
COMMON=(-x local_lbl3p1_eonly.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset grad-fast)
PCP=(--pseudo-experiment -i dmsq_31 2.45e-3 sinsqt23 0.55 sinsqt13 0.022 dmsq_41 1 sinsqt24 0.02
     --fix dmsq_21 sinsqt12 delta_CP sinsqt14 "${FLAT[@]}")
run_test t79aprecondoff -l logs/t79aprecondoff.full.log -w 3 "${PCP[@]}" --fit-options precondition 0 global
run_test t79bprecondauto -l logs/t79bprecondauto.full.log -w 3 "${PCP[@]}" global
c_off=$(global_chi2 t79aprecondoff); c_on=$(global_chi2 t79bprecondauto)
if [ -n "$c_off" ] && [ -n "$c_on" ] && awk -v a="$c_off" -v b="$c_on" 'BEGIN { exit !(b < a - 0.1) }' \
        && grep -q "descents are preconditioned" logs/t79bprecondauto.full.log; then
    note "PASS  t79cprecondbetter  (chi2 $c_on preconditioned vs $c_off unscaled)"
    PASS=$((PASS+1))
else
    note "FAIL  t79cprecondbetter  (preconditioned chi2 '$c_on' not below unscaled '$c_off' - 0.1, or not preconditioned)"
    FAIL=$((FAIL+1))
fi
expect_fail t79dprecondbad --pseudo-experiment --fit-options precondition 2 global
COMMON=("${SAVED_COMMON[@]}")
run_test t79eprecondsbn --use-fake-data -i dmsq 1 sinsq2thme 0.02 --shapeonly --fit-options precondition 1 global

# --- 19. ln det M (--lndet) and the frozen covariance (--frozen-cov) -----------
# Exact: pearson with no covariance systematics and one template scale k on every
# subchannel, pinned at k = 2 (default=2, --fix) against Asimov data at k = 1, with
# the reference at k = 1. Then M = diag(k mu), so
#   ln det M(2) - ln det M(1) = N ln 2  (N = bins in the sum, every mu > 0 here)
#   chi2 with M frozen at k = 1 = 2 x the dynamic chi2,
# and with the reference at the tested point the ln det term is 0.
tmpl_xml local_tmpl_all.xml template '<parameter name="mu" subchannels="." min="0.1" max="5" default="2"/>'
COMMON=(-x local_tmpl_all.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast -c pearson
        --exclude-systs MCStat RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES)
LDP=(--use-fake-data -i mu 1 --fix mu "${SPLINES[@]}")
run_test t80acovdyn    -l logs/t80acovdyn.full.log -w 3 "${LDP[@]}" global
run_test t80bcovlndet  -l logs/t80bcovlndet.full.log -w 3 "${LDP[@]}" --lndet --cov-reference mu 1 global
run_test t80ccovfrozen -l logs/t80ccovfrozen.full.log -w 3 "${LDP[@]}" --frozen-cov --cov-reference mu 1 global
run_test t80dcovlndetref -l logs/t80dcovlndetref.full.log -w 3 "${LDP[@]}" --lndet --cov-reference mu 2 global
c_dyn=$(global_chi2 t80acovdyn); c_ld=$(global_chi2 t80bcovlndet); c_fr=$(global_chi2 t80ccovfrozen); c_ref=$(global_chi2 t80dcovlndetref)
# chi2 is logged to 6 significant digits, so compare the logged ln det part itself.
nb=$(sed -n 's/.*ndf = \([0-9]*\) bins.*/\1/p' logs/t80acovdyn.full.log | tail -n 1)
ld=$(sed -n 's/.*ln det M - ln det M(reference): *\([-+0-9.eE]*\).*/\1/p' logs/t80bcovlndet.full.log | tail -n 1)
if [ -n "$ld" ] && [ -n "$nb" ] && awk -v l="$ld" -v n="$nb" 'BEGIN { d=l-n*log(2); if (d<0) d=-d; exit !(d <= 1e-4*n) }'; then
    note "PASS  t80ecovlndetexact  (ln det term $ld = $nb ln 2; chi2 $c_ld vs $c_dyn)"
    PASS=$((PASS+1))
else
    note "FAIL  t80ecovlndetexact  (ln det term '$ld' should be $nb ln 2)"
    FAIL=$((FAIL+1))
fi
if [ -n "$c_dyn" ] && [ -n "$c_fr" ] && [ -n "$c_ref" ] && awk -v a="$c_dyn" -v f="$c_fr" -v r="$c_ref" \
        'BEGIN { d=f-2*a; e=r-a; if (d<0) d=-d; if (e<0) e=-e; exit !(d <= 1e-5*f && e <= 1e-5*a) }'; then
    note "PASS  t80fcovfrozenexact  (frozen $c_fr = 2 x $c_dyn; reference at the point: $c_ref)"
    PASS=$((PASS+1))
else
    note "FAIL  t80fcovfrozenexact  (frozen '$c_fr' vs 2 x '$c_dyn', reference-at-point '$c_ref' vs '$c_dyn')"
    FAIL=$((FAIL+1))
fi
COMMON=("${SAVED_COMMON[@]}")
# Gradients: the closed-form tr(M^-1 dM/dtheta) terms (neyman, pearson incl. its
# diag(dvar) term, shape-only projector) and the frozen-M gradient (CNP gains the
# analytic mode). A frozen M does not grow with the prediction, so at the random
# spline points of gradcheck chi2 is huge and the float FD reference is noise: the
# frozen and pearson checks pin the splines.
run_test t81aldgrad -l logs/t81aldgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c neyman --lndet \
    scale-test --tests gradcheck -N 200
grad_norm_check t81bldgradrel logs/t81aldgrad.full.log
run_test t81cldshgrad -l logs/t81cldshgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c neyman --lndet --shapeonly \
    scale-test --tests gradcheck -N 200
grad_norm_check t81dldshgradrel logs/t81cldshgrad.full.log
run_test t81eldpeagrad -l logs/t81eldpeagrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 --fix "${SPLINES[@]}" \
    -c pearson --lndet scale-test --tests gradcheck -N 200
grad_rel_check t81fldpeagradrel logs/t81eldpeagrad.full.log
run_test t81gfrcnpgrad -l logs/t81gfrcnpgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 --fix "${SPLINES[@]}" \
    -c CNP --frozen-cov scale-test --tests gradcheck -N 200
grad_rel_check t81hfrcnpgradrel logs/t81gfrcnpgrad.full.log
# Dynamic-M CNP: mu is the prediction, so its analytic gradient carries the diag(dvar/dc)
# stat term like pearson's; plain, --shapeonly, and --lndet with the splines pinned.
run_test t81icnpgrad -l logs/t81icnpgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c CNP \
    scale-test --tests gradcheck -N 200
grad_norm_check t81jcnpgradrel logs/t81icnpgrad.full.log
run_test t81kcnpshgrad -l logs/t81kcnpshgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c CNP --shapeonly \
    scale-test --tests gradcheck -N 200
grad_norm_check t81lcnpshgradrel logs/t81kcnpshgrad.full.log
run_test t81mcnpldgrad -l logs/t81mcnpldgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 --fix "${SPLINES[@]}" \
    -c CNP --lndet scale-test --tests gradcheck -N 200
grad_rel_check t81ncnpldgradrel logs/t81mcnpldgrad.full.log
# Provenance and refusals: fc records the options (fc_meta); --reuse without them,
# poisson, an unknown reference name and a PROjector constraint built without
# --lndet are refused.
run_test t82aldfc --use-fake-data --lndet --cov-reference dmsq 1 sinsq2thme 0.01 fc -u 2
expect_fail_tag t82bldfcreuse t82aldfc --use-fake-data fc --reuse
expect_fail t82cldpoisson --use-fake-data -c poisson --exclude-systs MCStat RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES --lndet global
expect_fail t82dldbadref --use-fake-data --frozen-cov --cov-reference NotAParam 1 global
[ -f "$CONSTRAINT" ] && expect_fail t82eldprojector --use-fake-data --projector "$CONSTRAINT" --lndet global

# --- 20. Ordering x octant seeding (--ordering-octant-seeds, LBL models only) --
# SBN: the flag is a no-op, byte-identical to t01. LBL: Asimov at normal ordering /
# upper octant, fitted from one start at inverted / lower (--inject-cv) with no Latin
# multistarts: without the flag the fit stays in that basin, with it a mirror of the
# start reaches the exact minimum (chi2 = 0).
run_test t83aossbn --use-fake-data --ordering-octant-seeds global
if cmp -s "${TAG}_t01global_global_fit.txt" "${TAG}_t83aossbn_global_fit.txt"; then
    note "PASS  t83bossbnsame  (SBN global fit byte-identical with --ordering-octant-seeds)"
    PASS=$((PASS+1))
else
    note "FAIL  t83bossbnsame  (--ordering-octant-seeds changed an SBN fit)"
    FAIL=$((FAIL+1))
fi
COMMON=(-x local_lbl3nu_eonly.xml -t "${TAG}l3p1" -n 1 -v 2 --seed 405 --preset grad-fast)
OSP=(--use-fake-data -i dmsq_31 2.45e-3 sinsqt23 0.6 --inject-cv dmsq_31 -2.4e-3 sinsqt23 0.4
     --fix dmsq_21 sinsqt12 sinsqt13 delta_CP "${SPLINES[@]}" --fit-options n_latin_points 1 n_localfit 1)
run_test t83coslbloff -l logs/t83coslbloff.full.log -w 3 "${OSP[@]}" global
run_test t83doslblon  -l logs/t83doslblon.full.log -w 3 "${OSP[@]}" --ordering-octant-seeds global
c_off=$(global_chi2 t83coslbloff); c_on=$(global_chi2 t83doslblon)
if [ -n "$c_off" ] && [ -n "$c_on" ] && awk -v a="$c_off" -v b="$c_on" 'BEGIN { exit !(b < 1e-3 && a > 1) }'; then
    note "PASS  t83eosrecover  (chi2 $c_on with the mirrors vs $c_off from the wrong-basin start alone)"
    PASS=$((PASS+1))
else
    note "FAIL  t83eosrecover  (chi2 with mirrors '$c_on' (want < 1e-3), without '$c_off' (want > 1))"
    FAIL=$((FAIL+1))
fi
# --ordering-octant-polish (variants of each fit's best point), alone and with the seeds.
run_test t83fospolish -l logs/t83fospolish.full.log -w 3 "${OSP[@]}" --ordering-octant-polish global
run_test t83gosboth   -l logs/t83gosboth.full.log -w 3 "${OSP[@]}" --ordering-octant-seeds --ordering-octant-polish global
c_po=$(global_chi2 t83fospolish); c_bo=$(global_chi2 t83gosboth)
if [ -n "$c_po" ] && [ -n "$c_bo" ] && awk -v p="$c_po" -v b="$c_bo" 'BEGIN { exit !(p < 1e-3 && b < 1e-3) }'; then
    note "PASS  t83hospolishrecover  (chi2 $c_po with the polish, $c_bo with both)"
    PASS=$((PASS+1))
else
    note "FAIL  t83hospolishrecover  (chi2 with the polish '$c_po', with both '$c_bo'; want < 1e-3)"
    FAIL=$((FAIL+1))
fi
COMMON=("${SAVED_COMMON[@]}")
run_test t83iospolishsbn --use-fake-data --ordering-octant-polish global
if cmp -s "${TAG}_t01global_global_fit.txt" "${TAG}_t83iospolishsbn_global_fit.txt"; then
    note "PASS  t83jospolishsbnsame  (SBN global fit byte-identical with --ordering-octant-polish)"
    PASS=$((PASS+1))
else
    note "FAIL  t83jospolishsbnsame  (--ordering-octant-polish changed an SBN fit)"
    FAIL=$((FAIL+1))
fi

# --- 21. Poisson analytic gradient ---------------------------------------------
# G^T (T w) with w = 2(1 - n/s), the linearised mode's weight with the exact
# Jacobian. Poisson refuses covariance systematics, so exclude them. At random
# spline points Poisson chi2 is huge (and s <= 0 bins add a 2e8 penalty), so the
# float central-full reference is noise: pin the splines. Shape-only makes some
# physics components ~0, which inflates mean_rel for every mode, so there the
# analytic mode must match the (FD-exact) linearised mode's absolute error.
PEX=(--exclude-systs MCStat RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES)
run_test t84apoisgrad -l logs/t84apoisgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c poisson "${PEX[@]}" \
    --fix "${SPLINES[@]}" scale-test --tests gradcheck -N 200
grad_rel_check t84bpoisgradrel logs/t84apoisgrad.full.log
run_test t84cpoisshgrad -l logs/t84cpoisshgrad.full.log -w 3 --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c poisson "${PEX[@]}" --shapeonly \
    --fix "${SPLINES[@]}" scale-test --tests gradcheck -N 200
an_abs=$(sed -n 's/.*\[GRADCHECK\] mode=analytic .*max_abs=\([^ ]*\) mean_abs=\([^ ]*\) .*/\1 \2/p' logs/t84cpoisshgrad.full.log | tail -n 1)
lin_abs=$(sed -n 's/.*\[GRADCHECK\] mode=central-linearised .*mean_abs=\([^ ]*\) .*/\1/p' logs/t84cpoisshgrad.full.log | tail -n 1)
if [ -n "$an_abs" ] && [ -n "$lin_abs" ] && awk -v a="$an_abs" -v l="$lin_abs" 'BEGIN { split(a, v, " "); exit !(v[1] < 1 && v[2] <= 2*l + 1e-4) }' \
        && ! grep -q "falling back" logs/t84cpoisshgrad.full.log; then
    note "PASS  t84dpoisshgradabs  (analytic max_abs/mean_abs $an_abs vs central-lin mean_abs $lin_abs)"
    PASS=$((PASS+1))
else
    note "FAIL  t84dpoisshgradabs  (analytic '$an_abs' vs central-lin mean_abs '$lin_abs', or fell back)"
    FAIL=$((FAIL+1))
fi

# --- 22. --profile-nuisances (Gauss-Newton nuisance solve, -c poisson only) -------
# The covariance metrics have no Gauss-Newton system: the flag falls back to the normal
# descent, so an SBN fit with it is byte-identical to t01 (default metric, CNP). Poisson with it: smoke run.
run_test t85aprofsbn --use-fake-data --profile-nuisances global
if cmp -s "${TAG}_t01global_global_fit.txt" "${TAG}_t85aprofsbn_global_fit.txt"; then
    note "PASS  t85bprofsbnsame  (SBN global fit byte-identical with --profile-nuisances)"
    PASS=$((PASS+1))
else
    note "FAIL  t85bprofsbnsame  (--profile-nuisances changed a CNP fit)"
    FAIL=$((FAIL+1))
fi
run_test t85cprofpois --use-fake-data -i dmsq 1 sinsq2thme 0.02 -c poisson "${PEX[@]}" --profile-nuisances global

# --- 23. Correlated spline priors (<correlation>) ------------------------------
# Every throw (fc, fc-adaptive, brazil, --pseudo-experiment, bands) draws correlated
# blocks jointly from the fit's prior (SplinePriorSampler); plot adds the exact
# cross terms (PROsyst::PriorCorrelationCrossTerms). Correlations are not hashed, so
# the variants reuse ${TAG}'s binaries. Bad <correlation> input must be refused.
SAVED_COMMON=("${COMMON[@]}")
corr_xml() {
    local out="$1"; shift
    awk -v extra="$(printf '%s\\n' "$@")" '{print} /<\/variation_list>/ {printf "%s", extra}' local_test.xml > "$out"
}
priorthrow_check() {   # <name> <log> <expected PASS lines>
    local npass nfail
    npass=$(grep -c "\[PRIORTHROW\] case=.* PASS" "$2" || true)
    nfail=$(grep -c "\[PRIORTHROW\] case=.* FAIL" "$2" || true)
    if [ "$npass" = "$3" ] && [ "$nfail" = 0 ]; then
        note "PASS  $1  ($npass sampler checks)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  ($npass PASS / $nfail FAIL [PRIORTHROW] lines, want $3 / 0)"; FAIL=$((FAIL+1))
    fi
}
grep_check() {   # <name> <file> <pattern> <description>
    if grep -q -- "$3" "$2" 2>/dev/null; then
        note "PASS  $1  ($4)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  (missing: $4)"; FAIL=$((FAIL+1))
    fi
}
corr_xml local_corr.xml "<correlation>Flux1 Flux2 0.6</correlation>" \
    "<correlation>CrossSection1 DetSys1 -0.6</correlation>" "<correlation>nu_ND_numu:0.02 nu_FD_numu:0.02 0.5</correlation>"
corr_xml local_corr_rho1.xml "<correlation>Flux1 Flux2 1.0</correlation>"
corr_xml local_corr_nonpd.xml "<correlation>Flux1 Flux2 0.9</correlation>" \
    "<correlation>Flux2 Flux3 0.9</correlation>" "<correlation>Flux1 Flux3 -0.9</correlation>"
corr_xml local_corr_unknown.xml "<correlation>Flux1 NotASyst 0.3</correlation>"
corr_xml local_corr_dup.xml "<correlation>Flux1 Flux2 0.3</correlation>" "<correlation>Flux2 Flux1 0.3</correlation>"
corr_xml local_corr_cov.xml "<correlation>Flux1 RPA_CCQE 0.3</correlation>"
corr_xml local_corr_nan.xml "<correlation>Flux1 Flux2 0.3x</correlation>"

# Sampler statistics; the uncorrelated config also checks the legacy draws bit for bit.
run_test t86apriorthrow -l logs/t86apriorthrow.full.log -w 3 --use-fake-data scale-test --tests priorthrow -N 100
priorthrow_check t86bpriorthrowok logs/t86apriorthrow.full.log 5
COMMON=(-x local_corr.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
run_test t86cpriorthrowcorr -l logs/t86cpriorthrowcorr.full.log -w 3 --use-fake-data scale-test --tests priorthrow -N 100
priorthrow_check t86dpriorthrowcorrok logs/t86cpriorthrowcorr.full.log 4
grep_check t86econrblocks logs/t86cpriorthrowcorr.full.log "thrown jointly (Flux1, Flux2)" "Flux1/Flux2 thrown as one block"
run_test t86fcorrglobal --use-fake-data global
run_test t86gcorrfc --use-fake-data fc -u 2
grep_check t86hcorrfcmeta "${TAG}_t86gcorrfc_FC_meta.txt" "prior_throw: joint" "fc_meta records prior_throw: joint"
run_test t86icorrpseudo -l logs/t86icorrpseudo.full.log -w 3 --use-fake-data --pseudo-experiment --inject-systs Flux1 1.5 global
grep_check t86jcorrheld logs/t86icorrpseudo.full.log "conditioned on pinned/held partner(s) Flux1" "Flux2 conditioned on the held Flux1"
run_test t86kcorrplot -l logs/t86kcorrplot.full.log -w 3 --use-fake-data plot --with-covar
grep_check t86lcorrcross logs/t86kcorrplot.full.log "cross terms for 3 correlated spline pair(s) (3 closed form" "exact cross terms for the 3 pairs"
expect_fail t86mcorrprojector --use-fake-data --projector-prefit "_ND_" global
for bad in rho1 nonpd unknown dup cov nan; do
    COMMON=(-x "local_corr_${bad}.xml" -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
    expect_fail "t86n${bad}" --use-fake-data global
done
COMMON=("${SAVED_COMMON[@]}")

# --- 24. fc --gof: toys and data share one statistic ----------------------------
# Data are Asimov at sinsq2thme = 0.03 and the tested point is no oscillation, so the
# observed statistic (nuisance-only chi^2 at the tested point) is large. Before
# 2026-12-02 the observed value was the free global fit: about 0, p-value 1.
gof_obs_check() {   # <name> <log> <minimum observed chi2>
    local v
    v=$(grep -a "chi (data, physics pinned at the tested point):" "$2" 2>/dev/null | tail -n 1 | sed 's/.*: *//' | awk '{print $1}')
    if [ -n "$v" ] && awk -v v="$v" -v m="$3" 'BEGIN{exit !(v+0 > m+0)}'; then
        note "PASS  $1  (observed chi2 $v > $3)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  (observed chi2 '${v:-missing}' not > $3)"; FAIL=$((FAIL+1))
    fi
}
run_test t87agof --use-fake-data -i dmsq 1 sinsq2thme 0.03 fc --gof --fc-point dmsq 0.01 sinsq2thme 1e-10 -u 2
gof_obs_check t87bgofobs logs/t87agof.log 1

# --- 25. covariance_to_spline: knobs + residual reproduce the covariance ---------
# PROsyst::DecomposeCovariance on synthetic matrices and on this run's own summed
# covariance: whatever the knob count, knobs + residual must give back the input, a
# small-but-real residual must be kept, and a rounding-noise one must not.
tag_check() {   # <name> <log> <TAG> <expected PASS lines>
    local npass nfail
    npass=$(grep -a -c "\[$3\] case=.* PASS" "$2" 2>/dev/null || true)
    nfail=$(grep -a -c "\[$3\] case=.* FAIL" "$2" 2>/dev/null || true)
    if [ "$npass" = "$4" ] && [ "$nfail" = 0 ]; then
        note "PASS  $1  ($npass [$3] checks)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  ($npass PASS / $nfail FAIL [$3] lines, want $4 / 0)"; FAIL=$((FAIL+1))
    fi
}
run_test t88acov2spline -l logs/t88acov2spline.full.log -w 3 --use-fake-data scale-test --tests cov2spline -N 100
tag_check t88bcov2splineok logs/t88acov2spline.full.log COV2SPLINE 7
# A PROjector pre-fit capped at 2 knobs keeps the rest as a residual covariance.
run_test t88cpjcap -l logs/t88cpjcap.full.log -w 3 --use-fake-data --projector-prefit "_ND_" --projector-knobs 2 global
grep_check t88dpjcapresid logs/t88cpjcap.full.log "retained .* residual mode(s) as covariance PROjector_cov_resid_cov" "the modes beyond the 2 knobs stay as a residual covariance"
# End to end: the five covariance systematics kept as covariances, or each split into
# 2 knobs + residual (own tag and process: the type is baked into the caches). On the
# same fluctuated data, with M fixed and physics pinned, the two chi^2 must agree up
# to the knobs' non-linear response (0.05 of 71 when written).
chi2_close_check() {   # <name> <global_fit.txt A> <global_fit.txt B> <max |difference|>
    local a b
    a=$(sed -n '1s/.*chi2 = \([-+0-9.eE]*\).*/\1/p' "$2" 2>/dev/null)
    b=$(sed -n '1s/.*chi2 = \([-+0-9.eE]*\).*/\1/p' "$3" 2>/dev/null)
    if [ -n "$a" ] && [ -n "$b" ] && awk -v a="$a" -v b="$b" -v m="$4" 'BEGIN{d=a-b; if(d<0)d=-d; exit !(d < m && a > 1)}'; then
        note "PASS  $1  (chi2 $a vs $b, within $4)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  (chi2 '${a:-missing}' vs '${b:-missing}', want within $4)"; FAIL=$((FAIL+1))
    fi
}
SAVED_COMMON=("${COMMON[@]}")
C2S_FIT=(--use-fake-data --poisson-throw --fixed-cov --syst-only --syst-list RPA_CCQE NormCCMEC CoulombCCQE MaCCRES MvCCRES global)
run_test t88ecovfit "${C2S_FIT[@]}"
sed 's/type="covariance"/type="covariance_to_spline" num_decomp_knobs="2"/' local_test.xml > local_c2s.xml
COMMON=(-x local_c2s.xml -t "${TAG}c2s" -n 1 -v 2 --seed 405 --preset fast)
run_test t88fc2sprocess process
run_test t88gc2sfit "${C2S_FIT[@]}"
chi2_close_check t88hc2sclosure "${TAG}_t88ecovfit_global_fit.txt" "${TAG}c2s_t88gc2sfit_global_fit.txt" 0.2
COMMON=("${SAVED_COMMON[@]}")

# --- 26. <bins2D> must be written before <bins> ----------------------------------
# Variables are numbered with every <bins2D> first; an XML written in another order
# would make variable_index= / binning="varN" / --fit-variable point elsewhere.
awk '/<bins /&&!done{print; print "        <bins2D unit=\"x;y\" edgesx=\"0 1 2\" edgesy=\"0 1\"/>"; done=1; next}1' local_test.xml > local_bins2d_late.xml
COMMON=(-x local_bins2d_late.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t89abins2dorder --use-fake-data global
grep_check t89bbins2dmsg logs/t89abins2dorder.log "is written after a <bins>" "refused for the <bins2D> order, with the reason"
COMMON=("${SAVED_COMMON[@]}")

# --- 27. Norm systematics not binned in the fit variable are flagged ---------------
# The norms were binned in variable 0 at process time; fitting variable 2 must warn,
# the default fit must not.
grep_absent_check() {   # <name> <file> <pattern> <description>
    if [ -f "$2" ] && ! grep -q -- "$3" "$2"; then
        note "PASS  $1  ($4)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  (unexpected or unreadable: $4)"; FAIL=$((FAIL+1))
    fi
}
run_test t90anormfitvar --use-fake-data --fit-variable 2 global
grep_check t90bnormwarn logs/t90anormfitvar.log "not binned in the fit variable" "warns when the norms are binned in another variable"
grep_absent_check t90cnormquiet logs/t01global.log "not binned in the fit variable" "no warning when the norms are binned in the fit variable"

# --- 28. surface --surface-amr measures delta chi^2 from the global fit -------------
# Fluctuated data on a coarse mesh: no mesh point lands in the best-fit valley, so the
# mesh's own minimum is above the global fit (55.005 vs 54.193 when written). The
# baseline in _surface_amr.txt must not exceed the global fit chi^2.
amr_baseline_check() {   # <name> <_surface_amr.txt> <_global_fit.txt>
    local m g
    m=$(sed -n 's/.* min_chi2=\([-+0-9.eE]*\).*/\1/p' "$2" 2>/dev/null | head -n 1)
    g=$(sed -n '1s/.*chi2 = \([-+0-9.eE]*\).*/\1/p' "$3" 2>/dev/null)
    if [ -n "$m" ] && [ -n "$g" ] && awk -v m="$m" -v g="$g" 'BEGIN{exit !(g > 1 && m <= g * 1.0001)}'; then
        note "PASS  $1  (baseline $m, global fit $g)"; PASS=$((PASS+1))
    else
        note "FAIL  $1  (baseline '${m:-missing}' above the global fit '${g:-missing}')"; FAIL=$((FAIL+1))
    fi
}
run_test t91aamrglobal --use-fake-data --poisson-throw surface -g 8 "${AXES[@]}" --surface-amr --amr-initial 4 --amr-levels 2
amr_baseline_check t91bamrbaseline "${TAG}_t91aamrglobal_surface_amr.txt" "${TAG}_t91aamrglobal_global_fit.txt"

# --- 29. <WeightMaps> is refused ----------------------------------------------------
# The block used to parse while its weights were never applied; weight_N on a <branch>
# plus include_only_weights= on a systematic replace it.
awk '{print} /<\/variation_list>/ {print "<WeightMaps><variation pattern=\"Flux\" weight_formula=\"1.1\"/></WeightMaps>"}' local_test.xml > local_weightmaps.xml
COMMON=(-x local_weightmaps.xml -t "$TAG" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t92aweightmaps --use-fake-data global
grep_check t92bweightmapsmsg logs/t92aweightmaps.log "<WeightMaps> is no longer supported" "refused, naming weight_N and include_only_weights"
COMMON=("${SAVED_COMMON[@]}")

# --- 30. A mistyped fc-adaptive --mode is refused ------------------------------------
# It used to warn and run build-mesh, overwriting <tag>_mesh.bin.
expect_fail t93aafcmodetypo fc-adaptive --mode init-bnak
grep_check t93bafcmodemsg logs/t93aafcmodetypo.log "init-bnak" "the error names the bad --mode value"

# --- 31. freq-cls: frequentist CLs on the adaptive machinery ---------------------------
# The whole chain with splines (tiny budgets), then a closure on a statistic that is
# linear in the data (pearson, covariance frozen at the null, no spline nuisances): there
# the null toys must centre on +T and the toys at each cell on -T, T the Asimov
# delta chi^2 of the cell (what Gaussian CLs assumes), and Asimov data must sit at p0 ~ 0.5.
# observed needs >= 10 null throws, each one fit per cell: keep this mesh small.
CLS=(freq-cls --throws 2 --prepass-amr-initial 3 3 --prepass-amr-levels 1
     --p-thresh 0.33 --baseline-level 1 "${AXES[@]}")
run_test_tag t94aclsmesh     t94cls --use-fake-data "${CLS[@]}" --mode build-mesh
run_test_tag t94bclsbank     t94cls --use-fake-data "${CLS[@]}" --mode init-bank --n-pe-min 2 --n-pe-max 4
run_test_tag t94cclsnull     t94cls --use-fake-data "${CLS[@]}" --mode null-throws --n-null-throws 10 --n-pe-min 2
run_test_tag t94dclsobs      t94cls --use-fake-data "${CLS[@]}" --mode observed --n-pe-min 2
run_test_tag t94eclsprint    t94cls --use-fake-data "${CLS[@]}" --mode print-bank
cp "${TAG}_t94cls_mesh.bin" "${TAG}_t94clsm_mesh.bin" 2>/dev/null
run_test_tag t94fclsmbank    t94clsm --use-fake-data "${CLS[@]}" --mode merge-bank --merge-input "${TAG}_t94cls_cls_bank.bin"
run_test_tag t94gclsmnull    t94clsm --use-fake-data "${CLS[@]}" --mode merge-null --merge-input "${TAG}_t94cls_cls_null.bin" --n-pe-min 2
# A changed null, an fc-adaptive stage on the CLs bank, a missing null archive, a
# percentage --cl and a free non-axis physics parameter are all refused.
expect_fail_tag t94iclsnullchg   t94cls --use-fake-data "${CLS[@]}" --mode observed --n-pe-min 2 --null dmsq 2
expect_fail_tag t94jclsfcmix     t94clsm --use-fake-data "${AFC[@]}" --mode merge-bank --merge-input "${TAG}_t94cls_cls_bank.bin"
cp "${TAG}_t94cls_mesh.bin" "${TAG}_t94clsn_mesh.bin" 2>/dev/null
cp "${TAG}_t94cls_cls_bank.bin" "${TAG}_t94clsn_cls_bank.bin" 2>/dev/null
expect_fail_tag t94kclsnonull    t94clsn --use-fake-data "${CLS[@]}" --mode observed --n-pe-min 2
expect_fail_tag t94lclsclpct     t94cls --use-fake-data "${CLS[@]}" --mode observed --n-pe-min 2 --cl 95
COMMON=(-x local_3p1.xml -t "${TAG}3p1" -n 1 -v 2 --seed 405 --preset fast)
expect_fail t94mclsfreexi --use-fake-data freq-cls --throws 2 --prepass-amr-initial 3 3 --prepass-amr-levels 1 "${AX3[@]}" --mode build-mesh
COMMON=("${SAVED_COMMON[@]}")

LIN=(-c pearson --fixed-cov --syst-list MCStat)
run_test_tag t95aclslinmesh  t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode build-mesh
run_test_tag t95bclslinbank  t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode init-bank --n-pe-min 200 --n-pe-max 400
run_test_tag t95cclslinnull  t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode null-throws --n-null-throws 200 --n-pe-min 200
run_test_tag t95dclslinobs   t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode observed --n-pe-min 200
# Cells with T > 2, within 4 sigma: toy means at -/+T (sigma = sd/sqrt(N)), the null width
# at 2 sqrt(T) (relative sigma 1/sqrt(2N)), and the Asimov data's p0 at 1/2. The 4nu
# width is not 2 sqrt(T): the data variance there is the 4nu prediction.
if awk '!/^#/ && $3 > 2 { T=$3; n1=$8; n0=$9;
          a=($10+T)*sqrt(n1)/$12; b=($11-T)*sqrt(n0)/$13; w=($13/(2*sqrt(T))-1)*sqrt(2*n0); c=($4-0.5)*sqrt(n0)/0.5;
          if (a>4||a<-4||b>4||b<-4||w>4||w<-4||c>4||c<-4) bad++; n++ }
        END { exit !(n > 0 && bad == 0) }' "${TAG}_t95cls_cls_observed.txt" 2>/dev/null; then
    note "PASS  t95eclsclosure  (linear statistic: toys centre on -/+ the Asimov delta chi^2, null width 2 sqrt(T), Asimov p0 ~ 1/2)"
    PASS=$((PASS+1))
else
    note "FAIL  t95eclsclosure  (toys off the Gaussian-CLs moments of a linear statistic; see ${TAG}_t95cls_cls_observed.txt)"
    FAIL=$((FAIL+1))
fi
# p1 is the conservative (k+1)/(n+1), never 0. Beyond every toy of one kind the counts
# cannot settle the verdict: nothing is excluded beyond every null toy (p0 = 0), and
# nothing is called allowed beyond every 4nu toy (p1 = 1/(n+1)); both happened before.
if awk '!/^#/ { n++; floor = 1/($8+1); if ($5 < floor - 1e-6 || ($4 == 0 && $14 == 1) || ($5 < floor * 1.0001 && $14 == 0)) bad++ }
        END { exit !(n > 0 && bad == 0) }' "${TAG}_t95cls_cls_observed.txt" 2>/dev/null; then
    note "PASS  t95gclsptail  (p1 >= 1/(n+1); no exclusion beyond every null toy, no 'allowed' beyond every 4nu toy)"
    PASS=$((PASS+1))
else
    note "FAIL  t95gclsptail  (p1 = 0, an exclusion with p0 = 0, or 'allowed' with no 4nu toy reaching the data)"
    FAIL=$((FAIL+1))
fi
# The band from 200 null throws has contours to refine around.
run_test_tag t95fclscleanup  t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode band-cleanup --n-pe-min 200

# Speed-up options (all opt-in). Masked null throws: the same 200 toys as t95c, fitted at
# every cell for the first 50, then only where those 50 disagree (no halo). Every verdict
# and the p0 of every listed cell must equal the full run's, and some cells must be skipped.
cp "${TAG}_t95cls_mesh.bin" "${TAG}_t95m_mesh.bin" 2>/dev/null
cp "${TAG}_t95cls_cls_bank.bin" "${TAG}_t95m_cls_bank.bin" 2>/dev/null
run_test_tag t95hclsmasknull t95m --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode null-throws --n-null-throws 200 --n-pe-min 200 --cell-list auto --null-full-throws 50 --cell-list-halo 0
run_test_tag t95iclsmaskobs  t95m --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode observed --n-pe-min 200 --write-topup-list 2
if paste <(grep -v '^#' "${TAG}_t95cls_cls_observed.txt" 2>/dev/null) <(grep -v '^#' "${TAG}_t95m_cls_observed.txt" 2>/dev/null) \
   | awk '{ h=NF/2; n++; if ($9 != $(h+9)) skipped++; else if ($4 != $(h+4)) bad++; if ($14 != $(h+14)) bad++ }
          END { exit !(n > 0 && skipped > 0 && bad == 0) }'; then
    note "PASS  t95jclsmask  (masked null throws: same verdicts everywhere, same p0 where fitted, some cells skipped)"
    PASS=$((PASS+1))
else
    note "FAIL  t95jclsmask  (masked null throws changed a verdict or a fitted cell's p0, or skipped nothing)"
    FAIL=$((FAIL+1))
fi
# Top-up of observed's near-threshold cells only: exactly the listed cells gain 4nu toys.
cp "${TAG}_t95m_cls_observed.txt" "${TAG}_t95m_cls_observed_before.txt" 2>/dev/null
run_test_tag t95kclstopup    t95m --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode init-bank --n-pe-min 50 --n-pe-max 1000 --cell-list "${TAG}_t95m_cls_topup.txt"
run_test_tag t95lclstopobs   t95m --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode observed --n-pe-min 200
NTOP=$(grep -vc '^#' "${TAG}_t95m_cls_topup.txt" 2>/dev/null)
if paste <(grep -v '^#' "${TAG}_t95m_cls_observed_before.txt" 2>/dev/null) <(grep -v '^#' "${TAG}_t95m_cls_observed.txt" 2>/dev/null) \
   | awk -v ntop="${NTOP:-0}" '{ h=NF/2; if ($(h+8) > $8) up++; if ($(h+8) < $8) down++ } END { exit !(ntop > 0 && up == ntop && down == 0) }'; then
    note "PASS  t95mclstopup  (init-bank --cell-list: exactly the ${NTOP} listed cells gained toys)"
    PASS=$((PASS+1))
else
    note "FAIL  t95mclstopup  (the cells that gained toys are not the ${NTOP} listed ones)"
    FAIL=$((FAIL+1))
fi
run_test_tag t95nclscleanobs t95cls --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode band-cleanup --n-pe-min 200 --cleanup-observed
run_test_tag t95oclsgaussmesh t95g --use-fake-data "${LIN[@]}" "${CLS[@]}" --mode build-mesh --prepass-target gauss-cls

# Profiled third parameter (MicroBooNE): xi fitted to the data once per cell and held
# there. On an injected signal, the same mesh run with xi profiled and with xi fixed at
# its CV: the profiled observed statistic is a minimum over xi, so it can never exceed
# the fixed one at any cell. Another dataset, or a missing --profile-params, is refused.
COMMON=(-x local_3p1.xml -t "${TAG}3p1" -n 1 -v 2 --seed 405 --preset fast)
P3=(--use-fake-data --syst-list MCStat -i dmsq 1 sinsq2thmue 0.003 xi 1)
CLS3=(freq-cls --throws 2 --prepass-amr-initial 3 3 --prepass-amr-levels 1 --p-thresh 0.33 --baseline-level 1 "${AX3[@]}")
run_test_tag t96aclsprofmesh  t96clsp "${P3[@]}" "${CLS3[@]}" --profile-params xi --mode build-mesh
# xi is refitted in every toy fit: the ladder seeds already cover its range, so a lean
# scan fit gives the same toy results (1e-5 rel.) at ~1/10 of the fast preset's cost.
LEAN=(--scan-fit-options n_latin_points 10 n_swarm_iterations 1 n_localfit 4)
run_test_tag t96bclsprofbank  t96clsp "${P3[@]}" "${LEAN[@]}" "${CLS3[@]}" --profile-params xi --mode init-bank --n-pe-min 50 --n-pe-max 100
run_test_tag t96cclsprofnull  t96clsp "${P3[@]}" "${LEAN[@]}" "${CLS3[@]}" --profile-params xi --mode null-throws --n-null-throws 30 --n-pe-min 50
run_test_tag t96dclsprofobs   t96clsp "${P3[@]}" "${LEAN[@]}" "${CLS3[@]}" --profile-params xi --mode observed --n-pe-min 50
cp "${TAG}3p1_t96clsp_mesh.bin" "${TAG}3p1_t96clsf_mesh.bin" 2>/dev/null
run_test_tag t96eclsfixbank   t96clsf "${P3[@]}" --fix xi "${CLS3[@]}" --mode init-bank --n-pe-min 50 --n-pe-max 100
run_test_tag t96fclsfixnull   t96clsf "${P3[@]}" --fix xi "${CLS3[@]}" --mode null-throws --n-null-throws 30 --n-pe-min 50
run_test_tag t96gclsfixobs    t96clsf "${P3[@]}" --fix xi "${CLS3[@]}" --mode observed --n-pe-min 50
if paste <(grep -v '^#' "${TAG}3p1_t96clsp_cls_observed.txt" 2>/dev/null) <(grep -v '^#' "${TAG}3p1_t96clsf_cls_observed.txt" 2>/dev/null) \
   | awk '{ h=(NF+1)/2; n++; p=$3; f=$(h+3); if (p > f + 0.02 + 1e-3*(f<0?-f:f)) bad++ } END { exit !(n > 0 && bad == 0) }'; then
    note "PASS  t96hclsprofmin  (profiled observed delta chi^2 <= fixed-xi one at every cell)"
    PASS=$((PASS+1))
else
    note "FAIL  t96hclsprofmin  (profiled statistic above the fixed-xi one somewhere: xi-hat is not the data's minimum)"
    FAIL=$((FAIL+1))
fi
expect_fail_tag t96iclsprofdata t96clsp --use-fake-data --syst-list MCStat -i dmsq 1 sinsq2thmue 0.01 xi 1 "${CLS3[@]}" --profile-params xi --mode observed --n-pe-min 50
expect_fail_tag t96jclsprofmiss t96clsp "${P3[@]}" "${CLS3[@]}" --mode observed --n-pe-min 50
# --profile-mode pinned holds xi at the data's per-cell fit in every fit (the original
# statistic; its outputs match the per-fit chain's of older code). The toys are the same
# in both modes and this config has no splines, so refitting xi can only lower a toy's
# chi^2 at the cell: per-fit toy means sit at or below the pinned ones at every cell, and
# strictly below somewhere (the refit is live). A bank of one mode is refused by the other.
cp "${TAG}3p1_t96clsp_mesh.bin" "${TAG}3p1_t96clsq_mesh.bin" 2>/dev/null
PIN=(--profile-params xi --profile-mode pinned)
run_test_tag t96kclspinbank  t96clsq "${P3[@]}" "${CLS3[@]}" "${PIN[@]}" --mode init-bank --n-pe-min 50 --n-pe-max 100
run_test_tag t96lclspinnull  t96clsq "${P3[@]}" "${CLS3[@]}" "${PIN[@]}" --mode null-throws --n-null-throws 30 --n-pe-min 50
run_test_tag t96mclspinobs   t96clsq "${P3[@]}" "${CLS3[@]}" "${PIN[@]}" --mode observed --n-pe-min 50
if paste <(grep -v '^#' "${TAG}3p1_t96clsp_cls_observed.txt" 2>/dev/null) <(grep -v '^#' "${TAG}3p1_t96clsq_cls_observed.txt" 2>/dev/null) \
   | awk 'function tol(x) { return 1e-3 + 1e-5*(x<0?-x:x) }
          { h=(NF+1)/2; n++; a=$10; pa=$(h+10); m=$11; pm=$(h+11);
            if (a > pa + tol(pa) || m > pm + tol(pm)) bad++; if (a < pa - tol(pa)) lower++ }
          END { exit !(n > 0 && bad == 0 && lower > 0) }'; then
    note "PASS  t96nclsperfit  (per-fit toy means <= pinned ones at every cell, lower somewhere)"
    PASS=$((PASS+1))
else
    note "FAIL  t96nclsperfit  (per-fit toy means above the pinned ones somewhere, or never below: xi not refitted per toy)"
    FAIL=$((FAIL+1))
fi
expect_fail_tag t96oclsmodemix t96clsq "${P3[@]}" "${CLS3[@]}" --profile-params xi --mode observed --n-pe-min 50
# Seeds-only profiled fits (n_latin_points 0, ladder kept) on the same toys: the toy means
# match the lean fit's at every cell. (Without the ladder they do not: xi's profile has two
# branches at small mixing.)
cp "${TAG}3p1_t96clsp_mesh.bin" "${TAG}3p1_t96clss_mesh.bin" 2>/dev/null
SEEDS=(--scan-fit-options n_latin_points 0)
run_test_tag t96pclsseedbank t96clss "${P3[@]}" "${SEEDS[@]}" "${CLS3[@]}" --profile-params xi --mode init-bank --n-pe-min 50 --n-pe-max 100
run_test_tag t96qclsseednull t96clss "${P3[@]}" "${SEEDS[@]}" "${CLS3[@]}" --profile-params xi --mode null-throws --n-null-throws 30 --n-pe-min 50
run_test_tag t96rclsseedobs  t96clss "${P3[@]}" "${SEEDS[@]}" "${CLS3[@]}" --profile-params xi --mode observed --n-pe-min 50
if paste <(grep -v '^#' "${TAG}3p1_t96clsp_cls_observed.txt" 2>/dev/null) <(grep -v '^#' "${TAG}3p1_t96clss_cls_observed.txt" 2>/dev/null) \
   | awk '{ h=NF/2; n++; for (i = 10; i <= 11; ++i) { d = $i - $(h+i); if (d > 0.01 || d < -0.01) bad++ } }
          END { exit !(n > 0 && bad == 0) }'; then
    note "PASS  t96sclsseeds  (n_latin_points 0: toy means within 0.01 of the lean fit's at every cell)"
    PASS=$((PASS+1))
else
    note "FAIL  t96sclsseeds  (seeds-only profiled fits moved a cell's toy means by more than 0.01)"
    FAIL=$((FAIL+1))
fi
COMMON=("${SAVED_COMMON[@]}")

note "----------------------------------------------------------------------"
note "RESULT: $PASS passed, $FAIL failed  (outputs in $RUNDIR)"
exit "$FAIL"
