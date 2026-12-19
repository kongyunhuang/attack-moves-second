#!/usr/bin/env bash
# reproduce.sh, rebuild every result and the interactive page's data from the raw SkillCorner open data
# Steps  extract passes and earlier states, refit the three models (full and leave-one-match-out), run the tests, then the
#        converged what-if engine on every final-third pass (defence 2 m grid plus 0.25 m refinement, attack 0.5 m grid plus
#        refinement; the static, fixed-reach and reaction-only plans; every value after the reaction judged by the larger of the
#        solver's reaction and the rad / 28 reaction), written to results/engine in the order of src/acup/params/draw_order.json;
#        the recommended robust plan on every pass (half real movement, half the reaction); leave-one-match-out for every plan, the
#        weighted reaction-only plan, the robustness settings and the danger model variants at the same resolution; the
#        real-movement and offside checks; the checks of the main result (simple and coach's rules, placement error, the
#        receivers' order, offside tolerance 0, players on top of each other, real movement with no search, a static plan that
#        does not peek, the plan made for real movement and other blends, moved defenders standing still, every search started
#        again from the other plans' spots, who is left open when the static plan backfires, a drop-back rule); the pre-registered
#        real-match checks at the release and at every second of a possession (docs/preregistrations.md); the case library and the summary
#        tables; the page's single-defender analysis and data; the README figures; the per-pass table of danger values behind the
#        quoted numbers (results/evidence/per_pass.csv.gz) and those numbers recomputed from it (python -m acup.verify).
# Input  the open data in data/ (python scripts/download_data.py), or the directory in ACUP_DATA; Python 3.10 with the requirements
#        installed (pip install -r requirements.txt -e . in the repository)
# Output $RESULTS (default results/) with passes.jsonl, prev_states.jsonl, fit/, converged/, engine/ (the default results),
#        robust/ and evidence/ (numbers.json holds the figures quoted in the README); $WEB_OUT (default web/data/) for
#        web/index.html; docs/figures/ (the figures drawn from the data), and with Playwright installed the README's figure card
#        docs/fig2_dark.png and docs/fig2_light.png, with pandoc too docs/technical_report.pdf
# Usage  bash scripts/reproduce.sh
#        WORKERS=8 bash scripts/reproduce.sh      parallel processes for the engine runs (default 4)
#        SKIP_HEAVY=1 bash scripts/reproduce.sh   skip the robustness settings, the danger model variants, the multistart and the
#                                                  searches with the moved defenders standing still
#        PAGE_ONLY=1 bash scripts/reproduce.sh    only what web/index.html needs (no refit, tests, robustness or offside)
#        MAIN_ONLY=1 bash scripts/reproduce.sh    only the README's main result (steps 1, 4 and 4b, then step M, with the parameters in
#                                                  src/acup/params; no refit, tests, robustness, leave-one-match-out, variants,
#                                                  multistart or page data), checked by python -m acup.verify numbers --main
#        MATCHES=2010085,2015213 bash scripts/reproduce.sh   only these matches (a quick check of the whole chain; the featured pass needs 1996435)
#        PYTHON=/path/to/python, ACUP_DATA=/path/to/data, RESULTS=dir, WEB_OUT=dir to override defaults
# Time   hours, timed on an Apple M4 Pro with WORKERS=8, the sum of the parts as they were timed
#          1      passes and earlier states                                         under 0.1
#          2, 3   refit and tests                                                   about 0.5
#          4      engine and its judge                                              2.9
#          4      reaction-only plan on every pass and its judge                    8.2
#          4b     robust plan on every pass, with the plan made for real movement   5.6
#          5      leave-one-match-out for every plan, with judges                   19.5
#          5      weighted and one-in-five reaction-only runs, with judges          3.4
#          5b     robustness settings and danger model variants, with judges        30
#          5b     the robust plan under the other nine variants (341 passes each)   about 25 (2.8 each, timed with 11 processes on a Windows PC)
#          5b     the main model's set-ups judged by every variant (acup.variant_judge)   about 0.5 (24 min with 11 processes)
#          5b     only the players detected at release moving, Ua on 337 more passes, then E and the robust plan on 673 (acup.detected_robust)   about 1.4 (5.7 with 2 processes on a Mac mini)
#          6, 6b  checks (with the offside-margin plan and the changed draws)      about 5
#          6b     the receivers' order on every pass, static and robust plans      about 2.5 (timed with 10 processes on a Mac mini)
#          6b     the static and robust plans searched again with the moved defenders standing still (682 passes, acup.moved_v0_search)   about 1.1 (462 passes in 2.9 with 2 processes, 220 in 22 min with 8, on a Mac mini)
#          6b     the drop-back rule judged like the plans (acup.naive_setups --drop)   about 0.2 (7 min with 12 processes on a Mac mini)
#          6c     multistart                                                        about 24
#          6d     the robust plan's multistart, lam 0.25 on every pass              about 4
#          6e     every second of the possessions and the two real-match checks     about 0.2 (the moments 2 min with 12 processes on a Mac mini, the checks
#                 (acup.possession_moments, acup.real_moments_test)                    about 8 min in one process on a laptop)
#          6e     the judge learned from real outcomes, with the robust plan's replies (acup.learned_judge)   about 0.1 (2 min on a laptop, the replies 11 min with 2 processes)
#          6e     the joint plans at every second at the resolution of results/engine (H9 run again), not under SKIP_HEAVY   about 7.5 (5.3 with 12 processes on a Mac mini)
#          7      case library, mechanisms, tables                                  about 0.5
#          7      DataBallPy's spots on the 341 passes, optional (needs databallpy)   about 0.5 (one process on a laptop)
#          8      single-defender analysis, its robust plan on every case, page data  about 14 (the robust plan 3.3 with 11 processes on a Mac mini)
#          9      per-pass table and README figures                                 under 0.1
#          10     the quoted numbers recomputed from the per-pass table             under 0.1
#          M      MAIN_ONLY=1 only, reactions from other matches, the simple rules, the pass of the video, the table   about 0.5
#        about 155 in all; SKIP_HEAVY=1 (no 5b, 6c, 6d, nor acup.moved_v0_search in 6b) about 64; PAGE_ONLY=1 (steps 1, 4, 4b, 6, 7, 8, 9) about 32;
#        MAIN_ONLY=1 (steps 1, 4, 4b and M) about 17, the sum of 0.1, 2.9, 8.2, 5.6 and 0.5 as timed above. With the default WORKERS=4 the
#        parallel steps take about twice as long.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # the package of this checkout, whether or not pip installed it
if ! $PY -c 'import acup.api' 2>/dev/null; then echo 'Packages are missing for this Python. Run  pip install -r requirements.txt -e .  in the repository first (Python 3.10).' >&2; exit 1; fi
W=${WORKERS:-4}
R=${RESULTS:-results}
WEB=${WEB_OUT:-web/data}
DATA=${ACUP_DATA:-data}
C=$R/converged
if [ ! -f "$DATA/matches.json" ]; then
  echo "No data in $DATA. Run  python scripts/download_data.py  first (or set ACUP_DATA)." >&2
  exit 1
fi
FULL=1; [ "${PAGE_ONLY:-0}" = 1 ] && FULL=0
MAIN=0; [ "${MAIN_ONLY:-0}" = 1 ] && { FULL=0; MAIN=1; }
T0=$(date +%s)
step() { echo "== $1  $(date +%T)  ($(( ($(date +%s) - T0) / 60 )) min so far)"; }
judge() { $PY -u -m acup.converged judge --results "$R" --workers "$W" --dir "$@"; }

step "1 extract passes and the states before each release"
$PY -u -m acup.data "$R/passes.jsonl" ${MATCHES:+--matches "$MATCHES"}
$PY -u -m acup.data prev "$R/passes.jsonl" "$R/prev_states.jsonl"

if [ $FULL = 1 ]; then
  step "2 refit threat surface, success calibration and choice model (full and leave-one-match-out)"
  $PY -u -m acup.fit --passes "$R/passes.jsonl" --out "$R/fit"

  step "3 tests"
  $PY -u tests/test_engine.py
  $PY -u tests/test_stage2.py
  $PY -u tests/test_stage3.py
fi

step "4 converged engine on every final-third pass, the reaction-only plan Ua, the judge, promoted to $R/engine"
$PY -u -m acup.converged engine --results "$R" --out "$C/engine" --workers "$W" --resume
judge "$C/engine"
$PY -u -m acup.converged ua --results "$R" --engine "$C/engine" --out "$C/reach_uncertainty_full" --workers "$W" --resume
judge "$C/reach_uncertainty_full" --engine "$C/engine"
$PY -m acup.promote --src "$C" --out "$R/engine" --passes "$R/passes.jsonl" ${MATCHES:+--subset}

step "4b the robust plan on every pass (half real movement, half the replies), after the plan made for real movement it may start from"
$PY -u -m acup.expected_plan --results "$R" --every 1 --workers "$W"
$PY -u -m acup.blend_plan --results "$R" --lam 0.5 --every 1 --workers "$W"
mkdir -p "$R/evidence"
$PY -m acup.shotcheck "$R" > /dev/null
$PY -m acup.deviation_weights --results "$R" > /dev/null   # the real-deviation weights (0.227, 0.530, 0.223, 0.020 on this data)
WDATA=$($PY -c "import json, sys; print(','.join(str(w) for w in json.load(open(sys.argv[1]))['weights_rounded']))" "$R/engine/deviation_weights.json")

if [ $MAIN = 1 ]; then
  step "M what the README's headline and its results section rest on, reactions from other matches, the simple rules, the pass of the video, the per-pass table"
  $PY -u -m acup.out_of_sample pool --results "$R" --workers "$W"     # reactions drawn only from the other matches, seconds
  $PY -u -m acup.naive_setups --results "$R" --workers "$W"            # keeping to the run and tight marking
  $PY -u -m acup.lane_block --results "$R" --workers "$W"              # the two lane-blocking rules
  $PY -u -m acup.naive_setups --results "$R" --drop --workers "$W"     # dropping towards goal
  $PY -m acup.featured_geometry --results "$R" || echo "the pass of the video (1996435 8_828) is not in this run, figure1.* left out"
  $PY -m acup.evidence "$R"
  $PY -m acup.verify table --results "$R"
  step "M the quoted numbers the main run makes, recomputed from the per-pass table (the rest is listed as needing the full run)"
  $PY -m acup.verify numbers --main --results "$R"
  step "done (MAIN_ONLY), figures in $R/evidence/numbers.json"
  exit 0
fi

if [ $FULL = 1 ]; then
  step "5 leave-one-match-out parameters and the Ua variants on one pass in five"
  $PY -u -m acup.converged engine --results "$R" --out "$C/lomo" --params-root "$R/fit/lomo" --workers "$W" --resume
  judge "$C/lomo"
  $PY -u -m acup.converged ua --results "$R" --engine "$C/lomo" --out "$C/lomo_ua" --params-root "$R/fit/lomo" --workers "$W" --resume
  judge "$C/lomo_ua" --engine "$C/lomo"
  $PY -u -m acup.blend_lomo --results "$R" --lam 0.5 --workers "$W"
  $PY -u -m acup.converged ua --results "$R" --engine "$C/engine" --out "$C/reach_uncertainty" --step 5 --workers "$W" --resume
  judge "$C/reach_uncertainty" --engine "$C/engine"
  $PY -u -m acup.converged ua --results "$R" --engine "$C/engine" --out "$C/reach_uncertainty_wdata" --step 5 --weights "$WDATA" --workers "$W" --resume
  judge "$C/reach_uncertainty_wdata" --engine "$C/engine"
  if [ "${SKIP_HEAVY:-0}" != 1 ]; then
    step "5b robustness settings (one pass in five, Ua on one pass in ten) and danger model variants (one pass in ten)"
    both() { name=$1; shift
      $PY -u -m acup.converged engine --results "$R" --out "$C/robust/$name" --workers "$W" --resume "$@"; judge "$C/robust/$name"
      $PY -u -m acup.converged ua --results "$R" --engine "$C/robust/$name" --out "$C/robust/${name}_ua" --workers "$W" --resume "$@" --step 10
      judge "$C/robust/${name}_ua" --engine "$C/robust/$name"; }
    both movers_detected --step 5 --config '{"movers_detected": true}'
    mkdir -p "$C/robust/movers_detected_ua5"; [ -s "$C/robust/movers_detected_ua5/judged.jsonl" ] || cp "$C/robust/movers_detected_ua/judged.jsonl" "$C/robust/movers_detected_ua5/"   # Ua on every pass of that setting, the one-in-ten ones kept
    $PY -u -m acup.converged ua --results "$R" --engine "$C/robust/movers_detected" --out "$C/robust/movers_detected_ua5" --step 1 --config '{"movers_detected": true}' --workers "$W" --resume
    $PY -u -m acup.detected_robust --results "$R" --engine "$C/robust/movers_detected" --ua "$C/robust/movers_detected_ua5/judged.jsonl" --out "$R/robust/detected_robust" --workers "$W"   # E and the robust plan with only the detected players moving
    for ta in 0.5,5 0.5,7 0.5,9 1,5 1,9; do T=${ta%,*}; A=${ta#*,}; both "T${T}_a${A}" --step 5 --reach "$ta"; done
    both n_att_2 --step 5 --config '{"n_att": 2}'
    both n_att_6 --step 5 --config '{"n_att": 6}'
    both att_rounds_1 --step 5 --config '{"att_rounds": 1}'
    both att_rounds_3 --step 5 --config '{"att_rounds": 3}'
    both n_def_1 --step 5 --config '{"n_def": 1}'
    both n_def_3 --step 5 --config '{"n_def": 3}'
    $PY -u -m acup.danger_params --results "$R"
    for m in success_nolane success_lane_mid_press success_shaw success_raw success_lane_trim choice_flat choice_sharp threat_coarse threat_smooth threat_goal threat_interp; do
      both "dm_$m" --step 10 --params-root "$R/robust/danger_model/params/$m"
    done
    $PY -u -m acup.converged engine --results "$R" --out "$C/robust/n_att_all" --workers "$W" --resume --step 10 --config '{"n_att": 32}'
    judge "$C/robust/n_att_all"
    for m in success_lane_mid_press success_lane_trim success_nolane success_shaw choice_sharp threat_goal success_raw choice_flat threat_coarse threat_smooth threat_interp; do   # the robust plan under every variant, with the same draws of real movement
      $PY -u -m acup.blend_variant --results "$R" --variant $m --workers "$W"
    done
    $PY -u -m acup.variant_judge run --results "$R" --variant all --workers "$W"   # the main model's set-ups, not searched again, judged by every variant
  fi
fi

step "6 real-movement check and offside check"
$PY -m acup.movement "$R/engine/engine_passes.jsonl" "$R/passes.jsonl" "$R/prev_states.jsonl" > /dev/null
$PY -m acup.movement_ua "$R" > /dev/null
$PY -m acup.movement_ua "$R" --robust > /dev/null
$PY -m acup.attacker_reply "$R" > /dev/null
$PY -m acup.real_linebreak --results "$R" > /dev/null   # what happened after passes with a centre-back stepped up alone and an attacker on the last line
if [ $FULL = 1 ]; then
  $PY -m acup.offside "$R" > /dev/null
fi

if [ $FULL = 1 ]; then
  step "6b checks of the main result (controls, placement error, reply order, offside tolerance, overlaps, real movement)"
  NT0=${TMPDIR:-/tmp}/acup_numba_tol0   # the offside tolerance is compiled into the model, so the run with tolerance 0 has its own cache
  ACUP_OFFSIDE_TOL=0 NUMBA_CACHE_DIR="$NT0" $PY -u -m acup.offside_tol --results "$R" --out "$R/robust/offside_tol0" --workers "$W"
  $PY -u -m acup.naive_setups --results "$R" --workers "$W"
  $PY -u -m acup.lane_block --results "$R" --workers "$W"
  $PY -u -m acup.naive_setups --results "$R" --drop --workers "$W"   # every moved defender a step towards his goal (the rule in docs/preregistrations.md)
  $PY -u -m acup.jitter --results "$R" --workers "$W"
  $PY -u -m acup.reply_orders --results "$R" --workers "$W"
  $PY -u -m acup.reply_orders --results "$R" --robust --workers "$W"   # the robust plan on the same passes
  $PY -u -m acup.reply_orders --results "$R" --every 1 --workers "$W"            # every pass, into robust/reply_orders_all
  $PY -u -m acup.reply_orders --results "$R" --every 1 --robust --workers "$W"
  $PY -u -m acup.overlap --results "$R" --workers "$W"
  $PY -u -m acup.real_moves --results "$R" --workers "$W"
  $PY -u -m acup.real_moves_centre --results "$R" --workers "$W"
  $PY -u -m acup.moved_v0 --results "$R" --workers "$W"
  if [ "${SKIP_HEAVY:-0}" != 1 ]; then   # the static, real-movement and robust plans searched again with the moved defenders standing still, one pass in five
    $PY -u -m acup.moved_v0_search --results "$R" --out "$R/robust/moved_v0_search" --workers "$W"
  fi
  $PY -u -m acup.backfire_explain --results "$R" --radius 3.5     # one process, about 35 min on a laptop
  $PY -u -m acup.backfire_explain --results "$R" --radius 0.875
  $PY -u -m acup.expected_plan --results "$R" --workers "$W"
  $PY -u -m acup.blend_plan --results "$R" --lam 0.25 0.5 0.75 --workers "$W"
  $PY -u -m acup.out_of_sample pool --results "$R" --workers "$W"     # the stored spots under deviations from the other matches, seconds
  $PY -u -m acup.out_of_sample centre --results "$R" --workers "$W"   # and under discs centred at release, about 8 min with 11 processes
  NT1=${TMPDIR:-/tmp}/acup_numba_tol1   # the static plan searched with a 1 m offside margin (its own cache), judged under the usual rules
  ACUP_OFFSIDE_TOL=1 NUMBA_CACHE_DIR="$NT1" $PY -u -m acup.static_margin plan --results "$R" --workers "$W"
  $PY -u -m acup.static_margin judge --results "$R" --workers "$W"
  SC="$R/robust/seed_check"; mkdir -p "$SC/engine"   # every draw of real movement changed, one pass in five, in a copy of the inputs
  cp "$R/passes.jsonl" "$SC/"; cp "$R/engine/engine_passes.jsonl" "$SC/engine/"
  ACUP_SEED_OFFSET=500000 $PY -u -m acup.expected_plan --results "$SC" --workers "$W"
  ACUP_SEED_OFFSET=500000 $PY -u -m acup.blend_plan --results "$SC" --lam 0.5 --workers "$W"
  $PY -m acup.seed_check --new "$SC" --published "$R"
  if [ "${SKIP_HEAVY:-0}" != 1 ]; then
    step "6c every plan's search started again from the other plans' spots (multistart, the longest step)"
    $PY -u -m acup.multistart static --results "$R" --workers "$W"
    $PY -u -m acup.multistart fixed_reach --results "$R" --scope full --workers "$W"
    $PY -u -m acup.multistart robust --results "$R" --scope full --workers "$W"
    $PY -m acup.multistart summary --results "$R"
    step "6d the robust plan's searches started again from the other plans' spots (symmetric multistart), and lam 0.25 on every pass"
    $PY -u -m acup.blend_plan --results "$R" --lam 0.25 --every 1 --workers "$W"
    $PY -u -m acup.blend_multistart count --results "$R" --lam 0.5 --workers "$W"
    $PY -u -m acup.blend_multistart blend --results "$R" --lam 0.5 --workers "$W"
    $PY -u -m acup.blend_multistart static --results "$R" --lam 0.5 --workers "$W"
  fi
fi

if [ $FULL = 1 ]; then
  step "6e the pre-registered real-match checks (docs/preregistrations.md), at the release (H7) and at every second of a possession (H8)"
  $PY -u -m acup.possession_moments extract --results "$R"   # one scene per second of an attacking-third possession, from the tracking
  $PY -u -m acup.possession_moments solve --results "$R" --workers "$W"   # the one-defender static and robust spots of the six defenders nearest the ball
  $PY -u -m acup.real_moments_test --results "$R" --h7
  $PY -u -m acup.real_moments_test --results "$R" --h8
  $PY -u -m acup.possession_moments_joint solve --results "$R" --workers "$W" --coarse   # the same moments with the joint plans, 2 m grids (H9)
  $PY -u -m acup.real_moments_test --results "$R" --h9
  if [ "${SKIP_HEAVY:-0}" != 1 ]; then   # the joint plans at the resolution of results/engine (H9 run again at the setting first written down)
    $PY -u -m acup.possession_moments_joint solve --results "$R" --workers "$W" --out "$R/robust/moments_h9_full"
    mv "$R/robust/moments_h9_full/moments_h9.jsonl" "$R/robust/moments_h9_full/moments_h9_full.jsonl"
    $PY -u -m acup.real_moments_test --results "$R" --h9full
  fi
  $PY -u -m acup.learned_judge extract --results "$R" --workers "$W"   # every second of possession, anywhere on the pitch, positions only
  $PY -u -m acup.learned_judge gate1 --results "$R"     # the learned model against the ball alone, each match left out
  $PY -u -m acup.learned_judge gate2 --results "$R"     # the stored set-ups scored by the model that did not see their match
  $PY -u -m acup.learned_judge reply_b --results "$R" --workers "$W"   # the reply within 3.5 m to the robust plan's spots (H11)
  $PY -u -m acup.learned_judge h11 --results "$R"       # the robust plan after its own reply, scored the same way
fi

step "7 case library and summary tables"
$PY -m acup.cases "$R/engine/engine_passes.jsonl" "$R/passes.jsonl" "$R/evidence" > /dev/null
$PY -m acup.featured_models --results "$R"
$PY -m acup.featured_models --results "$R" --match 2010085 --event 8_693   # the page's other two featured passes (8_693 the offside trap KNOWN_ISSUES.md describes), keys featured_<match>_<event>.*
$PY -m acup.featured_models --results "$R" --match 1959846 --event 8_835
$PY -m acup.featured_geometry --results "$R"   # the geometry of the featured pass 1996435 8_828, the pass our 3-minute video walks through (results/evidence/figure1.json)
$PY -u -m acup.mechanisms --results "$R" --workers "$W"
$PY -u -m acup.roles --results "$R"        # how the plans move defenders, by position (seconds)
$PY -m acup.real_lane --results "$R"      # in the real matches, the main threat's lane and the shots that followed (seconds)
$PY -m acup.lane_rule --results "$R"      # the success model's lane term in the real passes, on the line against open (seconds)
$PY -u -m acup.sc_agree --results "$R"     # our per-receiver values against SkillCorner's passing options (about a minute)
if $PY -c "import databallpy" 2>/dev/null; then   # optional, needs pip install databallpy: its suggested spots held to the same tests (341 passes)
  $PY -u -m acup.databallpy_run run --results "$R" --workers "$W"
  $PY -m acup.databallpy_run summary --results "$R"
else
  echo "databallpy is not installed, its spots are not tested (optional: pip install databallpy, then this step again)"
fi
$PY -m acup.evidence "$R"

step "8 the page's single-defender analysis and data files"
ACUP_FPMATH=pure $PY -u -m acup.converged_single --results "$R" --engine "$C/engine" --out "$C/single" --workers "$W" --resume
ACUP_FPMATH=pure $PY -u -m acup.webjudge --results "$R" --out "$C" --workers "$W"
ACUP_FPMATH=pure $PY -u -m acup.webjudge --results "$R" --out "$C" --blend 0.5 --workers "$W"
ACUP_FPMATH=pure $PY -u -m acup.single_blend --results "$R" --out "$C/single_blend" --all --workers "$W"   # the robust plan for one defender on every single-defender case (the full view and the play's moments)
ACUP_FPMATH=pure $PY -m acup.moments --results "$R" --out "$C/moments" --workers "$W"
$PY -m acup.evidence "$R"
ACUP_FPMATH=pure $PY -u -m acup.webdata --results "$R" --out "$WEB"

step "9 the per-pass table behind the quoted numbers (results/evidence/per_pass.csv.gz, no positions), the figures drawn from the data (docs/figures/), the README's figure card (docs/fig2_dark.png, docs/fig2_light.png) and the technical report (docs/technical_report.pdf)"
$PY -m acup.verify table --results "$R"   # before the figures, since tools/figure/fig1.py checks its nine values against the table
$PY tools/figure/fig1.py --results "$R"   # the featured pass on the pitch, from results/evidence/figure1.json of step 7 (docs/figures/fig1_pitch.png)
$PY tools/figure/fig2.py --results "$R"   # figure 2 with every match and its intervals (docs/figures/fig2_intervals.png)
$PY tools/figure/fig1_8693.py --results "$R"   # the offside-trap pass 2010085 8_693, one of the page's featured passes (docs/figures/), writes results/evidence/figure1_2010085_8_693.json
$PY -m acup.evidence "$R"
if $PY -c "import playwright" 2>/dev/null; then   # optional, needs pip install -e .[figures] and python -m playwright install chromium
  $PY tools/figure/readme_cards/render.py --results "$R"   # the card, its numbers from numbers.json (docs/fig2_dark.png, docs/fig2_light.png)
  if command -v pandoc >/dev/null; then
    $PY tools/report/build_report.py   # the report with docs/METHOD.md and KNOWN_ISSUES.md as appendices; its numbers are checked by step 10
  else
    echo "pandoc is not installed, docs/technical_report.pdf is left as it is"
  fi
else
  $PY tools/figure/readme_cards/render.py --results "$R" --check   # the numbers and words checked without a browser
  echo "playwright is not installed, docs/fig2_dark.png, docs/fig2_light.png and docs/technical_report.pdf are left as they are (optional: pip install -e .[figures], then this step again)"
fi

step "10 the quoted numbers recomputed from the per-pass table"
$PY -m acup.verify numbers --results "$R"

step "done, figures in $R/evidence/numbers.json, page data in $WEB"
