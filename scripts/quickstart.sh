#!/usr/bin/env bash
# quickstart.sh, the main example from raw data in a few minutes, without the full pipeline
# Steps  download one match (1996435, about 94 MB, checked against scripts/data_manifest.json), extract its passes, plan the
#        featured pass 8_828 (the pass our 3-minute video walks through) and print the six numbers for it, the chance of a shot with the attack still and after its
#        reaction within 0.875 m and 3.5 m for staying put, the static plan and the robust plan; then build the interactive page's data for this
#        one pass, so web/index.html opens on it. The robust plan's draws of real movement come from the other passes of the match
#        in the order of src/acup/params/draw_order.json, so they equal those of the full results.
# Input  network access; Python 3.10 with the requirements installed (pip install -r requirements.txt -e . in the repository)
# Output the match in data/ (where the full pipeline reads it too, files already there are only checked), results/quickstart/
#        (passes.jsonl, prev_states.jsonl, plan.json); the numbers on stdout; the page's data for this pass in web/data/ (replacing
#        what is there)
# Time   about three minutes with the download, most of it the plan of step 3 and the page's single-defender analysis (3 min 0 s timed on an Apple M4,
#        one process, from an empty data folder and no compiled cache; the 94 MB download took 11 s of it)
# Usage  bash scripts/quickstart.sh
#        PYTHON=/path/to/python bash scripts/quickstart.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"   # the package of this checkout, whether or not pip installed it
if ! $PY -c 'import acup.api' 2>/dev/null; then echo 'Packages are missing for this Python. Run  pip install -r requirements.txt -e .  in the repository first (Python 3.10).' >&2; exit 1; fi
Q=results/quickstart
DATA=${ACUP_DATA:-data}
mkdir -p "$Q"
T0=$(date +%s)
step() { echo "== $1  ($(( $(date +%s) - T0 )) s so far)"; }

step "1 download match 1996435"
$PY scripts/download_data.py --matches 1996435 --skip-pose --dest "$DATA"

step "2 extract its passes"
ACUP_DATA="$DATA" $PY -u -m acup.data "$Q/passes.jsonl" --matches 1996435

step "3 plan the featured pass 1996435 8_828 (static, fixed-reach, reaction-only and robust plans, a few minutes on one core)"
ACUP_DATA="$DATA" $PY -m acup.api plan --match 1996435 --event 8_828 --passes "$Q/passes.jsonl" > "$Q/plan.json"

step "4 the numbers for that pass"
$PY - "$Q/plan.json" "$Q/passes.jsonl" <<'PYEOF'
import json, sys
from acup.api import stress_test
from acup.data import final_third, load_passes
p = json.load(open(sys.argv[1]))
r = next(q for q in final_third(load_passes(sys.argv[2])) if q['match'] == p['match'] and q['event_id'] == p['event_id'])
print(f"pass {p['match']} {p['event_id']}, chance of a shot (%)   attack still   after its reaction within 0.875 m   within 3.5 m")
for k, name in (('staying_put', 'staying put'), ('static', 'static plan'), ('robust', 'robust plan (recommended)')):
    v = stress_test(r, {d['id']: d[k] for d in p['defenders']} if k != 'staying_put' else {}, radii=(0.0, 0.875, 3.5))['set_up']
    print(f"  {name:28s} {100 * v[0]:12.1f}   {100 * v[1]:30.1f}   {100 * v[2]:12.1f}")
PYEOF

step "5 the interactive page's data for this pass (web/data/; open web/index.html afterwards)"
ACUP_DATA="$DATA" $PY -u -m acup.data prev "$Q/passes.jsonl" "$Q/prev_states.jsonl"
ACUP_DATA="$DATA" ACUP_FPMATH=pure $PY -u -m acup.webquick --quick "$Q" --match 1996435 --event 8_828 --out "${WEB_OUT:-web/data}"
step "done, open web/index.html in a browser to drag the defenders of this pass"
