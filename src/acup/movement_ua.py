"""
movement_ua.py, the real-movement check of acup.movement with the reaction-only plan Ua or the robust plan in place of R
============================
acup.movement asks whether the defenders' actual positions at release lie closer to R than to S (with three controls, keep
running at the earlier velocity, uniform over the reach disc, displacements shuffled among players). Here the same code runs
with each defender's Ua spot (or, with --robust, his spot under the robust plan of results/robust/blend_plan/per_pass_lam0.5.jsonl)
in the place of his R spot, so every number reads "closer to Ua (or the robust plan) than to S".

Input  results/engine/engine_passes.jsonl (with Ua spots, written by acup.promote), results/passes.jsonl, results/prev_states.jsonl,
       with --robust results/robust/blend_plan/per_pass_lam0.5.jsonl
Output results/engine/movement_Ua.json, with --robust results/engine/movement_robust.json

Usage
  PYTHONPATH=src python -m acup.movement_ua results
  PYTHONPATH=src python -m acup.movement_ua results --robust
"""
import json
import sys
from pathlib import Path

from .movement import movement


def main(argv=None):
    argv = list(argv if argv is not None else sys.argv[1:])
    robust = '--robust' in argv
    argv = [a for a in argv if a != '--robust']
    R = Path((argv or ['results'])[0])
    B = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))} if robust else None
    rows = []
    for line in open(R / 'engine' / 'engine_passes.jsonl'):
        q = json.loads(line)
        q['defs'] = [dict(d, R=(B[(q['match'], q['event_id'])][i] if robust else d['Ua'])) for i, d in enumerate(q['defs'])]
        rows.append(q)
    info = json.loads((R / 'engine' / 'run_info.json').read_text())['config']
    s = movement(rows, R / 'passes.jsonl', R / 'prev_states.jsonl', rad=info['rad'], T=info['T'])
    s['note'] = 'R in every key stands for the robust plan (lam 0.5)' if robust else 'R in every key stands for the reaction-only plan Ua'
    (R / 'engine' / ('movement_robust.json' if robust else 'movement_Ua.json')).write_text(json.dumps(s, indent=1, default=float))
    print(json.dumps({k: s[k] for k in ('n_defenders', 'n_far', 'closer_R', 'closer_R_ci', 'null_stand', 'null_disc', 'null_shuffle', 'cos_diff', 'cos_diff_ci', 'matches_above_disc')}, indent=1, default=float))


if __name__ == '__main__':
    main()
