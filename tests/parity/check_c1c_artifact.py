"""
check_c1c_artifact.py, reproduce the per-pass results and summary that C1c wrote, using the acup engine
============================
C1c_joint_check.js wrote danger values with 5 decimals and positions with 2 decimals into C1c_joint.jsonl.
Here the full-precision acup results for the same passes (one in every 5 passes from the attacking third)
are rounded to the same number of digits and compared pass by pass and item by item. Then acup.summarize
summarises them the way C1c did, once with the rounded values (must equal C1c_summary.json digit for digit)
and once with the full-precision values (must fall inside the intervals C1c reported).

Input  acup engine output engine_passes.jsonl, C1c_joint.jsonl, C1c_summary.json
Output  terminal print, and check_c1c_artifact.json in the same directory; exit code 1 on failure

Usage
  PYTHONPATH=src python tests/parity/check_c1c_artifact.py results/parity/py_c1c_sample/engine_passes.jsonl <C1c results dir>
"""
import json
import sys
from pathlib import Path

from acup.summarize import summarize

py_path, c1c_dir = Path(sys.argv[1]), Path(sys.argv[2])
py = [json.loads(l) for l in open(py_path)]
js = [json.loads(l) for l in open(c1c_dir / 'C1c_joint.jsonl')]
js_sum = json.loads((c1c_dir / 'C1c_summary.json').read_text())

bad = []
pk = {(q['match'], q['event_id']): q for q in py}
assert len(pk) == len(py)
n_val = n_pos = 0
for q in js:
    p = pk.get((q['match'], q['event_id']))
    if p is None:
        bad.append(dict(where=(q['match'], q['event_id']), what='python has no such pass')); continue
    for k in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R'):
        n_val += 1
        if round(p[k], 5) != q[k]:
            bad.append(dict(where=(q['match'], q['event_id']), what=k, py=p[k], js=q[k]))
    for k in ('n_def', 'n_att', 'lead_to_shot'):
        if p[k] != q[k]:
            bad.append(dict(where=(q['match'], q['event_id']), what=k, py=p[k], js=q[k]))
    if [d['id'] for d in p['defs']] != [d['id'] for d in q['defs']]:
        bad.append(dict(where=(q['match'], q['event_id']), what='defs ids')); continue
    for d, e in zip(p['defs'], q['defs']):
        for k in ('c', 'act', 'S', 'R'):
            n_pos += 1
            if [round(v, 2) for v in d[k]] != e[k]:
                bad.append(dict(where=(q['match'], q['event_id']), what=f'{d["id"]} {k}', py=d[k], js=e[k]))
print(f'C1c {len(js)} passes, acup {len(py)} passes; {n_val} danger values, {n_pos} positions, {len(bad)} mismatches')

s_round = summarize(py, digits=5, tie_tol=0)       # C1c convention, equal distance does not count as closer to R
s_full = summarize(py, tie_tol=0)
same_round = s_round == js_sum
keys4 = [('retained_share', 'retained_ci'), ('robust_over_static', 'robust_over_static_ci'), ('backfire_share', 'backfire_ci'),
         ('def_cos_S', 'def_cos_S_ci'), ('def_cos_R', 'def_cos_R_ci'), ('far_closer_R', 'far_closer_R_ci')]
inside = {k: js_sum[ci][0] <= s_full[k] <= js_sum[ci][1] for k, ci in keys4}
print(f'summary after rounding to the C1c precision is identical to C1c_summary.json  {same_round}')
for k, ci in keys4:
    print(f'  {k:20s} C1c {js_sum[k]:.4f} {js_sum[ci]}  acup full precision {s_full[k]:.4f}  inside interval {inside[k]}')
if not same_round:
    for k in js_sum:
        if s_round.get(k) != js_sum[k]:
            print('   rounded summary differs', k, s_round.get(k), js_sum[k])
out = dict(n_js=len(js), n_py=len(py), n_values=n_val, n_positions=n_pos, n_mismatch=len(bad), mismatches=bad[:50],
           summary_rounded_identical=same_round, summary_full=s_full, inside_c1c_ci=inside)
(py_path.parent / 'check_c1c_artifact.json').write_text(json.dumps(out, indent=1, ensure_ascii=False))
sys.exit(0 if not bad and same_round and all(inside.values()) else 1)
