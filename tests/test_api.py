"""
test_api.py, checks of the three entry points of acup.api against the stored default results
============================
plan on one pass must give the same spots and values as the stored results, the static, fixed-reach and reaction-only plans as
results/engine (built by acup.promote from the converged runs) and the robust plan as results/robust/blend_plan/per_pass_lam0.5.jsonl;
the pool of real deviations rebuilt from the passes of the match (the way the quickstart, which has no results/engine, gets it) must
equal the one read from results/engine bit for bit. stress_test with the stored static spots must give back the stored BR_S at 3.5 m
and D_S with the attack still, it must accept spots for any subset of defenders and reject players who are not defenders; explain
on the main example (cases.FEATURED[0], 1996435 8_828) with the reaction-only spots must name the defender the case library names (the largest drop when one defender
of the static plan takes his reaction-only spot). stress_test with real= must give back the stored values under the test draws of
real movement for the stored robust spots and for staying put.

Input  results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
       results/robust/expected_plan/per_pass.jsonl, results/evidence/cases.json
Output prints each check, exits non-zero on a failure. Without those results files (a fresh clone before scripts/reproduce.sh, or
       after the quickstart alone, which writes only results/quickstart) it says which are missing and stops with exit code 0, as a skip; under pytest
       it is one test, the quick checks, skipped the same way.

Usage
  PYTHONPATH=src python -u tests/test_api.py            (a few minutes, plan is most of it)
  PYTHONPATH=src python -u tests/test_api.py --quick    (skips plan)
  PYTHONPATH=src python -m pytest tests                 (pytest is a development tool, not in requirements.txt: pip install pytest)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np   # noqa: E402
from acup.api import _config, _model, _rows_from_records, explain, plan, robust_draws, stress_test   # noqa: E402
from acup.data import final_third, load_passes   # noqa: E402
from acup.cases import FEATURED   # noqa: E402
from acup.real_moves import deviations, draw_order   # noqa: E402

MAIN = tuple(FEATURED[0])   # the README's main example, the first featured pass of the case library
NEEDED = ('passes.jsonl', 'engine/engine_passes.jsonl', 'robust/blend_plan/per_pass_lam0.5.jsonl', 'robust/expected_plan/per_pass.jsonl', 'evidence/cases.json')


def missing():
    """The results files the checks read that are not there."""
    return [f'results/{f}' for f in NEEDED if not (ROOT / 'results' / f).exists()]


def test_api():
    """Under pytest, the quick checks (plan left out), skipped when the results are not there."""
    import pytest
    if missing():
        pytest.skip('results not found: ' + ', '.join(missing()))
    assert run(quick=True) == 0


def main():
    if missing():
        print('skipped, these results files are not there: ' + ', '.join(missing()) + ' (scripts/reproduce.sh builds them)', flush=True)
        sys.exit(0)
    sys.exit(1 if run('--quick' in sys.argv) else 0)


def run(quick):
    """Every check; returns the number that failed."""
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(ROOT / 'results' / 'passes.jsonl'))}
    eng = {(q['match'], q['event_id']): q for q in map(json.loads, open(ROOT / 'results' / 'engine' / 'engine_passes.jsonl'))}
    r, row = passes[MAIN], eng[MAIN]
    fails = 0

    def check(name, ok):
        nonlocal fails
        print(f"{'ok  ' if ok else 'FAIL'} {name}", flush=True)
        fails += not ok

    S = {d['id']: d['S'] for d in row['defs']}
    st = stress_test(r, S)
    check('stress_test, stored S gives back BR_S at 3.5 m and D_S with the attack still', st['set_up'][-1] == row['BR_S'] and st['set_up'][0] == row['D_S'])
    check('stress_test, staying put gives back BR0 and D0', st['staying_put'][-1] == row['BR0'] and st['staying_put'][0] == row['D0'])
    check('stress_test, S is flagged worse than staying put at 3.5 m on the main example', st['worse_than_staying_put'][-1])
    one = next(iter(S))
    st1 = stress_test(r, {str(one): S[one]})
    check('stress_test, accepts one defender with a string id', len(st1['set_up']) == 4)
    try:
        stress_test(r, {123456789: [0.0, 0.0]})
        check('stress_test, rejects a player who is not a defender', False)
    except ValueError:
        check('stress_test, rejects a player who is not a defender', True)
    stored = dict(defenders=[dict(id=d['id'], static=d['S'], fixed_reach=d['R'], robust=d['Ua']) for d in row['defs']],
                  after_reply=dict(staying_put=row['BR0'], static=row['BR_S'], fixed_reach=row['BR_R'], robust=row['BR_Ua']))
    ex = explain(r, plans=stored)   # the case library compares the static plan with the reaction-only plan
    case = json.loads((ROOT / 'results' / 'evidence' / 'cases.json').read_text())['cases']['featured'][0]
    best = min(case['swap_one'], key=lambda s: s['into_S_Ua'])
    check(f"explain with the reaction-only spots, key defender is {best['name']} as in the case library", ex['key_defender']['id'] == best['id'] and ex['key_defender']['after_swap'] == best['into_S_Ua'])
    check('explain, the static plan backfires and the judged values match the stored ones', ex['static_backfires'] and ex['staying_put'] == row['BR0'] and ex['static'] == row['BR_S'])
    # the pool rebuilt from the passes of the match equals the one read from results/engine, bit for bit (the quickstart's way)
    pool, seed, src = robust_draws(r)
    same = [q for q in passes.values() if q['match'] == MAIN[0]]
    order = draw_order()
    rows = sorted(_rows_from_records(same, _model(None), _config(None)), key=lambda e: order[(e['match'], e['event_id'])])
    pool2 = np.array([d for e in rows if e['event_id'] != MAIN[1] for d in deviations(e)])
    check(f'robust_draws, pool from results/engine ({len(pool)} deviations) equals the pool rebuilt from the passes of the match, seed {seed} is the place in draw_order.json',
          src == 'results/engine' and pool.shape == pool2.shape and bool(np.all(pool == pool2)) and seed == 101000 + order[MAIN])
    # the test of real movement in stress_test: the stored robust spots under the published test draws give back the stored test value,
    # staying put the one of acup.expected_plan, with the pool from results/engine and with the pool rebuilt from the passes of the match
    B = {(q['match'], q['event_id']): q for q in map(json.loads, open(ROOT / 'results' / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}[MAIN]
    E = {(q['match'], q['event_id']): q for q in map(json.loads, open(ROOT / 'results' / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}[MAIN]
    Bsp = {d['id']: xy for d, xy in zip(row['defs'], B['spots'])}
    rm = stress_test(r, Bsp, real=True)['real_movement']
    rm2 = stress_test(r, Bsp, real=dict(records=same))['real_movement']
    gap = max(abs(rm['set_up'] - B['test']), abs(rm['staying_put'] - E['test']['stay']))
    check(f"stress_test real, the stored robust spots and staying put give back the stored test values (largest gap {gap:.1e}), seed {rm['seed']} = 1000 plus the place",
          gap < 1e-12 and rm['seed'] == 1000 + order[MAIN] and not rm['worse_than_staying_put'])
    check('stress_test real, the same with the pool rebuilt from the passes of the match', rm2['set_up'] == rm['set_up'] and rm2['staying_put'] == rm['staying_put'])
    if not quick:
        p = plan(r)
        same = all(d['static'] == e['S'] and d['fixed_reach'] == e['R'] and d['robust_reaction_only'] == e['Ua'] for d, e in zip(p['defenders'], row['defs']))
        check('plan, spots of the static, fixed-reach and reaction-only plans equal results/engine', same)
        check('plan, their values after the reply equal results/engine', [p['after_reply'][k] for k in ('staying_put', 'static', 'fixed_reach', 'robust_reaction_only')] == [row[k] for k in ('BR0', 'BR_S', 'BR_R', 'BR_Ua')])
        gap = max(abs(a - b) for d, s_ in zip(p['defenders'], B['spots']) for a, b in zip(d['robust'], s_))
        check(f'plan, robust spots equal results/robust/blend_plan (stored to 1e-4 m, largest gap {gap:.1e} m)', gap < 1e-9)
        k35 = row['true_radii'].index(3.5)
        check('plan, robust values with the attack still and after the reply within 3.5 m equal the stored ones',
              abs(p['still']['robust'] - B['frozen']) < 1e-12 and abs(p['after_reply']['robust'] - B['by_radius'][k35]) < 1e-12)
        check(f"plan, the robust search started from the same set-up as the stored run ({B['start']})",
              p['robust_plan']['start'] == {'stay': 'staying_put', 'Ua': 'robust_reaction_only', 'E': 'planned_for_real_movement'}[B['start']])
        check('plan, every robust spot within the reachable disc', all(((d['robust'][0] - d['centre'][0]) ** 2 + (d['robust'][1] - d['centre'][1]) ** 2) ** 0.5 <= p['reach_radius'] + 1e-9 for d in p['defenders']))
        ex2 = explain(r, plans=p)   # the key defender of the robust plan, for the record
        print(f"     explain with the robust plan, key defender {ex2['key_defender']['id']} ({ex2['key_defender']['after_swap']:.4f} after the swap)", flush=True)
    print(f'{fails} failed', flush=True)
    return fails


if __name__ == '__main__':
    main()
