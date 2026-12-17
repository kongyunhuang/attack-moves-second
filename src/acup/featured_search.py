"""
featured_search.py, candidates for the main example that hold under every danger model and away from the model's edges
============================
Candidates are the passes of results/engine that led to a shot, where the static plan ends at least 3 points worse than staying
put and the robust plan below staying put (judged at 3.5 m), and where the static plan puts no new attacker offside with the
attack still. For each one this reports
  variants      the static and robust spots judged by each danger model variant (acup.featured_models, parameters fitted once on
                all 20 matches): in how many of the 11 the static plan backfires and the robust plan stays below staying put
  offside 0     the same three set-ups with no offside tolerance (results/robust/offside_tol0, acup.offside_tol)
  key defender  the defender whose move from his static to his robust spot lowers the danger most on its own (acup.api.explain),
                and how far his robust spot is from the ball (the lane term starts 2 m from the ball)
  gainer        the receiver whose contribution rises most from staying put to the static plan after the reply, and whether his
                reply spot under the static or the robust plan lies in the offside tolerance band (0 to 0.2 m beyond the line)
A candidate passes when the static plan backfires and the robust plan stays below staying put in every variant with a lane term
and with no tolerance, the key defender's robust spot is at least 3 m from the ball, the gainer is outside the band under both plans,
and with the attack still the static plan is the lowest of the three (on its own target it must not lose to the other plans). Passing candidates are ranked by (static minus staying put) times (staying put minus robust).

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/danger_model/params/, results/robust/offside_tol0/judged.jsonl
Output  results/converged/featured_search.json and .md

Usage
  ACUP_DATA=... PYTHONPATH=src python -u -m acup.featured_search --workers 6
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .api import explain, stress_test
from .cases import _meta
from .danger import load_model
from .data import data_root, final_third, load_passes
from .mechanisms import evaluate, replies
from .pitch_control import OFFSIDE_TOL, offside_mask

NO_LANE = ('success_nolane', 'success_raw')
_M = None
_V = None


def _init(roots):
    global _M, _V
    _M = load_model()
    _V = {Path(r).parent.name: load_model(r) for r in roots}


def plans_of(e):
    """The plan() layout that acup.api.explain reads, filled from a stored engine row."""
    return dict(defenders=[dict(id=d['id'], static=d['S'], fixed_reach=d['R'], robust=d['Ua']) for d in e['defs']],
                after_reply=dict(fixed_reach=e['BR_R'], robust=e['BR_Ua']))


def in_band(att, de, sc, k):
    """Whether attacker k stands beyond the offside line by more than 0 and at most the tolerance (onside only thanks to it)."""
    xs = np.sort(sc.sgn * de[:, 0])
    line = max(xs[-2], sc.sgn * sc.bx, 0.0)
    x = sc.sgn * att[k, 0]
    return bool(line < x <= line + OFFSIDE_TOL)


def one(arg):
    r, e = arg
    out = dict(match=e['match'], event_id=e['event_id'], stay=e['BR0'], S=e['BR_S'], Ua=e['BR_Ua'], D0=e['D0'], D_S=e['D_S'], D_R=e['D_R'], D_Ua=e['D_Ua'])
    S = {str(d['id']): d['S'] for d in e['defs']}; U = {str(d['id']): d['Ua'] for d in e['defs']}
    var = {}
    for name, M in _V.items():
        s, u = stress_test(r, S, M, (3.5,)), stress_test(r, U, M, (3.5,))
        var[name] = dict(stay=s['staying_put'][0], S=s['set_up'][0], Ua=u['set_up'][0])
    out['variants'] = var
    ex = explain(r, _M, plans_of(e))
    kd = ex['key_defender']
    out['key_defender'] = kd['id'] if kd else None
    if kd:
        u = next(d['Ua'] for d in e['defs'] if d['id'] == kd['id'])
        out['key_defender_ball_m'] = float(np.hypot(u[0] - r['ball'][0], u[1] - r['ball'][1]))
    sc, dfn, rec, RP = replies(r, e, _M)
    att = sc.att
    a0, aS = att.copy(), att.copy(); a0[rec, :2] = RP['stay']['pos']; aS[rec, :2] = RP['S']['pos']
    d0 = sc.def_.copy(); d0[dfn, :2] = RP['stay']['def_']; dS = sc.def_.copy(); dS[dfn, :2] = RP['S']['def_']
    c0, cS = evaluate(a0, d0, sc, _M)['c'], evaluate(aS, dS, sc, _M)['c']
    k = int(np.argmax(cS - c0))
    aU = att.copy(); aU[rec, :2] = RP['Ua']['pos']; dU = sc.def_.copy(); dU[dfn, :2] = RP['Ua']['def_']
    out.update(gainer=int(sc.att_ids[k]), gainer_band_S=in_band(aS, dS, sc, k), gainer_band_Ua=in_band(aU, dU, sc, k))
    off0 = np.empty(att.shape[0], dtype=np.bool_); offS = np.empty(att.shape[0], dtype=np.bool_)
    offside_mask(att, sc.def_, sc.def_gk, sc.bx, sc.by, off0)
    ds = sc.def_.copy(); ds[dfn, :2] = RP['S']['def_']
    offside_mask(att, ds, sc.def_gk, sc.bx, sc.by, offS)
    out['new_offside'] = int(((~off0) & offS & (np.arange(att.shape[0]) != sc.passer)).sum())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    a = ap.parse_args()
    R = Path(a.results)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    cand = [e for e in rows if e['lead_to_shot'] and e['BR_S'] - e['BR0'] >= 0.03 and e['BR_Ua'] < e['BR0'] - 1e-9]
    t0 = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'offside_tol0' / 'judged.jsonl'))}
    first = R / 'robust' / 'danger_model' / 'params'
    roots = [str(p / str(cand[0]['match'])) for p in sorted(first.iterdir()) if p.is_dir() and p.name != 'base']
    print(f'{len(cand)} candidates, {len(roots)} danger model variants', flush=True)
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(roots,)) as ex:
        res = list(ex.map(one, [(passes[(e['match'], e['event_id'])], e) for e in cand]))
    info, _ = _meta(sorted({x['match'] for x in res}), data_root())
    for x in res:
        z = t0[(x['match'], x['event_id'])]
        x['tol0'] = dict(stay=z['stay']['3.5'], S=z['S']['3.5'], Ua=z['Ua']['3.5'])
        lane = {k: v for k, v in x['variants'].items() if k not in NO_LANE}
        x['n_variants'] = len(x['variants'])
        x['n_S_backfires'] = sum(v['S'] > v['stay'] + 1e-9 for v in x['variants'].values())
        x['n_Ua_below'] = sum(v['Ua'] < v['stay'] - 1e-9 for v in x['variants'].values())
        x['holds_lane_variants'] = all(v['S'] > v['stay'] + 1e-9 and v['Ua'] < v['stay'] - 1e-9 for v in lane.values())
        x['holds_tol0'] = x['tol0']['S'] > x['tol0']['stay'] + 1e-9 and x['tol0']['Ua'] < x['tol0']['stay'] - 1e-9
        x['score'] = (x['S'] - x['stay']) * (x['stay'] - x['Ua']) * 1e4
        x['static_best_frozen'] = bool(x['D_S'] <= x['D_Ua'] + 1e-12 and x['D_S'] <= x['D_R'] + 1e-12)   # with the attack still the static plan must be the lowest, or the figure's first column shows it losing on its own target
        x['passes'] = bool(x['static_best_frozen'] and x['new_offside'] == 0 and x['holds_lane_variants'] and x['holds_tol0'] and x.get('key_defender_ball_m', 0) >= 3
                           and not x['gainer_band_S'] and not x['gainer_band_Ua'])
        mi = info[x['match']]
        x['fixture'] = f"{mi['home']} v {mi['away']}"
        x['key_defender_name'] = mi['names'].get(x['key_defender']); x['gainer_name'] = mi['names'].get(x['gainer'])
    res.sort(key=lambda x: (not x['passes'], -x['score']))
    dst = R / 'converged'
    (dst / 'featured_search.json').write_text(json.dumps(res, indent=1))
    L = ['# Main example candidates, checked under every danger model and away from the model\'s edges', '',
         'Candidates led to a shot, the static plan is at least 3 points worse than staying put and the robust plan below it (3.5 m, judged). '
         'Variants count the 11 danger models in which the static plan backfires and the robust plan stays below staying put; offside 0 is the main model with no tolerance.', '',
         '| pass | fixture | stay, static, robust | attack still, stay, static, robust | variants S backfires, Ua below | offside 0, stay, static, robust | key defender, robust spot to ball | gainer, in band S, Ua | new offside | passes | score |', '|---|---|---|---|---|---|---|---|---|---|---|']
    for x in res:
        L.append(f"| {x['match']} {x['event_id']} | {x['fixture']} | {100 * x['stay']:.1f}, {100 * x['S']:.1f}, {100 * x['Ua']:.1f} | {100 * x['D0']:.1f}, {100 * x['D_S']:.1f}{'' if x['static_best_frozen'] else ' (not lowest)'}, {100 * x['D_Ua']:.1f} | {x['n_S_backfires']}, {x['n_Ua_below']} of {x['n_variants']} | "
                 f"{100 * x['tol0']['stay']:.1f}, {100 * x['tol0']['S']:.1f}, {100 * x['tol0']['Ua']:.1f} | {x['key_defender_name']}, {x.get('key_defender_ball_m', float('nan')):.1f} m | "
                 f"{x['gainer_name']}, {'yes' if x['gainer_band_S'] else 'no'}, {'yes' if x['gainer_band_Ua'] else 'no'} | {x['new_offside']} | {'yes' if x['passes'] else 'no'} | {x['score']:.1f} |")
    (dst / 'featured_search.md').write_text('\n'.join(L) + '\n')
    print('\n'.join(L))


if __name__ == '__main__':
    main()
