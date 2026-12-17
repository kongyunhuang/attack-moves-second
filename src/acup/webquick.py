"""
webquick.py, the interactive page's data for one pass, so the quickstart can open the page on the featured pass
============================
The full page data (acup.webdata) needs every result of the pipeline. This builds the same files for one pass from what the
quickstart has: its passes of one match, the states before release and the plans of acup.api for the pass (plan.json). The page's
values are judged again in pure fpmath mode as acup.webjudge does (staying put, the static, fixed-reach and reaction-only plans and
the robust plan), the single-defender analysis of every moved defender is run as acup.converged_single does, with the robust plan
for him alone as acup.single_blend gives it (its draws from the other attacking-third passes of the match, as acup.api.robust_draws),
and the clip, the roster and the pitch are packed by the functions of acup.webdata. The page then opens on that pass in the full view; it has no
first-screen moments and no figures over all passes, and says so. When <out> already holds the page data of the full pipeline, nothing
is written unless --force is given (the full data comes back with acup.webdata).

Input   <quick>/passes.jsonl and prev_states.jsonl (acup.data), <quick>/plan.json (acup.api plan), the match files under ACUP_DATA,
        src/acup/params
Output  <out>/index.js, matches/<match>.js, pitch_<length>.js, selfcheck.js

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.webquick --quick results/quickstart --match 1996435 --event 8_828 --out web/data
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from . import single_blend as SB
from . import webdata as W
from .api import robust_draws
from .converged import TRUE_RADII, movers
from .converged_single import single_pass
from .danger import load_model
from .data import data_root, final_third, load_passes
from .engine import Config
from .expected_plan import PLAN_SEED0
from .webjudge import judge_pass


def key_defender(r, M, row, bspots):
    """The moved defender whose move alone from his static spot to his robust spot lowers the danger after the reaction within 3.5 m
    most (the larger of the two reactions), as the case library's into_S_B."""
    from .converged import JUDGE_DIV, fine_reply, steps
    from .grid_converge import CAP, reply
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    S = np.array([d['S'] for d in row['defs']]); B = np.array(bspots)
    agx, agy, ox, oy = steps(cfg.rad)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    best = None
    for q in range(len(dfn)):
        if np.hypot(*(S[q] - B[q])) <= 1e-9:
            continue
        pos = S.copy(); pos[q] = B[q]
        de[dfn, :2] = pos
        v = max(reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st),
                fine_reply(att, de, args, rec, rcx, rcy, cfg.rad, cfg.att_rounds, JUDGE_DIV, tmp, st))
        de[dfn, :2] = act
        if best is None or v < best[0]:
            best = (v, int(sc.def_ids[dfn[q]]))
    return best[1] if best else None


def build(quick, match, event, out):
    t0 = time.time()
    assert W.MODE == 'pure', 'the page reproduces these values bit for bit only in pure mode, set ACUP_FPMATH=pure'
    quick, out = Path(quick), Path(out)
    root = data_root()
    recs = [r for r in final_third(load_passes(quick / 'passes.jsonl')) if r['match'] == match]
    r = next(q for q in recs if q['event_id'] == event)
    prev = {(q['match'], q['event_id']): q for q in load_passes(quick / 'prev_states.jsonl')}
    p = json.loads((quick / 'plan.json').read_text())
    assert p['match'] == match and p['event_id'] == event and p.get('robust_plan'), 'plan.json must hold the robust plan of this pass'
    M = load_model()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, Config())
    D = {d['id']: d for d in p['defenders']}
    defs = [dict(id=int(sc.def_ids[k]), det=bool(sc.def_det[k]), c=[float(dcx[q]), float(dcy[q])], act=[float(v) for v in sc.def_[k, :2]],
                 S=D[int(sc.def_ids[k])]['static'], R=D[int(sc.def_ids[k])]['fixed_reach'], Ua=D[int(sc.def_ids[k])]['robust_reaction_only'])
            for q, k in enumerate(dfn)]
    row = dict(match=match, event_id=event, n_def=len(dfn), n_att=len(rec), lead_to_shot=r['lead_to_shot'], y=r['y'], defs=defs,
               recs=[dict(id=int(sc.att_ids[k]), det=bool(sc.att_det[k]), c=[float(rcx[q]), float(rcy[q])], act=[float(v) for v in sc.att[k, :2]])
                     for q, k in enumerate(rec)])
    bspots = np.array([D[d['id']]['robust'] for d in defs]).round(4).tolist()   # stored to 1e-4 m as acup.blend_plan does, so the values equal the full page's
    print(f'pass {match} {event}, {len(defs)} moved defenders; judging the plans in pure mode', flush=True)
    w = judge_pass(r, M, row); wb = judge_pass(r, M, row, bspots)
    assert w['true_radii'] == list(TRUE_RADII)
    print(f'  done in {time.time() - t0:.0f} s; the single-defender analysis of {len(defs)} defenders', flush=True)
    cases = single_pass(r, M, [d['id'] for d in defs])
    print(f'  done in {time.time() - t0:.0f} s; the robust plan for each of them alone', flush=True)
    pool, seed, _ = robust_draws(r, M, None, recs)   # the pool and place of the published results, as acup.api plan used
    SB._M = M
    blend = {b['defender']: b for b in SB.one_pass((r, cases, pool, seed - PLAN_SEED0))}
    sg = {str(c['defender']): dict(c, B=blend[c['defender']]['B'], B_D=blend[c['defender']]['B_D'], B_max=blend[c['defender']]['B_max'])
          for c in cases}   # as acup.webdata merges results/converged/single_blend into the single-defender cases
    print(f'  done in {time.time() - t0:.0f} s; packing the clip', flush=True)
    res = {(match, event): W.page_entry(row, w, wb, bspots, sg)}
    res[(match, event)]['key_def'] = key_defender(r, M, row, bspots)   # the page opens on him, as on the full page
    r['prev_states'] = {k: prev[(match, event)][k] for k in ('5', '15', '20')}
    data, summary, rows = W.build_match(match, [r], res, prev, root, {'default': {(match, event)}, 'featured': {(match, event)}})   # so the page's scene list finds it
    out.mkdir(parents=True, exist_ok=True)
    W.write_js(out / 'matches' / f'{match}.js', 'addMatch', data)
    summary['pose'] = False
    W.build_pitch(summary['L'], 68, out)
    params = Path(W.__file__).resolve().parent / 'params'
    model = dict(cal=json.loads((params / 'calibration_metrics.json').read_text())['final_params']['target'],
                 threat=json.loads((params / 'threat_surface.json').read_text()), choice=json.loads((params / 'choice_model.json').read_text()))
    facts = {}
    ch = model['choice']
    facts['choice.cv_top1'] = ch.get('cv_top1'); facts['choice.uniform_top1'] = ch.get('uniform_top1')
    cal = json.loads((params / 'calibration_metrics.json').read_text())
    fin = cal['all'].get('target_lane') or cal['all'].get('target_distance_corrected')
    if fin:
        facts['arrival.auc'] = fin['auc']; facts['arrival.ece'] = fin['ece']; facts['arrival.n'] = fin['n']
    model['threat'] = {k: model['threat'][k] for k in ('x_edges', 'y_edges_abs', 'V')}
    model['choice'] = dict(coef=model['choice']['coef'])
    W.write_js(out / 'index.js', 'addIndex', dict(matches=[summary], rows=rows, model=model, reach=None, facts=facts, defaults=[[match, event]], challenge=[],
                                                   quick=True, joints=W.JOINTS, skeleton=[[W.JOINTS.index(x), W.JOINTS.index(y)] for x, y in W.SKELETON],
                                                   pre=W.PRE, post=W.POST))
    e = res[(match, event)]
    W.write_js(out / 'selfcheck.js', 'addSelfcheck', dict(scenes=[[match, event, 'quickstart']],
                                                          ref=[{k: e[k] for k in ('D0', 'BR0', 'D_S', 'BR_S', 'D_R', 'BR_R')}]))
    print(f'page data for {match} {event} written to {out} in {time.time() - t0:.0f} s; open web/index.html', flush=True)
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', default='results/quickstart'); ap.add_argument('--match', type=int, default=1996435); ap.add_argument('--event', default='8_828')
    ap.add_argument('--out', default='web/data'); ap.add_argument('--force', action='store_true', help='replace the full page data in --out')
    a = ap.parse_args()
    idx = Path(a.out) / 'index.js'
    if idx.exists() and not a.force and '"quick":true' not in idx.read_text():
        print(f'{a.out} holds the page data of the full pipeline, left as it is (pass --force to replace it with this one pass)', flush=True)
        return
    build(a.quick, a.match, a.event, a.out)


if __name__ == '__main__':
    main()
