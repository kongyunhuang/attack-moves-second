"""
blend_multistart.py, the blend plan's searches started again from the other plans' spots, as the multistart run does for the others
============================
The blend plan (acup.blend_plan) starts its one search from the best of three set-ups by its own objective: where the defenders
stood, the robust spots (Ua) and the spots of the plan made for real movement (E). The multistart run (acup.multistart) starts the
static, fixed-reach and robust searches again from the other plans' spots on the passes where those score better on the plan's own
objective. This module does the same for the blend plan, so the comparison stays symmetric:
  count    the blend objective (lam times the mean danger over the planning draws of real movement, plus 1 - lam times the mean
           danger after the solver's replies within 0.875, 1.75 and 3.5 m) at the stored blend spots, the static spots (S) and the
           fixed-reach spots (R), on every pass
  blend    on the passes where S or R scores better than the stored blend spots, the blend search started from S and from R; the
           best of stored and both searches is kept, judged at the six radii (the larger of the two replies), with the test draws
  static   the static search (danger with the attack still) started from the blend spots, on the passes where those score lower with
           the attack still than the static plan after its own multistart run (results/robust/multistart/static.jsonl) or the stored S
Every run resumes from what is already written. The planning and test draws are those of acup.blend_plan (seeds by the place of each pass in src/acup/params/draw_order.json).

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam<lam>.jsonl,
        results/robust/multistart/static.jsonl (when there)
Output  results/robust/multistart_lam<lam>/count.jsonl, blend.jsonl, static_from_blend.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.blend_multistart count --lam 0.5 --workers 11
  PYTHONPATH=src python -u -m acup.blend_multistart blend --lam 0.5 --workers 11
  PYTHONPATH=src python -u -m acup.blend_multistart static --lam 0.5 --workers 11
  PYTHONPATH=src python -m acup.blend_multistart summary --lam 0.5
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .blend_plan import blend_obj, plan_blend
from .converged import PLAN_RADII, level_arrays, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .expected_plan import PLAN_SEED0, mean_draws
from .grid_converge import CAP, plan
from .multistart import judge_all, new_static, read_done
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

_M = None
EPS = 1e-12


def _init():
    global _M
    _M = load_model()


def one(arg):
    mode, r, e, pool, i, lam, bspots, sspots = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    spots = dict(B=np.array(bspots), S=np.array([d['S'] for d in e['defs']]), R=np.array([d['R'] for d in e['defs']]))
    head = dict(match=e['match'], event_id=e['event_id'], index=i, lam=lam)

    def bobj(pos):
        de[dfn, :2] = pos
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam, cfg.att_rounds, CAP, tmp, st))
        de[dfn, :2] = act
        return v

    def frozen(pos):
        de[dfn, :2] = pos
        v = float(danger(att, de, *args))
        de[dfn, :2] = act
        return v

    def judged(pos):
        de[dfn, :2] = pos
        Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
        out = dict(by_radius=judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st), frozen=float(danger(att, de, *args)), test=float(mean_draws(att, de, *args, rec, Pt)),
                   spots=pos.round(4).tolist())
        de[dfn, :2] = act
        return out

    if mode == 'count':
        return dict(head, obj={k: bobj(v) for k, v in spots.items()})
    if mode == 'blend':
        best_v, best_pos, best_from, tried = bobj(spots['B']), spots['B'], 'stored', {}
        for s in ('S', 'R'):
            de[dfn, :2] = spots[s]
            pos = np.empty((len(dfn), 2)); s2 = np.zeros(2, dtype=np.int64)
            v = float(plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, lam,
                                 cfg.att_rounds, pos, s2))
            de[dfn, :2] = act
            tried[s] = dict(obj=v, cap_hit=int(s2[1]))
            if v < best_v - EPS:
                best_v, best_pos, best_from = v, pos, s
        out = dict(head, obj_stored=bobj(spots['B']), obj_from=tried, obj_best=best_v, best_from=best_from, changed=best_from != 'stored')
        if out['changed']:
            out.update(judged(best_pos))
        return out
    # static, started from the blend spots, where they score lower with the attack still than the best static spots so far
    base = np.array(sspots) if sspots is not None else spots['S']
    v0, vb = frozen(base), frozen(spots['B'])
    if vb >= v0 - EPS:
        return dict(head, obj_static_best_so_far=v0, obj_blend_spots=vb, searched=False, changed=False)
    de[dfn, :2] = spots['B']
    pos = np.empty((len(dfn), 2)); s2 = np.zeros(2, dtype=np.int64)
    v = float(plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, s2))
    de[dfn, :2] = act
    out = dict(head, obj_static_best_so_far=v0, obj_blend_spots=vb, searched=True, obj_from_blend=v, cap_hit=int(s2[1]), changed=v < v0 - EPS)
    if out['changed']:
        out.update(judged(pos))
    return out


def run(mode, R, lam, workers):
    out = R / 'robust' / f'multistart_lam{lam:g}'; out.mkdir(parents=True, exist_ok=True)
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    PO = pools(eng)
    B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl')
    assert len(B) == len(eng), f'the blend plan lam {lam:g} needs every pass ({len(B)} of {len(eng)})'
    NS = new_static(R)
    fout = out / {'count': 'count.jsonl', 'blend': 'blend.jsonl', 'static': 'static_from_blend.jsonl'}[mode]
    done = set(read_done(fout))
    pick = None
    if mode == 'blend':   # only where S or R beats the stored blend spots on the blend objective
        cnt = read_done(out / 'count.jsonl')
        assert len(cnt) == len(eng), 'run count first'
        pick = {k for k, q in cnt.items() if min(q['obj']['S'], q['obj']['R']) < q['obj']['B'] - EPS}
    jobs = []
    for i, e in zip(places(eng), eng):
        k = (e['match'], e['event_id'])
        if k in done or (pick is not None and k not in pick):
            continue
        ns = NS.get(k)
        sspots = [ns['spots'][str(d['id'])] for d in e['defs']] if ns and ns.get('changed') else None
        jobs.append((mode, passes[k], e, PO[k], i, lam, B[k]['spots'], sspots))
    print(f'{mode}, lam {lam:g}, {len(jobs)} passes to do ({len(done)} already done), {workers} processes', flush=True)
    t0 = time.time(); n = 0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(one, j) for j in jobs]
        for fu in as_completed(futs):
            f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
            if n % 50 == 0 or n == len(jobs):
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left', flush=True)


def summary(R, lam):
    out = R / 'robust' / f'multistart_lam{lam:g}'
    s = dict(lam=lam)
    cnt = read_done(out / 'count.jsonl')
    if cnt:
        beat = {k: [w for w in ('S', 'R') if q['obj'][w] < q['obj']['B'] - EPS] for k, q in cnt.items()}
        s['count'] = dict(n_passes=len(cnt), S_beats_B=sum('S' in v for v in beat.values()), R_beats_B=sum('R' in v for v in beat.values()),
                          either_beats_B=sum(bool(v) for v in beat.values()),
                          mean_gap_pp=100 * float(np.mean([q['obj']['B'] - min(q['obj']['S'], q['obj']['R']) for k, q in cnt.items() if beat[k]])) if any(beat.values()) else 0.0)
    bl = read_done(out / 'blend.jsonl')
    if bl:
        ch = [q for q in bl.values() if q['changed']]
        s['blend'] = dict(n_searched=len(bl), n_changed=len(ch), from_S=sum(q['best_from'] == 'S' for q in ch), from_R=sum(q['best_from'] == 'R' for q in ch),
                          mean_obj_drop_pp=100 * float(np.mean([q['obj_stored'] - q['obj_best'] for q in bl.values()])),
                          cap_hit=int(sum(t['cap_hit'] for q in bl.values() for t in q['obj_from'].values())))
    stt = read_done(out / 'static_from_blend.jsonl')
    if stt:
        ch = [q for q in stt.values() if q['changed']]
        s['static'] = dict(n_passes=len(stt), n_searched=sum(q['searched'] for q in stt.values()), n_changed=len(ch), mean_drop_pp=100 * float(np.mean([q['obj_static_best_so_far'] - q['obj_from_blend'] for q in ch])) if ch else 0.0,
                           cap_hit=int(sum(q.get('cap_hit', 0) for q in stt.values())))
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['count', 'blend', 'static', 'summary'])
    ap.add_argument('--results', default='results'); ap.add_argument('--lam', type=float, default=0.5); ap.add_argument('--workers', type=int, default=4)
    a = ap.parse_args()
    R = Path(a.results)
    if a.mode != 'summary':
        run(a.mode, R, a.lam, a.workers)
    print(json.dumps(summary(R, a.lam), indent=1))


if __name__ == '__main__':
    main()
