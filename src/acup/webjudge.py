"""
webjudge.py, the page's values of the six-defender plans, judged in pure fpmath mode so the page's JavaScript gives the same bits
============================
The default results (results/engine, written by acup.promote) were computed in the package's default fpmath mode. The page
computes in pure mode (web/js/fpmath.js), which can differ in the last bit. Here staying put and the stored spots of S, R and
Ua are judged again in pure mode, exactly as the page's judgeReply does (the larger of the solver reply, grid rad / 7 plus local
refinement, and the reply on a grid of step rad / 28, offsets not mirrored), with the danger D with the attack standing still
and the receivers' spots of the larger reply at 3.5 m, for drawing. Each set-up is also judged at every true radius of the
radius table (0, 0.875, 1.75, 2.5, 3.5, 5.25 m; 0 is D), which the page's reach slider reads without computing anything.

Input  results/passes.jsonl, results/engine/engine_passes.jsonl
Output <out>/web_judged.jsonl (one line per pass)

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.webjudge --out results/converged --workers 8
  ACUP_FPMATH=pure PYTHONPATH=src python -u -m acup.webjudge --out results/converged --blend 0.5 --workers 8   (the blend plan lam 0.5 only, its own file)
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .cachecheck import check_compiled
from .converged import JUDGE_DIV, TRUE_RADII, movers, steps, _NO
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, reply
from .reach import disc_grid

_M = None


def judge_pass(r, M, row, bspots=None):
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in row['defs']]
    act = sc.def_[dfn, :2].copy()
    agx, agy, ox, oy = steps(cfg.rad)
    fgx, fgy = disc_grid(cfg.rad / JUDGE_DIV, cfg.rad)
    out = dict(match=row['match'], event_id=row['event_id'], recs=[int(sc.att_ids[k]) for k in rec], plans={})
    setups = (('B', np.array(bspots)),) if bspots is not None else (('stay', act), ('S', np.array([d['S'] for d in row['defs']])), ('R', np.array([d['R'] for d in row['defs']])),
                                                                     ('Ua', np.array([d['Ua'] for d in row['defs']])))
    for name, pos in setups:
        sc.def_[dfn, :2] = pos
        p1, p2 = np.empty((len(rec), 2)), np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
        own = reply(sc.att, sc.def_, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, p1, st)
        fine = reply(sc.att, sc.def_, *args, rec, rcx, rcy, fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, p2, st)
        by = []
        for rd in TRUE_RADII:
            if rd == 0:
                by.append(float(danger(sc.att, sc.def_, *args)))
            elif rd == cfg.rad:
                by.append(float(max(own, fine)))
            else:
                g = steps(rd); fg = disc_grid(rd / JUDGE_DIV, rd); t1 = np.empty((len(rec), 2))
                o2 = reply(sc.att, sc.def_, *args, rec, rcx, rcy, g[0], g[1], cfg.att_rounds, True, g[2], g[3], rd, CAP, t1, st)
                f2 = reply(sc.att, sc.def_, *args, rec, rcx, rcy, fg[0], fg[1], cfg.att_rounds, False, _NO, _NO, rd, CAP, t1, st)
                by.append(float(max(o2, f2)))
        out['plans'][name] = dict(D=float(danger(sc.att, sc.def_, *args)), own=float(own), fine=float(fine), BR=float(max(own, fine)),
                                  reply=(p1 if own >= fine else p2).tolist(), by_radius=by)
        sc.def_[dfn, :2] = act
    out['true_radii'] = list(TRUE_RADII)
    return out


def _init():
    global _M
    _M = load_model()


def _work(job):
    return [judge_pass(r, _M, row, b) for r, row, b in job]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--out', default='results/converged'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--blend', type=float, default=None, help='judge only the blend plan of this lam (acup.blend_plan on every pass), into web_judged_lam<lam>.jsonl')
    a = ap.parse_args()
    if os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('run with ACUP_FPMATH=pure, the mode of the page')
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    Bf = R / 'robust' / 'blend_plan' / f'per_pass_lam{a.blend:g}.jsonl' if a.blend is not None else None
    B = {(b['match'], b['event_id']): b for b in map(json.loads, open(Bf))} if Bf else {}
    items = [(passes[(q['match'], q['event_id'])], q, B[(q['match'], q['event_id'])]['spots'] if B else None) for q in rows]
    jobs = [items[k:k + 8] for k in range(0, len(items), 8)]
    _init(); check_compiled(_M, items[0][0])
    t0, res = time.time(), []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for n, part in enumerate(ex.map(_work, jobs), 1):
            res += part
            if n % 40 == 0 or n == len(jobs):
                print(f'  {len(res)}/{len(items)} passes  {time.time() - t0:.0f} s', flush=True)
    if B:   # the blend plan: its own file, and the gap to its default-mode values (acup.blend_plan)
        with open(out / f'web_judged_lam{a.blend:g}.jsonl', 'w') as f:
            for q in res:
                f.write(json.dumps(q) + '\n')
        g6 = max(abs(x - y) for q, (_, row, _b) in zip(res, items) for x, y in zip(q['plans']['B']['by_radius'], B[(row['match'], row['event_id'])]['by_radius']))
        print(f'{len(res)} passes written to {out / f"web_judged_lam{a.blend:g}.jsonl"}; largest gap to the default-mode blend values {g6:.2e} over all radii', flush=True)
        return
    with open(out / 'web_judged.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    gap = max(abs(q['plans'][n]['BR'] - row[k]) for q, (_, row, _b) in zip(res, items) for n, k in (('stay', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R'), ('Ua', 'BR_Ua')))
    gap6 = max(abs(a - b) for q, (_, row, _b) in zip(res, items) for n in ('stay', 'S', 'R', 'Ua') for a, b in zip(q['plans'][n]['by_radius'], row['by_radius'][n]))
    print(f'{len(res)} passes written to {out / "web_judged.jsonl"}; largest gap to the default-mode values {gap:.2e} at 3.5 m, {gap6:.2e} over all radii', flush=True)


if __name__ == '__main__':
    main()
