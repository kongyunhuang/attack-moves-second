"""
moved_v0.py, the plans judged again with the moved defenders standing still
============================
The model keeps a moved defender's velocity at his new spot, as if he arrived running. This judges the stored static (S),
fixed-reach (R) and robust (Ua) spots again with the velocity of every moved defender set to zero (staying put is unchanged), not
searched again, as everywhere else: the danger with the attack still, and after the larger of the two replies within 0.875, 1.75,
2.5, 3.5 and 5.25 m (acup.api.stress_test). One pass in five by default (682 passes, the sample of acup.jitter). Written pass by pass;
a run started again skips the passes already written.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/moved_v0/per_pass.jsonl and summary.json; with --blend, per_pass_lam<lam>.jsonl and summary_lam<lam>.json

Usage
  PYTHONPATH=src python -u -m acup.moved_v0 --workers 11            (one pass in five)
  PYTHONPATH=src python -u -m acup.moved_v0 --every 1 --workers 11  (every pass)
  PYTHONPATH=src python -m acup.moved_v0 --summary
  PYTHONPATH=src python -u -m acup.moved_v0 --blend 0.5 --workers 11   (the blend plan lam 0.5 on the same passes, after the main run)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII, movers
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .multistart import judge_all, read_done

PLANS = ('S', 'R', 'Ua')
_M = None


def _init():
    global _M
    _M = load_model()


def one(arg):
    r, e = arg[:2]
    bspots = arg[2] if len(arg) > 2 else None   # the blend plan's spots: judge only those (--blend)
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    keep = de[dfn].copy()
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'], n_moved={})
    for p in (('B',) if bspots is not None else PLANS):
        pos = np.array(bspots) if p == 'B' else np.array([d[p] for d in e['defs']])
        moved = np.hypot(*(pos - keep[:, :2]).T) > 1e-9
        de[dfn, :2] = pos
        de[dfn[moved], 2] = 0.0; de[dfn[moved], 3] = 0.0
        out[p] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        out['n_moved'][p] = int(moved.sum())
        de[dfn] = keep
    return out


def summary(R):
    rows = list(read_done(R / 'robust' / 'moved_v0' / 'per_pass.jsonl').values())
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(0); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    keys = ['D' if r == 0 else f'{r:g}' for r in TRUE_RADII]
    s = dict(n_passes=len(rows), n_moved={p: float(np.mean([q['n_moved'][p] for q in rows])) for p in PLANS})
    for j, key in enumerate(keys):
        X = {p: np.array([eng[(q['match'], q['event_id'])]['by_radius'][p][j] for q in rows]) for p in ('stay',) + PLANS}
        for p in PLANS:
            X[p + '_v0'] = np.array([q[p][j] for q in rows])
        b = {p: float(X[p].mean()) for p in X}
        for p in PLANS:
            for v in ('', '_v0'):
                b[p + v + '_worse'] = float(np.mean(X[p + v] > X['stay'] + 1e-9)); b[p + v + '_worse_1pp'] = float(np.mean(X[p + v] >= X['stay'] + 0.01))
        for v in ('', '_v0'):
            g = lambda ix, v=v: float((X['stay'][ix] - X['Ua' + v][ix]).mean() / (X['stay'][ix] - X['S' + v][ix]).mean() - 1)
            c = [g(ix) for ix in boot]
            b['Ua' + v + '_over_S' + v] = g(np.arange(len(rows))); b['Ua' + v + '_over_S' + v + '_ci'] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
        s[key] = b
    (R / 'robust' / 'moved_v0' / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def summary_blend(R, lam):
    """The blend plan beside S, R and Ua: its stored judged values (acup.blend_plan) and the same with the moved defenders standing
    still, on the passes of the main run, with S and S standing still from that run."""
    out = R / 'robust' / 'moved_v0'
    rows = list(read_done(out / f'per_pass_lam{lam:g}.jsonl').values())
    base = read_done(out / 'per_pass.jsonl')
    B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl')
    eng = {(e['match'], e['event_id']): e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    rows = [q for q in rows if (q['match'], q['event_id']) in base]
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(0); boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    s = dict(lam=lam, n_passes=len(rows), n_moved_B=float(np.mean([q['n_moved']['B'] for q in rows])))
    for j, key in enumerate(['D' if r == 0 else f'{r:g}' for r in TRUE_RADII]):
        k_ = [(q['match'], q['event_id']) for q in rows]
        X = dict(stay=np.array([eng[k]['by_radius']['stay'][j] for k in k_]), S=np.array([eng[k]['by_radius']['S'][j] for k in k_]),
                 S_v0=np.array([base[k]['S'][j] for k in k_]), B=np.array([B[k]['by_radius'][j] for k in k_]), B_v0=np.array([q['B'][j] for q in rows]))
        b = {p: float(X[p].mean()) for p in X}
        for p in ('B', 'B_v0'):
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9)); b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
        for v in ('', '_v0'):
            g = lambda ix, v=v: float((X['stay'][ix] - X['B' + v][ix]).mean() / (X['stay'][ix] - X['S' + v][ix]).mean() - 1)
            c = [g(ix) for ix in boot]
            b['B' + v + '_over_S' + v] = g(np.arange(len(rows))); b['B' + v + '_over_S' + v + '_ci'] = [float(np.percentile(c, 2.5)), float(np.percentile(c, 97.5))]
        s[key] = b
    (out / f'summary_lam{lam:g}.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--every', type=int, default=5); ap.add_argument('--summary', action='store_true')
    ap.add_argument('--blend', type=float, default=None, help='judge the blend plan of this lam instead (acup.blend_plan on every pass), into per_pass_lam<lam>.jsonl')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'moved_v0'; out.mkdir(parents=True, exist_ok=True)
    if a.blend is not None:
        if not a.summary:
            passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
            B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{a.blend:g}.jsonl')
            eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.every]
            fout = out / f'per_pass_lam{a.blend:g}.jsonl'; done = set(read_done(fout))
            left = [e for e in eng if (e['match'], e['event_id']) not in done]
            print(f'blend lam {a.blend:g}, {len(eng)} passes (one in {a.every}; {len(eng) - len(left)} already done), {a.workers} processes', flush=True)
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
                futs = [ex.submit(one, (passes[(e['match'], e['event_id'])], e, B[(e['match'], e['event_id'])]['spots'])) for e in left]
                for n, fu in enumerate(as_completed(futs), 1):
                    f.write(json.dumps(fu.result()) + '\n'); f.flush()
                    if n % 50 == 0 or n == len(left):
                        print(f'  {n}/{len(left)} passes', flush=True)
        s = summary_blend(R, a.blend)
        print(json.dumps({k: s[k] for k in ('n_passes', '3.5', '0.875')}, indent=1))
        return
    if not a.summary:
        passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
        eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.every]
        fout = out / 'per_pass.jsonl'; done = set(read_done(fout))
        left = [e for e in eng if (e['match'], e['event_id']) not in done]
        print(f'{len(eng)} passes (one in {a.every}; {len(eng) - len(left)} already done), {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, (passes[(e['match'], e['event_id'])], e)) for e in left]
            for fu in as_completed(futs):
                f.write(json.dumps(fu.result()) + '\n'); f.flush(); n += 1
                if n % 50 == 0 or n == len(left):
                    el = time.time() - t0
                    print(f'  {n}/{len(left)} passes  {el:.0f} s, about {el / n * (len(left) - n):.0f} s left', flush=True)
    s = summary(R)
    print(json.dumps({k: s[k] for k in ('n_passes', 'n_moved', '3.5', '0.875')}, indent=1))


if __name__ == '__main__':
    main()
