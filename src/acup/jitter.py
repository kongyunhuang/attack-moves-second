"""
jitter.py, the plans when the defenders cannot stand exactly on their spots
============================
A coach cannot place a player to the nearest 10 cm, and the judged danger can change by several points within 0.3 m. On one pass
in five, every moved defender's spot of the static plan (S) and of the robust plan (Ua) is moved to a random point within 0.5 m
(uniform over the disc, three draws per pass and plan, seed 0), and the set-up is judged as everywhere: the danger with the attack
still, and after the reply within 0.875 m and 3.5 m, each the larger of the solver's reply and the reply on a grid of step rad / 28.
The exact spots and staying put are read from results/engine for the same passes.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/jitter/judged.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.jitter --workers 6
  PYTHONPATH=src python -u -m acup.jitter --blend 0.5 --workers 11    (the blend plan lam 0.5, after the main run)
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import movers
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .naive_setups import RADII, judge

JIT_M, DRAWS, EVERY = 0.5, 3, 5
_M = None


def _init():
    global _M
    _M = load_model()


def judge_row(arg):
    r, e, seed = arg[:3]
    bspots = arg[3] if len(arg) > 3 else None   # the blend plan's spots (--blend): only those, with the same draws the static plan got
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    rng = np.random.default_rng(seed)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'])
    for name in (('B',) if bspots is not None else ('S', 'Ua')):
        base = np.array(bspots) if name == 'B' else np.array([d[name] for d in e['defs']])
        draws = []
        for _ in range(DRAWS):
            a = rng.uniform(0, 2 * math.pi, len(dfn)); rr = JIT_M * np.sqrt(rng.uniform(0, 1, len(dfn)))
            de[dfn, :2] = base + np.column_stack([rr * np.cos(a), rr * np.sin(a)])
            draws.append(judge(att, de, args, rec, rcx, rcy, cfg, tmp, st))
            de[dfn, :2] = act
        out[name + '_jit'] = draws
    ix = {rad: e['true_radii'].index(rad) for rad in RADII}
    if bspots is not None:
        return out
    for n, kD in (('stay', 'D0'), ('S', 'D_S'), ('Ua', 'D_Ua')):
        out[n] = dict(D=e[kD], **{f'{rad:g}': e['by_radius'][n][ix[rad]] for rad in RADII})
    return out


def blend_run(R, out, lam, workers):
    """The blend plan's spots moved by the same draws as the static plan's (seed by pass), judged; beside S and staying put from the main run."""
    from .multistart import read_done
    B = read_done(R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl')
    base = {(q['match'], q['event_id']): q for q in map(json.loads, open(out / 'judged.jsonl'))}
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::EVERY]
    print(f'blend lam {lam:g}, {len(eng)} passes (one in {EVERY}), {DRAWS} draws within {JIT_M} m, {workers} processes', flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex:
        rows = list(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e, i, B[(e['match'], e['event_id'])]['spots']) for i, e in enumerate(eng)], chunksize=4))
    with open(out / f'judged_lam{lam:g}.jsonl', 'w') as f:
        for row in rows:
            k = (row['match'], row['event_id']); b = B[k]
            row['B'] = dict(D=b['frozen'], **{f'{rad:g}': b['by_radius'][e_ix] for rad, e_ix in ((0.875, 1), (3.5, 4))})
            f.write(json.dumps(row) + '\n')
    summ = dict(lam=lam, n_passes=len(rows), jitter_m=JIT_M, draws=DRAWS, every=EVERY)
    for rad in ('D', '0.875', '3.5'):
        st = np.array([base[(r['match'], r['event_id'])]['stay'][rad] for r in rows])
        sx = np.array([base[(r['match'], r['event_id'])]['S'][rad] for r in rows]); sj = np.array([[d[rad] for d in base[(r['match'], r['event_id'])]['S_jit']] for r in rows])
        bx = np.array([r['B'][rad] for r in rows]); bj = np.array([[d[rad] for d in r['B_jit']] for r in rows])
        s = dict(stay=float(st.mean()), S=float(sx.mean()), S_jit=float(sj.mean()), B=float(bx.mean()), B_jit=float(bj.mean()),
                 B_worse=float(np.mean(bx > st + 1e-9)), B_jit_worse=float(np.mean(bj > st[:, None] + 1e-9)), B_jit_minus_exact_pp=float((bj.mean() - bx.mean()) * 100))
        s['B_over_S'] = (s['stay'] - s['B']) / (s['stay'] - s['S']) - 1 if rad != 'D' else None
        s['B_over_S_jit'] = (s['stay'] - s['B_jit']) / (s['stay'] - s['S_jit']) - 1 if rad != 'D' else None
        summ[rad] = s
    (out / f'summary_lam{lam:g}.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--blend', type=float, default=None, help='the blend plan of this lam (acup.blend_plan on every pass), after the main run; into judged_lam<lam>.jsonl')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'jitter'; out.mkdir(parents=True, exist_ok=True)
    if a.blend is not None:
        blend_run(R, out, a.blend, a.workers)
        return
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::EVERY]
    print(f'{len(eng)} passes (one in {EVERY}), {DRAWS} draws within {JIT_M} m, {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, row in enumerate(ex.map(judge_row, [(passes[(e['match'], e['event_id'])], e, i) for i, e in enumerate(eng)], chunksize=4)):
            rows.append(row)
            if (i + 1) % 100 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    with open(out / 'judged.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summ = dict(n_passes=len(rows), jitter_m=JIT_M, draws=DRAWS, every=EVERY)
    for rad in ('D', '0.875', '3.5'):
        st = np.array([r['stay'][rad] for r in rows])
        s = dict(stay=float(st.mean()))
        for n in ('S', 'Ua'):
            ex_ = np.array([r[n][rad] for r in rows]); jt = np.array([[d[rad] for d in r[n + '_jit']] for r in rows])
            s[n] = float(ex_.mean()); s[n + '_jit'] = float(jt.mean())
            s[n + '_worse'] = float(np.mean(ex_ > st + 1e-9)); s[n + '_jit_worse'] = float(np.mean(jt > st[:, None] + 1e-9))
            s[n + '_jit_minus_exact_pp'] = float((jt.mean() - ex_.mean()) * 100)
        s['Ua_over_S'] = (s['stay'] - s['Ua']) / (s['stay'] - s['S']) - 1 if rad != 'D' else None
        s['Ua_over_S_jit'] = (s['stay'] - s['Ua_jit']) / (s['stay'] - s['S_jit']) - 1 if rad != 'D' else None
        summ[rad] = s
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
