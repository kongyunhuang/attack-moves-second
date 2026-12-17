"""
real_moves.py, the plans against attackers who move the way real receivers move, with no search
============================
A control that is not adversarial. For every attacking-third pass, each reacting receiver is put at the centre of his reachable
disc (where his run was taking him, from his state one second before release) plus a real deviation: the gap between where a
receiver stood at release and the centre of his disc, drawn from the receivers of the other passes of the same match (detected
receivers only, turned to the attacking direction, so its length and its direction are both real). 20 draws per pass; nothing is
searched, the danger is read with the defence at the actual positions (staying put) and at the stored static (S), fixed-reach (R)
and robust (Ua) spots. A check row puts every receiver back at his own real position, which gives the stored danger with the
attack still (D0, D_S, D_R, D_Ua) exactly.
The draws of a pass are seeded by its place in results/engine/engine_passes.jsonl, and its pool lists the other passes of its match
in that order. The order is fixed by src/acup/params/draw_order.json (acup.promote writes results/engine in it), so the same draws
come out on every machine and every run. The environment variable ACUP_SEED_OFFSET (0 by default) adds to the seed bases here and in
acup.expected_plan, for a check with another set of draws.
Reported per plan: the mean danger, how much more danger the robust plan removes than the static plan (with a match bootstrap
interval), and the share of passes where a plan is worse than staying put, on the mean of the 20 draws and on single draws, with no
margin and with a margin of one point.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/real_moves/per_pass.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.real_moves --workers 3
"""
import argparse
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import movers
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config

DRAWS = 20
SEED0 = 1000 + int(os.environ.get('ACUP_SEED_OFFSET', 0))   # pass i of results/engine draws with seed SEED0 + i; ACUP_SEED_OFFSET moves every base (a check that the results do not hang on one set of draws)
PLANS = ('stay', 'S', 'R', 'Ua')
ORDER_FILE = Path(__file__).resolve().parent / 'params' / 'draw_order.json'
_M = None


def draw_order():
    """(match, event_id) -> place of the pass in results/engine/engine_passes.jsonl, from params/draw_order.json; the place seeds the
    pass's draws and orders the pools of its match."""
    return {(int(m), str(ev)): i for i, (m, ev) in enumerate(json.loads(ORDER_FILE.read_text())['passes'])}


def places(eng):
    """The place of each row of results/engine in params/draw_order.json, which seeds its draws. On the full run it is the row's
    line (acup.promote writes that order); on a run over some of the matches it is still the full run's place, so those passes
    draw as in the full run. A pass that is not in the file (another data set) keeps its line."""
    order = draw_order()
    return [order.get((e['match'], e['event_id']), i) for i, e in enumerate(eng)]


def _init():
    global _M
    _M = load_model()


def deviations(e):
    """The real deviations of the detected receivers of one pass, in the attacking direction (sgn applied, as the page's V)."""
    s = e['sgn']
    return [(s * (q['act'][0] - q['c'][0]), s * (q['act'][1] - q['c'][1])) for q in e['recs'] if q['det']]


def draw_positions(pool, sgn, rcx, rcy, seed, n=DRAWS):
    """The receivers' positions for n draws, shape (n, receivers, 2): the centre of each run plus a deviation drawn from the pool,
    turned to the attacking direction. The same seed gives the same draws in every module that uses it."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, len(rcx), 2))
    for t in range(n):
        d = pool[rng.integers(len(pool), size=len(rcx))] * sgn
        out[t, :, 0] = rcx + d[:, 0]
        out[t, :, 1] = rcy + d[:, 1]
    return out


def pools(eng):
    """For every pass, the real deviations of the receivers of the other passes of the same match, as an array (n, 2)."""
    by_match = defaultdict(list)
    for e in eng:
        by_match[e['match']].append((e['event_id'], deviations(e)))
    return {(e['match'], e['event_id']): np.array([d for ev, ds in by_match[e['match']] if ev != e['event_id'] for d in ds]) for e in eng}


def one(arg):
    r, e, pool, seed = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    assert [int(sc.att_ids[k]) for k in rec] == [q['id'] for q in e['recs']]
    att, de = sc.att, sc.def_
    sgn = sc.sgn
    act = de[dfn, :2].copy()
    spots = dict(stay=act, **{k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')})
    a0 = att[rec, :2].copy()

    def read(plan):
        de[dfn, :2] = spots[plan]
        v = float(danger(att, de, *args))
        de[dfn, :2] = act
        return v
    check = {p: read(p) for p in PLANS}
    want = dict(stay=e['D0'], S=e['D_S'], R=e['D_R'], Ua=e['D_Ua'])
    assert all(abs(check[p] - want[p]) < 1e-12 for p in PLANS), (check, want)
    draws = {p: [] for p in PLANS}
    for P in draw_positions(pool, sgn, rcx, rcy, seed):
        att[rec, :2] = P
        for p in PLANS:
            draws[p].append(read(p))
    att[rec, :2] = a0
    return dict(match=e['match'], event_id=e['event_id'], check=check, draws=draws)


def summarise(rows, seed=0, n_boot=2000):
    match = np.array([q['match'] for q in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed); boot = [np.concatenate([idx[i] for i in rng.choice(len(ms), len(ms))]) for _ in range(n_boot)]
    Dd = {p: np.array([q['draws'][p] for q in rows]) for p in PLANS}      # passes x draws
    Dm = {p: Dd[p].mean(1) for p in PLANS}                                # the mean over the draws of each pass
    C = {p: np.array([q['check'][p] for q in rows]) for p in PLANS}

    def gain(X, p, ix):
        return float((X['stay'][ix] - X[p][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)

    def block(X, Xd=None):
        all_ = np.arange(len(rows))
        b = {p: float(X[p].mean()) for p in PLANS}
        for p in ('R', 'Ua'):
            b[p + '_over_S'] = gain(X, p, all_)
            v = [gain(X, p, ix) for ix in boot]
            b[p + '_over_S_ci'] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
            b[p + '_minus_S_pp'] = 100 * float((X[p] - X['S']).mean())
        for p in ('S', 'R', 'Ua'):
            b[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
            b[p + '_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01))
            if Xd is not None:
                b[p + '_worse_draws'] = float(np.mean(Xd[p] > Xd['stay'] + 1e-9))
                b[p + '_worse_draws_1pp'] = float(np.mean(Xd[p] >= Xd['stay'] + 0.01))
        return b
    return dict(n_passes=len(rows), draws=DRAWS, real_moves=block(Dm, Dd), check_frozen=block(C))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=3)
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'real_moves'; out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    PO = pools(eng)
    jobs = [(passes[(e['match'], e['event_id'])], e, PO[(e['match'], e['event_id'])], SEED0 + i) for i, e in zip(places(eng), eng)]
    print(f'{len(eng)} passes, {DRAWS} draws each, {a.workers} processes; pool sizes {min(len(j[2]) for j in jobs)} to {max(len(j[2]) for j in jobs)} deviations', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, q in enumerate(ex.map(one, jobs, chunksize=16)):
            rows.append(q)
            if (i + 1) % 500 == 0 or i + 1 == len(jobs):
                el = time.time() - t0
                print(f'  {i + 1}/{len(jobs)} passes  {el:.0f} s, about {el / (i + 1) * (len(jobs) - i - 1):.0f} s left', flush=True)
    with open(out / 'per_pass.jsonl', 'w') as f:
        for q in rows:
            f.write(json.dumps(q) + '\n')
    s = summarise(rows)
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps(s, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
