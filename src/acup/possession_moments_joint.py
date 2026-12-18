"""
possession_moments_joint.py, the joint plan at every second of a possession in the attacking third
============================
The moments of acup.possession_moments (one frame a second of an attacking-third possession, the player on the ball as the
passer), solved as the passes of results/engine are, the movers of acup.engine (up to 6 outfield defenders within 30 m of the
ball, nearest first, with a state 1 s earlier; the 4 receivers with the highest chosen probability) move together, and the
search is the one behind results/engine (acup.converged.solve_pass with the default acup.engine.Config, defence on the 2 m grid
in the 3.5 m reach circle, two sweeps, then a 0.25 m lattice within 1 m until nobody moves; the attack's reply on a 0.5 m grid,
then the same refinement). S is the static joint plan, R the joint plan against the 3.5 m reply.
  --coarse      acup.engine.solve_pass with the same Config (2 m grids for defence and attack, no 0.25 m refinement)
  --every2      only moments on frames that are multiples of 20 (one every 2 s)
  check         solves the first --n moments whose match and frame are those of a pass in results/engine and compares the
                movers, c, act, S and R with that pass, bit for bit (and D0, D_S, D_R, and BR0, BR_S, BR_R with the solver's
                own reply, the *_own fields there)
A moment without a defender or receiver to move is written with n_def 0 and no defenders.

Input   results/robust/moments_h8/moments_in.jsonl (acup.possession_moments extract); for check also
        results/engine/engine_passes.jsonl
Output  results/robust/moments_h9/moments_h9.jsonl, one moment per line, the moment's fields of moments_h8.jsonl (match,
        frame, period, event_id, carrier, sgn, ball, lead_to_shot, box_3s, n_def_outfield), the solver's values (D0, BR0, D_S,
        BR_S, BR_R, D_R, n_att, and for the converged search S_cap, R_cap, reply_cap), solve_s, and defs (id, det, ball_m, c,
        act, S, R, the format of the defs of moments_h8.jsonl); run_info.json with the settings, rows and time

Usage
  PYTHONPATH=src python -u -m acup.possession_moments_joint check --n 3
  PYTHONPATH=src python -u -m acup.possession_moments_joint solve --workers 12 --limit 96     (a timed sample, resumable)
  PYTHONPATH=src python -u -m acup.possession_moments_joint solve --workers 12               (all moments, resumes)
  PYTHONPATH=src python -u -m acup.possession_moments_joint solve --workers 12 --coarse [--every2]
                                     (--coarse made results/robust/moments_h9, its run_info.json gives the timing behind it)
"""
import argparse
import json
import math
import platform
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import converged, engine
from .cachecheck import check_compiled
from .danger import load_model
from .engine import Config
from .scene import scene_from_record

KEEP = ('match', 'frame', 'period', 'event_id', 'carrier', 'sgn', 'ball', 'lead_to_shot', 'box_3s')
ORDER_SEED = 0       # the moments are solved in one fixed shuffled order, so a first timed batch is a random sample and the run resumes from it
_M = None


def _init():
    global _M
    _M = load_model()


def mode_of(coarse):
    return 'coarse' if coarse else 'converged'


def solve_moment(m, coarse=False):
    """One moment, every mover in the joint plan. Returns the output row."""
    r = m['record']
    t = time.perf_counter()
    o = engine.solve_pass(r, _M, Config()) if coarse else converged.solve_pass(r, _M, Config())
    sec = time.perf_counter() - t
    sc = scene_from_record(r)
    row = {k: m[k] for k in KEEP}
    row['n_def_outfield'] = int(sum(1 for k in range(sc.def_.shape[0]) if not sc.def_gk[k]))
    row['mode'] = mode_of(coarse)
    if o is None:
        row.update(n_def=0, n_att=0, solve_s=round(sec, 3), defs=[])
        return row
    for k in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R', 'D_R', 'n_def', 'n_att', 'S_cap', 'R_cap', 'reply_cap'):
        if k in o:
            row[k] = o[k]
    row['solve_s'] = round(sec, 3)
    bx, by = sc.bx, sc.by
    row['defs'] = [dict(id=d['id'], det=d['det'], ball_m=float(math.hypot(d['act'][0] - bx, d['act'][1] - by)), c=d['c'],
                        act=d['act'], S=d['S'], R=d['R']) for d in o['defs']]
    return row


def _work(job):
    m, coarse = job
    return solve_moment(m, coarse)


def load_moments(path, every2=False):
    ms = [json.loads(l) for l in open(path)]
    if every2:
        ms = [m for m in ms if m['frame'] % 20 == 0]
    return ms


def check(a):
    """The moments that fall on a pass release of results/engine, solved here and compared with that pass."""
    eng = {}
    for l in open(Path(a.results) / 'engine' / 'engine_passes.jsonl'):
        q = json.loads(l)
        eng[(q['match'], q['frame'])] = q
    ms = [m for m in load_moments(a.input) if (m['match'], m['frame']) in eng]
    print(f'{len(ms)} moments fall on a pass release of results/engine; checking the first {a.n}', flush=True)
    _init()
    ok_all = True
    for m in ms[:a.n]:
        q = eng[(m['match'], m['frame'])]
        t = time.time()
        row = solve_moment(m, a.coarse)
        same_ids = [d['id'] for d in row['defs']] == [d['id'] for d in q['defs']]
        res = dict(match=m['match'], frame=m['frame'], moment_event=m['event_id'], pass_event=q['event_id'], n_def=row['n_def'],
                   ids=same_ids, seconds=round(time.time() - t, 1))
        if same_ids:
            for f in ('c', 'act', 'S', 'R'):
                res[f] = all(d[f] == e[f] for d, e in zip(row['defs'], q['defs']))
            for f in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R', 'D_R'):   # results/engine keeps the solver's own reply in *_own (BR* there are judged)
                res[f] = row.get(f) == q.get(f + '_own', q[f])
        ok = all(v for k, v in res.items() if isinstance(v, bool))
        ok_all &= ok
        print(json.dumps(dict(res, all_equal=ok)), flush=True)
    print('all equal' if ok_all else 'NOT all equal', flush=True)
    return ok_all


def solve(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    mode = mode_of(a.coarse)
    ms = load_moments(a.input, a.every2)
    random.Random(ORDER_SEED).shuffle(ms)
    fout = out / 'moments_h9.jsonl'; done = set()
    if fout.exists():
        for line in open(fout):
            try:
                q = json.loads(line)
            except json.JSONDecodeError:
                continue
            if q.get('mode') != mode:
                raise SystemExit(f'{fout} holds rows of mode {q.get("mode")}, this run is {mode}; move that file away first')
            done.add((q['match'], q['frame']))
    todo = [m for m in ms if (m['match'], m['frame']) not in done]
    if a.limit is not None:
        todo = todo[:max(0, a.limit - len(done))]
    print(f'{len(ms)} moments ({len(done)} already written, {len(todo)} to run), mode {mode}, every2 {a.every2}, '
          f'settings {asdict(Config())}, {a.workers} processes', flush=True)
    _init()
    t0 = time.time()
    if todo:
        check_compiled(_M, todo[0]['record'])
        solve_moment(todo[0], a.coarse)   # compile once in the main process, the workers read the numba cache
    tc = time.time() - t0
    t1 = time.time(); n = 0; nd = 0; ps = 0.0
    every = max(1, min(200, len(todo) // 40))
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(_work, (m, a.coarse)) for m in todo]
        for fu in as_completed(futs):
            q = fu.result(); f.write(json.dumps(q) + '\n'); f.flush()
            n += 1; nd += q['n_def']; ps += q['solve_s']
            if n % every == 0 or n == len(todo):
                el = time.time() - t1
                print(f'  {n}/{len(todo)} moments, {nd} defenders  {el:.0f} s, {ps / n:.2f} process-s a moment, '
                      f'about {el / n * (len(todo) - n):.0f} s left', flush=True)
    rows = [json.loads(l) for l in open(fout)]
    import numba
    info = dict(mode=mode, every2=a.every2, config=asdict(Config()),
                search=('acup.engine.solve_pass: 2 m grid for defence and attack, two sweeps each, no refinement' if a.coarse else
                        'acup.converged.solve_pass: defence 2 m grid in the 3.5 m reach circle, two sweeps, then a 0.25 m lattice '
                        'within 1 m until nobody moves (at most 30 rounds); attack 0.5 m grid, two sweeps, then the same refinement'),
                input=str(a.input), moments_in=len(ms), rows=len(rows), rows_with_defenders=sum(1 for q in rows if q['n_def']),
                defenders=sum(q['n_def'] for q in rows), detected_defenders=sum(sum(d['det'] for d in q['defs']) for q in rows),
                this_run=dict(moments=len(todo), seconds=round(time.time() - t0, 1), compile_seconds=round(tc, 1),
                              process_seconds_a_moment=round(ps / n, 3) if n else None, workers=a.workers),
                process_seconds_all_rows=round(sum(q['solve_s'] for q in rows), 1),
                host=platform.node(), python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out / ('run_info.json' if a.limit is None else 'run_info_sample.json')).write_text(json.dumps(info, indent=1))
    print(json.dumps(info), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('step', choices=('check', 'solve'))
    ap.add_argument('--results', default='results')
    ap.add_argument('--input', default=None, help='default <results>/robust/moments_h8/moments_in.jsonl')
    ap.add_argument('--out', default=None, help='default <results>/robust/moments_h9')
    ap.add_argument('--workers', type=int, default=12)
    ap.add_argument('--limit', type=int, default=None, help='solve: stop when this many rows are written (a timed sample)')
    ap.add_argument('--n', type=int, default=3, help='check: how many moments')
    ap.add_argument('--coarse', action='store_true'); ap.add_argument('--every2', action='store_true')
    a = ap.parse_args()
    a.input = a.input or str(Path(a.results) / 'robust' / 'moments_h8' / 'moments_in.jsonl')
    a.out = a.out or str(Path(a.results) / 'robust' / 'moments_h9')
    check(a) if a.step == 'check' else solve(a)


if __name__ == '__main__':
    main()
