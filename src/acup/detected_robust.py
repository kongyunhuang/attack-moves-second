"""
detected_robust.py, the static and robust (lam 0.5) plans when only the players detected at release may move
============================
The robustness setting movers_detected (acup.engine.Config) moves only the defenders and receivers that the broadcast camera saw at
release; extrapolated players stay where they are. The engine run of that setting (results/converged/robust/movers_detected, one pass
in five, 673 passes) holds the static (S) and fixed-reach (R) plans, and its reaction-only runs hold Ua. This adds the plan made for
real movement (E, as acup.expected_plan) and the robust plan (lam 0.5, as acup.blend_plan) under the same setting, with the same
searches, starts, draws of real movement (the pools and seeds of the main run) and judge (acup.multistart.judge_all), and judges
staying put, S, Ua, E and the robust plan at the six radii, with the attack still and on the test draws.
With --config '{}' and the main engine rows it redoes the stored E and lam 0.5 plans, a check that nothing else changed.

Input   <results>/passes.jsonl, <results>/engine/engine_passes.jsonl (the pass order, the pools and places of the draws), the engine
        run of the setting (--engine, its S spots), and the Ua spots (--ua, judged.jsonl files of acup.converged ua run with the
        same --config; with the main engine rows Ua is read from them)
Output  <out>/per_pass.jsonl and <out>/summary.json
Usage
  PYTHONPATH=src python -u -m acup.detected_robust --results results --engine results/converged/robust/movers_detected \
      --ua results/converged/robust/movers_detected_ua/judged.jsonl <ua run of the other passes>/judged.jsonl --out <dir> --workers 2
  PYTHONPATH=src python -u -m acup.detected_robust --results results --engine results/engine --config '{}' --step 5 --limit 3 --out <dir>
      (the main setting on the first three passes of the one-in-five sample, to compare with the stored E and lam 0.5 plans)
  PYTHONPATH=src python -m acup.detected_robust --results results --out <dir> --summary
  (scripts/reproduce.sh 5b runs it with the Ua of all 673 passes, results/converged/robust/movers_detected_ua5, into
  results/robust/detected_robust; acup.evidence reads that folder for the keys robust.movers_detected.blend.*)
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .blend_plan import blend_obj, plan_blend
from .converged import PLAN_RADII, TRUE_RADII, level_arrays, movers, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .evidence import _boot_idx, _ci
from .expected_plan import PLAN_SEED0, mean_draws, plan_expected
from .grid_converge import CAP
from .multistart import judge_all, read_done
from .reach import disc_grid
from .real_moves import SEED0, draw_positions, places, pools

LAM = 0.5
PLANS = ('stay', 'S', 'Ua', 'E', 'B')
_M = None


def _init():
    global _M
    _M = load_model()


def one(arg):
    r, e, pool, i, ua, cfgd = arg
    cfg = Config(**cfgd)
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    Pp = draw_positions(pool, sc.sgn, rcx, rcy, PLAN_SEED0 + i)
    Pt = draw_positions(pool, sc.sgn, rcx, rcy, SEED0 + i)
    spots = dict(stay=act, S=np.array([d['S'] for d in e['defs']]),
                 Ua=np.array([d['Ua'] for d in e['defs']]) if ua is None else np.array([ua[str(d['id'])] for d in e['defs']]))
    t0 = time.perf_counter()
    # E, as acup.expected_plan: the mean danger over the planning draws, searched from staying put, S and Ua, the best kept
    tries, best = {}, None
    for start in ('stay', 'S', 'Ua'):
        de[dfn, :2] = spots[start]
        pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
        v = plan_expected(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, Pp, pos, st)
        de[dfn, :2] = act
        tries[start] = dict(obj=float(v), cap_hit=int(st[1]))
        if best is None or v < best[0] - 1e-12:
            best = (v, pos.copy(), start)
    spots['E'] = best[1]
    t1 = time.perf_counter()
    # the robust plan, as acup.blend_plan with lam 0.5, started from the best of staying put, Ua and the E spots as stored (1e-4 m)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)

    def obj(p):
        de[dfn, :2] = p
        v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, CAP, tmp, st))
        de[dfn, :2] = act
        return v
    starts = dict(stay=act, Ua=spots['Ua'], E=np.array(spots['E'].round(4).tolist()))
    start_obj = {k: obj(v) for k, v in starts.items()}
    s0 = min(start_obj, key=lambda k: start_obj[k])
    de[dfn, :2] = starts[s0]
    pos = np.empty((len(dfn), 2)); st2 = np.zeros(2, dtype=np.int64)
    vb = plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, Pp, LAM, cfg.att_rounds, pos, st2)
    de[dfn, :2] = act
    spots['B'] = pos.copy()
    t2 = time.perf_counter()
    out = dict(match=e['match'], event_id=e['event_id'], index=i, config=cfgd, n_def=len(dfn), n_rec=len(rec), E_tries=tries, E_from=best[2],
               B_start_obj=start_obj, B_start=s0, B_obj=float(vb), B_cap_hit=int(st2[1]), by_radius={}, frozen={}, test={})
    for p in PLANS:
        de[dfn, :2] = spots[p]
        out['by_radius'][p] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        out['frozen'][p] = float(danger(att, de, *args))
        out['test'][p] = float(mean_draws(att, de, *args, rec, Pt))
        de[dfn, :2] = act
    out['spots'] = {p: spots[p].round(4).tolist() for p in ('E', 'B')}
    out['sec'] = dict(E=round(t1 - t0, 1), B=round(t2 - t1, 1), judge=round(time.perf_counter() - t2, 1))
    return out


def summary(out_dir):
    """Shares of passes worse than staying put (by more than 1e-9) after the reaction within 0.875 and 3.5 m and on the test draws of
    real movement, the means, and how much more danger the robust plan removes than S (match bootstrap, seed 7)."""
    rows = list(read_done(out_dir / 'per_pass.jsonl').values())
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7)
    s = dict(n_passes=len(rows), n_matches=len(set(match.tolist())), B_start={k: sum(q['B_start'] == k for q in rows) for k in ('stay', 'Ua', 'E')},
             B_cap_hit=int(sum(q['B_cap_hit'] for q in rows)), mean_n_def=float(np.mean([q['n_def'] for q in rows])), mean_n_rec=float(np.mean([q['n_rec'] for q in rows])))
    reads = [('frozen', lambda q, p: q['frozen'][p])] + [(f'r{rd:g}', lambda q, p, j=j: q['by_radius'][p][j]) for j, rd in enumerate(TRUE_RADII) if rd]
    reads.append(('test', lambda q, p: q['test'][p]))
    for name, get in reads:
        X = {p: np.array([get(q, p) for q in rows]) for p in PLANS}
        e = {p: float(X[p].mean()) for p in PLANS}
        for p in PLANS[1:]:
            e[p + '_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
        f = lambda ix, X=X: float((X['stay'][ix] - X['B'][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)
        e['B_over_S'] = f(np.arange(len(rows))); e['B_over_S_ci'] = _ci(boot, f)
        s[name] = e
    (out_dir / 'summary.json').write_text(json.dumps(s, indent=1))
    return s


def main():
    ap = argparse.ArgumentParser(description='the static and robust plans when only the detected players move')
    ap.add_argument('--results', default='results'); ap.add_argument('--out', required=True)
    ap.add_argument('--engine', default='results/converged/robust/movers_detected', help='the engine run whose rows (S spots) are used')
    ap.add_argument('--ua', nargs='*', default=[], help='judged.jsonl files of acup.converged ua with the same setting (the Ua spots)')
    ap.add_argument('--config', default='{"movers_detected": true}', help='Config overrides as JSON')
    ap.add_argument('--step', type=int, default=1, help='one row of the engine run in this many')
    ap.add_argument('--limit', type=int, default=0, help='only the first n passes (a timing or parity check)')
    ap.add_argument('--workers', type=int, default=2); ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    R, out = Path(a.results), Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if not a.summary:
        cfgd = json.loads(a.config)
        passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
        main_eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
        PO = pools(main_eng); place = {(e['match'], e['event_id']): i for i, e in zip(places(main_eng), main_eng)}
        rows = [json.loads(l) for l in open(Path(a.engine) / 'engine_passes.jsonl')][::a.step]
        ua = {}
        for f in a.ua:
            for q in map(json.loads, open(f)):
                ua[(q['match'], q['event_id'])] = q['Ua']
        has_ua = all('Ua' in d for d in rows[0]['defs'])
        fout = out / 'per_pass.jsonl'; done = set(read_done(fout))
        jobs, missing = [], 0
        for e in rows:
            k = (e['match'], e['event_id'])
            if k in done:
                continue
            if not has_ua and k not in ua:
                missing += 1
                continue
            jobs.append((passes[k], e, PO[k], place[k], None if has_ua else ua[k], cfgd))
        if a.limit:
            jobs = jobs[:a.limit]
        print(f'{len(rows)} passes in {a.engine} (one row in {a.step}), {len(done)} already written, {missing} without Ua spots, {len(jobs)} to run; '
              f'config {cfgd}; {a.workers} processes', flush=True)
        t0 = time.time(); n = 0
        with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
            futs = [ex.submit(one, j) for j in jobs]
            for fu in as_completed(futs):
                q = fu.result()
                f.write(json.dumps(q) + '\n'); f.flush(); n += 1
                el = time.time() - t0
                print(f'  {n}/{len(jobs)} passes  {el:.0f} s, about {el / n * (len(jobs) - n):.0f} s left  (last pass E {q["sec"]["E"]} s, '
                      f'robust {q["sec"]["B"]} s, judge {q["sec"]["judge"]} s)', flush=True)
    s = summary(out)
    print(json.dumps({k: ({z: y for z, y in v.items() if z.endswith('_worse') or z.startswith('B_over')} if isinstance(v, dict) and k in ('r0.875', 'r3.5', 'test') else v)
                      for k, v in s.items() if k in ('n_passes', 'B_start', 'r0.875', 'r3.5', 'test')}, indent=1))


if __name__ == '__main__':
    main()
