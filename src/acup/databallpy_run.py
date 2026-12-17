"""
databallpy_run.py, the spots DataBallPy suggests held to the package's tests, on the 341 passes of the danger model variant runs
============================
DataBallPy (github.com/Alek050/databallpy) can move the defenders of one tracking frame towards an objective of its own. This run hands
each pass to it through acup.databallpy_adapter, with the set-up of DataBallPy's own optimisation tutorial (xT-weighted pitch control
plus pressure on the attackers, weights 1 and 1, a time-to-intercept limit of 1 s, 2000 iterations, patience 200, random_state 0), and
lets it move the defenders the package's plans move (results/engine, at most the six nearest the ball, never the goalkeeper). Its spots
are then judged by acup.api.stress_test like every set-up of the package: with the attack still, after the reply within each of the six
radii and under the 20 test draws of real movement. Every judgement is the package's danger model, not DataBallPy's own objective.
  run      per pass into results/databallpy/per_pass.jsonl (resumes); staying put is checked against results/engine and the test
           draws against results/robust/expected_plan, bit for bit
  summary  over the passes, next to staying put, the static plan S and the robust plan B on the same passes (read from the main
           results): the mean chance of a shot and the share of passes ending worse than staying put (more than 1e-9, and by a point
           or more) with the attack still, after each reply and under the test draws, with match bootstrap intervals (seed 7, as
           acup.evidence); how far DataBallPy moved the defenders. Written to results/databallpy/summary.json, which acup.evidence
           reads into numbers.json (keys databallpy.*); acup.verify recomputes them from the table's dbp_ columns with summarize.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/robust/expected_plan/per_pass.jsonl, results/converged/robust/dm_success_nolane/engine_passes.jsonl (the 341 passes)
Output  results/databallpy/per_pass.jsonl, results/databallpy/summary.json

Usage
  pip install databallpy          (optional, tested with databallpy 0.8.1; nothing else in the package needs it)
  PYTHONPATH=src python -u -m acup.databallpy_run run --workers 1
  PYTHONPATH=src python -m acup.databallpy_run summary
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .converged import TRUE_RADII

ROOT = Path(__file__).resolve().parents[2]
SUBSET = 'dm_success_nolane'          # the 341 passes every danger model variant ran on (acup.variant_judge)
KEYS = [f'r{r:g}' for r in TRUE_RADII] + ['test']   # the six radii, then the 20 test draws of real movement
SETUPS = ('stay', 'S', 'B', 'dbp')
ANNEAL = dict(num_iterations=2000, patience=200, random_state=0)   # DataBallPy's tutorial, as acup.databallpy_adapter.databallpy_spots
_M = None


def _init():
    global _M
    from .danger import load_model
    _M = load_model()


def one(arg):
    """One pass: DataBallPy's spots for the defenders the plans move, judged by stress_test at the six radii and under the test draws."""
    from .api import stress_test
    from .databallpy_adapter import databallpy_spots
    r, ids, stay, test_stay = arg
    t0 = time.time()
    spots = databallpy_spots(r, defenders=ids, **ANNEAL)
    t1 = time.time()
    st = stress_test(r, spots, _M, radii=TRUE_RADII, real=True)
    t2 = time.time()
    assert st['staying_put'] == stay, (r['match'], r['event_id'], st['staying_put'], stay)   # the main results' staying put, bit for bit
    assert st['real_movement']['staying_put'] == test_stay, (r['match'], r['event_id'])
    act = {int(p[0]): (p[1], p[2]) for p in r['players']}
    moved = {str(k): float(np.hypot(xy[0] - act[int(k)][0], xy[1] - act[int(k)][1])) for k, xy in spots.items()}
    return dict(match=r['match'], event_id=r['event_id'], defenders=[int(i) for i in ids], spots={str(k): [float(v) for v in xy] for k, xy in spots.items()},
                moved_m=moved, dbp=[float(v) for v in st['set_up']], test_dbp=float(st['real_movement']['set_up']),
                stay=[float(v) for v in st['staying_put']], test_stay=float(st['real_movement']['staying_put']), seconds_databallpy=t1 - t0, seconds_stress_test=t2 - t1)


def _keys(R):
    return [(q['match'], q['event_id']) for q in map(json.loads, open(Path(R) / 'converged' / 'robust' / SUBSET / 'engine_passes.jsonl'))]


def run(R, workers):
    import databallpy
    from .data import final_third, load_passes
    R = Path(R); out = R / 'databallpy'; out.mkdir(parents=True, exist_ok=True)
    f = out / 'per_pass.jsonl'
    done = {(q['match'], q['event_id']) for q in map(json.loads, open(f))} if f.exists() else set()
    keys = _keys(R)
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    eng = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}
    jobs = [(passes[k], [d['id'] for d in eng[k]['defs']], [float(v) for v in eng[k]['by_radius']['stay']], float(ep[k]['test']['stay'])) for k in keys if k not in done]
    print(f'databallpy {databallpy.__version__}: {len(jobs)} passes to run ({len(done)} already done of {len(keys)}), {workers} processes', flush=True)
    t0 = time.time(); n = 0; tdb = 0.0
    with ProcessPoolExecutor(max_workers=workers, initializer=_init) as ex, open(f, 'a') as fh:
        for fu in as_completed([ex.submit(one, j) for j in jobs]):
            q = fu.result(); fh.write(json.dumps(q) + '\n'); fh.flush()
            n += 1; tdb += q['seconds_databallpy']; el = time.time() - t0
            if n % 10 == 0 or n == len(jobs):
                print(f'{n}/{len(jobs)} passes, {el / 60:.1f} min, DataBallPy {tdb / n:.1f} s a pass, about {(len(jobs) - n) * el / n / 60:.0f} min to go', flush=True)
    print(f'done, {len(done) + n} passes in {f}', flush=True)


def summarize(match, X):
    """X maps each set-up of SETUPS to an array (passes x 7): the chance of a shot at the six radii (attack still first) and the mean over
    the test draws. Returns, under radii.<radius> and real_movement, the mean of each set-up, and for S, B and DataBallPy the share of passes ending worse than staying
    put (more than 1e-9) and by a point or more, and the mean gap to staying put in points, each with a match bootstrap interval (seed 7)."""
    from .evidence import _boot_idx, _ci
    match = np.asarray(match); boot = _boot_idx(match, seed=7)
    out = dict(n_passes=int(len(match)), n_matches=len(set(match.tolist())), radii={})
    for j, c in enumerate(KEYS):
        st = X['stay'][:, j]
        e = {p: float(X[p][:, j].mean()) for p in SETUPS}
        for p in ('S', 'B', 'dbp'):
            v = X[p][:, j]
            f0 = lambda ix, v=v: float(np.mean(v[ix] - st[ix] > 1e-9))
            f1 = lambda ix, v=v: float(np.mean(v[ix] - st[ix] >= 0.01 - 1e-12))
            fg = lambda ix, v=v: float((v[ix] - st[ix]).mean() * 100)
            al = np.arange(len(v))
            e[p + '_worse'], e[p + '_worse_ci'] = f0(al), _ci(boot, f0)
            e[p + '_worse_1pp'], e[p + '_worse_1pp_ci'] = f1(al), _ci(boot, f1)
            e[p + '_minus_stay_pp'], e[p + '_minus_stay_pp_ci'] = fg(al), _ci(boot, fg)
        if c == 'test':
            out['real_movement'] = e
        else:
            out['radii'][c[1:]] = e
    return out


def main_arrays(R, keys):
    """Staying put, S and B on the passes of keys from the main results, columns as in summarize."""
    R = Path(R)
    eng = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))}
    bl = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}
    return dict(stay=np.array([eng[k]['by_radius']['stay'] + [ep[k]['test']['stay']] for k in keys]),
                S=np.array([eng[k]['by_radius']['S'] + [ep[k]['test']['S']] for k in keys]),
                B=np.array([list(bl[k]['by_radius']) + [bl[k]['test']] for k in keys]))


def summary(R):
    R = Path(R)
    rows = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'databallpy' / 'per_pass.jsonl'))}
    keys = [(q['match'], q['event_id']) for q in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))]
    keys = [k for k in keys if k in rows]                           # in the order of results/engine, as acup.verify's table has them
    X = main_arrays(R, keys)
    X['dbp'] = np.array([rows[k]['dbp'] + [rows[k]['test_dbp']] for k in keys])
    assert np.array_equal(X['stay'], np.array([rows[k]['stay'] + [rows[k]['test_stay']] for k in keys])), 'staying put differs from the main results'
    out = summarize(np.array([k[0] for k in keys]), X)
    mv = np.array([v for k in keys for v in rows[k]['moved_m'].values()])
    out['moves'] = dict(n=int(len(mv)), mean_m=float(mv.mean()), median_m=float(np.median(mv)), max_m=float(mv.max()), share_under_0_5m=float(np.mean(mv < 0.5)))
    tt = np.array([rows[k]['seconds_databallpy'] for k in keys])
    out['seconds_databallpy'] = dict(mean=float(tt.mean()), median=float(np.median(tt)), max=float(tt.max()))
    out['set_up'] = dict(anneal=ANNEAL, objective='DataBallPy tutorial: xT-weighted pitch control plus pressure on the attackers, weights 1 and 1, time-to-intercept limit 1 s',
                         movers='the defenders the package\'s plans move (results/engine)', judged_by='acup.api.stress_test, the package\'s danger model')
    (R / 'databallpy' / 'summary.json').write_text(json.dumps(out, indent=1))
    for col in ('0', 'test', '0.875', '3.5'):
        e = out['real_movement'] if col == 'test' else out['radii'][col]
        print(f"{col:>6}  mean stay {100 * e['stay']:.2f} S {100 * e['S']:.2f} B {100 * e['B']:.2f} DataBallPy {100 * e['dbp']:.2f};  worse than staying put "
              f"S {100 * e['S_worse']:.1f}% B {100 * e['B_worse']:.1f}% DataBallPy {100 * e['dbp_worse']:.1f}% [{100 * e['dbp_worse_ci'][0]:.1f}, {100 * e['dbp_worse_ci'][1]:.1f}];  "
              f"by a point S {100 * e['S_worse_1pp']:.1f}% B {100 * e['B_worse_1pp']:.1f}% DataBallPy {100 * e['dbp_worse_1pp']:.1f}%")
    print('written', R / 'databallpy' / 'summary.json')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('run', 'summary'))
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args()
    run(a.results, a.workers) if a.cmd == 'run' else summary(a.results)


if __name__ == '__main__':
    main()
