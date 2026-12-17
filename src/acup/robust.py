"""
robust.py, robustness checks, one full what-if run per setting, then a summary
============================
Each setting is a change to engine.Config, plus optional leave-one-match-out parameters and the state at other moments before the pass. One change at a time, everything else as default.
  base              default setting (the full result of stage 1, written in results/engine)
  lomo              leave-one-match-out parameters, each match uses the threat surface, success calibration and choice model fitted on the other 19 matches (acup.fit)
  movers_detected   move only the defenders and receivers detected at the moment of the pass, extrapolated players stay
  T<T>_a<a>         reachable disc with another duration T (centre from the state T seconds before the pass) and acceleration a, radius 0.5 a T squared,
                    grid step is the radius divided by 1.75, still 9 candidate points per player (default T = 1, a = 7 gives radius 3.5 and step 2)
  n_att_<k>         number of attacking receivers that move (all means every possible receiver)
  att_rounds_<k>    number of coordinate ascent rounds for the attackers
  n_def_<k>         number of defenders that move
  grid_1m           grid step of defenders and receivers set to 1 m (37 candidate points per player)
  T1.5_a7_grid2m    T 1.5, a 7 (radius 7.9 m) but grid step still 2 m (45 candidate points per player), to see whether the coarser step matters at a large radius;
                    heavy to compute, so only every 4th pass is run, compared on the same passes as T1.5_a7
There is also EXTRA, which is not counted in the 19 settings.
  robust_best_of    R is the better of R and S after the attackers react (the interactive page uses this option), to see how much the local optimum of coordinate descent affects the main numbers
Each setting writes <out root>/<name>/engine_passes.jsonl, run_info.json, summary.json (acup.summarize, bootstrap by match).

Input  results/passes.jsonl, results/prev_states.jsonl (acup.data prev), results/fit/lomo (acup.fit)
Output  results/robust/<name>/

Usage
  PYTHONPATH=src python -u -m acup.robust --workers 8                 # run all settings not yet run
  PYTHONPATH=src python -u -m acup.robust --workers 8 --only lomo grid_1m
"""
import argparse
import json
import time
from pathlib import Path

from .engine import Config, run
from .summarize import summarize


def _reach(T, a):
    rad = 0.5 * a * T * T
    return dict(T=T, rad=rad, def_step=rad / 1.75, att_step=rad / 1.75, prev_lag=int(round(T * 10)))


VARIANTS = {'base': {}, 'lomo': dict(params='lomo'), 'movers_detected': dict(cfg=dict(movers_detected=True))}
for _T in (0.5, 1.0, 1.5):
    for _a in (5, 7, 9):
        if (_T, _a) != (1.0, 7):
            VARIANTS[f'T{_T:g}_a{_a}'] = dict(cfg=_reach(_T, _a))
VARIANTS.update({'n_att_2': dict(cfg=dict(n_att=2)), 'n_att_6': dict(cfg=dict(n_att=6)), 'n_att_all': dict(cfg=dict(n_att=32)),
                 'att_rounds_1': dict(cfg=dict(att_rounds=1)), 'att_rounds_3': dict(cfg=dict(att_rounds=3)),
                 'n_def_1': dict(cfg=dict(n_def=1)), 'n_def_3': dict(cfg=dict(n_def=3)),
                 'grid_1m': dict(cfg=dict(def_step=1.0, att_step=1.0)),
                 'T1.5_a7_grid2m': dict(cfg=dict(_reach(1.5, 7), def_step=2.0, att_step=2.0), step=4)})

EXTRA = {'robust_best_of': dict(cfg=dict(robust_best_of=True))}


def out_dir(results, name):
    return Path(results) / ('engine' if name == 'base' else f'robust/{name}')


def run_variant(name, results='results', workers=1):
    v = {**VARIANTS, **EXTRA}[name]
    R = Path(results)
    d = out_dir(R, name)
    cfg = Config(**v.get('cfg', {}))
    p = run(R / 'passes.jsonl', d, workers, step=v.get('step', 1), cfg=cfg, params_root=R / 'fit' / 'lomo' if v.get('params') == 'lomo' else None,
            prev_path=R / 'prev_states.jsonl' if cfg.prev_lag != 10 else None)
    rows = [json.loads(l) for l in open(p)]
    s = summarize(rows)
    (d / 'summary.json').write_text(json.dumps(s, indent=1, ensure_ascii=False))
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description='Robustness checks, one full what-if run per setting')
    ap.add_argument('--results', default='results')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--only', nargs='*', default=None)
    ap.add_argument('--redo', action='store_true', help='rerun even if results exist')
    a = ap.parse_args(argv)
    names = a.only or list(VARIANTS)
    t0 = time.time()
    for k, n in enumerate(names, 1):
        if not a.redo and (out_dir(a.results, n) / 'summary.json').exists():
            print(f'== [{k}/{len(names)}] {n} already has results, skipped', flush=True)
            continue
        print(f'== [{k}/{len(names)}] {n}  {time.strftime("%H:%M:%S")}, elapsed {time.time() - t0:.0f} s', flush=True)
        s = run_variant(n, a.results, a.workers)
        print(f'   robust over static {s["robust_over_static"]:.3f} {s["robust_over_static_ci"]}, backfire {s["backfire_share"]:.3f}, '
              f'closer to R {s["far_closer_R"]:.3f} {s["far_closer_R_ci"]}', flush=True)
    print(f'all done, {time.time() - t0:.0f} s', flush=True)


if __name__ == '__main__':
    main()
