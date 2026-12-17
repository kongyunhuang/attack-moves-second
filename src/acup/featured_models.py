"""
featured_models.py, the featured pass judged by every danger model variant
============================
Takes the static and reaction-only spots of the featured pass (cases.FEATURED, from results/engine, found with the main model) and
the robust plan's spots (results/robust/blend_plan/per_pass_lam0.5.jsonl), and judges them, next to staying put, with each danger
model variant of acup.danger_params. Each variant's parameters are fitted once on all
20 matches and written in the per-match layout, the same set for every match (results/robust/danger_model/params/<variant>/<match>);
"base" is the main model. The spots are not searched again; this asks whether the same set-up still backfires, and the robust and
reaction-only ones still hold, when the danger model changes. Values are the larger of the two reply searches (acup.api.stress_test) with the
attack still, within 0.875 m and within 3.5 m.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl, results/robust/blend_plan/per_pass_lam0.5.jsonl,
        results/robust/danger_model/params/
Output  results/evidence/featured_models.json (another pass, with --match and --event, featured_models_<match>_<event>.json)

Usage
  PYTHONPATH=src python -m acup.featured_models --results results
  PYTHONPATH=src python -m acup.featured_models --results results --match 1959846 --event 8_835
"""
import argparse
import json
from pathlib import Path

from .api import _record, stress_test
from .cases import FEATURED
from .danger import load_model

RADII = (0.0, 0.875, 3.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    ap.add_argument('--match', type=int, default=None); ap.add_argument('--event', default=None)
    a = ap.parse_args()
    R = Path(a.results)
    match, event = (a.match, a.event) if a.match else FEATURED[0]
    try:
        rec, _ = _record(R / 'passes.jsonl', match, event)
    except SystemExit:   # a run over some of the matches only
        print(f'{match} {event} is not in {R / "passes.jsonl"}, nothing written', flush=True)
        return
    row = next(json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl') if f'"event_id": "{event}"' in l and json.loads(l)['match'] == match)
    spots = {k: {d['id']: d[k] for d in row['defs']} for k in ('S', 'Ua')}
    b = next(json.loads(l) for l in open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl') if f'"event_id": "{event}"' in l and json.loads(l)['match'] == match)
    spots['B'] = {d['id']: xy for d, xy in zip(row['defs'], b['spots'])}
    out = dict(match=match, event_id=event, radii=list(RADII), models={})
    pr = R / 'robust' / 'danger_model' / 'params'
    if pr.exists():
        roots = [(p.name, p / str(match)) for p in sorted(pr.iterdir()) if p.is_dir()]
    else:   # the variants are written by acup.danger_params in step 5b, which SKIP_HEAVY and PAGE_ONLY leave out; the main model alone then
        print(f'{pr} is not there (the danger model variants were not built), the main model only', flush=True)
        roots = [('base', None)]
    for name, d in roots:
        if d is not None and not d.exists():
            continue
        M = load_model(d) if d is not None else load_model()
        s = stress_test(rec, spots['S'], M, RADII)
        u = stress_test(rec, spots['Ua'], M, RADII)
        w = stress_test(rec, spots['B'], M, RADII)
        out['models'][name] = dict(staying_put=s['staying_put'], static=s['set_up'], reaction_only=u['set_up'], robust=w['set_up'],
                                        static_backfires_at_3_5=bool(s['set_up'][-1] > s['staying_put'][-1] + 1e-9),
                                        reaction_only_below_staying_put_at_3_5=bool(u['set_up'][-1] < u['staying_put'][-1] - 1e-9),
                                        robust_below_staying_put_at_3_5=bool(w['set_up'][-1] < w['staying_put'][-1] - 1e-9))
        v = out['models'][name]
        print(f"{name:24s} stay {v['staying_put'][-1] * 100:5.1f}  static {v['static'][-1] * 100:5.1f}  reaction-only {v['reaction_only'][-1] * 100:5.1f}  robust {v['robust'][-1] * 100:5.1f}", flush=True)
    dst = R / 'evidence' / ('featured_models.json' if not a.match else f'featured_models_{match}_{event}.json')
    dst.write_text(json.dumps(out, indent=1))
    print('written', dst)


if __name__ == '__main__':
    main()
