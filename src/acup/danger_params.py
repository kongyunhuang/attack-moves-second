"""
danger_params.py, write the parameter sets of the danger model variants without running any engine
============================
acup.danger_models builds one parameter set per swapped block of the danger model (pass success, threat surface, choice
model; the choice model refitted whenever pass success or the threat surface changes). acup.converged runs
the variants with them, so only the parameter sets are
needed here. They are written in the per-match layout that acup.converged --params-root reads (the same set for every match).
base, the package parameters, is written too, so acup.featured_models and acup.variant_judge (which take every set in that
folder) judge the main model next to the variants.

Input  results/passes.jsonl and the data directory (as acup.danger_models)
Output <results>/robust/danger_model/params/<variant>/<match>/ (calibration_metrics.json, threat_surface.json, choice_model.json)

Usage
  PYTHONPATH=src python -m acup.danger_params --results results
"""
import argparse
from pathlib import Path

from .danger_models import NAMES, build_models, write_params
from .data import match_ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    a = ap.parse_args()
    R = Path(a.results)
    out = R / 'robust' / 'danger_model'
    models, refit, cal_shaw = build_models(R, log=lambda s: print(s, flush=True))
    ids = sorted(match_ids())
    for n in NAMES:
        p = write_params(out, n, models[n], ids)
        print(f'{n}  written to {p}', flush=True)


if __name__ == '__main__':
    main()
