"""
deviation_weights.py, how far real receivers leave the line of their run, and the weights that come from it
============================
For every detected reacting receiver of every attacking-third pass, the real deviation is the distance between where he stood at
release and the centre of his reachable disc (where his state one second before release was taking him). Each deviation is given
to the nearest of the radii 0, 0.875, 1.75 and 3.5 m, and the shares are the weights of the "weighted by how far real receivers move"
numbers (acup.evidence, acup.converged --weights, acup.multistart). Also the median, quartiles and the 1st and 99th percentiles,
for the grey band under figure 2.

Input   results/engine/engine_passes.jsonl
Output  results/engine/deviation_weights.json (read back by load_weights)

Usage
  PYTHONPATH=src python -m acup.deviation_weights
"""
import argparse
import json
from pathlib import Path

import numpy as np

RADII = (0.0, 0.875, 1.75, 3.5)


def deviations(rows):
    return np.array([np.hypot(q['act'][0] - q['c'][0], q['act'][1] - q['c'][1]) for e in rows for q in e['recs'] if q['det']])


def weights(dev, radii=RADII):
    """Share of the deviations nearest to each radius (a tie goes to the smaller radius)."""
    r = np.array(radii)
    near = np.argmin(np.abs(dev[:, None] - r[None, :]), axis=1)
    return [float(np.mean(near == i)) for i in range(len(r))]


DEFAULT = (0.227, 0.530, 0.223, 0.020)   # what the runs of results/converged/reach_uncertainty_wdata were given; main() recomputes it


def load_weights(R='results'):
    """The weights rounded to three decimals from results/engine/deviation_weights.json, or DEFAULT when the file is not there yet."""
    f = Path(R) / 'engine' / 'deviation_weights.json'
    return tuple(json.loads(f.read_text())['weights_rounded']) if f.exists() else DEFAULT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results')
    a = ap.parse_args()
    R = Path(a.results)
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    dev = deviations(rows)
    q = dict(zip(('p1', 'p25', 'median', 'p75', 'p90', 'p99'), (float(x) for x in np.percentile(dev, [1, 25, 50, 75, 90, 99]))))
    out = dict(n_receivers=int(len(dev)), n_passes=len(rows), radii=list(RADII), weights=weights(dev), weights_rounded=[round(w, 3) for w in weights(dev)],
               quantiles_m=q, mean_m=float(dev.mean()), share_within={f'{r:g}': float(np.mean(dev <= r + 1e-12)) for r in (0.875, 1.75, 2.5, 3.5, 5.25)})
    (R / 'engine' / 'deviation_weights.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    if tuple(out['weights_rounded']) != DEFAULT:
        print(f'note: the weights differ from the ones the weighted runs were given {DEFAULT}')


if __name__ == '__main__':
    main()
