"""
reply_scan.py, how the attackers' best reply depends on the order the receivers move in
============================
The best reply (acup.reply.best_response) is coordinate ascent, so the receivers' moving order can change the local
optimum it reaches. The engine picks the receivers at the actual positions and moves them in scene order. Two scans.
  page     results/web_engine (the page's numbers, pure mode). For every pass and each of the three setups (actual, S, R)
           the reply is recomputed with the engine's rule (must equal the stored BR0, BR_S, BR_R exactly) and with another rule
           (receivers picked at the setup's
           positions, moved by chosen probability). Reports how many differ and by how much.
  orders   results/engine (the main numbers). For every pass and setup the same receivers are moved in every possible order
           (up to 24), and the highest reply is compared with the stored one; the main numbers are recomputed with the
           highest replies.

Input  results/passes.jsonl, results/web_engine/engine_passes.jsonl or results/engine/engine_passes.jsonl
Output  results/parity/reply_scan_<mode>.json; prints the summary

Usage
  ACUP_FPMATH=pure PYTHONPATH=src python -u tests/parity/reply_scan.py page --workers 8
  PYTHONPATH=src python -u tests/parity/reply_scan.py orders --workers 8
"""
import argparse
import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from acup.danger import load_model, top_receivers          # noqa: E402
from acup.data import final_third, load_passes             # noqa: E402
from acup.engine import Config                              # noqa: E402
from acup.reach import centres, disc_grid                   # noqa: E402
from acup.reply import best_response                        # noqa: E402
from acup.scene import scene_from_record                    # noqa: E402
from acup.danger_models import gains                        # noqa: E402

CFG = Config()
SETUPS = (('act', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R'))
_M = None


def _init():
    global _M
    _M = load_model()


def _place(sc, row, which):
    de = sc.def_.copy()
    if which != 'act':
        did = {int(i): k for k, i in enumerate(sc.def_ids)}
        for d in row['defs']:
            de[did[d['id']], :2] = d[which]
    return de


def _reply(sc, de, rec, M):
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    rcx, rcy = centres(sc.att_ids[rec], sc.att[rec], sc.prev, CFG.T)
    agx, agy = disc_grid(CFG.att_step, CFG.rad)
    return best_response(sc.att, de, *args, rec, rcx, rcy, agx, agy, CFG.att_rounds, np.empty((len(rec), 2)))


def _engine_rec(sc, M):
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    top = set(int(k) for k in top_receivers(sc.att, sc.def_, *args, CFG.n_att))
    return np.array([k for k in range(sc.att.shape[0]) if k in top and int(sc.att_ids[k]) in sc.prev], dtype=np.int64)


def _work(chunk):
    mode, items = chunk
    out = []
    for r, row in items:
        sc = scene_from_record(r)
        rec = _engine_rec(sc, _M)
        q = dict(match=row['match'], event_id=row['event_id'], lead_to_shot=row['lead_to_shot'], D0=row['D0'], D_S=row['D_S'])
        for which, key in SETUPS:
            de = _place(sc, row, which)
            q[key] = row[key]
            q[key + '_engine_rule'] = _reply(sc, de, rec, _M)
            if mode == 'page':
                args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, _M.prm, _M.cf, _M.xe, _M.ye, _M.V)
                old = np.array([k for k in top_receivers(sc.att, de, *args, CFG.n_att) if int(sc.att_ids[k]) in sc.prev], dtype=np.int64)
                q[key + '_old_page'] = _reply(sc, de, old, _M)
            else:
                q[key + '_best_order'] = max(_reply(sc, de, np.array(p, dtype=np.int64), _M) for p in itertools.permutations(rec.tolist()))
        out.append(q)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=('page', 'orders'))
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--workers', type=int, default=1)
    a = ap.parse_args(argv)
    R = Path(a.results)
    if a.mode == 'page' and os.environ.get('ACUP_FPMATH') != 'pure':
        raise SystemExit('the page scan compares with results/web_engine, which is computed in pure mode, set ACUP_FPMATH=pure')
    rows = [json.loads(l) for l in open(R / ('web_engine' if a.mode == 'page' else 'engine') / 'engine_passes.jsonl')]
    passes = {(p['match'], p['event_id']): p for p in final_third(load_passes(R / 'passes.jsonl'))}
    items = [(passes[(q['match'], q['event_id'])], q) for q in rows]
    jobs = [(a.mode, items[k:k + 16]) for k in range(0, len(items), 16)]
    _init(); _work((a.mode, items[:1]))
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for k, part in enumerate(ex.map(_work, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                el = time.time() - t0
                print(f'  {len(res)}/{len(items)}  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    other = '_old_page' if a.mode == 'page' else '_best_order'
    summ = dict(mode=a.mode, n_passes=len(res))
    for _, key in SETUPS:
        eng = np.array([q[key + '_engine_rule'] - q[key] for q in res])
        d = np.array([q[key + other] - q[key] for q in res])
        summ[key] = dict(engine_rule_max_abs_diff=float(np.abs(eng).max()), n_differs=int((np.abs(d) > 1e-12).sum()),
                         n_higher=int((d > 1e-12).sum()), n_lower=int((d < -1e-12).sum()),
                         mean_diff=float(d.mean()), max_diff=float(d.max()), min_diff=float(d.min()),
                         p99_abs_diff=float(np.percentile(np.abs(d), 99)),
                         n_higher_by_1pt=int((d > 0.01).sum()))
    if a.mode == 'orders':
        g0 = gains([(q['match'], q['BR0'], q['BR_S'], q['BR_R']) for q in res])
        g1 = gains([(q['match'], q['BR0_best_order'], q['BR_S_best_order'], q['BR_R_best_order']) for q in res])
        keys = ('robust_over_static', 'robust_over_static_ci', 'backfire', 'backfire_ci', 'robust_backfire', 'robust_better', 'static_gain_pp', 'robust_gain_pp')
        summ['main_numbers'] = {k: dict(stored=g0[k], best_order=g1[k]) for k in keys}
        gS = sum(q['D0'] - q['D_S'] for q in res)
        summ['main_numbers']['retained'] = dict(stored=sum(q['BR0'] - q['BR_S'] for q in res) / gS,
                                                best_order=sum(q['BR0_best_order'] - q['BR_S_best_order'] for q in res) / gS)
        summ['n_robust_beats_static'] = dict(stored=int(sum(q['BR_R'] < q['BR_S'] - 1e-9 for q in res)),
                                             best_order=int(sum(q['BR_R_best_order'] < q['BR_S_best_order'] - 1e-9 for q in res)))
    out = R / 'parity' / f'reply_scan_{a.mode}.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summ, passes=res), indent=None))
    print(json.dumps(summ, indent=1), flush=True)


if __name__ == '__main__':
    main()
