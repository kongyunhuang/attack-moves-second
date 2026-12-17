"""
reply_orders.py, how much the attackers' reply depends on the order in which the receivers move
============================
Both reply searches are coordinate ascent, the four receivers improving one after another, so the order can change the local
optimum. On one pass in five of results/engine, for staying put and the static, fixed-reach and robust plans, the same receivers
are moved in every order (up to 24), for the solver's reply and for the rad / 28 reply, and the highest of all is compared with the
stored judged value (the larger of the two replies in the scene order). The main numbers are recomputed with the highest replies.
With --robust the same for the robust plan (lam 0.5, results/robust/blend_plan), on the same passes, read next to the static plan's
highest replies from judged.jsonl; its spots are stored to 1e-4 m, so the scene order gives back its stored value within 1e-9, not
always bit for bit.

--every 1 runs every pass of results/engine instead of one in five, into results/robust/reply_orders_all (the one-in-five results
stay where they are); the default is unchanged, so the published run can be repeated as it was.
summarise and summarise_robust turn the judged rows into the summaries; acup.verify calls them on the per-pass table (its ro_best_*
columns), so the every-pass numbers are checked there too.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl (--robust also results/robust/blend_plan/per_pass_lam0.5.jsonl and
        judged.jsonl of the same folder)
Output  results/robust/reply_orders/judged.jsonl and summary.json; with --robust judged_robust.jsonl and summary_robust.json
        (results/robust/reply_orders_all/ with --every 1)

Usage
  PYTHONPATH=src python -u -m acup.reply_orders --workers 6
  PYTHONPATH=src python -u -m acup.reply_orders --robust --workers 11
  PYTHONPATH=src python -u -m acup.reply_orders --every 1 --workers 12, then the same with --robust   (every pass)
"""
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, TRUE_RADII, movers, steps
from .danger import load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, reply
from .reach import disc_grid

EVERY = 5
SETUPS = (('stay', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R'), ('Ua', 'BR_Ua'))
_NO = np.zeros(1)
_M = None


def _init():
    global _M
    _M = load_model()


def one(arg):
    r, e = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy, ox, oy = steps(cfg.rad)
    fgx, fgy = disc_grid(cfg.rad / JUDGE_DIV, cfg.rad)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    out = dict(match=e['match'], event_id=e['event_id'], n_orders=0)
    for name, key in SETUPS:
        de[dfn, :2] = act if name == 'stay' else np.array([d[name] for d in e['defs']])
        best = -1.0; n = 0
        for p in itertools.permutations(range(len(rec))):
            p = np.array(p, dtype=np.int64)
            own = reply(att, de, *args, rec[p], rcx[p], rcy[p], agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st)
            fine = reply(att, de, *args, rec[p], rcx[p], rcy[p], fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, tmp, st)
            best = max(best, own, fine); n += 1
            if n == 1:
                assert max(own, fine) == e[key], (e['match'], e['event_id'], name)   # the scene order gives back the stored judged value
        de[dfn, :2] = act
        out[key] = e[key]; out[key + '_best_order'] = float(best); out['n_orders'] = n
    return out


def one_robust(arg):
    """The robust plan's spots, every order of the reacting receivers for both replies; the stored value at 3.5 m beside the highest."""
    r, e, spots, stored = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy, ox, oy = steps(cfg.rad)
    fgx, fgy = disc_grid(cfg.rad / JUDGE_DIV, cfg.rad)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    de[dfn, :2] = np.array(spots)
    best, first, n = -1.0, None, 0
    for p in itertools.permutations(range(len(rec))):
        p = np.array(p, dtype=np.int64)
        own = reply(att, de, *args, rec[p], rcx[p], rcy[p], agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st)
        fine = reply(att, de, *args, rec[p], rcx[p], rcy[p], fgx, fgy, cfg.att_rounds, False, _NO, _NO, cfg.rad, CAP, tmp, st)
        best = max(best, own, fine); n += 1
        if n == 1:
            first = float(max(own, fine))
            assert abs(first - stored) < 1e-9, (e['match'], e['event_id'], first, stored)   # the scene order gives back the stored value (spots stored to 1e-4 m)
    de[dfn, :2] = act
    return dict(match=e['match'], event_id=e['event_id'], BR_B=stored, BR_B_scene=first, BR_B_best_order=float(best), n_orders=n)


def out_dir(R, every):
    return R / 'robust' / ('reply_orders' if every == EVERY else 'reply_orders_all' if every == 1 else f'reply_orders_every{every}')


def summary_robust(R, every=EVERY):
    """The robust plan's highest replies next to staying put's and the static plan's (judged.jsonl), on the same passes."""
    out = out_dir(R, every)
    J = {(q['match'], q['event_id']): q for q in map(json.loads, open(out / 'judged.jsonl'))}
    rows = [dict(J[(q['match'], q['event_id'])], **q) for q in map(json.loads, open(out / 'judged_robust.jsonl'))]
    keys = [(e['match'], e['event_id']) for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl'))]
    order = {k: i for i, k in enumerate(keys)}
    rows.sort(key=lambda q: order[(q['match'], q['event_id'])])
    s = summarise_robust(rows, every)
    (out / 'summary_robust.json').write_text(json.dumps(s, indent=1))
    return s


def summarise_robust(rows, every):
    """Rows with BR0, BR_S and BR_B (the stored judged values at 3.5 m) and the same with _best_order; acup.verify calls it on the per-pass table.
    n_scene_not_bitwise only when the rows carry BR_B_scene."""
    s = dict(n_passes=len(rows), every=every)
    for lab, suf in (('stored', ''), ('best_order', '_best_order')):
        st, S, B = (np.array([q[k + suf] for q in rows]) for k in ('BR0', 'BR_S', 'BR_B'))
        s[lab] = dict(stay=float(st.mean()), S=float(S.mean()), robust=float(B.mean()), robust_over_S=float((st - B).mean() / (st - S).mean() - 1),
                      S_worse=float(np.mean(S > st + 1e-9)), robust_worse=float(np.mean(B > st + 1e-9)))
    d = np.array([q['BR_B_best_order'] - q['BR_B'] for q in rows])
    s['BR_B'] = dict(n_higher=int((d > 1e-12).sum()), share_higher=float((d > 1e-12).mean()), mean_pp=float(d.mean() * 100), max_pp=float(d.max() * 100),
                     n_higher_1pp=int((d > 0.01).sum()))
    if all('BR_B_scene' in q for q in rows):
        s['BR_B']['n_scene_not_bitwise'] = int(sum(q['BR_B_scene'] != q['BR_B'] for q in rows))
    return s


def summarise(rows, every):
    """Rows of judged.jsonl (BR0, BR_S, BR_R, BR_Ua and the same with _best_order): the means with the stored and the best order, and how
    often and by how much another order finds a higher reply; acup.verify calls it on the per-pass table."""
    s = dict(n_passes=len(rows), every=every, stored=means(rows, ''), best_order=means(rows, '_best_order'))
    for _, k in SETUPS:
        d = np.array([q[k + '_best_order'] - q[k] for q in rows])
        s[k] = dict(n_higher=int((d > 1e-12).sum()), share_higher=float((d > 1e-12).mean()), mean_pp=float(d.mean() * 100), max_pp=float(d.max() * 100),
                    n_higher_1pp=int((d > 0.01).sum()))
    return s


def means(rows, suf):
    X = {k: np.array([q[k + suf] for q in rows]) for _, k in SETUPS}
    st = X['BR0']
    return dict(stay=float(st.mean()), S=float(X['BR_S'].mean()), R=float(X['BR_R'].mean()), Ua=float(X['BR_Ua'].mean()),
                Ua_over_S=float((st - X['BR_Ua']).mean() / (st - X['BR_S']).mean() - 1), R_over_S=float((st - X['BR_R']).mean() / (st - X['BR_S']).mean() - 1),
                S_worse=float(np.mean(X['BR_S'] > st + 1e-9)), R_worse=float(np.mean(X['BR_R'] > st + 1e-9)), Ua_worse=float(np.mean(X['BR_Ua'] > st + 1e-9)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--robust', action='store_true', help='the robust plan (lam 0.5) on the same passes, into judged_robust.jsonl and summary_robust.json')
    ap.add_argument('--summary', action='store_true', help='with --robust, only the summary')
    ap.add_argument('--every', type=int, default=EVERY, help='one pass in this many (5, the published sample, by default; 1 for every pass, into reply_orders_all)')
    a = ap.parse_args()
    R = Path(a.results); out = out_dir(R, a.every); out.mkdir(parents=True, exist_ok=True)
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')][::a.every]
    if a.robust:
        if not a.summary:
            k35 = TRUE_RADII.index(3.5)
            B = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
            jobs = [(passes[(e['match'], e['event_id'])], e, B[(e['match'], e['event_id'])]['spots'], B[(e['match'], e['event_id'])]['by_radius'][k35]) for e in eng]
            print(f'robust plan, {len(jobs)} passes (one in {a.every}), {a.workers} processes', flush=True)
            t0 = time.time(); rows = []
            with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
                for i, row in enumerate(ex.map(one_robust, jobs, chunksize=4)):
                    rows.append(row)
                    if (i + 1) % 50 == 0 or i + 1 == len(jobs):
                        el = time.time() - t0
                        print(f'  {i + 1}/{len(jobs)} passes  {el:.0f} s, about {el / (i + 1) * (len(jobs) - i - 1):.0f} s left', flush=True)
            with open(out / 'judged_robust.jsonl', 'w') as f:
                for row in rows:
                    f.write(json.dumps(row) + '\n')
        print(json.dumps(summary_robust(R, a.every), indent=1))
        return
    print(f'{len(eng)} passes (one in {a.every}), {a.workers} processes', flush=True)
    t0 = time.time(); rows = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex:
        for i, row in enumerate(ex.map(one, [(passes[(e['match'], e['event_id'])], e) for e in eng], chunksize=4)):
            rows.append(row)
            if (i + 1) % 50 == 0 or i + 1 == len(eng):
                el = time.time() - t0
                print(f'  {i + 1}/{len(eng)} passes  {el:.0f} s, about {el / (i + 1) * (len(eng) - i - 1):.0f} s left', flush=True)
    with open(out / 'judged.jsonl', 'w') as f:
        for row in rows:
            f.write(json.dumps(row) + '\n')
    summ = summarise(rows, a.every)
    (out / 'summary.json').write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))
    print(f'written {out} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
