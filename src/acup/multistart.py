"""
multistart.py, the defensive searches started from the other plans' spots
============================
Every plan is a local search that starts from where the defenders stood. On some passes another plan's spots score better on a
plan's own target (with the attack still, the robust spots beat the static ones on 5% of passes), so the searches are local
too. This run, kept apart from the default results, starts each search again from the other plans' spots and keeps the best:
  static       the static search (danger with the attack still) started from the robust spots and from the fixed-reach spots;
               the lowest of these two and the stored static plan is kept (every pass, the search is cheap)
  fixed_reach  the fixed-reach search (danger after the solver's reply within 3.5 m) started from the static and the robust spots,
               on the passes where one of those beats the fixed-reach spots on that target
  robust       the robust search (mean of the danger with the attack still and after the solver's replies within 0.875, 1.75
               and 3.5 m) started from the static and the fixed-reach spots, on the passes where one of those beats the robust
               spots on the judged mean
A plan that changes is judged as everywhere, at radius 0 (the danger itself) and after the larger of the two replies within
0.875, 1.75, 2.5, 3.5 and 5.25 m; an unchanged plan keeps its stored values.
Every pass is written as soon as it is done, and a run skips the passes already in any file of the same plan, scope and starts
(its own, or another part's copied from another machine), so a run can be stopped and resumed, split into parts (--every, --offset),
or met from the other end by a second machine (--reverse). The subset is part of the full run (same search, same starts), so a
full run skips the passes its subset run has done and the summary merges them.

Input   results/passes.jsonl, results/engine/engine_passes.jsonl
Output  results/robust/multistart/<plan>.jsonl and summary.json

Usage
  PYTHONPATH=src python -u -m acup.multistart static --workers 8
  PYTHONPATH=src python -u -m acup.multistart fixed_reach --workers 8
  PYTHONPATH=src python -u -m acup.multistart robust --workers 8
  PYTHONPATH=src python -u -m acup.multistart robust --scope full --every 4 --offset 1 --workers 8   (one part of four)
  PYTHONPATH=src python -u -m acup.multistart robust --scope full --skip-subset --workers 8   (the rest of a subset run done elsewhere)
  PYTHONPATH=src python -m acup.multistart summary
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .deviation_weights import load_weights
from .converged import JUDGE_DIV, PLAN_RADII, TRUE_RADII, fine_reply, level_arrays, mean_obj, movers, plan_mean, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .grid_converge import CAP, plan, reply
from .reach import disc_grid

DATA_WEIGHTS = load_weights()   # the real-deviation weights for 0, 0.875, 1.75 and 3.5 m (acup.deviation_weights, as acup.evidence)
KEY = dict(static='S', fixed_reach='R', robust='Ua')
_M = None


def _init():
    global _M
    _M = load_model()


def judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st):
    out = []
    for rd in TRUE_RADII:
        if rd == 0:
            out.append(float(danger(att, de, *args)))
        else:
            agx, agy, ox, oy = steps(rd)
            own = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rd, CAP, tmp, st)
            fine = fine_reply(att, de, args, rec, rcx, rcy, rd, cfg.att_rounds, JUDGE_DIV, tmp, st)
            out.append(float(max(own, fine)))
    return out


def one(arg):
    which, r, e, start_names, newS, carry = arg
    cfg = Config()
    sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, _M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d['id'] for d in e['defs']]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    spots = {k: np.array([d[k] for d in e['defs']]) for k in ('S', 'R', 'Ua')}
    if newS is not None:   # the static plan of the static multistart run, where it changed
        spots['S'] = np.array([newS[str(d['id'])] for d in e['defs']])
    spots['carry_on'] = np.column_stack([dcx, dcy]) if carry else None   # the centre of each reachable disc, where his run was taking him
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(PLAN_RADII)
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    key = KEY[which]

    def objective(pos):
        de[dfn, :2] = pos
        if which == 'static':
            v = danger(att, de, *args)
        elif which == 'fixed_reach':
            v = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, tmp, st)
        else:
            v = mean_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, CAP, tmp, st)
        de[dfn, :2] = act
        return float(v)

    def search(start):
        de[dfn, :2] = start
        pos = np.empty((len(dfn), 2)); s2 = np.zeros(2, dtype=np.int64)
        if which == 'static':
            v = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, s2)
        elif which == 'fixed_reach':
            v = plan(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, True, True, ox, oy, cfg.rad, CAP, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, pos, s2)
        else:
            v = plan_mean(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, pos, s2)
        de[dfn, :2] = act
        return float(v), pos

    best_v, best_pos, best_from = objective(spots[key]), spots[key], 'stored'
    starts = tuple(start_names) + (('carry_on',) if carry else ())
    tried = {}
    for s in starts:
        v, pos = search(spots[s])
        tried[s] = v
        if v < best_v - 1e-12:
            best_v, best_pos, best_from = v, pos, s
    out = dict(match=e['match'], event_id=e['event_id'], plan=which, obj_stored=objective(spots[key]), obj_from=tried, obj_best=best_v, best_from=best_from,
               changed=best_from != 'stored')
    if out['changed']:
        de[dfn, :2] = best_pos
        out['by_radius'] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
        de[dfn, :2] = act
        out['spots'] = {int(sc.def_ids[k]): [float(best_pos[q, 0]), float(best_pos[q, 1])] for q, k in enumerate(dfn)}
    return out


def new_static(R):
    """The static plan after its own multistart run (spots and judged radii where it changed), keyed by pass."""
    f = R / 'robust' / 'multistart' / 'static.jsonl'
    return {(q['match'], q['event_id']): q for q in map(json.loads, open(f))} if f.exists() else {}


def subset(which, rows, NS=None):
    """The passes a search is started again on in the quick version: where another plan beats it on its own target."""
    if which == 'static':
        return rows
    if which == 'fixed_reach':
        return [e for e in rows if min(e['BR_S_own'], e['BR_Ua_own']) < e['BR_R_own'] - 1e-12]
    def by(e, k):
        q = (NS or {}).get((e['match'], e['event_id']))
        return q['by_radius'] if k == 'S' and q and q['changed'] else e['by_radius'][k]
    m = lambda e, k: float(np.mean([by(e, k)[i] for i in (0, 1, 2, 4)]))   # the robust target, judged
    return [e for e in rows if min(m(e, 'S'), m(e, 'R')) < m(e, 'Ua') - 1e-12]


def read_done(f):
    """The passes already written to a run's file, keyed by pass. A line cut short by a stopped run is dropped (and the file is
    rewritten without it), so the pass is searched again."""
    d, bad = {}, False
    if not f.exists():
        return d
    for line in open(f):
        try:
            q = json.loads(line)
            d[(q['match'], q['event_id'])] = q
        except (json.JSONDecodeError, KeyError):
            bad = True
    if bad:
        with open(f, 'w') as g:
            for q in d.values():
                g.write(json.dumps(q) + '\n')
    return d


def subset_patterns(which):
    """The files of a plan's subset runs without the carry-on start (the ones a full run of the same plan can reuse)."""
    return (f'{which}_subset.jsonl', f'{which}_subset_part*.jsonl')


def summary(R):
    """The default plans next to three versions: static only (the static plan started again on every pass), quick (plus the robust
    plan started again where the new static plan or the fixed-reach plan beats it on its target) and symmetric (every plan started
    again on every pass from the other two plans' spots), with the gains, the shares worse than staying put and what changed."""
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    out = R / 'robust' / 'multistart'

    def load(*patterns):
        d = {}
        for pat in patterns:
            for f in sorted(out.glob(pat)):
                d.update(read_done(f))
        return d
    files = dict(static=load('static.jsonl'), fixed_subset=load(*subset_patterns('fixed_reach')), robust_subset=load(*subset_patterns('robust')))
    # the full runs skip the passes of their subset runs (the same search), so the symmetric version merges the two
    files['fixed_full'] = {**files['fixed_subset'], **load('fixed_reach_full.jsonl', 'fixed_reach_full_part*.jsonl')}
    files['robust_full'] = {**files['robust_subset'], **load('robust_full.jsonl', 'robust_full_part*.jsonl')}
    versions = dict(static_only=dict(S=files['static']), quick=dict(S=files['static'], R=files['fixed_subset'], Ua=files['robust_subset']),
                    symmetric=dict(S=files['static'], R=files['fixed_full'], Ua=files['robust_full']))
    old = {k: np.array([e['by_radius'][k] for e in rows]) for k in ('stay', 'S', 'R', 'Ua')}
    match = np.array([e['match'] for e in rows]); ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(0); boot = [np.concatenate([idx[i] for i in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    ci = lambda f: [float(np.percentile([f(b) for b in boot], 2.5)), float(np.percentile([f(b) for b in boot], 97.5))]
    k35, kw = TRUE_RADII.index(3.5), [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]

    def metrics(Y):
        e = {p: float(Y[p][:, k35].mean()) for p in Y}
        for p in ('R', 'Ua'):
            g = lambda ix, p=p: float((Y['stay'][ix, k35] - Y[p][ix, k35]).mean() / (Y['stay'][ix, k35] - Y['S'][ix, k35]).mean() - 1)
            e[p + '_over_S'] = g(np.arange(len(rows))); e[p + '_over_S_ci'] = ci(g)
        W = {p: sum(w * Y[p][:, i] for w, i in zip(DATA_WEIGHTS, kw)) for p in Y}
        gw = lambda ix: float((W['stay'][ix] - W['Ua'][ix]).mean() / (W['stay'][ix] - W['S'][ix]).mean() - 1)
        e['weighted_Ua_over_S'] = gw(np.arange(len(rows))); e['weighted_Ua_over_S_ci'] = ci(gw)
        for p in ('S', 'R', 'Ua'):
            e[p + '_worse'] = float(np.mean(Y[p][:, k35] > Y['stay'][:, k35] + 1e-9))
            e[p + '_worse_by_radius'] = [float(np.mean(Y[p][:, j] > Y['stay'][:, j] + 1e-9)) for j in range(len(TRUE_RADII))]
        e['n_static_loses_frozen'] = int(np.sum((Y['S'][:, 0] > Y['Ua'][:, 0] + 1e-12) | (Y['S'][:, 0] > Y['R'][:, 0] + 1e-12)))
        return e
    s = dict(n_passes=len(rows), radii=list(TRUE_RADII), stored=metrics(old))
    for name, v in versions.items():
        Y = dict(stay=old['stay'])
        for p in ('S', 'R', 'Ua'):
            q = v.get(p) or {}
            Y[p] = np.array([q[(e['match'], e['event_id'])]['by_radius'] if (e['match'], e['event_id']) in q and q[(e['match'], e['event_id'])]['changed'] else e['by_radius'][p] for e in rows])
        runs = {}
        for p in ('S', 'R', 'Ua'):
            q = v.get(p) or {}
            ch = [x for x in q.values() if x['changed']]
            runs[p] = dict(n_tried=len(q), n_changed=len(ch), mean_obj_drop=float(np.mean([x['obj_stored'] - x['obj_best'] for x in ch])) if ch else 0.0,
                           from_counts={f: sum(x['best_from'] == f for x in ch) for f in ('S', 'R', 'Ua', 'carry_on')})
        complete = all(runs[p]['n_tried'] == len(rows) for p in ('S', 'R', 'Ua'))
        s[name] = dict(metrics(Y), runs=runs, complete=complete)
    s['symmetric_complete'] = s['symmetric']['complete']
    (out / 'summary.json').write_text(json.dumps(s, indent=1))
    print(json.dumps({k: (v if not isinstance(v, dict) else {q: w for q, w in v.items() if q in ('S', 'R', 'Ua', 'Ua_over_S', 'weighted_Ua_over_S', 'S_worse', 'Ua_worse', 'complete', 'runs')}) for k, v in s.items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('which', choices=('static', 'fixed_reach', 'robust', 'summary'))
    ap.add_argument('--results', default='results'); ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--scope', choices=('subset', 'full'), default='full', help='full: every pass (the symmetric version); subset: only where another plan beats this one')
    ap.add_argument('--carry', action='store_true', help='also start from the centres of the reachable discs (no decision)')
    ap.add_argument('--every', type=int, default=1, help='every n-th pass only')
    ap.add_argument('--offset', type=int, default=0, help='with --every, start at this pass (to split a run into parts)')
    ap.add_argument('--reverse', action='store_true', help='search the passes from the last one, so a second machine can work towards a first one')
    ap.add_argument('--skip-subset', action='store_true', help='with --scope full, leave out the subset passes (a subset run elsewhere covers them)')
    a = ap.parse_args()
    R = Path(a.results); out = R / 'robust' / 'multistart'; out.mkdir(parents=True, exist_ok=True)
    if a.which == 'summary':
        summary(R); return
    passes = {(r['match'], r['event_id']): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    rows = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    NS = new_static(R) if a.which != 'static' else {}
    todo = (rows if a.scope == 'full' else subset(a.which, rows, NS))[a.offset::a.every]
    names = {'static': ('Ua', 'R'), 'fixed_reach': ('S', 'Ua'), 'robust': ('S', 'R')}[a.which]   # S here is the static plan after its multistart run
    nsk = lambda e: (NS[(e['match'], e['event_id'])]['spots'] if (e['match'], e['event_id']) in NS and NS[(e['match'], e['event_id'])]['changed'] else None)
    tag = f"{a.which}{'' if a.which == 'static' else '_' + a.scope}{'_carry' if a.carry else ''}{'' if a.every == 1 else f'_part{a.offset}of{a.every}'}"
    fout = out / f'{tag}.jsonl'
    base = tag.split('_part')[0]   # every file of the same plan, scope and starts counts as done, whichever part or machine wrote it
    done = set()
    for f in [out / f'{base}.jsonl'] + sorted(out.glob(f'{base}_part*.jsonl')):
        done |= set(read_done(f))
    reuse = set()
    if a.scope == 'full' and a.which != 'static' and not a.carry:   # passes its subset run has done (the same search)
        for pat in subset_patterns(a.which):
            for f in out.glob(pat):
                reuse |= set(read_done(f))
    if a.skip_subset and a.scope == 'full' and a.which != 'static':
        reuse |= {(e['match'], e['event_id']) for e in subset(a.which, rows, NS)}
    left = [e for e in todo if (e['match'], e['event_id']) not in done | reuse]
    if a.reverse:
        left = left[::-1]
    print(f'{tag}, {len(todo)} passes ({len(todo) - len(left)} already done, {len(left)} to search), starts {names + (("carry_on",) if a.carry else ())}, '
          f'{a.workers} processes', flush=True)
    t0 = time.time(); n = n_ch = 0
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init) as ex, open(fout, 'a') as f:
        futs = [ex.submit(one, (a.which, passes[(e['match'], e['event_id'])], e, names, nsk(e), a.carry)) for e in left]
        for fu in as_completed(futs):
            q = fu.result()
            f.write(json.dumps(q) + '\n'); f.flush()   # written as it comes, so a stopped run loses only the passes in flight
            n += 1; n_ch += q['changed']
            if n % 25 == 0 or n == len(left):
                el = time.time() - t0
                print(f'  {n}/{len(left)} passes, {n_ch} changed  {el:.0f} s, about {el / n * (len(left) - n):.0f} s left', flush=True)
    print(f'written {fout} in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
