"""
compare.py, compare acup results with the js_reference.js reference values, pass by pass
============================
The three modes match those of js_reference.js. For each quantity it reports the maximum absolute error and
the share of values that are bit-for-bit identical. Positions must be exactly equal.
  options  D of each pass; for each option, its id, logit success rate, success rate, threat, distance, forward component
  joint    D0, BR0, D_S, BR_S, BR_R; ids of the moved defenders and receivers; centre, actual position, S, R, and receiver positions under BR0
  single   D0, BR0, S (value and position), sBR, R (value and position), receiver order, centre
Pass criterion: the maximum absolute error of all values is at most 1e-6, and all positions and ids are exactly equal.
The comparison result is written to compare_<mode>.json in the same directory.

Input  passes.jsonl, output of js_reference.js
Output  terminal print, compare_<mode>.json; exit code 1 on failure

Usage
  PYTHONPATH=src python tests/parity/compare.py options <passes.jsonl> results/parity/js_options.jsonl
  python tests/parity/compare.py joint <passes.jsonl> results/parity/js_joint.jsonl [workers]   (c1c also works)
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from acup.danger import MAXP, danger, load_model, options
from acup.data import final_third, load_passes
from acup.engine import solve_pass, solve_single
from acup.scene import scene_from_record

TOL = 1e-6


def _norm(x):
    """Convert every number to float before comparing (in JSON, 3 and 3.0 are the same float64); lists are converted item by item."""
    if isinstance(x, (list, tuple, np.ndarray)):
        return [_norm(v) for v in x]
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, str):
        return x
    return float(x)


class Tally:
    def __init__(self):
        self.err = {}; self.n = {}; self.same = {}; self.mism = []

    def val(self, key, a, b, where):
        e = abs(float(a) - float(b))
        self.err[key] = max(self.err.get(key, 0.0), e)
        self.n[key] = self.n.get(key, 0) + 1
        self.same[key] = self.same.get(key, 0) + int(float(a) == float(b))
        if e > TOL:
            self.mism.append(dict(where=where, key=key, py=float(a), js=float(b)))

    def exact(self, key, a, b, where):
        self.n[key] = self.n.get(key, 0) + 1
        ok = _norm(a) == _norm(b)
        self.same[key] = self.same.get(key, 0) + int(ok)
        if not ok:
            self.mism.append(dict(where=where, key=key, py=a, js=b))

    def report(self, mode, extra):
        keys = sorted(self.n)
        summ = dict(mode=mode, tol=TOL, **extra, items={k: dict(n=self.n[k], identical=self.same[k],
                    max_abs_err=self.err.get(k)) for k in keys}, n_mismatch=len(self.mism), mismatches=self.mism[:50])
        for k in keys:
            e = self.err.get(k)
            print(f'  {k:10s} {self.n[k]:7d} values  bit-identical {self.same[k]:7d}' + ('' if e is None else f'  max abs error {e:.3g}'))
        print(f'{len(self.mism)} mismatches (above {TOL} or position differs)', flush=True)
        return summ


def py_options(r, M):
    sc = scene_from_record(r)
    o = [np.empty(MAXP, dtype=np.int64)] + [np.empty(MAXP) for _ in range(5)]
    args = (sc.att, sc.def_, sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    n = options(*args, *o)
    D = danger(*args)
    return D, [[int(sc.att_ids[o[0][k]])] + [float(o[j][k]) for j in range(1, 6)] for k in range(n)]


def cmp_options(passes, js):
    M = load_model(); t = Tally()
    for r, j in zip(passes, js):
        D, o = py_options(r, M)
        w = f"{r['match']}/{r['event_id']}"
        t.val('D', D, j['D'], w)
        t.exact('ids', [q[0] for q in o], [q[0] for q in j['o']], w)
        if len(o) == len(j['o']):
            for q, qj in zip(o, j['o']):
                for k, name in enumerate(['lp', 'p', 'V', 'd', 'fwd'], 1):
                    t.val(name, q[k], qj[k], w)
    return t


_M = None


def _init():
    global _M
    _M = load_model()


def _c1c(args):
    r, j = args
    if j.get('skipped'):
        return j['idx'], None, j
    return j['idx'], solve_pass(r, _M), j


def _single(args):
    r, j = args
    if j.get('skipped'):
        return j['idx'], None, j
    return j['idx'], solve_single(r, _M, j['me']), j


def cmp_c1c(passes, js, workers):
    allr = final_third(passes); t = Tally()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for idx, p, j in ex.map(_c1c, [(allr[j['idx']], j) for j in js], chunksize=2):
            w = f"idx {idx}"
            if p is None:
                t.exact('skipped', True, j.get('skipped', False), w); continue
            for k in ('D0', 'BR0', 'D_S', 'BR_S', 'BR_R'):
                t.val(k, p[k], j[k], w)
            t.exact('def_ids', [d['id'] for d in p['defs']], j['def_ids'], w)
            t.exact('att_ids', [d['id'] for d in p['recs']], j['att_ids'], w)
            for k, kj in (('c', 'c'), ('act', 'act'), ('S', 'S'), ('R', 'R')):
                t.exact('pos_' + k, [d[k] for d in p['defs']], j[kj], w)
            t.exact('pos_BR0', [d['BR0'] for d in p['recs']], j['BR0_pos'], w)
    return t


def cmp_single(passes, js, workers):
    allr = final_third(passes); t = Tally()
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        for idx, p, j in ex.map(_single, [(allr[j['idx']], j) for j in js], chunksize=2):
            w = f"idx {idx}"
            if p is None:
                continue
            for k in ('D0', 'BR0', 'sBR'):
                t.val(k, p[k], j[k], w)
            t.val('S_v', p['S'][0], j['S'][0], w); t.val('R_v', p['R'][0], j['R'][0], w)
            t.exact('pos_S', p['S'][1:], j['S'][1:], w); t.exact('pos_R', p['R'][1:], j['R'][1:], w)
            t.exact('recv', p['recv'], j['recv'], w); t.exact('center', p['center'], j['center'], w)
    return t


if __name__ == '__main__':
    mode, pp, jp = sys.argv[1:4]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    t0 = time.time()
    passes = load_passes(pp)
    js = [json.loads(l) for l in open(jp)]
    print(f'{mode}  {len(js)} reference rows', flush=True)
    t = {'options': lambda: cmp_options(passes, js), 'joint': lambda: cmp_c1c(passes, js, workers), 'c1c': lambda: cmp_c1c(passes, js, workers),
         'single': lambda: cmp_single(passes, js, workers)}[mode]()
    summ = t.report(mode, dict(passes=pp, reference=jp, n_rows=len(js), seconds=round(time.time() - t0, 1)))
    Path(jp).with_name(f'compare_{mode}.json').write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    sys.exit(0 if not t.mism else 1)
