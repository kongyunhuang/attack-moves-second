"""
engine.py, attack and defence what-if engine, per pass static optimum, attack best reply and robust optimum, with a multi-process full run
============================
For each pass released in the attacking third (the ball is beyond x = 17.5 m in the attacking direction),
  the defence takes up to 6 outfield defenders within 30 m of the ball (with a record 1 s before release),
  ordered by distance to the ball from near to far;
  the attack takes the 4 receivers with the highest chosen probability (with a record 1 s before release),
  moved in turn in the order of the record;
  each player picks points on a 2 m grid inside his own reachable circle (radius 3.5 m), two rounds each.
It reports six danger values, D0 (actual positions), BR0 (after the attack best reply to the actual positions),
D_S and BR_S (static joint optimum S, with the attack fixed and after the reply), BR_R (robust joint optimum R,
after the attack reply) and D_R (the attack fixed under R), plus the actual position, centre, S and R of each
defender, and the reply position of each receiver under the three defensive set-ups. The settings and results are the
same, bit for bit, as the JavaScript reference implementation in tests/parity/js_reference.js.
solve_single is the single-defender analysis of the web page, solveSingle in web/js/engine.js (one defender, 1 m grid, one round,
receivers sorted by chosen probability).
New options for robustness checks (off by default, results unchanged under the default settings). prev_lag of
Config changes the moment used for the reachable centre, movers_detected moves only detected players.
params_root of run switches to the leave-one-match-out parameters (each match uses the set fitted on the other
19 matches, see acup.fit).
New option for the web page (off by default). robust_best_of of Config makes R the better of R and S after the
attack reply. When on, each row gets an extra R_is_S.
att_rad of Config gives the attackers a reachable radius of their own (with att_step for their grid; the centre still
comes from the same moment as the defenders'), used by acup.danger_models to plan against a wrong guess of the reply.

Input  passes.jsonl written by acup.data.extract_passes; optionally prev_states.jsonl and the leave-one-match-out parameter directory
Output  <output dir>/engine_passes.jsonl (one line per pass, full float precision), run_info.json (settings, time, version)

Usage
  python -u -m acup.engine --passes results/passes.jsonl --out results/engine --workers 10
  python -u -m acup.engine --passes results/passes.jsonl --out results/robust/n_att_6 --workers 10 --config '{"n_att": 6}'
"""
import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .danger import danger, load_model, top_receivers
from .data import final_third, load_passes
from .fpmath import js_hypot
from .reach import centres, disc_grid
from .reply import best_response, descend
from .scene import scene_from_record
from .cachecheck import check_compiled


@dataclass
class Config:
    T: float = 1.0               # the reachable centre is the position T seconds before release plus the velocity times T
    rad: float = 3.5             # reachable radius, 0.5 * 7 * T**2
    def_step: float = 2.0        # grid step of defenders
    att_step: float = 2.0        # grid step of receivers
    n_def: int = 6
    n_att: int = 4
    rounds: int = 2              # rounds of coordinate descent of the defence
    att_rounds: int = 2          # rounds of coordinate ascent of the attack
    max_def_dist: float = 30.0   # move only defenders at most this close to the ball
    prev_lag: int = 10           # frames before release whose state gives the centre; if not 10, read the prev_states merged in through run(prev_path=...) (T changes with it)
    movers_detected: bool = False  # when true, move only the defenders and receivers detected at release, extrapolated players stay in place
    robust_best_of: bool = False   # when true, R is the better of R and S after the attack reply (coordinate descent gives a local solution, for a few passes R is worse than S)
    att_rad: float = None          # reachable radius of the attackers when they reply; None means rad (the same disc as the defenders)


def _f(a):
    return [float(v) for v in a]


def solve_pass(r, M, cfg=Config()):
    """All what-if results of one pass (dict). Returns None when there is no defender or receiver to move."""
    sc = scene_from_record(r)
    if cfg.prev_lag != 10:
        sc.prev = {p[0]: (p[1], p[2], p[3], p[4]) for p in r['prev_states'][str(cfg.prev_lag)]}
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    cand = [(k, js_hypot(de[k, 0] - sc.bx, de[k, 1] - sc.by)) for k in range(de.shape[0])
            if not sc.def_gk[k] and int(sc.def_ids[k]) in sc.prev and (sc.def_det[k] or not cfg.movers_detected)]
    cand = sorted([c for c in cand if c[1] <= cfg.max_def_dist], key=lambda c: c[1])[:cfg.n_def]
    top = set(int(k) for k in top_receivers(att, de, *args, cfg.n_att))
    rec = np.array([k for k in range(att.shape[0]) if k in top and int(sc.att_ids[k]) in sc.prev
                    and (sc.att_det[k] or not cfg.movers_detected)], dtype=np.int64)
    dfn = np.array([c[0] for c in cand], dtype=np.int64)
    if not len(dfn) or not len(rec):
        return None
    dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, cfg.T)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, cfg.T)
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    agx, agy = disc_grid(cfg.att_step, cfg.rad if cfg.att_rad is None else cfg.att_rad)
    act = de[dfn, :2].copy()
    br = {k: np.empty((len(rec), 2)) for k in ('0', 'S', 'R')}
    posS = np.empty((len(dfn), 2)); posR = np.empty((len(dfn), 2))
    att_args = (rec, rcx, rcy, agx, agy, cfg.att_rounds)

    D0 = danger(att, de, *args)
    BR0 = best_response(att, de, *args, *att_args, br['0'])
    D_S = descend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, False, *att_args, posS)
    BR_S = best_response(att, de, *args, *att_args, br['S'])
    de[dfn, :2] = act
    BR_R = descend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, True, *att_args, posR)
    D_R = danger(att, de, *args)
    best_response(att, de, *args, *att_args, br['R'])
    de[dfn, :2] = act
    extra = {}
    if cfg.robust_best_of:
        extra['R_is_S'] = bool(BR_S < BR_R)
        if BR_S < BR_R:
            BR_R, D_R = BR_S, D_S
            posR[:] = posS
            br['R'][:] = br['S']
    return dict(match=r['match'], event_id=r['event_id'], frame=r['frame'], period=r['period'], sgn=r['sgn'],
                lead_to_shot=r['lead_to_shot'], y=r['y'],
                D0=D0, BR0=BR0, D_S=D_S, BR_S=BR_S, BR_R=BR_R, D_R=D_R, n_def=len(dfn), n_att=len(rec),
                defs=[dict(id=int(sc.def_ids[k]), det=bool(sc.def_det[k]), c=[float(dcx[q]), float(dcy[q])], act=_f(act[q]),
                           S=_f(posS[q]), R=_f(posR[q])) for q, k in enumerate(dfn)],
                recs=[dict(id=int(sc.att_ids[k]), det=bool(sc.att_det[k]), c=[float(rcx[q]), float(rcy[q])], act=_f(att[k, :2]),
                           BR0=_f(br['0'][q]), BR_S=_f(br['S'][q]), BR_R=_f(br['R'][q])) for q, k in enumerate(rec)], **extra)


def solve_single(r, M, me_id, step=1.0, rad=3.5, n_att=4, att_step=2.0, att_rounds=2, T=1.0):
    """solveSingle() of web/js/engine.js, moving only one defender me_id. The receivers move in turn from the highest to the lowest chosen probability.
    The web page converts the scene so that the attack goes towards +x and then walks the grid. Here the grid offsets are multiplied by sgn, so the walking order is the same and so is the point picked in a tie."""
    sc = scene_from_record(r)
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    me = int(np.where(sc.def_ids == me_id)[0][0])
    rec = top_receivers(att, de, *args, n_att)
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, T)
    agx, agy = (sc.sgn * g for g in disc_grid(att_step, rad))
    gx, gy = (sc.sgn * g for g in disc_grid(step, rad))
    dfn = np.array([me], dtype=np.int64)
    dcx, dcy = centres(sc.def_ids[dfn], de[dfn], sc.prev, T)
    act = de[me, :2].copy()
    att_args = (rec, rcx, rcy, agx, agy, att_rounds)
    tmp = np.empty((len(rec), 2)); pos = np.empty((1, 2))
    D0 = danger(att, de, *args)
    BR0 = best_response(att, de, *args, *att_args, tmp)
    S = descend(att, de, *args, dfn, dcx, dcy, gx, gy, 1, False, *att_args, pos)
    S_pos = pos[0].copy()
    sBR = best_response(att, de, *args, *att_args, tmp)
    de[me, :2] = act
    R = descend(att, de, *args, dfn, dcx, dcy, gx, gy, 1, True, *att_args, pos)
    de[me, :2] = act
    return dict(D0=D0, BR0=BR0, S=[S, float(S_pos[0]), float(S_pos[1])], sBR=sBR, R=[R, float(pos[0, 0]), float(pos[0, 1])],
                recv=[int(sc.att_ids[k]) for k in rec], center=[float(dcx[0]), float(dcy[0])])


# ---------- batch ----------
_M = None


def _init(params_root=None):
    """When params_root is empty use the parameters in the package; otherwise read the leave-one-match-out parameters under <params_root>/<match>/ (acup.fit), taken by the match of the pass."""
    global _M
    if params_root is None:
        _M = load_model()
    else:
        _M = {int(d.name): load_model(d) for d in Path(params_root).iterdir() if d.is_dir()}


def _model(r):
    return _M[r['match']] if isinstance(_M, dict) else _M


def _work(chunk):
    out = []
    for i, r, cfg in chunk:
        res = solve_pass(r, _model(r), Config(**cfg))
        out.append((i, res))
    return out


def run(passes_path, out_dir, workers=1, step=1, offset=0, limit=None, cfg=Config(), chunk=4, params_root=None, prev_path=None):
    """For params_root see _init. prev_path is the prev_states.jsonl written by acup.data.extract_prev, needed when cfg.prev_lag is not 10."""
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    allr = final_third(load_passes(passes_path))
    if prev_path:
        ps = {(q['match'], q['event_id']): q for q in load_passes(prev_path)}
        for r in allr:
            r['prev_states'] = ps[(r['match'], r['event_id'])]
    sel = [(i, r) for i, r in enumerate(allr) if i % step == offset]
    if limit:
        sel = sel[:limit]
    print(f'Attacking-third passes {len(allr)}, this run {len(sel)}; settings {asdict(cfg)}; {workers} processes; parameters {params_root or "in package"}', flush=True)
    _init(params_root)
    solve_pass(sel[0][1], _model(sel[0][1]), cfg)     # compile once in the main process first, child processes read the numba cache
    check_compiled(_model(sel[0][1]), sel[0][1])      # stop if reply's compiled danger is stale (acup.cachecheck); robust and danger_models run through here too
    jobs = [[(i, r, asdict(cfg)) for i, r in sel[k:k + chunk]] for k in range(0, len(sel), chunk)]
    res = {}
    t1 = time.time()
    part = open(out_dir / 'engine_passes.partial.jsonl', 'w')
    every = max(1, len(sel) // 40)
    with ProcessPoolExecutor(max_workers=workers, initializer=_init, initargs=(params_root,)) as ex:
        futs = [ex.submit(_work, j) for j in jobs]
        last = 0
        for fu in as_completed(futs):
            for i, rr in fu.result():
                res[i] = rr
                part.write(json.dumps(dict(idx=i, res=rr)) + '\n')
            if len(res) - last >= every or len(res) == len(sel):
                last = len(res)
                el = time.time() - t1
                print(f'  {len(res)}/{len(sel)}  {el:.0f} s, about {el / len(res) * (len(sel) - len(res)):.0f} s left', flush=True)
    part.close()
    n_skip = 0
    with open(out_dir / 'engine_passes.jsonl', 'w') as f:
        for i, _ in sel:
            if res[i] is None:
                n_skip += 1
                continue
            f.write(json.dumps(dict(idx=i, **res[i])) + '\n')
    os.remove(out_dir / 'engine_passes.partial.jsonl')
    el = time.time() - t0
    try:                                                       # the resource module exists on macOS and Linux only; on Windows the memory figures are left out
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss_c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    except ImportError:
        rss = rss_c = float('nan')
    unit = 1 if sys.platform == 'darwin' else 1024             # macOS reports bytes, Linux reports KB
    import numba
    info = dict(passes=str(passes_path), params_root=None if params_root is None else str(params_root),
                prev_path=None if prev_path is None else str(prev_path), n_final_third=len(allr), n_selected=len(sel), n_skipped=n_skip, step=step, offset=offset,
                limit=limit, config=asdict(cfg), workers=workers, seconds_total=round(el, 1), seconds_solve=round(time.time() - t1, 1),
                max_rss_main_mb=round(rss * unit / 2**20, 1), max_rss_worker_mb=round(rss_c * unit / 2**20, 1),
                host=platform.node(), python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (out_dir / 'run_info.json').write_text(json.dumps(info, indent=1, ensure_ascii=False))
    print(f'Done {len(sel) - n_skip} passes (skipped {n_skip}), took {el:.0f} s, written to {out_dir / "engine_passes.jsonl"}', flush=True)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return out_dir / 'engine_passes.jsonl'


def main(argv=None):
    ap = argparse.ArgumentParser(description='Attack and defence what-if engine, batch run on attacking-third passes')
    ap.add_argument('--passes', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--step', type=int, default=1, help='take one pass in every step passes')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--config', default='{}', help='fields of Config to change, JSON, for example {"n_att": 6}')
    ap.add_argument('--params-root', default=None, help='leave-one-match-out parameter directory (lomo/ of acup.fit)')
    ap.add_argument('--prev', default=None, help='prev_states.jsonl, needed when prev_lag is not 10')
    a = ap.parse_args(argv)
    run(a.passes, a.out, a.workers, a.step, a.offset, a.limit, Config(**json.loads(a.config)), params_root=a.params_root,
        prev_path=a.prev)


if __name__ == '__main__':
    main()
