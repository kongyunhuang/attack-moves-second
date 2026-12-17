"""
api.py, the three entry points of the package, plan a pass, stress-test any defensive set-up, explain a backfire
============================
plan(record)                 the defensive plans for one pass. The static plan minimises the danger D with the attack standing
                             still and the fixed-reach plan minimises it after the attack's best reply within 3.5 m. The robust
                             plan (recommended) is held to two tests at once, half the mean danger over 20 draws of real
                             movement (each reacting receiver at the centre of his run plus the deviation of a real receiver
                             from another pass of the same match) plus half the mean danger after the attack's best replies
                             within rad / 4, rad / 2 and rad (acup.blend_plan, lam 0.5). The reaction-only plan is the second
                             half alone with the attack standing still in place of the draws (the plain mean over the attack
                             still and the three replies), kept for comparison. Returns each moved defender's
                             spot under every plan and each plan's danger, still and after the reply, under the keys
                             staying_put, static, fixed_reach, robust and robust_reaction_only.
stress_test(record, spots)   the danger of any defensive set-up (spots from this package or from any other tool, any subset of
                             defenders by player id, the rest at their actual positions) with the attack standing still and
                             after replies within rad / 4, rad / 2 and rad, next to staying put, and whether it ends worse;
                             with real= also the mean danger under the test draws of real movement (key real_movement).
record_from_arrays(...)      a record from plain arrays (positions and velocities at the pass and a second earlier, ball,
                             passer), for moments that are not in results/passes.jsonl; docs/API.md has the fields.
explain(record)              (the static plan only) when the static plan ends worse than staying put after the reply, the receiver who gains most
                             from it (his contribution to D, staying put against the static plan, both after the reply) and the
                             key defender (the single defender whose move from his static spot to his robust spot lowers the
                             danger after the reply most).
A record is one line of results/passes.jsonl (acup.data), or a dict made by record_from_arrays. plan, stress_test and explain take
config={rad, n_def, n_att, max_def_dist, T} to change the reachable radius and how many defenders and receivers move. The search is the converged one of acup.converged (defence 2 m grid
plus 0.25 m refinement, attack 0.5 m grid plus refinement); every value after a reply is the larger of the solver's reply and
the reply on a grid of step rad / 28 (both are local searches, the larger is the tighter lower bound). The draws of real movement
of a pass of the data are those of the published results (seeded by its place in params/draw_order.json, pool from the other
passes of its match in that order), taken from results/engine when it is there or rebuilt from the passes of the match (records=,
or --passes on the command line, which reads results/passes.jsonl of the repository, else results/quickstart/passes.jsonl); a scene
from elsewhere needs robust=dict(pool=...). results/engine is looked up in the repository first, then in the current folder. plan takes a few minutes per pass on one core
of a laptop; stress_test and explain take seconds (explain without plans= runs plan first).

Input  a pass record, optionally the model (acup.danger.load_model) and spots {player id: [x, y]}
Output dicts of floats and lists, ready for json

Usage
  from acup.api import plan, stress_test, explain
  PYTHONPATH=src python -m acup.api plan --match 1996435 --event 8_828
  PYTHONPATH=src python -m acup.api plan --match 1996435 --event 8_828 --reaction-only     (skips the robust plan, about two minutes)
  PYTHONPATH=src python -m acup.api stress_test --match 1996435 --event 8_828 --spots spots.json
  PYTHONPATH=src python -m acup.api stress_test --match 1996435 --event 8_828 --spots spots.json --real   (adds real movement)
  PYTHONPATH=src python -m acup.api explain --match 1996435 --event 8_828
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from .converged import JUDGE_DIV, PLAN_RADII, fine_reply, level_arrays, movers, plan_mean, solve_pass, steps
from .danger import danger, load_model
from .data import final_third, load_passes
from .engine import Config
from .explain import explain as _explain_D
from .grid_converge import CAP, reply
from .reach import disc_grid
from .reply import EPS as REPLY_EPS
from .real_moves import DRAWS, deviations, draw_order, draw_positions

RADII = (0.0,) + tuple(PLAN_RADII)          # attack still, rad / 4, rad / 2, rad at the default 3.5 m
CONFIG_KEYS = ('rad', 'n_def', 'n_att', 'max_def_dist', 'T')   # what config= may change (acup.engine.Config)
NAMES = dict(stay='staying_put', S='static', R='fixed_reach', B='robust', Ua='robust_reaction_only')   # internal names of the result files -> names given to users
LAM = 0.5   # weight of real movement in the robust plan's objective (acup.blend_plan); the rest goes to the replies
from .expected_plan import PLAN_SEED0   # noqa: E402  planning draws of pass i seed PLAN_SEED0 + i
_M = None


def _model(M):
    global _M
    if M is not None:
        return M
    if _M is None:
        _M = load_model()
    return _M


def _judge(sc, args, rec, rcx, rcy, rad, cfg, tmp, st):
    """Danger after the reply within rad, the larger of the solver reply and the rad / 28 reply (rad 0, D itself)."""
    if rad == 0:
        return float(danger(sc.att, sc.def_, *args))
    agx, agy, ox, oy = steps(rad)
    own = reply(sc.att, sc.def_, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, rad, CAP, tmp, st)
    fine = fine_reply(sc.att, sc.def_, args, rec, rcx, rcy, rad, cfg.att_rounds, JUDGE_DIV, tmp, st)
    return float(max(own, fine))


def _config(config):
    """A Config with the given fields changed. rad is the reachable radius in metres (3.5 by default); the robust plan then assumes
    rad / 4, rad / 2 and rad, and stress_test judges at those radii."""
    config = dict(config or {})
    bad = [k for k in config if k not in CONFIG_KEYS]
    if bad:
        raise ValueError(f'config can change {CONFIG_KEYS}, not {bad}')
    return Config(**config)


def _radii(cfg):
    return (cfg.rad / 4, cfg.rad / 2, cfg.rad)


def _setup(record, M, cfg=None):
    cfg = cfg or Config()
    m = movers(record, M, cfg)
    if m is None:
        raise ValueError('no defender or receiver to move in this pass (no state one second before release)')
    return (cfg,) + m


ROOT = Path(__file__).resolve().parents[2]   # the repository, when the package runs from a checkout


def _engine_rows():
    """The rows of results/engine of the repository (or of the current folder), None when neither has them."""
    for f in (ROOT / 'results' / 'engine' / 'engine_passes.jsonl', Path('results') / 'engine' / 'engine_passes.jsonl'):
        if f.exists():
            return [json.loads(line) for line in open(f)]
    return None


def _rows_from_records(records, M, cfg):
    """Rows in the form of results/engine (match, event_id, sgn and each reacting receiver's detection, centre and position) for pass
    records, enough for the pools of real deviations; passes with nobody to move are left out, as in results/engine."""
    out = []
    for r in records:
        m = movers(r, M, cfg)
        if m is None:
            continue
        sc, rec, rcx, rcy = m[0], m[3], m[6], m[7]
        out.append(dict(match=r['match'], event_id=r['event_id'], sgn=r['sgn'],
                        recs=[dict(det=bool(sc.att_det[k]), c=[float(rcx[q]), float(rcy[q])], act=[float(v) for v in sc.att[k, :2]]) for q, k in enumerate(rec)]))
    return out


def robust_draws(record, M=None, config=None, records=None):
    """The pool of real deviations and the seed of the planning draws for the robust plan of one pass, as in the published results.
    The pool lists the detected receivers' deviations of the other passes of the same match, in the order of params/draw_order.json,
    read from results/engine when it holds the pass, else rebuilt from records (the attacking-third passes of the match, as
    acup.data writes them). The seed is PLAN_SEED0 plus the pass's place in that order. Returns (pool, seed, source)."""
    key = (int(record['match']), str(record['event_id']))
    order = draw_order()
    rows, source = _engine_rows(), 'results/engine'
    if rows is None or key not in {(e['match'], e['event_id']) for e in rows}:
        if records is None:
            raise ValueError('the robust plan needs real deviations: give records= (the attacking-third passes of the match), run from a '
                             'checkout with results/engine, or pass robust=dict(pool=array of (dx, dy), seed=...) for a scene from elsewhere')
        same = [r for r in records if int(r['match']) == key[0]]
        rows = _rows_from_records(same, _model(M), _config(config))
        rows.sort(key=lambda e: order.get((int(e['match']), str(e['event_id'])), len(order)))
        source = 'records'
    pool = np.array([d for e in rows if int(e['match']) == key[0] and str(e['event_id']) != key[1] for d in deviations(e)])
    return pool, PLAN_SEED0 + order.get(key, 0), source


def plan(record, M=None, config=None, robust=None, records=None):
    """The plans for one pass. Returns dict(defenders=[{id, actual, centre, static, fixed_reach, robust, robust_reaction_only}],
    still={staying_put, static, fixed_reach, robust, robust_reaction_only}, after_reply={same keys}, receivers=[ids],
    recommended='robust', robust_plan={lam, draws, seed, pool_size, pool_from, start}).
    config changes the reachable radius rad, the number of defenders n_def and receivers n_att that move, max_def_dist or T.
    robust=dict(lam=0.5, pool=None, seed=None) changes the robust plan: lam the weight of real movement in its objective, pool the
    real deviations (n, 2) and seed the planning draws (by default those of the published results, robust_draws, with records= the
    attacking-third passes of the match when results/engine is not there). robust=False skips it and recommends the reaction-only plan.
    The robust plan's search starts from the best, on its own objective, of where the defenders stood, the reaction-only spots and the
    plan made for real movement (the static plan's search on the draws alone, from three starts), as acup.blend_plan and
    acup.expected_plan."""
    M = _model(M)
    cfg, sc, args, dfn, rec, dcx, dcy, rcx, rcy = _setup(record, M, _config(config))
    row = solve_pass(record, M, cfg)
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    dgx, dgy = disc_grid(cfg.def_step, cfg.rad)
    _, _, ox, oy = steps(cfg.rad)
    GX, GY, GN, LX, LY, RADS = level_arrays(_radii(cfg))   # (0.875, 1.75, 3.5) at the default radius
    pos = np.empty((len(dfn), 2)); st = np.zeros(2, dtype=np.int64)
    plan_mean(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, cfg.att_rounds, pos, st)
    de[dfn, :2] = act
    spots = dict(stay=act, S=np.array([d['S'] for d in row['defs']]), R=np.array([d['R'] for d in row['defs']]), Ua=pos.copy())
    tmp = np.empty((len(rec), 2)); s2 = np.zeros(2, dtype=np.int64)
    info = None
    if robust is not False:
        from .blend_plan import blend_obj, plan_blend
        from .expected_plan import plan_expected
        b = dict(dict(lam=LAM, pool=None, seed=None), **(robust or {}))
        if b['pool'] is None:
            pool, seed, src = robust_draws(record, M, config, records)
        else:
            pool, seed, src = np.asarray(b['pool'], dtype=float).reshape(-1, 2), PLAN_SEED0, 'given'
        seed = int(b['seed']) if b['seed'] is not None else seed
        P = draw_positions(pool, sc.sgn, rcx, rcy, seed)
        best = None   # the plan made for real movement, from three starts (acup.expected_plan)
        for start in ('stay', 'S', 'Ua'):
            de[dfn, :2] = spots[start]
            pe = np.empty((len(dfn), 2)); s3 = np.zeros(2, dtype=np.int64)
            v = plan_expected(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, P, pe, s3)
            de[dfn, :2] = act
            if best is None or v < best[0] - 1e-12:
                best = (v, pe.copy())

        def bobj(p):
            de[dfn, :2] = p
            v = float(blend_obj(att, de, *args, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, float(b['lam']), cfg.att_rounds, CAP, tmp, s2))
            de[dfn, :2] = act
            return v
        starts = dict(stay=act, Ua=spots['Ua'], E=best[1])
        sobj = {k: bobj(v) for k, v in starts.items()}
        s0 = min(sobj, key=lambda k: sobj[k])
        de[dfn, :2] = starts[s0]
        bpos = np.empty((len(dfn), 2)); s3 = np.zeros(2, dtype=np.int64)
        plan_blend(att, de, *args, dfn, dcx, dcy, dgx, dgy, cfg.rounds, ox, oy, cfg.rad, CAP, rec, rcx, rcy, GX, GY, GN, LX, LY, RADS, P, float(b['lam']), cfg.att_rounds, bpos, s3)
        de[dfn, :2] = act
        spots['B'] = bpos.copy()
        info = dict(lam=float(b['lam']), draws=DRAWS, seed=seed, pool_size=int(len(pool)), pool_from=src, start={'stay': 'staying_put', 'Ua': 'robust_reaction_only', 'E': 'planned_for_real_movement'}[s0],
                    cap_hit=int(s3[1]))
    still, after = {}, {}
    for n, p in spots.items():
        de[dfn, :2] = p
        still[NAMES[n]] = float(danger(att, de, *args))
        after[NAMES[n]] = _judge(sc, args, rec, rcx, rcy, cfg.rad, cfg, tmp, s2)
        de[dfn, :2] = act
    defs = [dict(id=int(sc.def_ids[k]), actual=[float(act[q, 0]), float(act[q, 1])], centre=[float(dcx[q]), float(dcy[q])],
                 **{NAMES[n]: [float(spots[n][q, 0]), float(spots[n][q, 1])] for n in spots if n != 'stay'}) for q, k in enumerate(dfn)]
    return dict(match=record['match'], event_id=record['event_id'], defenders=defs, receivers=[int(sc.att_ids[k]) for k in rec],
                still=still, after_reply=after, recommended='robust' if info else 'robust_reaction_only', robust_plan=info, reach_radius=cfg.rad)


def scene_view(sc):
    """What a danger function of the user's receives: the players and the ball at that moment, in the pitch frame of the record."""
    gk = [int(i) for i, g in zip(sc.def_ids, sc.def_gk) if g]
    return dict(attackers={int(i): (float(a[0]), float(a[1])) for i, a in zip(sc.att_ids, sc.att)},
                defenders={int(i): (float(d[0]), float(d[1])) for i, d in zip(sc.def_ids, sc.def_)},
                attacker_velocity={int(i): (float(a[2]), float(a[3])) for i, a in zip(sc.att_ids, sc.att)},
                defender_velocity={int(i): (float(d[2]), float(d[3])) for i, d in zip(sc.def_ids, sc.def_)},
                goalkeeper=gk[0] if gk else None, ball=(float(sc.bx), float(sc.by)),
                passer=int(sc.att_ids[sc.passer]) if sc.passer >= 0 else None, attack_sign=float(sc.sgn))


def _judge_custom(fn, sc, rec, rcx, rcy, rad, cfg):
    """The reply with a danger function of the user's: the grid reply of acup.reply.best_response written in plain Python (the same
    receivers in the same order, each holding his spot or moving to a point of the grid of step rad / 7 within rad of his run, the same
    rounds, a strict improvement to move), without the refinement and the finer search the package's own judge adds."""
    v = float(fn(scene_view(sc)))
    if rad == 0:
        return v
    agx, agy, _, _ = steps(rad)
    att = sc.att
    saved = att[rec, :2].copy()
    for _ in range(cfg.att_rounds):
        for q, k in enumerate(rec):
            px, py = att[k, 0], att[k, 1]
            for gx, gy in zip(agx, agy):
                att[k, 0], att[k, 1] = rcx[q] + gx, rcy[q] + gy
                w = float(fn(scene_view(sc)))
                if w > v + REPLY_EPS:
                    v, px, py = w, att[k, 0], att[k, 1]
            att[k, 0], att[k, 1] = px, py
    att[rec, :2] = saved
    return v


def stress_test(record, spots, M=None, radii=None, config=None, real=None, danger=None):
    """Danger of a defensive set-up against attackers who stand still or reply within each radius, next to staying put.
    spots maps player ids (int or str) of defenders to [x, y] in the pitch frame of the record; other defenders stay.
    radii defaults to 0, rad / 4, rad / 2 and rad; config as in plan.
    danger (optional) replaces the package's danger by a function of the user's. It receives scene_view(scene), a dict with
    attackers and defenders ({id: (x, y)}), their velocities (attacker_velocity, defender_velocity, {id: (vx, vy)}, kept by a player
    who moves), goalkeeper (the defending goalkeeper's id), ball, passer and attack_sign, and returns a
    number the attack wants high. The same receivers then reply on the grid of acup.reply.best_response, in plain Python and without
    the package's refinement and finer search, so it is slower and its reply a little weaker; real is not available with it.
    real (optional) adds the other test, real movement: the mean danger over 20 draws in which each reacting receiver ends at the centre
    of his run plus a real receiver's deviation, for the set-up and for staying put, under the key real_movement. real=True takes the
    published test draws of a pass of the data (seed 1000 plus its place in params/draw_order.json, pool as robust_draws, with
    records= the passes of its match when results/engine is not there); real=dict(pool=array of (dx, dy), seed=..., records=...) sets
    them for a scene from elsewhere."""
    M = _model(M)
    cfg, sc, args, dfn, rec, dcx, dcy, rcx, rcy = _setup(record, M, _config(config))
    radii = tuple(radii) if radii is not None else (0.0,) + _radii(cfg)
    de = sc.def_
    act = de.copy()
    ids = {int(i): k for k, i in enumerate(sc.def_ids)}
    unknown = [p for p in spots if int(p) not in ids]
    if unknown:
        raise ValueError(f'not defenders of this pass: {unknown}')
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
    if danger is not None and real not in (None, False):
        raise ValueError('real is not available with a danger function of your own')
    judge = (lambda r: _judge(sc, args, rec, rcx, rcy, r, cfg, tmp, st)) if danger is None else (lambda r: _judge_custom(danger, sc, rec, rcx, rcy, r, cfg))
    base = [judge(r) for r in radii]
    for p, xy in spots.items():
        de[ids[int(p)], 0], de[ids[int(p)], 1] = float(xy[0]), float(xy[1])
    vals = [judge(r) for r in radii]
    de[:] = act
    out = dict(match=record['match'], event_id=record['event_id'], radii=list(radii), staying_put=base, set_up=vals,
               worse_than_staying_put=[bool(v > b + 1e-9) for v, b in zip(vals, base)], worst_gap=float(max(v - b for v, b in zip(vals, base))))
    if real is not None and real is not False:
        from .expected_plan import mean_draws
        from .real_moves import SEED0
        rq = {'pool': None, 'seed': None, 'records': None, **(real if isinstance(real, dict) else {})}
        if rq['pool'] is None:
            pool, pseed, src = robust_draws(record, M, config, rq['records'])
            seed = SEED0 + (pseed - PLAN_SEED0)   # the test draws of the same place
        else:
            pool, seed, src = np.asarray(rq['pool'], dtype=float).reshape(-1, 2), SEED0, 'given'
        seed = int(rq['seed']) if rq['seed'] is not None else seed
        P = draw_positions(pool, sc.sgn, rcx, rcy, seed)
        t0 = float(mean_draws(sc.att, de, *args, rec, P))
        for p, xy in spots.items():
            de[ids[int(p)], 0], de[ids[int(p)], 1] = float(xy[0]), float(xy[1])
        t1 = float(mean_draws(sc.att, de, *args, rec, P))
        de[:] = act
        out['real_movement'] = dict(staying_put=t0, set_up=t1, worse_than_staying_put=bool(t1 > t0 + 1e-9), draws=DRAWS, seed=seed, pool_from=src)
    return out


def explain(record, M=None, plans=None, config=None, records=None):
    """Why the static plan backfires on this pass, if it does. It explains the static plan only. plans is the output of plan (computed
    when not given, with records as in plan); the key defender moves from his static spot to his spot under the recommended plan (the
    robust plan, or the reaction-only plan when plan ran with robust=False)."""
    M = _model(M)
    p = plans or plan(record, M, config, records=records)
    rk = p.get('recommended', 'robust')
    cfg, sc, args, dfn, rec, dcx, dcy, rcx, rcy = _setup(record, M, _config(config))
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    S = np.array([d['static'] for d in p['defenders']]); R = np.array([d[rk] for d in p['defenders']])
    tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)

    def at(pos):
        de[dfn, :2] = pos
        v = _judge(sc, args, rec, rcx, rcy, cfg.rad, cfg, tmp, st)
        agx, agy, ox, oy = steps(cfg.rad)
        own = np.empty((len(rec), 2)); fine = np.empty((len(rec), 2))
        vo = reply(att, de, *args, rec, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, cfg.rad, CAP, own, st)
        fine_reply(att, de, args, rec, rcx, rcy, cfg.rad, cfg.att_rounds, JUDGE_DIV, fine, st)
        where = own if vo >= v - 1e-15 else fine                     # the reply that gives the judged value
        a0 = att.copy(); att[rec, :2] = where
        c = {x['id']: x['c'] for x in _explain_D(sc, M)['rows']}
        att[:] = a0; de[dfn, :2] = act
        return v, c
    v0, c0 = at(act); vS, cS = at(S)
    out = dict(match=record['match'], event_id=record['event_id'], staying_put=v0, static=vS, fixed_reach=p['after_reply']['fixed_reach'],
               robust=p['after_reply'][rk], compared_with=rk, static_backfires=bool(vS > v0 + 1e-9), backfire_points=(vS - v0) * 100)
    rise = {i: cS.get(i, 0.0) - c0.get(i, 0.0) for i in set(c0) | set(cS)}
    k = max(rise, key=rise.get)
    out['beneficiary'] = dict(id=int(k), contribution_staying_put=c0.get(k, 0.0), contribution_static=cS.get(k, 0.0))
    swaps = []
    for q, d in enumerate(p['defenders']):
        if np.hypot(*(S[q] - R[q])) <= 1e-9:
            continue
        pos = S.copy(); pos[q] = R[q]
        de[dfn, :2] = pos
        v = _judge(sc, args, rec, rcx, rcy, cfg.rad, cfg, tmp, st)
        de[dfn, :2] = act
        swaps.append(dict(id=d['id'], moved_m=float(np.hypot(*(S[q] - R[q]))), after_swap=v, below_staying_put=bool(v <= v0 + 1e-9)))
    swaps.sort(key=lambda s: s['after_swap'])
    out['key_defender'] = swaps[0] if swaps else None
    out['single_swaps'] = swaps
    return out


def record_from_arrays(attackers, defenders, ball, passer, attack_direction=1.0, attackers_prev=None, defenders_prev=None,
                       defending_keeper=None, attacking_keeper=None, attacker_ids=None, defender_ids=None, detected=None,
                       match=0, event_id='custom'):
    """A pass record from plain arrays, for a moment that is not in results/passes.jsonl (another data provider, a drawn scene).
    attackers, defenders   arrays (n, 4) of x, y, vx, vy at the moment of the pass, in metres and metres per second, in a pitch frame
                           with the origin at the centre spot and x along the length (SkillCorner's frame)
    ball                   (x, y) of the ball
    passer                 index of the passer in attackers
    attack_direction       +1 when the attack goes towards +x, -1 towards -x
    *_prev                 the same arrays one second earlier, which set the centre of each player's reachable disc (where his run
                           was taking him); when not given, each player is taken to have run at constant velocity, so the centre
                           is where he stands; a row of NaN marks a player with no earlier state, who then does not move
    *_keeper               index of the goalkeeper in each array (the defending keeper is never moved and counts for offside)
    *_ids, detected        player ids (default 1.. for attackers, 1001.. for defenders) and whether each player was seen by the
                           camera (default all; with config movers_detected the unseen ones stay put)
    Returns a dict in the format of results/passes.jsonl, for plan, stress_test and explain."""
    A = np.asarray(attackers, dtype=float); D = np.asarray(defenders, dtype=float)
    if A.ndim != 2 or A.shape[1] != 4 or D.ndim != 2 or D.shape[1] != 4:
        raise ValueError('attackers and defenders must be arrays of shape (n, 4): x, y, vx, vy')
    if not 0 <= int(passer) < len(A):
        raise ValueError('passer must be an index into attackers')
    if attack_direction not in (1, -1, 1.0, -1.0):
        raise ValueError('attack_direction must be +1 or -1')
    aid = list(attacker_ids) if attacker_ids is not None else list(range(1, len(A) + 1))
    did = list(defender_ids) if defender_ids is not None else list(range(1001, 1001 + len(D)))
    if len(set(aid + did)) != len(aid) + len(did):
        raise ValueError('player ids must be unique')
    det = list(detected) if detected is not None else [True] * (len(A) + len(D))

    def prev(X, P):
        if P is None:   # constant velocity over the last second
            return np.column_stack([X[:, 0] - X[:, 2], X[:, 1] - X[:, 3], X[:, 2], X[:, 3]])
        P = np.asarray(P, dtype=float)
        if P.shape != X.shape:
            raise ValueError('the arrays one second earlier must have the same shape as the arrays at the pass')
        return P
    players = [[int(aid[i]), *map(float, A[i]), 1, int(attacking_keeper == i), int(bool(det[i]))] for i in range(len(A))]
    players += [[int(did[i]), *map(float, D[i]), 0, int(defending_keeper == i), int(bool(det[len(A) + i]))] for i in range(len(D))]
    PA, PD = prev(A, attackers_prev), prev(D, defenders_prev)
    players_prev = [[int(aid[i]), *map(float, PA[i])] for i in range(len(A)) if not np.isnan(PA[i]).any()]
    players_prev += [[int(did[i]), *map(float, PD[i])] for i in range(len(D)) if not np.isnan(PD[i]).any()]
    return dict(match=int(match), event_id=str(event_id), frame=0, period=1, sgn=float(attack_direction), ball=[float(ball[0]), float(ball[1])],
                passer=int(aid[int(passer)]), target=None, y=0, lead_to_shot=False, players=players, players_prev=players_prev)


def _record(passes, match, event):
    """The pass and the attacking-third passes of its match (the robust plan's pool when results/engine is not there)."""
    same = [r for r in final_third(load_passes(passes)) if r['match'] == match]
    for r in same:
        if r['event_id'] == event:
            return r, same
    raise SystemExit(f'pass {match} {event} is not an attacking-third pass of {passes}')


def main(argv=None):
    ap = argparse.ArgumentParser(description='plan a pass, stress-test a defensive set-up, explain a backfire')
    ap.add_argument('what', choices=('plan', 'stress_test', 'explain'))
    ap.add_argument('--match', type=int, required=True); ap.add_argument('--event', required=True)
    ap.add_argument('--passes', default=None, help='the passes file (default results/passes.jsonl of the repository, else results/quickstart/passes.jsonl)')
    ap.add_argument('--spots', default=None, help='stress_test: json file {player id: [x, y]}')
    ap.add_argument('--reaction-only', action='store_true', help='plan, explain: skip the robust plan (real movement and replies) and keep the reaction-only plan')
    ap.add_argument('--real', action='store_true', help='stress_test: also the test of real movement, with the published test draws of the pass')
    a = ap.parse_args(argv)
    if a.passes is None:
        a.passes = next((str(f) for f in (ROOT / 'results' / 'passes.jsonl', ROOT / 'results' / 'quickstart' / 'passes.jsonl', Path('results') / 'passes.jsonl') if f.exists()), 'results/passes.jsonl')
    r, same = _record(a.passes, a.match, a.event)
    robust = False if a.reaction_only else None
    if a.what == 'plan':
        out = plan(r, robust=robust, records=same)
    elif a.what == 'stress_test':
        if not a.spots:
            raise SystemExit('stress_test needs --spots')
        out = stress_test(r, json.loads(Path(a.spots).read_text()), real=dict(records=same) if a.real else None)
    else:
        out = explain(r, plans=plan(r, robust=robust, records=same))
    json.dump(out, sys.stdout, indent=1)
    print()


if __name__ == '__main__':
    main()
