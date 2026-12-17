"""
danger_models.py, do the main findings hold when one block of the danger model is swapped, and do the plans travel between models
============================
The danger D of a pass (acup.danger) is built from three blocks, pass success (possession probability with a
distance correction), threat at the reception point (threat surface) and the pass choice model (conditional logit).
The settings of acup.robust change the reachable disc, the grid, the numbers of players and rounds and the
leave-one-match-out parameters, but not these blocks. Here one block is changed at a time.
  base           the package parameters (plumbing check, its engine run must equal results/engine line by line)
  success_shaw   possession parameters fixed at tti_sigma 0.45, lambda 4.3, ball speed 15 (grid set 28 of acup.fit),
                 distance correction refitted at that grid set
  success_raw    possession probability without the distance correction (dist_coef [1, 0, 0], intercept 0)
                 (also without the lane term; success_shaw fits the lane term jointly at its grid set)
  success_nolane the success model before the lane term (acup.fit.calibrate on the full control grid, no lane distance), the
                 comparison for the lane term: plans made without it judged with it, and the reverse
  success_lane_trim / success_lane_mid  the lane written the other way, joint refit with the control grid re-chosen.
                 When the package lane leaves 2 m out at each end (lane_mid_coef), success_lane_trim is the lane trimmed at the
                 receiver end only, success_shaw fits the both-ends lane and success_raw drops it; otherwise success_lane_mid is the both-ends lane
  choice_flat    choice model coefficients times 0.5, not refitted
  choice_sharp   choice model coefficients times 2, not refitted
  threat_coarse  threat surface on a 10 m grid (x edges -52.5 to 47.5 by 10 and 52.5, |y| edges 0, 10, 20, 30, 34)
  threat_smooth  threat surface with shrinkage k 80 instead of 20
  threat_goal    threat surface outcome lead_to_goal instead of lead_to_shot
  threat_interp  the default surface interpolated bilinearly from the 5 m cell centres to a 1 m grid (values beyond the
                 outermost centres are held at those centres)
Whenever pass success or the threat surface changes, the choice model is refitted on all 20 matches with
acup.fit.option_features and fit_choice, so the receivers the model expects stay consistent with the new blocks. The
same refit with the package blocks must give the coefficients in params/choice_model.json (checked).
On a run over some of the matches (MATCHES=... in scripts/reproduce.sh) the threat surfaces and the refits use the matches of
the passes file, and that check is left out, since the package was fitted on all 20.
Three comparisons per model.
  within               the engine is rerun under the model (default settings) and judged under the same model
  cross_default_plans  S and R of the default run (results/engine) are placed in the model, the receivers are picked
                       by the model at the actual positions, and D0, BR0, D_S, BR_S, D_R, BR_R are recomputed with the
                       same centres, grids and rounds as acup.engine.solve_pass
  cross_variant_plans  S and R of the model's own run are judged under the default model
  cross_reply_setting  default danger model and default S and R, but the attackers respond with another setting (REPLY), a 1 m grid,
                       the 2 m grid moved by 1 m in x and y, or the reachable disc of T 0.5 s, a 7 or of T 1 s, a 5 (radius 0.875 m
                       or 2.5 m, grid step radius / 1.75, centre from the state T seconds before as in acup.robust)
  cross_reply_setting_own_plans  the other way round for the two reach settings, S and R of the acup.robust runs T0.5_a7 and T1_a5
                       judged with the default reply
  reach_mismatch       a wrong guess of the attackers' reach, with the defenders' disc left at the default. plans_assumed, the engine plans
                       against attackers assumed to reach 0.875, 1.75, 2.5, 3.5 or 5.25 m (Config.att_rad, grid step radius / 1.75,
                       centre at the same moment) and S and R are judged against the true 3.5 m reply; true_radius, the default S
                       and R are judged against attackers that really reach those radii; plans_within, each plan judged against the
                       reply it assumed. The static plan does not depend on the attackers' reach, so only R changes on the plan side
For each, the reduction in danger after the attackers respond of the static plan (BR0 - BR_S) and of the robust plan
(BR0 - BR_R) in percentage points, their ratio (when the static reduction is positive), the share of passes where the
static plan backfires (BR_S > BR0 + 1e-9), where the robust plan backfires, and where R beats S after the response,
with 95% intervals from 2000 resamples by match (seed 0). Placing the default S and R in the default model must
reproduce the stored six values exactly (checked). Also recorded, the passes whose four receivers differ from the
default, how many of the nine models call each pass a backfire, the agreement of the backfire sets with the default
(Jaccard and both overlap shares, with the level expected if the sets were independent), the six values of two
example passes, and the pooled AUC of D0 for a shot next to two baselines (D0 of the default model, and the ball's
distance to goal alone).

Input  <results>/passes.jsonl and prev_states.jsonl (acup.data), <results>/engine/engine_passes.jsonl (acup.engine),
       <results>/robust/T0.5_a7 and T1_a5 (acup.robust, optional), src/acup/params/,
       <results>/fit/scores_target.f32 when present (otherwise the one grid row needed is recomputed),
       dynamic events in the data directory (ACUP_DATA, default data/)
Output  <results>/robust/danger_model/<name>/ (engine_passes.jsonl, run_info.json, summary.json),
        <results>/robust/danger_model/params/<name>/<match>/, reach_mismatch/plan_<radius>/ (engine runs), cross_passes.jsonl,
        reply_passes.jsonl and reach_mismatch/mismatch_passes.jsonl (per pass values of the cross comparisons) and
        danger_model.json (everything above) in <results>/robust/danger_model/

Usage
  PYTHONPATH=src python -u -m acup.danger_models --results results --workers 8
  (about 34 min, timed on an Apple M4 with 8 processes, fourteen engine runs and the cross comparisons; runs that already
  have summary.json are reused unless --redo; --step 50 runs every 50th pass as a quick check)
"""
import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .danger import danger, load_model, make_model, top_receivers
from .data import final_third, load_passes, match_ids
from .engine import Config, run
from .reach import centres, disc_grid
from .reply import best_response
from .robust import _reach
from .scene import scene_from_record
from .shotcheck import auc
from .summarize import summarize

PARAMS = Path(__file__).resolve().parent / 'params'
LABEL = {
    'base': 'Default (package parameters)',
    'success_shaw': 'Success, possession parameters 0.45, 4.3, 15',
    'success_raw': 'Success without distance correction',
    'success_nolane': 'Success without the lane term',
    'choice_flat': 'Choice coefficients times 0.5 (not refitted)',
    'choice_sharp': 'Choice coefficients times 2 (not refitted)',
    'threat_coarse': 'Threat surface on a 10 m grid',
    'threat_smooth': 'Threat surface shrinkage k 80',
    'threat_goal': 'Threat surface outcome goal',
    'threat_interp': 'Threat surface interpolated to 1 m',
}
# the lane written the other way. When the package model leaves 2 m out at each end of the lane (lane_mid_coef), the
# lane trimmed at the receiver end only is the variant; otherwise the both-ends lane is
_MID = bool(json.loads((PARAMS / 'calibration_metrics.json').read_text())['final_params']['target'].get('lane_mid_coef'))
LANE_OTHER = 'success_lane_trim' if _MID else 'success_lane_mid'
LABEL[LANE_OTHER] = ('Success with the lane trimmed at the receiver end only' if _MID
                     else 'Success with the lane trimmed 2 m at each end')
NAMES = list(LABEL)
REFIT = ('base', 'success_shaw', 'success_raw', 'threat_coarse', 'threat_smooth', 'threat_goal', 'threat_interp')
REFIT = REFIT + ('success_nolane',)   # the success model before the lane term, its choice model refitted too
REFIT = REFIT + (LANE_OTHER,)
if _MID:   # Python only: the both-ends lane plus the distance from the nearest defender to the ball, to see whether the main figures lean on pressing the passer
    LABEL['success_lane_mid_press'] = 'Success with the both-ends lane and a pressing term (nearest defender to the ball, capped at 4 m)'
    NAMES.append('success_lane_mid_press'); REFIT = REFIT + ('success_lane_mid_press',)
SHAW = dict(tti_sigma=0.45, lambda_att=4.3, average_ball_speed=15)
EXAMPLES = ('1874553 8_152', '1927964 8_953')
SIX = ('D0', 'BR0', 'D_S', 'BR_S', 'D_R', 'BR_R')
TOL = 1e-9                   # the same rule as backfire_share in acup.summarize
CFG = Config()


def _read(f):
    return json.loads((PARAMS / f).read_text())


def _key(q):
    return f"{q['match']} {q['event_id']}"


# ---------- the nine models ----------
def interp_surface(ts, step=1.0):
    """Bilinear interpolation of a threat surface from its cell centres to a finer grid, held constant beyond the outermost centres."""
    xe, ye, V = np.array(ts['x_edges']), np.array(ts['y_edges_abs']), np.array(ts['V'])
    xc, yc = (xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2
    XE = np.append(np.arange(-52.5, 52.5 - 1e-9, step), 52.5)
    YE = np.append(np.arange(0, 34 - 1e-9, step), 34.0)
    xf = np.clip((XE[:-1] + XE[1:]) / 2, xc[0], xc[-1]); yf = np.clip((YE[:-1] + YE[1:]) / 2, yc[0], yc[-1])
    i = np.clip(np.searchsorted(xc, xf, side='right') - 1, 0, len(xc) - 2); tx = (xf - xc[i]) / (xc[i + 1] - xc[i])
    j = np.clip(np.searchsorted(yc, yf, side='right') - 1, 0, len(yc) - 2); ty = (yf - yc[j]) / (yc[j + 1] - yc[j])
    I, J = np.meshgrid(i, j, indexing='ij'); TX, TY = np.meshgrid(tx, ty, indexing='ij')
    Vf = (1 - TX) * (1 - TY) * V[I, J] + TX * (1 - TY) * V[I + 1, J] + (1 - TX) * TY * V[I, J + 1] + TX * TY * V[I + 1, J + 1]
    return dict(cell=step, x_edges=XE.tolist(), y_edges_abs=YE.tolist(), V=np.round(Vf, 5).tolist(),
                note=f'bilinear interpolation of the package surface to a {step:g} m grid')


def _score_row(R, recs, g):
    """Possession probability at the target of every pass for grid set g, from the stored grid of acup.fit or recomputed."""
    from . import fit
    sp = R / 'fit' / 'scores_target.f32'
    if sp.exists():
        return np.fromfile(sp, dtype=np.float32).reshape(len(fit.GRID), len(recs))[g]
    fit._init_scores(R / 'passes.jsonl')
    return fit._score_row(g)[1]


def build_models(R, log=print):
    """Calibration (final_params.target), threat surface and choice coefficients of each model, plus the refit details."""
    from . import fit
    recs = load_passes(R / 'passes.jsonl')
    have = {r['match'] for r in recs}
    ids = [m for m in sorted(match_ids()) if m in have]   # the matches of the passes file (all 20, or those of MATCHES in reproduce.sh)
    cal0 = _read('calibration_metrics.json')['final_params']['target']
    ts0, coef0 = _read('threat_surface.json'), _read('choice_model.json')['coef']
    g = fit.GRID.index(SHAW)
    S = np.zeros((len(fit.GRID), len(recs)))
    S[g] = _score_row(R, recs, g)
    y = np.array([r['y'] for r in recs], dtype=float); dist = np.array([r['dist'] for r in recs], dtype=float)
    cal_shaw, _ = fit.calibrate(S, y, dist, np.arange(len(recs)), g=g)
    # since the lane term: Shaw's control parameters with the lane term fitted jointly, so this variant changes only the control parameters;
    # success_raw drops the lane term too (raw pitch control); success_nolane is the plain calibration on the full control grid
    lane = fit.lane_features(recs)
    if cal0.get('lane_coef'):
        cal_shaw, _ = fit.calibrate_lane(S, y, dist, lane, np.arange(len(recs)), g=g)
    S_all = np.fromfile(R / 'fit' / 'scores_target.f32', dtype=np.float32).reshape(len(fit.GRID), len(recs)).astype(float)
    cal_nolane, _ = fit.calibrate(S_all, y, dist, np.arange(len(recs)))
    blocks = dict(base=(cal0, ts0), success_shaw=(cal_shaw, ts0), success_raw=(dict(cal0, dist_coef=[1.0, 0.0, 0.0], dist_intercept=0.0), ts0),
                  choice_flat=(cal0, ts0), choice_sharp=(cal0, ts0),
                  threat_coarse=(cal0, fit.threat_surface(ids, cell=10.0)), threat_smooth=(cal0, fit.threat_surface(ids, k=80.0)),
                  threat_goal=(cal0, fit.threat_surface(ids, outcome='lead_to_goal')), threat_interp=(cal0, interp_surface(ts0)))
    blocks['success_raw'] = (dict(blocks['success_raw'][0], lane_coef=0.0), ts0)
    blocks['success_nolane'] = (cal_nolane, ts0)
    lane_mid = fit.lane_mid_features(recs)
    if _MID:   # Shaw's control parameters take the same both-ends lane, raw pitch control drops it, the receiver-end-only lane is refitted jointly as the variant
        cal_shaw = fit.as_mid(fit.calibrate_lane(S, y, dist, lane_mid, np.arange(len(recs)), g=g)[0])
        blocks['success_shaw'] = (cal_shaw, ts0)
        blocks['success_raw'] = (dict(blocks['success_raw'][0], lane_mid_coef=0.0), ts0)
        blocks[LANE_OTHER] = (fit.calibrate_lane(S_all, y, dist, lane, np.arange(len(recs)))[0], ts0)
        press = fit.press_features(recs)
        blocks['success_lane_mid_press'] = (fit.calibrate_lane_press(S_all, y, dist, lane_mid, press, np.arange(len(recs)))[0], ts0)
        log(f"   success_lane_mid_press {blocks['success_lane_mid_press'][0]}")
        if not (Path(R) / 'robust' / 'danger_model' / 'press_lomo.json').exists():
            (Path(R) / 'robust' / 'danger_model').mkdir(parents=True, exist_ok=True)
            (Path(R) / 'robust' / 'danger_model' / 'press_lomo.json').write_text(json.dumps(fit.lomo_press(recs, S_all, ids, lane_mid, press), indent=1))
    else:
        blocks[LANE_OTHER] = (fit.as_mid(fit.calibrate_lane(S_all, y, dist, lane_mid, np.arange(len(recs)))[0]), ts0)
    models, refit = {}, {}
    for n in NAMES:
        cal, ts = blocks[n]
        if n in REFIT:
            t0 = time.time()
            rows, n_skip = fit.option_features(recs, make_model(cal, ts))
            coef = fit.fit_choice(rows)['coef']
            refit[n] = dict(coef=coef, n_passes=len(rows), target_offside_skipped=n_skip, seconds=round(time.time() - t0, 1))
            log(f'   refit choice model for {n}, coef {[round(c, 4) for c in coef]}, {time.time() - t0:.0f} s')
        else:
            coef = [(0.5 if n == 'choice_flat' else 2.0) * c for c in coef0]
        models[n] = (cal, ts, coef)
    refit['base_matches_package'] = refit['base']['coef'] == coef0
    refit['base_max_abs_diff'] = float(max(abs(a - b) for a, b in zip(refit['base']['coef'], coef0)))
    if not refit['base_matches_package'] and len(ids) == len(match_ids()):   # a run over some of the matches cannot give the package fit
        raise SystemExit(f"refitting the choice model with the package blocks does not give params/choice_model.json ({refit['base_max_abs_diff']})")
    models['base'] = (cal0, ts0, coef0)
    return models, refit, cal_shaw


def write_params(out, name, model, ids):
    cal, ts, coef = model
    pr = out / 'params' / name
    for m in ids:
        d = pr / str(m); d.mkdir(parents=True, exist_ok=True)
        (d / 'calibration_metrics.json').write_text(json.dumps(dict(final_params=dict(target=cal))))
        (d / 'threat_surface.json').write_text(json.dumps(ts))
        (d / 'choice_model.json').write_text(json.dumps(dict(coef=coef)))
    return pr


# ---------- judging fixed plans under a model ----------
_MODELS = None


def _init_eval(out):
    global _MODELS
    ids = sorted(match_ids())
    _MODELS = {n: load_model(out / 'params' / n / str(ids[0])) for n in NAMES}


def att_grid(step, rad, shift=0.0):
    """Grid offsets of the attackers' reply. With shift 0 this is reach.disc_grid; otherwise the lattice is moved by shift in x and y
    (points kept inside the disc, sorted by dx and then by dy like disc_grid)."""
    if not shift:
        return disc_grid(step, rad)
    n = int(math.floor(rad / step + 1e-9)) + 1
    pts = sorted((i * step + shift, j * step + shift) for i in range(-n, n + 1) for j in range(-n, n + 1)
                 if (i * step + shift) ** 2 + (j * step + shift) ** 2 <= rad * rad + 1e-9)
    return np.array([p[0] for p in pts], dtype=np.float64), np.array([p[1] for p in pts], dtype=np.float64)


def _reply(T=1.0, a=7, step=None, shift=0.0):
    rs = _reach(T, a)
    return dict(T=rs['T'], rad=rs['rad'], step=rs['att_step'] if step is None else step, lag=rs['prev_lag'], shift=shift)


# attackers' reply used when judging fixed plans; default is the engine setting (T 1 s, a 7, radius 3.5 m, 2 m grid, centre 1 s before)
REPLY = {'default': _reply(), 'att_grid_1m': _reply(step=1.0), 'att_grid_2m_shift1m': _reply(shift=1.0),
         'reach_T05_a7': _reply(0.5, 7), 'reach_T1_a5': _reply(1.0, 5)}
REPLY_OWN_PLANS = {'reach_T05_a7': 'T0.5_a7', 'reach_T1_a5': 'T1_a5'}     # robustness runs (acup.robust) whose own S and R are judged under the default reply
REPLY_LABEL = {'default': 'Default reply (T 1 s, a 7, radius 3.5 m, 2 m grid)', 'att_grid_1m': '1 m grid',
               'att_grid_2m_shift1m': '2 m grid moved by 1 m in x and y', 'reach_T05_a7': 'T 0.5 s, a 7 (radius 0.875 m, 0.5 m grid)',
               'reach_T1_a5': 'T 1 s, a 5 (radius 2.5 m, 1.43 m grid)'}


# wrong guess of the attackers' reach. Defenders keep the default disc (T 1 s, a 7, 3.5 m, 2 m grid, centre 1 s before); only the
# attackers' radius changes, grid step radius / 1.75 (9 points as in the default), centre at the same moment
MISMATCH = {'r0875': 0.875, 'r175': 1.75, 'r25': 2.5, 'r35': 3.5, 'r525': 5.25}


def true_reply(rad):
    return dict(T=1.0, rad=rad, step=rad / 1.75, lag=10, shift=0.0)


def judge(r, M, plan, rs=None):
    """The six values of one pass under model M with the defenders of plan (an engine row) at S and at R. The receivers are
    picked by M at the actual positions, with the same filter, order, centres, grids and rounds as acup.engine.solve_pass.
    rs changes the attackers' reply (REPLY); the default is the engine setting. A centre lag other than 10 frames needs r['prev_states']."""
    rs = rs or REPLY['default']
    sc = scene_from_record(r)
    if rs['lag'] != 10:
        sc.prev = {p[0]: (p[1], p[2], p[3], p[4]) for p in r['prev_states'][str(rs['lag'])]}
    att, de = sc.att, sc.def_
    args = (sc.def_gk, sc.bx, sc.by, sc.passer, sc.sgn, M.prm, M.cf, M.xe, M.ye, M.V)
    top = set(int(k) for k in top_receivers(att, de, *args, CFG.n_att))
    rec = np.array([k for k in range(att.shape[0]) if k in top and int(sc.att_ids[k]) in sc.prev], dtype=np.int64)
    if not len(rec):
        return None
    rcx, rcy = centres(sc.att_ids[rec], att[rec], sc.prev, rs['T'])
    agx, agy = att_grid(rs['step'], rs['rad'], rs['shift'])
    att_args = (rec, rcx, rcy, agx, agy, CFG.att_rounds)
    tmp = np.empty((len(rec), 2))
    out = dict(recs=sorted(int(sc.att_ids[k]) for k in rec), D0=danger(att, de, *args), BR0=best_response(att, de, *args, *att_args, tmp))
    did = {int(i): k for k, i in enumerate(sc.def_ids)}
    act = de[:, :2].copy()
    for p in ('S', 'R'):
        for d in plan['defs']:
            de[did[d['id']], :2] = d[p]
        out[f'D_{p}'] = danger(att, de, *args)
        out[f'BR_{p}'] = best_response(att, de, *args, *att_args, tmp)
        de[:, :2] = act
    return out


def _eval_chunk(chunk):
    res = []
    for r, base_row, var_rows in chunk:
        a = {n: judge(r, _MODELS[n], base_row) for n in NAMES}
        b = {n: judge(r, _MODELS['base'], row) for n, row in var_rows.items()}
        res.append(dict(match=r['match'], event_id=r['event_id'], default_plans=a, variant_plans=b))
    return res


def _reply_chunk(chunk):
    res = []
    for r, base_row, own_rows in chunk:
        a = {n: judge(r, _MODELS['base'], base_row, rs) for n, rs in REPLY.items()}
        b = {n: judge(r, _MODELS['base'], row) for n, row in own_rows.items()}
        res.append(dict(match=r['match'], event_id=r['event_id'], default_plans=a, own_plans=b))
    return res


def cross_reply(R, out, base_rows, workers):
    """Default danger model, the default S and R judged with other attacker replies (REPLY), and the S and R of two robustness runs judged with the default reply."""
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    ps = {(q['match'], q['event_id']): q for q in load_passes(R / 'prev_states.jsonl')}
    own = {}
    for n, v in REPLY_OWN_PLANS.items():
        p = R / 'robust' / v / 'engine_passes.jsonl'
        if p.exists():
            own[n] = {(q['match'], q['event_id']): q for q in map(json.loads, open(p))}
    jobs, chunk = [], []
    for q in base_rows:
        k = (q['match'], q['event_id'])
        r = dict(passes[k], prev_states=ps[k])
        chunk.append((r, q, {n: v[k] for n, v in own.items() if k in v}))
        if len(chunk) == 8:
            jobs.append(chunk); chunk = []
    if chunk:
        jobs.append(chunk)
    _init_eval(out)
    _reply_chunk(jobs[0][:1])
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval, initargs=(out,)) as ex:
        for k, part in enumerate(ex.map(_reply_chunk, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                el = time.time() - t0
                print(f'  reply settings {len(res)}/{len(base_rows)}  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    with open(out / 'reply_passes.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    return res, sorted(own)


def _mismatch_chunk(chunk):
    res = []
    for r, base_row, plan_rows in chunk:
        a = {n: judge(r, _MODELS['base'], row) for n, row in plan_rows.items()}
        b = {n: judge(r, _MODELS['base'], base_row, true_reply(rad)) for n, rad in MISMATCH.items()}
        res.append(dict(match=r['match'], event_id=r['event_id'], plans_assumed=a, true_radius=b))
    return res


def reach_mismatch(R, out, base_rows, workers, step, redo):
    """Plans made against an assumed attacker radius (engine runs with att_rad) judged against the true 3.5 m reply, and the
    default plans judged against true attacker radii. Default danger model throughout."""
    plans = {}
    t0 = time.time()
    for k, (n, rad) in enumerate(MISMATCH.items(), 1):
        d = out / 'reach_mismatch' / f'plan_{n}'
        if redo or not (d / 'summary.json').exists():
            print(f'== engine, attackers assumed to reach {rad} m [{k}/{len(MISMATCH)}]  {time.strftime("%H:%M:%S")}, elapsed {(time.time() - t0) / 60:.1f} min', flush=True)
            p = run(R / 'passes.jsonl', d, workers, step=step, cfg=Config(att_rad=rad, att_step=rad / 1.75))
            rr = [json.loads(line) for line in open(p)]
            (d / 'summary.json').write_text(json.dumps(summarize(rr), indent=1, ensure_ascii=False))
        plans[n] = {(q['match'], q['event_id']): q for q in map(json.loads, open(d / 'engine_passes.jsonl'))}
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    jobs, chunk = [], []
    for q in base_rows:
        k = (q['match'], q['event_id'])
        chunk.append((passes[k], q, {n: v[k] for n, v in plans.items() if k in v}))
        if len(chunk) == 8:
            jobs.append(chunk); chunk = []
    if chunk:
        jobs.append(chunk)
    _init_eval(out)
    _mismatch_chunk(jobs[0][:1])
    res, t1 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval, initargs=(out,)) as ex:
        for k, part in enumerate(ex.map(_mismatch_chunk, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                el = time.time() - t1
                print(f'  reach mismatch {len(res)}/{len(base_rows)}  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    with open(out / 'reach_mismatch' / 'mismatch_passes.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    return plans, res


def cross(R, out, rows, workers, step):
    passes = {(q['match'], q['event_id']): q for q in final_third(load_passes(R / 'passes.jsonl'))}
    var = {n: {(q['match'], q['event_id']): q for q in rows[n]} for n in NAMES if n != 'base'}
    jobs, chunk = [], []
    for q in rows['base']:
        k = (q['match'], q['event_id'])
        chunk.append((passes[k], q, {n: v[k] for n, v in var.items() if k in v}))
        if len(chunk) == 8:
            jobs.append(chunk); chunk = []
    if chunk:
        jobs.append(chunk)
    _init_eval(out)
    _eval_chunk(jobs[0][:1])                          # compile in the main process first
    res, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_eval, initargs=(out,)) as ex:
        for k, part in enumerate(ex.map(_eval_chunk, jobs), 1):
            res += part
            if k % max(1, len(jobs) // 10) == 0 or k == len(jobs):
                el = time.time() - t0
                print(f'  cross {len(res)}/{len(rows["base"])}  {el:.0f} s, about {el / k * (len(jobs) - k):.0f} s left', flush=True)
    with open(out / 'cross_passes.jsonl', 'w') as f:
        for q in res:
            f.write(json.dumps(q) + '\n')
    return res


# ---------- statistics ----------
def gains(P, n_boot=2000, seed=0):
    """P is a list of (match, BR0, BR_S, BR_R). Means in percentage points, shares, and 95% intervals from resampling matches."""
    a = np.array([p[1:] for p in P], dtype=float); m = np.array([p[0] for p in P])
    gS, gR = a[:, 0] - a[:, 1], a[:, 0] - a[:, 2]
    flags = np.c_[a[:, 1] > a[:, 0] + TOL, a[:, 2] > a[:, 0] + TOL, a[:, 2] < a[:, 1] - TOL].astype(float)
    ms = sorted(set(m.tolist()))
    agg = np.array([np.r_[(m == x).sum(), gS[m == x].sum(), gR[m == x].sum(), flags[m == x].sum(0)] for x in ms])

    def stat(s):
        n, sS, sR, bf, rbf, rb = s
        return [100 * sS / n, 100 * sR / n, sR / sS if sS > 0 else np.nan, bf / n, rbf / n, rb / n]
    est = stat(agg.sum(0))
    rng = np.random.default_rng(seed)
    B = np.array([stat(agg[rng.choice(len(ms), len(ms))].sum(0)) for _ in range(n_boot)])
    ok = np.isfinite(B)
    ci = [[round(float(np.percentile(B[ok[:, k], k], q)), 4) for q in (2.5, 97.5)] if ok[:, k].any() else None for k in range(B.shape[1])]
    keys = ('static_gain_pp', 'robust_gain_pp', 'robust_over_static', 'backfire', 'robust_backfire', 'robust_better')
    out = dict(n_passes=len(P))
    for k, e, c in zip(keys, est, ci):
        out[k] = None if e != e else float(e)
        out[f'{k}_ci'] = c
    out['ratio_valid_resamples'] = int(np.isfinite(B[:, 2]).sum())
    return out


def agreement(A, B, N):
    """Backfire sets A (default) and B (model) among N passes."""
    i, pA, pB = len(A & B), len(A) / N, len(B) / N
    return dict(n_default=len(A), n_model=len(B), n_both=i, jaccard=i / max(1, len(A | B)), jaccard_if_independent=pA * pB / (pA + pB - pA * pB),
                share_of_default_also_model=i / max(1, len(A)), share_of_model_also_default=i / max(1, len(B)),
                share_if_independent_of_default=pB, share_if_independent_of_model=pA)


def run_models(R, out, models, workers, step, redo):
    ids = sorted(match_ids())
    rows, t0 = {}, time.time()
    for k, n in enumerate(NAMES, 1):
        pr = write_params(out, n, models[n], ids)
        d = out / n
        if redo or not (d / 'summary.json').exists():
            print(f'== engine [{k}/{len(NAMES)}] {n}  {time.strftime("%H:%M:%S")}, elapsed {(time.time() - t0) / 60:.1f} min', flush=True)
            p = run(R / 'passes.jsonl', d, workers, step=step, params_root=pr)
            rr = [json.loads(line) for line in open(p)]
            (d / 'summary.json').write_text(json.dumps(summarize(rr), indent=1, ensure_ascii=False))
        rows[n] = [json.loads(line) for line in open(d / 'engine_passes.jsonl')]
    return rows


def collect(R, out, workers=1, step=1, redo=False):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    print('== building the nine models', flush=True)
    models, refit, cal_shaw = build_models(R, log=lambda s: print(s, flush=True))
    rows = run_models(R, out, models, workers, step, redo)
    ref = [line for line in (R / 'engine' / 'engine_passes.jsonl').read_text().splitlines() if json.loads(line)['idx'] % step == 0]
    base_same = (out / 'base' / 'engine_passes.jsonl').read_text().splitlines() == ref
    print(f'   base run equals results/engine/engine_passes.jsonl  {base_same}', flush=True)
    if not base_same:
        raise SystemExit('the base model does not reproduce results/engine, the other models cannot be trusted')
    print(f'== cross comparisons  {time.strftime("%H:%M:%S")}', flush=True)
    X = cross(R, out, rows, workers, step)
    base = {_key(q): q for q in rows['base']}
    # checks, default plans under the default model reproduce the stored values, and each model's D0 and BR0 at the actual positions equal its own run
    rep = max(abs(x['default_plans']['base'][v] - base[_key(x)][v]) for x in X for v in SIX)
    own = {n: {_key(q): q for q in rows[n]} for n in NAMES}
    d_own = {n: max([abs(x['default_plans'][n][v] - own[n][_key(x)][v]) for x in X if x['default_plans'][n] and _key(x) in own[n] for v in ('D0', 'BR0')] or [0.0])
             for n in NAMES}
    print(f'   default plans under the default model, largest difference from the stored values {rep}; '
          f'D0 and BR0 against each own run, largest difference {max(d_own.values())}', flush=True)
    if rep != 0 or max(d_own.values()) != 0:
        raise SystemExit('judging fixed plans does not reproduce the engine')
    print(f'== other attacker replies  {time.strftime("%H:%M:%S")}', flush=True)
    Y, own_reply = cross_reply(R, out, rows['base'], workers)
    rep_reply = max(abs(y['default_plans']['default'][v] - base[_key(y)][v]) for y in Y for v in SIX)
    print(f'   default reply on the default plans, largest difference from the stored values {rep_reply}', flush=True)
    if rep_reply != 0:
        raise SystemExit('judging with the default reply does not reproduce the engine')
    trip = ('BR0', 'BR_S', 'BR_R')
    crs = {n: gains([(y['match'], *(y['default_plans'][n][v] for v in trip)) for y in Y if y['default_plans'][n]]) for n in REPLY}
    crs_own = {n: gains([(y['match'], *(y['own_plans'][n][v] for v in trip)) for y in Y if y['own_plans'].get(n)]) for n in own_reply}
    print(f'== wrong guess of the attackers\' reach  {time.strftime("%H:%M:%S")}', flush=True)
    plans_mm, Z = reach_mismatch(R, out, rows['base'], workers, step, redo)
    ref_lines = (R / 'engine' / 'engine_passes.jsonl').read_text().splitlines()
    mm_same = (out / 'reach_mismatch' / 'plan_r35' / 'engine_passes.jsonl').read_text().splitlines() == [l for l in ref_lines if json.loads(l)['idx'] % step == 0]
    s_diff = max(abs(a - b) for q in rows['base'] for n, v in plans_mm.items() if (q['match'], q['event_id']) in v
                 for d0, d1 in zip(q['defs'], v[(q['match'], q['event_id'])]['defs']) for a, b in zip(d0['S'] + [q['D_S']], d1['S'] + [v[(q['match'], q['event_id'])]['D_S']]))
    mm_rep = max(abs(z['true_radius']['r35'][v] - base[_key(z)][v]) for z in Z for v in SIX)
    mm_br = max(abs(z['plans_assumed'][n][v] - base[_key(z)][v]) for z in Z for n in z['plans_assumed'] for v in ('D0', 'BR0', 'D_S', 'BR_S'))
    print(f'   plan run with att_rad 3.5 equals results/engine {mm_same}; S and D_S of every assumed radius against the default, largest difference {s_diff}; '
          f'true radius 3.5 reproduces the stored values, largest difference {mm_rep}; D0, BR0, D_S, BR_S of the plans under the true reply against the stored, {mm_br}', flush=True)
    if not mm_same or s_diff != 0 or mm_rep != 0 or mm_br != 0:
        raise SystemExit('the reach mismatch runs do not reproduce the default engine where they should')
    mm = dict(radii=MISMATCH,
              plans_assumed={n: gains([(z['match'], *(z['plans_assumed'][n][v] for v in trip)) for z in Z if z['plans_assumed'].get(n)]) for n in MISMATCH},
              true_radius={n: gains([(z['match'], *(z['true_radius'][n][v] for v in trip)) for z in Z if z['true_radius'][n]]) for n in MISMATCH},
              plans_within={n: gains([(q['match'], q['BR0'], q['BR_S'], q['BR_R']) for q in plans_mm[n].values()]) for n in MISMATCH},
              checks=dict(plan_r35_equals_engine=mm_same, static_plan_max_diff=s_diff, true_r35_reproduces_stored=mm_rep, assumed_plans_D0_BR0_S_max_diff=mm_br))
    within, cdp, cvp, changed, agree, aucs = {}, {}, {}, {}, {}, {}
    bf = {n: {_key(q) for q in rows[n] if q['BR_S'] > q['BR0'] + TOL} for n in NAMES}
    keys = list(base)
    for n in NAMES:
        s = json.loads((out / n / 'summary.json').read_text())
        ri = json.loads((out / n / 'run_info.json').read_text())
        # same rows and point estimates as summary.json; its intervals are used for the two headline ratios so they match acup.robust
        within[n] = dict(gains([(q['match'], q['BR0'], q['BR_S'], q['BR_R']) for q in rows[n]]), retained=s['retained_share'], retained_ci=s['retained_ci'],
                         n_skipped=ri['n_skipped'], seconds=ri['seconds_total'])
        within[n].update(robust_over_static_ci=s['robust_over_static_ci'], backfire_ci=s['backfire_ci'])
        cdp[n] = gains([(x['match'], *(x['default_plans'][n][v] for v in ('BR0', 'BR_S', 'BR_R'))) for x in X if x['default_plans'][n]])
        if n != 'base':
            cvp[n] = gains([(x['match'], *(x['variant_plans'][n][v] for v in ('BR0', 'BR_S', 'BR_R'))) for x in X if x['variant_plans'].get(n)])
        changed[n] = sum(1 for x in X if x['default_plans'][n] is None or x['default_plans'][n]['recs'] != x['default_plans']['base']['recs'])
        agree[n] = agreement(bf['base'], bf[n] & set(keys), len(keys))
        y = np.array([int(own[n][k]['lead_to_shot']) for k in keys if k in own[n]]); d0 = np.array([own[n][k]['D0'] for k in keys if k in own[n]])
        aucs[n] = auc(d0, y)
    counts = [sum(k in bf[n] for n in NAMES) for k in keys]
    passes = {_key(r): r for r in final_third(load_passes(R / 'passes.jsonl'))}
    gd = []
    for k in keys:
        p = passes[k]; bx = p['ball'][0] * p['sgn']; by = abs(p['ball'][1])
        gd.append(float(np.hypot(52.5 - bx, by)))
    y0 = np.array([int(base[k]['lead_to_shot']) for k in keys])
    sc = R / 'evidence' / 'shot_check.json'
    auc_base = dict(D0_default=aucs['base'], D0_raw_shot_check=json.loads(sc.read_text())['auc']['D0_raw'] if sc.exists() else None,
                    ball_distance_to_goal=auc(-np.array(gd), y0))
    xi = {_key(x): x for x in X}
    examples = {e: {n: dict(within={v: own[n][e][v] for v in SIX} if e in own[n] else None,
                            default_plans={v: xi[e]['default_plans'][n][v] for v in SIX} if e in xi and xi[e]['default_plans'][n] else None)
                    for n in NAMES} for e in EXAMPLES if e in base}
    for e in examples:
        examples[e]['backfire_models'] = [n for n in NAMES if e in bf[n]]
    sw = [n for n in NAMES if n != 'base']
    shot = [n for n in sw if n != 'threat_goal']     # percentage points of threat_goal are of goal probability, so they are kept apart

    def rng(D, k, ns=sw):
        v = [D[n][k] for n in ns if D[n][k] is not None]
        return [min(v), max(v)]
    other = [n for n in REPLY if n != 'default']
    summary = dict(within_robust_over_static=rng(within, 'robust_over_static'), within_backfire=rng(within, 'backfire'),
                   cross_default_plans_robust_over_static=rng(cdp, 'robust_over_static'), cross_variant_plans_robust_over_static=rng(cvp, 'robust_over_static'),
                   cross_default_plans_robust_gain_pp_excl_goal=rng(cdp, 'robust_gain_pp', shot), cross_default_plans_static_gain_pp_excl_goal=rng(cdp, 'static_gain_pp', shot),
                   cross_default_plans_robust_gain_pp_threat_goal=cdp['threat_goal']['robust_gain_pp'],
                   cross_default_plans_static_gain_pp_threat_goal=cdp['threat_goal']['static_gain_pp'],
                   cross_default_plans_robust_better=rng(cdp, 'robust_better'), cross_variant_plans_robust_better=rng(cvp, 'robust_better'),
                   jaccard=rng(agree, 'jaccard'), receivers_changed=[min(changed[n] for n in sw), max(changed[n] for n in sw)],
                   cross_reply_setting_robust_over_static=rng(crs, 'robust_over_static', other), cross_reply_setting_robust_better=rng(crs, 'robust_better', other))
    res = dict(models=NAMES, labels=LABEL, n_passes=len(keys), step=step, within=within, cross_default_plans=cdp, cross_variant_plans=cvp,
               reply_settings=REPLY, reply_labels=REPLY_LABEL, cross_reply_setting=crs, cross_reply_setting_own_plans=crs_own,
               reach_mismatch=mm,
               receivers_changed=changed, backfire_agreement=agree, backfire_count_distribution=[counts.count(c) for c in range(len(NAMES) + 1)],
               backfire_all_models=sorted(k for k, c in zip(keys, counts) if c == len(NAMES)),
               auc_D0_shot=aucs, auc_baselines=auc_base, examples=examples, refit=refit, success_shaw_calibration=cal_shaw,
               threat_interp_cells=[len(models['threat_interp'][1]['x_edges']) - 1, len(models['threat_interp'][1]['y_edges_abs']) - 1],
               checks=dict(base_run_equals_engine=base_same, default_plans_reproduce_stored=rep, default_reply_reproduces_stored=rep_reply, own_D0_BR0_max_diff=d_own,
                           refit_base_matches_package=refit['base_matches_package']),
               ranges_over_swapped=summary, seconds_total=round(time.time() - t0, 1))
    (out / 'danger_model.json').write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f'all done, {(time.time() - t0) / 60:.1f} min, written to {out / "danger_model.json"}', flush=True)
    print(json.dumps(summary, indent=1), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description='Swap one block of the danger model at a time, rerun the engine and judge the plans across models')
    ap.add_argument('--results', default='results')
    ap.add_argument('--out', default=None, help='default <results>/robust/danger_model')
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--step', type=int, default=1, help='take one pass in every step passes (quick check)')
    ap.add_argument('--redo', action='store_true', help='rerun the engine even if results exist')
    a = ap.parse_args(argv)
    R = Path(a.results)
    collect(R, Path(a.out) if a.out else R / 'robust' / 'danger_model', a.workers, a.step, a.redo)


if __name__ == '__main__':
    main()
