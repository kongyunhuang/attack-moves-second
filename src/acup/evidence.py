"""
evidence.py, collect the computed results into the numbers and tables the README needs, written to results/evidence/
============================
Only reads results that are already computed and does not rerun the what-if engine. All what-if numbers use the converged
search (acup.converged: defence 2 m grid plus 0.25 m refinement, attack 0.5 m grid plus refinement). The plans are the static plan
S, the fixed-reach plan R (solved against the 3.5 m reply), the robust plan (recommended; acup.blend_plan with lam 0.5, half real
movement, half the replies within 0.875, 1.75 and 3.5 m) and the reaction-only plan Ua (the plain mean over the attack still and
those replies). A value after the reply is judged by the larger of the solver's
reply and the finer reply (grid rad / 28); keys say which judge (judged, own) and which plan.
  headline    the robust plan's gain over S and its share worse than staying put at every radius and weighted by the real deviation,
              with the stored spots and after the symmetric multistart, and under the test draws of real movement
  main, radius   the groups the README quotes, with the robust plan under the name robust; the same groups for Ua are
              main_reaction_only and radius_reaction_only (with the solver-reply side note and the weighted Ua)
  seed_check, static_margin   every draw of real movement changed (acup.seed_check), and the static plan searched with a 1 m offside
              margin and judged under the usual rules (acup.static_margin), when their summaries are there
  fit         the three refitted parameter sets compared with params/ in the package, the range over the 20
              leave-one-match-out sets, and the pass success AUC left one match out on final-third and on all passes
              (fit.lomo_success, from results/fit/lomo_metrics.json; acup.fit)
  main_reaction_only   every attacking-third pass (results/engine, written by acup.promote)
  radius_reaction_only   the four plans judged against true attacker radii 0 to 5.25 m (by_radius in results/engine), the largest
              shortfall of each plan behind the best plan at any radius, the expectation under the receivers' real deviation;
              and the Ua with weights from that deviation (one pass in five)
  lomo        leave-one-match-out parameters, every pass
  robustness  each robustness setting (one pass in five) with Ua on one pass in ten of the same passes; the T 1.5 s
              settings are not reported, their search did not converge at the converged steps
  robust.movers_detected.blend   Ua, E and the robust plan with only the players detected at release moving (acup.detected_robust,
              results/robust/detected_robust, the 673 passes of that setting), beside the main results on the same passes
  moved_v0_search   the static, real-movement and robust plans searched again with every moved defender standing still
              (acup.moved_v0_search, results/robust/moved_v0_search, 682 passes), beside the stored spots judged with the same rule,
              and the share of running defenders each plan leaves where they stood
  danger      each swapped block of the danger model (one pass in ten) with Ua on the same passes
  offside, movement, cases   recomputed on results/engine
  featured    the featured pass under every danger model variant (the main model's spots judged by each)
  mech        why the static plan backfires, the classes, the controls and the reaction-only plan's answer (acup.mechanisms)
  databallpy  the spots DataBallPy's frame optimisation suggests, held to the same tests on the 341 passes of the variant runs, beside
              staying put, S and the robust plan on those passes (acup.databallpy_run, optional, when results/databallpy/summary.json
              is there); databallpy_spots.* how far it moved the defenders and how long it took
numbers.json is a flat "name -> number" map and every number the README quotes is taken from it; evidence.md is the same set
of tables for people to read.

Input  results/fit/, results/engine/ (with offside.json, movement.json), results/converged/ (lomo, lomo_ua, reach_uncertainty,
       reach_uncertainty_wdata, robust/<setting> and robust/<setting>_ua with their judge summaries, single), results/evidence/cases.json,
       results/evidence/featured_models.json (acup.featured_models), results/mechanisms/mechanisms.json (acup.mechanisms), and when present
       the summaries under results/robust/ (offside_tol0, naive_setups, jitter, real_moves, real_moves_centre, expected_plan, blend_plan, overlap, reply_orders, reply_orders_all, multistart),
       results/databallpy/summary.json
Output numbers.json, evidence.md under results/evidence/

Usage
  PYTHONPATH=src python -m acup.evidence
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

from .deviation_weights import load_weights
from .converged import TRUE_RADII
from .real_moves import DRAWS
from .summarize import summarize

PARAMS = Path(__file__).resolve().parent / 'params'
SETTINGS = ['movers_detected', 'T0.5_a5', 'T0.5_a7', 'T0.5_a9', 'T1_a5', 'T1_a9', 'n_att_2', 'n_att_6', 'n_att_all',
            'att_rounds_1', 'att_rounds_3', 'n_def_1', 'n_def_3']
NOT_CONVERGED = ['T1.5_a5', 'T1.5_a7', 'T1.5_a9']
DANGER = ['success_nolane', 'success_lane_mid_press', 'success_shaw', 'success_raw', 'success_lane_trim', 'choice_flat', 'choice_sharp',
          'threat_coarse', 'threat_smooth', 'threat_goal', 'threat_interp']
LABEL = {'movers_detected': 'Move detected players only', 'n_att_2': 'Receivers 2', 'n_att_6': 'Receivers 6', 'n_att_all': 'Receivers all',
         'att_rounds_1': 'Attacker grid rounds 1', 'att_rounds_3': 'Attacker grid rounds 3', 'n_def_1': 'Defenders 1', 'n_def_3': 'Defenders 3',
         'success_nolane': 'Success without the lane term', 'success_lane_mid_press': 'Success with a pressing term',
         'success_shaw': 'Success, possession parameters 0.45, 4.3, 15', 'success_raw': 'Success without distance correction',
         'success_lane_trim': 'Success, lane trimmed at the receiver end only', 'choice_flat': 'Choice coefficients times 0.5',
         'choice_sharp': 'Choice coefficients times 2', 'threat_coarse': 'Threat surface on a 10 m grid', 'threat_smooth': 'Threat surface shrinkage k 80',
         'threat_goal': 'Threat surface outcome goal', 'threat_interp': 'Threat surface interpolated to 1 m'}
DATA_WEIGHTS = load_weights()   # receivers' real deviation from their centre one second before release, nearest of 0, 0.875, 1.75, 3.5 m (acup.deviation_weights)
RADIUS_LABEL = {0.0: '0 m (attack still)', 0.875: '0.875 m', 1.75: '1.75 m', 2.5: '2.5 m (held out)', 3.5: '3.5 m', 5.25: '5.25 m (held out)'}


def _load(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def fit_section(R):
    full = R / 'fit' / 'full'
    same = {}
    for f in ('calibration_metrics.json', 'threat_surface.json', 'choice_model.json'):
        a, b = _load(PARAMS / f), _load(full / f)
        if f == 'calibration_metrics.json':
            same[f] = a['final_params']['target'] == b['final_params']['target']
        else:
            same[f] = all(a[k] == b.get(k) for k in a)
    lomo = sorted((R / 'fit' / 'lomo').iterdir())
    cal = [_load(d / 'calibration_metrics.json')['final_params']['target'] for d in lomo]
    ch = [_load(d / 'choice_model.json')['coef'] for d in lomo]
    grids = sorted({(c['tti_sigma'], c['lambda_att'], c['average_ball_speed']) for c in cal})
    rng = lambda xs: [min(xs), max(xs)]
    # pass success left one match out (acup.fit.lomo_metrics): with the lane term (the model used), without it, and distance only
    lm = _load(R / 'fit' / 'lomo_metrics.json')
    succ = {k: {sub: dict(n=v[sub]['n'], auc=round(v[sub]['auc'], 4), logloss=round(v[sub]['logloss'], 4)) for sub in ('all', 'attacking_third')}
            for k, v in lm.items() if k in ('lane', 'nolane', 'distance')}
    return dict(refit_identical=same, lomo_folds=len(lomo), lomo_grid_choices=[list(g) for g in grids],
                lomo_dist_coef_range=[rng([c['dist_coef'][j] for c in cal]) for j in range(3)],
                lomo_choice_coef_range=[rng([c[j] for c in ch]) for j in range(4)], lomo_success=succ)


def danger_robust_headline(ent):
    """The line the technical report draws from the variants the robust plan was searched again under (acup.blend_variant): how many, on how many
    passes, and over them the least and the most share of passes where the robust plan and the static plan end worse than staying put
    after the reaction within 3.5 m and under the test draws of real movement. ent {variant: dict(n_passes, r3_5=dict(S_worse,
    robust_worse), test=dict(S_worse, robust_worse))}; acup.verify recomputes it from the table."""
    out = dict(n_variants=len(ent), n_passes=sorted({e['n_passes'] for e in ent.values()}))
    for blk in ('r3_5', 'test'):
        for k in ('S_worse', 'robust_worse'):
            vals = {v: e[blk][k] for v, e in ent.items()}
            lo, hi = min(vals, key=lambda v: (vals[v], v)), max(vals, key=lambda v: (vals[v], v))
            out[blk + '.' + k + '_min'], out[blk + '.' + k + '_max'] = vals[lo], vals[hi]
            out[blk + '.' + k + '_min_variant'], out[blk + '.' + k + '_max_variant'] = lo, hi
    return out


def _pct(v, lo=None, hi=None, d=1):
    if v is None:   # a share over no case (a rule nothing hit, on a small sample)
        return '-'
    s = f'{100 * v:.{d}f}%'
    return s if lo is None or hi is None else f'{s} [{100 * lo:.{d}f}, {100 * hi:.{d}f}]'


def movement_md(m, title):
    f = lambda k: _pct(m[k], *(m[k + '_ci'] or (None, None))) if k + '_ci' in m else _pct(m[k])
    out = [f'### {title}', '',
           f"Moved and detected defenders {m['n_defenders']} player instances, of which S and R are more than 1.5 m apart {m['n_far']} player instances.", '',
           '| Metric | Value |', '|---|---|',
           f"| Actual position closer to R | {f('closer_R')} |",
           f"| Control, keep running at the original velocity with no adjustment (a = c) | {_pct(m['null_stand'])} |",
           f"| Control, uniform over the reachable disc | {_pct(m['null_disc'])} |",
           f"| Control, actual displacements shuffled across players (200 times) | {_pct(m['null_shuffle'])} [{100 * m['null_shuffle_range'][0]:.1f}, {100 * m['null_shuffle_range'][1]:.1f}], "
           f"share of shuffles at or above the actual value {_pct(m['null_shuffle_share_at_or_above'], d=1)} |",
           f"| Control, adjustment from the previous second (placebo) | {_pct(m['prev_sec'])}, actual minus placebo {100 * m['closer_R_minus_prev_sec']:.1f} percentage points "
           f"[{100 * m['closer_R_minus_prev_sec_ci'][0]:.1f}, {100 * m['closer_R_minus_prev_sec_ci'][1]:.1f}] |",
           f"| Position 0.3 s after release closer to R | {f('closer_R_next3')} |",
           f"| Position 0.5 s after release closer to R | {f('closer_R_next5')} |",
           f"| Passes with all players detected only | {_pct(m['all_det_closer_R'], *(m['all_det_closer_R_ci'] or (None, None)))}, uniform control {_pct(m['all_det_disc'])} ({m['all_det_n']} player instances) |",
           f"| Cosine difference R minus S | {m['cos_diff']:.4f} [{m['cos_diff_ci'][0]:.4f}, {m['cos_diff_ci'][1]:.4f}] |",
           f"| Cosine difference, shuffle control | {m['cos_diff_null_shuffle']:.4f} [{m['cos_diff_null_shuffle_range'][0]:.4f}, {m['cos_diff_null_shuffle_range'][1]:.4f}], "
           f"share of shuffles at or above the actual value {_pct(m['cos_diff_null_shuffle_share_at_or_above'])} |",
           f"| Cosine difference, previous-second placebo | {m['cos_diff_prev']:.4f} [{m['cos_diff_prev_ci'][0]:.4f}, {m['cos_diff_prev_ci'][1]:.4f}] |",
           f"| Cosine difference, 0.3 s and 0.5 s after release | {m['cos_diff_next3']:.4f} [{m['cos_diff_next3_ci'][0]:.4f}, {m['cos_diff_next3_ci'][1]:.4f}], "
           f"{m['cos_diff_next5']:.4f} [{m['cos_diff_next5_ci'][0]:.4f}, {m['cos_diff_next5_ci'][1]:.4f}] |",
           f"| Matches (of 20) where the share closer to R exceeds the uniform control | {m['matches_above_disc']} |",
           f"| R relative to S, toward own goal and toward the ball (m, pairs more than 1.5 m apart) | {m['far_R_minus_S_to_goal_m']:.2f} [{m['far_R_minus_S_to_goal_ci'][0]:.2f}, "
           f"{m['far_R_minus_S_to_goal_ci'][1]:.2f}], {m['far_R_minus_S_to_ball_m']:.2f} [{m['far_R_minus_S_to_ball_ci'][0]:.2f}, {m['far_R_minus_S_to_ball_ci'][1]:.2f}] |",
           f"| Actual adjustment toward own goal and toward the ball (m) | {m['dev_to_goal_m']:.2f}, {m['dev_to_ball_m']:.2f} |", '',
           'The interval for closer to R and the interval for the same number in the robustness table are resampled separately, so the last digit can differ by 0.1.', '',
           'Grouped by distance rank to the ball (exploratory)', '', '| Group | Player instances | Closer to R | Uniform control | Difference interval | Cosine difference | Cosine difference interval |', '|---|---|---|---|---|---|---|']
    for b, v in m['by_rank_band'].items():
        ci = m['by_rank_band_ci'][b]
        out.append(f"| Rank {b} | {v['n']} | {_pct(v['closer_R'])} | {_pct(v['disc'])} | [{100 * ci['closer_R_minus_disc'][0]:.1f}, "
                   f"{100 * ci['closer_R_minus_disc'][1]:.1f}] | {v['cos_diff']:.4f} | [{ci['cos_diff'][0]:.4f}, {ci['cos_diff'][1]:.4f}] |")
    out += ['', 'By defensive phase', '', '| Phase | Player instances | Closer to R | Uniform control | Cosine difference |', '|---|---|---|---|---|']
    for b, v in sorted(m['by_phase'].items(), key=lambda kv: -kv[1]['n']):
        out.append(f"| {b} | {v['n']} | {_pct(v['closer_R'])} | {_pct(v['disc'])} | {v['cos_diff']:.4f} |")
    return '\n'.join(out)


def _flat(prefix, d):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(f'{prefix}.{k}', v))
        else:
            out[f'{prefix}.{k}'] = v
    return out



def _label(n):
    if n in LABEL:
        return LABEL[n]
    T, a = n[1:].split('_a')
    return f'T {T} s, a {a} (radius {0.5 * float(a) * float(T) ** 2:.3g} m)'


def _boot_idx(match, n_boot=2000, seed=0):
    ms = sorted(set(match.tolist())); idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(seed)
    return [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(n_boot)]


def _ci(boot, f):
    v = [f(b) for b in boot]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def main_section(R, rows=None, judges=(('judged', ''), ('own', '_own'))):
    """Every pass of results/engine under the judge, plus the solver's own reply as a side note, with Ua. With rows given (robust_rows)
    the slot Ua holds the robust plan and only the judge is read (the robust plan has no separate solver-reply value)."""
    rows = rows if rows is not None else [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match)
    out = {}
    for judge, suf in judges:
        X = {k: np.array([q[k + suf] for q in rows]) for k in ('BR0', 'BR_S', 'BR_R', 'BR_Ua')}
        s = summarize([dict(q, BR0=q['BR0' + suf], BR_S=q['BR_S' + suf], BR_R=q['BR_R' + suf]) for q in rows])
        e = dict(n_passes=len(rows), stay=float(X['BR0'].mean()), S=float(X['BR_S'].mean()), R=float(X['BR_R'].mean()), Ua=float(X['BR_Ua'].mean()))
        for p in ('R', 'Ua'):
            f = lambda ix, p=p: float((X['BR0'][ix] - X['BR_' + p][ix]).mean() / (X['BR0'][ix] - X['BR_S'][ix]).mean() - 1)
            e[p + '_over_S'] = f(np.arange(len(rows))); e[p + '_over_S_ci'] = _ci(boot, f)
        g = lambda ix: float((X['BR_Ua'][ix] - X['BR_R'][ix]).mean() * 100)
        e['Ua_minus_R_pp'] = g(np.arange(len(rows))); e['Ua_minus_R_pp_ci'] = _ci(boot, g)
        for p in ('S', 'R', 'Ua'):
            w = X['BR_' + p] - X['BR0'] > 1e-9
            e[p + '_worse'] = float(w.mean()); e[p + '_worse_n'] = int(w.sum())
            e[p + '_worse_ci'] = _ci(boot, lambda ix, w=w: float(w[ix].mean()))
            e[p + '_worse_1pp'] = float(np.mean(X['BR_' + p] - X['BR0'] >= 0.01))
        e['retained'], e['retained_ci'] = s['retained_share'], s['retained_ci']
        out[judge] = e
    out['D'] = {k: float(np.mean([q[k] for q in rows])) for k in ('D0', 'D_S', 'D_R', 'D_Ua')}
    if any(j == 'own' for j, _ in judges):
        out['fine_below_own'] = {k: float(np.mean([q[k + '_fine'] < q[k + '_own'] - 1e-12 for q in rows])) for k in ('BR0', 'BR_S', 'BR_R', 'BR_Ua')}
    out['movement_cos'] = dict(cos_R_minus_S=s['def_cos_R_minus_S'], ci=s['def_cos_diff_ci'], n_far=s['n_far'], closer_R=s['far_closer_R'], closer_ci=s['far_closer_R_ci'])
    return out, rows


def lane_edge_section(R, rows):
    """How far the moved defenders stand from the ball under each set-up. The lane term leaves out the first 2 m from the ball,
    so a defender just beyond 2 m starts to count on the lanes; the plans may gather defenders there. Also the robust plan's gain
    over the static plan in the passes where its nearest moved defender stands 2 to 2.5 m from the ball and in the rest."""
    ball = {(r['match'], r['event_id']): r['ball'] for r in map(json.loads, open(R / 'passes.jsonl'))}
    edges = [0, 1, 1.5, 2, 2.5, 3, 4, 6, 10, 30.5]
    names = dict(act='actual', S='S', R='R', Ua='Ua')
    d = {n: [] for n in names}; near = []
    for q in rows:
        b = ball[(q['match'], q['event_id'])]
        for n in names:
            d[n] += [math.hypot(x['act' if n == 'act' else n][0] - b[0], x['act' if n == 'act' else n][1] - b[1]) for x in q['defs']]
        near.append(min(math.hypot(x['Ua'][0] - b[0], x['Ua'][1] - b[1]) for x in q['defs']))
    out = dict(n_defenders=len(d['act']), edges=edges, hist={names[n]: np.histogram(d[n], edges)[0].tolist() for n in names},
               in_2_2p5={names[n]: int(np.sum((np.array(d[n]) >= 2) & (np.array(d[n]) < 2.5))) for n in names})
    near = np.array(near); grp = (near >= 2) & (near < 2.5)
    X = {k: np.array([q[k] for q in rows]) for k in ('BR0', 'BR_S', 'BR_Ua')}
    for name, m in (('nearest_Ua_2_2p5', grp), ('rest', ~grp)):
        out[name] = dict(n=int(m.sum()), Ua_over_S=float((X['BR0'][m] - X['BR_Ua'][m]).mean() / (X['BR0'][m] - X['BR_S'][m]).mean() - 1))
    return out


def bestof_section(rows):
    """The defence searches are local too. A zero-cost bound: for each pass, the static plan takes whichever of the three stored set-ups
    has the lowest danger with the attack still, and the robust plan whichever has the lowest judged robust target (mean over the
    attack still and the replies within 0.875, 1.75 and 3.5 m)."""
    k35 = TRUE_RADII.index(3.5); kt = [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]
    B = {k: np.array([q['by_radius'][k] for q in rows]) for k in ('stay', 'S', 'R', 'Ua')}
    names = ('S', 'R', 'Ua')
    cs = np.argmin(np.stack([B[k][:, 0] for k in names]), 0)
    cu = np.argmin(np.stack([B[k][:, kt].mean(1) for k in names]), 0)
    pick = lambda c: np.stack([B[names[c[i]]][i] for i in range(len(rows))])
    X = dict(stay=B['stay'], S=pick(cs), R=B['R'], Ua=pick(cu))
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match)
    out = dict(n_static_replaced=int(np.sum(cs != 0)), n_robust_replaced=int(np.sum(cu != 2)),
               n_static_loses_frozen=int(np.sum((B['S'][:, 0] > B['Ua'][:, 0] + 1e-12) | (B['S'][:, 0] > B['R'][:, 0] + 1e-12))),
               n_Ua_below_S_frozen=int(np.sum(B['Ua'][:, 0] < B['S'][:, 0] - 1e-12)), n_Ua_below_S_frozen_1pp=int(np.sum(B['Ua'][:, 0] < B['S'][:, 0] - 0.01)),
               max_Ua_below_S_frozen_pp=float(np.max(B['S'][:, 0] - B['Ua'][:, 0]) * 100), n_R_below_S_frozen=int(np.sum(B['R'][:, 0] < B['S'][:, 0] - 1e-12)))
    for lab, Y in (('stored', B), ('bestof', X)):
        f = lambda ix, Y=Y: float((Y['stay'][ix, k35] - Y['Ua'][ix, k35]).mean() / (Y['stay'][ix, k35] - Y['S'][ix, k35]).mean() - 1)
        W = {p: sum(w * Y[p][:, i] for w, i in zip(DATA_WEIGHTS, kt)) for p in Y}
        g = lambda ix, W=W: float((W['stay'][ix] - W['Ua'][ix]).mean() / (W['stay'][ix] - W['S'][ix]).mean() - 1)
        out[lab] = dict(S=float(Y['S'][:, k35].mean()), Ua=float(Y['Ua'][:, k35].mean()), Ua_over_S=f(np.arange(len(rows))), Ua_over_S_ci=_ci(boot, f),
                        weighted_Ua_over_S=g(np.arange(len(rows))), weighted_Ua_over_S_ci=_ci(boot, g),
                        S_worse=float(np.mean(Y['S'][:, k35] > Y['stay'][:, k35] + 1e-9)), Ua_worse=float(np.mean(Y['Ua'][:, k35] > Y['stay'][:, k35] + 1e-9)))
    return out


def blend_radius_section(R, rows, lam):
    """The blend plan of acup.blend_plan (one lam) at every true radius, side by side with S, R and Ua and in their terms (the same
    shares, gaps, bootstrap and data weights as radius_section), from results/robust/blend_plan/per_pass_lam<lam>.jsonl; None unless
    the blend plan covers every pass. It adds keys and changes none of the others."""
    f = R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl'
    if not f.exists():
        return None
    B = {}
    for l in open(f):
        try:
            q = json.loads(l)
        except ValueError:
            continue
        B[(q['match'], q['event_id'])] = q
    if len(B) < len(rows) or any((q['match'], q['event_id']) not in B for q in rows):
        return None
    names = ('stay', 'S', 'R', 'Ua')
    X = {n: np.array([q['by_radius'][n] for q in rows]) for n in names}
    X['B'] = np.array([B[(q['match'], q['event_id'])]['by_radius'] for q in rows])
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7)
    out = dict(lam=lam, n_passes=len(rows), radii={})
    for j, rd in enumerate(TRUE_RADII):
        st = X['stay'][:, j]
        e = dict(B=float(X['B'][:, j].mean()))
        f1 = lambda ix: float((st[ix] - X['B'][ix, j]).mean() / (st[ix] - X['S'][ix, j]).mean() - 1)
        e['B_over_S'] = f1(np.arange(len(rows))); e['B_over_S_ci'] = _ci(boot, f1)
        for o in ('Ua', 'R'):
            g = lambda ix, o=o: float((X['B'][ix, j] - X[o][ix, j]).mean() * 100)
            e[f'B_minus_{o}_pp'] = g(np.arange(len(rows))); e[f'B_minus_{o}_pp_ci'] = _ci(boot, g)
        e['B_worse'] = float(np.mean(X['B'][:, j] - st > 1e-9))
        e['B_worse_1pp'] = float(np.mean(X['B'][:, j] - st >= 0.01 - 1e-12))
        e['B_minus_S_pp'] = float((X['B'][:, j] - X['S'][:, j]).mean() * 100)
        gap = (X['B'][:, j] - st)[X['B'][:, j] - st > 1e-9] * 100
        e['B_backfire_gap_pp'] = dict(n=int(len(gap)), median=float(np.median(gap)) if len(gap) else 0.0, mean=float(gap.mean()) if len(gap) else 0.0,
                                      p90=float(np.percentile(gap, 90)) if len(gap) else 0.0)
        ms = sorted(set(match.tolist()))
        for o in ('S', 'Ua', 'R'):
            e[f'matches_B_below_{o}'] = int(sum(X['B'][match == m, j].mean() < X[o][match == m, j].mean() for m in ms))
        out['radii'][f'{rd:g}'] = e
    k = [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]
    dw = {'B': float(sum(w * out['radii'][f'{TRUE_RADII[i]:g}']['B'] for w, i in zip(DATA_WEIGHTS, k)))}
    for t in ('_worse', '_worse_1pp'):   # each radius's share worse than staying put, averaged with the data weights, as radius.data_weighted
        dw['B' + t] = float(sum(w * out['radii'][f'{TRUE_RADII[i]:g}']['B' + t] for w, i in zip(DATA_WEIGHTS, k)))
    wv = {p: sum(w * X[p][:, i] for w, i in zip(DATA_WEIGHTS, k)) for p in ('stay', 'S', 'Ua', 'B')}
    f2 = lambda ix: float((wv['stay'][ix] - wv['B'][ix]).mean() / (wv['stay'][ix] - wv['S'][ix]).mean() - 1)
    dw['B_over_S'] = f2(np.arange(len(rows))); dw['B_over_S_ci'] = _ci(boot, f2)
    g2 = lambda ix: float((wv['B'][ix] - wv['Ua'][ix]).mean() * 100)
    dw['B_minus_Ua_pp'] = g2(np.arange(len(rows))); dw['B_minus_Ua_pp_ci'] = _ci(boot, g2)
    out['data_weighted'] = dw
    test = np.array([B[(q['match'], q['event_id'])]['test'] for q in rows])   # the test draws of real movement (acup.blend_plan)
    out['test'] = dict(B=float(test.mean()))   # the comparisons with S_c, Ua and E under real movement are in the blend_plan section
    out['cap_hit'] = int(sum(int(B[(q['match'], q['event_id'])]['cap_hit']) for q in rows))
    return out


def blend_multistart_section(R, rows, lam):
    """The blend plan and the static plan, each after its searches started again from the other plans' spots (symmetric rule):
    the blend plan from S and R where they beat it on its objective (acup.blend_multistart blend), the static plan after its own
    multistart (results/robust/multistart/static.jsonl) and then from the blend spots (acup.blend_multistart static), at every radius,
    with the stored versions beside. None until the three files exist. New keys only."""
    m = multistart_arrays(R, rows, lam)
    if m is None:
        return None
    return multistart_core(rows, lam, **m)


def multistart_arrays(R, rows, lam):
    """The per-pass values blend_multistart_section reads, from the run files: the stored and the restarted robust plan (Bs, Bm) and
    static plan (Ss, Sm) at the six radii, staying put, and the three counts of changed searches; None until the files exist."""
    d = R / 'robust' / f'multistart_lam{lam:g}'
    need = [d / 'blend.jsonl', d / 'static_from_blend.jsonl', R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl']
    if not all(f.exists() for f in need):
        return None
    load = lambda f: {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}
    B, bl, sb = load(need[2]), load(need[0]), load(need[1])
    stf = R / 'robust' / 'multistart' / 'static.jsonl'
    st = load(stf) if stf.exists() else {}
    if any((q['match'], q['event_id']) not in B or (q['match'], q['event_id']) not in sb for q in rows):
        return None
    k_ = [(q['match'], q['event_id']) for q in rows]
    Bs = np.array([B[k]['by_radius'] for k in k_])
    Bm = np.array([bl[k]['by_radius'] if k in bl and bl[k]['changed'] else B[k]['by_radius'] for k in k_])
    Ss = np.array([q['by_radius']['S'] for q in rows])
    S1 = np.array([st[k]['by_radius'] if k in st and st[k].get('changed') else q['by_radius']['S'] for k, q in zip(k_, rows)])
    Sm = np.array([sb[k]['by_radius'] if sb[k]['changed'] else S1[i] for i, k in enumerate(k_)])
    return dict(Bs=Bs, Bm=Bm, Ss=Ss, Sm=Sm, n_blend_changed=int(sum(1 for k in k_ if k in bl and bl[k]['changed'])),
                n_static_from_blend_changed=int(sum(1 for k in k_ if sb[k]['changed'])), n_static_multistart_changed=int(sum(1 for k_i in k_ if k_i in st and st[k_i].get('changed'))))


def multistart_core(rows, lam, Bs, Bm, Ss, Sm, n_blend_changed, n_static_from_blend_changed, n_static_multistart_changed):
    """blend_multistart_section from arrays (acup.verify gives them from results/evidence/per_pass.csv.gz)."""
    stay = np.array([q['by_radius']['stay'] for q in rows])
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7)
    out = dict(lam=lam, n_passes=len(rows), n_blend_changed=n_blend_changed, n_static_from_blend_changed=n_static_from_blend_changed, radii={})
    for j, rd in enumerate(TRUE_RADII):
        e = dict(stay=float(stay[:, j].mean()), B_stored=float(Bs[:, j].mean()), B=float(Bm[:, j].mean()), S_stored=float(Ss[:, j].mean()), S=float(Sm[:, j].mean()))
        f1 = lambda ix: float((stay[ix, j] - Bm[ix, j]).mean() / (stay[ix, j] - Sm[ix, j]).mean() - 1)
        e['B_over_S'] = f1(np.arange(len(rows))); e['B_over_S_ci'] = _ci(boot, f1)
        f0 = lambda ix: float((stay[ix, j] - Bs[ix, j]).mean() / (stay[ix, j] - Ss[ix, j]).mean() - 1)
        e['B_stored_over_S_stored'] = f0(np.arange(len(rows))); e['B_stored_over_S_stored_ci'] = _ci(boot, f0)
        for p, X in (('B', Bm), ('S', Sm)):
            e[p + '_worse'] = float(np.mean(X[:, j] - stay[:, j] > 1e-9)); e[p + '_worse_1pp'] = float(np.mean(X[:, j] - stay[:, j] >= 0.01 - 1e-12))
        out['radii'][f'{rd:g}'] = e
    # weighted by the receivers' real deviation, as radius.data_weighted (mean danger and each radius's share worse, weighted)
    k = [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]
    wv = {p: sum(w * X[:, i] for w, i in zip(DATA_WEIGHTS, k)) for p, X in (('stay', stay), ('B', Bm), ('S', Sm))}
    f2 = lambda ix: float((wv['stay'][ix] - wv['B'][ix]).mean() / (wv['stay'][ix] - wv['S'][ix]).mean() - 1)
    dw = {p: float(v.mean()) for p, v in wv.items()}
    dw['B_over_S'] = f2(np.arange(len(rows))); dw['B_over_S_ci'] = _ci(boot, f2)
    for p in ('B', 'S'):
        for t in ('_worse', '_worse_1pp'):
            dw[p + t] = float(sum(w * out['radii'][f'{TRUE_RADII[i]:g}'][p + t] for w, i in zip(DATA_WEIGHTS, k)))
    out['data_weighted'] = dw
    out['n_static_multistart_changed'] = n_static_multistart_changed
    return out


LAM = 0.5   # the robust plan: lam times the danger under real movement plus 1 - lam times the danger after the replies (acup.blend_plan)


def robust_rows(R, rows, lam=LAM):
    """The rows of results/engine with the slot Ua taken by the robust plan (results/robust/blend_plan/per_pass_lam<lam>.jsonl), so the
    main and radius sections read it with the same code; None unless that file covers every pass."""
    f = R / 'robust' / 'blend_plan' / f'per_pass_lam{lam:g}.jsonl'
    if not f.exists():
        return None
    B = {}
    for l in open(f):
        try:
            q = json.loads(l)
        except ValueError:
            continue
        B[(q['match'], q['event_id'])] = q
    if any((q['match'], q['event_id']) not in B for q in rows):
        return None
    k35 = TRUE_RADII.index(3.5)
    out = []
    for q in rows:
        b = B[(q['match'], q['event_id'])]
        assert b['frozen'] == b['by_radius'][0]
        out.append(dict(q, by_radius=dict(q['by_radius'], Ua=b['by_radius']), BR_Ua=b['by_radius'][k35], D_Ua=b['frozen'], Ua_cap=b['cap_hit'],
                        BR_Ua_own=None, BR_Ua_fine=None, test_robust=b['test']))
    return out


def robust_names(d):
    """Keys of a section computed on robust_rows, with the plan named robust instead of Ua."""
    import re
    return {re.sub(r'(?<![A-Za-z])Ua(?![a-z])', 'robust', k): v for k, v in d.items()}


def versus_reaction_only(rows, rows_b):
    """The robust plan against the reaction-only plan (the stored Ua) at every radius and weighted by the real deviation, in points."""
    X = np.array([q['by_radius']['Ua'] for q in rows]); Y = np.array([q['by_radius']['Ua'] for q in rows_b])
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7); ms = sorted(set(match.tolist()))
    out = dict(radii={})
    for j, rd in enumerate(TRUE_RADII):
        g = lambda ix: float((Y[ix, j] - X[ix, j]).mean() * 100)
        out['radii'][f'{rd:g}'] = dict(reaction_only=float(X[:, j].mean()), robust_minus_reaction_only_pp=g(np.arange(len(rows))),
                                       robust_minus_reaction_only_pp_ci=_ci(boot, g), reaction_only_worse=float(np.mean(X[:, j] - np.array([q['by_radius']['stay'][j] for q in rows]) > 1e-9)),
                                       matches_robust_below_reaction_only=int(sum(Y[match == m, j].mean() < X[match == m, j].mean() for m in ms)))
    k = [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]
    wx = sum(w * X[:, i] for w, i in zip(DATA_WEIGHTS, k)); wy = sum(w * Y[:, i] for w, i in zip(DATA_WEIGHTS, k))
    g = lambda ix: float((wy[ix] - wx[ix]).mean() * 100)
    out['data_weighted'] = dict(reaction_only=float(wx.mean()), robust_minus_reaction_only_pp=g(np.arange(len(rows))), robust_minus_reaction_only_pp_ci=_ci(boot, g))
    return out


def real_movement_section(R, rows_b, ep=None):
    """The robust plan under the test draws of real movement against the static plan that does not peek (S_c), the reaction-only plan
    and the plan made for real movement (E), with match bootstrap intervals and per-match counts, from the per-pass files (or from ep,
    {(match, event): {'test': {plan: value}}}, as acup.verify gives it)."""
    if ep is None:
        f = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
        if not f.exists():
            return None
        ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}
    if any((q['match'], q['event_id']) not in ep for q in rows_b):
        return None
    k_ = [(q['match'], q['event_id']) for q in rows_b]
    T = {p: np.array([ep[k]['test'][p] for k in k_]) for p in ('stay', 'S', 'S_c', 'Ua', 'E')}
    T['robust'] = np.array([q['test_robust'] for q in rows_b])
    match = np.array([q['match'] for q in rows_b]); boot = _boot_idx(match, seed=7); ms = sorted(set(match.tolist()))
    out = dict(n_passes=len(rows_b), **{('reaction_only' if p == 'Ua' else p): float(v.mean()) for p, v in T.items()})
    for o, name in (('S_c', 'S_c'), ('Ua', 'reaction_only'), ('E', 'E'), ('S', 'S')):
        g = lambda ix, o=o: float((T['robust'][ix] - T[o][ix]).mean() * 100)
        out[f'robust_minus_{name}_pp'] = g(np.arange(len(rows_b))); out[f'robust_minus_{name}_pp_ci'] = _ci(boot, g)
        out[f'matches_robust_below_{name}'] = int(sum(T['robust'][match == m].mean() < T[o][match == m].mean() for m in ms))
    out['matches_reaction_only_below_S_c'] = int(sum(T['Ua'][match == m].mean() < T['S_c'][match == m].mean() for m in ms))
    f1 = lambda ix: float((T['stay'][ix] - T['robust'][ix]).mean() / (T['stay'][ix] - T['S_c'][ix]).mean() - 1)
    out['robust_over_S_c'] = f1(np.arange(len(rows_b))); out['robust_over_S_c_ci'] = _ci(boot, f1)
    for p, name in (('robust', 'robust'), ('Ua', 'reaction_only')):   # how much more danger than the static plan each removes under the draws
        f2 = lambda ix, p=p: float((T['stay'][ix] - T[p][ix]).mean() / (T['stay'][ix] - T['S'][ix]).mean() - 1)
        out[f'{name}_over_S'] = f2(np.arange(len(rows_b))); out[f'{name}_over_S_ci'] = _ci(boot, f2)
    for p in ('S', 'S_c', 'Ua', 'robust'):
        out[('reaction_only' if p == 'Ua' else p) + '_worse'] = float(np.mean(T[p] - T['stay'] > 1e-9))
    return out


def versus_S_c(rows_b, C):
    """The static plan aimed at the centres of the runs (S_c, acup.expected_plan) under the reaction at every radius, next to the robust
    plan: how often S_c ends worse than staying put, and how much more danger the robust plan removes than S_c (match bootstrap, seed 7).
    C holds S_c's six values per pass in the order of rows_b. Keys radius_vs_S_c.*."""
    C = np.asarray(C, dtype=float)
    st = np.array([q['by_radius']['stay'] for q in rows_b]); B = np.array([q['by_radius']['Ua'] for q in rows_b])
    match = np.array([q['match'] for q in rows_b]); boot = _boot_idx(match, seed=7)
    out = dict(n_passes=len(rows_b), radii={})
    for j, rd in enumerate(TRUE_RADII):
        f = lambda ix, j=j: float((st[ix, j] - B[ix, j]).mean() / (st[ix, j] - C[ix, j]).mean() - 1)
        out['radii'][f'{rd:g}'] = dict(S_c=float(C[:, j].mean()), S_c_worse=float(np.mean(C[:, j] - st[:, j] > 1e-9)), S_c_worse_1pp=float(np.mean(C[:, j] - st[:, j] >= 0.01 - 1e-12)),
                                       robust_minus_S_c_pp=float((B[:, j] - C[:, j]).mean() * 100), robust_over_S_c=f(np.arange(len(rows_b))), robust_over_S_c_ci=_ci(boot, f))
    return out


def per_match_section(R, rows, rows_b, ep=None):
    """Match by match, the mean danger under the test draws of real movement (staying put, S, the static plan that does not peek S_c,
    the robust plan) and after the reaction within 3.5 m (staying put, S, the robust plan), with the robust plan minus each static plan
    in points, for the figure that shows both tests by match. ep as in real_movement_section."""
    if ep is None:
        f = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
        if not f.exists():
            return None
        ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}
    if any((q['match'], q['event_id']) not in ep for q in rows_b):
        return None
    k35 = TRUE_RADII.index(3.5)
    out = {}
    for m in sorted({q['match'] for q in rows}):
        qs = [q for q in rows_b if q['match'] == m]
        T = {p: np.array([ep[(q['match'], q['event_id'])]['test'][p] for q in qs]) for p in ('stay', 'S', 'S_c')}
        T['robust'] = np.array([q['test_robust'] for q in qs])
        A = {p: np.array([q['by_radius'][p][k35] for q in qs]) for p in ('stay', 'S')}
        A['robust'] = np.array([q['by_radius']['Ua'][k35] for q in qs])
        rm = {p: float(v.mean()) for p, v in T.items()}
        rm.update(robust_minus_S_pp=float((T['robust'] - T['S']).mean() * 100), robust_minus_S_c_pp=float((T['robust'] - T['S_c']).mean() * 100))
        ad = {p: float(v.mean()) for p, v in A.items()}
        ad.update(robust_minus_S_pp=float((A['robust'] - A['S']).mean() * 100))
        out[str(m)] = dict(n_passes=len(qs), real_movement=rm, reaction_3_5=ad)
    return out


def presser_section(R, rows, rows_b):
    """Does a plan pull away the moved defender who stood nearest the ball? For every pass, of the moved defenders the one nearest the
    ball at the actual positions is pulled by a plan when his spot under it is more than 0.5 m further from the ball than where he
    stood. The passes are split by whether the static plan pulls him, whether the robust plan does, and whether neither does; in each
    group, the share worse than staying put after the reaction within 3.5 m and 0.875 m, how much more danger the robust plan removes
    than the static plan (match bootstrap, seed 7), and the static plan minus the robust plan under the test draws of real movement."""
    f = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
    if not f.exists():
        return None
    ep = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}
    pullS, pullB = presser_flags(R, rows)
    k_ = [(q['match'], q['event_id']) for q in rows]
    return presser_core(rows, rows_b, pullS, pullB, np.array([ep[k]['test']['S'] for k in k_]))


def presser_flags(R, rows):
    """For every pass, whether the static plan and the robust plan pull away the moved defender nearest the ball (presser_section)."""
    ball = {(r['match'], r['event_id']): r['ball'] for r in map(json.loads, open(R / 'passes.jsonl'))}
    Bs = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl'))}
    pullS, pullB = [], []
    for q in rows:
        k = (q['match'], q['event_id'])
        b = ball[k]; dist = lambda p: math.hypot(p[0] - b[0], p[1] - b[1])
        i = min(range(len(q['defs'])), key=lambda j: dist(q['defs'][j]['act']))
        d0 = dist(q['defs'][i]['act'])
        pullS.append(dist(q['defs'][i]['S']) > d0 + 0.5); pullB.append(dist(Bs[k][i]) > d0 + 0.5)
    return np.array(pullS), np.array(pullB)


def presser_core(rows, rows_b, pullS, pullB, tS):
    """presser_section from the two flags and the static plan's test-draw values (acup.verify gives them from the table)."""
    k_ = [(q['match'], q['event_id']) for q in rows]
    j35, j09 = TRUE_RADII.index(3.5), TRUE_RADII.index(0.875)
    st = np.array([q['by_radius']['stay'] for q in rows]); S = np.array([q['by_radius']['S'] for q in rows]); B = np.array([q['by_radius']['Ua'] for q in rows_b])
    tB = np.array([q['test_robust'] for q in rows_b])
    match = np.array([k[0] for k in k_])
    out = dict(n_passes=len(rows), rule='the moved defender nearest the ball at the actual positions, more than 0.5 m further from it under the plan',
               static_pulls=int(pullS.sum()), robust_pulls=int(pullB.sum()), neither_pulls=int((~pullS & ~pullB).sum()),
               backfires_3_5=int((S[:, j35] > st[:, j35] + 1e-9).sum()), backfires_3_5_static_pulls=int(((S[:, j35] > st[:, j35] + 1e-9) & pullS).sum()), groups={})
    for name, m in (('neither_pulls', ~pullS & ~pullB), ('static_pulls', pullS), ('static_does_not_pull', ~pullS)):
        ix0 = np.where(m)[0]
        boot = [ix0[b] for b in _boot_idx(match[ix0], seed=7)]
        e = dict(n=int(m.sum()))
        for lab, j in (('r3_5', j35), ('r0_875', j09)):
            f1 = lambda ix, j=j: float((st[ix, j] - B[ix, j]).mean() / (st[ix, j] - S[ix, j]).mean() - 1)
            e[lab] = dict(S_worse=float(np.mean(S[ix0, j] > st[ix0, j] + 1e-9)), robust_worse=float(np.mean(B[ix0, j] > st[ix0, j] + 1e-9)),
                          robust_over_S=f1(ix0), robust_over_S_ci=_ci(boot, f1))
        e['real_movement'] = dict(S_minus_robust_pp=float((tS[ix0] - tB[ix0]).mean() * 100))
        out['groups'][name] = e
    return out


def radius_section(R, rows, extra=True):
    """The four plans at every true radius (judged), from results/engine, plus the weighted Ua (one pass in five). With rows from
    robust_rows the slot Ua holds the robust plan, and extra=False leaves out the weighted Ua, which belongs to the reaction-only plan."""
    names = ('stay', 'S', 'R', 'Ua')
    X = {n: np.array([q['by_radius'][n] for q in rows]) for n in names}
    match = np.array([q['match'] for q in rows]); boot = _boot_idx(match, seed=7)
    out = dict(true_radii=list(TRUE_RADII), radii={})
    for j, rd in enumerate(TRUE_RADII):
        st = X['stay'][:, j]
        e = {n: float(X[n][:, j].mean()) for n in names}
        for p in ('R', 'Ua'):
            f = lambda ix, p=p: float((st[ix] - X[p][ix, j]).mean() / (st[ix] - X['S'][ix, j]).mean() - 1)
            e[p + '_over_S'] = f(np.arange(len(rows))); e[p + '_over_S_ci'] = _ci(boot, f)
        g = lambda ix: float((X['Ua'][ix, j] - X['R'][ix, j]).mean() * 100)
        e['Ua_minus_R_pp'] = g(np.arange(len(rows))); e['Ua_minus_R_pp_ci'] = _ci(boot, g)
        for p in ('S', 'R', 'Ua'):
            e[p + '_worse'] = float(np.mean(X[p][:, j] - st > 1e-9))
            e[p + '_worse_1pp'] = float(np.mean(X[p][:, j] - st >= 0.01 - 1e-12))   # worse by a point or more
            e[p + '_minus_S_pp'] = float((X[p][:, j] - X['S'][:, j]).mean() * 100)   # absolute gap to the static plan, points
            gap = (X[p][:, j] - st)[X[p][:, j] - st > 1e-9] * 100
            e[p + '_backfire_gap_pp'] = dict(n=int(len(gap)), median=float(np.median(gap)) if len(gap) else 0.0, mean=float(gap.mean()) if len(gap) else 0.0,
                                             p90=float(np.percentile(gap, 90)) if len(gap) else 0.0)
        ms = sorted(set(match.tolist()))
        e['matches_Ua_below_S'] = int(sum(X['Ua'][match == m, j].mean() < X['S'][match == m, j].mean() for m in ms))
        e['matches_Ua_below_R'] = int(sum(X['Ua'][match == m, j].mean() < X['R'][match == m, j].mean() for m in ms))
        out['radii'][f'{rd:g}'] = e
    means = {p: np.array([out['radii'][f'{rd:g}'][p] for rd in TRUE_RADII]) for p in ('S', 'R', 'Ua')}
    best = np.min(np.stack(list(means.values())), 0)
    out['max_shortfall_pp'] = {p: float(np.max(means[p] - best) * 100) for p in means}
    k = [TRUE_RADII.index(x) for x in (0.0, 0.875, 1.75, 3.5)]
    out['data_weights'] = list(DATA_WEIGHTS)
    out['data_weighted'] = {p: float(sum(w * out['radii'][f'{TRUE_RADII[i]:g}'][p] for w, i in zip(DATA_WEIGHTS, k))) for p in names}
    for p in ('S', 'R', 'Ua'):   # the shares worse than staying put, averaged over the radii with the data weights
        for t in ('_worse', '_worse_1pp'):
            out['data_weighted'][p + t] = float(sum(w * out['radii'][f'{TRUE_RADII[i]:g}'][p + t] for w, i in zip(DATA_WEIGHTS, k)))
    # how often a search stopped at its round cap (refinement still moving someone), from results/engine
    out['cap_hits'] = {c: int(sum(int(q.get(c, 0)) for q in rows)) for c in ('S_cap', 'R_cap', 'Ua_cap', 'reply_cap')}
    wv = {p: sum(w * X[p][:, i] for w, i in zip(DATA_WEIGHTS, k)) for p in names}   # each pass's expected danger under the data weights
    for p in ('R', 'Ua'):
        f = lambda ix, p=p: float((wv['stay'][ix] - wv[p][ix]).mean() / (wv['stay'][ix] - wv['S'][ix]).mean() - 1)
        out['data_weighted'][p + '_over_S'] = f(np.arange(len(rows))); out['data_weighted'][p + '_over_S_ci'] = _ci(boot, f)
    wd = _load(R / 'converged' / 'reach_uncertainty_wdata' / 'summary_fine_div28.json') if extra else None
    eq = _load(R / 'converged' / 'reach_uncertainty' / 'summary_fine_div28.json') if extra else None
    if extra and wd and eq:
        out['weighted_fifth'] = {r: dict(Ua=v['mean']['Ua'], Ua_equal=eq['max']['radii'][r]['mean']['Ua'], Ua_over_S=v['Ua_over_S'], Ua_over_S_ci=v['Ua_over_S_ci'],
                                         Ua_minus_R_pp=v['Ua_minus_R_pp'], Ua_worse=v['worse_than_stay']['Ua'], n_passes=wd['max']['n_passes'])
                                 for r, v in wd['max']['radii'].items()}
    return out


def setting_row(d, du):
    """One robustness setting from its judge summaries (max judge): S and R on its sample, Ua on one pass in ten."""
    s, su = _load(d / 'summary_fine_div28.json'), _load(du / 'summary_fine_div28.json') if du else None
    if s is None:
        return None
    m = s['max']
    e = dict(n_passes=m['n_passes'], stay=m['BR0'], S=m['BR_S'], R=m['BR_R'], R_over_S=m['robust_over_static'] - 1,
             R_over_S_ci=[c - 1 for c in m['robust_over_static_ci']], S_worse=m['S_worse_than_stay'], R_worse=m['R_worse_than_stay'],
             backfire_ci=m['backfire_ci'])
    if su:
        u = su['max']
        # the setting's own radius, 3.5 m unless a reach setting (whose Ua run is judged only at 0 and its radius)
        key = '3.5' if '3.5' in u['radii'] else [k for k in u['radii'] if k != '0'][-1]
        own = u['radii'][key]
        e['ua'] = dict(n_passes=u['n_passes'], radius=float(key), stay=own['mean']['stay'], S=own['mean']['S'], R=own['mean']['R'],
                       Ua=own['mean']['Ua'], Ua_over_S=own['Ua_over_S'], Ua_over_S_ci=own['Ua_over_S_ci'], R_over_S=own['R_over_S'],
                       Ua_minus_R_pp=own['Ua_minus_R_pp'], Ua_minus_R_pp_ci=own['Ua_minus_R_pp_ci'], Ua_worse=own['worse_than_stay']['Ua'],
                       S_worse=own['worse_than_stay']['S'], R_worse=own['worse_than_stay']['R'])
    return e


def settings_section(R, names, prefix=''):
    out = {}
    for n in names:
        d = R / 'converged' / 'robust' / f'{prefix}{n}'
        du = R / 'converged' / 'robust' / f'{prefix}{n}_ua'
        e = setting_row(d, du if du.exists() else None)
        if e:
            out[n] = e
    return out


def _gpct(v, ci=None, d=0):
    s = f'{100 * v:+.{d}f}%'
    return s if ci is None else f'{s} [{100 * ci[0]:+.{d}f}, {100 * ci[1]:+.{d}f}]'


def settings_md(T, title, note):
    out = [f'## {title}', '', note, '',
           '| Setting | Passes | Staying put, S, R | R removes beyond S | S worse than staying put | Passes (Ua) | Staying put, S, R, Ua (Ua sample) | Ua removes beyond S | Ua minus R (points) | Ua worse than staying put |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for n, e in T.items():
        u = e.get('ua')
        us = (f"{u['n_passes']} | {100 * u['stay']:.1f}, {100 * u['S']:.1f}, {100 * u['R']:.1f}, {100 * u['Ua']:.1f} | {_gpct(u['Ua_over_S'], u['Ua_over_S_ci'])} | "
              f"{u['Ua_minus_R_pp']:+.2f} [{u['Ua_minus_R_pp_ci'][0]:+.2f}, {u['Ua_minus_R_pp_ci'][1]:+.2f}] | {_pct(u['Ua_worse'])}") if u else 'not computed | | | |'
        out.append(f"| {_label(n)} | {e['n_passes']} | {100 * e['stay']:.1f}, {100 * e['S']:.1f}, {100 * e['R']:.1f} | {_gpct(e['R_over_S'], e['R_over_S_ci'])} | "
                   f"{_pct(e['S_worse'])} | {us} |")
    return out


DET_PLANS = ('stay', 'S', 'Ua', 'E', 'B')
DET_READS = (('r0.875', 1), ('r3.5', 4), ('real_movement', None))   # the place in TRUE_RADII, None for the test draws of real movement


def detected_arrays(R):
    """Per-pass values for detected_blend, in the order of results/engine. D is the run with only the players detected at release
    moving (results/robust/detected_robust/per_pass.jsonl, acup.detected_robust); M the main results on the same passes (staying put,
    S and Ua from results/engine, E and the test draws from acup.expected_plan, B from acup.blend_plan lam 0.5, as acup.verify's
    table). None when acup.detected_robust was not run."""
    f = R / 'robust' / 'detected_robust' / 'per_pass.jsonl'
    if not f.exists():
        return None
    det = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}   # the last line of a pass counts, as multistart.read_done
    eng = [e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl')) if (e['match'], e['event_id']) in det]
    assert len(eng) == len(det), 'every pass of acup.detected_robust must be in results/engine'
    EP = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'expected_plan' / 'per_pass.jsonl'))}
    B = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / 'per_pass_lam0.5.jsonl'))}
    keys = [(e['match'], e['event_id']) for e in eng]
    D, M = {}, {}
    for name, j in DET_READS:
        if j is None:
            D[name] = {p: np.array([det[k]['test'][p] for k in keys]) for p in DET_PLANS}
            M[name] = {p: np.array([B[k]['test'] if p == 'B' else EP[k]['test'][p] for k in keys]) for p in DET_PLANS}
        else:
            D[name] = {p: np.array([det[k]['by_radius'][p][j] for k in keys]) for p in DET_PLANS}
            M[name] = {p: np.array([B[k]['by_radius'][j] if p == 'B' else EP[k]['E_by_radius'][j] if p == 'E' else e['by_radius'][p][j]
                                    for k, e in zip(keys, eng)]) for p in DET_PLANS}
    return np.array([e['match'] for e in eng]), D, M


def detected_blend(match, D, M):
    """The plans when only the players detected at release move, beside the main results on the same passes. D and M map each read
    to {plan: values per pass}. Per read the mean danger of each plan, the share worse than staying put (by more than 1e-9), how much
    more danger the robust plan removes than S (B_over_S, as acup.detected_robust.summary) with its interval (match bootstrap, seed 7),
    the same for the main results (main.*), and B_over_S minus the main one with the same resamples (paired)."""
    boot = _boot_idx(match, seed=7); every = np.arange(len(match))
    out = dict(n_passes=len(match), n_matches=len(set(match.tolist())))

    def one(X):
        e = {p: float(X[p].mean()) for p in DET_PLANS}
        e.update({f'{p}_worse': float(np.mean(X[p] > X['stay'] + 1e-9)) for p in DET_PLANS[1:]})
        f = lambda ix: float((X['stay'][ix] - X['B'][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)   # noqa: E731
        e['B_over_S'] = f(every); e['B_over_S_ci'] = _ci(boot, f)
        return e, f
    for name in D:
        e, fd = one(D[name]); m, fm = one(M[name])
        g = lambda ix, fd=fd, fm=fm: fd(ix) - fm(ix)   # noqa: E731
        out[name] = dict(e, main=m, B_over_S_minus_main=g(every), B_over_S_minus_main_ci=_ci(boot, g))
    return out


def detected_md(d):
    out = ['### Move detected players only, the robust plan', '',
           f"On the {d['n_passes']} passes of the setting above, the reaction-only plan, the plan made for real movement (E) and the robust plan (lam 0.5) "
           'were searched with only the defenders and receivers the camera saw at release moving, from the same starts, with the same draws of real '
           'movement and the same judge as the main results (acup.detected_robust). The main results on the same passes are beside them. "Beyond S" is '
           'how much more danger the robust plan removes than the static plan; the difference uses the same resamples.', '',
           '| Reading | Staying put (danger, %) | S worse | Ua worse | E worse | robust plan worse | robust plan beyond S | main results, same passes: S worse, robust plan worse, beyond S | difference (points) |',
           '|---|---|---|---|---|---|---|---|---|']
    lab = {'r0.875': 'reaction within 0.875 m', 'r3.5': 'reaction within 3.5 m', 'real_movement': 'real movement (test draws)'}
    for name, _ in DET_READS:
        e, m = d[name], d[name]['main']
        out.append(f"| {lab[name]} | {100 * e['stay']:.1f} | {_pct(e['S_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} | {_pct(e['E_worse'], d=2)} | "
                   f"{_pct(e['B_worse'], d=2)} | {_gpct(e['B_over_S'], e['B_over_S_ci'], d=1)} | {_pct(m['S_worse'], d=2)}, {_pct(m['B_worse'], d=2)}, "
                   f"{_gpct(m['B_over_S'], m['B_over_S_ci'], d=1)} | {100 * e['B_over_S_minus_main']:+.1f} [{100 * e['B_over_S_minus_main_ci'][0]:+.1f}, "
                   f"{100 * e['B_over_S_minus_main_ci'][1]:+.1f}] |")
    return out



V0S_PLANS = ('stay', 'S', 'S_v0', 'E_v0', 'B', 'B_v0')   # acup.moved_v0_search; S and B are the stored spots, the _v0 plans searched again
V0S_SPEEDS = (2, 4)   # m/s at release, the runners (acup.moved_v0_search.SPEEDS)


def v0s_counts(q):
    """One pass of acup.moved_v0_search. Its defenders, those running at release (at least 2 and 4 m/s), and for each plan those it
    leaves where they stood, among all and among the runners; counts, so the shares add up over passes."""
    sp = np.array(q['speed'])
    c = dict(n_def=int(len(sp)), **{f'n_run{t}': int((sp >= t).sum()) for t in V0S_SPEEDS})
    for p in V0S_PLANS[1:]:
        still = ~np.array(q['moved'][p], bool)
        c[f'{p}_still'] = int(still.sum())
        c.update({f'{p}_still_run{t}': int((still & (sp >= t)).sum()) for t in V0S_SPEEDS})
    return c


def v0s_arrays(R):
    """Per-pass values for v0s_core, in the order of results/engine, from results/robust/moved_v0_search/per_pass.jsonl
    (acup.moved_v0_search). X maps each read (DET_READS) to {plan: values per pass}, every plan judged with each moved defender
    standing still; C holds the counts of v0s_counts per pass. None when acup.moved_v0_search was not run."""
    f = R / 'robust' / 'moved_v0_search' / 'per_pass.jsonl'
    if not f.exists():
        return None
    V = {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}   # the last line of a pass counts, as multistart.read_done
    eng = [e for e in map(json.loads, open(R / 'engine' / 'engine_passes.jsonl')) if (e['match'], e['event_id']) in V]
    assert len(eng) == len(V), 'every pass of acup.moved_v0_search must be in results/engine'
    qs = [V[(e['match'], e['event_id'])] for e in eng]
    X = {name: {p: np.array([q['test'][p] if j is None else q['by_radius'][p][j] for q in qs]) for p in V0S_PLANS} for name, j in DET_READS}
    cs = [v0s_counts(q) for q in qs]
    return np.array([e['match'] for e in eng]), X, {k: np.array([c[k] for c in cs]) for k in cs[0]}


def v0s_core(match, X, C):
    """The static and robust plans searched again with every moved defender standing still (acup.moved_v0_search), beside the stored
    spots judged with the same rule. Per read the mean danger of each plan, the share of passes worse than staying put (by more than
    1e-9, and by a point or more as acup.moved_v0), the change in that share from the stored spots to the new search (paired), and how
    much more danger the robust plan removes than S (B_over_S for the stored spots, B_v0_over_S_v0 for the new search, as
    acup.moved_v0_search.summary), with intervals over the same match resamples (seed 7). Then, among the defenders running at release
    (2 and 4 m/s or faster) and the slower ones, the share each plan leaves where they stood."""
    boot = _boot_idx(match, seed=7); every = np.arange(len(match))
    out = dict(n_passes=len(match), n_matches=len(set(match.tolist())))
    for name, Xr in X.items():
        st = Xr['stay']
        e = {p: float(Xr[p].mean()) for p in V0S_PLANS}
        for p in V0S_PLANS[1:]:
            e[f'{p}_worse'] = float(np.mean(Xr[p] > st + 1e-9)); e[f'{p}_worse_1pp'] = float(np.mean(Xr[p] >= st + 0.01))
        for a, b in (('S_v0', 'S'), ('B_v0', 'B')):
            f = lambda ix, a=a, b=b, Xr=Xr, st=st: float(np.mean(Xr[a][ix] > st[ix] + 1e-9) - np.mean(Xr[b][ix] > st[ix] + 1e-9))   # noqa: E731
            e[f'{a}_minus_{b}_worse'] = f(every); e[f'{a}_minus_{b}_worse_ci'] = _ci(boot, f)
        for b, a in (('B', 'S'), ('B_v0', 'S_v0')):
            f = lambda ix, a=a, b=b, Xr=Xr, st=st: float((st[ix] - Xr[b][ix]).mean() / (st[ix] - Xr[a][ix]).mean() - 1)   # noqa: E731
            e[f'{b}_over_{a}'] = f(every); e[f'{b}_over_{a}_ci'] = _ci(boot, f)
        out[name] = e
    n = int(C['n_def'].sum())
    out['defenders'] = dict(n=n)
    for t in V0S_SPEEDS:
        nr = int(C[f'n_run{t}'].sum())
        g = dict(n=nr)
        for p in V0S_PLANS[1:]:
            sr, sa = int(C[f'{p}_still_run{t}'].sum()), int(C[f'{p}_still'].sum())
            g[f'{p}_unmoved'] = sr / nr if nr else None
            g[f'{p}_unmoved_slower'] = (sa - sr) / (n - nr) if n > nr else None
        out['defenders'][f'speed_ge_{t}'] = g
    return out


def v0s_md(d):
    lab = {'r0.875': 'reaction within 0.875 m', 'r3.5': 'reaction within 3.5 m', 'real_movement': 'real movement (test draws)'}
    chg = lambda e, k: f"{100 * e[k]:+.2f} [{100 * e[k + '_ci'][0]:+.2f}, {100 * e[k + '_ci'][1]:+.2f}]"   # noqa: E731
    out = ['### Moved defenders standing still, searched again', '',
           f"On the same {d['n_passes']} passes the static plan, the plan made for real movement (E) and the robust plan (lam 0.5) were searched again "
           'with every moved defender standing still at his new spot (his own velocity back only on his own spot), from the same starts and with the '
           'same grids and draws, and judged with the same rule (acup.moved_v0_search). "Stored" is the stored spots judged with that rule. A change is '
           'the new search minus the stored spots on the same passes, in points, with its interval over the same match resamples.', '',
           '| Reading | Staying put (danger, %) | S worse, stored | S worse, searched again | change | robust plan worse, stored | robust plan worse, searched again | change | E worse, searched again | robust plan beyond S, stored | searched again |',
           '|---|---|---|---|---|---|---|---|---|---|---|']
    for name, _ in DET_READS:
        e = d[name]
        out.append(f"| {lab[name]} | {100 * e['stay']:.1f} | {_pct(e['S_worse'], d=2)} | {_pct(e['S_v0_worse'], d=2)} | {chg(e, 'S_v0_minus_S_worse')} | "
                   f"{_pct(e['B_worse'], d=2)} | {_pct(e['B_v0_worse'], d=2)} | {chg(e, 'B_v0_minus_B_worse')} | {_pct(e['E_v0_worse'], d=2)} | "
                   f"{_gpct(e['B_over_S'], e['B_over_S_ci'], d=1)} | {_gpct(e['B_v0_over_S_v0'], e['B_v0_over_S_v0_ci'], d=1)} |")
    df = d['defenders']
    out += ['', f"Of the {df['n']:,} defenders the plans may move, the share each plan leaves where he stood, among those running at release and the slower ones.", '',
            '| Speed at release | defenders | S, stored | S, searched again | E, searched again | robust plan, stored | robust plan, searched again |',
            '|---|---|---|---|---|---|---|']
    for t in V0S_SPEEDS:
        g = df[f'speed_ge_{t}']
        out.append(f"| {t} m/s or more | {g['n']:,} | " + ' | '.join(_pct(g[f'{p}_unmoved'], d=2) for p in V0S_PLANS[1:]) + ' |')
        out.append(f"| under {t} m/s | {df['n'] - g['n']:,} | " + ' | '.join(_pct(g[f'{p}_unmoved_slower'], d=2) for p in V0S_PLANS[1:]) + ' |')
    return out

def public_names(text):
    """The tables use the names readers see. S is the static plan, R the fixed-reach plan, Ua the reaction-only plan; the robust plan
    (recommended) is written out where it appears. numbers.json keeps the short internal names."""
    import re
    for short, name in (('Ua', 'reaction-only plan'), ('R', 'fixed-reach plan'), ('S', 'static plan')):
        text = re.sub(rf'(?<![A-Za-z_./-]){short}(?![A-Za-z_/-])(?!\.[A-Za-z0-9])', name, text)
    return re.sub(r'(^|\. )(static|fixed-reach|robust|reaction-only) plan', lambda m: f'{m.group(1)}The {m.group(2)} plan', text, flags=re.M)   # a sentence that starts with a plan name


def main(argv=None):
    global DATA_WEIGHTS
    R = Path(argv[0] if argv else 'results')
    DATA_WEIGHTS = load_weights(R)   # from this results folder (acup.deviation_weights), not the default one
    E = R / 'evidence'; E.mkdir(parents=True, exist_ok=True)
    num, md = {}, ['# Evidence tables', '',
                   'Converged search (defence 2 m grid plus 0.25 m refinement, attack 0.5 m grid plus refinement). After the reaction every value is judged by the larger of '
                   'the solver reaction and the reaction on a grid of step rad / 28, the tighter lower bound on the attack\'s best reaction; the solver\'s own reaction is a side note. '
                   'Levels are the danger in percent, the chance that the next pass reaches a receiver from whose spot a shot follows within 10 seconds after his possession ends (SkillCorner\'s lead_to_shot). Intervals resample the 20 matches 2000 times.', '']
    fit = fit_section(R) if (R / 'fit' / 'full').exists() else None
    if fit:
        num.update({f'fit_refit_identical_{k.split(".")[0]}': v for k, v in fit['refit_identical'].items()})
        num.update(_flat('fit.lomo_success', fit['lomo_success']))
        names = dict(lane='success model with the lane term (used)', nolane='without the lane term', distance='distance only (no pitch control)')
        md += ['## Pass success left one match out', '',
               'Each match predicted by the parameters fitted on the other 19, pooled (`acup.fit`, `results/fit/lomo_metrics.json`). '
               'Distance only is a logistic regression on pass distance, its forward part and distance squared.', '',
               '| model | AUC, final-third passes | AUC, all passes | log loss, final third | log loss, all |', '|---|---|---|---|---|']
        for k in ('lane', 'nolane', 'distance'):
            v = fit['lomo_success'].get(k)
            if v:
                md.append(f"| {names[k]} | {v['attacking_third']['auc']:.3f} (n {v['attacking_third']['n']}) | {v['all']['auc']:.3f} (n {v['all']['n']}) | "
                          f"{v['attacking_third']['logloss']:.3f} | {v['all']['logloss']:.3f} |")
        md.append('')
    main, rows = main_section(R)
    num.update(_flat('main_reaction_only', main))
    rows_b = robust_rows(R, rows)
    hl = None
    if rows_b is not None:   # the robust plan (lam 0.5) in the main and radius groups; the reaction-only plan keeps its keys under *_reaction_only
        main_b, _ = main_section(R, rows_b, judges=(('judged', ''),))
        num.update(robust_names(_flat('main', main_b)))
        jb = main_b['judged']
        rad_b = radius_section(R, rows_b, extra=False)
        vr = versus_reaction_only(rows, rows_b)
        for rk, e in vr['radii'].items():
            rad_b['radii'][rk].update(e)
        rad_b['data_weighted'].update(vr['data_weighted'])
        rad_b['lam'] = LAM
        num.update(robust_names(_flat('radius', rad_b)))
        bms0 = blend_multistart_section(R, rows, LAM)
        rmv = real_movement_section(R, rows_b)
        cp = lambda e, ks: {k: e[k] for k in ks}
        ks = ('stay', 'S', 'R', 'Ua', 'Ua_over_S', 'Ua_over_S_ci', 'Ua_worse', 'Ua_worse_1pp', 'S_worse', 'S_worse_1pp', 'robust_minus_reaction_only_pp', 'robust_minus_reaction_only_pp_ci')
        hl = dict(lam=LAM, n_passes=len(rows_b), stored=dict(radii={rk: cp(e, ks) for rk, e in rad_b['radii'].items()},
                                                            data_weighted=cp(rad_b['data_weighted'], ('stay', 'S', 'Ua', 'Ua_over_S', 'Ua_over_S_ci', 'Ua_worse', 'Ua_worse_1pp', 'S_worse', 'S_worse_1pp'))))
        if bms0:   # each plan's search started again from the other plans' spots where those beat it on its own objective
            ren = lambda e: {k.replace('B', 'Ua', 1) if k.startswith('B') else k: v for k, v in e.items() if not k.endswith('stored') and 'stored' not in k}
            hl['symmetric'] = dict(radii={rk: ren(e) for rk, e in bms0['radii'].items()}, data_weighted=ren(bms0['data_weighted']),
                                   n_robust_changed=bms0['n_blend_changed'], n_static_changed_by_its_multistart=bms0['n_static_multistart_changed'],
                                   n_static_changed_from_robust=bms0['n_static_from_blend_changed'])
        if rmv:
            hl['real_movement'] = rmv
        from .cases import FEATURED
        FM, FE = FEATURED[0]
        fb = next((q for q in rows_b if q['match'] == FM and q['event_id'] == FE), None)
        if fb:   # the featured pass under the robust plan (keys featured_robust.*, by_radius at 0, 0.875, 1.75, 2.5, 3.5, 5.25 m)
            num.update(_flat('featured_robust', dict(match=FM, event_id=FE, still=fb['by_radius']['Ua'][0], reaction_0_875=fb['by_radius']['Ua'][TRUE_RADII.index(0.875)],
                                                     reaction_3_5=fb['by_radius']['Ua'][TRUE_RADII.index(3.5)],
                                                     by_radius=list(fb['by_radius']['Ua']), test=fb['test_robust'])))
        ps = presser_section(R, rows, rows_b)
        if ps:   # the nearest defender to the ball pulled away or not (keys presser.*)
            num.update(_flat('presser', ps))
        pm = per_match_section(R, rows, rows_b)
        if pm:   # match by match under both tests (keys per_match.<match>.*)
            num.update(_flat('per_match', pm))
        fe = R / 'robust' / 'expected_plan' / 'per_pass.jsonl'
        if fe.exists():   # the run-aimed static plan under the reaction, against the robust plan (keys radius_vs_S_c.*)
            epc = {(q['match'], q['event_id']): q['S_c_by_radius'] for q in map(json.loads, open(fe))}
            if all((q['match'], q['event_id']) in epc for q in rows_b):
                num.update(_flat('radius_vs_S_c', versus_S_c(rows_b, [epc[(q['match'], q['event_id'])] for q in rows_b])))
        num.update(robust_names(_flat('headline', hl)))
        md += ['## Headline, the robust plan', '',
               f"The robust plan minimises half the mean danger over 20 draws of real movement (each reacting receiver at the centre of his run plus a real "
               f"deviation from another pass of the same match) plus half the mean danger after the solver's reactions within 0.875, 1.75 and 3.5 m (acup.blend_plan, lam {LAM:g}). "
               f"Every pass ({len(rows_b)}), judged by the larger of the two reactions. Stored spots, and every plan's search started again from the other plans' spots where those "
               'score better on its own objective (symmetric).', '',
               '| True radius | robust plan removes beyond S, stored | symmetric | robust plan worse than staying put, stored | by a point | symmetric | S worse, stored | symmetric |',
               '|---|---|---|---|---|---|---|---|']
        for rk in [f'{r:g}' for r in TRUE_RADII]:
            e = rad_b['radii'][rk]; y = (hl.get('symmetric') or {}).get('radii', {}).get(rk)
            md.append(f"| {rk} m | {_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {_gpct(y['Ua_over_S'], y['Ua_over_S_ci']) if y else '-'} | {_pct(e['Ua_worse'], d=2)} | "
                      f"{_pct(e['Ua_worse_1pp'], d=2)} | {_pct(y['Ua_worse'], d=2) if y else '-'} | {_pct(e['S_worse'])} | {_pct(y['S_worse']) if y else '-'} |")
        dwb = rad_b['data_weighted']; dws = (hl.get('symmetric') or {}).get('data_weighted')
        md += ['', f"Weighted by how far real receivers change course, the robust plan removes {_gpct(dwb['Ua_over_S'], dwb['Ua_over_S_ci'])} beyond S with the stored spots"
               + (f" and {_gpct(dws['Ua_over_S'], dws['Ua_over_S_ci'])} symmetric" if dws else '') + f"; it ends worse than staying put in {_pct(dwb['Ua_worse'], d=2)} "
               f"({_pct(dwb['Ua_worse_1pp'], d=2)} by a point or more)."]
        if rmv:
            md += ['', f"Under the test draws of real movement (draws apart from the planning draws) the mean danger is {100 * rmv['stay']:.2f} staying put, "
                   f"{100 * rmv['S_c']:.2f} for the static plan that does not peek (S_c), {100 * rmv['reaction_only']:.2f} for the reaction-only plan and {100 * rmv['robust']:.2f} for the robust plan "
                   f"({rmv['robust_minus_S_c_pp']:+.2f} points against S_c [{rmv['robust_minus_S_c_pp_ci'][0]:+.2f}, {rmv['robust_minus_S_c_pp_ci'][1]:+.2f}], below it in "
                   f"{rmv['matches_robust_below_S_c']} of 20 matches; the reaction-only plan is below S_c in {rmv['matches_reaction_only_below_S_c']})."]
        md += ['', '## Main result, every final-third pass', '',
               '| Passes | Staying put | S | R | robust plan | R removes beyond S | robust plan removes beyond S | robust plan minus R (points) | S worse than staying put | R worse | robust plan worse |',
               '|---|---|---|---|---|---|---|---|---|---|---|',
               f"| {jb['n_passes']} | {100 * jb['stay']:.2f} | {100 * jb['S']:.2f} | {100 * jb['R']:.2f} | {100 * jb['Ua']:.2f} | {_gpct(jb['R_over_S'], jb['R_over_S_ci'])} | "
               f"{_gpct(jb['Ua_over_S'], jb['Ua_over_S_ci'])} | {jb['Ua_minus_R_pp']:+.2f} [{jb['Ua_minus_R_pp_ci'][0]:+.2f}, {jb['Ua_minus_R_pp_ci'][1]:+.2f}] | "
               f"{_pct(jb['S_worse'], *(jb['S_worse_ci'] or (None, None)))} ({jb['S_worse_n']}) | {_pct(jb['R_worse'], d=2)} ({jb['R_worse_n']}) | {_pct(jb['Ua_worse'], d=2)} ({jb['Ua_worse_n']}) |",
               '', f"With the attack standing still the robust plan's mean danger is {100 * main_b['D']['D_Ua']:.2f}.", '']
    j, o = main['judged'], main['own']
    md += ['## The reaction-only plan, every final-third pass', '',
           'Ua minimises the plain mean over the attack standing still and the reactions within 0.875, 1.75 '
           'and 3.5 m (results/engine). It is kept for comparison.', '', '| Judge | Passes | Staying put | S | R | Ua | R removes beyond S | Ua removes beyond S | Ua minus R (points) | S worse than staying put | R worse | Ua worse |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for name, e in (('Larger of the two reactions', j), ('Solver reaction only', o)):
        md.append(f"| {name} | {e['n_passes']} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['R_over_S'], e['R_over_S_ci'])} | "
                  f"{_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {e['Ua_minus_R_pp']:+.2f} [{e['Ua_minus_R_pp_ci'][0]:+.2f}, {e['Ua_minus_R_pp_ci'][1]:+.2f}] | "
                  f"{_pct(e['S_worse'], *(e['S_worse_ci'] or (None, None)))} ({e['S_worse_n']}) | {_pct(e['R_worse'], d=2)} ({e['R_worse_n']}) | {_pct(e['Ua_worse'], d=2)} ({e['Ua_worse_n']}) |")
    md += ['', f"With the attack standing still the mean danger is {100 * main['D']['D0']:.2f} at the actual positions, {100 * main['D']['D_S']:.2f} under S, "
           f"{100 * main['D']['D_R']:.2f} under R and {100 * main['D']['D_Ua']:.2f} under Ua.", '']
    rad = radius_section(R, rows)
    num.update(_flat('radius_reaction_only', rad))
    if rows_b is not None:
        md += ['## The plans against true attacker radii (every pass, judged)', '',
               '| True radius | Staying put | S | R | robust plan | Ua | robust plan removes beyond S | robust plan minus Ua (points) | S, R, robust plan worse than staying put | by a point | Matches robust plan below S, R, Ua |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for rd in TRUE_RADII:
            e = rad_b['radii'][f'{rd:g}']
            md.append(f"| {RADIUS_LABEL[rd]} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {100 * e['reaction_only']:.2f} | "
                      f"{_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {e['robust_minus_reaction_only_pp']:+.3f} [{e['robust_minus_reaction_only_pp_ci'][0]:+.3f}, {e['robust_minus_reaction_only_pp_ci'][1]:+.3f}] | "
                      f"{_pct(e['S_worse'])}, {_pct(e['R_worse'], d=2)}, {_pct(e['Ua_worse'], d=2)} | {_pct(e['S_worse_1pp'], d=2)}, {_pct(e['R_worse_1pp'], d=2)}, {_pct(e['Ua_worse_1pp'], d=2)} | "
                      f"{e['matches_Ua_below_S']}, {e['matches_Ua_below_R']}, {e['matches_robust_below_reaction_only']} of 20 |")
        dwb = rad_b['data_weighted']
        md += ['', f"Weighted by the receivers' real deviation (weights {', '.join(f'{w:.3f}' for w in DATA_WEIGHTS)} for 0, 0.875, 1.75 and 3.5 m, rounded to three decimals as in every weighted number), staying put {100 * dwb['stay']:.2f}, "
               f"S {100 * dwb['S']:.2f}, R {100 * dwb['R']:.2f}, robust plan {100 * dwb['Ua']:.2f}, Ua {100 * dwb['reaction_only']:.2f}; the robust plan removes "
               f"{_gpct(dwb['Ua_over_S'], dwb['Ua_over_S_ci'])} beyond S and is {dwb['robust_minus_reaction_only_pp']:+.3f} points against Ua "
               f"[{dwb['robust_minus_reaction_only_pp_ci'][0]:+.3f}, {dwb['robust_minus_reaction_only_pp_ci'][1]:+.3f}]. Worse than staying put, averaged with the same weights, "
               f"S {_pct(dwb['S_worse'], d=2)}, R {_pct(dwb['R_worse'], d=2)}, robust plan {_pct(dwb['Ua_worse'], d=2)} (by a point or more {_pct(dwb['S_worse_1pp'], d=2)}, "
               f"{_pct(dwb['R_worse_1pp'], d=2)}, {_pct(dwb['Ua_worse_1pp'], d=2)}). Largest shortfall behind the best of S, R and the robust plan at any radius, "
               f"S {rad_b['max_shortfall_pp']['S']:.2f}, R {rad_b['max_shortfall_pp']['R']:.2f}, robust plan {rad_b['max_shortfall_pp']['Ua']:.2f} points. "
               f"The robust plan's search stopped at its round cap in {rad_b['cap_hits']['Ua_cap']} passes.", '']
    for lam_b in (0.5, 0.25):   # the blend plans on every pass, in the radius table's terms (keys radius_lam<lam>.*, none of the others change)
        brad = blend_radius_section(R, rows, lam_b)
        if brad:
            num.update(_flat(f'radius_lam{lam_b:g}', brad))
        if brad and lam_b != LAM:
            md += [f'## The blend plan lam {lam_b:g} against true attacker radii (every pass, judged, beside the radius table)', '',
                   '| True radius | Blend | Removes beyond S | Blend minus Ua (points) | Blend minus R (points) | Worse than staying put | by a point | Matches below S, Ua, R |',
                   '|---|---|---|---|---|---|---|---|']
            for rk, e in brad['radii'].items():
                md.append(f"| {rk} m | {100 * e['B']:.2f} | {_gpct(e['B_over_S'], e['B_over_S_ci'])} | {e['B_minus_Ua_pp']:+.3f} [{e['B_minus_Ua_pp_ci'][0]:+.3f}, {e['B_minus_Ua_pp_ci'][1]:+.3f}] | "
                          f"{e['B_minus_R_pp']:+.3f} | {_pct(e['B_worse'], d=2)} | {_pct(e['B_worse_1pp'], d=2)} | {e['matches_B_below_S']}, {e['matches_B_below_Ua']}, {e['matches_B_below_R']} |")
            dwb = brad['data_weighted']
            md += ['', f"Weighted by how far real receivers change course: blend {100 * dwb['B']:.2f}, removes {_gpct(dwb['B_over_S'], dwb['B_over_S_ci'])} beyond S, "
                   f"{dwb['B_minus_Ua_pp']:+.3f} [{dwb['B_minus_Ua_pp_ci'][0]:+.3f}, {dwb['B_minus_Ua_pp_ci'][1]:+.3f}] points against Ua; worse than staying put "
                   f"{_pct(dwb['B_worse'], d=2)} ({_pct(dwb['B_worse_1pp'], d=2)} by a point). Test draws of real movement, mean {100 * brad['test']['B']:.2f}.", '']
    dv = _load(R / 'engine' / 'deviation_weights.json')
    if dv:   # the weights and the band under figure 2, computed from the data (acup.deviation_weights)
        num.update(_flat('deviation', dv))
    md += ['## The reaction-only plan against true attacker radii (every pass, judged)', '',
           '| True radius | Staying put | S | R | Ua | R removes beyond S | Ua removes beyond S | Ua minus R (points) | S, R, Ua worse than staying put | Matches Ua below S, below R |',
           '|---|---|---|---|---|---|---|---|---|---|']
    for rd in TRUE_RADII:
        e = rad['radii'][f'{rd:g}']
        md.append(f"| {RADIUS_LABEL[rd]} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['R_over_S'], e['R_over_S_ci'])} | "
                  f"{_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {e['Ua_minus_R_pp']:+.2f} | {_pct(e['S_worse'])}, {_pct(e['R_worse'], d=2)}, {_pct(e['Ua_worse'], d=2)} | "
                  f"{e['matches_Ua_below_S']}, {e['matches_Ua_below_R']} of 20 |")
    md += ['', f"Largest shortfall behind the best of the three plans at any radius, in points. S {rad['max_shortfall_pp']['S']:.2f}, R {rad['max_shortfall_pp']['R']:.2f}, Ua {rad['max_shortfall_pp']['Ua']:.2f}.",
           f"Expected danger when the radius follows the receivers' real deviation from their centre one second before release (weights {', '.join(f'{w:.3f}' for w in DATA_WEIGHTS)} for 0, 0.875, 1.75 and 3.5 m, rounded to three decimals as in every weighted number). "
           f"Staying put {100 * rad['data_weighted']['stay']:.2f}, S {100 * rad['data_weighted']['S']:.2f}, R {100 * rad['data_weighted']['R']:.2f}, Ua {100 * rad['data_weighted']['Ua']:.2f}; Ua removes {_gpct(rad['data_weighted']['Ua_over_S'], rad['data_weighted']['Ua_over_S_ci'])} beyond S, R {_gpct(rad['data_weighted']['R_over_S'], rad['data_weighted']['R_over_S_ci'])}. "
           'The real deviation is how far a receiver did move, not how far he could, so it is a reading of typical play rather than of reach.', '',
           'Worse than staying put by a point or more, and the gap to the static plan in points:', '',
           '| True radius | S worse by a point | R worse by a point | Ua worse by a point | R minus S (points) | Ua minus S (points) |', '|---|---|---|---|---|---|']
    for rd in TRUE_RADII:
        e = rad['radii'][f'{rd:g}']
        md.append(f"| {RADIUS_LABEL[rd]} | {_pct(e['S_worse_1pp'], d=2)} | {_pct(e['R_worse_1pp'], d=2)} | {_pct(e['Ua_worse_1pp'], d=2)} | {e['R_minus_S_pp']:+.2f} | {e['Ua_minus_S_pp']:+.2f} |")
    dw, g35 = rad['data_weighted'], rad['radii']['3.5']['S_backfire_gap_pp']
    md += ['', f"Averaged over 0, 0.875, 1.75 and 3.5 m with the real-deviation weights, worse than staying put: S {_pct(dw['S_worse'], d=2)}, R {_pct(dw['R_worse'], d=2)}, "
           f"Ua {_pct(dw['Ua_worse'], d=2)}; by a point or more S {_pct(dw['S_worse_1pp'], d=2)}, R {_pct(dw['R_worse_1pp'], d=2)}, Ua {_pct(dw['Ua_worse_1pp'], d=2)}. "
           f"Where S is worse than staying put at 3.5 m ({g35['n']} passes) it is worse by {g35['median']:.2f} points at the median, {g35['mean']:.2f} on average and "
           f"{g35['p90']:.2f} at the 90th percentile. Searches that stopped at their round cap: " + ', '.join(f"{k} {v}" for k, v in rad['cap_hits'].items()) + '.', '']
    if 'weighted_fifth' in rad:
        md += ['Ua with those weights in place of the plain mean (one pass in five), next to the equal-weight Ua on the same passes', '',
               '| True radius | Ua, equal weights | Ua, weights from the real deviation | Weighted Ua removes beyond S | Weighted Ua minus R (points) |', '|---|---|---|---|---|']
        for r, e in rad['weighted_fifth'].items():
            md.append(f"| {RADIUS_LABEL[float(r)]} | {100 * e['Ua_equal']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {e['Ua_minus_R_pp']:+.2f} |")
        md.append('')
    lomo = _load(R / 'converged' / 'lomo' / 'summary_fine_div28.json')
    if lomo:
        m = lomo['max']
        num.update({f'lomo.judged.{k}': m[k] for k in ('n_passes', 'BR0', 'BR_S', 'BR_R', 'robust_over_static', 'robust_over_static_ci', 'S_worse_than_stay', 'R_worse_than_stay')})
        md += ['## Leave-one-match-out parameters (every pass, judged)', '',
               f"Staying put {100 * m['BR0']:.2f}, S {100 * m['BR_S']:.2f}, R {100 * m['BR_R']:.2f}; R removes {_gpct(m['robust_over_static'] - 1, [c - 1 for c in m['robust_over_static_ci']])} beyond S; "
               f"S worse than staying put {_pct(m['S_worse_than_stay'])}, R {_pct(m['R_worse_than_stay'], d=2)}.", '']
    lu = _load(R / 'converged' / 'lomo_ua' / 'summary_fine_div28.json')
    if lu:   # the robust plan solved again with the leave-one-match-out parameters, on the plans of converged/lomo, judged the same way
        U = {}
        for rk in ('0.875', '1.75', '3.5'):
            e = lu['max']['radii'][rk]
            U[rk] = dict(stay=e['mean']['stay'], S=e['mean']['S'], R=e['mean']['R'], Ua=e['mean']['Ua'], Ua_over_S=e['Ua_over_S'], Ua_over_S_ci=e['Ua_over_S_ci'],
                         Ua_minus_R_pp=e['Ua_minus_R_pp'], Ua_minus_R_pp_ci=e['Ua_minus_R_pp_ci'], S_worse=e['worse_than_stay']['S'], Ua_worse=e['worse_than_stay']['Ua'])
        num.update(_flat('lomo.ua', dict(n_passes=lu['max']['n_passes'], radii=U)))
        md += ['## The reaction-only plan with leave-one-match-out parameters (every pass, judged)', '',
               '| Reach of the reaction | Staying put | S | R | Ua | Ua removes beyond S | Ua minus R (points) | S worse than staying put | Ua worse |', '|---|---|---|---|---|---|---|---|---|']
        for rk, e in U.items():
            md.append(f"| {rk} m | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | "
                      f"{e['Ua_minus_R_pp']:+.2f} [{e['Ua_minus_R_pp_ci'][0]:+.2f}, {e['Ua_minus_R_pp_ci'][1]:+.2f}] | {_pct(e['S_worse'])} | {_pct(e['Ua_worse'], d=2)} |")
        md.append('')
    bl = _load(R / 'robust' / 'blend_lomo' / f'summary_lam{LAM:g}.json')
    if bl and bl.get('n_passes') == len(rows):   # the robust plan with leave-one-match-out parameters (acup.blend_lomo), keys lomo_robust.*
        import re
        ren = lambda k: re.sub(r'(?<![A-Za-z])B(?![a-z])', 'robust', re.sub(r'(?<![A-Za-z])Ua(?![a-z])', 'reaction_only', k))
        num.update({ren(k): v for k, v in _flat('lomo_robust', bl).items()})
        md += ['## The robust plan with leave-one-match-out parameters (every pass, judged)', '',
               f"Every plan searched and judged with the danger model fitted on the other 19 matches; the robust plan starts from the better of where the defenders stood and the "
               f"reaction-only spots of that run (acup.blend_lomo, {bl['n_passes']} passes).", '',
               '| True radius | Staying put | S | R | Ua | robust plan | robust plan removes beyond S | Ua removes beyond S | robust plan minus Ua (points) | S worse than staying put | robust plan worse | by a point |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for rk in [f'{r:g}' for r in TRUE_RADII]:
            e = bl[rk]
            md.append(f"| {rk} m | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {100 * e['B']:.2f} | {_gpct(e['B_over_S'], e['B_over_S_ci'])} | "
                      f"{_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {e['B_minus_Ua_pp']:+.2f} [{e['B_minus_Ua_pp_ci'][0]:+.2f}, {e['B_minus_Ua_pp_ci'][1]:+.2f}] | "
                      f"{_pct(e['S_worse'])} | {_pct(e['B_worse'], d=2)} | {_pct(e['B_worse_1pp'], d=2)} |")
        md.append('')
    bvd = R / 'robust' / 'blend_variant'
    vns = sorted(d.name for d in bvd.iterdir() if d.is_dir() and '_first' not in d.name) if bvd.exists() else []
    bv_rows = []
    for vn in vns:   # the robust plan under each danger model variant it was run for (acup.blend_variant), keys danger_robust.<variant>.*
        bv = _load(bvd / vn / f'summary_lam{LAM:g}.json')
        if bv and bv.get('n_passes'):
            bv_rows.append((vn, bv))
            import re
            ren = lambda k: re.sub(r'(?<![A-Za-z])B(?![a-z])', 'robust', re.sub(r'(?<![A-Za-z])Ua(?![a-z])', 'reaction_only', k))
            num.update({ren(k): v for k, v in _flat(f'danger_robust.{vn}', {k: v for k, v in bv.items() if k != 'variant'}).items()})
    if bv_rows:
        num['danger_robust.variants'] = [vn for vn, _ in bv_rows]
        ent = {vn: dict(n_passes=bv['n_passes'], r3_5=dict(S_worse=bv['3.5']['S_worse'], robust_worse=bv['3.5']['B_worse']),
                        test=dict(S_worse=bv['test']['S_worse'], robust_worse=bv['test']['B_worse'])) for vn, bv in bv_rows}
        num.update(_flat('danger_robust_headline', danger_robust_headline(ent)))
        md += ['## The robust plan under the danger model variants', '', 'Searched again and judged with each variant\'s parameters on the 341 passes of the variant runs (acup.blend_variant). '
               'How much more danger it removes than the static plan after the reaction, the share of passes where it ends worse than staying put, and under the test draws of real movement the matches where its mean is below the static plan\'s.', '',
               '| variant | more than the static plan, 0.875 m | more than the static plan, 3.5 m | worse than staying put, 3.5 m | matches below the static plan, real movement |', '|---|---|---|---|---|']
        for vn, bv in bv_rows:
            md.append(f"| {vn} | {100 * bv['0.875']['B_over_S']:.1f}% | {100 * bv['3.5']['B_over_S']:.1f}% | {100 * bv['3.5']['B_worse']:.2f}% | {bv['test']['matches_B_below_S']} of 20 |")
        md.append('')
    T = settings_section(R, SETTINGS)
    num.update(_flat('robust', T))
    md += settings_md(T, 'Robustness settings (judged)', 'S and R on one pass in five (all receivers, one pass in ten); Ua on one pass in ten of the same passes, '
                      'with staying put, S and R on those passes beside it. For a reach setting every step scales with its radius and Ua assumes 0, rad / 4, rad / 2 and rad. '
                      'The T 1.5 s settings (5.6 to 10.1 m) are not reported, their search did not converge at the scaled steps. Ua was not computed with all receivers.')
    num['robust.not_converged'] = NOT_CONVERGED
    da = detected_arrays(R)
    if da:   # the robust plan with only the detected players moving (acup.detected_robust, reproduce.sh 5b), keys robust.movers_detected.blend.*
        db = detected_blend(*da)
        num.update(_flat('robust.movers_detected.blend', db))
        md += [''] + detected_md(db)
    D = settings_section(R, DANGER, 'dm_')
    num.update(_flat('danger', D))
    md += [''] + settings_md(D, 'Danger model variants (judged)', 'One block of the danger model swapped at a time, the plans solved and judged under the swapped model, one pass in ten.')
    off = _load(R / 'engine' / 'offside.json')
    if off:
        num.update(_flat('offside', {k: v for k, v in off.items() if not k.startswith('examples_')}))
        md += ['', '## Offside', '', f"S puts a non-passer offside who was onside at the actual positions in {_pct(off['share_new_offside'])} of passes ({off['n_new_offside']}); "
               f"{_pct(off['share_back'])} of those attackers are back onside after the reaction. Of the {off['backfire_total']} passes where S backfires, {off['backfire_with_new']} involve a new offside. "
               f"Without these passes R removes {_gpct(off['without_new_offside']['robust_over_static'] - 1)} beyond S.", '']
    mv = _load(R / 'engine' / 'movement.json')
    if mv:
        num.update(_flat('movement', {k: v for k, v in mv.items() if not isinstance(v, dict) or k.endswith('_ci')}))
        md += ['', movement_md(mv, 'Real movement, default'), '']
    mu = _load(R / 'engine' / 'movement_Ua.json')
    if mu:
        num.update(_flat('movement_Ua', {k: v for k, v in mu.items() if k != 'note' and (not isinstance(v, dict) or k.endswith('_ci'))}))
        md += ['### Real movement, Ua in place of R', '', f"Actual position closer to Ua than to S {_pct(mu['closer_R'], *(mu['closer_R_ci'] or (None, None)))} ({mu['n_far']} player instances with the two "
               f"more than 1.5 m apart); controls, keep running {_pct(mu['null_stand'])}, uniform over the disc {_pct(mu['null_disc'])}, shuffled {_pct(mu['null_shuffle'])}; "
               f"cosine difference Ua minus S {mu['cos_diff']:.4f} [{mu['cos_diff_ci'][0]:.4f}, {mu['cos_diff_ci'][1]:.4f}]. "
               'Like the R version, this gives no support for real defenders adjusting towards either plan.', '']
    mr = _load(R / 'engine' / 'movement_robust.json')
    if mr:   # the same check with the robust plan's spots in place of R (acup.movement_ua --robust)
        num.update(_flat('movement_robust', {k: v for k, v in mr.items() if k != 'note' and (not isinstance(v, dict) or k.endswith('_ci'))}))
        md += ['### Real movement, the robust plan against the static plan', '', f"Actual position closer to the robust plan than to S {_pct(mr['closer_R'], *(mr['closer_R_ci'] or (None, None)))} ({mr['n_far']} player instances with the two "
               f"more than 1.5 m apart); controls, keep running {_pct(mr['null_stand'])}, uniform over the disc {_pct(mr['null_disc'])}, shuffled {_pct(mr['null_shuffle'])}; "
               f"cosine difference robust plan minus S {mr['cos_diff']:.4f} [{mr['cos_diff_ci'][0]:.4f}, {mr['cos_diff_ci'][1]:.4f}].", '']
    vj = _load(R / 'robust' / 'variant_judge' / 'summary.json')
    if vj:   # the main model's set-ups judged without a new search under each danger model variant (acup.variant_judge, keys fixed_spots.<variant>.*)
        num.update(_flat('fixed_spots', vj['variants']))
        from .variant_judge import headline as vj_headline
        hl = vj_headline(vj['variants'])
        num.update(_flat('fixed_spots_headline', hl))   # the main model's set-ups under every variant (acup.verify recomputes it from the per-pass table)
        md += ['## The main model\'s set-ups judged by every danger model variant', '',
               f"Staying put, the static plan and the robust plan as the main model placed them, not searched again, judged with each variant on the "
               f"{next(iter(vj['variants'].values()))['n_passes']} passes of the variant runs (acup.variant_judge); base is the main model on the same passes.", '',
               '| variant | static plan worse than staying put, 0.875 m | 3.5 m | real movement | robust plan worse, 0.875 m | 3.5 m | real movement | robust plan removes beyond the static plan, 3.5 m | real movement |',
               '|---|---|---|---|---|---|---|---|---|']
        for v, e in vj['variants'].items():
            a9, a35 = e['radii']['0.875'], e['radii']['3.5']
            md.append(f"| {v} | {_pct(a9['S_worse'])} | {_pct(a35['S_worse'])} | {_pct(e['test']['S_worse'])} | {_pct(a9['robust_worse'], d=2)} | {_pct(a35['robust_worse'], d=2)} | "
                      f"{_pct(e['test']['robust_worse'], d=2)} | {_gpct(a35['robust_over_S'], a35['robust_over_S_ci'])} | {_gpct(e['test']['robust_over_S'], e['test']['robust_over_S_ci'])} |")
        md += ['', f"Over the {hl['n_variants']} variants other than base the robust plan removes {_gpct(hl['robust_over_S_3_5_min'])} ({hl['robust_over_S_3_5_min_variant']}) to "
                   f"{_gpct(hl['robust_over_S_3_5_max'])} ({hl['robust_over_S_3_5_max_variant']}) more danger than the static plan at 3.5 m. Under real movement it ends worse than "
                   f"staying put in at least {hl['backfire_like_S_fraction']:g} of the static plan's share of passes under {hl['test_n_backfire_like_S']} of them "
                   f"({', '.join(hl['test_backfire_like_S']) or 'none'}).", '']
    db = _load(R / 'databallpy' / 'summary.json')
    if db:   # the spots DataBallPy's frame optimisation suggests, judged by the package's tests on the 341 passes (acup.databallpy_run, optional)
        num.update(_flat('databallpy', {k: db[k] for k in ('n_passes', 'n_matches', 'radii', 'real_movement')}))   # acup.verify recomputes these
        num.update(_flat('databallpy_spots', {k: db[k] for k in ('moves', 'seconds_databallpy')}))               # from the spots, not in the table
        md += ['## The spots DataBallPy suggests, held to the same tests', '',
               f"DataBallPy's frame optimisation with the set-up of its own tutorial moved the defenders the plans move on {db['n_passes']} passes "
               f"({db['n_matches']} matches; acup.databallpy_run). It moved them {db['moves']['median_m']:.2f} m at the median "
               f"({100 * db['moves']['share_under_0_5m']:.0f}% under 0.5 m, at most {db['moves']['max_m']:.1f} m). Every value below is the package's danger model, "
               "not DataBallPy's own objective, so a set-up can end worse than staying put here because the two objectives differ as well as because the attack reacts.", '',
               '| Test | Staying put | Static plan | Robust plan | DataBallPy | Static plan worse | by a point | Robust plan worse | by a point | DataBallPy worse | by a point |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for name, e in [('attack still', db['radii']['0']), ('real movement (test draws)', db['real_movement'])] + [(f'reaction within {r} m', db['radii'][r]) for r in ('0.875', '1.75', '2.5', '3.5', '5.25')]:
            md.append(f"| {name} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['B']:.2f} | {100 * e['dbp']:.2f} | "
                      + ' | '.join(f"{_pct(e[p + '_worse' + x], *e[p + '_worse' + x + '_ci'])}" for p in ('S', 'B', 'dbp') for x in ('', '_1pp')) + ' |')
        md.append('')
    rl = _load(R / 'robust' / 'real_linebreak' / 'summary.json')
    if rl:   # in the real matches, passes with a centre-back stepped up alone and an attacker on the last line, and the shots after them (acup.real_linebreak)
        num.update(_flat('real_linebreak', rl))
        e = rl['main']
        md += ['## A centre-back stepped up alone, in the real matches', '', f"Passes where a centre-back stood {e['step_m']:g} to 12 m nearer the ball than the deepest outfield "
               f"defender while an attacker stood within {e['level_m']:g} m of that defender's line: {e['n_flagged']} of {rl['n_passes']} passes, in {e['n_matches']} matches. "
               f"Shot rate after them {100 * e['shot_rate_flagged']:.1f}%, {100 * e['diff']:+.1f} points [{100 * e['diff_ci'][0]:+.1f}, {100 * e['diff_ci'][1]:+.1f}] against the "
               'other passes with the ball in the same of nine cells (acup.real_linebreak). Other thresholds: '
               + '; '.join(f"{k} {100 * v['diff']:+.1f} [{100 * v['diff_ci'][0]:+.1f}, {100 * v['diff_ci'][1]:+.1f}] ({v['n_flagged']} passes)" for k, v in rl['others'].items()) + '.', '']
    ar = _load(R / 'engine' / 'attacker_reply.json')
    if ar:
        num.update(_flat('attacker_reply', {k: v for k, v in ar.items() if k not in ('by_match', 'by_reply_length_tercile', 'reply_source')}))
        md += ['## Real attackers and the model\'s reaction', '', f"Detected candidate receivers {ar['n_kept']} instances (model reaction at least {ar['min_br_m']} m). Their real displacement in the "
               f"second before release (median {ar['median_real_m']:.2f} m) against the model's best reaction (median {ar['median_model_m']:.2f} m), both from the reach centre. "
               f"Mean cosine {ar['cos']:+.4f} [{ar['cos_ci'][0]:+.4f}, {ar['cos_ci'][1]:+.4f}], shuffled within matches {ar['cos_null']:+.4f} "
               f"[{ar['cos_null_range'][0]:+.4f}, {ar['cos_null_range'][1]:+.4f}]; {ar['matches_cos_above_null']} of {ar['n_matches']} matches above the shuffle. "
               'The direction leans the model\'s way; the size is a small fraction of the model reaction, so the reaction is an upper bound on how far attackers move.', '']
    cs = _load(E / 'cases.json')
    if cs and 'counts' in cs:
        num.update(_flat('cases', cs['counts']))
    le = lane_edge_section(R, rows)
    num.update(_flat('lane_edge', {k: v for k, v in le.items() if k not in ('edges', 'hist')}))
    if rows_b is not None:   # the same with the robust plan's spots in the slot Ua (keys lane_edge_robust.*, Ua there is the robust plan)
        Bs = {(q['match'], q['event_id']): q['spots'] for q in map(json.loads, open(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl'))}
        rows_le = [dict(q, defs=[dict(d, Ua=Bs[(q['match'], q['event_id'])][i]) for i, d in enumerate(q['defs'])]) for q in rows_b]
        leb = lane_edge_section(R, rows_le)
        num.update(robust_names(_flat('lane_edge_robust', {k: v for k, v in leb.items() if k not in ('edges', 'hist')})))
    md += ['## Defenders at the edge of the lane term', '',
           f"The lane term leaves out the first 2 m from the ball. Distance of each moved defender from the ball ({le['n_defenders']:,} defender instances), "
           'and the reaction-only plan\'s gain over the static plan split by whether its nearest moved defender stands 2 to 2.5 m from the ball.', '',
           '| Distance to the ball (m) | ' + ' | '.join(le['hist']) + ' |', '|---' * (len(le['hist']) + 1) + '|']
    for i in range(len(le['edges']) - 1):
        md.append(f"| {le['edges'][i]:g} to {le['edges'][i + 1]:g} | " + ' | '.join(str(v[i]) for v in le['hist'].values()) + ' |')
    a1, a2 = le['nearest_Ua_2_2p5'], le['rest']
    md += ['', f"Ua removes {_gpct(a1['Ua_over_S'])} beyond S in the {a1['n']} passes where its nearest moved defender stands 2 to 2.5 m from the ball, and {_gpct(a2['Ua_over_S'])} in the other {a2['n']}.", '']
    if rows_b is not None:
        b1, b2 = leb['nearest_Ua_2_2p5'], leb['rest']
        md += [f"The robust plan puts {leb['in_2_2p5']['Ua']:,} moved defenders 2 to 2.5 m from the ball; it removes {_gpct(b1['Ua_over_S'])} beyond S in the {b1['n']} passes where its nearest "
               f"moved defender stands there, and {_gpct(b2['Ua_over_S'])} in the other {b2['n']}.", '']
    ot = _load(R / 'robust' / 'offside_tol0' / 'summary.json')
    if ot:
        num.update(_flat('offside_tol0', ot))
        from .cases import FEATURED
        TJ = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'offside_tol0' / 'judged.jsonl'))}
        for fi, (FM, FE) in enumerate(FEATURED):   # each featured pass in that run with no tolerance (keys offside_tol0.featured.* for the main one, featured_<match>_<event>.* for the others)
            f8 = TJ.get((FM, FE)); pre = 'offside_tol0.featured' if fi == 0 else f'offside_tol0.featured_{FM}_{FE}'
            if f8:
                num.update({f'{pre}.{k}': f8[k]['3.5'] for k in ('stay', 'S', 'R', 'Ua')})
                num.update({f'{pre}.{k}_0875': f8[k]['0.875'] for k in ('stay', 'S', 'R', 'Ua')})
                num.update({f'{pre}.{k}_D': f8[k]['D'] for k in ('stay', 'S', 'R', 'Ua')})
        tj = [json.loads(l) for l in open(R / 'robust' / 'offside_tol0' / 'judged.jsonl')]
        tm = np.array([q['match'] for q in tj]); tb = _boot_idx(tm)
        for rad in ('0.875', '3.5'):
            X = {k: np.array([q[k][rad] for q in tj]) for k in ('stay', 'S', 'R', 'Ua')}
            for pl in ('Ua', 'R'):
                f = lambda ix, pl=pl, X=X: float((X['stay'][ix] - X[pl][ix]).mean() / (X['stay'][ix] - X['S'][ix]).mean() - 1)
                ot[rad][pl + '_over_S_ci'] = _ci(tb, f)
        byk = {(q['match'], q['event_id']): q for q in rows}
        up = [q for q in tj if q['stay']['3.5'] > byk[(q['match'], q['event_id'])]['BR0'] + 1e-9]
        ot['stay_higher_n'] = len(up); ot['stay_higher_frozen_n'] = sum(q['stay']['D'] > byk[(q['match'], q['event_id'])]['D0'] + 1e-9 for q in up)
        num.update(_flat('offside_tol0', ot))
        m3, t3 = main['judged'], ot['3.5']
        md += ['## No offside tolerance', '',
               f"The model counts an attacker offside only beyond 0.2 m past the line. The stored spots judged again with no tolerance (not searched again; {ot['n_passes']} passes, acup.offside_tol), against the default.", '',
               '| | Staying put | S | R | Ua | Ua removes beyond S | R removes beyond S | S worse than staying put | R worse | Ua worse |', '|---|---|---|---|---|---|---|---|---|---|',
               f"| 0.2 m (default) | {100 * m3['stay']:.2f} | {100 * m3['S']:.2f} | {100 * m3['R']:.2f} | {100 * m3['Ua']:.2f} | {_gpct(m3['Ua_over_S'])} | {_gpct(m3['R_over_S'])} | {_pct(m3['S_worse'])} | {_pct(m3['R_worse'], d=2)} | {_pct(m3['Ua_worse'], d=2)} |",
               f"| no tolerance | {100 * t3['stay']:.2f} | {100 * t3['S']:.2f} | {100 * t3['R']:.2f} | {100 * t3['Ua']:.2f} | {_gpct(t3['Ua_over_S'], t3['Ua_over_S_ci'])} | {_gpct(t3['R_over_S'], t3['R_over_S_ci'])} | {_pct(t3['S_worse'])} | {_pct(t3['R_worse'], d=2)} | {_pct(t3['Ua_worse'], d=2)} |"]
        md += ['', f"At 0.875 m with no tolerance Ua removes {_gpct(ot['0.875']['Ua_over_S'], ot['0.875']['Ua_over_S_ci'])} beyond S. Staying put scores higher with no tolerance in {ot['stay_higher_n']} passes; "
               f"in {ot['stay_higher_frozen_n']} of them the danger with the attack still rises too (a receiver who becomes offside leaves a pick-weighted average he was pulling down), in the rest the reaction changes."]
        RW = {(q['match'], q['event_id']): q for q in rows}
        for fi, (FM, FE) in enumerate(FEATURED):
            f8, f8e = TJ.get((FM, FE)), RW.get((FM, FE))
            if not f8 or not f8e:
                continue
            j9_, j35_ = TRUE_RADII.index(0.875), TRUE_RADII.index(3.5)
            lab = "The featured pass" if fi == 0 else "Another featured pass of the page"
            md += ['', f"{lab} {FM} {FE} with no tolerance, staying put {100 * f8['stay']['0.875']:.1f}, S {100 * f8['S']['0.875']:.1f}, Ua {100 * f8['Ua']['0.875']:.1f} after the reaction "
                   f"within 0.875 m (default {100 * f8e['by_radius']['stay'][j9_]:.1f}, {100 * f8e['by_radius']['S'][j9_]:.1f}, {100 * f8e['by_radius']['Ua'][j9_]:.1f}) and "
                   f"{100 * f8['stay']['3.5']:.1f}, {100 * f8['S']['3.5']:.1f}, {100 * f8['Ua']['3.5']:.1f} within 3.5 m (default {100 * f8e['by_radius']['stay'][j35_]:.1f}, "
                   f"{100 * f8e['by_radius']['S'][j35_]:.1f}, {100 * f8e['by_radius']['Ua'][j35_]:.1f}), attack still {100 * f8['stay']['D']:.1f}, {100 * f8['S']['D']:.1f}, {100 * f8['Ua']['D']:.1f}."]
        md.append('')
    nv = _load(R / 'robust' / 'naive_setups' / 'summary.json')
    if nv:
        num.update(_flat('naive', nv))
        md += ['## Two set-ups the package did not search', '',
               f"Every moved defender at the centre of his reachable disc (carry on, mean move {nv['move_m']['carry_on']:.1f} m), or 2 m towards the nearest reacting receiver inside his disc "
               f"(mark, {nv['move_m']['mark']:.1f} m), judged like the plans ({nv['n_passes']} passes, acup.naive_setups).", '',
               '| Reach of the reaction | Staying put | Carry on | Mark | S | Ua | Carry on worse than staying put | Mark worse | S worse | Ua worse |', '|---|---|---|---|---|---|---|---|---|---|']
        for rad, lab in (('D', 'attack still'), ('0.875', '0.875 m'), ('3.5', '3.5 m')):
            e = nv[rad]
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['carry_on']:.2f} | {100 * e['mark']:.2f} | {100 * e['S']:.2f} | {100 * e['Ua']:.2f} | "
                      f"{_pct(e['carry_on_worse'])} | {_pct(e['mark_worse'])} | {_pct(e['S_worse'])} | {_pct(e['Ua_worse'])} |")
        md.append('')
    f1 = _load(R / 'evidence' / 'figure1.json')
    if f1:   # the featured pass, in the 3-minute video and the technical report's Figure 1 (acup.featured_geometry): its values, the main threat, the gainer and the gaps to the pass line
        keep = ('match', 'event_id', 'fixture', 'completed', 'lead_to_shot', 'values', 'gap_to_pass_line_m', 'main_threat', 'gainer', 'offside_matters', 'offside_gap_min_m', 'passer', 'target', 'reach_m')
        num.update(_flat('figure1', {k: f1[k] for k in keep if k in f1}))
        if 'nearest_to_pass_line' in f1:
            num.update({f'figure1.nearest_to_pass_line.{k}': v['nearest_defender'] for k, v in f1['nearest_to_pass_line'].items()})
        mt = f1.get('main_threat', {}).get('id')
        for dsc in f1.get('reachable_discs', []):   # the main threat's disc: its centre, where he stood one second before and at the release
            if dsc['id'] == mt:
                num.update(_flat('figure1.main_threat_disc', {k: dsc[k] for k in ('centre', 'radii_m', 'one_second_before', 'at_release', 'at_release_to_centre_m')}))
        for k, e in f1.get('after_reply_0_875', {}).items():   # where the main threat ends after each reply, how far from the centre, and his w and p there
            r = next((x for x in e['receivers'] if x['id'] == mt), None)
            if r and 'after_reply_to_centre_m' in r:
                num.update(_flat(f'figure1.main_threat_after_reply_0_875.{k}', {f: r[f] for f in ('after_reply', 'after_reply_to_centre_m', 'stayed_where_he_stood', 'w', 'p')}))
        if 'goalkeeper' in f1:
            num.update(_flat('figure1.goalkeeper', {k: f1['goalkeeper'][k] for k in ('id', 'name', 'to_main_threat_at_release_m', 'to_main_threat_after_reply_m')}))
        if 'lane_as_the_model_counts' in f1:
            num.update(_flat('figure1.lane_as_the_model_counts', {k: {f: v[f] for f in ('lane_dist_m', 'gap_m', 'nearest_defender', 'nearest_is_goalkeeper')} for k, v in f1['lane_as_the_model_counts'].items()}))
        if 'robust_cover_to_static_lane' in f1:   # the README's 'Reply-aware advice keeps Courtney-Perkins in the path of the low pass to Jovanovic'
            rc = f1['robust_cover_to_static_lane']
            num.update(_flat('figure1.robust_cover_to_static_lane', {k: v for k, v in rc.items() if k != 'line'}))
            num['figure1.robust_cover_to_static_lane_m'] = rc['gap_m']
        if 'players' in f1 and 'moved' in f1 and 'nearest_to_pass_line' in f1:   # the same line with no end left out: the nearest outfield defender
            mv = {m['id']: m for m in f1['moved']}
            for setup, v in f1['nearest_to_pass_line'].items():
                a, b = f1['ball'], v['main_threat_spot']; L2 = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
                best = None
                for p in f1['players']:
                    if p['attacking'] or p['goalkeeper']:
                        continue
                    x, y = mv[p['id']][setup] if p['id'] in mv else (p['x'], p['y'])
                    t = min(max(((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / L2, 0.0), 1.0)
                    dd = math.hypot(x - a[0] - t * (b[0] - a[0]), y - a[1] - t * (b[1] - a[1]))
                    best = min(best, (dd, p['name'])) if best else (dd, p['name'])
                num[f'figure1.nearest_outfield_untrimmed.{setup}.gap_m'], num[f'figure1.nearest_outfield_untrimmed.{setup}.name'] = best
    f1b = _load(R / 'evidence' / 'figure1_2010085_8_693.json')
    if f1b:   # the offside-trap pass 2010085 8_693, one of the page's featured passes (tools/figure/fig1_8693.py), keys figure1_2010085_8_693.*
        num.update(_flat('figure1_2010085_8_693', f1b))
    lb = _load(R / 'robust' / 'naive_setups' / 'lane_block_summary.json')
    if lb:   # the coach's rule, keys naive.<radius>.lane_block and lane_block2 next to the simple set-ups
        radk = [k for k in lb if k == 'D' or k.replace('.', '', 1).isdigit()]
        for rk in radk:
            num.update({f'naive.{rk}.{k}': v for k, v in lb[rk].items()})
        num.update({f'naive.lane_block.{k}': v for k, v in lb.items() if k not in radk})
        md += ['## A coach\'s rule, block the pass to the most dangerous receiver', '',
               f"The defender nearest to the line from the ball to the most dangerous receiver (the largest share of the danger at the actual positions) steps "
               f"onto the counted stretch of that line, inside his reachable disc, the same reach the plans have; lane_block2 does the same for the two most "
               f"dangerous receivers, one defender each ({lb['n_passes']} passes{'' if lb.get('complete') else ', not every pass yet'}, acup.lane_block). "
               f"The moved defender travels {lb['move_m']['lane_block']:.1f} m on average and ends on the line in {_pct(lb['on_lane_share']['lane_block'])} of passes.", '',
               '| Reach of the reaction | Staying put | Lane block | Two lanes | S | R | Ua | Lane block worse | worse by a point | Two lanes worse | worse by a point | S worse | Ua worse |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for rk in radk:
            e = lb[rk]
            md.append(f"| {'attack still' if rk == 'D' else rk + ' m'} | {100 * e['stay']:.2f} | {100 * e['lane_block']:.2f} | {100 * e['lane_block2']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | "
                      f"{_pct(e['lane_block_worse'])} | {_pct(e['lane_block_worse_1pp'])} | {_pct(e['lane_block2_worse'])} | {_pct(e['lane_block2_worse_1pp'])} | {_pct(e['S_worse'])} | {_pct(e['Ua_worse'], d=2)} |")
        md.append('')
    dr = _load(R / 'robust' / 'naive_setups' / 'drop_summary.json')
    if dr and nv:   # every moved defender drops towards his goal, keys naive.<radius>.drop<d> next to the simple set-ups, naive.real.* on the real-movement draws
        dn = list(dr['drop_m'])
        radk = [k for k in dr if k == 'D' or k.replace('.', '', 1).isdigit()]
        for rk in radk:
            num.update({f'naive.{rk}.{k}': v for k, v in dr[rk].items()})
        num.update(_flat('naive.real', dr['real']))
        num.update(_flat('naive.drop', {k: v for k, v in dr.items() if k not in radk and k != 'real'}))
        md += ['## A drop-back rule, every moved defender a step nearer his goal', '',
               f"Every moved defender goes from the centre of his reachable disc {', '.join(f'{v:g}' for v in dr['drop_m'].values())} m straight towards the centre of the goal "
               f"his team defends, inside his disc; {dr['main'].replace('drop', '')} m is the main rule, fixed with the other two before the run "
               f"({dr['n_passes']} passes{'' if dr.get('complete') else ', not every pass yet'}, acup.naive_setups --drop). "
               f"The main rule moves a defender {dr['move_m'][dr['main']]:.1f} m on average, {dr['goalward_m'][dr['main']]:.1f} m nearer his goal line.", '',
               '| Reach of the reaction | Staying put | ' + ' | '.join(f"Drop {dr['drop_m'][n]:g} m" for n in dn) + ' | S | Ua | robust plan | '
               + ' | '.join(f"Drop {dr['drop_m'][n]:g} m worse" for n in dn) + ' | S worse | Ua worse | robust plan worse |', '|' + '---|' * (8 + 2 * len(dn))]
        for rk in radk:
            e, b = dr[rk], nv[rk]
            md.append(f"| {'attack still' if rk == 'D' else rk + ' m'} | {100 * b['stay']:.2f} | " + ' | '.join(f'{100 * e[n]:.2f}' for n in dn)
                      + f" | {100 * b['S']:.2f} | {100 * b['Ua']:.2f} | {100 * e['robust']:.2f} | " + ' | '.join(_pct(e[n + '_worse']) for n in dn)
                      + f" | {_pct(b['S_worse'])} | {_pct(b['Ua_worse'], d=2)} | {_pct(e['robust_worse'], d=2)} |")
        e = dr['real']
        md.append(f"| real movement | {100 * e['stay']:.2f} | " + ' | '.join(f'{100 * e[n]:.2f}' for n in dn)
                  + f" | {100 * e['S']:.2f} | {100 * e['Ua']:.2f} | {100 * e['robust']:.2f} | " + ' | '.join(_pct(e[n + '_worse']) for n in dn)
                  + f" | {_pct(e['S_worse'])} | {_pct(e['Ua_worse'], d=2)} | {_pct(e['robust_worse'], d=2)} |")
        md += ['', "The last row holds the receivers to their real movement instead of a reply, each at the centre of his run plus a real deviation from the other "
               "passes of the same match, the 20 test draws of acup.expected_plan, the same draws as every other real-movement number here.", '']
    rt = {k: _load(R / 'robust' / sub / f'{k}_test.json') for k, sub in (('h7', 'real_h7'), ('h8', 'moments_h8'), ('h9', 'moments_h9'), ('h9full', 'moments_h9_full'))}
    if any(rt.values()):   # the pre-registered real-match checks (docs/preregistrations.md, acup.real_moments_test), keys real_test.h7.*, real_test.h8.*, real_test.h9.* and real_test.h9full.*
        for k, v in rt.items():
            if v:
                num.update(_flat(f'real_test.{k}', v))
        ci = lambda c, d=3: f'[{c[0]:.{d}f}, {c[1]:.{d}f}]'
        md += ['## Real defenders against the reply-aware advice (pre-registered, H7, H8 and H9)', '',
               "Does a real defence that stands further from the reply-aware advice concede a shot more often? d_RA is the mean distance from the real positions of the "
               "defenders the camera saw to their reply-aware spots, the outcome SkillCorner's lead_to_shot. M1 is a logit on d_RA, the ball's zone (nine cells) and the "
               "number of defenders, M2 adds the distances to the static advice and to where the runs were going. P1 asks M2's d_RA coefficient to be above 0 with its "
               "interval from resampling the 20 matches (2000 times) above 0, P2 asks M1's to beat 95% of 200 fake policies that shuffle the advice within each match "
               "(acup.real_moments_test, rules in docs/preregistrations.md). H7 takes the moved defenders at the release and the robust plan's spots, H8 every second of a "
               "possession with each of the six defenders nearest the ball advised alone, H9 the same moments with the six solved together, first on 2 m grids, "
               "then at the resolution of results/engine.", '',
               '| Check | Sample | Shot rate | Mean d_RA (m) | M1 d_RA | M2 d_RA | Fake policies, 95th percentile | p | P1 | P2 | Passed |',
               '|---|---|---|---|---|---|---|---|---|---|---|']
        for k, lab in (('h7', 'H7, at the release'), ('h8', 'H8, every second of a possession'), ('h9', 'H9, every second, the joint plan on 2 m grids'),
                       ('h9full', 'H9, every second, the joint plan at full resolution')):
            v = rt[k]
            if v:
                s = v['shot']
                md.append(f"| {lab} | {v['n_passes']:,} {'passes' if k == 'h7' else 'moments'} | {100 * v['shot_rate']:.1f}% | {v['mean_d']['RA']:.2f} | "
                          f"{s['M1_b_RA']:+.3f} {ci(s['M1_b_RA_ci'])} | {s['M2_b_RA']:+.3f} {ci(s['M2_b_RA_ci'])} | {s['fake_b_p95']:+.3f} | {s['p_perm']:.3f} | "
                          f"{'yes' if v['P1'] else 'no'} | {'yes' if v['P2'] else 'no'} | {'yes' if v['passed'] else 'no'} |")
        v = rt['h8']
        if v and 'robust' in v:
            rb = v['robust']; fp = rb['first_of_possession']; lo = rb['leave_one_match_out']; nz = rb['no_zones']; qs = rb['quartiles']
            md += ['', "Around H8, none of it part of the verdict.", '',
                   f"- Without the ball's zone, M1's d_RA coefficient is {nz['M1_b_RA']:+.3f} {ci(nz['M1_b_RA_ci'])} and M2's {nz['M2_b_RA']:+.3f} {ci(nz['M2_b_RA_ci'])}.",
                   f"- On the first tested moment of each possession only ({fp['n']:,} moments), M1 gives {fp['M1_b_RA']:+.3f} (standard error {fp['M1_b_RA_se']:.3f}) "
                   f"and M2 {fp['M2_b_RA']:+.3f} ({fp['M2_b_RA_se']:.3f}).",
                   f"- Leaving out one match at a time, M1's coefficient ranges from {lo['M1_b_RA_range'][0]:+.3f} to {lo['M1_b_RA_range'][1]:+.3f} and M2's from "
                   f"{lo['M2_b_RA_range'][0]:+.3f} to {lo['M2_b_RA_range'][1]:+.3f}.",
                   f"- By quartile of d_RA (edges {', '.join(f'{e:.2f}' for e in qs['edges_m'])} m), the share of moments whose possession ends in a shot is "
                   f"{', '.join(f'{100 * r:.1f}%' for r in qs['shot_rate'])}{'' if all(a < b for a, b in zip(qs['shot_rate'], qs['shot_rate'][1:])) else ', not rising steadily'}.",
                   f"- In M2 the static advice's coefficient is {v['shot']['M2_b_S']:+.3f} {ci(rb['M2_b_S_ci'])}, and d_RA's minus it {rb['M2_b_RA_minus_b_S']:+.3f} "
                   f"{ci(rb['M2_b_RA_minus_b_S_ci'])}{', so the data do not tell the two kinds of advice apart' if rb['M2_b_RA_minus_b_S_ci'][0] < 0 < rb['M2_b_RA_minus_b_S_ci'][1] else ''}.",
                   f"- The secondary label, the ball in the penalty area under the attack's control within 3 s, gives M2 {v['box_3s']['M2_b_RA']:+.3f} {ci(v['box_3s']['M2_b_RA_ci'])}.", '']
        md.append('')
    lj = _load(R / 'robust' / 'learned_judge' / 'result.json')
    if lj:   # a danger model learned from real outcomes, checked out of match, then scoring the stored set-ups (acup.learned_judge, H10 of docs/preregistrations.md), keys learned_judge.*
        num.update(_flat('learned_judge', {k: lj[k] for k in ('gate1', 'gate2', 'moments', 'params', 'n_boot', 'seed', 'h11') if k in lj}))
        g1, g2 = lj['gate1'], lj.get('gate2')
        ci = lambda c, d=3: f'[{c[0]:.{d}f}, {c[1]:.{d}f}]'
        md += ['## A judge learned from real outcomes (pre-registered, H10)', '',
               "A gradient-boosted model of lead_to_shot from player and ball positions only, on every second of possession in the 20 matches, each prediction "
               "from the model fitted without that match (acup.learned_judge, rules in docs/preregistrations.md). Gate 1 asks it to rank shots better than the "
               "same model on the ball alone, on attacking-third moments; gate 2 scores the stored set-ups of every pass with the model that did not see its match.", '',
               '| Moments | n | AUC, positions | AUC, ball only | Difference |', '|---|---|---|---|---|']
        for key, lab in (('attacking_third', 'attacking third'), ('full_pitch', 'whole pitch')):
            e = g1[key]
            md.append(f"| {lab} | {e['n']:,} | {e['auc_full']:.3f} {ci(e['auc_full_ci'])} | {e['auc_ball']:.3f} {ci(e['auc_ball_ci'])} | {e['diff']:+.3f} {ci(e['diff_ci'])} |")
        md += ['', f"Gate 1 {'passed' if g1['passed'] else 'did not pass'}."]
        if g2:
            c1, c2 = g2['C1'], g2['C2']; ma, mf = g2['means_after_reply'], g2['means_attack_fixed']
            md += ['', '| Set-up | Learned danger, attack still | after the stored reply within 3.5 m | worse than staying put after the reply |', '|---|---|---|---|',
                   f"| staying put | {100 * mf['stay']['mean']:.1f}% | {100 * ma['stay']['mean']:.1f}% | |",
                   f"| S | {100 * mf['S']['mean']:.1f}% | {100 * ma['S']['mean']:.1f}% | {100 * c2['share_worse_than_stay_S']:.1f}% |",
                   f"| R | {100 * mf['R']['mean']:.1f}% | {100 * ma['R']['mean']:.1f}% | {100 * c2['share_worse_than_stay_R']:.1f}% |",
                   (f"| robust plan | {100 * mf['B']['mean']:.1f}% | {100 * lj['h11']['by_rule']['own']['mean_B_after_reply']['mean']:.1f}% | "
                    f"{100 * lj['h11']['by_rule']['own']['D2']['share_worse_than_stay_B']:.1f}% |" if 'h11' in lj else f"| robust plan | {100 * mf['B']['mean']:.1f}% | | |"), '',
                   f"Over the {g2['n_passes']:,} passes, R minus S after the reply is {c1['mean_R_minus_S']:+.4f} {ci(c1['ci'], 4)}, and R's share worse than staying put "
                   f"minus S's is {100 * c2['R_minus_S']:+.1f} points [{100 * c2['ci'][0]:+.1f}, {100 * c2['ci'][1]:+.1f}]; gate 2 {'passed' if g2['passed'] else 'did not pass'}. "
                   f"The reply is the one the hand-built model chose, stored with the plans, not a reply searched under the learned model.", '']
            h = lj.get('h11')
            if h:   # H11, the robust plan after the solver's own reply to its spots, against S (acup.learned_judge reply_b and h11)
                o, lg, rc = h['by_rule']['own'], h['by_rule']['larger'], h['reply_checks']
                md += [f"H11 scores the robust plan after the solver's own reply to its spots, the reply rule of the stored replies of staying put and S. "
                       f"B minus S after the reply is {o['D1']['mean_B_minus_S']:+.4f} {ci(o['D1']['ci'], 4)}, and B's share worse than staying put minus S's is "
                       f"{100 * o['D2']['B_minus_S']:+.1f} points [{100 * o['D2']['ci'][0]:+.1f}, {100 * o['D2']['ci'][1]:+.1f}]; H11 {'passed' if h['passed'] else 'did not pass'}. "
                       f"With the larger of the two replies for B, not part of the verdict, {lg['D1']['mean_B_minus_S']:+.4f} {ci(lg['D1']['ci'], 4)} and "
                       f"{100 * lg['D2']['B_minus_S']:+.1f} points [{100 * lg['D2']['ci'][0]:+.1f}, {100 * lg['D2']['ci'][1]:+.1f}]. The stored value at 3.5 m is "
                       f"recomputed at the stored spots within {max(rc['largest_abs_difference'].values()):.1e}.", '']
        else:
            md.append('')
    mv = _load(R / 'robust' / 'moved_v0' / 'summary.json')
    if mv:   # the stored plans judged again with the moved defenders standing still
        num.update(_flat('moved_v0', mv))
        md += ['## Moved defenders standing still', '',
               f"The stored S, R and Ua spots judged again with the velocity of every moved defender set to zero, not searched again ({mv['n_passes']} passes, acup.moved_v0).", '',
               '| Reach of the reaction | Staying put | S | S, standing | R | R, standing | Ua | Ua, standing | Ua removes beyond S | standing |',
               '|---|---|---|---|---|---|---|---|---|---|']
        rks = [k for k in mv if k == 'D' or k.replace('.', '', 1).isdigit()]
        for rk in rks:
            e = mv[rk]
            md.append(f"| {'attack still' if rk == 'D' else rk + ' m'} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['S_v0']:.2f} | {100 * e['R']:.2f} | {100 * e['R_v0']:.2f} | "
                      f"{100 * e['Ua']:.2f} | {100 * e['Ua_v0']:.2f} | {_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {_gpct(e['Ua_v0_over_S_v0'], e['Ua_v0_over_S_v0_ci'])} |")
        # the share of passes ending worse than staying put, with no threshold and by a point or more, as the velocity kept and set to zero
        md += ['', 'Passes ending worse than staying put (%), at all and by a point or more, with the velocity kept and set to zero (standing).', '',
               '| Reach of the reaction | S worse | standing | S by 1 pt | standing | R worse | standing | R by 1 pt | standing | Ua worse | standing | Ua by 1 pt | standing |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for rk in rks:
            e = mv[rk]
            md.append(f"| {'attack still' if rk == 'D' else rk + ' m'} | " + ' | '.join(_pct(e[f'{p}{v}_worse{t}'], d=2) for p in ('S', 'R', 'Ua') for t in ('', '_1pp') for v in ('', '_v0')) + ' |')
        md.append('')
    va = v0s_arrays(R)
    if va:   # the plans searched again with the moved defenders standing still (acup.moved_v0_search, reproduce.sh 6b), keys moved_v0_search.*
        vs = v0s_core(*va)
        num.update(_flat('moved_v0_search', vs))
        md += v0s_md(vs) + ['']
    jt = _load(R / 'robust' / 'jitter' / 'summary.json')
    if jt:
        num.update(_flat('jitter', jt))
        md += ['## Placement error', '',
               f"Every moved defender's spot moved at random within {jt['jitter_m']} m, {jt['draws']} draws per pass and plan, one pass in {jt['every']} ({jt['n_passes']} passes, acup.jitter).", '',
               '| Reach of the reaction | Staying put | S exact | S moved | Ua exact | Ua moved | Ua removes beyond S, exact | moved | S worse, exact | moved | Ua worse, exact | moved |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for rad, lab in (('0.875', '0.875 m'), ('3.5', '3.5 m')):
            e = jt[rad]
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['S_jit']:.2f} | {100 * e['Ua']:.2f} | {100 * e['Ua_jit']:.2f} | {_gpct(e['Ua_over_S'])} | {_gpct(e['Ua_over_S_jit'])} | "
                      f"{_pct(e['S_worse'])} | {_pct(e['S_jit_worse'])} | {_pct(e['Ua_worse'])} | {_pct(e['Ua_jit_worse'])} |")
        md.append('')
    rm = _load(R / 'robust' / 'real_moves' / 'summary.json')
    num['real_moves.draws'] = DRAWS   # a setting of the code, which acup.verify reads from the table's meta; written on a run over some of the matches too
    if rm:
        num.update(_flat('real_moves', rm))
        md += ['## The plans against real movement, no search', '',
               f"Each reacting receiver at the centre of his run plus a real deviation drawn from the receivers of the other passes of the same match "
               f"({rm['draws']} draws per pass, {rm['n_passes']} passes, acup.real_moves); nothing is searched. The check row puts every receiver at his own position "
               "and gives the danger with the attack still. Worse than staying put is read on the mean of the draws of each pass, and on single draws.", '',
               '| | Staying put | S | R | Ua | Ua removes beyond S | R removes beyond S | S worse | R worse | Ua worse | S worse by a point | Ua worse by a point | S worse, single draws | Ua worse, single draws |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lab, e in (('real deviations, shuffled within the match', rm['real_moves']), ('own positions (check)', rm['check_frozen'])):
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | "
                      f"{_gpct(e['R_over_S'], e['R_over_S_ci'])} | {_pct(e['S_worse'], d=2)} | {_pct(e['R_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} | "
                      f"{_pct(e['S_worse_1pp'], d=2)} | {_pct(e['Ua_worse_1pp'], d=2)} | {_pct(e['S_worse_draws'], d=2) if 'S_worse_draws' in e else ''} | "
                      f"{_pct(e['Ua_worse_draws'], d=2) if 'Ua_worse_draws' in e else ''} |")
        md.append('')
    rc = _load(R / 'robust' / 'real_moves_centre' / 'summary.json')
    if rc:   # a static plan that does not peek: the receivers at the centres of their runs when it is searched
        num.update(_flat('real_moves.centre', rc))
        md += ['## A static plan that does not peek, against real movement', '',
               f"S_c is the static search with the reacting receivers at the centres of their runs, where their state one second before release was "
               f"taking them, everyone else as recorded (acup.real_moves_centre, {rc['n_passes']} passes, the same {rc['draws']} draws per pass as above). "
               f"Its spots are {rc['dist_S_c_to_S_m']:.1f} m from S on average.", '',
               '| | Staying put | S | S_c | R | Ua | Ua removes beyond S_c | Ua minus S_c (points) | S_c removes beyond S | S worse | S_c worse | Ua worse | S_c worse, single draws | Ua worse, single draws |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lab, e in (('real deviations, shuffled within the match', rc['real_moves']), ('attack still, real positions', rc['frozen'])):
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['S_c']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | "
                      f"{_gpct(e['Ua_over_S_c'], e['Ua_over_S_c_ci'], d=1)} | {e['Ua_minus_S_c_pp']:+.2f} [{e['Ua_minus_S_c_pp_ci'][0]:+.2f}, {e['Ua_minus_S_c_pp_ci'][1]:+.2f}] | "
                      f"{_gpct(e['S_c_over_S'], e['S_c_over_S_ci'], d=1)} | {_pct(e['S_worse'], d=2)} | {_pct(e['S_c_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} | "
                      f"{_pct(e['S_c_worse_draws'], d=2) if 'S_c_worse_draws' in e else ''} | {_pct(e['Ua_worse_draws'], d=2) if 'Ua_worse_draws' in e else ''} |")
        md += ['', f"Under the draws Ua's mean is below S_c's in {rc['real_moves']['matches_Ua_below_S_c']} of 20 matches.", '']
    sca = _load(R / 'robust' / 'sc_agree' / 'summary.json')
    if sca:   # our per-receiver values against SkillCorner's passing-option values (acup.sc_agree)
        num.update(_flat('sc_agree', sca))
        g = sca['frame_gap']
        md += ['## Our receiver values against SkillCorner\'s passing options', '',
               f"Each SkillCorner passing option of an analysed pass paired with our row for the same player at the release frame (acup.sc_agree), "
               f"{sca['all']['n_pairs']:,} pairs on {sca['all']['n_passes']:,} passes. A served option's values are at the pass ({_pct(g['targeted_share_0'])} at our frame); "
               f"an unserved one's at SkillCorner's own passing moment, within {sca['frame_near']} frames of ours for {_pct(g['share_within_near'])} of all pairs. "
               "Spearman over all pairs; Kendall's tau-b of the two orderings within a pass (three options or more, mean over matches); the share of those passes where both "
               "rank the same option first (chance in brackets); the Spearman given the receiver's place (each rank minus its mean over the 40 nearest pairs in place and "
               "distance from the ball), and given the pass (the 40 nearest pairs in the ball's place and the receiver's). Our threat depends on the place alone, "
               "so its last two columns show how much place each leaves in.", '',
               '| Pairs | Measure | n | Spearman | Within a pass, tau | Same first option | Given distance | Given the place | Given the pass |',
               '|---|---|---|---|---|---|---|---|---|']
        for lab, key in (('all', 'all'), (f"within {sca['frame_near']} frames", 'near'), ('unserved, within that', 'unserved_near')):
            b = sca[key]
            for name, nm in (('success', 'our p, xpass_completion'), ('threat', 'our V, xthreat'), ('choice', 'our w, passing_option_score')):
                e = b[name]
                md.append(f"| {lab} | {nm} | {b['n_pairs']:,} | {e['spearman']:.2f} [{e['spearman_ci'][0]:.2f}, {e['spearman_ci'][1]:.2f}] | "
                          f"{e['within_tau']:.2f} [{e['within_tau_ci'][0]:.2f}, {e['within_tau_ci'][1]:.2f}] | {_pct(e['within_top_same'])} ({_pct(e['within_top_same_chance'])}) | "
                          f"{e['partial_spearman_given_distance']:.2f} | {e['knn_place']:.2f} [{e['knn_place_ci'][0]:.2f}, {e['knn_place_ci'][1]:.2f}] | "
                          f"{e['knn_pass']:.2f} [{e['knn_pass_ci'][0]:.2f}, {e['knn_pass_ci'][1]:.2f}] |")
        md.append('')
    rl = _load(R / 'robust' / 'roles' / 'summary.json')
    if rl:   # how the two plans move defenders, by the defender's position (acup.roles)
        num.update(_flat('roles', rl))
        lab = dict(centre_back='Centre-back', full_back='Full-back', defensive_mid='Defensive midfielder', wide_mid='Wide midfielder', attacking_mid='Attacking midfielder',
                   wide_attacker='Wide attacker', centre_forward='Centre-forward', all='All')
        f2 = lambda e: f"{e['mean']:+.2f}" if e.get('n') else '-'   # noqa: E731
        md += ['## How the plans move defenders, by position', '',
               f"Every moved defender of every pass ({rl['n']:,}), his position from SkillCorner's role for the match (acup.roles). Metres, static plan and robust plan "
               "side by side: how far he moves, the part of that move towards his own goal line, towards the ball and towards the nearer touchline, and how much nearer "
               "(negative) he ends to the line from the ball to the main threat than where he stood; the last column is the robust plan's spot against the static plan's "
               "for the same defender, with the interval over matches.", '',
               '| Position | n | Move | Towards own goal | Towards the ball | Towards the touchline | To the main threat\'s line | Robust minus static, to that line |',
               '|---|---|---|---|---|---|---|---|']
        for g, e in rl['groups'].items():
            S, Bq, d = e['S'], e['B'], e['lane_robust_minus_static']
            md.append(f"| {lab.get(g, g)} | {e['n']:,} | {S['move']['mean']:.2f}, {Bq['move']['mean']:.2f} | {f2(S['to_goal'])}, {f2(Bq['to_goal'])} | {f2(S['to_ball'])}, {f2(Bq['to_ball'])} | "
                      f"{f2(S['outward'])}, {f2(Bq['outward'])} | {f2(S['lane'])}, {f2(Bq['lane'])} | {d['mean']:+.2f} [{d['ci'][0]:+.2f}, {d['ci'][1]:+.2f}] |")
        md.append('')
    rln = _load(R / 'robust' / 'real_lane' / 'summary.json')
    if rln:   # in the real matches, the main threat's lane at the release and the shots that followed (acup.real_lane, defined beforehand)
        num.update(_flat('real_lane', rln))
        md += ['## In the real matches, the main threat\'s lane at the release and the shots that followed', '',
               f"Defined before looking at the outcome (acup.real_lane). For each of {rln['n_passes']:,} passes, how far the nearest outfield defender stood from the line from the "
               "ball to where the main threat's run was taking him, with the model's lane function (2 m left out at each end, capped at 4 m) and with no end left out. "
               "Shot after the pass (lead_to_shot), exposed passes against the others in the same of nine cells of the ball's place, weighted to the exposed passes' cells, "
               "with the interval over matches. Borne out only if the three thresholds point the same way and no interval holds 0.", '',
               '| Lane | Open by at least | Passes | Shot rate | Others | Difference, same cell (points) |', '|---|---|---|---|---|---|']
        for key, lab in (('trim', 'model\'s lane'), ('full', 'no end left out')):
            for t, z in rln[key]['by_threshold'].items():
                md.append(f"| {lab} | {t} m | {z['n_exposed']:,} | {_pct(z['shot_rate_exposed'])} | {_pct(z['shot_rate_other'])} | "
                          f"{100 * z['diff']:+.1f} [{100 * z['diff_ci'][0]:+.1f}, {100 * z['diff_ci'][1]:+.1f}] |")
        mo = rln['models']
        md += ['', f"The rule fixed beforehand is {'met' if rln['trim']['borne_out'] else 'not met'} for the model's lane and {'met' if rln['full']['borne_out'] else 'not met'} with no end left out. "
               f"Logistic models of the shot with each match left out, AUC {mo['auc_cells']:.3f} with the ball's cell alone, {mo['auc_cells_plus_trim']:.3f} with the model's "
               f"lane added and {mo['auc_cells_plus_full']:.3f} with the untrimmed one.", '']
    lrl = _load(R / 'robust' / 'lane_rule' / 'summary.json')
    if lrl:   # the pass success model's lane term in the real passes (acup.lane_rule); an association, defenders do not stand at random
        num.update(_flat('lane_rule', lrl))
        mo, dt = lrl['model'], lrl['data']
        md += ['## The lane term in the real passes', '',
               f"Every attacking-third pass ({lrl['n_attacking_third']:,}), the nearest defender's distance to the line of the pass with 2 m left out at each end and capped at "
               f"{mo['lane_open_m']:g} m, the success model's own lane feature (acup.lane_rule). Real success of passes with a defender on the line against passes whose line is open "
               f"(the cap), inside tenths of the success predicted without the lane term, each match left out of the fit that predicts it, with the interval over matches "
               f"({dt['n_boot']:,} resamples, seed {dt['seed']}).", '',
               '| Line taken within | Tenths weighted by | On the line | Open | Success on the line | Success open | Open minus on the line, same tenth (points) | Tenths where on the line is lower |',
               '|---|---|---|---|---|---|---|---|']
        for key in ('main', 'threshold_0_5', 'threshold_1_5', 'harmonic'):
            e = dt[key]
            md.append(f"| {e['threshold_m']:g} m | {e['weights']} | {e['n_on']:,} | {dt['n_open']:,} | {_pct(e['raw_on'])} | {_pct(dt['raw_open'])} | "
                      f"{e['diff_pp']:+.1f} [{e['ci95_pp'][0]:+.1f}, {e['ci95_pp'][1]:+.1f}] | {e['tenths_on_lower']} of {e['tenths_with_both']} |")
        md += ['', f"The model's own reading, with each match left out and the control grid fixed at the full fit's set ({lrl['grid_index']}), predicts the same passes at "
               f"{_pct(mo['p_on_mean'])} with the line taken at {mo['lane_on_m']:g} m and {_pct(mo['p_open_mean'])} with it open, {mo['diff_pp']:.1f} points apart; the lane "
               f"coefficient is {mo['lane_coef_min']:.2f} to {mo['lane_coef_max']:.2f} per metre over the 20 fits. Defenders do not stand at random, so these are associations, "
               "not the effect of moving a defender onto the line.", '']
    oos = _load(R / 'robust' / 'out_of_sample' / 'summary.json')
    if oos:   # the stored set-ups judged again under two tests they were not built for (acup.out_of_sample)
        num.update(_flat('out_of_sample', oos))
        md += ['## Two tests the plans were not built for', '', "The stored spots judged again, nothing searched (acup.out_of_sample)."]
        if 'pool' in oos:
            pq = oos['pool']
            md += ['', f"Real movement with each receiver's deviation drawn from the other 19 matches instead of his own match, the same seeds and "
                   f"{pq['draws']} draws per pass ({pq['n_passes']} passes). The own-match row is the published test recomputed from the stored spots.", '',
                   '| Pool | Staying put | S | S_c | E | B | S worse | S_c worse | E worse | B worse | S worse, single draws | S_c worse, single draws | B worse, single draws | B minus S_c (points) | B removes beyond S_c | Matches B below S_c |',
                   '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
            for lab, e in (('own match', pq['own_match']), ('other 19 matches', pq['other_matches'])):
                sd = lambda p, e=e: _pct(e[p + '_worse_draws'], d=2) if p + '_worse_draws' in e else ''
                md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['S_c']:.2f} | {100 * e['E']:.2f} | {100 * e['B']:.2f} | "
                          f"{_pct(e['S_worse'], d=2)} | {_pct(e['S_c_worse'], d=2)} | {_pct(e['E_worse'], d=2)} | {_pct(e['B_worse'], d=2)} | {sd('S')} | {sd('S_c')} | {sd('B')} | "
                          f"{e['robust_minus_S_c_pp']:+.2f} [{e['robust_minus_S_c_pp_ci'][0]:+.2f}, {e['robust_minus_S_c_pp_ci'][1]:+.2f}] | "
                          f"{_gpct(e['robust_over_S_c'], e['robust_over_S_c_ci'], d=1)} | {e['matches_robust_below_S_c']} of {e['n_matches']} |")
        if 'centre' in oos:
            cq = oos['centre']
            md += ['', f"The reaction with each receiver's disc centred where he stood at release instead of where his run was taking him, judged as everywhere "
                   f"({cq['n_passes']} passes); the run-centre rows are the published values on the same passes.", '',
                   '| Radius | Disc centre | Staying put | S | B | S worse | B worse | S worse by a point | B worse by a point | B removes beyond S | B minus S (points) |',
                   '|---|---|---|---|---|---|---|---|---|---|---|']
            for rk, v in cq['radii'].items():
                for lab, e in (('run', v['run_centre']), ('release', v['release_centre'])):
                    md.append(f"| {rk} m | {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['B']:.2f} | {_pct(e['S_worse'], d=2)} | {_pct(e['B_worse'], d=2)} | "
                              f"{_pct(e['S_worse_1pp'], d=2)} | {_pct(e['B_worse_1pp'], d=2)} | {_gpct(e['robust_over_S'], e['robust_over_S_ci'], d=1)} | {e['robust_minus_S_pp']:+.2f} |")
        md.append('')
    ep = _load(R / 'robust' / 'expected_plan' / 'summary.json')
    if ep:   # the plan made for real movement (E), one pass in five
        num.update(_flat('expected_plan', ep))
        t = ep['test']
        md += ['## A plan made for real movement', '',
               f"E is the static plan's search with the objective changed to the mean danger over 20 draws of real movement (planning draws apart from the test draws), "
               f"from three starts ({ep['n_passes']} passes, acup.expected_plan). Test draws:", '',
               '| Staying put | S | S_c | R | Ua | E | E removes beyond S_c | Ua removes beyond S_c | Ua minus E (points) | S worse | S_c worse | Ua worse | E worse |', '|---|---|---|---|---|---|---|---|---|---|---|---|---|',
               f"| {100 * t['stay']:.2f} | {100 * t['S']:.2f} | {100 * t['S_c']:.2f} | {100 * t['R']:.2f} | {100 * t['Ua']:.2f} | {100 * t['E']:.2f} | {_gpct(t['E_over_S_c'], t['E_over_S_c_ci'], d=1)} | "
               f"{_gpct(t['Ua_over_S_c'], t['Ua_over_S_c_ci'], d=1)} | {t['Ua_minus_E_pp']:+.2f} [{t['Ua_minus_E_pp_ci'][0]:+.2f}, {t['Ua_minus_E_pp_ci'][1]:+.2f}] | "
               f"{_pct(t['S_worse'], d=2)} | {_pct(t['S_c_worse'], d=2)} | {_pct(t['Ua_worse'], d=2)} | {_pct(t['E_worse'], d=2)} |", '',
               'The same plans after the reaction (judged as everywhere):', '',
               '| Reach of the reaction | Staying put | S | S_c | R | Ua | E | S worse | S_c worse | Ua worse | E worse | E worse by a point |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for rk in ('0.875', '1.75', '2.5', '3.5', '5.25'):
            e = ep['stress_' + rk]
            md.append(f"| {rk} m | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['S_c']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {100 * e['E']:.2f} | "
                      f"{_pct(e['S_worse'])} | {_pct(e['S_c_worse'])} | {_pct(e['Ua_worse'], d=2)} | {_pct(e['E_worse'])} | {_pct(e['E_worse_1pp'])} |")
        md.append('')
    rr = _load(R / 'robust' / 'robust_restart' / 'summary.json')
    if rr:   # the robust search started again from its own spots
        num.update(_flat('robust_restart', rr))
        md += ['## The reaction-only search started again from its own spots', '',
               f"On {rr['n_passes']} passes of the one-in-five sample the reaction-only plan's search, started from its stored spots with its own objective, moved the defenders "
               f"in {rr['n_moved']}; the objective fell by {rr['mean_obj_drop_pp']:.3f} points on average and by {rr['max_obj_drop_pp']:.2f} at most; after the reaction within 3.5 m "
               f"the passes that moved changed by " + ', '.join(f'{v:+.2f}' for v in rr['moved_change_35_pp']) + ' points (acup.robust_restart). A small sample.', '']
    bp = _load(R / 'robust' / 'blend_plan' / 'summary.json')
    if bp and bp.get('lams'):   # plans between E and Ua
        # weighted by how far real receivers change course, as radius.data_weighted: the mean danger and the share worse than staying
        # put of each radius, each weighted (not the share of passes whose weighted danger is worse)
        for b_ in bp['lams'].values():
            ks = ['stress_' + ('D' if r == 0 else f'{r:g}') for r in (0.0, 0.875, 1.75, 3.5)]
            if not all(k in b_ for k in ks):
                continue
            ps = [q for q in ('stay', 'S', 'S_c', 'Ua', 'E', 'B') if q in b_[ks[0]]]
            b_['data_weighted'] = {q + t: float(sum(w * b_[k][q + t] for w, k in zip(DATA_WEIGHTS, ks))) for q in ps for t in ('',) + (('_worse', '_worse_1pp') if q != 'stay' else ())}
        num.update(_flat('blend_plan', bp))
        md += ['## Plans between the plan made for real movement and the reaction-only plan (lam 0.5 is the robust plan)', '',
               'lam times the mean danger over the planning draws of real movement plus (1 - lam) times the mean danger after the solver\'s reactions within 0.875, 1.75 and 3.5 m, '
               'searched like the reaction-only plan from the best of three set-ups (where they stood, Ua, E), one search per lam (E itself had three searches) (acup.blend_plan).', '',
               '| lam | Passes | Test draws, blend | Ua | E | S_c | Blend worse than staying put (draws) | After the reaction within 3.5 m, blend | Ua | E | S_c | Blend worse (3.5 m) | by a point |',
               '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
        for lam, b_ in bp['lams'].items():
            t, e = b_['test'], b_['stress_3.5']
            md.append(f"| {lam} | {b_['n_passes']} | {100 * t['B']:.2f} | {100 * t['Ua']:.2f} | {100 * t['E']:.2f} | {100 * t['S_c']:.2f} | {_pct(t['B_worse'], d=2)} | "
                      f"{100 * e['B']:.2f} | {100 * e['Ua']:.2f} | {100 * e['E']:.2f} | {100 * e['S_c']:.2f} | {_pct(e['B_worse'], d=2)} | {_pct(e['B_worse_1pp'], d=2)} |")
        md.append('')
        for lam, b_ in bp['lams'].items():
            dw = b_.get('data_weighted')
            if dw:
                md.append(f"Weighted by how far real receivers change course (as the radius table), lam {lam}: mean danger " + ', '.join(f"{q} {100 * dw[q]:.2f}" for q in ('stay', 'S', 'S_c', 'Ua', 'E', 'B') if q in dw)
                          + '; worse than staying put ' + ', '.join(f"{q} {_pct(dw[q + '_worse'], d=2)} ({_pct(dw[q + '_worse_1pp'], d=2)} by a point)" for q in ('S', 'S_c', 'Ua', 'E', 'B') if q + '_worse' in dw) + '.')
        md.append('')
    ov = _load(R / 'robust' / 'overlap' / 'summary.json')
    if ov:
        num.update(_flat('overlap', ov))
        md += ['## Players almost on top of each other', '',
               f"The model treats players as points. Share of passes where two reacting receivers end within {ov['near_m']:g} m of each other after the reaction within 3.5 m "
               f"(the larger of the two reactions), and where two moved defenders stand within {ov['near_m']:g} m of each other ({ov['n_passes']} passes, acup.overlap).", '',
               '| | Staying put | S | R | Ua |', '|---|---|---|---|---|',
               '| two receivers within 1 m after the reaction | ' + ' | '.join(f"{_pct(ov['receivers_after_reply'][k])} ({ov['receivers_after_reply_n'][k]})" for k in ('actual', 'S', 'R', 'Ua')) + ' |',
               '| two moved defenders within 1 m | ' + ' | '.join(f"{_pct(ov['defenders'][k])} ({ov['defenders_n'][k]})" for k in ('actual', 'S', 'R', 'Ua')) + ' |', '']
    ro = _load(R / 'robust' / 'reply_orders' / 'summary.json')
    if ro:
        num.update(_flat('reply_orders', ro))
        a0, a1 = ro['stored'], ro['best_order']
        md += ['## The order of the receivers in the reaction', '',
               f"Every order of the reacting receivers (up to 24) for both reaction searches, the highest kept, one pass in {ro['every']} ({ro['n_passes']} passes, acup.reply_orders).", '',
               '| Reaction | Staying put | S | R | Ua | Ua removes beyond S | R removes beyond S | S worse than staying put | R worse | Ua worse |', '|---|---|---|---|---|---|---|---|---|---|']
        for lab, e in (('scene order (stored)', a0), ('best of all orders', a1)):
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['Ua_over_S'])} | {_gpct(e['R_over_S'])} | {_pct(e['S_worse'])} | {_pct(e['R_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} |")
        md += ['', 'Passes where another order finds a higher reaction, ' + '; '.join(f"{lab} {ro[k]['n_higher']} ({_pct(ro[k]['share_higher'])}, mean {ro[k]['mean_pp']:.2f} points, at most {ro[k]['max_pp']:.1f})"
                                                                              for lab, k in (('staying put', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R'), ('Ua', 'BR_Ua'))) + '.', '']
    rr = _load(R / 'robust' / 'reply_orders' / 'summary_robust.json')
    if rr:   # the robust plan on the same passes (acup.reply_orders --robust), keys reply_orders_robust.*
        num.update(_flat('reply_orders_robust', rr))
        md += [f"The robust plan (lam 0.5) on the same {rr['n_passes']} passes, every order of its reacting receivers, next to staying put and S.", '',
               '| Reaction | Staying put | S | Robust | Robust removes beyond S | S worse than staying put | Robust worse |', '|---|---|---|---|---|---|---|']
        for lab, k in (('scene order (stored)', 'stored'), ('best of all orders', 'best_order')):
            e = rr[k]
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['robust']:.2f} | {_gpct(e['robust_over_S'])} | {_pct(e['S_worse'])} | {_pct(e['robust_worse'], d=2)} |")
        b = rr['BR_B']
        md += ['', f"Passes where another order finds a higher reaction to the robust plan, {b['n_higher']} ({_pct(b['share_higher'])}, mean {b['mean_pp']:.2f} points, "
                   f"at most {b['max_pp']:.1f}; {b['n_higher_1pp']} by more than a point).", '']
    ra = _load(R / 'robust' / 'reply_orders_all' / 'summary.json')
    if ra:   # every order on every pass (acup.reply_orders --every 1), keys reply_orders_all.*; the scene order is the main result
        num.update(_flat('reply_orders_all', ra))
        md += [f"The same on every pass ({ra['n_passes']} passes, acup.reply_orders --every 1).", '',
               '| Reaction | Staying put | S | R | Ua | Ua removes beyond S | R removes beyond S | S worse than staying put | R worse | Ua worse |', '|---|---|---|---|---|---|---|---|---|---|']
        for lab, e in (('scene order (stored)', ra['stored']), ('best of all orders', ra['best_order'])):
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | {_gpct(e['Ua_over_S'])} | {_gpct(e['R_over_S'])} | {_pct(e['S_worse'])} | {_pct(e['R_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} |")
        md += ['', 'Passes where another order finds a higher reaction, ' + '; '.join(f"{lab} {ra[k]['n_higher']} ({_pct(ra[k]['share_higher'])}, mean {ra[k]['mean_pp']:.2f} points, at most {ra[k]['max_pp']:.1f})"
                                                                              for lab, k in (('staying put', 'BR0'), ('S', 'BR_S'), ('R', 'BR_R'), ('Ua', 'BR_Ua'))) + '.', '']
    rb = _load(R / 'robust' / 'reply_orders_all' / 'summary_robust.json')
    if rb:   # the robust plan on every pass, keys reply_orders_all_robust.*
        num.update(_flat('reply_orders_all_robust', rb))
        md += [f"The robust plan on every pass ({rb['n_passes']} passes).", '',
               '| Reaction | Staying put | S | Robust | Robust removes beyond S | S worse than staying put | Robust worse |', '|---|---|---|---|---|---|---|']
        for lab, k in (('scene order (stored)', 'stored'), ('best of all orders', 'best_order')):
            e = rb[k]
            md.append(f"| {lab} | {100 * e['stay']:.2f} | {100 * e['S']:.2f} | {100 * e['robust']:.2f} | {_gpct(e['robust_over_S'])} | {_pct(e['S_worse'])} | {_pct(e['robust_worse'], d=2)} |")
        b = rb['BR_B']
        md += ['', f"Passes where another order finds a higher reaction to the robust plan, {b['n_higher']} ({_pct(b['share_higher'])}, mean {b['mean_pp']:.2f} points, "
                   f"at most {b['max_pp']:.1f}; {b['n_higher_1pp']} by more than a point).", '']
    bo = bestof_section(rows)
    num.update(_flat('bestof', bo))
    st_, bb = bo['stored'], bo['bestof']
    md += ['## The defence searches are local too', '',
           f"With the attack still the reaction-only spots score lower than the static ones in {bo['n_Ua_below_S_frozen']} passes ({bo['n_Ua_below_S_frozen_1pp']} by more than a point, at most "
           f"{bo['max_Ua_below_S_frozen_pp']:.1f}), and the fixed-reach spots in {bo['n_R_below_S_frozen']}; the static search, started from where the defenders stood, misses them. "
           f"A bound at no cost, each pass taking the best of the three stored set-ups for each plan's own target (S replaced in {bo['n_static_replaced']} passes, Ua in {bo['n_robust_replaced']}).", '',
           '| | S after the reaction (3.5 m) | Ua | Ua removes beyond S (3.5 m) | Weighted by real deviation | S worse than staying put | Ua worse |', '|---|---|---|---|---|---|---|',
           f"| stored plans | {100 * st_['S']:.2f} | {100 * st_['Ua']:.2f} | {_gpct(st_['Ua_over_S'], st_['Ua_over_S_ci'])} | {_gpct(st_['weighted_Ua_over_S'], st_['weighted_Ua_over_S_ci'])} | {_pct(st_['S_worse'], d=2)} | {_pct(st_['Ua_worse'], d=2)} |",
           f"| best of the three | {100 * bb['S']:.2f} | {100 * bb['Ua']:.2f} | {_gpct(bb['Ua_over_S'], bb['Ua_over_S_ci'])} | {_gpct(bb['weighted_Ua_over_S'], bb['weighted_Ua_over_S_ci'])} | {_pct(bb['S_worse'], d=2)} | {_pct(bb['Ua_worse'], d=2)} |", '']
    bms = blend_multistart_section(R, rows, 0.5)
    if bms:   # the blend plan lam 0.5 and the static plan, both after the symmetric multistart (new keys, multistart_lam0.5.*)
        num.update(_flat('multistart_lam0.5', bms))
        md += [f"## The robust plan after its own multistart, against the static plan after its own", '',
               f"The robust plan's search started again from S and R where they beat it on its objective ({bms['n_blend_changed']} passes changed), the static plan after its multistart "
               f"and then started from the robust spots ({bms['n_static_from_blend_changed']} passes changed) (acup.blend_multistart).", '',
               '| True radius | robust plan | stored | S | stored | robust plan removes beyond S | stored spots against stored spots | robust plan worse than staying put | S worse |', '|---|---|---|---|---|---|---|---|---|']
        for rk, e in bms['radii'].items():
            md.append(f"| {rk} m | {100 * e['B']:.2f} | {100 * e['B_stored']:.2f} | {100 * e['S']:.2f} | {100 * e['S_stored']:.2f} | {_gpct(e['B_over_S'], e['B_over_S_ci'])} | "
                      f"{_gpct(e['B_stored_over_S_stored'], e['B_stored_over_S_stored_ci'])} | {_pct(e['B_worse'], d=2)} | {_pct(e['S_worse'])} |")
        md.append('')
    for nm, f in (('moved_v0_lam0.5', R / 'robust' / 'moved_v0' / 'summary_lam0.5.json'), ('jitter_lam0.5', R / 'robust' / 'jitter' / 'summary_lam0.5.json'),
                  ('offside_tol0_lam0.5', R / 'robust' / 'offside_tol0' / 'summary_lam0.5.json')):
        sm = _load(f)
        if sm and nm == 'offside_tol0_lam0.5':   # match bootstrap intervals for the robust plan's gain with no tolerance, as for Ua
            T0 = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'offside_tol0' / 'judged.jsonl'))}
            TB = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'offside_tol0' / 'judged_lam0.5.jsonl'))}
            kk = [(q['match'], q['event_id']) for q in rows]; tb_ = _boot_idx(np.array([k[0] for k in kk]))
            for rk in ('0.875', '3.5'):
                st0, s0, b0 = (np.array([T0[k]['stay'][rk] for k in kk]), np.array([T0[k]['S'][rk] for k in kk]), np.array([TB[k]['B'][rk] for k in kk]))
                sm[rk]['B_over_S_ci'] = _ci(tb_, lambda ix: float((st0[ix] - b0[ix]).mean() / (st0[ix] - s0[ix]).mean() - 1))
            from .cases import FEATURED
            for fi, fk in enumerate(FEATURED):   # each featured pass in that run (featured for the main one, featured_<match>_<event> for the others)
                f8b = TB.get(fk)
                if f8b:
                    sm['featured' if fi == 0 else f'featured_{fk[0]}_{fk[1]}'] = dict(B=f8b['B']['3.5'], B_0875=f8b['B']['0.875'], B_D=f8b['B']['D'])
        if sm:   # the blend plan lam 0.5 in the checks that judge stored spots again (new keys; the Ua versions stay as they are)
            num.update(_flat(nm, sm))
            e = sm.get('3.5', {})
            md.append(f"The robust plan (B in the keys), {nm.replace('_lam0.5', '').replace('_', ' ')} check ({sm.get('n_passes')} passes), after the reaction within 3.5 m, "
                      + ', '.join(f"{k} {(v if k.endswith('_pp') else 100 * v):.2f}" for k, v in e.items() if isinstance(v, float) and not k.endswith('_ci')) + '.')   # keys ending _pp are points already
    md.append('')
    if rows_b is not None:   # small facts about the robust plan that KNOWN_ISSUES quotes (keys robust_extra.*)
        Bx = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl'))}
        k35 = TRUE_RADII.index(3.5)
        S0 = np.array([q['by_radius']['S'][0] for q in rows]); B0 = np.array([q['by_radius']['Ua'][0] for q in rows_b])
        gap = np.array([q['by_radius']['Ua'][k35] - q['by_radius']['stay'][k35] for q in rows_b]) * 100
        i_ = int(np.argmax(gap)); w1 = gap >= 1 - 1e-10
        starts = [Bx[(q['match'], q['event_id'])]['start'] for q in rows_b]
        ex = dict(frozen_below_S=dict(n=int(np.sum(S0 - B0 > 1e-12)), n_1pp=int(np.sum(S0 - B0 > 0.01)), max_pp=float((S0 - B0).max() * 100)),
                  worse_at_3_5=dict(n=int(np.sum(gap > 1e-7)), n_1pp=int(w1.sum()), max_pp=float(gap[i_]), max_pass=f"{rows_b[i_]['match']} {rows_b[i_]['event_id']}",
                                    n_1pp_started_from_E=int(sum(starts[j] == 'E' for j in np.where(w1)[0]))),
                  started_from={w: starts.count(w) for w in ('stay', 'Ua', 'E')},
                  defenders_within_1m=float(np.mean([any(math.hypot(a[0] - b[0], a[1] - b[1]) < 1.0 for a, b in itertools.combinations(Bx[(q['match'], q['event_id'])]['spots'], 2)) for q in rows])))
        msl = _load(R / 'robust' / f'multistart_lam{LAM:g}' / 'summary.json')
        if msl:
            ex['multistart'] = {k: v for k, v in msl.items() if k != 'lam'}
        num.update(_flat('robust_extra', ex))
    sk = _load(R / 'robust' / 'seed_check' / 'summary.json')
    if sk:   # every draw of real movement changed (ACUP_SEED_OFFSET=500000, one pass in five), against the published draws (acup.seed_check)
        num.update(_flat('seed_check', sk))
        pp, nn = sk['published'], sk['new_draws']
        md += [f"Every draw of real movement changed (acup.seed_check, {sk['n_passes']} passes, one in five), after the reaction within 3.5 m the robust plan "
               f"removes {100 * pp['robust_over_S']['3.5']:.1f}% / {100 * nn['robust_over_S']['3.5']:.1f}% more danger than the static plan (published / new draws) and ends worse than "
               f"staying put on {100 * pp['robust_worse']['3.5']:.2f}% / {100 * nn['robust_worse']['3.5']:.2f}%; under each set's test draws it is "
               f"{pp['robust_minus_S_c_pp']:+.2f} / {nn['robust_minus_S_c_pp']:+.2f} points against the static plan that does not peek (S_c), below it in {pp['matches_robust_below_S_c']} / {nn['matches_robust_below_S_c']} of {pp['n_matches']} matches.", '']
    sm_ = _load(R / 'robust' / 'static_margin' / 'summary.json')
    if sm_:   # the static plan searched with a 1 m offside margin and judged under the usual rules (acup.static_margin)
        num.update(_flat('static_margin', sm_))
        from .cases import FEATURED
        for fi, (fm_, fe_) in enumerate(FEATURED):   # each featured pass under the margin plan (run on its own, outside the one-in-five sample), keys static_margin.featured.* for the main one
            fj = R / 'robust' / 'static_margin' / f'judged_{fm_}_{fe_}.jsonl'
            if fj.exists():
                q = json.loads(fj.read_text().splitlines()[0]); br = q['S_margin']['by_radius']; pre = 'static_margin.featured' if fi == 0 else f'static_margin.featured_{fm_}_{fe_}'
                num.update({f'{pre}.frozen': br[0], f'{pre}.r0_875': br[TRUE_RADII.index(0.875)], f'{pre}.r3_5': br[TRUE_RADII.index(3.5)], f'{pre}.test': q['S_margin']['test']})
        r8, r35, td = sm_['radius']['0.875'], sm_['radius']['3.5'], sm_['test_draws']
        md += [f"The static plan searched with a {sm_['margin_m']:g} m offside margin (acup.static_margin, {sm_['n_passes']} passes, judged under the usual 0.2 m rule) ends worse than "
               f"staying put on {100 * r8['S_margin_worse']:.1f}% of passes after the reaction within 0.875 m and {100 * r35['S_margin_worse']:.1f}% within 3.5 m (the static plan "
               f"{100 * r8['S_worse']:.1f}% and {100 * r35['S_worse']:.1f}%); the robust plan removes {100 * r8['robust_over_S_margin']:.0f}% and {100 * r35['robust_over_S_margin']:.0f}% more "
               f"danger than it. Under the test draws of real movement its mean danger is {100 * td['S_margin']:.2f}% against {100 * td['robust']:.2f}% for the robust plan and "
               f"{100 * td['stay']:.2f}% for staying put.", '']
    for rk in ('3.5', '0.875'):   # who is left open and which single move opens him, over the backfiring passes (acup.backfire_explain)
        bx = _load(R / 'robust' / 'backfire_explain' / f'summary_r{rk}.json')
        if bx:
            num.update(_flat(f"backfire_explain.r{rk.replace('.', '_')}", {k: v for k, v in bx.items() if k not in ('candidates', 'candidate_rules', 'rules')}))
    ms_ = _load(R / 'robust' / 'multistart' / 'summary.json')
    if ms_:
        num.update(_flat('multistart', {k: v for k, v in ms_.items()}))
        lab = dict(stored='stored plans', static_only='S started again (every pass)', quick='plus Ua started again where beaten', symmetric='every plan started again on every pass')
        md += ['Each search started again from the other plans\' spots (acup.multistart), the best on each plan\'s own target kept, judged at every radius.', '',
               '| Version | S | R | Ua | Ua removes beyond S (3.5 m) | R removes beyond S | Weighted | S worse | R worse | Ua worse | S losing on its own target | Passes changed S, R, Ua |', '|---|---|---|---|---|---|---|---|---|---|---|---|']
        for k in ('stored', 'static_only', 'quick', 'symmetric'):
            e = ms_.get(k)
            if not e or (k != 'stored' and not any(e['runs'][p]['n_tried'] for p in ('S', 'R', 'Ua'))) or (k == 'symmetric' and not e.get('complete', True)):
                continue   # a version whose runs did not all finish is not shown (its keys say complete false)
            ch = ', '.join(f"{e['runs'][p]['n_changed']} of {e['runs'][p]['n_tried']}" for p in ('S', 'R', 'Ua')) if k != 'stored' else '-'
            md.append(f"| {lab[k]}{'' if k == 'stored' or e.get('complete', True) or k != 'symmetric' else ' (incomplete)'} | {100 * e['S']:.2f} | {100 * e['R']:.2f} | {100 * e['Ua']:.2f} | "
                      f"{_gpct(e['Ua_over_S'], e['Ua_over_S_ci'])} | {_gpct(e['R_over_S'], e['R_over_S_ci'])} | {_gpct(e['weighted_Ua_over_S'], e['weighted_Ua_over_S_ci'])} | "
                      f"{_pct(e['S_worse'], d=2)} | {_pct(e['R_worse'], d=2)} | {_pct(e['Ua_worse'], d=2)} | {e['n_static_loses_frozen']} | {ch} |")
        md.append('')
    # the featured pass and the page's two other featured passes under every danger model variant, at 0.875 m and 3.5 m (keys featured.* for the main
    # example, featured_<match>_<event>.* for the others)
    from .cases import FEATURED
    for fi, (fmatch, fevent) in enumerate(FEATURED):
        fm = _load(E / ('featured_models.json' if fi == 0 else f'featured_models_{fmatch}_{fevent}.json'))
        if not fm or (fm['match'], fm['event_id']) != (fmatch, fevent):
            continue
        pre = 'featured' if fi == 0 else f'featured_{fmatch}_{fevent}'
        mods = fm['models']; var = [k for k in mods if k != 'base']; R3 = fm['radii']
        cnt = {}
        for ri, rr in enumerate(R3):
            rk = 'D' if rr == 0 else f"r{str(rr).replace('.', '_')}"
            cnt[rk] = dict(static_backfires=sum(mods[k]['static'][ri] > mods[k]['staying_put'][ri] + 1e-9 for k in var),
                           robust_below_stay=sum(mods[k]['robust'][ri] < mods[k]['staying_put'][ri] - 1e-9 for k in var),
                           reaction_only_below_stay=sum(mods[k]['reaction_only'][ri] < mods[k]['staying_put'][ri] - 1e-9 for k in var))
            for k, v in mods.items():
                num.update({f'{pre}.{k}.{rk}.{q}': v[q][ri] for q in ('staying_put', 'static', 'reaction_only', 'robust')})
        num.update({f'{pre}.match': fmatch, f'{pre}.event_id': fevent, f'{pre}.n_variants': len(var)})
        num.update(_flat(f'{pre}.variants', cnt))
        head = "The featured pass" if fi == 0 else "Another featured pass of the page"
        md += [f"## {head} ({fmatch} {fevent}) under every danger model", '',
               'The S, Ua and robust plan spots found with the main model, not searched again, judged by each danger model variant, each fitted once on all 20 matches '
               '(the larger of the two reactions). "base" is the main model.', '',
               '| Model | 0.875 m, staying put | S | Ua | robust plan | 3.5 m, staying put | S | Ua | robust plan |', '|---|---|---|---|---|---|---|---|---|']
        i9, i35 = R3.index(0.875), R3.index(3.5)
        for k, v in mods.items():
            md.append(f"| {k} | " + ' | '.join(f"{100 * v[q][ri]:.1f}" for ri in (i9, i35) for q in ('staying_put', 'static', 'reaction_only', 'robust')) + ' |')
        c9, c35 = cnt['r0_875'], cnt['r3_5']
        md += ['', f"Of the {len(var)} variants, S is worse than staying put under {c9['static_backfires']} at 0.875 m and {c35['static_backfires']} at 3.5 m; "
               f"the robust plan is below staying put under {c9['robust_below_stay']} and {c35['robust_below_stay']}, Ua under {c9['reaction_only_below_stay']} and {c35['reaction_only_below_stay']}.", '']
    sk = _load(E / 'shot_check.json')
    if sk:
        num.update({f'shot_check.auc.{k}': v for k, v in sk['auc'].items()})
        num.update({'shot_check.n': sk['n'], 'shot_check.shot_rate': sk['shot_rate'], 'shot_check.mean_D0': sk['mean_D0']})
        for name in ('deciles', 'deciles_lomo'):
            for i, d in enumerate(sk.get(name, [])):
                num.update({f'shot_check.{name}.{i + 1}.model': d['model'], f'shot_check.{name}.{i + 1}.actual': d['actual'], f'shot_check.{name}.{i + 1}.n': d['n']})
        dd, dl = sk['deciles'], sk.get('deciles_lomo')
        md += ['## Is the danger a fair chance of a shot', '',
               f"{sk['n']} passes, actual shot rate {_pct(sk['shot_rate'])}, mean danger at the actual positions {_pct(sk['mean_D0'])} (acup.shotcheck). Calibration by tenth of passes, "
               'the model value against the actual shot rate. The first column uses the parameters fitted on all 20 matches (the values of results/engine); the second uses the parameters '
               'fitted without each pass\'s match.', '', '| Tenth | Model, all matches | Actual | Model, match left out | Actual |', '|---|---|---|---|---|']
        for i, d in enumerate(dd):
            l = dl[i] if dl else None
            md.append(f"| {i + 1} | {_pct(d['model'])} | {_pct(d['actual'])} | {_pct(l['model']) if l else '-'} | {_pct(l['actual']) if l else '-'} |")
        md += ['', f"The model is too high at both ends (lowest tenth {_pct(dd[0]['model'])} against {_pct(dd[0]['actual'])}, highest {_pct(dd[-1]['model'])} against {_pct(dd[-1]['actual'])}); "
               f"leave-one-match-out AUC of the danger alone {sk['auc']['D0']:.3f}, of the ball position alone {sk['auc']['base']:.3f}.", '']
    mc = _load(R / 'mechanisms' / 'mechanisms.json')
    if mc:
        num.update({'mech.n_backfire': mc['n_backfire'], 'mech.shot_rate_all': mc['shot_rate_all'], 'mech.shot_rate_backfire': mc['shot_rate_backfire']})
        for c in mc['classes']:
            num.update({f"mech.class.{c['cls']}.{k}": c[k] for k in ('n', 'share', 'mean_delta_pp', 'shot_rate', 'gainer_is_main', 'n_cover_later', 'n_lane_wider')})
        ctl = {r['rule']: r for r in mc['control_gainer']}
        for r in mc['control_gainer'] + mc['control_plan']:
            key = r['rule'].replace(', ', '.').replace(' ', '_')
            num.update({f'mech.control.{key}.{k}': r[k] for k in ('n_hit', 'n_backfire', 'backfire_rate', 'ci95', 'lift')})
        for r in mc['robust']:
            if r.get('n'):
                num.update({f"mech.robust.{r['cls']}.{k}": r[k] for k in ('n', 'Ua_below_stay', 'stay_minus_Ua_pp', 'S_minus_Ua_pp', 'gainer_gain_S_pp', 'gainer_gain_Ua_pp')})
                num.update({f"mech.robust.{r['cls']}.at_0875.{k}": v for k, v in r['at_0875'].items()})
        sv = mc['sensitivity']['solver_reply_only']
        num.update({'mech.sens.solver_only.n_backfire': sv['n_backfire'], 'mech.sens.solver_only.same_class': sv['same_class_on_judged_backfires']})
        base = mc['backfire_share']
        md += ['## Why the static plan backfires', '',
               f"The {mc['n_backfire']} passes where the static plan ends worse than staying put (larger of the two reactions, 3.5 m), sorted by a fixed rule on the receiver who gains most "
               f"(acup.mechanisms). Base rate {_pct(base)}. Shots followed {_pct(mc['shot_rate_backfire'])} of these passes, {_pct(mc['shot_rate_all'])} of all.", '',
               '| Class | Passes | Share | Mean extra danger (points) | Gainer is the main threat | Backfire rate when the rule fires on any pass | Same, gainer is the main threat |', '|---|---|---|---|---|---|---|']
        for c in mc['classes']:
            r1, r2 = ctl[c['cls']], ctl[c['cls'] + ', gainer is the main threat']
            f1 = f"{_pct(r1['backfire_rate'], *r1['ci95'])} ({r1['n_backfire']} of {r1['n_hit']})" if r1['n_hit'] else '-'
            f2 = f"{_pct(r2['backfire_rate'], *r2['ci95'])} ({r2['n_backfire']} of {r2['n_hit']})" if r2['n_hit'] else '-'
            md.append(f"| {c['cls']} ({mc['definitions']['classes'][c['cls']]}) | {c['n']} | {_pct(c['share'])} | {c['mean_delta_pp'] if c['mean_delta_pp'] is not None else '-'} | "
                      f"{_pct(c['gainer_is_main']) if c['gainer_is_main'] is not None else '-'} | {f1} | {f2} |")
        g1, g0 = ctl['gainer is the main threat (any class)'], ctl['gainer is not the main threat (any class)']
        md += ['', f"Who loses cover matters more than how the plan moves. When the gainer is the main threat the plan backfires on {_pct(g1['backfire_rate'], *g1['ci95'])} "
               f"of passes ({g1['n_backfire']} of {g1['n_hit']}), otherwise on {_pct(g0['backfire_rate'], *g0['ci95'])} ({g0['n_backfire']} of {g0['n_hit']}).", '',
               'Warnings computed from the plan alone, without the reaction to it', '', '| Warning | Passes (share of all) | Backfire rate | Lift |', '|---|---|---|---|']
        for r in mc['control_plan']:
            md.append(f"| {r['rule']} | {r['n_hit']} ({_pct(r['hit_share']) if 'hit_share' in r else '-'}) | {_pct(r['backfire_rate'], *(r['ci95'] or (None, None))) if r['n_hit'] else '-'} | {r['lift']} |")
        lr = mc.get('lane_rule')
        if lr:
            for key, lab in (('gainer_after_reply', 'lane to the gainer'), ('gainer_same_spot', 'lane to the gainer\'s spot against staying put'), ('main_threat_same_spot', 'lane to the main threat')):
                z = lr[key]
                num.update({f'mech.lane_rule.{key}.backfire_share': z['backfire']['share'], f'mech.lane_rule.{key}.no_backfire_share': z['no_backfire']['share'],
                            f'mech.lane_rule.{key}.rate': z['rate']['backfire_rate'], f'mech.lane_rule.{key}.rate_ci': z['rate']['ci95'], f'mech.lane_rule.{key}.n_hit': z['rate']['n_hit']})
            md += ['', f"Lanes. The static plan pulls the nearest defender at least {lr['threshold_m']:g} m further off the line from the ball to a receiver in", '',
                   '| Line to | Backfiring passes | Other passes | Backfire rate when it happens |', '|---|---|---|---|']
            for key, lab in (('gainer_after_reply', 'the gainer, at his spot after each reaction'), ('gainer_same_spot', 'the gainer, at his spot against staying put'), ('main_threat_same_spot', 'the main threat, at his spot against staying put (needs no reaction to S)')):
                z = lr[key]
                md.append(f"| {lab} | {_pct(z['backfire']['share'])} ({z['backfire']['n_hit']} of {z['backfire']['n']}) | {_pct(z['no_backfire']['share'])} ({z['no_backfire']['n_hit']} of {z['no_backfire']['n']}) | "
                          f"{_pct(z['rate']['backfire_rate'], *z['rate']['ci95'])} |")
        bt = (lr or {}).get('main_threat_by_threshold')
        if bt:
            for t, z in bt.items():
                num.update({f'mech.lane_rule.main_threat.by_threshold.{t}.{k}': z[k] for k in ('n_hit', 'n_backfire', 'backfire_rate', 'ci95', 'hit_share')})
            md += ['', 'The lane to the main threat at several widenings', '', '| Widened by at least | Passes (share of all) | Backfire | Backfire rate |', '|---|---|---|---|']
            for t, z in bt.items():
                md.append(f"| {t} m | {z['n_hit']} ({_pct(z['hit_share'])}) | {z['n_backfire']} | {_pct(z['backfire_rate'], *(z['ci95'] or (None, None)))} |")
        ot = (lr or {}).get('main_threat_other_tests')
        if bt and ot:   # the same passes, with the backfire read after the reaction within 0.875 m and under the test draws of real movement
            for name, v in ot.items():
                num[f'mech.lane_rule.main_threat.{name}.base_rate'] = v['base_rate']; num[f'mech.lane_rule.main_threat.{name}.n'] = v['n']
                for t, z in v['by_threshold'].items():
                    num.update({f'mech.lane_rule.main_threat.{name}.by_threshold.{t}.{k}': z[k] for k in ('n_hit', 'n_backfire', 'backfire_rate', 'ci95', 'hit_share')})
            lab = dict(r0_875='reaction within 0.875 m', real='real movement (mean of the 20 test draws)')
            md += ['', 'The same widenings with the backfire read under the other tests (the passes picked are the same; all passes in the last row)', '',
                   '| Widened by at least | Passes | Reaction within 3.5 m | ' + ' | '.join(lab[k].capitalize() for k in ot) + ' |', '|---|---|---|' + '---|' * len(ot)]
            for t, z in bt.items():
                md.append(f"| {t} m | {z['n_hit']} | {_pct(z['backfire_rate'], *(z['ci95'] or (None, None)))} | "
                          + ' | '.join(_pct(v['by_threshold'][t]['backfire_rate'], *(v['by_threshold'][t]['ci95'] or (None, None))) for v in ot.values()) + ' |')
            md.append('| all passes | ' + f"{next(iter(ot.values()))['n']} | {_pct(num.get('radius.radii.3.5.S_worse', float('nan')))} | " + ' | '.join(_pct(v['base_rate']) for v in ot.values()) + ' |')
        ro_ = mc.get('reply_offside')
        if ro_:
            num.update({f'mech.reply_offside.{k}.share': v['share'] for k, v in ro_.items()})
            md += ['', f"The reaction can keep or move a receiver offside, because dropping an option below the average raises the danger. It leaves at least one reacting receiver offside after staying put in "
                   f"{_pct(ro_['stay']['share'])} of passes, after S in {_pct(ro_['S']['share'])}, after Ua in {_pct(ro_['Ua']['share'])}; without any of these passes S backfires in "
                   f"{_pct(ro_['backfire_share_without_any']['share'])} ({ro_['backfire_share_without_any']['n']} passes)."]
        md += ['', 'The reaction-only plan on the same passes (judged; at 0.875 m from the radius table)', '',
               '| Class | Passes | Reaction-only plan below staying put | Staying put minus reaction-only plan (points) | Static plan minus reaction-only plan (points) | Gainer\'s rise under the static plan, under the reaction-only plan (points) | At 0.875 m, static plan worse than staying put | At 0.875 m, robust plan below staying put |',
               '|---|---|---|---|---|---|---|---|']
        for r in mc['robust']:
            if r.get('n'):
                z = r['at_0875']
                md.append(f"| {r['cls']} | {r['n']} | {_pct(r['Ua_below_stay'])} | {r['stay_minus_Ua_pp']:+.2f} | {r['S_minus_Ua_pp']:+.2f} | {r['gainer_gain_S_pp']:+.2f}, {r['gainer_gain_Ua_pp']:+.2f} | "
                          f"{_pct(z['S_above_stay'])} | {_pct(z['Ua_below_stay'])} |")
        cls_s = ', '.join(f'{k} {v}' for k, v in sv['classes'].items())
        md += ['', f"Sensitivity. With the solver's reaction alone (exact same spot for LEFT_THE_RUNNER) {sv['n_backfire']} passes backfire ({cls_s}); on the judged backfires the two "
               f"give the same class for {_pct(sv['same_class_on_judged_backfires'])}. With own-share cut-offs of 0.6/0.4 and 0.75/0.25 the classes are "
               + '; '.join(f"{k.replace('own_share_', '')} " + ', '.join(f'{c} {n}' for c, n in v.items()) for k, v in mc['sensitivity'].items() if k.startswith('own_share_')) + '.', '']
    sp = R / 'converged' / 'single' / 'single_cases.jsonl'
    if sp.exists():
        C = [json.loads(l) for l in open(sp)]
        st = np.array([c['stay_max'] for c in C])
        single = dict(n_cases=len(C), n_passes=len({(c['match'], c['event_id']) for c in C}), stay=float(st.mean()))
        for p in ('S', 'R', 'Ua'):
            v = np.array([c[p + '_max'] for c in C])
            single[p] = float(v.mean()); single[p + '_worse'] = float(np.mean(v - st > 1e-9)); single[p + '_worse_1pp'] = float(np.mean(v - st >= 0.01))
            single[p + '_worse_n'] = int(np.sum(v - st > 1e-9)); single[p + '_worse_1pp_n'] = int(np.sum(v - st >= 0.01))
        sbp = R / 'converged' / 'single_blend' / 'single_blend.jsonl'   # the robust plan for him alone (acup.single_blend), what the page shows
        SB = {(b['match'], b['event_id'], b['defender']): b for b in map(json.loads, open(sbp))} if sbp.exists() else {}
        if all((c['match'], c['event_id'], c['defender']) in SB for c in C):
            bb = [SB[(c['match'], c['event_id'], c['defender'])] for c in C]
            v = np.array([b['B_max'] for b in bb])
            single['B'] = float(v.mean()); single['B_worse'] = float(np.mean(v - st > 1e-9)); single['B_worse_1pp'] = float(np.mean(v - st >= 0.01))
            single['B_worse_n'] = int(np.sum(v - st > 1e-9)); single['B_worse_1pp_n'] = int(np.sum(v - st >= 0.01))
            T = {p: np.array([b[p + '_test'] for b in bb]) for p in ('stay', 'S', 'B')}   # the test draws of real movement, for him alone
            single['test'] = dict(**{p: float(x.mean()) for p, x in T.items()}, S_worse=float(np.mean(T['S'] - T['stay'] > 1e-9)), B_worse=float(np.mean(T['B'] - T['stay'] > 1e-9)))
        num.update(_flat('single', single))
        md += ['## One defender at a time (the page\'s first screen)', '',
               f"{single['n_cases']:,} defender-and-pass cases, judged at 3.5 m. Mean after the reaction, staying put {100 * single['stay']:.2f}, S {100 * single['S']:.2f}, "
               f"R {100 * single['R']:.2f}, Ua {100 * single['Ua']:.2f}" + (f", B (the robust plan for him alone) {100 * single['B']:.2f}" if 'B' in single else '') + ". "
               f"Worse than staying put, S {_pct(single['S_worse'])} (by a point or more {_pct(single['S_worse_1pp'])}), "
               f"R {_pct(single['R_worse'])} ({_pct(single['R_worse_1pp'], d=2)}), Ua {_pct(single['Ua_worse'])} ({_pct(single['Ua_worse_1pp'], d=2)})"
               + (f", B {_pct(single['B_worse'])} ({_pct(single['B_worse_1pp'], d=2)})" if 'B' in single else '') + "."
               + (f" Under the test draws of real movement, worse than staying put, S {_pct(single['test']['S_worse'])}, B {_pct(single['test']['B_worse'])}." if 'test' in single else ''), '']
    # optional inputs: a section whose file is missing is left out, and the list says so instead of the tables silently shrinking
    OPTIONAL = [('leave-one-match-out parameters', 'converged/lomo/summary_fine_div28.json'), ('reaction-only plan with leave-one-match-out parameters', 'converged/lomo_ua/summary_fine_div28.json'),
                ('weighted reaction-only plan', 'converged/reach_uncertainty_wdata/summary_fine_div28.json'), ('real-deviation weights', 'engine/deviation_weights.json'),
                ('case library', 'evidence/cases.json'), ('featured pass under every danger model', 'evidence/featured_models.json'),
                ('mechanisms', 'mechanisms/mechanisms.json'), ('offside tolerance 0', 'robust/offside_tol0/summary.json'),
                ('simple set-ups', 'robust/naive_setups/summary.json'), ('coach\'s lane-block rule', 'robust/naive_setups/lane_block_summary.json'),
                ('placement error', 'robust/jitter/summary.json'), ('order of the receivers', 'robust/reply_orders/summary.json'),
                ('order of the receivers, robust plan', 'robust/reply_orders/summary_robust.json'), ('order of the receivers, every pass', 'robust/reply_orders_all/summary.json'),
                ('order of the receivers, every pass, robust plan', 'robust/reply_orders_all/summary_robust.json'), ('set-ups judged under the variants', 'robust/variant_judge/summary.json'),
                ('real line breaks', 'robust/real_linebreak/summary.json'),
                ('players on top of each other', 'robust/overlap/summary.json'), ('real movement, no search', 'robust/real_moves/summary.json'),
                ('static plan that does not peek', 'robust/real_moves_centre/summary.json'), ('plan made for real movement', 'robust/expected_plan/summary.json'),
                ('blend plans', 'robust/blend_plan/summary.json'), ('moved defenders standing still', 'robust/moved_v0/summary.json'),
                ('multistart', 'robust/multistart/summary.json'), ('the featured pass\'s gaps to the pass line', 'evidence/figure1.json'),
                ('robust search started again', 'robust/robust_restart/summary.json'),
                ('robust plan with leave-one-match-out parameters', 'robust/blend_lomo/summary_lam0.5.json'), ('the robust plan', 'robust/blend_plan/per_pass_lam0.5.jsonl'),
                ('two tests the plans were not built for', 'robust/out_of_sample/summary.json'), ('SkillCorner passing options', 'robust/sc_agree/summary.json'),
                ('moves by position', 'robust/roles/summary.json'), ('real lane and shots', 'robust/real_lane/summary.json'),
                ('lane term in the real passes', 'robust/lane_rule/summary.json')]
    missing = [name for name, f in OPTIONAL if not (R / f).exists()]
    num['evidence.missing_sections'] = missing
    if missing:
        md += ['## Sections left out', '', 'These inputs were not found under the results folder, so their sections are not in this file: ' + '; '.join(missing) + '.', '']
    (E / 'numbers.json').write_text(json.dumps(num, indent=1, ensure_ascii=False, default=float))
    (E / 'evidence.md').write_text(public_names('\n'.join(md)) + '\n')
    print(f'{len(num)} numbers written to {E / "numbers.json"}, tables to {E / "evidence.md"}')


if __name__ == '__main__':
    main(sys.argv[1:])
