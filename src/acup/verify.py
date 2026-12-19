"""
verify.py, the README's numbers checked in minutes, from a table of per-pass results that holds no tracking data
============================
table      writes results/evidence/per_pass.csv.gz from the full results: one row per analysed pass with its match and event ids and
           the danger of each plan, and nothing else (no positions, no player ids). For staying put, the static plan S, the fixed-reach
           plan R, the reaction-only plan Ua, the robust plan B (lam 0.5), the plan made for real movement E and the static plan aimed
           at the centres of the runs S_c it gives the danger with the attack still and after the attack's reply within 0.875, 1.75,
           2.5, 3.5 and 5.25 m (judged as everywhere) and the mean over the 20 test draws of real movement; then the robust and static
           plans after their searches were started again from the other plans' spots (symmetric, six radii), whether each of S and B
           pulls away the moved defender nearest the ball, and the static plan searched with a 1 m offside margin (the 682 passes of
           acup.static_margin, empty elsewhere), and on the 341 passes of the danger model variant runs staying put, S and B as the main
           model placed them, judged by each variant after the reply within 3.5 m and under the test draws (acup.variant_judge, empty
           elsewhere), and the highest reply within 3.5 m over every order of the receivers for staying put, S, R, Ua and B (acup.reply_orders
           --every 1, empty when it was not run). It also writes per_pass_meta.json: the columns, the data weights, the row count and the file's SHA-256. Every value column must lie in [0, 1] (chances and 0/1 flags), which a coordinate or an id would break.
           The det_ columns are staying put, S, Ua, E and the robust plan with only the players detected at release moving (acup.detected_robust,
           673 passes, empty elsewhere and when it was not run); numbers recomputes robust.movers_detected.blend.* from them.
           The v0s_ columns are the stored S and B spots and the static, real-movement and robust plans searched again (S_v0, E_v0, B_v0),
           all judged with every moved defender standing still (acup.moved_v0_search, 682 passes, empty elsewhere and when it was not
           run), and per pass the counts of the defenders the plans may move, of those running at release and of those each plan leaves
           where they stood (whole numbers from 0 to 11, the one exception to [0, 1]); numbers recomputes moved_v0_search.* from them.
           The dbp_ columns, last, are the spots DataBallPy's frame optimisation suggests, judged by the same tests on the 341 passes
           (acup.databallpy_run, optional, left out when it was not run); numbers recomputes databallpy.* from them.
numbers    reads only that table and its meta, recomputes every number the README quotes with the functions of acup.evidence (the same
           code that wrote results/evidence/numbers.json), and compares each with numbers.json: MATCH when equal to the last bit, MATCH
           (within 1e-12) when equal up to summation order, else MISMATCH. The same for every key the README's figures name
           (tools/figure/readme_cards/cards.html, whose render.py writes them from numbers.json). Then every number as it is written in
           README.md and in the technical report's text (tools/report/report.md): its passage must be in the file word for word and the
           value from numbers.json must read as written there (README_TEXT, REPORT_TEXT). It then checks what the README and the report
           say in words on numbers.json (CLAIMS) and lists the quoted numbers the table cannot give and why.
           The claims and the words speak of all 20 matches, so on a run over some of them (MATCHES=... in scripts/reproduce.sh, fewer
           matches in the table than in params/draw_order.json) they are printed but not counted; a mismatched number counts on any run.
           With --main, after MAIN_ONLY=1 bash scripts/reproduce.sh, a number the main run does not make (one missing from numbers.json)
           is listed as needing the full run and not counted.
recompute  downloads one match (if data/ does not have it), extracts its passes, picks K of them at random and recomputes each from the
           raw tracking with the pipeline's own per-pass functions (acup.converged solve_pass and ua_pass, the judge at the six radii,
           acup.expected_plan for E, S_c and the test draws, acup.blend_plan for the robust plan), then compares the 49 values per pass
           (seven plans at six radii and under the test draws) with the table, bit for bit.

Input   results/ (table); results/evidence/per_pass.csv.gz, per_pass_meta.json, numbers.json (numbers); network or data/<match>,
        the table (recompute)
Output  the table and its meta (table); MATCH or MISMATCH per number on stdout, exit code 1 on a mismatch (numbers, recompute)

Usage
  PYTHONPATH=src python -m acup.verify                      (numbers, then recompute with K = 2 on match 2010085)
  PYTHONPATH=src python -m acup.verify numbers
  PYTHONPATH=src python -m acup.verify numbers --main         (after MAIN_ONLY=1 bash scripts/reproduce.sh, the rest listed as needing the full run)
  PYTHONPATH=src python -m acup.verify recompute --k 2 --match 2010085 --seed 0
  PYTHONPATH=src python -m acup.verify table                (after scripts/reproduce.sh, to write the table again)
"""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import evidence as ev
from .converged import TRUE_RADII

ROOT = Path(__file__).resolve().parents[2]
TABLE = 'per_pass.csv.gz'
META = 'per_pass_meta.json'
ORDER_FILE = Path(__file__).resolve().parent / 'params' / 'draw_order.json'   # every analysed pass of the 20 matches
CARDS = ROOT / 'tools' / 'figure' / 'readme_cards' / 'cards.html'   # the README's two figures; every number in them names its key (data-key, data-bar)


def card_keys(path=CARDS):
    """The numbers.json keys behind the README's figures, from the data-key, data-bar and data-bar-max attributes of cards.html, in
    order and each once; None when the file is not there (an installed package without the repository's tools)."""
    if not path.exists():
        return None
    return list(dict.fromkeys(re.findall(r'data-(?:key|bar|bar-max)="([^"]+)"', path.read_text())))
PLANS = ('stay', 'S', 'R', 'Ua', 'B', 'E', 'S_c')
TESTS = ('stay', 'S', 'S_c', 'R', 'Ua', 'E', 'B')
RK = [f'{r:g}' for r in TRUE_RADII]
LAM = 0.5
DESC = dict(stay='staying put', S='the static plan (danger with the attack still, lowest)', R='the fixed-reach plan (after the reply within 3.5 m, lowest)',
            Ua='the reaction-only plan', B='the robust plan, lam 0.5 (the recommended plan)', E='the plan made for real movement',
            S_c='the static plan aimed at the centres of the runs', Bms='the robust plan after its search was started again from S and R',
            Sms='the static plan after its searches were started again from the other plans\' spots', M='the static plan searched with a 1 m offside margin')


def columns(vj=(), dr=(), dbp=False):
    """The table's columns; vj names the danger model variants judged by acup.variant_judge, dr those the robust plan was searched again
    under (acup.blend_variant); their columns are left out when there are none. dbp adds DataBallPy's spots judged by the same tests
    (acup.databallpy_run, 341 passes), last, so the other columns keep their places."""
    cols = ['match', 'event_id']
    cols += [f'{p}_r{r}' for p in PLANS for r in RK]
    cols += [f'test_{p}' for p in TESTS]
    cols += [f'{p}_r{r}' for p in ('Bms', 'Sms') for r in RK]
    cols += ['S_pulls_nearest', 'B_pulls_nearest']
    cols += [f'M_r{r}' for r in RK] + ['test_M']
    cols += [f'Bv0_r{r}' for r in RK]                       # the robust plan with the moved defenders' velocity set to zero (682 passes)
    cols += ['lane_main_1m', 'lead_to_shot', 'p_shot_ball']   # flags, and the shot chance from the ball's place alone (left one match out)
    cols += [f'lane_main_{t:g}m' for t in LANE_T if t != 1.0]   # the main-threat lane rule's other widenings (acup.mechanisms.lane_thresholds)
    cols += [f'oos_pool_{p}' for p in OOS_POOL] + [f'oos_rel_{p}_r{r:g}' for p in OOS_REL for r in OOS_RADII]   # acup.out_of_sample
    cols += [f'dev_{k}' for k in range(1, 5)]                 # each detected receiver's real deviation from his run, in metres (a length, not a place)
    cols += [f'ro_best_{p}' for p in RO_SETUPS]              # the highest reply within 3.5 m over every order of the receivers (acup.reply_orders --every 1)
    cols += [f'vj_{v}_{p}_r3.5' for v in vj for p in VJ_SETUPS] + [f'vj_{v}_test_{p}' for v in vj for p in VJ_SETUPS]   # acup.variant_judge, 341 passes
    cols += [f'dr_{v}_{p}_r3.5' for v in dr for p in VJ_SETUPS] + [f'dr_{v}_test_{p}' for v in dr for p in VJ_SETUPS]   # acup.blend_variant, 341 passes
    cols += [f'det_{p}_r{r}' for r in ('0.875', '3.5') for p in ev.DET_PLANS] + [f'det_test_{p}' for p in ev.DET_PLANS]   # acup.detected_robust, 673 passes
    cols += [f'v0s_{p}_r{r}' for r in ('0.875', '3.5') for p in ev.V0S_PLANS[1:]] + [f'v0s_test_{p}' for p in ev.V0S_PLANS[1:]]   # acup.moved_v0_search, 682 passes
    cols += [f'v0s_{c}' for c in V0S_COUNTS]   # its defenders, runners and those each plan leaves where they stood (counts)
    cols += [f'dbp_r{r}' for r in RK] + ['test_dbp'] if dbp else []   # acup.databallpy_run, 341 passes, when it was run
    return cols


LENGTHS = ('dev_1', 'dev_2', 'dev_3', 'dev_4')   # the only columns in metres; every other value column is a chance or a 0/1 flag, or a count of V0S_COUNTS
V0S_COUNTS = (('n_def',) + tuple(f'n_run{t}' for t in ev.V0S_SPEEDS)
              + tuple(f'{p}_still{x}' for p in ev.V0S_PLANS[1:] for x in ('',) + tuple(f'_run{t}' for t in ev.V0S_SPEEDS)))   # as acup.evidence.v0s_counts
VJ_SETUPS = ('stay', 'S', 'B')
LANE_T = (0.5, 0.75, 1.0, 1.5, 2.0)                # as acup.mechanisms.lane_thresholds
OOS_POOL, OOS_REL, OOS_RADII = ('stay', 'S', 'S_c', 'E', 'B'), ('stay', 'S', 'B'), (0.875, 1.75)   # as acup.out_of_sample
RO_SETUPS = {'stay': 'BR0', 'S': 'BR_S', 'R': 'BR_R', 'Ua': 'BR_Ua', 'B': 'BR_B'}   # acup.reply_orders' names for the stored judged values at 3.5 m


def _read(f):
    return {(q['match'], q['event_id']): q for q in map(json.loads, open(f))}


def build_table(R):
    R = Path(R)
    eng = [json.loads(l) for l in open(R / 'engine' / 'engine_passes.jsonl')]
    B = _read(R / 'robust' / 'blend_plan' / f'per_pass_lam{LAM:g}.jsonl')
    EP = _read(R / 'robust' / 'expected_plan' / 'per_pass.jsonl')
    m = ev.multistart_arrays(R, eng, LAM)   # None under SKIP_HEAVY (no multistart runs): those columns stay empty
    pullS, pullB = ev.presser_flags(R, eng)
    sm = R / 'robust' / 'static_margin' / 'judged.jsonl'
    SM = _read(sm) if sm.exists() else {}
    mv = R / 'robust' / 'moved_v0' / 'per_pass_lam0.5.jsonl'
    V0 = _read(mv) if mv.exists() else {}
    fe = R / 'mechanisms' / 'features.jsonl'
    FE = _read(fe) if fe.exists() else {}
    vjd = R / 'robust' / 'variant_judge'
    VJ = {f.stem: _read(f) for f in sorted(vjd.glob('*.jsonl'))} if vjd.exists() else {}
    bvd = R / 'robust' / 'blend_variant'   # the variants the robust plan was searched again under, with their summary (as acup.evidence lists them)
    DR = {}
    for d in (sorted(x for x in bvd.iterdir() if x.is_dir() and '_first' not in x.name) if bvd.exists() else []):
        sj = d / f'summary_lam{LAM:g}.json'
        if sj.exists() and json.loads(sj.read_text()).get('n_passes'):
            jd = R / 'converged' / 'robust' / f'dm_{d.name}_ua'   # the variant's own judged staying put and S (as acup.blend_variant.summary)
            J0 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(jd / 'judged.jsonl'))}
            J1 = {(q['match'], q['event_id']): q['judged'] for q in map(json.loads, open(jd / 'judged_fine_div28.jsonl'))}
            DR[d.name] = (_read(d / f'per_pass_lam{LAM:g}.jsonl'), J0, J1)
    dt = R / 'robust' / 'detected_robust' / 'per_pass.jsonl'   # only the players detected at release moving, empty when it was not run
    DT = _read(dt) if dt.exists() else {}
    vs = R / 'robust' / 'moved_v0_search' / 'per_pass.jsonl'   # the plans searched again with the moved defenders standing still, empty when it was not run
    VS = _read(vs) if vs.exists() else {}
    dbf = R / 'databallpy' / 'per_pass.jsonl'   # DataBallPy's spots judged by the package's tests (acup.databallpy_run, optional)
    DB = _read(dbf) if dbf.exists() else {}
    ra = R / 'robust' / 'reply_orders_all'   # every order of the receivers on every pass, empty when it was not run
    RA = _read(ra / 'judged.jsonl') if (ra / 'judged.jsonl').exists() else {}
    RB = _read(ra / 'judged_robust.jsonl') if (ra / 'judged_robust.jsonl').exists() else {}
    oo = R / 'robust' / 'out_of_sample'
    OP = _read(oo / 'pool.jsonl') if (oo / 'pool.jsonl').exists() else {}
    OC = _read(oo / 'centre.jsonl') if (oo / 'centre.jsonl').exists() else {}
    from .shotcheck import lomo   # the ball-place model of acup.shotcheck, left one match out, its probabilities stored (the ball's place is not)
    ps = {(q['match'], q['event_id']): q for q in map(json.loads, open(R / 'passes.jsonl'))}
    yb = np.array([int(ps[(e['match'], e['event_id'])]['lead_to_shot']) for e in eng], float)
    bx = np.array([ps[(e['match'], e['event_id'])]['ball'][0] * ps[(e['match'], e['event_id'])]['sgn'] for e in eng])
    by = np.array([abs(ps[(e['match'], e['event_id'])]['ball'][1]) for e in eng])
    pball = lomo(np.column_stack([np.hypot(52.5 - bx, by), by]), yb, np.array([e['match'] for e in eng], float))
    cols, out = columns(tuple(VJ), tuple(DR), bool(DB)), []
    for i, e in enumerate(eng):
        k = (e['match'], e['event_id'])
        b, p = B[k], EP[k]
        assert b['frozen'] == b['by_radius'][0]
        v = dict(match=e['match'], event_id=e['event_id'])
        for name, arr in (('stay', e['by_radius']['stay']), ('S', e['by_radius']['S']), ('R', e['by_radius']['R']), ('Ua', e['by_radius']['Ua']),
                          ('B', b['by_radius']), ('E', p['E_by_radius']), ('S_c', p['S_c_by_radius']), ('Bms', m['Bm'][i] if m else None), ('Sms', m['Sm'][i] if m else None)):
            for j, r in enumerate(RK):
                v[f'{name}_r{r}'] = float(arr[j]) if arr is not None else None
        for t in TESTS:
            v[f'test_{t}'] = float(b['test'] if t == 'B' else p['test'][t])
        v['S_pulls_nearest'], v['B_pulls_nearest'] = int(pullS[i]), int(pullB[i])
        q = SM.get(k)
        for r, j in zip(RK, range(len(RK))):
            v[f'M_r{r}'] = float(q['S_margin']['by_radius'][j]) if q else None
        v['test_M'] = float(q['S_margin']['test']) if q else None
        w = V0.get(k)
        for j, r in enumerate(RK):
            v[f'Bv0_r{r}'] = float(w['B'][j]) if w else None
        fq = FE.get(k)
        v['lane_main_1m'] = int(bool(fq and fq.get('main_lane_exante_d') is not None and fq['main_lane_exante_d'] >= 1.0))   # as acup.mechanisms.lane_thresholds at 1 m
        for t in LANE_T:
            if t != 1.0:
                v[f'lane_main_{t:g}m'] = int(bool(fq and fq.get('main_lane_exante_d') is not None and fq['main_lane_exante_d'] >= t))
        op, oc = OP.get(k), OC.get(k)
        for p_ in OOS_POOL:
            v[f'oos_pool_{p_}'] = float(np.mean(op['other'][p_])) if op else None   # the mean of the 20 draws with deviations from the other matches
        for p_ in OOS_REL:
            for j, r in enumerate(OOS_RADII):
                v[f'oos_rel_{p_}_r{r:g}'] = float(oc['release'][p_][j]) if oc else None   # the reaction with discs centred at release
        v['lead_to_shot'], v['p_shot_ball'] = int(yb[i]), float(pball[i])
        devs = [float(np.hypot(q2['act'][0] - q2['c'][0], q2['act'][1] - q2['c'][1])) for q2 in e['recs'] if q2['det']]   # as acup.deviation_weights.deviations
        for j in range(4):
            v[f'dev_{j + 1}'] = devs[j] if j < len(devs) else None
        qa, qb = RA.get(k), RB.get(k)
        for p_, key in RO_SETUPS.items():
            src = qb if p_ == 'B' else qa
            if src:   # its stored value is the table's own value at 3.5 m, bit for bit
                assert src[key] == v[f'{p_}_r3.5'], (k, p_)
            v[f'ro_best_{p_}'] = float(src[key + '_best_order']) if src else None
        J35 = list(TRUE_RADII).index(3.5)
        for name, Q in VJ.items():
            q3 = Q.get(k)
            for p_ in VJ_SETUPS:
                v[f'vj_{name}_{p_}_r3.5'] = float(q3[p_][J35]) if q3 else None
                v[f'vj_{name}_test_{p_}'] = float(q3['test_' + p_]) if q3 else None
        for name, (Q, J0, J1) in DR.items():
            q4 = Q.get(k)
            for p_ in VJ_SETUPS:
                v[f'dr_{name}_{p_}_r3.5'] = (float(q4['by_radius'][J35]) if p_ == 'B' else float(max(J0[k][p_][J35], J1[k][p_][J35]))) if q4 else None
                v[f'dr_{name}_test_{p_}'] = float(q4['test'][p_]) if q4 else None
        qd = DT.get(k)
        for r in ('0.875', '3.5'):
            for p_ in ev.DET_PLANS:
                v[f'det_{p_}_r{r}'] = float(qd['by_radius'][p_][list(TRUE_RADII).index(float(r))]) if qd else None
        for p_ in ev.DET_PLANS:
            v[f'det_test_{p_}'] = float(qd['test'][p_]) if qd else None
        qv = VS.get(k)
        for r in ('0.875', '3.5'):
            jr = list(TRUE_RADII).index(float(r))
            if qv:   # staying put is the table's own value, and the stored robust spots under the rule are acup.moved_v0's, bit for bit
                assert qv['by_radius']['stay'][jr] == v[f'stay_r{r}'], (k, r)
                assert not w or qv['by_radius']['B'][jr] == v[f'Bv0_r{r}'], (k, r)
            for p_ in ev.V0S_PLANS[1:]:
                v[f'v0s_{p_}_r{r}'] = float(qv['by_radius'][p_][jr]) if qv else None
        assert not qv or qv['test']['stay'] == v['test_stay'], k
        for p_ in ev.V0S_PLANS[1:]:
            v[f'v0s_test_{p_}'] = float(qv['test'][p_]) if qv else None
        cv = ev.v0s_counts(qv) if qv else {}
        for c in V0S_COUNTS:
            v[f'v0s_{c}'] = cv.get(c)
        qb_ = DB.get(k)
        if DB:
            if qb_:   # its staying put is the table's own, bit for bit
                assert qb_['stay'] == [v[f'stay_r{r}'] for r in RK] and qb_['test_stay'] == v['test_stay'], k
            for j, r in enumerate(RK):
                v[f'dbp_r{r}'] = float(qb_['dbp'][j]) if qb_ else None
            v['test_dbp'] = float(qb_['test_dbp']) if qb_ else None
        out.append(v)
    assert sum(v['det_stay_r3.5'] is not None for v in out) == len(DT), 'every pass of acup.detected_robust must be in results/engine'
    assert sum(v['v0s_S_r3.5'] is not None for v in out) == len(VS), 'every pass of acup.moved_v0_search must be in results/engine'
    assert not DB or sum(v['test_dbp'] is not None for v in out) == len(DB), 'every pass of acup.databallpy_run must be in results/engine'
    CNT = {f'v0s_{c}' for c in V0S_COUNTS}
    vals = [x for v in out for c in cols[2:] if c not in LENGTHS and c not in CNT for x in [v[c]] if x is not None]
    assert min(vals) >= 0.0 and max(vals) <= 1.0, 'a value column leaves [0, 1]: something other than a chance or a flag got into the table'
    assert all(isinstance(v[c], int) and 0 <= v[c] <= 11 for v in out for c in CNT if v[c] is not None), 'a v0s_ count is not a whole number of defenders'
    lens = [v[c] for v in out for c in LENGTHS if v[c] is not None]
    assert min(lens) >= 0.0 and max(lens) <= 10.0, 'a deviation length is not a length of a few metres'
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator='\n')
    w.writerow(cols)
    for v in out:
        w.writerow([('' if v[c] is None else repr(v[c]) if isinstance(v[c], float) else v[c]) for c in cols])
    raw = buf.getvalue().encode()
    f = R / 'evidence' / TABLE
    with open(f, 'wb') as fh, gzip.GzipFile(fileobj=fh, mode='wb', mtime=0, filename='') as gz:   # mtime 0, so the same results give the same bytes
        gz.write(raw)
    from .real_moves import DRAWS
    meta = dict(file=TABLE, rows=len(out), columns=cols, radii=list(TRUE_RADII), data_weights=list(ev.load_weights(R)), lam=LAM, draws=DRAWS,
                sha256=hashlib.sha256(f.read_bytes()).hexdigest(), bytes=f.stat().st_size, csv_bytes=len(raw),
                plans={p: DESC[p] for p in PLANS + ('Bms', 'Sms', 'M')},
                note='One row per analysed final-third pass, in the order of results/engine/engine_passes.jsonl (src/acup/params/draw_order.json). '
                     '<plan>_r<radius> is the chance of a shot with the attack still (r0) and after its reply within that radius in metres, the larger of '
                     'the solver\'s reply and the reply on a grid of step radius / 28; test_<plan> is the mean over the 20 test draws of real movement; '
                     '*_pulls_nearest is 1 when that plan moves the defender nearest the ball more than 0.5 m further from it; M is empty off its 682 passes. '
                     'Bv0 is the robust plan judged with the moved defenders\' velocity set to zero (682 passes, acup.moved_v0); lane_main_1m is 1 when the static plan '
                     'widens the lane to the main threat by 1 m or more (acup.mechanisms); lead_to_shot is the possession\'s outcome; p_shot_ball is the shot '
                     'chance from the ball\'s place alone, left one match out (acup.shotcheck); dev_1 to dev_4 are the detected receivers\' real deviations '
                     'from their runs in metres, lengths only (acup.deviation_weights); vj_<variant>_<set-up>_r3.5 and vj_<variant>_test_<set-up> are staying put, S and '
                     'B as the main model placed them, judged by that danger model variant after the reply within 3.5 m and under the test draws (341 passes, '
                     'acup.variant_judge, empty elsewhere); lane_main_<t>m is 1 when the static plan widens the lane to the main threat by t m or more; '
                     'oos_pool_<set-up> is the mean over the 20 draws with deviations from the other 19 matches and oos_rel_<set-up>_r<radius> the judged '
                     'value with the reaction discs centred at release (acup.out_of_sample); dr_<variant>_<set-up>_r3.5 and dr_<variant>_test_<set-up> are '
                     'staying put, S and the robust plan searched again under that danger model variant, judged by it (341 passes, acup.blend_variant, '
                     'empty elsewhere); ro_best_<plan> is the highest reply within 3.5 m over every order of the reacting receivers (acup.reply_orders --every 1, empty when '
                     'it was not run); det_<plan>_r<radius> and det_test_<plan> are staying put, S, Ua, E and the robust plan with only the players detected '
                     'at release moving (673 passes, acup.detected_robust, empty elsewhere); v0s_<plan>_r<radius> and v0s_test_<plan> are the stored S and B '
                     'spots and the static, real-movement and robust plans searched again (S_v0, E_v0, B_v0), all judged with every moved defender standing '
                     'still, staying put being the table\'s own (682 passes, acup.moved_v0_search, empty elsewhere); v0s_n_def, v0s_n_run<t> and '
                     'v0s_<plan>_still, v0s_<plan>_still_run<t> count that pass\'s defenders the plans may move, those running at t m/s or more at release, '
                     'and those each plan leaves where they stood; dbp_r<radius> and test_dbp are the spots DataBallPy\'s frame optimisation suggests '
                     '(the set-up of its own tutorial, moving the defenders the plans move), judged by the same tests (341 passes, acup.databallpy_run, '
                     'left out when it was not run). No positions, no player ids.')
    (R / 'evidence' / META).write_text(json.dumps(meta, indent=1))
    print(f'{f}  {len(out)} rows, {len(cols)} columns, {f.stat().st_size / 1e6:.2f} MB ({len(raw) / 1e6:.2f} MB as plain csv); chances and flags in [{min(vals):.4f}, {max(vals):.4f}], '
          f'deviation lengths in [{min(lens):.2f}, {max(lens):.2f}] m', flush=True)
    return f


def load_table(E):
    E = Path(E)
    meta = json.loads((E / META).read_text())
    data = (E / TABLE).read_bytes()
    if hashlib.sha256(data).hexdigest() != meta['sha256']:
        raise SystemExit(f'{E / TABLE} does not match the SHA-256 in {E / META}')
    rd = csv.reader(io.StringIO(gzip.decompress(data).decode()))
    cols = next(rd)
    assert cols == meta['columns']
    rows = []
    for line in rd:
        v = dict(zip(cols, line))
        rows.append({c: (int(x) if c == 'match' else x if c == 'event_id' else (None if x == '' else float(x))) for c, x in v.items()})
    return rows, meta


def recompute_numbers(rows_t, meta):
    """Every quoted number from the table, through the functions of acup.evidence. Returns {numbers.json key: value}."""
    ev.DATA_WEIGHTS = tuple(meta['data_weights'])
    arr = lambda q, p: [q[f'{p}_r{r}'] for r in RK]   # noqa: E731
    rows = [dict(match=q['match'], event_id=q['event_id'], by_radius={p: arr(q, p) for p in ('stay', 'S', 'R', 'Ua')}) for q in rows_t]
    rows_b = [dict(r, by_radius=dict(r['by_radius'], Ua=arr(q, 'B')), test_robust=q['test_B']) for r, q in zip(rows, rows_t)]
    num = {'headline.n_passes': len(rows_b), 'real_moves.draws': meta.get('draws')}   # the draws per pass, a setting of the code (acup.real_moves.DRAWS) the table was built with
    rad_b = ev.radius_section(None, rows_b, extra=False)
    vr = ev.versus_reaction_only(rows, rows_b)
    for rk, e in vr['radii'].items():
        rad_b['radii'][rk].update(e)
    rad_b['data_weighted'].update(vr['data_weighted'])
    num.update(ev.robust_names(ev._flat('radius', rad_b)))
    epd = {(q['match'], q['event_id']): dict(test={p: q[f'test_{p}'] for p in ('stay', 'S', 'S_c', 'R', 'Ua', 'E')}) for q in rows_t}
    rmv = ev.real_movement_section(None, rows_b, ep=epd)
    num.update(ev.robust_names(ev._flat('headline.real_movement', rmv)))
    pm = ev.per_match_section(None, rows, rows_b, ep=epd)
    num.update(ev._flat('per_match', pm))
    if all(q['Bms_r3.5'] is not None for q in rows_t):   # the multistart columns (empty when the multistart runs were skipped)
        Bm, Sm = np.array([arr(q, 'Bms') for q in rows_t]), np.array([arr(q, 'Sms') for q in rows_t])
        Bs, Ss = np.array([arr(q, 'B') for q in rows_t]), np.array([arr(q, 'S') for q in rows_t])
        ms = ev.multistart_core(rows, LAM, Bs, Bm, Ss, Sm, int(np.any(Bm != Bs, 1).sum()), 0, 0)
        ren = lambda e: {k.replace('B', 'Ua', 1) if k.startswith('B') else k: v for k, v in e.items() if 'stored' not in k}   # noqa: E731, as acup.evidence names them
        num.update(ev.robust_names(ev._flat('headline.symmetric', dict(radii={rk: ren(e) for rk, e in ms['radii'].items()}, data_weighted=ren(ms['data_weighted'])))))
    ps = ev.presser_core(rows, rows_b, np.array([q['S_pulls_nearest'] == 1 for q in rows_t]), np.array([q['B_pulls_nearest'] == 1 for q in rows_t]),
                         np.array([q['test_S'] for q in rows_t]))
    num.update(ev._flat('presser', ps))
    st35 = np.array([q['stay_r3.5'] for q in rows_t])
    for rk in ('0.875', '3.5'):   # as acup.expected_plan.summary
        stj = np.array([q[f'stay_r{rk}'] for q in rows_t])
        for p in ('E', 'S_c'):
            num[f'expected_plan.stress_{rk}.{p}_worse'] = float(np.mean(np.array([q[f'{p}_r{rk}'] for q in rows_t]) > stj + 1e-9))
    num.update(ev._flat('radius_vs_S_c', ev.versus_S_c(rows_b, [arr(q, 'S_c') for q in rows_t])))
    if all(q[f'ro_best_{p}'] is not None for q in rows_t for p in RO_SETUPS):   # every order of the receivers on every pass, as acup.reply_orders sums it up
        from .reply_orders import summarise, summarise_robust
        ro = [{**{key: q[f'{p}_r3.5'] for p, key in RO_SETUPS.items()}, **{key + '_best_order': q[f'ro_best_{p}'] for p, key in RO_SETUPS.items()}} for q in rows_t]
        num.update(ev._flat('reply_orders_all', summarise(ro, 1)))
        num.update(ev._flat('reply_orders_all_robust', summarise_robust(ro, 1)))
    # the moved defenders' velocity set to zero, on its 682 passes (as acup.moved_v0)
    v0 = [q for q in rows_t if q['Bv0_r3.5'] is not None]
    if v0:
        stv = np.array([q['stay_r3.5'] for q in v0])
        num['moved_v0_lam0.5.n_passes'] = len(v0)
        num['moved_v0_lam0.5.3.5.B_v0_worse'] = float(np.mean(np.array([q['Bv0_r3.5'] for q in v0]) > stv + 1e-9))
        num['moved_v0_lam0.5.3.5.B_worse'] = float(np.mean(np.array([q['B_r3.5'] for q in v0]) > stv + 1e-9))
    # the main-threat lane rule at each widening (as acup.mechanisms.rate_row and lane_thresholds_other_tests): a backfire is the static
    # plan worse than staying put after the reaction within 3.5 m, within 0.875 m (by more than 1e-9), or under the test draws (the same)
    bfs = {'': np.array([q['S_r3.5'] for q in rows_t]) > st35,
           'r0_875.': np.array([q['S_r0.875'] for q in rows_t]) > np.array([q['stay_r0.875'] for q in rows_t]) + 1e-9,
           'real.': np.array([q['test_S'] for q in rows_t]) > np.array([q['test_stay'] for q in rows_t]) + 1e-9}
    for pre, bf in bfs.items():
        if pre:
            num[f'mech.lane_rule.main_threat.{pre}base_rate'] = round(float(bf.mean()), 4)
        for t in LANE_T:
            hit = np.array([q['lane_main_1m' if t == 1.0 else f'lane_main_{t:g}m'] == 1 for q in rows_t])
            kk = f'mech.lane_rule.main_threat.{pre}by_threshold.{t:g}'
            num[kk + '.n_hit'] = int(hit.sum()); num[kk + '.n_backfire'] = int((hit & bf).sum())
            num[kk + '.backfire_rate'] = round(int((hit & bf).sum()) / int(hit.sum()), 4) if hit.sum() else None
            if hit.sum():   # as acup.mechanisms.boot_rate, per match hits and backfires among them, the 20 matches resampled 2,000 times, seed 0
                mts = sorted(set(q['match'] for q in rows_t)); mi = np.array([mts.index(q['match']) for q in rows_t])
                a_ = np.bincount(mi[hit & bf], minlength=len(mts)).astype(float); b_ = np.bincount(mi[hit], minlength=len(mts)).astype(float)
                ix = np.random.default_rng(0).integers(0, len(mts), size=(2000, len(mts)))
                nu, de_ = a_[ix].sum(1), b_[ix].sum(1); vv = nu[de_ > 0] / de_[de_ > 0]
                num[kk + '.ci95'] = [round(float(np.percentile(vv, 2.5)), 4), round(float(np.percentile(vv, 97.5)), 4)]
    # the two tests the plans were not built for (as acup.out_of_sample.summary), when the table has them
    if all(q['oos_pool_stay'] is not None for q in rows_t):
        X = {p: np.array([q[f'oos_pool_{p}'] for q in rows_t]) for p in OOS_POOL}; mt = np.array([q['match'] for q in rows_t])
        for p in ('S', 'S_c', 'E', 'B'):
            num[f'out_of_sample.pool.other_matches.{p}_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
        for o in ('S', 'S_c', 'E'):
            num[f'out_of_sample.pool.other_matches.matches_robust_below_{o}'] = int(sum(X['B'][mt == m].mean() < X[o][mt == m].mean() for m in sorted(set(mt.tolist()))))
    if all(q['oos_rel_stay_r0.875'] is not None for q in rows_t):
        for r in OOS_RADII:
            X = {p: np.array([q[f'oos_rel_{p}_r{r:g}'] for q in rows_t]) for p in OOS_REL}
            for p in ('S', 'B'):
                num[f'out_of_sample.centre.radii.{r:g}.release_centre.{p}_worse'] = float(np.mean(X[p] > X['stay'] + 1e-9))
                num[f'out_of_sample.centre.radii.{r:g}.release_centre.{p}_worse_1pp'] = float(np.mean(X[p] >= X['stay'] + 0.01 - 1e-12))
    # the robust plan searched again under the danger model variants (as acup.blend_variant.summary and acup.evidence.danger_robust_headline)
    drv = [c[3:-len('_test_stay')] for c in meta['columns'] if c.startswith('dr_') and c.endswith('_test_stay')]
    if drv:
        ent = {}
        for v in drv:
            q = [x for x in rows_t if x[f'dr_{v}_test_stay'] is not None]
            st, S, B = (np.array([x[f'dr_{v}_{p}_r3.5'] for x in q]) for p in VJ_SETUPS)
            Ts, TS, TB = (np.array([x[f'dr_{v}_test_{p}'] for x in q]) for p in VJ_SETUPS)
            ent[v] = dict(n_passes=len(q), r3_5=dict(S_worse=float(np.mean(S > st + 1e-9)), robust_worse=float(np.mean(B > st + 1e-9))),
                          test=dict(S_worse=float(np.mean(TS > Ts + 1e-9)), robust_worse=float(np.mean(TB > Ts + 1e-9))))
            num[f'danger_robust.{v}.3.5.S_worse'], num[f'danger_robust.{v}.3.5.robust_worse'] = ent[v]['r3_5']['S_worse'], ent[v]['r3_5']['robust_worse']
            num[f'danger_robust.{v}.test.S_worse'], num[f'danger_robust.{v}.test.robust_worse'] = ent[v]['test']['S_worse'], ent[v]['test']['robust_worse']
        num.update(ev._flat('danger_robust_headline', ev.danger_robust_headline(ent)))
    # the receivers' real deviations (as acup.deviation_weights)
    from .deviation_weights import weights
    dev = np.array([q[c] for q in rows_t for c in LENGTHS if q[c] is not None])
    num['deviation.n_receivers'] = int(len(dev))
    num['deviation.quantiles_m.median'] = float(np.percentile(dev, 50))
    num['deviation.share_within.3.5'] = float(np.mean(dev <= 3.5 + 1e-12))
    num['deviation.weights_rounded'] = [round(w, 3) for w in weights(dev)]
    # the featured pass (the 3-minute video, the technical report's Figure 1): its nine values (attack still, real movement, reaction within 0.875 m) from its row of the table
    from .cases import FEATURED
    fq = next((q for q in rows_t if (q['match'], q['event_id']) == tuple(FEATURED[0])), None)
    if fq:
        for name, col in (('staying_put', 'stay'), ('static', 'S'), ('robust', 'B')):
            num[f'figure1.values.{name}.frozen'] = fq[f'{col}_r0']
            num[f'figure1.values.{name}.real_movement'] = fq[f'test_{col}']
            num[f'figure1.values.{name}.r0_875'] = fq[f'{col}_r0.875']
            num[f'figure1.values.{name}.r3_5'] = fq[f'{col}_r3.5']
    # the shot check (as acup.shotcheck): the danger with each match left out of the logistic fit, and the ball's place alone
    from .shotcheck import auc, lomo
    y = np.array([q['lead_to_shot'] for q in rows_t], float); m = np.array([q['match'] for q in rows_t], float)
    D0 = np.array([q['stay_r0'] for q in rows_t]); lg = np.log(np.clip(D0, 1e-4, 1 - 1e-4) / (1 - np.clip(D0, 1e-4, 1 - 1e-4)))
    num['shot_check.auc.D0'] = auc(lomo(lg[:, None], y, m), y)
    num['shot_check.auc.base'] = auc(np.array([q['p_shot_ball'] for q in rows_t]), y)
    # the main model's set-ups judged by every danger model variant, on their 341 passes (as acup.variant_judge.summary and headline)
    from .variant_judge import headline, over_S, worse
    vjv = [c[3:-len('_test_stay')] for c in meta['columns'] if c.startswith('vj_') and c.endswith('_test_stay')]
    if vjv:
        ent = {}
        for v in vjv:
            q = [x for x in rows_t if x[f'vj_{v}_test_stay'] is not None]
            st, S, B = (np.array([x[f'vj_{v}_{p}_r3.5'] for x in q]) for p in VJ_SETUPS)
            Ts, TS, TB = (np.array([x[f'vj_{v}_test_{p}'] for x in q]) for p in VJ_SETUPS)
            ent[v] = dict(radii={'3.5': dict(robust_over_S=over_S(st, S, B))}, test=dict(S_worse=worse(TS, Ts), robust_worse=worse(TB, Ts)))
            num[f'fixed_spots.{v}.n_passes'] = len(q)
            num[f'fixed_spots.{v}.radii.3.5.robust_over_S'] = ent[v]['radii']['3.5']['robust_over_S']
            num[f'fixed_spots.{v}.test.S_worse'], num[f'fixed_spots.{v}.test.robust_worse'] = ent[v]['test']['S_worse'], ent[v]['test']['robust_worse']
        hl = headline(ent)
        for kk in ('n_variants', 'robust_over_S_3_5_min', 'robust_over_S_3_5_max', 'test_n_backfire_like_S', 'test_worse_no_lane_min', 'test_worse_no_lane_max'):
            num[f'fixed_spots_headline.{kk}'] = hl[kk]
    if 'test_dbp' in meta['columns']:   # DataBallPy's spots beside staying put, S and B on its passes (as acup.databallpy_run.summarize)
        from .databallpy_run import summarize
        qd = [q for q in rows_t if q['test_dbp'] is not None]
        X = {p: np.array([[q[f'{c}_r{r}'] for r in RK] + [q[f'test_{c}']] for q in qd]) for p, c in (('stay', 'stay'), ('S', 'S'), ('B', 'B'), ('dbp', 'dbp'))}
        sm = summarize(np.array([q['match'] for q in qd]), X)
        num.update(ev._flat('databallpy', {k: sm[k] for k in ('n_passes', 'n_matches', 'radii', 'real_movement')}))
    drows = [q for q in rows_t if q.get('det_stay_r3.5') is not None]
    if drows:   # only the players detected at release moving, beside the main results on the same passes (as acup.evidence.detected_blend)
        col = lambda p, j: f'test_{p}' if j is None else f'{p}_r{RK[j]}'   # noqa: E731   the main column; det_ in front for the detected run
        D = {name: {p: np.array([q['det_' + col(p, j)] for q in drows]) for p in ev.DET_PLANS} for name, j in ev.DET_READS}
        M = {name: {p: np.array([q[col(p, j)] for q in drows]) for p in ev.DET_PLANS} for name, j in ev.DET_READS}
        num.update(ev._flat('robust.movers_detected.blend', ev.detected_blend(np.array([q['match'] for q in drows]), D, M)))
    vrows = [q for q in rows_t if q.get('v0s_S_r3.5') is not None]
    if vrows:   # the plans searched again with the moved defenders standing still, beside the stored spots under the same rule (as acup.evidence.v0s_core)
        col = lambda p, j: (f'test_{p}' if j is None else f'{p}_r{RK[j]}') if p == 'stay' else (f'v0s_test_{p}' if j is None else f'v0s_{p}_r{RK[j]}')   # noqa: E731
        X = {name: {p: np.array([q[col(p, j)] for q in vrows]) for p in ev.V0S_PLANS} for name, j in ev.DET_READS}
        C = {c: np.array([int(q[f'v0s_{c}']) for q in vrows]) for c in V0S_COUNTS}
        num.update(ev._flat('moved_v0_search', ev.v0s_core(np.array([q['match'] for q in vrows]), X, C)))
    mrows = [q for q in rows_t if q['M_r3.5'] is not None]
    if not mrows:
        return num
    num['static_margin.n_passes'] = len(mrows)
    num['static_margin.radius.3.5.S_margin_worse'] = float(np.mean(np.array([q['M_r3.5'] for q in mrows]) > np.array([q['stay_r3.5'] for q in mrows]) + 1e-9))   # as acup.static_margin.summary
    num['static_margin.radius.3.5.S_worse'] = float(np.mean(np.array([q['S_r3.5'] for q in mrows]) > np.array([q['stay_r3.5'] for q in mrows]) + 1e-9))
    return num


# the numbers the README quotes, in its order: (what the README says, numbers.json key)
QUOTED = [   # standard advice is the static plan (S), reply-aware advice the robust plan
    ('against the most dangerous reply, standard advice made a shot more likely than standing still on 1 pass in 8 (11.9%)', 'radius.radii.3.5.S_worse'),
    ('  advice that plans for the reply, under 1 in 100 (0.9%)', 'radius.radii.3.5.robust_worse'),
    ('against realistic reactions, 42 of 3,407 passes', 'headline.real_movement.S_worse'),
    ('  against none', 'headline.real_movement.robust_worse'),
    ('one pass, standard advice promises 24% if nobody reacts', 'figure1.values.static.frozen'),
    ('  then the chance jumps to 55%', 'figure1.values.static.r0_875'),
    ('  43% had Sydney stood still', 'figure1.values.staying_put.r0_875'),
    ('  reply-aware advice, 28.5%', 'figure1.values.robust.r0_875'),
    ('we froze 3,407 passes', 'headline.n_passes'),
    ('against realistic reactions, standing still 20.1%', 'headline.real_movement.stay'),
    ('  standard 14.9%', 'headline.real_movement.S'),
    ('  reply-aware 14.3%', 'headline.real_movement.robust'),
    ('with reactions from other matches, reply-aware advice backfired on 1 pass', 'out_of_sample.pool.other_matches.B_worse'),
    ('  standard advice on 42', 'out_of_sample.pool.other_matches.S_worse'),
    ('if attackers never react, standard advice 13.8%', 'radius.radii.0.S'),
    ('  against 14.4%', 'radius.radii.0.robust'),
    ('for coaches, the main threat\'s lane opened by 0.5 m, 51% backfired against the worst case', 'mech.lane_rule.main_threat.by_threshold.0.5.backfire_rate'),
    ('  by 1 m, 65%', 'mech.lane_rule.main_threat.by_threshold.1.backfire_rate'),
    ('  by 1.5 m, 91%', 'mech.lane_rule.main_threat.by_threshold.1.5.backfire_rate'),
]   # how each number is written in README.md is checked by README_TEXT, how it is written in the figure card by CARDS and render.py

# the numbers as they are written: (a passage of the file, the numbers.json key, how the value is written, the value as written there).
# Every passage must be in the file word for word, and the value formatted from numbers.json must read as written (_written, _freq_ok).
# The README's other figures are not results and are not checked here: the video's length (43 seconds, 3 minutes), the data's 20
# matches (and the other 19 of a pass's match), the reach of 3.5 m, the 200 fake advices of the pre-registered test, the steps of the
# lane (0.5 m, 1 m, 1.5 m) and the running times in the Reproduce block.
README_FILE = ROOT / 'README.md'
README_TEXT = [
    ('made a shot more likely than standing still on 1 pass in 8 against their most dangerous reply', 'radius.radii.3.5.S_worse', 'freq', '1 pass in 8'),
    ('Advice that plans for their reply did so on under 1 in 100.', 'radius.radii.3.5.robust_worse', 'freq', 'under 1 in 100'),
    ('raised the odds of a shot by 27%.', 'real_test.h8.shot.M2_b_RA', 'expm1_pct0', '27%'),
    ('promising a 24% chance of a shot if nobody reacts', 'figure1.values.static.frozen', 'pct0', '24%'),
    ('the chance jumps to 55%, worse than the 43% of standing still', 'figure1.values.static.r0_875', 'pct0', '55%'),
    ('the chance jumps to 55%, worse than the 43% of standing still', 'figure1.values.staying_put.r0_875', 'pct0', '43%'),
    ('After the same reaction it gives 28.5%', 'figure1.values.robust.r0_875', 'pct1', '28.5%'),
    ('We froze 3,407 attacking-third passes', 'headline.n_passes', 'int', '3,407'),
    ('How often each kind of advice backfires over 3,407 passes', 'headline.n_passes', 'int', '3,407'),
    ('(standing still 20.1%, standard 14.9%, reply-aware 14.3%)', 'headline.real_movement.stay', 'pct1', '20.1%'),
    ('(standing still 20.1%, standard 14.9%, reply-aware 14.3%)', 'headline.real_movement.S', 'pct1', '14.9%'),
    ('(standing still 20.1%, standard 14.9%, reply-aware 14.3%)', 'headline.real_movement.robust', 'pct1', '14.3%'),
    ('Reply-aware advice backfired on no pass against unseen reactions', 'headline.real_movement.robust_worse', 'freq', 'no pass'),
    ('and on 1 with reactions from other matches; standard advice on 42 either way', 'out_of_sample.pool.other_matches.B_worse', 'count', '1'),
    ('and on 1 with reactions from other matches; standard advice on 42 either way', 'out_of_sample.pool.other_matches.S_worse', 'count', '42'),
    ('and on 1 with reactions from other matches; standard advice on 42 either way', 'headline.real_movement.S_worse', 'count', '42'),
    ('(13.8% against 14.4%)', 'radius.radii.0.S', 'pct1', '13.8%'),
    ('(13.8% against 14.4%)', 'radius.radii.0.robust', 'pct1', '14.4%'),
    ('each made 40% to 66% of passes worse than standing still', 'naive.3.5.lane_block2_worse', 'pct0', '40%'),
    ('each made 40% to 66% of passes worse than standing still', 'naive.3.5.carry_on_worse', 'pct0', '66%'),
    ('with AUC 0.80, against 0.61 from distance.', 'fit.lomo_success.lane.attacking_third.auc', 'f2', '0.80'),
    ('with AUC 0.80, against 0.61 from distance.', 'fit.lomo_success.distance.attacking_third.auc', 'f2', '0.61'),
    ('At each second of attacking-third possession (7,752 moments)', 'real_test.h8.n_passes', 'int', '7,752'),
    ('(AUC 0.71 against 0.70, final third)', 'learned_judge.gate1.attacking_third.auc_full', 'f2', '0.71'),
    ('(AUC 0.71 against 0.70, final third)', 'learned_judge.gate1.attacking_third.auc_ball', 'f2', '0.70'),
    ('ending in a shot by 27% (95% interval 8% to 49%)', 'real_test.h8.shot.M2_b_RA', 'expm1_pct0', '27%'),
    ('ending in a shot by 27% (95% interval 8% to 49%)', 'real_test.h8.shot.M2_b_RA_ci', 'ci_expm1_pct0', '8% to 49%'),
    ('beyond 200 shuffled fake advices (p = 0.005)', 'real_test.h8.shot.p_perm', 'f3', '0.005'),
    ('as in our main results, passed too (p = 0.005)', 'real_test.h9full.shot.p_perm', 'f3', '0.005'),
    ('an earlier coarse-grid run did not (p = 0.11)', 'real_test.h9.shot.p_perm', 'f2', '0.11'),
    ('51% of those passes backfired against the worst case', 'mech.lane_rule.main_threat.by_threshold.0.5.backfire_rate', 'pct0', '51%'),
    ('by 1 m, 65%', 'mech.lane_rule.main_threat.by_threshold.1.backfire_rate', 'pct0', '65%'),
    ('by 1.5 m, 91%', 'mech.lane_rule.main_threat.by_threshold.1.5.backfire_rate', 'pct0', '91%'),
]
REPORT_FILE = ROOT / 'tools' / 'report' / 'report.md'   # the text of docs/technical_report.pdf (tools/report/build_report.py)
REPORT_TEXT = [
    ('Over 3,407 passes', 'headline.n_passes', 'int', '3,407'),
    ('the static plan backfires on about 1 pass in 80 when', 'headline.real_movement.S_worse', 'freq', 'about 1 pass in 80'),
    ('about 1 in 30 when each takes the most damaging spot within 0.9 m', 'radius.radii.0.875.S_worse', 'freq', 'about 1 in 30'),
    ('and about 1 in 8 within 3.5 m', 'radius.radii.3.5.S_worse', 'freq', 'about 1 in 8'),
    ('The robust plan backfires on none, about 1 in 1,000 and fewer than 1 in 100.', 'headline.real_movement.robust_worse', 'freq', 'none'),
    ('The robust plan backfires on none, about 1 in 1,000 and fewer than 1 in 100.', 'radius.radii.0.875.robust_worse', 'freq', 'about 1 in 1,000'),
    ('The robust plan backfires on none, about 1 in 1,000 and fewer than 1 in 100.', 'radius.radii.3.5.robust_worse', 'freq', 'fewer than 1 in 100'),
    ('from 20.1% to 14.9% (static) and 14.3% (robust)', 'headline.real_movement.stay', 'pct1', '20.1%'),
    ('from 20.1% to 14.9% (static) and 14.3% (robust)', 'headline.real_movement.S', 'pct1', '14.9%'),
    ('from 20.1% to 14.9% (static) and 14.3% (robust)', 'headline.real_movement.robust', 'pct1', '14.3%'),
    ('the chance that the pass leads to a shot is 39%', 'figure1.values.staying_put.frozen', 'pct0', '39%'),
    ('infield and promises 24%', 'figure1.values.static.frozen', 'pct0', '24%'),
    ('the nearest outfield defender is 2.7 m from the low pass', 'figure1.nearest_outfield_untrimmed.static.gap_m', 'f1', '2.7'),
    ('the chance is 55%', 'figure1.values.static.r0_875', 'pct0', '55%'),
    ('the same kind of reaction would reach 43%', 'figure1.values.staying_put.r0_875', 'pct0', '43%'),
    ('the chance is 28.5%', 'figure1.values.robust.r0_875', 'pct1', '28.5%'),
    ('stands 1.5 m beyond Jovanovic', 'figure1.goalkeeper.to_main_threat_after_reply_m.static', 'f1', '1.5'),
    ('with an AUC of 0.80, against 0.61 from pass length alone', 'fit.lomo_success.lane.attacking_third.auc', 'f2', '0.80'),
    ('with an AUC of 0.80, against 0.61 from pass length alone', 'fit.lomo_success.distance.attacking_third.auc', 'f2', '0.61'),
    ('Each pass gets 20 such draws.', 'real_moves.draws', 'int', '20'),
    ('the median real gap of 0.8 m', 'deviation.quantiles_m.median', 'f1', '0.8'),
    ('which only 0.2% of real receivers exceed', 'deviation.share_within.3.5', 'pct1c', '0.2%'),
    ('planned on 20 realistic draws per pass and scored on 20 others', 'real_moves.draws', 'int', '20'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'headline.real_movement.S_worse', 'pct1', '1.2%'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'radius.radii.0.875.S_worse', 'pct1', '3.6%'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'radius.radii.3.5.S_worse', 'pct1', '11.9%'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'headline.real_movement.S_worse', 'count', '42'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'radius.radii.0.875.S_worse', 'count', '122'),
    ('backfires on 1.2%, 3.6% and 11.9% of passes (42, 122 and 405 of 3,407)', 'radius.radii.3.5.S_worse', 'count', '405'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'headline.real_movement.robust_worse', 'pct1', '0%'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'radius.radii.0.875.robust_worse', 'pct1', '0.1%'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'radius.radii.3.5.robust_worse', 'pct1', '0.9%'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'headline.real_movement.robust_worse', 'count', '0'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'radius.radii.0.875.robust_worse', 'count', '3'),
    ('backfires on 0%, 0.1% and 0.9% (0, 3 and 29)', 'radius.radii.3.5.robust_worse', 'count', '29'),
    ('by 0.6 percentage points more than the static plan', 'headline.real_movement.robust_minus_S_pp', 'pp1abs', '0.6'),
    ('it lowers it by 3.0 points more, a cut 54% bigger (95% interval 50 to 59)', 'radius.radii.3.5.robust_minus_S_pp', 'pp1abs', '3.0'),
    ('it lowers it by 3.0 points more, a cut 54% bigger (95% interval 50 to 59)', 'radius.radii.3.5.robust_over_S', 'pct0', '54%'),
    ('it lowers it by 3.0 points more, a cut 54% bigger (95% interval 50 to 59)', 'radius.radii.3.5.robust_over_S_ci', 'ci_pct0', '50 to 59'),
    ('its cut is 9% smaller, 14.4% against 13.8%', 'radius.radii.0.robust_over_S', 'pct0abs', '9%'),
    ('its cut is 9% smaller, 14.4% against 13.8%', 'radius.radii.0.robust', 'pct1', '14.4%'),
    ('its cut is 9% smaller, 14.4% against 13.8%', 'radius.radii.0.S', 'pct1', '13.8%'),
    ('from the nearest defender (57 passes)', 'mech.lane_rule.main_threat.real.by_threshold.1.n_hit', 'int', '57'),
    ('it backfires on 14% of them after a realistic reaction (95% interval 5 to 25), against 1.2% overall',
     'mech.lane_rule.main_threat.real.by_threshold.1.backfire_rate', 'pct0', '14%'),
    ('it backfires on 14% of them after a realistic reaction (95% interval 5 to 25), against 1.2% overall',
     'mech.lane_rule.main_threat.real.by_threshold.1.ci95', 'ci_pct0', '5 to 25'),
    ('it backfires on 14% of them after a realistic reaction (95% interval 5 to 25), against 1.2% overall',
     'mech.lane_rule.main_threat.real.base_rate', 'pct1', '1.2%'),
    ('completion 37 points lower (95% interval 27 to 46)', 'lane_rule.data.main.diff_pp', 'f0abs', '37'),
    ('completion 37 points lower (95% interval 27 to 46)', 'lane_rule.data.main.ci95_pp', 'ci_f0', '27 to 46'),
    ('under each of 11 other versions of the model on 341 passes', 'danger_robust_headline.n_variants', 'int', '11'),
    ('under each of 11 other versions of the model on 341 passes', 'danger_robust_headline.n_passes', 'int', '341'),
    ('the chance of a shot is 21.2%, above staying put at 20.1%', 'naive.real.drop1.5', 'pct1', '21.2%'),
    ('the chance of a shot is 21.2%, above staying put at 20.1%', 'naive.real.stay', 'pct1', '20.1%'),
    ('the rule is worse than staying put on 63% of passes', 'naive.real.drop1.5_worse', 'pct0', '63%'),
    ('After a worst case within 3.5 m it is 32.1% against 30.9%, worse on 61%.', 'naive.3.5.drop1.5', 'pct1', '32.1%'),
    ('After a worst case within 3.5 m it is 32.1% against 30.9%, worse on 61%.', 'naive.3.5.stay', 'pct1', '30.9%'),
    ('After a worst case within 3.5 m it is 32.1% against 30.9%, worse on 61%.', 'naive.3.5.drop1.5_worse', 'pct0', '61%'),
    ('the five simple set-ups leave 40% to 66% of passes worse', 'naive.3.5.lane_block2_worse', 'pct0', '40%'),
    ('the five simple set-ups leave 40% to 66% of passes worse', 'naive.3.5.carry_on_worse', 'pct0', '66%'),
    ('At the 3,363 releases with a moved defender the camera saw (H7)', 'real_test.h7.n_passes', 'int', '3,363'),
    ('it does not (\u22120.003 per metre, 95% interval \u22120.268 to +0.283)', 'real_test.h7.shot.M2_b_RA', 'sf3', '\u22120.003'),
    ('it does not (\u22120.003 per metre, 95% interval \u22120.268 to +0.283)', 'real_test.h7.shot.M2_b_RA_ci', 'ci_sf3', '\u22120.268 to +0.283'),
    ('7,752 moments with each of the six outfield defenders nearest the ball', 'real_test.h8.n_passes', 'int', '7,752'),
    ('each metre further from the advice goes with 27% higher odds', 'real_test.h8.shot.M2_b_RA', 'expm1_pct0', '27%'),
    ('(95% interval 8% to 49%), and the advice beats the fake policies (p = 0.005)', 'real_test.h8.shot.M2_b_RA_ci', 'ci_expm1_pct0', '8% to 49%'),
    ('(95% interval 8% to 49%), and the advice beats the fake policies (p = 0.005)', 'real_test.h8.shot.p_perm', 'f3', '0.005'),
    ('(+0.085 per metre, 95% interval \u22120.065 to +0.223)', 'real_test.h8.robust.no_zones.M1_b_RA', 'sf3', '+0.085'),
    ('(+0.085 per metre, 95% interval \u22120.065 to +0.223)', 'real_test.h8.robust.no_zones.M1_b_RA_ci', 'ci_sf3', '\u22120.065 to +0.223'),
    ('(22.8%, 20.7%, 21.1%, 23.9%)', 'real_test.h8.robust.quartiles.shot_rate', 'pct1_list', '22.8%, 20.7%, 21.1%, 23.9%'),
    ('(difference +0.185 per metre, 95% interval \u22120.105 to +0.469)', 'real_test.h8.robust.M2_b_RA_minus_b_S', 'sf3', '+0.185'),
    ('(difference +0.185 per metre, 95% interval \u22120.105 to +0.469)', 'real_test.h8.robust.M2_b_RA_minus_b_S_ci', 'ci_sf3', '\u22120.105 to +0.469'),
    ('points the same way (+0.154 per metre, 95% interval +0.010 to +0.299)', 'real_test.h9.shot.M2_b_RA', 'sf3', '+0.154'),
    ('points the same way (+0.154 per metre, 95% interval +0.010 to +0.299)', 'real_test.h9.shot.M2_b_RA_ci', 'ci_sf3', '+0.010 to +0.299'),
    ('does not beat the fake policies (p = 0.11)', 'real_test.h9.shot.p_perm', 'f2', '0.11'),
    ('with 22% higher odds per metre (95% interval 7% to 40%, p = 0.005)', 'real_test.h9full.shot.M2_b_RA', 'expm1_pct0', '22%'),
    ('with 22% higher odds per metre (95% interval 7% to 40%, p = 0.005)', 'real_test.h9full.shot.M2_b_RA_ci', 'ci_expm1_pct0', '7% to 40%'),
    ('with 22% higher odds per metre (95% interval 7% to 40%, p = 0.005)', 'real_test.h9full.shot.p_perm', 'f3', '0.005'),
    ('AUC 0.713 against 0.696', 'learned_judge.gate1.attacking_third.auc_full', 'f3', '0.713'),
    ('AUC 0.713 against 0.696', 'learned_judge.gate1.attacking_third.auc_ball', 'f3', '0.696'),
    ('the 95% interval of the difference, +0.001 to +0.033, starts', 'learned_judge.gate1.attacking_third.diff_ci', 'ci_sf3', '+0.001 to +0.033'),
    ('worse than staying put on 40.2% of passes against 44.3%', 'learned_judge.gate2.C2.share_worse_than_stay_R', 'pct1', '40.2%'),
    ('worse than staying put on 40.2% of passes against 44.3%', 'learned_judge.gate2.C2.share_worse_than_stay_S', 'pct1', '44.3%'),
    ('difference \u22124.1 points, 95% interval \u22126.1 to \u22122.1', 'learned_judge.gate2.C2.R_minus_S', 'spp1', '\u22124.1'),
    ('difference \u22124.1 points, 95% interval \u22126.1 to \u22122.1', 'learned_judge.gate2.C2.ci', 'ci_spp1', '\u22126.1 to \u22122.1'),
    ('worse than staying put on 39.8% of passes against 44.3%', 'learned_judge.h11.by_rule.own.D2.share_worse_than_stay_B', 'pct1', '39.8%'),
    ('worse than staying put on 39.8% of passes against 44.3%', 'learned_judge.h11.by_rule.own.D2.share_worse_than_stay_S', 'pct1', '44.3%'),
    ('difference \u22124.5 points, 95% interval \u22126.1 to \u22122.8', 'learned_judge.h11.by_rule.own.D2.B_minus_S', 'spp1', '\u22124.5'),
    ('difference \u22124.5 points, 95% interval \u22126.1 to \u22122.8', 'learned_judge.h11.by_rule.own.D2.ci', 'ci_spp1', '\u22126.1 to \u22122.8'),
    ('backfires on at most 0.6% after realistic reactions (static plan up to 4.1%)', 'danger_robust_headline.test.robust_worse_max', 'pct1', '0.6%'),
    ('backfires on at most 0.6% after realistic reactions (static plan up to 4.1%)', 'danger_robust_headline.test.S_worse_max', 'pct1', '4.1%'),
    ('and 2.6% after a worst case within 3.5 m (static plan up to 19.4%)', 'danger_robust_headline.r3_5.robust_worse_max', 'pct1', '2.6%'),
    ('and 2.6% after a worst case within 3.5 m (static plan up to 19.4%)', 'danger_robust_headline.r3_5.S_worse_max', 'pct1', '19.4%'),
    ('the robust plan backfires at 3.5 m on 0.3%', 'danger_robust.success_lane_mid_press.3.5.robust_worse', 'pct1', '0.3%'),
    ('(AUC 0.68 against 0.69)', 'shot_check.auc.D0', 'f2', '0.68'),
    ('(AUC 0.68 against 0.69)', 'shot_check.auc.base', 'f2', '0.69'),
    ('on 2.6% of 682 sampled passes instead of 0.7%, or 1.5% if replanned that way', 'moved_v0_lam0.5.3.5.B_v0_worse', 'pct1', '2.6%'),
    ('on 2.6% of 682 sampled passes instead of 0.7%, or 1.5% if replanned that way', 'moved_v0_lam0.5.n_passes', 'int', '682'),
    ('on 2.6% of 682 sampled passes instead of 0.7%, or 1.5% if replanned that way', 'moved_v0_lam0.5.3.5.B_worse', 'pct1', '0.7%'),
    ('on 2.6% of 682 sampled passes instead of 0.7%, or 1.5% if replanned that way', 'moved_v0_search.r3.5.B_v0_worse', 'pct1', '1.5%'),
]


def _written(N, key, how):
    """The value of a numbers.json key as the text writes it."""
    v = N[key]
    if how == 'int':
        return f'{int(round(v[0] if isinstance(v, list) else v)):,}'
    if how == 'count':   # a share of all analysed passes, as a number of passes
        n = v * N['headline.n_passes']
        return f'{round(n):,}' if abs(n - round(n)) < 1e-6 else f'{n:.3f} (not a whole number of passes)'
    if how in ('pct0', 'pct1'):
        return '0%' if v == 0 else f'{100 * v:.{how[-1]}f}%'
    if how == 'pct1c':
        return f'{100 * (1 - v):.1f}%'
    if how == 'pct0abs':
        return f'{abs(100 * v):.0f}%'
    if how == 'pp1abs':
        return f'{abs(v):.1f}'
    if how == 'f0abs':
        return f'{abs(v):.0f}'
    if how in ('f1', 'f2', 'f3'):
        return f'{v:.{how[-1]}f}'
    if how == 'sf3':   # a signed coefficient, the minus sign as the text writes it
        return f'{v:+.3f}'.replace('-', '\u2212')
    if how == 'ci_sf3':
        return f"{f'{v[0]:+.3f}'.replace('-', chr(0x2212))} to {f'{v[1]:+.3f}'.replace('-', chr(0x2212))}"
    if how == 'expm1_pct0':   # a logit coefficient per metre as the change in the odds, exp(b) - 1
        return f'{100 * math.expm1(v):.0f}%'
    if how == 'ci_expm1_pct0':
        return f'{100 * math.expm1(v[0]):.0f}% to {100 * math.expm1(v[1]):.0f}%'
    if how == 'spp1':   # a difference of two shares, in points, signed as the text writes it
        return f'{100 * v:+.1f}'.replace('-', '\u2212')
    if how == 'ci_spp1':
        return f"{f'{100 * v[0]:+.1f}'.replace('-', chr(0x2212))} to {f'{100 * v[1]:+.1f}'.replace('-', chr(0x2212))}"
    if how == 'pct1_list':
        return ', '.join(f'{100 * x:.1f}%' for x in v)
    if how == 'cm0':   # metres written in whole centimetres
        return f'{100 * v:.0f}'
    if how == 'ci_pct0':
        return f'{100 * v[0]:.0f} to {100 * v[1]:.0f}'
    if how == 'ci_f0':
        return f'{v[0]:.0f} to {v[1]:.0f}'
    raise ValueError(how)


def _freq_ok(text, p):
    """Words for a share of passes. Never, none or no pass only for 0; under or fewer than 1 in N only below 1/N; 1 in N (or 1 pass in N, with
    or without about) within a quarter of 1/p."""
    t = text.strip().lower().replace('1 pass in', '1 in')
    t = t[len('about '):] if t.startswith('about ') else t
    if t in ('never', 'none', 'no pass'):
        return p == 0
    m = re.fullmatch(r'(?:under|fewer than) 1 in ([\d,]+)', t)
    if m:
        return 0 < p < 1 / int(m[1].replace(',', ''))
    m = re.fullmatch(r'1 in ([\d,]+)', t)
    return bool(m) and p > 0 and abs(int(m[1].replace(',', '')) * p - 1) <= 0.25


def text_status(path, entries, N):
    """For each entry, whether its passage is in the file word for word and its value reads as written there."""
    if not path.exists():
        return None
    text = ' '.join(path.read_text().split())   # line breaks inside a sentence do not count
    out = []
    for passage, key, how, shown in entries:
        if passage not in text or shown not in passage:
            out.append((passage, key, shown, 'NOT IN THE TEXT'))
        elif N.get(key) is None:
            out.append((passage, key, shown, 'NOT IN numbers.json'))
        elif how == 'freq':
            out.append((passage, key, shown, 'READS AS WRITTEN' if _freq_ok(shown, N[key]) else f'DOES NOT FIT {N[key]:.6g}'))
        else:
            w = _written(N, key, how)
            out.append((passage, key, shown, 'READS AS WRITTEN' if w == shown else f'WRITTEN {shown}, numbers.json gives {w}'))
    return out
EXTRA = ['radius_vs_S_c.radii.3.5.robust_over_S_c', 'radius_vs_S_c.radii.0.875.robust_over_S_c', 'headline.real_movement.robust_over_S', 'headline.real_movement.robust_minus_S_c_pp',
         'radius.data_weighted.robust_over_S', 'deviation.weights_rounded', 'static_margin.radius.3.5.S_margin_worse',
         # numbers the README does not quote, checked all the same (several are in the technical report, docs/METHOD.md and KNOWN_ISSUES.md)
         'figure1.values.robust.frozen', 'figure1.values.staying_put.real_movement', 'figure1.values.static.real_movement',
         'figure1.values.robust.real_movement', 'radius.radii.0.875.S_worse', 'radius.radii.0.875.robust_worse', 'headline.real_movement.robust_minus_S_pp',
         'headline.real_movement.S_c', 'radius_vs_S_c.radii.3.5.S_c_worse', 'fixed_spots_headline.n_variants',
         'mech.lane_rule.main_threat.real.by_threshold.1.n_hit', 'mech.lane_rule.main_threat.real.by_threshold.1.backfire_rate',
         'mech.lane_rule.main_threat.real.by_threshold.1.ci95', 'mech.lane_rule.main_threat.real.base_rate',
         'danger_robust.success_lane_mid_press.3.5.robust_worse', 'moved_v0_lam0.5.3.5.B_v0_worse', 'moved_v0_lam0.5.3.5.B_worse',
         'moved_v0_lam0.5.n_passes', 'moved_v0_search.r3.5.B_v0_worse',
         'headline.real_movement.matches_robust_below_S', 'headline.real_movement.matches_robust_below_S_c',
         'fixed_spots_headline.test_worse_no_lane_min', 'fixed_spots_headline.test_worse_no_lane_max',
         'roles.groups.all.S.move.mean', 'roles.groups.all.B.move.mean', 'sc_agree.all.n_pairs', 'sc_agree.all.success.knn_pass', 'sc_agree.all.success.knn_pass_ci',   # not in the table, listed so they stay in view
         'mech.lane_rule.main_threat.by_threshold.0.5.backfire_rate', 'mech.lane_rule.main_threat.by_threshold.1.5.backfire_rate',
         'mech.lane_rule.main_threat.by_threshold.1.n_hit', 'mech.lane_rule.main_threat.by_threshold.1.backfire_rate', 'mech.lane_rule.main_threat.by_threshold.1.ci95',
         'danger_robust_headline.r3_5.robust_worse_min', 'danger_robust_headline.r3_5.S_worse_min',
         'out_of_sample.centre.radii.0.875.release_centre.S_worse', 'out_of_sample.centre.radii.0.875.release_centre.B_worse',
         'out_of_sample.pool.other_matches.matches_robust_below_S', 'out_of_sample.pool.other_matches.matches_robust_below_S_c',
         'expected_plan.stress_0.875.S_c_worse', 'expected_plan.stress_3.5.S_c_worse',
         'radius.radii.5.25.S_worse', 'radius.radii.5.25.robust_worse', 'headline.real_movement.matches_reaction_only_below_S_c', 'expected_plan.stress_3.5.E_worse',
         'presser.neither_pulls', 'presser.groups.neither_pulls.r3_5.robust_over_S', 'headline.symmetric.radii.3.5.robust_over_S',
         'fixed_spots_headline.robust_over_S_3_5_min', 'fixed_spots_headline.robust_over_S_3_5_max', 'fixed_spots_headline.test_n_backfire_like_S',
         'fixed_spots.base.radii.3.5.robust_over_S']   # not in the README, checked all the same
FIGURES = ['radius.radii.{r}.S_worse', 'radius.radii.{r}.robust_worse']   # docs/figures/fig2_intervals.png, panel b draws the worst cases of 0.875 and 3.5 m, every radius is checked; panel a is per_match.*
_RO = (('staying put', 'reply_orders_all.BR0'), ('the static plan', 'reply_orders_all.BR_S'), ('the fixed-reach plan', 'reply_orders_all.BR_R'),
       ('the reaction-only plan', 'reply_orders_all.BR_Ua'), ('the robust plan', 'reply_orders_all_robust.BR_B'))
KNOWN = ([(f'another order of the receivers finds a higher reaction after {lab}, passes', f'{k}.n_higher') for lab, k in _RO]   # KNOWN_ISSUES.md, every pass
         + [(f'  share ({lab})', f'{k}.share_higher') for lab, k in _RO] + [(f'  higher by, points on average ({lab})', f'{k}.mean_pp') for lab, k in _RO]
         + [(f'  by more than a point, passes ({lab})', f'{k}.n_higher_1pp') for lab, k in _RO] + [(f'  at most, points ({lab})', f'{k}.max_pp') for lab, k in _RO]
         + [('with the best order of every pass, the static plan worse than staying put', 'reply_orders_all.best_order.S_worse'),
            ('  the robust plan worse than staying put', 'reply_orders_all_robust.best_order.robust_worse'),
            ('  the robust plan removes beyond the static plan', 'reply_orders_all_robust.best_order.robust_over_S'),
            ('  with the stored order', 'reply_orders_all_robust.stored.robust_over_S')])
NOT_IN_TABLE = [
    ('real passes, on matches left out it separates completed from failed final-third passes with AUC 0.80', 'fit.lomo_success.lane.attacking_third.auc',
     'it fits the success model to every pass outcome, 3,418 final-third passes with the eleven the engine leaves out, which needs the tracking and event data (acup.fit)'),
    ('  0.77 without the pass-line term (docs/METHOD.md)', 'fit.lomo_success.nolane.attacking_third.auc', 'the same'),
    ('  0.61 from distance', 'fit.lomo_success.distance.attacking_third.auc', 'the same'),
    ('the technical report, real final-third passes with a defender within 1 m of their line', 'lane_rule.data.main.threshold_m',
     'it needs the lane distance of every final-third pass from the players\' places, 3,418 passes with the eleven the engine leaves out, and the success model fitted with each match left out (acup.lane_rule)'),
    ('  were completed 49% of the time', 'lane_rule.data.main.raw_on', 'the same'),
    ('  open ones 93%', 'lane_rule.data.raw_open', 'the same'),
    ('  between passes equally likely by distance and space the gap is 37 percentage points', 'lane_rule.data.main.diff_pp', 'the same'),
    ('  95% interval 27 to 46', 'lane_rule.data.main.ci95_pp', 'the same'),
    ('one pass, Jovanovic is free for the low pass (nearest outfield defender 2.7 m from it)', 'figure1.nearest_outfield_untrimmed.static.gap_m',
     'it is the distance from the nearest outfield defender to the line from the ball to Jovanovic after his reaction, which needs the players\' places; acup.featured_geometry computes them from the data'),
    ('the technical report, the goalkeeper, whom no plan moves, stands 1.5 m beyond Jovanovic', 'figure1.goalkeeper.to_main_threat_after_reply_m.static',
     'the goalkeeper\'s distance from Jovanovic after his reaction, the end of that line; acup.featured_geometry'),
    ('one pass, the robust plan keeps Courtney-Perkins in the path of that pass (0.10 m from it)', 'figure1.robust_cover_to_static_lane_m',
     'the same, for J. Courtney-Perkins at his robust spot; acup.featured_geometry'),
    ('the featured pass\'s geometry, the defender nearest the pass line and how far, where the receivers end, the offside line', 'figure1.gap_to_pass_line_m.robust',
     'it needs the players\' places, which the table leaves out by design; acup.featured_geometry computes it, and scripts/quickstart.sh rebuilds that pass from the data'),
    ('the five simple rules, 40% to 66% worse than standing still at 3.5 m (keeping to the run 66%)', 'naive.3.5.carry_on_worse',
     'the simple set-ups are judged from the players\' places (acup.naive_setups, acup.lane_block), which the table leaves out'),
    ('  two lane-blocking rules, the lower end 40%', 'naive.3.5.lane_block2_worse', 'the same'),
    ('  dropping 1.5 m towards goal', 'naive.3.5.drop1.5_worse', 'the same'),
    ('real possessions, 7,752 moments', 'real_test.h8.n_passes',
     'they come from every second of possession in the tracking, not from the passes (acup.possession_moments, acup.real_moments_test)'),
    ('  each metre further from the advice, 27% higher odds of a shot (95% interval 8% to 49%)', 'real_test.h8.shot.M2_b_RA', 'the same'),
    ('  beyond 200 shuffled fake advices, p = 0.005', 'real_test.h8.shot.p_perm', 'the same'),
    ('  the six planned together on a coarser grid, p = 0.11', 'real_test.h9.shot.p_perm', 'the same'),
    ('  the six planned together at full precision, p = 0.005', 'real_test.h9full.shot.p_perm', 'the same'),
]
ROLE_GROUPS = ('centre_back', 'full_back', 'defensive_mid', 'wide_mid', 'attacking_mid', 'wide_attacker', 'centre_forward')   # acup.roles.GROUPS


def _every_role(N):
    """In every role the robust plan moves defenders more towards the ball than the static plan, and its spot is nearer the main threat's
    line than the static plan's for the same defender with the whole interval below 0."""
    if all(N.get(f'roles.groups.{g}.n') is None for g in ROLE_GROUPS):
        return None, 'not in numbers.json'
    bad = [g for g in ROLE_GROUPS if N.get(f'roles.groups.{g}.B.to_ball.mean') is None or not (N[f'roles.groups.{g}.B.to_ball.mean'] > N[f'roles.groups.{g}.S.to_ball.mean']
                                                                                                  and N[f'roles.groups.{g}.lane_robust_minus_static.ci'][1] < 0)]
    return (not bad and all(f'roles.groups.{g}.n' in N for g in ROLE_GROUPS)), ('every role' if not bad else 'fails for ' + ', '.join(bad))


def _on_average_nearer(N):
    """Over all moved defenders, the robust plan moves them further towards the ball than the static plan, and its spot is nearer the
    main threat's lane than the static plan's for the same defender, the whole interval below 0 (acup.roles, group all)."""
    a, b, ci = N.get('roles.groups.all.B.to_ball.mean'), N.get('roles.groups.all.S.to_ball.mean'), N.get('roles.groups.all.lane_robust_minus_static.ci')
    if a is None or b is None or ci is None:
        return None, 'not in numbers.json'
    return a > b and ci[1] < 0, f'towards the ball {a:.2f} m against {b:.2f} m, robust minus static distance to the lane [{ci[0]:.2f}, {ci[1]:.2f}] m'


def _no_better_than_ball(N):
    """Across passes, the danger ranks real shots no better than the ball's position alone (acup.shotcheck)."""
    a, b = N.get('shot_check.auc.D0'), N.get('shot_check.auc.base')
    if a is None or b is None:
        return None, 'not in numbers.json'
    return a <= b, f'AUC {a:.3f} against {b:.3f} for ball position'


def _both_beat_still(N):
    """Under real movement both plans give a lower mean danger than staying put, and the two means are within a point of each other."""
    st, s, r = (N.get(f'headline.real_movement.{k}') for k in ('stay', 'S', 'robust'))
    if None in (st, s, r):
        return None, 'not in numbers.json'
    return s < st and r < st and abs(s - r) < 0.01, f'staying put {100 * st:.1f}, static {100 * s:.1f}, robust {100 * r:.1f}'


def _only_robust_never(N):
    """Under real movement the robust plan never ends worse than staying put and the static plan does."""
    s, r = N.get('headline.real_movement.S_worse'), N.get('headline.real_movement.robust_worse')
    if s is None or r is None:
        return None, 'not in numbers.json'
    return r == 0 and s > 0, f'robust {r}, static {s:.4f}'


def _drift_toward_worst(N):
    """In the second before release, real receivers move towards the spot of the worst case more than the shuffled control: the
    interval of the mean projection (metres) lies above the control's value, and no shuffle reaches the real mean (acup.attacker_reply)."""
    p, ci, null, share = (N.get(f'attacker_reply.{k}') for k in ('proj_m', 'proj_m_ci', 'proj_m_null', 'proj_m_null_share_at_or_above'))
    if None in (p, ci, null, share):
        return None, 'not in numbers.json'
    return ci[0] > null and share == 0, f'{100 * p:.1f} cm [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}], shuffled control {100 * null:.1f} cm, shuffles at or above {share}'


def _simple_rules(N):
    """Against the worst case within 3.5 m each of the five simple set-ups (keeping to the run, tight marking, two lane-blocking rules,
    dropping 1.5 m towards goal) leaves a shot more likely than standing still on 40% to 66% of passes, as rounded in the README."""
    ks = [f'naive.3.5.{k}_worse' for k in ('carry_on', 'mark', 'lane_block', 'lane_block2', 'drop1.5')]
    v = [N.get(k) for k in ks]
    if None in v:
        return None, 'not in numbers.json'
    return 0.395 <= min(v) and max(v) < 0.665, ', '.join(f'{100 * x:.1f}%' for x in v)


def _h7_null(N):
    """The pre-registered check at the release (H7) did not pass, so the checks at the moment of the pass found no link to real shots."""
    p = N.get('real_test.h7.passed')
    if p is None:
        return None, 'not in numbers.json'
    return p is False, f"P1 {N.get('real_test.h7.P1')}, P2 {N.get('real_test.h7.P2')}, M2 coefficient {N.get('real_test.h7.shot.M2_b_RA'):+.3f}"


def _h8_holds(N):
    """The pre-registered check at every second of a possession (H8) passed both criteria: M2's coefficient of the distance from the
    reply-aware advice above 0 with its whole interval, and M1's above the 95th percentile of the fake advices."""
    p, ci, m1, f95 = (N.get(f'real_test.h8.{k}') for k in ('passed', 'shot.M2_b_RA_ci', 'shot.M1_b_RA', 'shot.fake_b_p95'))
    if None in (p, ci, m1, f95):
        return None, 'not in numbers.json'
    return p is True and ci[0] > 0 and m1 > f95, f'M2 interval [{ci[0]:.3f}, {ci[1]:.3f}], M1 {m1:.3f} against {f95:.3f}'


def _h9_same_way(N):
    """The joint plan's version (H9) passes both criteria at full resolution, and its coarser first run points the same way, M2's
    coefficient of the distance above 0, but does not beat the fake advices (P2 not met)."""
    b, p2, ps, pf = (N.get(k) for k in ('real_test.h9.shot.M2_b_RA', 'real_test.h9.P2', 'real_test.h9.passed', 'real_test.h9full.passed'))
    if None in (b, p2, ps, pf):
        return None, 'not in numbers.json'
    return b > 0 and p2 is False and ps is False and pf is True, f"coarse M2 {b:+.3f}, p {N.get('real_test.h9.shot.p_perm'):.3f}; full p {N.get('real_test.h9full.shot.p_perm'):.3f}"


def _learned_judge(N):
    """The judge learned from real outcomes (H10) passed both gates: out of match it ranks shots better than the ball alone, the whole
    interval of the difference above 0, and after the stored reply it rates the plan against the worst case within 3.5 m safer than the
    static plan on both criteria."""
    g1, g2, ci, d1, d2 = (N.get(f'learned_judge.{k}') for k in ('gate1.passed', 'gate2.passed', 'gate1.attacking_third.diff_ci',
                                                                 'h11.by_rule.own.D1.passed', 'h11.by_rule.own.D2.passed'))
    if None in (g1, g2, ci, d1, d2):
        return None, 'not in numbers.json'
    return (g1 is True and g2 is True and ci[0] > 0 and d1 is True and d2 is True and N.get('learned_judge.h11.verdict_rule') == 'own',
            f"AUC difference [{ci[0]:.3f}, {ci[1]:.3f}], B minus S after its own reply {N.get('learned_judge.h11.by_rule.own.D1.mean_B_minus_S'):+.4f}")


def _lane_not_shots(N):
    """The open lane to the main threat is not followed by more shots by the rule fixed beforehand: the three thresholds do not all
    point the same way, or an interval holds 0."""
    ks = [f'real_lane.trim.by_threshold.{t}' for t in ('1', '2', '3')]
    if any(N.get(k + '.diff') is None for k in ks):
        return None, 'not in numbers.json'
    same = len({N[k + '.diff'] > 0 for k in ks}) == 1
    excl0 = all(N[k + '.diff_ci'][0] > 0 or N[k + '.diff_ci'][1] < 0 for k in ks)
    dd = ', '.join(f"{100 * N[k + '.diff']:+.1f}" for k in ks)
    return (not (same and excl0)) and N.get('real_lane.trim.borne_out') is False, f'differences {dd} points at 1, 2 and 3 m, same direction {same}, every interval excludes 0 {excl0}'


def _lane_matters(N):
    """Real passes show the lane matters for completion. With a defender on the line a pass is completed less often than with the line open, in every
    tenth of the success predicted without the lane term, the interval above 0 at 0.5, 1 and 1.5 m and with harmonic weights (acup.lane_rule)."""
    ks = [f'lane_rule.data.{r}' for r in ('main', 'threshold_0_5', 'threshold_1_5', 'harmonic')]
    if any(N.get(k + '.ci95_pp') is None for k in ks):
        return None, 'not in numbers.json'
    ok = all(N[k + '.ci95_pp'][0] > 0 and N[k + '.tenths_on_lower'] == N[k + '.tenths_with_both'] == 10 for k in ks)
    return ok, 'open minus on the line ' + ', '.join(f"{N[k + '.diff_pp']:+.1f} [{N[k + '.ci95_pp'][0]:+.1f}, {N[k + '.ci95_pp'][1]:+.1f}]" for k in ks) + ' points at 1, 0.5 and 1.5 m and harmonic, on the line lower in ' + ', '.join(str(N[k + '.tenths_on_lower']) for k in ks) + ' of 10 tenths'


def _nolane_among(N):
    """One of the 11 other danger models the plans are made again under has no pass-line term (success_nolane)."""
    if N.get('danger_robust_headline.n_variants') is None:
        return None, 'not in numbers.json'
    has = any(k.startswith('danger_robust.success_nolane.') for k in N) and 'success_nolane' in (N.get('fixed_spots_headline.no_lane_variants') or [])
    return N['danger_robust_headline.n_variants'] == 11 and has, f"{N['danger_robust_headline.n_variants']} variants, success_nolane among them {has}"


def _spots_not_carry(N):
    """Planned spots do not carry over between models. The main model's spots judged without the pass-line term backfire under real
    movement on more passes than any plan made again under one of the 11 models."""
    a, b = N.get('fixed_spots_headline.test_worse_no_lane_min'), N.get('danger_robust_headline.test.robust_worse_max')
    if a is None or b is None:
        return None, 'not in numbers.json'
    return a > b, f"the main model's spots judged without the pass-line term backfire on {100 * a:.1f}% to {100 * N['fixed_spots_headline.test_worse_no_lane_max']:.1f}%, the robust plan made again under any model at most {100 * b:.1f}%"


CLAIMS = [   # what the README, the technical report and KNOWN_ISSUES.md say in words, checked against numbers.json (their inputs are not in the table)
    ('README, both kinds of advice beat standing still on average, and the averages are close', _both_beat_still),
    ('README, reply-aware advice backfired on no pass against unseen realistic reactions, standard advice on some', _only_robust_never),
    ('README, reply-aware advice keeps defenders nearer the ball and the main threat\'s lane', _on_average_nearer),
    ('README, across passes the model predicts real shots no better than ball position', _no_better_than_ball),
    ('README, no simple rule is safe, each of five makes 40% to 66% of passes worse after the worst case within 3.5 m', _simple_rules),
    ('README, earlier checks at the moment of the pass found no link to real shots (the pre-registered H7 did not pass)', _h7_null),
    ('README, defenders further from the reply-aware advice conceded more shots (the pre-registered H8 passed both criteria)', _h8_holds),
    ('README, planning all six together passed at full precision and a coarser first run did not (the pre-registered H9)', _h9_same_way),
    ('README, an independent judge beats ball position and rates reply-aware advice safer after the reply (the pre-registered H10 and H11)', _learned_judge),
    ('KNOWN_ISSUES, real receivers lean towards the spot the worst case picks, more than a shuffled control does', _drift_toward_worst),
    ('report, in every role the robust plan moves defenders more towards the ball and nearer the main threat\'s lane', _every_role),
    ('a lane that real passes show matters for completion', _lane_matters),
    ('nor does an open lane to the main threat (the rule fixed beforehand is not met)', _lane_not_shots),
    ('replanned with 11 other shot-chance models, one without the pass-line term', _nolane_among),
    ('planned spots do not carry over between models', _spots_not_carry),
]


def check_numbers(E, main=False):
    t0 = time.time()
    rows_t, meta = load_table(E)
    t1 = time.time()
    num = recompute_numbers(rows_t, meta)
    t2 = time.time()
    N = json.loads((Path(E) / 'numbers.json').read_text())

    def same(a, b):
        if isinstance(a, list):
            return all(same(x, y) for x, y in zip(a, b)) and len(a) == len(b)
        return a == b

    def close(a, b):
        if isinstance(a, list):
            return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        return abs(a - b) <= 1e-12

    def status(a, b):   # with --main a number the main run does not make is listed, not counted
        if b is None and main:
            return NEEDS_FULL
        return 'NOT IN TABLE' if a is None else 'MISSING' if b is None else 'MATCH' if same(a, b) else 'MATCH (within 1e-12)' if close(a, b) else 'MISMATCH'

    bad = 0
    every = {m for m, _ in json.loads(ORDER_FILE.read_text())['passes']}
    part = {q['match'] for q in rows_t} < every   # a run over some of the matches: the claims and the words, about all of them, are printed, not counted
    if main:
        print('--main: only what MAIN_ONLY=1 bash scripts/reproduce.sh makes is checked; the rest is listed as ' + NEEDS_FULL)
    fmt = lambda v: '[' + ', '.join(f'{x:.6g}' for x in v) + ']' if isinstance(v, list) else f'{v:.6g}'   # noqa: E731
    print(f'table {Path(E) / TABLE}: {len(rows_t)} passes, {len(meta["columns"])} columns, read in {t1 - t0:.1f} s, numbers recomputed in {t2 - t1:.1f} s', flush=True)
    print('\nthe numbers the README quotes')
    for label, key in QUOTED:
        a, b = num.get(key), N.get(key)
        st = status(a, b)
        bad += st.startswith('MIS')
        print(f'  {st:20s} {label:72s} {key} = {fmt(a) if a is not None else "-"}')
    ck = card_keys()
    if ck is None:
        print(f'\nthe README figures: {CARDS} is not there, not checked')
    else:   # tools/figure/readme_cards/render.py writes these numbers into the figures from numbers.json
        print(f'\nthe numbers in the README figures ({CARDS.relative_to(ROOT)}, {len(ck)} keys)')
        for key in ck:
            a, b = num.get(key), N.get(key)
            st = status(a, b)
            bad += st.startswith('MIS')
            print(f'  {st:20s} {key} = {fmt(a) if a is not None else "-"}')
    for title, path, entries in (('README.md', README_FILE, README_TEXT), ('the technical report', REPORT_FILE, REPORT_TEXT)):
        ts = text_status(path, entries, N)
        if ts is None:
            print(f'\nthe numbers as written in {title}: {path} is not there, not checked')
            continue
        print(f'\nthe numbers as written in {title} ({path.relative_to(ROOT)}, {len(ts)} numbers; the key against the table, then the words against numbers.json)')
        for passage, key, shown, how_reads in ts:
            a, b = num.get(key), N.get(key)
            st = status(a, b)
            bad += st.startswith('MIS') + (how_reads != 'READS AS WRITTEN' and not part and not (main and how_reads == 'NOT IN numbers.json'))
            print(f'  {st:20s} {how_reads:18s} {shown:22s} {key}')
    print('\nthe numbers KNOWN_ISSUES.md gives for the order of the receivers (every pass)')
    for label, key in KNOWN:
        a, b = num.get(key), N.get(key)
        st = status(a, b)
        bad += st.startswith('MIS')
        print(f'  {st:20s} {label:72s} {key} = {fmt(a) if a is not None else "-"}')
    print('\nother numbers, not in the README')
    for key in EXTRA:
        a, b = num.get(key), N.get(key)
        st = status(a, b)
        bad += st.startswith('MIS')
        print(f'  {st:20s} {key} = {fmt(a) if a is not None else "-"}')
    extra = [k.format(r=r) for k in FIGURES for r in RK] + [k for k in num if k.startswith('per_match.')]
    res = [(NEEDS_FULL if main and N.get(k) is None else 'MATCH' if same(num[k], N.get(k)) else 'MATCH (within 1e-12)' if N.get(k) is not None and close(num[k], N[k]) else 'MISMATCH') for k in extra]
    bad += sum(r == 'MISMATCH' for r in res)
    print(f'\nfigure 2 with its intervals (docs/figures/fig2_intervals.png): panel b (where each plan backfires, the worst cases at all six radii, 12 numbers) and panel a (per_match.*, every match): '
          f'{res.count("MATCH")} equal to the last bit, {res.count("MATCH (within 1e-12)")} within 1e-12, {res.count("MISMATCH")} mismatched, of {len(res)}'
          + (f', {res.count(NEEDS_FULL)} for the full run' if res.count(NEEDS_FULL) else ''))
    vk = [k for k in num if k.startswith('fixed_spots.') and not (main and N.get(k) is None)]
    if vk:   # behind the line on the variants: each variant's 3.5 m gain and backfire shares under real movement
        rv = [('MATCH' if same(num[k], N.get(k)) else 'MATCH (within 1e-12)' if N.get(k) is not None and close(num[k], N[k]) else 'MISMATCH') for k in vk]
        bad += sum(r == 'MISMATCH' for r in rv)
        print(f'\nthe danger model variants behind that line (fixed_spots.<variant>.*, {len(vk) // 4} variants with base): {rv.count("MATCH")} equal to the last bit, '
              f'{rv.count("MATCH (within 1e-12)")} within 1e-12, {rv.count("MISMATCH")} mismatched, of {len(rv)}')
    dk = [k for k in num if k.startswith('databallpy.')]
    if dk:   # DataBallPy's spots held to the same tests (acup.databallpy_run, not yet quoted in the README)
        rd = ['NOT IN numbers.json' if N.get(k) is None else 'MATCH' if same(num[k], N[k]) else 'MATCH (within 1e-12)' if close(num[k], N[k]) else 'MISMATCH' for k in dk]
        bad += sum(r == 'MISMATCH' for r in rd)
        print(f'\nDataBallPy\'s spots under the same tests (databallpy.*): {rd.count("MATCH")} equal to the last bit, {rd.count("MATCH (within 1e-12)")} within 1e-12, '
              f'{rd.count("MISMATCH")} mismatched, {rd.count("NOT IN numbers.json")} not in numbers.json, of {len(rd)}')
        for k, r in zip(dk, rd):
            if r in ('MISMATCH', 'NOT IN numbers.json'):
                print(f'  {r:20s} {k} = {fmt(num[k]) if num[k] is not None else "-"} (numbers.json {N.get(k)})')
    more = [k for k in num if k.startswith(('danger_robust.', 'danger_robust_headline.', 'mech.lane_rule.', 'out_of_sample.', 'reply_orders_all', 'robust.movers_detected.blend.', 'moved_v0_search.'))
            and k not in {q[1] for q in QUOTED + KNOWN}]
    if more:   # the rest of what those lines draw on: every variant searched again, the lane rule at every widening and under the three tests, the two out-of-sample tests
        rm_ = ['NOT IN numbers.json' if N.get(k) is None else 'MATCH' if same(num[k], N[k]) else 'MATCH (within 1e-12)' if close(num[k], N[k]) else 'MISMATCH' for k in more]
        bad += sum(r == 'MISMATCH' for r in rm_)
        print(f'\nbehind those lines (danger_robust.*, mech.lane_rule.*, out_of_sample.*, reply_orders_all*, robust.movers_detected.blend.*, moved_v0_search.*): {rm_.count("MATCH")} equal to the last bit, {rm_.count("MATCH (within 1e-12)")} within 1e-12, '
              f'{rm_.count("MISMATCH")} mismatched, {rm_.count("NOT IN numbers.json")} not in numbers.json, of {len(rm_)}')
        for k, r in zip(more, rm_):
            if r in ('MISMATCH', 'NOT IN numbers.json'):
                print(f'  {r:20s} {k} = {fmt(num[k]) if num[k] is not None else "-"} (numbers.json {N.get(k)})')
    print('\nwhat the README, the technical report and KNOWN_ISSUES.md say in words, checked on numbers.json (the table holds no places)')
    for label, fn in CLAIMS:
        ok, why = fn(N)
        st = 'NOT IN numbers.json' if ok is None else 'HOLDS' if ok else 'DOES NOT HOLD'
        if part:
            print(f'  {st:20s} {label} ({why}); a run over some of the matches, not counted')
        else:
            bad += ok is False
            print(f'  {st:20s} {label} ({why})')
    print('\nquoted numbers the table cannot give')
    for label, key, why in NOT_IN_TABLE:
        print(f'  {label}: {why}; numbers.json {key} = {N.get(key)}')
    print(f'\n{"all match" if not bad else f"{bad} MISMATCH"}, {time.time() - t0:.1f} s in all', flush=True)
    return bad


def recompute(E, match, k, seed, data, out):
    """K passes of one match recomputed from the raw data with the pipeline's per-pass functions, against the table."""
    from . import blend_plan, expected_plan
    from .api import _rows_from_records
    from .converged import movers, solve_pass, ua_pass
    from .danger import load_model
    from .data import final_third, load_passes
    from .engine import Config
    from .multistart import judge_all
    from .real_moves import draw_order, pools
    t0 = time.time()
    if os.environ.get('ACUP_SEED_OFFSET', '0') != '0':
        raise SystemExit('unset ACUP_SEED_OFFSET: the table holds the published draws')
    rows_t, _ = load_table(E)
    T = {(q['match'], q['event_id']): q for q in rows_t}
    data, out = Path(data), Path(out); out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ACUP_DATA=str(data), PYTHONPATH=str(ROOT / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
    subprocess.run([sys.executable, str(ROOT / 'scripts' / 'download_data.py'), '--matches', str(match), '--skip-pose', '--dest', str(data)], check=True, env=env)
    t1 = time.time()
    subprocess.run([sys.executable, '-u', '-m', 'acup.data', str(out / 'passes.jsonl'), '--matches', str(match)], check=True, env=env)
    t2 = time.time()
    print(f'== download {t1 - t0:.0f} s, extraction {t2 - t1:.0f} s', flush=True)
    M, cfg = load_model(), Config()
    expected_plan._init(); blend_plan._init()
    recs = [r for r in final_third(load_passes(out / 'passes.jsonl')) if int(r['match']) == match]
    order = draw_order()
    eng = sorted(_rows_from_records(recs, M, cfg), key=lambda e: order.get((int(e['match']), str(e['event_id'])), len(order)))
    P = pools(eng)
    cand = sorted((r for r in recs if (int(r['match']), str(r['event_id'])) in T and (int(r['match']), str(r['event_id'])) in P), key=lambda r: order[(int(r['match']), str(r['event_id']))])
    pick = [cand[i] for i in sorted(np.random.default_rng(seed).choice(len(cand), size=min(k, len(cand)), replace=False))]
    print(f'== {len(recs)} final-third passes of match {match}, {len(cand)} in the table; recomputing {", ".join(r["event_id"] for r in pick)} (seed {seed})', flush=True)
    n_eq = n_all = 0; worst = 0.0
    for r in pick:
        ts = time.time()
        key = (int(r['match']), str(r['event_id'])); q = T[key]; i = order[key]
        row = solve_pass(r, M, cfg)
        ua = ua_pass(r, M, row)
        e = dict(row, defs=[dict(d, Ua=ua['Ua'][d['id']]) for d in row['defs']])
        sc, args, dfn, rec, dcx, dcy, rcx, rcy = movers(r, M, cfg)
        att, de = sc.att, sc.def_
        act = de[dfn, :2].copy()
        tmp = np.empty((len(rec), 2)); st = np.zeros(2, dtype=np.int64)
        got = {}
        for name, spots in (('stay', act), ('S', np.array([d['S'] for d in e['defs']])), ('R', np.array([d['R'] for d in e['defs']])), ('Ua', np.array([d['Ua'] for d in e['defs']]))):
            de[dfn, :2] = spots
            got[name] = judge_all(att, de, args, rec, rcx, rcy, cfg, tmp, st)
            de[dfn, :2] = act
        pe = expected_plan.one((r, e, P[key], i))
        pb = blend_plan.one((r, e, P[key], i, LAM, pe['spots']['E']))
        got['E'], got['S_c'], got['B'] = pe['E_by_radius'], pe['S_c_by_radius'], pb['by_radius']
        tests = dict(pe['test'], B=pb['test'])
        eq = tot = 0; dmax = 0.0
        for p in PLANS:
            for rr, x in zip(RK, got[p]):
                y = q[f'{p}_r{rr}']; tot += 1; eq += float(x) == y; dmax = max(dmax, abs(float(x) - y))
        for p in TESTS:
            y = q[f'test_{p}']; tot += 1; eq += float(tests[p]) == y; dmax = max(dmax, abs(float(tests[p]) - y))
        n_eq += eq; n_all += tot; worst = max(worst, dmax)
        print(f'  {key[0]} {key[1]}: {len(dfn)} defenders, {len(rec)} receivers, {eq} of {tot} values equal to the last bit, largest difference {dmax:.1e}, '
              f'{time.time() - ts:.0f} s', flush=True)
    ok = n_eq == n_all
    print(f'== {"MATCH" if ok else "MISMATCH"}, {n_eq} of {n_all} values equal to the last bit (largest difference {worst:.1e}); {time.time() - t0:.0f} s in all', flush=True)
    return 0 if ok else 1


NEEDS_FULL = 'NEEDS THE FULL RUN'


def main(argv=None):
    ap = argparse.ArgumentParser(description='check the README numbers from the per-pass table, and K passes from the raw data')
    ap.add_argument('what', nargs='?', default='all', choices=('all', 'numbers', 'recompute', 'table'))
    ap.add_argument('--results', default=str(ROOT / 'results'))
    ap.add_argument('--main', action='store_true', help='numbers: check only what MAIN_ONLY=1 bash scripts/reproduce.sh makes, list the rest as needing the full run')
    ap.add_argument('--match', type=int, default=2010085)
    ap.add_argument('--k', type=int, default=2)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default=os.environ.get('ACUP_DATA', str(ROOT / 'data')))
    ap.add_argument('--out', default=str(ROOT / 'results' / 'verify'))
    a = ap.parse_args(argv)
    E = Path(a.results) / 'evidence'
    if a.what == 'table':
        build_table(a.results)
        return
    bad = 0
    if a.what in ('all', 'numbers'):
        bad += check_numbers(E, a.main)
    if a.what in ('all', 'recompute'):
        bad += recompute(E, a.match, a.k, a.seed, a.data, a.out)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
