/*
engine.js, JavaScript version of the attack and defence engine, identical to the Python package acup rule by rule, with bit-identical results
============================
One module holds the algorithms of the five acup files pitch_control, danger, reach, reply and engine. The order of operations is unchanged.
  atTarget        Spearman pitch control model, the probability that the attack controls the ball first when it is passed to a point
  options, danger success probability, threat and pick probability of each candidate receiver, and the expected danger D
  laneDist        lane distance of a pass for the success probability's lane term matches danger.lane_dist
  laneDistMid     the same with 2 m left out at the ball end too, used when the parameters carry lane_mid_coef, matches danger.lane_dist_mid
  bestResponse    best response of the attack
  replyRefined    the grid reply followed by local ascent around the landing points, matches acup.grid_converge.reply
  judgeReply      the judge of acup.converged, the larger of replyRefined (grid rad / 7, lattice rad / 14 within rad / 3.5) and the reply on a
                  grid of step rad / 28; bit-identical to Python in pure mode (tests/parity/judge_parity.py)
  descend         joint optimum of the defence, static or robust (the defence sets up first, then the attack sees it and moves)
  solvePass       the full solution of one pass, matches acup.engine.solve_pass
  solveSingle     moves only one defender, matches acup.engine.solve_single
  explain         pick probability, reception probability, threat and contribution of each receiver, matches acup.explain
The math option decides which implementation of exp, log and hypot is used. pure (default, used by the page) is fpmath.js and gives the same result in every browser; it matches ACUP_FPMATH=pure in Python.
native is Math.exp and the like, and on node it is bit-identical to the default Python mode (tests/parity/js_reference.js uses it to check against the reference results).
Scene coordinates are the fixed pitch frame, not rotated, same as acup.scene. Speeds and the like are the numbers in the record.

Input  model = { cal, threat, choice }, the three parameter files in src/acup/params. A scene record is one line of passes.jsonl
Output  ENGINE.create(model, { math }) returns the functions above

Usage
  Browser  load fpmath.js first, then engine = ENGINE.create(model)
  node    const ENGINE = require('./web/js/engine.js')
*/
function engineFactory(FPMATH) {
  const MAXP = 32, EPS = 1e-12;

  const DEFAULT_CONFIG = { T: 1.0, rad: 3.5, def_step: 2.0, att_step: 2.0, n_def: 6, n_att: 4, rounds: 2, att_rounds: 2,
    max_def_dist: 30.0, prev_lag: 10, movers_detected: false, robust_best_of: false };

  function reachConfig(T, a) {     // same as acup.robust._reach, 9 candidate points per player; with T = 1 and a = 7 it returns to the default
    const rad = 0.5 * a * T * T;
    return { T, rad, def_step: rad / 1.75, att_step: rad / 1.75, prev_lag: Math.round(T * 10) };
  }

  function discGrid(step, rad) {       // same as acup.reach.disc_grid, ordered by dx first and then dy, from small to large
    const n = Math.floor(rad / step + 1e-9), gx = [], gy = [];
    for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) {
      const a = i * step, b = j * step;
      if (a * a + b * b <= rad * rad + 1e-9) { gx.push(a); gy.push(b); }
    }
    return [Float64Array.from(gx), Float64Array.from(gy)];
  }

  function lattice(step, half) {       // same as acup.grid_converge.lattice, a square lattice without the origin, i outer and j inner
    const n = Math.round(half / step), gx = [], gy = [];
    for (let i = -n; i <= n; i++) for (let j = -n; j <= n; j++) if (i || j) { gx.push(i * step); gy.push(j * step); }
    return [Float64Array.from(gx), Float64Array.from(gy)];
  }

  function create(model, opt) {
    const native = opt && opt.math === 'native';
    const exp = native ? Math.exp : FPMATH.exp, log = native ? Math.log : FPMATH.log, hypot = native ? Math.hypot : FPMATH.hypot;
    const { cal, threat: TS, choice } = model;

    // matches pitch_control.make_params, the defaults are Shaw's default_model_params
    const tti_sigma = cal.tti_sigma, lambda_att = cal.lambda_att, BALL_SPEED = cal.average_ball_speed;
    const REACTION = 0.7, VMAX = 5.0, INT_DT = 0.04, MAX_INT = 10.0, TOL = 0.01;
    const LAM_ATT = lambda_att, LAM_DEF = lambda_att * 1.0, LAM_GK = LAM_DEF * 3.0;
    const LOG10 = log(10.0);
    const TTC_ATT = 3 * LOG10 * (Math.sqrt(3) * tti_sigma / Math.PI + 1 / LAM_ATT);
    const TTC_DEF = 3 * LOG10 * (Math.sqrt(3) * tti_sigma / Math.PI + 1 / LAM_DEF);
    const K_SIG = Math.PI / Math.sqrt(3.0) / tti_sigma;
    const NSTEP = Math.ceil((MAX_INT + INT_DT) / INT_DT);
    const KA = cal.dist_coef[0], KD1 = cal.dist_coef[1], KD2 = cal.dist_coef[2], KC = cal.dist_intercept;
    const KL = cal.lane_coef || 0, LANE_TRIM = 2.0, LANE_CAP = 4.0;   // lane term of the success probability, 0 for parameter files without it
    const KLM = cal.lane_mid_coef || 0;   // lane term with 2 m left out at each end (danger.lane_dist_mid), 0 for parameter files without it
    const B0 = choice.coef[0], B1 = choice.coef[1], B2 = choice.coef[2], B3 = choice.coef[3];
    const XE = Float64Array.from(TS.x_edges), YE = Float64Array.from(TS.y_edges_abs), TV = TS.V;

    // work arrays, to avoid repeated allocation
    const tA = new Float64Array(MAXP), tD = new Float64Array(MAXP), sA_ = new Float64Array(MAXP), sD_ = new Float64Array(MAXP);
    const lA = new Float64Array(MAXP), lD = new Float64Array(MAXP), pA = new Float64Array(MAXP), pD = new Float64Array(MAXP);
    const off = new Uint8Array(MAXP), on = new Uint8Array(MAXP), xsBuf = new Float64Array(MAXP);
    const oIdx = new Int32Array(MAXP), oLp = new Float64Array(MAXP), oP = new Float64Array(MAXP), oV = new Float64Array(MAXP),
      oD = new Float64Array(MAXP), oFwd = new Float64Array(MAXP), oU = new Float64Array(MAXP);

    function threatAt(x, y) {          // x and y are already flipped so the attack goes left to right
      const ay = Math.min(Math.abs(y), 33.99), xx = Math.min(Math.max(x, -52.49), 52.49);
      let i = 0;
      while (i < XE.length - 2 && xx >= XE[i + 1]) i++;
      let j = 0;
      while (j < YE.length - 2 && ay >= YE[j + 1]) j++;
      return TV[i][j];
    }

    function offsideMask(sc, out) {
      const nd = sc.nd, dx = sc.dx, gk = sc.dgk;
      let g = -1;
      for (let j = 0; j < nd; j++) if (gk[j]) { g = j; break; }
      if (g < 0) { for (let k = 0; k < sc.na; k++) out[k] = 0; return; }
      const gx = dx[g], half = gx > 0 ? 1 : (gx < 0 ? -1 : gx);
      for (let j = 0; j < nd; j++) xsBuf[j] = half * dx[j];
      const xs = xsBuf.subarray(0, nd).sort();
      const line = Math.max(xs[nd >= 2 ? nd - 2 : nd - 1], half * sc.bx, 0.0) + 0.2;
      for (let k = 0; k < sc.na; k++) out[k] = sc.ax[k] * half > line ? 1 : 0;
    }

    function atTarget(tx, ty, sc, attOn) {
      const ax = sc.ax, ay = sc.ay, avx = sc.avx, avy = sc.avy, dx = sc.dx, dy = sc.dy, dvx = sc.dvx, dvy = sc.dvy, dgk = sc.dgk;
      const rt = REACTION, vmax = VMAX;
      const btt = hypot(tx - sc.bx, ty - sc.by) / BALL_SPEED;
      let tauA = Infinity, tauD = Infinity, na = 0, nd = 0;
      for (let j = 0, n = sc.na; j < n; j++) {
        if (!attOn[j]) continue;
        const rx = ax[j] + avx[j] * rt, ry = ay[j] + avy[j] * rt;
        const t = rt + hypot(tx - rx, ty - ry) / vmax;
        tA[na++] = t;
        if (t < tauA) tauA = t;
      }
      for (let j = 0, n = sc.nd; j < n; j++) {
        const rx = dx[j] + dvx[j] * rt, ry = dy[j] + dvy[j] * rt;
        const t = rt + hypot(tx - rx, ty - ry) / vmax;
        tD[nd++] = t;
        if (t < tauD) tauD = t;
      }
      if (tauA - Math.max(btt, tauD) >= TTC_DEF) return 0.0;
      if (tauD - Math.max(btt, tauA) >= TTC_ATT) return 1.0;
      let ka = 0, kd = 0;
      for (let j = 0; j < na; j++) if (tA[j] - tauA < TTC_ATT) { sA_[ka] = tA[j]; lA[ka] = LAM_ATT; pA[ka] = 0.0; ka++; }
      for (let j = 0; j < nd; j++) if (tD[j] - tauD < TTC_DEF) { sD_[kd] = tD[j]; lD[kd] = dgk[j] ? LAM_GK : LAM_DEF; pD[kd] = 0.0; kd++; }
      const K = K_SIG, dt = INT_DT;
      let prevA = 0.0, prevD = 0.0, ptot = 0.0, i = 1;
      while (1 - ptot > TOL && i < NSTEP) {
        const T = btt - dt + i * dt;
        const rem = 1 - prevA - prevD;
        let sA = 0.0, sD = 0.0;
        for (let k = 0; k < ka; k++) {
          const f = 1 / (1 + exp(-K * (T - sA_[k])));
          pA[k] += rem * f * lA[k] * dt;
          sA += pA[k];
        }
        for (let k = 0; k < kd; k++) {
          const f = 1 / (1 + exp(-K * (T - sD_[k])));
          pD[k] += rem * f * lD[k] * dt;
          sD += pD[k];
        }
        prevA = sA; prevD = sD; ptot = sA + sD;
        i++;
      }
      return prevA;
    }

    // smallest distance from a defender (goalkeeper included) to the pass line from the ball to (tx, ty) without its last LANE_TRIM metres,
    // capped at LANE_CAP; same operations, in the same order, as danger.lane_dist
    function laneDist(sc, tx, ty) {
      const bx = sc.bx, by = sc.by, L = hypot(tx - bx, ty - by), Lt = L - LANE_TRIM;
      if (!(Lt > 0)) return LANE_CAP;
      const ux = (tx - bx) / L, uy = (ty - by) / L;
      let best = LANE_CAP;
      for (let j = 0; j < sc.nd; j++) {
        const px = sc.dx[j], py = sc.dy[j], s = (px - bx) * ux + (py - by) * uy, c = Math.min(Math.max(s, 0.0), Lt);
        const d = hypot(px - (bx + ux * c), py - (by + uy * c));
        if (d < best) best = d;
      }
      return best;
    }

    // like laneDist, with the first LANE_TRIM metres from the ball left out too (a pass under 2 * LANE_TRIM gets the cap); same operations, in the same order, as danger.lane_dist_mid
    function laneDistMid(sc, tx, ty) {
      const bx = sc.bx, by = sc.by, L = hypot(tx - bx, ty - by), Lt = L - LANE_TRIM;
      if (!(Lt > LANE_TRIM)) return LANE_CAP;
      const ux = (tx - bx) / L, uy = (ty - by) / L;
      let best = LANE_CAP;
      for (let j = 0; j < sc.nd; j++) {
        const px = sc.dx[j], py = sc.dy[j], s = (px - bx) * ux + (py - by) * uy, c = Math.min(Math.max(s, LANE_TRIM), Lt);
        const d = hypot(px - (bx + ux * c), py - (by + uy * c));
        if (d < best) best = d;
      }
      return best;
    }

    function logit(p) {
      p = Math.min(Math.max(p, 1e-3), 1 - 1e-3);
      return log(p / (1 - p));
    }

    // list the candidate receivers, write them into the o arrays, return the count. Matches danger.options
    function options(sc) {
      const na = sc.na, ax = sc.ax, ay = sc.ay, bx = sc.bx, by = sc.by, sgn = sc.sgn, passer = sc.passer;
      offsideMask(sc, off);
      for (let k = 0; k < na; k++) on[k] = off[k] ? 0 : 1;
      let n = 0;
      for (let k = 0; k < na; k++) {
        if (k === passer || off[k]) continue;
        const x = ax[k], y = ay[k];
        const d = hypot(x - bx, y - by);
        const pc = atTarget(x, y, sc, on);
        const lp = KA * logit(pc) + KD1 * d + KD2 * d * d + KC;
        const lpL = KL !== 0 ? lp + KL * laneDist(sc, x, y) : lp;   // the lane term, as in danger.options
        oIdx[n] = k; oLp[n] = lp;
        oP[n] = 1 / (1 + exp(-lp));
        if (KL !== 0) { oLp[n] = lpL; oP[n] = 1 / (1 + exp(-lpL)); }
        if (KLM !== 0) { const lpM = (KL !== 0 ? lpL : lp) + KLM * laneDistMid(sc, x, y); oLp[n] = lpM; oP[n] = 1 / (1 + exp(-lpM)); }   // as in danger.options
        oV[n] = threatAt(sgn * x, sgn * y);
        oD[n] = d;
        oFwd[n] = sgn * (x - bx);
        n++;
      }
      return n;
    }

    function danger(sc) {
      const n = options(sc);
      if (n === 0) return 0.0;
      let m = -Infinity;
      for (let k = 0; k < n; k++) {
        const u = B0 * oLp[k] + B1 * oV[k] + B2 * oD[k] + B3 * oFwd[k];
        oU[k] = u;
        if (u > m) m = u;
      }
      let z = 0.0, s = 0.0;
      for (let k = 0; k < n; k++) {
        const e = exp(oU[k] - m);
        z += e;
        s += e * oP[k] * oV[k];
      }
      return s / z;
    }

    // indices in att of the kTop receivers with the highest pick probability, ordered by utility from high to low, keeping the original order when utilities are equal
    function topReceivers(sc, kTop) {
      const n = options(sc), order = [];
      for (let k = 0; k < n; k++) { oU[k] = B0 * oLp[k] + B1 * oV[k] + B2 * oD[k] + B3 * oFwd[k]; order.push(k); }
      order.sort((a, b) => (-oU[a]) - (-oU[b]));          // Array.prototype.sort is a stable sort
      return Int32Array.from(order.slice(0, kTop).map(k => oIdx[k]));
    }

    // D after the best response of the attack. pos receives the positions after the response [x0, y0, x1, y1, ...], att is restored as it was
    function bestResponse(sc, rec, rcx, rcy, gdx, gdy, rounds, pos) {
      const ax = sc.ax, ay = sc.ay, nr = rec.length, ng = gdx.length;
      const savedX = new Float64Array(nr), savedY = new Float64Array(nr);
      for (let q = 0; q < nr; q++) { savedX[q] = ax[rec[q]]; savedY[q] = ay[rec[q]]; }
      let v = danger(sc);
      for (let r = 0; r < rounds; r++) {
        for (let q = 0; q < nr; q++) {
          const k = rec[q];
          let px = ax[k], py = ay[k];
          for (let g = 0; g < ng; g++) {
            ax[k] = rcx[q] + gdx[g];
            ay[k] = rcy[q] + gdy[g];
            const val = danger(sc);
            if (val > v + EPS) { v = val; px = ax[k]; py = ay[k]; }
          }
          ax[k] = px; ay[k] = py;
        }
      }
      for (let q = 0; q < nr; q++) {
        pos[2 * q] = ax[rec[q]]; pos[2 * q + 1] = ay[rec[q]];
        ax[rec[q]] = savedX[q]; ay[rec[q]] = savedY[q];
      }
      return v;
    }

    // joint optimum of the defence. When robust is false the target is D, when true the target is D after the best response of the attack. def is not restored and stays on the optimal positions, the caller restores it
    function descend(sc, dfn, dcx, dcy, dgx, dgy, rounds, robust, rec, rcx, rcy, agx, agy, arounds, pos) {
      const dx = sc.dx, dy = sc.dy, nd = dfn.length, ng = dgx.length;
      const tmp = new Float64Array(2 * rec.length);
      let v = robust ? bestResponse(sc, rec, rcx, rcy, agx, agy, arounds, tmp) : danger(sc);
      for (let r = 0; r < rounds; r++) {
        for (let q = 0; q < nd; q++) {
          const k = dfn[q];
          let px = dx[k], py = dy[k];
          for (let g = 0; g < ng; g++) {
            dx[k] = dcx[q] + dgx[g];
            dy[k] = dcy[q] + dgy[g];
            const val = robust ? bestResponse(sc, rec, rcx, rcy, agx, agy, arounds, tmp) : danger(sc);
            if (val < v - EPS) { v = val; px = dx[k]; py = dy[k]; }
          }
          dx[k] = px; dy[k] = py;
        }
      }
      for (let q = 0; q < nd; q++) { pos[2 * q] = dx[dfn[q]]; pos[2 * q + 1] = dy[dfn[q]]; }
      return v;
    }

    function centres(ids, X, Y, idx, prev, T) {     // matches reach.centres
      const cx = new Float64Array(idx.length), cy = new Float64Array(idx.length);
      for (let q = 0; q < idx.length; q++) {
        const pv = prev.get(ids[idx[q]]);
        if (pv === undefined) { cx[q] = X[idx[q]]; cy[q] = Y[idx[q]]; } else { cx[q] = pv[0] + pv[2] * T; cy[q] = pv[1] + pv[3] * T; }
      }
      return [cx, cy];
    }

    function scene(r, prevStates) {     // matches scene.scene_from_record; if prevStates is given it replaces the states 1 second before the release
      const A = [], D = [];
      for (const p of r.players) (p[5] ? A : D).push(p);
      const mk = (L, f) => Float64Array.from(L, f);
      const sc = { na: A.length, nd: D.length,
        ax: mk(A, p => p[1]), ay: mk(A, p => p[2]), avx: mk(A, p => p[3]), avy: mk(A, p => p[4]), aid: A.map(p => p[0]), adet: A.map(p => !!p[7]),
        dx: mk(D, p => p[1]), dy: mk(D, p => p[2]), dvx: mk(D, p => p[3]), dvy: mk(D, p => p[4]), did: D.map(p => p[0]), dgk: Uint8Array.from(D, p => (p[6] ? 1 : 0)), ddet: D.map(p => !!p[7]),
        bx: r.ball[0], by: r.ball[1], sgn: r.sgn, passer: A.findIndex(p => p[0] === r.passer) };
      sc.prev = new Map((prevStates || r.players_prev).map(p => [p[0], [p[1], p[2], p[3], p[4]]]));
      return sc;
    }

    function solvePass(r, config) {
      const cfg = Object.assign({}, DEFAULT_CONFIG, config);
      const sc = scene(r, cfg.prev_lag !== 10 ? r.prev_states[String(cfg.prev_lag)] : null);
      const cand = [];
      for (let k = 0; k < sc.nd; k++) {
        if (!sc.dgk[k] && sc.prev.has(sc.did[k]) && (sc.ddet[k] || !cfg.movers_detected)) {
          const d = hypot(sc.dx[k] - sc.bx, sc.dy[k] - sc.by);
          if (d <= cfg.max_def_dist) cand.push([k, d]);
        }
      }
      cand.sort((a, b) => a[1] - b[1]);
      const dfn = Int32Array.from(cand.slice(0, cfg.n_def).map(c => c[0]));
      const top = new Set(topReceivers(sc, cfg.n_att));
      const recL = [];
      for (let k = 0; k < sc.na; k++) if (top.has(k) && sc.prev.has(sc.aid[k]) && (sc.adet[k] || !cfg.movers_detected)) recL.push(k);
      const rec = Int32Array.from(recL);
      if (!dfn.length || !rec.length) return null;
      const [dcx, dcy] = centres(sc.did, sc.dx, sc.dy, dfn, sc.prev, cfg.T);
      const [rcx, rcy] = centres(sc.aid, sc.ax, sc.ay, rec, sc.prev, cfg.T);
      const [dgx, dgy] = discGrid(cfg.def_step, cfg.rad), [agx, agy] = discGrid(cfg.att_step, cfg.rad);
      const actX = Float64Array.from(dfn, k => sc.dx[k]), actY = Float64Array.from(dfn, k => sc.dy[k]);
      const restore = () => dfn.forEach((k, q) => { sc.dx[k] = actX[q]; sc.dy[k] = actY[q]; });
      const br0 = new Float64Array(2 * rec.length), brS = new Float64Array(2 * rec.length), brR = new Float64Array(2 * rec.length);
      const posS = new Float64Array(2 * dfn.length), posR = new Float64Array(2 * dfn.length);
      const AR = cfg.att_rounds;

      const D0 = danger(sc);
      const BR0 = bestResponse(sc, rec, rcx, rcy, agx, agy, AR, br0);
      const D_S = descend(sc, dfn, dcx, dcy, dgx, dgy, cfg.rounds, false, rec, rcx, rcy, agx, agy, AR, posS);
      const BR_S = bestResponse(sc, rec, rcx, rcy, agx, agy, AR, brS);
      restore();
      let BR_R = descend(sc, dfn, dcx, dcy, dgx, dgy, cfg.rounds, true, rec, rcx, rcy, agx, agy, AR, posR);
      let D_R = danger(sc);
      bestResponse(sc, rec, rcx, rcy, agx, agy, AR, brR);
      restore();
      const out = { D0, BR0, D_S, BR_S, BR_R, D_R, n_def: dfn.length, n_att: rec.length };
      let rPos = posR, rBr = brR;
      if (cfg.robust_best_of) {
        out.R_is_S = BR_S < BR_R;
        if (BR_S < BR_R) { out.BR_R = BR_S; out.D_R = D_S; rPos = posS; rBr = brS; }
      }
      out.defs = Array.from(dfn, (k, q) => ({ id: sc.did[k], det: sc.ddet[k], c: [dcx[q], dcy[q]], act: [actX[q], actY[q]],
        S: [posS[2 * q], posS[2 * q + 1]], R: [rPos[2 * q], rPos[2 * q + 1]] }));
      out.recs = Array.from(rec, (k, q) => ({ id: sc.aid[k], det: sc.adet[k], c: [rcx[q], rcy[q]], act: [sc.ax[k], sc.ay[k]],
        BR0: [br0[2 * q], br0[2 * q + 1]], BR_S: [brS[2 * q], brS[2 * q + 1]], BR_R: [rBr[2 * q], rBr[2 * q + 1]] }));
      return out;
    }

    // moves only one defender, matches engine.solve_single (grid offsets multiplied by sgn, receivers ordered by pick probability from high to low)
    function solveSingle(r, meId, o) {
      const { step = 1.0, rad = 3.5, n_att = 4, att_step = 2.0, att_rounds = 2, T = 1.0 } = o || {};
      const sc = scene(r);
      const me = sc.did.indexOf(meId);
      const rec = topReceivers(sc, n_att);
      const [rcx, rcy] = centres(sc.aid, sc.ax, sc.ay, rec, sc.prev, T);
      const flip = g => Float64Array.from(g, v => sc.sgn * v);
      const [ag0, ag1] = discGrid(att_step, rad), [g0, g1] = discGrid(step, rad);
      const agx = flip(ag0), agy = flip(ag1), gx = flip(g0), gy = flip(g1);
      const dfn = Int32Array.of(me);
      const [dcx, dcy] = centres(sc.did, sc.dx, sc.dy, dfn, sc.prev, T);
      const ax0 = sc.dx[me], ay0 = sc.dy[me];
      const tmp = new Float64Array(2 * rec.length), pos = new Float64Array(2);
      const D0 = danger(sc);
      const BR0 = bestResponse(sc, rec, rcx, rcy, agx, agy, att_rounds, tmp);
      const S = descend(sc, dfn, dcx, dcy, gx, gy, 1, false, rec, rcx, rcy, agx, agy, att_rounds, pos);
      const sx = pos[0], sy = pos[1];
      const sBR = bestResponse(sc, rec, rcx, rcy, agx, agy, att_rounds, tmp);
      sc.dx[me] = ax0; sc.dy[me] = ay0;
      const R = descend(sc, dfn, dcx, dcy, gx, gy, 1, true, rec, rcx, rcy, agx, agy, att_rounds, pos);
      sc.dx[me] = ax0; sc.dy[me] = ay0;
      return { D0, BR0, S: [S, sx, sy], sBR, R: [R, pos[0], pos[1]], recv: Array.from(rec, k => sc.aid[k]), center: [dcx[0], dcy[0]] };
    }

    // the scene after the positions in r are replaced by moves (id -> [x, y]), used by explain and by dragging on the page
    function sceneWith(r, moves) {
      const sc = scene(r);
      if (moves) {
        sc.did.forEach((id, k) => { const m = moves.get(id); if (m) { sc.dx[k] = m[0]; sc.dy[k] = m[1]; } });
        sc.aid.forEach((id, k) => { const m = moves.get(id); if (m) { sc.ax[k] = m[0]; sc.ay[k] = m[1]; } });
      }
      return sc;
    }

    // remove one defender from the scene (the offside line is recomputed too) and compute the danger without him
    function without(sc, id) {
      const k = sc.did.indexOf(id), keep = [];
      for (let j = 0; j < sc.nd; j++) if (j !== k) keep.push(j);
      const pick = a => Float64Array.from(keep, j => a[j]);
      return Object.assign({}, sc, { nd: keep.length, dx: pick(sc.dx), dy: pick(sc.dy), dvx: pick(sc.dvx), dvy: pick(sc.dvy),
        did: keep.map(j => sc.did[j]), dgk: Uint8Array.from(keep, j => sc.dgk[j]), ddet: keep.map(j => sc.ddet[j]) });
    }

    // for each candidate receiver, pick probability w, reception probability p, threat V and contribution c (w times p times V, and the sum of all of them is D), matches acup.explain.explain
    function explain(sc) {
      const n = options(sc), rows = [];
      if (n === 0) return { D: 0, rows };
      let m = -Infinity;
      for (let k = 0; k < n; k++) {
        const u = B0 * oLp[k] + B1 * oV[k] + B2 * oD[k] + B3 * oFwd[k];
        oU[k] = u;
        if (u > m) m = u;
      }
      let z = 0.0, s = 0.0;
      for (let k = 0; k < n; k++) {
        const e = exp(oU[k] - m);
        z += e;
        s += e * oP[k] * oV[k];
      }
      for (let k = 0; k < n; k++) {
        const e = exp(oU[k] - m), w = e / z;
        rows.push({ id: sc.aid[oIdx[k]], w, p: oP[k], V: oV[k], d: oD[k], c: w * oP[k] * oV[k] });
      }
      return { D: s / z, rows };
    }

    // pitch control probability grid for the whole pitch, cell centres taken as in Shaw. attOn is computed from the offside of this frame
    function surface(sc, nx, L, W, out) {
      const ny = Math.floor(nx * W / L), dx = L / nx, dy = W / ny;
      offsideMask(sc, off);
      const mask = new Uint8Array(sc.na);
      for (let k = 0; k < sc.na; k++) mask[k] = off[k] ? 0 : 1;
      const res = out && out.length === nx * ny ? out : new Float32Array(nx * ny);
      for (let iy = 0; iy < ny; iy++) {
        const y = iy * dy - W / 2 + dy / 2;
        for (let ix = 0; ix < nx; ix++) res[iy * nx + ix] = atTarget(ix * dx - L / 2 + dx / 2, y, sc, mask);
      }
      return { nx, ny, data: res };
    }

    // the attack's best reply of acup.grid_converge.reply, the grid reply and then local ascent of the receivers around their landing
    // points (offsets ox, oy inside each circle of radius rad, strict improvement, until a round moves nobody or cap rounds)
    function replyRefined(sc, rec, rcx, rcy, gdx, gdy, rounds, ox, oy, rad, cap, pos) {
      let v = bestResponse(sc, rec, rcx, rcy, gdx, gdy, rounds, pos);
      const ax = sc.ax, ay = sc.ay, nr = rec.length, sx = new Float64Array(nr), sy = new Float64Array(nr);
      for (let q = 0; q < nr; q++) { sx[q] = ax[rec[q]]; sy[q] = ay[rec[q]]; ax[rec[q]] = pos[2 * q]; ay[rec[q]] = pos[2 * q + 1]; }
      let n = 0, moved = true;
      while (moved && n < cap) {
        moved = false; n++;
        for (let q = 0; q < nr; q++) {
          const k = rec[q], x0 = ax[k], y0 = ay[k];
          let px = x0, py = y0;
          for (let g = 0; g < ox.length; g++) {
            const x = x0 + ox[g], y = y0 + oy[g];
            if ((x - rcx[q]) * (x - rcx[q]) + (y - rcy[q]) * (y - rcy[q]) > rad * rad + 1e-9) continue;
            ax[k] = x; ay[k] = y;
            const val = danger(sc);
            if (val > v + EPS) { v = val; px = x; py = y; moved = true; }
          }
          ax[k] = px; ay[k] = py;
        }
      }
      for (let q = 0; q < nr; q++) { const k = rec[q]; pos[2 * q] = ax[k]; pos[2 * q + 1] = ay[k]; ax[k] = sx[q]; ay[k] = sy[q]; }
      return v;
    }

    // the judge of acup.converged, the larger of the solver reply (grid rad / 7 plus a lattice rad / 14 within rad / 3.5) and the reply
    // on a grid of step rad / 28; mirror multiplies every offset by sc.sgn as the single-defender analysis does. pos (optional) gets the
    // receivers' spots of the larger one
    function judgeReply(sc, rec, rcx, rcy, rad, rounds, mirror, pos) {
      const k = rad / 3.5, f = g => mirror ? Float64Array.from(g, v => sc.sgn * v) : g;
      const [g0, g1] = discGrid(rad / 7, rad), [l0, l1] = lattice(0.25 * k, 1.0 * k), [f0, f1] = discGrid(rad / 28, rad);
      const p1 = new Float64Array(2 * rec.length), p2 = new Float64Array(2 * rec.length);
      const own = replyRefined(sc, rec, rcx, rcy, f(g0), f(g1), rounds, f(l0), f(l1), rad, 30, p1);
      const fine = bestResponse(sc, rec, rcx, rcy, f(f0), f(f1), rounds, p2);
      if (pos) pos.set(own >= fine ? p1 : p2);
      return { value: Math.max(own, fine), own, fine };
    }

    return { options, danger, topReceivers, bestResponse, replyRefined, judgeReply, descend, scene, sceneWith, without, explain, surface, solvePass, solveSingle, threatAt,
      read: k => [oIdx[k], oLp[k], oP[k], oV[k], oD[k], oFwd[k]], discGrid, centres };
  }

  return { create, reachConfig, discGrid, lattice, DEFAULT_CONFIG };
}
const ENGINE = engineFactory(typeof FPMATH !== 'undefined' ? FPMATH : require('./fpmath.js'));
if (typeof module !== 'undefined') module.exports = ENGINE;
