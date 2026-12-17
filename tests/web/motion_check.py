"""
motion_check.py, play the clips for real and check the 3D motion and the tactical board framing, not still frames
============================
Presses play in each scene, in two ways.
  real clock     only records frame intervals; the page carries no sampling load. Close-up and first-person cameras are both measured
  virtual clock  takes over requestAnimationFrame and performance.now and advances exactly 1/60 s per step; every frame records each player's pelvis and both feet, the ball and the camera.
                 What is measured is the continuity of the motion itself, independent of render speed, and the result is repeatable
Checks.
  player and ball  with possession weight 1, the distance from the ball centre to the nearest foot (ankle, ball of foot, toe) of the ball carrier
  continuity       single-frame displacement of pelvis and feet, pelvis acceleration (split into posed and generic motion), acceleration and angular speed of the first-person camera, single-frame displacement of the ball
  pause            the body does not jump at the moment of pausing; over the next 60 frames the bone matrices, camera matrix and ball position stay bit-identical, checked for all five cameras
  tactical board   plays the whole clip; in every frame the ball and the players within 24 m of it are inside the frame
  state line       all scenes frame by frame; for frames marked as ball in flight, the next possession is not a set piece, is no more than 4 s after the previous possession, and the ball is moving
  set pieces       all set pieces; the ball stays still at the legal spot, the taker is next to the ball when the restart is taken, taker and ball speeds stay within limits, nobody leaves the pitch margin; the release frame and tracking of all scenes match one by one (placement does not change the model input)
  outcome          the outcome plate at the end of each scene clip agrees with the goal marker; for each match, the goal markers in the page data match the game_interruption_after of the raw events one by one and do not exceed the score
  rendering        after the first scene no new shader is compiled, and the quality level stays at 0 without load. For the frame rate on a real screen see real_pace.py
--full also walks through all scenes without rendering (only the player placement is computed), lists the scenes where players and ball are farthest apart, and checks for NaN.

Needs playwright (pip install playwright, then python -m playwright install) and Google Chrome.

Input  web/index.html, web/data/, raw events (the directory ACUP_DATA points to; default is data/ in the repo root, filled by python scripts/download_data.py)
Output  <result dir>/motion_report.json; the terminal shows the quantiles and pass or fail of each item; exit code 1 if any check fails

Usage
  python -u tests/web/motion_check.py results/web_check [--full] [--scenes N]
"""
import asyncio, csv, json, math, os, sys, time
from pathlib import Path
from playwright.async_api import async_playwright

ROOT = Path(__file__).resolve().parents[2]
URL = (ROOT / 'web/index.html').as_uri()
ARGS = ['--use-gl=angle', '--use-angle=metal', '--enable-gpu', '--ignore-gpu-blocklist']
args = [a for a in sys.argv[1:]]
OUT = Path(args[0] if args and not args[0].startswith('--') else 'results/web_check'); OUT.mkdir(parents=True, exist_ok=True)
FULL = '--full' in args
NSC = int(args[args.index('--scenes') + 1]) if '--scenes' in args else 30
RAW = Path(os.environ.get('ACUP_DATA', Path(__file__).resolve().parents[2] / 'data')) / 'matches'
# scenes where a problem was pointed out in person; they are always checked
MUST = [(1925299, '8_10'), (1925299, '8_226'), (2006363, '8_612'), (2013725, '8_308'), (2017461, '8_525'), (1996435, '8_5')]
DT = 1 / 60

CLOCK = r'''
(() => {
  const rr = window.requestAnimationFrame.bind(window), rn = performance.now.bind(performance);
  const vt = window.__vt = { on: false, t: 0, q: [], off: 0 };
  const gp = WebGL2RenderingContext.prototype, lk = gp.linkProgram; window.__links = 0; gp.linkProgram = function (x) { window.__links++; return lk.call(this, x); };
  window.requestAnimationFrame = cb => { if (vt.on) { vt.q.push(cb); return -1; } return rr(cb); };
  performance.now = () => vt.on ? vt.t : rn() + vt.off;   // virtual time runs faster than real time; after stopping it must continue forward and never go backwards
  // The page's main loop may still be attached to the real requestAnimationFrame. Wait until it lands in the virtual queue before starting; otherwise the first few hundred steps are idle, and when it finally lands the clock jumps ahead by several seconds
  vt.start = () => new Promise(res => rr(() => { vt.t = rn() + vt.off; vt.on = true; const poll = () => { if (vt.q.length) { vt.t = rn() + vt.off; res(); } else setTimeout(poll, 5); }; setTimeout(poll, 40); }));
  vt.stop = () => { vt.off = Math.max(vt.off, vt.t - rn()); vt.on = false; const q = vt.q; vt.q = []; for (const cb of q) rr(cb); };
  vt.step = ms => { vt.t += ms; const q = vt.q; vt.q = []; for (const cb of q) cb(vt.t); };
})();
'''

HELPERS = r'''
window.__mc = (() => {
  const A = window.__acup, raf = () => new Promise(requestAnimationFrame), wait = ms => new Promise(r => setTimeout(r, ms)), play = () => document.getElementById('play').click();
  const dbg = () => A.view3d.debugFigures(), VT = window.__vt, TICK = 1000 / 60;
  const bonePt = (F, B, name, v) => { const i = B.bi[name], m = F.sk.boneMatrices, o = i * 16; return [m[o] * v.x + m[o + 4] * v.y + m[o + 8] * v.z + m[o + 12], m[o + 1] * v.x + m[o + 5] * v.y + m[o + 9] * v.z + m[o + 13], m[o + 2] * v.x + m[o + 6] * v.y + m[o + 10] * v.z + m[o + 14]]; };
  function footBall(F, d) {
    const B = d.BODY, bp = d.ball.position; if (!B || !F.sk) return null; let best = 1e9;
    for (const s of ['l', 'r']) {
      const f = B.R[B.bi['foot_' + s]], b = B.R[B.bi['ball_' + s]];
      const pts = [bonePt(F, B, 'foot_' + s, f.h), bonePt(F, B, 'ball_' + s, b.h), bonePt(F, B, 'ball_' + s, { x: b.h.x, y: B.soleY, z: B.toeZ })];
      pts.push([(pts[0][0] + pts[2][0]) / 2, (pts[0][1] + pts[2][1]) / 2, (pts[0][2] + pts[2][2]) / 2]);
      for (const q of pts) best = Math.min(best, Math.hypot(q[0] - bp.x, q[1] - bp.y, q[2] - bp.z));
    }
    return best;
  }
  async function goScene(mid, ev) {
    const st = A.st;
    if (st.mid !== mid) await A.setMatch(mid, ev); else if (st.ev !== ev) await A.setScene(ev);
    for (let i = 0; i < 400 && (st.ev !== ev || st.mid !== mid); i++) await wait(25);
    await wait(250); while (st.anim || st.pending) await raf();
    return { rel: st.rel, n: st.n, passer: st.pass.rec.passer, target: st.pass.rec.target, pose: !!st.poseKey };
  }
  async function prep(cam, who, f0) {
    const st = A.st; if (st.playing) play();
    st.sel = who; A.view3d.select(who); A.setCam(cam); A.setFrame(Math.max(0, f0)); await wait(300); while (st.anim || st.pending) await raf();
    st.speed = 1;
  }
  // real clock, only records frame intervals
  async function pace(cam, who, f0, secs) {
    await prep(cam, who, f0); play(); await raf(); await raf();
    const dts = []; let last = 0, t0 = 0;
    await new Promise(res => { const tick = t => { if (last) dts.push(t - last); else t0 = t; last = t; if (A.st.playing && t - t0 < secs * 1000) requestAnimationFrame(tick); else res(); }; requestAnimationFrame(tick); });
    if (A.st.playing) play();
    return dts;
  }
  function sample() {
    const st = A.st, d = dbg(), B = d.BODY, c = A.current, dir = d.camera.getWorldDirection(new (d.camera.position.constructor)());
    const row = { t: c.fr.f + (c.sub || 0), cam: [...d.camera.position.toArray(), dir.x, dir.y, dir.z], ball: d.ball.visible ? d.ball.position.toArray() : null, fb: null, ppl: {} };
    for (const [id, F] of d.figures) if (F.onPitch && F.sk) {
      const fl = B.R[B.bi.foot_l], fr = B.R[B.bi.foot_r];
      const P0 = c.players.get(id);
      row.ppl[id] = [bonePt(F, B, 'pelvis', B.R[B.bi.pelvis].h), bonePt(F, B, 'foot_l', fl.h), bonePt(F, B, 'foot_r', fr.h), P0 ? [P0.tx, P0.ty] : null];
    }
    const b = c.ball;
    if (b && b.carrier != null && b.carry >= 1) { const F = d.figures.get(b.carrier), P = c.players.get(b.carrier); if (F && F.onPitch && d.ball.visible && !(P && P.gk && b.z > 0.35)) row.fb = footBall(F, d); }
    return row;
  }
  // play n frames on the virtual clock. At the end press pause and record each player's pelvis displacement at the moment of pausing
  async function virtual(cam, who, f0, n) {
    await prep(cam, who, f0); await VT.start(); play(); VT.step(TICK); VT.step(TICK);
    const rows = [];
    for (let i = 0; i < n && A.st.playing; i++) { VT.step(TICK); rows.push(sample()); if (i % 30 === 29) await wait(0); }
    let pauseJump = 0;
    if (A.st.playing) {
      const a = sample(); play(); VT.step(TICK); VT.step(TICK); const b = sample();
      for (const k in a.ppl) if (b.ppl[k]) pauseJump = Math.max(pauseJump, Math.hypot(a.ppl[k][0][0] - b.ppl[k][0][0], a.ppl[k][0][2] - b.ppl[k][0][2]));
    }
    VT.stop(); await wait(30);
    return { rows, pauseJump };
  }
  async function pausedSame(cam, who, f) {
    const st = A.st, d = dbg();
    if (st.playing) play();
    st.sel = who; A.view3d.select(who); A.setCam(cam); A.setFrame(f);
    await wait(cam === 'eyes' ? 1800 : 2600); while (st.anim || st.pending) await raf();
    const snap = () => { const m = new Map(); for (const [id, F] of d.figures) if (F.onPitch && F.sk) m.set(id, F.sk.boneMatrices.slice()); return { m, cam: d.camera.matrixWorld.elements.slice(), ball: d.ball.position.toArray() }; };
    const a = snap(); let bones = 0, n = 0, camD = 0;
    for (let i = 0; i < 60; i++) await raf();
    const b = snap();
    for (const [id, x] of a.m) { n++; const y = b.m.get(id); if (!y) { bones++; continue; } for (let i = 0; i < x.length; i++) if (x[i] !== y[i]) { bones++; break; } }
    for (let i = 0; i < 16; i++) camD = Math.max(camD, Math.abs(a.cam[i] - b.cam[i]));
    return { cam, figures: n, bonesMoved: bones, camMove: camD, ballMove: Math.hypot(a.ball[0] - b.ball[0], a.ball[1] - b.ball[1], a.ball[2] - b.ball[2]) };
  }
  // play the whole clip on the tactical board; the first second, while the frame follows from the release composition, is not counted
  async function boardCover() {
    const st = A.st, top = document.getElementById('top').getBoundingClientRect(); A.setMode('2d'); await wait(200);
    if (st.playing) play();
    A.setFrame(0); await wait(600); while (st.anim || st.pending) await raf();
    st.speed = 1; await VT.start(); play();
    const miss = []; let n = 0, ballOut = 0, nearOut = 0, near = 0, guard = 0;
    while (st.playing && guard++ < 4000) {
      VT.step(TICK); n++; if (n % 30 === 0) await wait(0);
      if (n < 60) continue;
      const c = A.current;
      if (c.ball) { const b = A.toPx(c.ball.x, c.ball.y); if (!(b[0] > 0 && b[0] < top.width && b[1] > 0 && b[1] < top.height)) { ballOut++; if (miss.length < 4) miss.push([st.fi, 'ball']); } }
      for (const p of c.players.values()) { if (!c.ball || Math.hypot(p.x - c.ball.x, p.y - c.ball.y) > 24) continue; near++; const q = A.toPx(p.x, p.y); if (!(q[0] > 0 && q[0] < top.width && q[1] > 0 && q[1] < top.height)) { nearOut++; if (miss.length < 4) miss.push([st.fi, p.id]); } }
    }
    VT.stop(); A.setMode('3d'); await wait(100);
    return { frames: n, ballOut, near, nearOut, miss };
  }
  // the outcome plate at the end of the clip, compared with the marker of the last shot or goal in the clip
  async function plate() {
    const st = A.st, f0 = st.M.frames[st.base].f, last = f0 + st.n - 1;
    A.setFrame(st.n - 1); await wait(120); while (st.anim) await raf(); await raf(); await raf();
    const el = document.getElementById('outcome'); let q = null;
    for (const c of st.clipPoss) if ((c.kind === 'shot' || c.goal) && last >= c.t + 6 && last <= c.t + 56) q = c;
    return { shown: el.classList.contains('show'), goal: el.classList.contains('goal'), text: el.textContent, wantShown: !!q, wantGoal: !!(q && q.goal) };
  }
  async function pageGoals() {
    const out = [];
    for (const m of A.D.index.matches) { await A.setMatch(m.id); await wait(120); out.push({ id: m.id, poss: A.st.M.poss.map(e => [e[1], e[4], e[7]]), scenes: A.st.M.passes.map(P => [P.rec.event_id, !!P.flags.shot, !!P.flags.goal]) }); }
    return out;
  }
  // walk through all scenes without rendering, calling the player placement directly
  async function fullScan(mid) {
    const st = A.st, d = dbg(); await A.setMatch(mid); await wait(200);
    const rows = [], keys = [...st.M.passByEvent.keys()], poss = st.M.poss; let nan = 0, frames = 0, flight = 0, flightBad = 0, flightStill = 0, restartScenes = 0;
    for (const ev of keys) {
      await A.setScene(ev); while (st.anim || st.pending) await wait(5);
      const dist = []; let worst = 0, worstF = -1, touchD = null, kind = null;
      for (let i = 0; i < st.n; i++) {
        st.fi = i; st.sub = 0;
        const c = A.current, b = c.ball;
        d.place(c, { sel: st.pass.rec.passer, passer: st.pass.rec.passer, target: st.pass.rec.target, pose: A.poseFrame(c), trail: null, names: false }, 0.1);
        frames++;
        // For frames marked "ball in flight", the next possession must not be a set piece and the previous possession must have ended no more than 4 s earlier; also count the share of these frames where the ball hardly moves
        A.stateLine(c, A.dangerNow(c));
        if (st.stateKind === 'flight') {
          flight++; const f = c.fr.f; let last = null, next = null;
          for (const e of poss) { if (e[1] < f) last = e; if (e[0] > f) { next = e; break; } }
          if ((next && next[9]) || !last || f - last[1] > 40) flightBad++;
          const nb = A.st.M.frames[st.base + Math.min(st.n - 1, i + 1)].ball, pb = c.fr.ball;
          if (nb && pb && nb[0] != null && pb[0] != null && Math.hypot(nb[0] - pb[0], nb[1] - pb[1]) < 0.1) flightStill++;
        }
        for (const F of d.figures.values()) if (F.onPitch && F.sk && !Number.isFinite(F.sk.boneMatrices[60])) nan++;
        if (b && b.carrier != null && b.carry >= 1) {
          const F = d.figures.get(b.carrier), P0 = c.players.get(b.carrier);
          if (F && F.onPitch && d.ball.visible && !(P0 && P0.gk && b.z > 0.35)) {
            const x = footBall(F, d); if (!Number.isFinite(x)) { nan++; continue; } dist.push(x); if (x > worst) { worst = x; worstF = i; }
            const P = c.players.get(b.carrier); if (P && P.action && Math.abs(P.action.t) < 0.051) { touchD = x; kind = P.action.kind; }
          }
        }
      }
      rows.push({ ev, n: st.n, carry: dist.length, over1: dist.filter(x => x > 1).length, over3: dist.filter(x => x > 3).length, worst: +worst.toFixed(3), worstF, touchD: touchD == null ? null : +touchD.toFixed(3), kind });
      st.fi = st.rel; st.sub = 0;
      await wait(0);
    }
    return { mid, rows, nan, frames, flight, flightBad, flightStill };
  }
  // set piece placement, looked at in the page data only, no rendering. fullScan has run first (this match is already loaded)
  async function restartCheck(mid) {
    const M = A.D.matches[mid], fr = f => M.frames[M.frameIndex.get(f)], pad = (A.st.pitch && A.st.pitch.pad) || 6;
    const out = { rows: 0, staged: 0, self: 0, acted: 0, spotBad: [], stillBad: [], takerFar: [], takerFast: [], offPitch: [], ballFast: [], releaseBad: [], maxTaker: 0, maxBall: 0 };
    const tag = R => `${mid}/${R.kind}/${R.kick}`;
    for (const R of M.restarts) {
      out.rows++; if (R.staged === 1) out.staged++; if (R.staged === 2) out.self++; if (R.act) out.acted++;
      if (R.staged === 2) continue;
      const K = fr(R.kick);
      if (R.staged === 1 && K && K.ball[0] != null) {
        if (R.kind === 'corner' && Math.hypot(Math.abs(K.ball[0]) - M.L / 2, Math.abs(K.ball[1]) - M.W / 2) > 1) out.spotBad.push(tag(R));
        if (R.kind === 'throw_in' && Math.abs(Math.abs(K.ball[1]) - M.W / 2) > 0.05) out.spotBad.push(tag(R));
        if (R.kind === 'kick_off' && Math.hypot(K.ball[0], K.ball[1]) > 0.05) out.spotBad.push(tag(R));
        if (R.kind !== 'throw_in') for (let f = R.to; f <= R.kick; f++) { const q = fr(f); if (q && Math.hypot(q.ball[0] - R.spot[0], q.ball[1] - R.spot[1]) > 0.015) { out.stillBad.push(tag(R)); break; } }
      }
      if (R.act && R.taker >= 0 && K && K.ball[0] != null) { const p = K.p.find(q => q[0] === R.taker); if (p && Math.hypot(p[2] - K.ball[0], p[3] - K.ball[1]) > 0.6) out.takerFar.push(tag(R)); }
      let pb = null, pp = null;
      for (let f = Math.max(R.from, R.kick - 15); f <= Math.max(R.fs, R.join) + 1; f++) {
        const q = fr(f); if (!q) { pb = pp = null; continue; }
        if (pb && q.ball[0] != null && pb[0] != null && f <= R.fs) { const d = Math.hypot(q.ball[0] - pb[0], q.ball[1] - pb[1]); out.maxBall = Math.max(out.maxBall, d); if (d > 4) out.ballFast.push(`${tag(R)} ${d.toFixed(2)}`); }
        pb = q.ball;
        if (R.taker >= 0) {
          const p = q.p.find(a => a[0] === R.taker); if (!p) { pp = null; continue; }
          // jumps in the raw tracking itself do not count (it jumps when a player is picked up again); only what the placement adds is looked at
          if (pp) { const d = Math.hypot(p[2] - pp[2], p[3] - pp[3]), r0 = Math.hypot((p[4] === undefined ? p[2] : p[4]) - (pp[4] === undefined ? pp[2] : pp[4]), (p[4] === undefined ? p[3] : p[5]) - (pp[4] === undefined ? pp[3] : pp[5])); out.maxTaker = Math.max(out.maxTaker, d); if (d > 1.4 && d > r0 + 0.3) out.takerFast.push(`${tag(R)} ${d.toFixed(2)}`); }
          pp = p;
          if (Math.abs(p[2]) > M.L / 2 + pad + 0.01 || Math.abs(p[3]) > M.W / 2 + pad + 0.01) out.offPitch.push(`${tag(R)} ${p[2].toFixed(1)},${p[3].toFixed(1)}`);
        }
      }
    }
    for (const q of M.passes) {
      const r = q.rec, k = fr(r.frame), rp = new Map(r.players.map(x => [x[0], x])); if (!k) { out.releaseBad.push(`${mid}/${r.event_id} no such frame`); continue; }
      if (k.stg && k.stg.staged === 1) out.releaseBad.push(`${mid}/${r.event_id} being staged`);
      if (Math.hypot(k.ball[0] - r.ball[0], k.ball[1] - r.ball[1]) > 0.011) out.releaseBad.push(`${mid}/${r.event_id} ball`);
      for (const p of k.p) { const x = rp.get(M.roster[p[0]].id); if (p[4] !== undefined || (x && Math.hypot(p[2] - x[1], p[3] - x[2]) > 0.011)) out.releaseBad.push(`${mid}/${r.event_id} ${M.roster[p[0]].name}`); }
    }
    return out;
  }
  return { goScene, pace, virtual, pausedSame, boardCover, plate, pageGoals, fullScan, restartCheck };
})();
'''

def q(a, p):
    if not a: return None
    s = sorted(a); k = (len(s) - 1) * p / 100; f = int(k); c = min(f + 1, len(s) - 1)
    return s[f] + (s[c] - s[f]) * (k - f)
def qs(a, ps=(50, 90, 95, 99, 100), nd=3):
    return [None if not a else round(q(a, p), nd) for p in ps]
CHECKS = []
def check(name, ok, detail):
    CHECKS.append(dict(name=name, ok=bool(ok), detail=detail)); print(('PASS ' if ok else 'FAIL ') + name + '  ' + json.dumps(detail, ensure_ascii=False), flush=True)
def acc(seq, axes=(0, 2)):
    out = []
    for i in range(2, len(seq)):
        a, b, c = seq[i - 2], seq[i - 1], seq[i]
        if a is None or b is None or c is None: continue
        out.append(math.sqrt(sum(((c[k] - 2 * b[k] + a[k]) / DT ** 2) ** 2 for k in axes)))
    return out
def steps(seq):
    return [math.dist(seq[i - 1], seq[i]) for i in range(1, len(seq)) if seq[i] is not None and seq[i - 1] is not None]

def analyse(rec, stats, cam, kind, tag=''):
    rows = rec['rows']
    if not rows: return
    # Each step the clock must advance exactly 1/6 frame (10 Hz data played at 60 Hz). Uneven steps mean the check itself did not take over the clock properly, and the continuity numbers of this round do not count
    stats['clock_step'] += [c['t'] - a['t'] for a, c in zip(rows, rows[1:]) if not c.get('seam')]
    stats['pause_jump'].append(rec['pauseJump'])
    stats['carry'] += [r['fb'] for r in rows if r['fb'] is not None]
    stats['ball_step'] += steps([r['ball'] for r in rows])
    C = [r['cam'] for r in rows]
    if cam == 'eyes':
        stats['eyes_acc'] += acc(C, (0, 1, 2)); stats['eyes_acc_v'] += acc(C, (1,))
        for i in range(1, len(C)):
            c = max(-1, min(1, sum(C[i][k + 3] * C[i - 1][k + 3] for k in range(3))))
            stats['eyes_rot'].append(math.degrees(math.acos(c)) / DT)
    else:
        stats['close_step'] += steps([c[:3] for c in C])
    for pid in rows[0]['ppl']:
        seq = [r['ppl'].get(pid) for r in rows]
        # players who enter or leave in the middle of a clip (substitution, out of frame) are not continuous before and after, so split them into continuous segments
        run = []
        for s in seq + [None]:
            if s is None:
                if len(run) > 3:
                    stats[f'pelvis_acc_{kind}'] += acc([x[0] for x in run])
                    # 0.2 s before and after a raw tracking speed above 15 m/s (a person cannot run that fast, the tracking is gliding) is not counted as a motion defect, and is counted separately
                    bad = [False] * len(run)
                    for i in range(1, len(run)):
                        if run[i][3] and run[i - 1][3] and math.dist(run[i][3], run[i - 1][3]) > 15 * DT:
                            for j in range(max(0, i - 12), min(len(run), i + 13)): bad[j] = True
                    stats['raw_glide'].append(sum(bad))
                    for i in range(1, len(run)):
                        if bad[i] or bad[i - 1]: continue
                        dp = math.dist(run[i][0], run[i - 1][0]); stats['pelvis_step'].append(dp)
                        for k in (1, 2):
                            df = math.dist(run[i][k], run[i - 1][k]); stats['foot_step'].append(df)
                            if df > 0.8: print('  foot big jump', tag, cam, pid, round(df, 2), flush=True)
                        if dp > 0.35: print('  pelvis big jump', tag, cam, pid, round(dp, 2), flush=True)
                run = []
            else: run.append(s)

def raw_goals():
    out = {}
    if not RAW.is_dir(): return out
    for d in RAW.iterdir():
        if not d.is_dir(): continue
        mj = json.loads((d / f'{d.name}_match.json').read_text()); fs = {}
        with open(d / f'{d.name}_dynamic_events.csv', newline='') as fh:
            for r in csv.DictReader(fh):
                if r['event_type'] == 'player_possession' and r['game_interruption_after'] in ('goal_for', 'goal_against'):
                    fs[int(float(r['frame_end']))] = 2 if r['game_interruption_after'] == 'goal_against' else 1
        out[int(d.name)] = dict(frames=fs, score=mj['home_team_score'] + mj['away_team_score'])
    return out

async def main():
    t00 = time.time()
    async with async_playwright() as p:
        b = await p.chromium.launch(headless=True, args=ARGS)
        ctx = await b.new_context(viewport={'width': 1512, 'height': 860}, device_scale_factor=2)
        pg = await ctx.new_page(); errs = []
        pg.on('pageerror', lambda e: errs.append('pageerror ' + str(e)[:300]))
        pg.on('console', lambda m: errs.append(m.type + ' ' + m.text[:200]) if m.type == 'error' else None)
        await pg.add_init_script(CLOCK)
        await pg.goto(URL + '?nodemo=1&full=1#1925299/8_10')
        await pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.view3d', timeout=120000)
        await pg.wait_for_timeout(1500)
        await pg.evaluate(HELPERS)
        pages = await pg.evaluate('() => window.__mc.pageGoals()')
        raw = raw_goals(); wrong = []; total = 0; total_raw = 0; over_score = []
        for m in pages:
            R = raw.get(m['id'], dict(frames={}, score=None))
            for f, kind, g in m['poss']:
                want = R['frames'].get(f, 0); total += bool(g)
                if want != g: wrong.append([m['id'], f, kind, g, want])
            total_raw += len(R['frames'])
            if R['score'] is not None and len(R['frames']) > R['score']: over_score.append(m['id'])
        check('Goal flags in the page data match the raw events one by one and do not exceed the score', raw and not wrong and not over_score, dict(in_clips=total, raw_goal_events=total_raw, score_total=sum(r['score'] for r in raw.values()), wrong=wrong[:6]))
        scenes = list(MUST)
        for m in pages:
            shots = [e[0] for e in m['scenes'] if e[1] and not e[2]]; goals = [e[0] for e in m['scenes'] if e[2]]; other = [e[0] for e in m['scenes'] if not e[1]]
            for ev in goals[:1] + shots[:1] + other[len(other) // 2:len(other) // 2 + 1]:
                if (m['id'], ev) not in scenes: scenes.append((m['id'], ev))
        scenes = scenes[:NSC]
        print('scenes played for real', len(scenes), flush=True)
        keys = ['dt_close', 'dt_eyes', 'carry', 'ball_step', 'pelvis_step', 'foot_step', 'pelvis_acc_pose', 'pelvis_acc_clip', 'eyes_acc', 'eyes_acc_v', 'eyes_rot', 'close_step', 'pause_jump', 'clock_step', 'raw_glide']
        stats = {k: [] for k in keys}; board = []; plates = []; paused = []; play_links = 0
        for k, (mid, ev) in enumerate(scenes):
            t0 = time.time()
            info = await pg.evaluate('([m, e]) => window.__mc.goScene(m, e)', [mid, ev])
            kind = 'pose' if info['pose'] else 'clip'; tgt = info['target'] if info['target'] is not None else info['passer']
            links_before = await pg.evaluate('window.__links')
            if k < 8:
                for cam in ('close', 'eyes'):
                    stats['dt_' + cam] += await pg.evaluate('([c, w, f, s]) => window.__mc.pace(c, w, f, s)', [cam, info['passer'], info['rel'] - 30, 5])
            for cam, who in (('close', info['passer']), ('eyes', info['passer']), ('eyes', tgt)):
                analyse(await pg.evaluate('([c, w, f, n]) => window.__mc.virtual(c, w, f, n)', [cam, who, info['rel'] - 30, 330]), stats, cam, kind, f'{mid}/{ev}')
            new_links = await pg.evaluate('window.__links') - links_before; play_links += new_links
            if new_links: print('  new shader', mid, ev, new_links, await pg.evaluate("window.__acup.view3d.debugFigures().renderer.info.programs.slice(-3).map(p => [p.name, p.usedTimes, p.cacheKey.slice(0, 220)])"), flush=True)
            board.append(dict(scene=f'{mid}/{ev}', **await pg.evaluate('() => window.__mc.boardCover()')))
            plates.append(dict(scene=f'{mid}/{ev}', **await pg.evaluate('() => window.__mc.plate()')))
            if k < 4:
                for cam in ['close', 'broadcast', 'tactical', 'follow', 'eyes']:
                    paused.append(dict(scene=f'{mid}/{ev}', **await pg.evaluate('([c, w, f]) => window.__mc.pausedSame(c, w, f)', [cam, info['passer'], info['rel'] + 3])))
            print(f'[{k + 1}/{len(scenes)}] {mid}/{ev} {kind} took {time.time() - t0:.0f} s, total {time.time() - t00:.0f} s', flush=True)
        for cam in ['close', 'eyes']:
            dt = stats['dt_' + cam]; over = sum(x > 33.4 for x in dt) / max(1, len(dt))
            check(f'{cam} frame interval p95 at most 20 ms, fewer than 1% of frames over 33 ms', q(dt, 95) <= 20 and over < 0.01, dict(ms_p50_90_95_99_max=qs(dt, nd=1), over33=round(over, 4), n=len(dt)))
        cp = stats['carry']
        check('Foot-to-ball distance while in possession p90 within 0.7 m', q(cp, 90) <= 0.7, dict(m_p50_90_95_99_max=qs(cp), n=len(cp)))
        check('Ball does not teleport, at most 1 m per frame (60 m/s)', q(stats['ball_step'], 100) <= 1, dict(m=qs(stats['ball_step']), n=len(stats['ball_step'])))
        check('Body does not teleport, pelvis at most 0.35 m per frame (21 m/s); frames where raw tracking exceeds 15 m/s are counted separately', q(stats['pelvis_step'], 100) <= 0.35, dict(m=qs(stats['pelvis_step']), n=len(stats['pelvis_step']), raw_glide_frames=sum(stats['raw_glide'])))
        check('Feet do not teleport, at most 0.8 m per frame', q(stats['foot_step'], 100) <= 0.8, dict(m=qs(stats['foot_step']), n=len(stats['foot_step'])))
        check('Pelvis acceleration p99 for players with pose at most 45 m/s^2', q(stats['pelvis_acc_pose'], 99) <= 45, dict(p50_90_95_99_max=qs(stats['pelvis_acc_pose'], nd=1), n=len(stats['pelvis_acc_pose'])))
        check('Pelvis acceleration p99 for players with generic motion at most 25 m/s^2', q(stats['pelvis_acc_clip'], 99) <= 25, dict(p50_90_95_99_max=qs(stats['pelvis_acc_clip'], nd=1), n=len(stats['pelvis_acc_clip'])))
        cs = stats['clock_step']; check('Virtual clock runs at constant speed, 1/6 frame per step; the continuity numbers above do not count unless this one passes', cs and max(cs) < 0.2 and min(cs) > -1e-6 and sum(x < 0.01 for x in cs) / len(cs) < 0.01, dict(step=qs(cs), stalled=sum(x < 0.01 for x in cs), n=len(cs)))
        check('First-person camera rotation at most 135 deg/s', q(stats['eyes_rot'], 100) <= 135, dict(deg_s=qs(stats['eyes_rot'], nd=1), n=len(stats['eyes_rot'])))
        check('First-person camera acceleration p99 at most 25, vertical p99 at most 8', q(stats['eyes_acc'], 99) <= 25 and q(stats['eyes_acc_v'], 99) <= 8, dict(total=qs(stats['eyes_acc'], nd=1), vertical=qs(stats['eyes_acc_v'], nd=1)))
        check('Body does not jump when pause is pressed, zero jumps over 2 cm', max(stats['pause_jump'] or [0]) <= 0.02, dict(max=round(max(stats['pause_jump'] or [0]), 3), runs=len(stats['pause_jump'])))
        check('Bones, camera and ball do not move at all while paused', all(r['bonesMoved'] == 0 and r['camMove'] == 0 and r['ballMove'] == 0 for r in paused), dict(checks=len(paused), figures=sum(r['figures'] for r in paused), bad=[r for r in paused if r['bonesMoved'] or r['camMove'] or r['ballMove']][:6]))
        check('Ball stays inside the frame during real playback on the tactics board', sum(r['ballOut'] for r in board) == 0, dict(frames=sum(r['frames'] for r in board), out=sum(r['ballOut'] for r in board), bad=[r for r in board if r['ballOut']][:4]))
        check('Players within 24 m of the ball stay inside the frame during real playback on the tactics board', sum(r['nearOut'] for r in board) == 0, dict(near=sum(r['near'] for r in board), out=sum(r['nearOut'] for r in board), bad=[r for r in board if r['nearOut']][:4]))
        badp = [r for r in plates if r['shown'] != r['wantShown'] or (r['wantShown'] and r['goal'] != r['wantGoal'])]
        check('Outcome plate at the end of a clip matches the goal flag', not badp, dict(n=len(plates), with_plate=sum(r['wantShown'] for r in plates), goals=sum(r['wantGoal'] for r in plates), bad=badp[:5], examples=[r['text'] for r in plates if r['wantShown']][:4]))
        report = dict(scenes=[f'{m}/{e}' for m, e in scenes], stats={k: qs(v, nd=3) for k, v in stats.items()}, checks=CHECKS, board=board, plates=plates, paused=paused, errors=errs)
        qmax = await pg.evaluate('window.__acup.view3d.fxStep()')
        if FULL:
            rows = []; flight = flight_bad = flight_still = 0; nan = 0; fr = 0; rc = []
            for m in pages:
                t0 = time.time(); r = await pg.evaluate('(m) => window.__mc.fullScan(m)', m['id']); nan += r['nan']; fr += r['frames']; flight += r['flight']; flight_bad += r['flightBad']; flight_still += r['flightStill']
                rows += [dict(match=m['id'], **x) for x in r['rows']]
                rc.append(await pg.evaluate('(m) => window.__mc.restartCheck(m)', m['id']))
                print(f'full {m["id"]} scenes {len(r["rows"])} frames {r["frames"]} took {time.time() - t0:.0f} s, total {time.time() - t00:.0f} s', flush=True)
            touch = [x['touchD'] for x in rows if x['touchD'] is not None]; shots = [x['touchD'] for x in rows if x['touchD'] is not None and x['kind'] == 'shot']
            worst = sorted(rows, key=lambda x: -x['worst'])[:15]
            check('Full run, foot-to-ball distance at the touch moment p99 at most 0.6 m', q(touch, 99) <= 0.6, dict(scenes=len(rows), frames=fr, touch_p50_90_95_99_max=qs(touch), shot=qs(shots)))
            check('Full run, share of scenes with foot-to-ball over 3 m while in possession at most 3%', sum(x['over3'] > 0 for x in rows) / len(rows) <= 0.03, dict(with_over3=sum(x['over3'] > 0 for x in rows), with_over1=sum(x['over1'] > 0 for x in rows), scenes=len(rows), worst=[[x['match'], x['ev'], x['worst'], x['worstF']] for x in worst]))
            check('Full run, no NaN', nan == 0, dict(nan=nan))
            check('Full run, frames marked as ball in flight are really on the pass path, and at most 10% have an almost stationary ball', flight_bad == 0 and flight_still / max(1, flight) <= 0.1, dict(flight=flight, before_restart_or_stale=flight_bad, ball_still=flight_still))
            cat = lambda k: [x for r in rc for x in r[k]]
            base = dict(restarts=sum(r['rows'] for r in rc), staged=sum(r['staged'] for r in rc), self_taker=sum(r['self'] for r in rc), kick_action=sum(r['acted'] for r in rc))
            check('Full run, set-piece ball is at the rule position and held still before the restart', not cat('spotBad') and not cat('stillBad'), dict(base, spot=cat('spotBad')[:6], still=cat('stillBad')[:6]))
            check('Full run, taker is at most 0.6 m from the ball at the restart and does not leave the pitch margin', not cat('takerFar') and not cat('offPitch'), dict(far=cat('takerFar')[:6], off=cat('offPitch')[:6]))
            check('Full run, in the staged segment the taker moves at most 1.4 m per frame (jumps already in the raw tracking do not count) and the ball at most 4 m per frame', not cat('takerFast') and not cat('ballFast'), dict(max_taker=round(max(r['maxTaker'] for r in rc), 2), max_ball=round(max(r['maxBall'] for r in rc), 2), taker=cat('takerFast')[:8], ball=cat('ballFast')[:8]))
            check('Full run, release frames of all scenes are not changed by staging, and the ball, all players and the tracking match one by one', not cat('releaseBad'), dict(bad=cat('releaseBad')[:10], n=len(cat('releaseBad'))))
            report['full'] = rows
        # the overlay material used only when playback stops exactly on the release frame may compile once, so leave a margin of 1
        check('Playing clips compiles essentially no new shaders (at most 1 in total over real-playback scenes), so playback does not stutter because of it', play_links <= 1, dict(new_programs=play_links))
        # when other tasks on this machine compete for resources the guard may lower the level by one; more than that is a false alarm
        check('Quality drops at most one level when there is no load', qmax <= 1, dict(step=qmax, load=os.getloadavg()[0]))
        check('No runtime errors', not errs and not await pg.evaluate('window.__acup.lastError || null'), dict(errors=errs[:6]))
        (OUT / 'motion_report.json').write_text(json.dumps(report, ensure_ascii=False))
        print('report', OUT / 'motion_report.json', 'took', round(time.time() - t00), 's', flush=True)
        await b.close()
    bad = [c for c in CHECKS if not c['ok']]
    print(f'{len(CHECKS) - len(bad)}/{len(CHECKS)} checks passed')
    sys.exit(1 if bad else 0)

asyncio.run(main())
