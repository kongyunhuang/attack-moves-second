/*
js_reference.js, compute reference values for the parity check with the engine of the interactive page in this repo (web/js/engine.js), at full floating-point precision
============================
Three modes. Each pass produces one JSON line, with numbers in the shortest round-trip form of JSON.stringify, so reading them back gives the same float64.
  options  expected danger D of every pass at the actual positions, and for each candidate receiver the logit success rate, success rate, threat, distance and forward component
  joint    D0, BR0, D_S, BR_S, BR_R and the S, R positions for passes from the attacking third (the JavaScript version of acup.engine.solve_pass);
           c1c is accepted as another name for it
  single   single-defender version; for the outfield defender nearest to the ball it computes D0, BR0, static optimum S, sBR and robust optimum R (the JavaScript version of acup.engine.solve_single)
The environment variable ACUP_JS_MATH chooses which implementation of exp, log and hypot is used. native (the default) is node's Math, compared with the default Python mode.
pure is the page's own web/js/fpmath.js, compared with Python under ACUP_FPMATH=pure; it is also the version the page runs in the browser.
The environment variable ACUP_JS_CONFIG (JSON) changes the Config of the joint mode, for example {"robust_best_of": true}.

Input  passes.jsonl, the three parameter files in src/acup/params
Output  <output file> (jsonl)

Usage
  node tests/parity/js_reference.js options <passes.jsonl> <out.jsonl>
  node tests/parity/js_reference.js joint <passes.jsonl> <out.jsonl> <step> <offset> [limit]
  node tests/parity/js_reference.js single <passes.jsonl> <out.jsonl> <step> <offset> [limit]
*/
const fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..', '..');
const ENGINE = require(path.join(ROOT, 'web', 'js', 'engine.js'));
const [mode, passesPath, outPath, stepS, offS, limS] = process.argv.slice(2);
const P = path.join(ROOT, 'src', 'acup', 'params');
const readJ = f => JSON.parse(fs.readFileSync(path.join(P, f), 'utf8'));
const model = { cal: readJ('calibration_metrics.json').final_params.target, threat: readJ('threat_surface.json'), choice: readJ('choice_model.json') };
const E = ENGINE.create(model, { math: process.env.ACUP_JS_MATH || 'native' });
const CONFIG = JSON.parse(process.env.ACUP_JS_CONFIG || '{}');
const lines = fs.readFileSync(passesPath, 'utf8').trim().split('\n');
const out = fs.createWriteStream(outPath);
const t0 = Date.now();

if (mode === 'options') {
  lines.forEach((l, i) => {
    const r = JSON.parse(l), sc = E.scene(r);
    const n = E.options(sc), o = [];
    for (let k = 0; k < n; k++) { const q = E.read(k); o.push([sc.aid[q[0]], q[1], q[2], q[3], q[4], q[5]]); }
    out.write(JSON.stringify({ i, match: r.match, event_id: r.event_id, D: E.danger(sc), o }) + '\n');
  });
  out.end(() => console.log(`options done ${lines.length} passes, ${((Date.now() - t0) / 1000).toFixed(1)} s`));
} else {
  const STEP = parseInt(stepS), OFF = parseInt(offS), LIM = limS && limS !== '-' ? parseInt(limS) : Infinity;
  const all = lines.map(l => JSON.parse(l)).filter(r => r.sgn * r.ball[0] > 17.5);
  const sel = all.map((r, i) => [i, r]).filter(([i]) => i % STEP === OFF).slice(0, LIM);
  let n = 0;
  const tick = () => { if (++n % 10 === 0) { const el = (Date.now() - t0) / 1000; console.log(`  ${n}/${sel.length}  ${el.toFixed(0)} s, about ${(el / n * (sel.length - n)).toFixed(0)} s left`); } };
  for (const [idx, r] of sel) {
    if (mode === 'joint' || mode === 'c1c') {
      const p = E.solvePass(r, CONFIG);
      if (!p) { out.write(JSON.stringify({ idx, skipped: true }) + '\n'); tick(); continue; }
      const row = { idx, match: r.match, event_id: r.event_id, D0: p.D0, BR0: p.BR0, D_S: p.D_S, BR_S: p.BR_S, BR_R: p.BR_R, n_def: p.n_def, n_att: p.n_att,
        def_ids: p.defs.map(d => d.id), att_ids: p.recs.map(x => x.id), c: p.defs.map(d => d.c), act: p.defs.map(d => d.act),
        S: p.defs.map(d => d.S), R: p.defs.map(d => d.R), BR0_pos: p.recs.map(x => x.BR0) };
      out.write(JSON.stringify(row) + '\n');
    } else {
      const prev = new Set(r.players_prev.map(p => p[0]));
      const cand = r.players.filter(p => !p[5] && !p[6] && prev.has(p[0])).map(p => [p[0], Math.hypot(p[1] - r.ball[0], p[2] - r.ball[1])]).sort((a, b) => a[1] - b[1]);
      if (!cand.length) { out.write(JSON.stringify({ idx, skipped: true }) + '\n'); continue; }
      const me = cand[0][0], q = E.solveSingle(r, me);
      out.write(JSON.stringify({ idx, match: r.match, event_id: r.event_id, me, D0: q.D0, BR0: q.BR0, S: q.S, sBR: q.sBR, R: q.R, recv: q.recv, center: q.center }) + '\n');
    }
    tick();
  }
  out.end(() => console.log(`${mode} done ${n} passes, ${((Date.now() - t0) / 1000).toFixed(0)} s`));
}
