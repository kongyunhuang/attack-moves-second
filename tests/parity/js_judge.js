/*
js_judge.js, the page's judge of the attack's reply (web/js/engine.js judgeReply) on cases written by judge_parity.py
============================
Each input line gives a pass (match, event_id), the receivers who reply (ids), the defenders to move and their spots, the reach
radius and whether the offsets are mirrored by the attacking direction. The output line has the solver reply, the finer reply and
the larger of the two, with numbers in JSON's shortest round-trip form, so reading them back gives the same float64.

Input  <cases.jsonl> from judge_parity.py, results/passes.jsonl, src/acup/params
Output <out.jsonl>

Usage
  node tests/parity/js_judge.js <cases.jsonl> <out.jsonl>     (pure math, as the page)
*/
const fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..', '..');
const ENGINE = require(path.join(ROOT, 'web', 'js', 'engine.js'));
const P = path.join(ROOT, 'src', 'acup', 'params');
const readJ = f => JSON.parse(fs.readFileSync(path.join(P, f), 'utf8'));
const model = { cal: readJ('calibration_metrics.json').final_params.target, threat: readJ('threat_surface.json'), choice: readJ('choice_model.json') };
const E = ENGINE.create(model, { math: 'pure' });
const [casesPath, outPath] = process.argv.slice(2);
const cases = fs.readFileSync(casesPath, 'utf8').trim().split('\n').map(JSON.parse);
const want = new Set(cases.map(c => c.match + '|' + c.event_id));
const recs = {};
for (const l of fs.readFileSync(path.join(ROOT, 'results', 'passes.jsonl'), 'utf8').split('\n')) {
  if (!l) continue;
  const r = JSON.parse(l);
  if (want.has(r.match + '|' + r.event_id)) recs[r.match + '|' + r.event_id] = r;
}
const out = fs.createWriteStream(outPath);
for (const c of cases) {
  const sc = E.scene(recs[c.match + '|' + c.event_id]);
  const rec = Int32Array.from(c.rec, id => sc.aid.indexOf(id));
  const [rcx, rcy] = E.centres(sc.aid, sc.ax, sc.ay, rec, sc.prev, 1.0);
  c.spots.forEach(([id, x, y]) => { const k = sc.did.indexOf(id); sc.dx[k] = x; sc.dy[k] = y; });
  const j = E.judgeReply(sc, rec, rcx, rcy, c.rad, 2, c.mirror, null);
  out.write(JSON.stringify({ key: c.key, own: j.own, fine: j.fine, value: j.value }) + '\n');
}
out.end();
