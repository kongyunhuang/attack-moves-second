/*
verdict_mirror.js, the page's playVerdict (cut from web/js/app.js) run on every sampled drop of verdict_drops.py, against the Python copy in verdict_pairs.py
============================
Marks each drop within SNAP_M of the tool's spot as playSnap does (at 'S'; the drop keeps its own value, and playVerdict judges it with
the tool's value), runs playVerdict, and writes the sentence key and the win flag per drop, so verdict_pairs.py can check that its copy of the ruler gives the same answers.

Input   <repo> <dv.json>
Output  <dv>_js.json

Usage
  node tests/web/verdict_mirror.js . results/web/verdict_drops.json
*/
const fs = require('fs'), path = require('path');
const src = fs.readFileSync(path.join(process.argv[2], 'web/js/app.js'), 'utf8');
const a = src.indexOf('  const TIE = 0.02, SNAP_M'), b = src.indexOf('  // the values of a played moment');
eval(src.slice(a, b).replace('const TIE', 'var TIE').replace('function playVerdict', 'global.playVerdict = function playVerdict'));
const M = JSON.parse(fs.readFileSync(process.argv[3], 'utf8')), out = [];
for (const m of M) {
  const holds = m.kind === 'holds';
  for (const p of m.pairs) for (const pt of [p.p, p.q]) {
    const [x, y, fz, val] = pt, d = Math.hypot(x - m.S[0], y - m.S[1]), on = d <= SNAP_M;   // the tool's spot only (playSnap)
    const v = { mine: val, mf: fz, stay: m.stay, s: m.s, r: m.r, d0: m.D0, kept: false, at: on ? 'S' : null, atD: on ? d : null, holds };   // the visitor's own values; playVerdict takes the tool's within SNAP_M
    const res = playVerdict(v); out.push([m.ev, x, y, res.k, res.win]);
  }
}
fs.writeFileSync(process.argv[3].replace(/\.json$/, '_js.json'), JSON.stringify(out));
console.log('drops', out.length, 'SNAP_M', SNAP_M, 'TIE', TIE);
