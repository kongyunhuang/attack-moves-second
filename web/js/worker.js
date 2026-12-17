/*
worker.js, the judge of the attack's reply off the page's main thread
============================
The page judges a visitor's own set-up with ENGINE.judgeReply (the larger of the solver reply and the reply on a grid of step rad / 28,
bit-identical to Python in pure mode). It takes about 0.3 s on a laptop, so app.js sends the job here and keeps the picture moving.

Input  messages {kind: 'init', model} once, then {kind: 'judge', id, rec, recIds, mirror, rad} (rad defaults to 3.5 m)
Output messages {id, value, pos} (the judged danger and the receivers' spots of the larger reply)

Usage  new Worker('js/worker.js') from app.js (browsers refuse Workers on file://, app.js then runs the same function itself)
*/
importScripts('fpmath.js', 'engine.js');
let E = null;
onmessage = ev => {
  const m = ev.data;
  if (m.kind === 'init') { E = ENGINE.create(m.model); return; }
  if (m.kind !== 'judge') return;
  const sc = E.scene(m.rec), rec = Int32Array.from(m.recIds, a => sc.aid.indexOf(a));
  const [rcx, rcy] = E.centres(sc.aid, sc.ax, sc.ay, rec, sc.prev, 1.0), pos = new Float64Array(2 * rec.length);
  const j = E.judgeReply(sc, rec, rcx, rcy, m.rad || 3.5, 2, m.mirror, pos);
  postMessage({ id: m.id, value: j.value, pos: Array.from(pos) });
};
