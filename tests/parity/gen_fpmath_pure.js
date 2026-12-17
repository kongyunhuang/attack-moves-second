/*
gen_fpmath_pure.js, run the page's own fpmath.js on the same inputs as gen_fpmath.js, as reference for check_fpmath_pure.py and browser_probe.py
============================
The input sequence is the same as in gen_fpmath.js (same pseudo-random numbers). Each sample writes three
float64 values, hypot, exp and log.

Input  web/js/fpmath.js
Output  <output dir>/fpmath_pure.bin (3 float64 per sample)

Usage
  node tests/parity/gen_fpmath_pure.js <output dir>
*/
const fs = require('fs'), path = require('path');
const FP = require(path.join(__dirname, '..', '..', 'web', 'js', 'fpmath.js'));
const out = process.argv[2] || '.';
const N = 2000000, W = 3, buf = new Float64Array(N * W);
let s = 12345;
const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
for (let i = 0; i < N; i++) {
  const a = (rnd() - 0.5) * 120, b = (rnd() - 0.5) * 80;
  const e = i % 4 === 0 ? (rnd() - 0.5) * 1600 : (rnd() - 0.5) * 60;
  const l = rnd() * 0.998 + 0.001, q = l / (1 - l);
  buf[i * W] = FP.hypot(a, b); buf[i * W + 1] = FP.exp(e); buf[i * W + 2] = FP.log(q);
}
fs.writeFileSync(path.join(out, 'fpmath_pure.bin'), Buffer.from(buf.buffer));
console.log(`wrote ${N} samples to ${path.join(out, 'fpmath_pure.bin')}, node ${process.version}`);
