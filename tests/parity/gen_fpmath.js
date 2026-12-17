/*
gen_fpmath.js, generate reference samples of exp, log and hypot with V8
============================
Generates two million pseudo-random inputs whose range covers the values that occur in the model (coordinate
differences, exponents inside the integral, logit ratios). It writes them together with the results of
Math.exp, Math.log and Math.hypot as float64 binary, for check_fpmath.py to compare bit for bit.

Input  none
Output  <output dir>/fpmath_v8.bin (7 float64 per sample)

Usage
  node tests/parity/gen_fpmath.js <output dir>
*/
const fs = require('fs'), path = require('path');
const out = process.argv[2] || '.';
const N = 2000000, W = 7, buf = new Float64Array(N * W);
let s = 12345;
const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
for (let i = 0; i < N; i++) {
  const a = (rnd() - 0.5) * 120, b = (rnd() - 0.5) * 80;
  const e = i % 4 === 0 ? (rnd() - 0.5) * 1600 : (rnd() - 0.5) * 60;   // a quarter of the samples cover overflow and underflow
  const l = rnd() * 0.998 + 0.001, q = l / (1 - l);
  buf.set([a, b, Math.hypot(a, b), e, Math.exp(e), q, Math.log(q)], i * W);
}
fs.writeFileSync(path.join(out, 'fpmath_v8.bin'), Buffer.from(buf.buffer));
console.log(`wrote ${N} samples to ${path.join(out, 'fpmath_v8.bin')}, node ${process.version}`);
