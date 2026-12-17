/*
fpmath.js, exp, log and hypot built into the page, using only JavaScript add, subtract, multiply, divide and square root, so every browser gives bit-identical results
============================
The last digit of Math.exp and Math.log depends on the engine and build options (V8 is a C++ port of fdlibm, and whether it fuses to fma depends on the build;
JavaScriptCore calls the system libm), and Math.hypot differs in the same way. IEEE 754 requires add, subtract, multiply, divide and square root to be correctly rounded,
so here fdlibm (e_exp.c and e_log.c from FreeBSD msun) is written as plain arithmetic with the original formulas, without fma.
The pure mode of acup.fpmath on the Python side uses the same formulas, and the two sides agree bit for bit (tests/parity/check_fpmath_pure.py).

Input  float64
Output  FPMATH = { exp, log, hypot }. The source of fpmathFactory is also spliced into the Web Worker (app.js takes it with toString)

Usage
  Browser  <script src="js/fpmath.js"></script>, global object FPMATH
  node    const FPMATH = require('./web/js/fpmath.js')
*/
function fpmathFactory() {
  // constants from fdlibm e_exp.c
  const O_THRESHOLD = 7.09782712893383973096e+02, U_THRESHOLD = -7.45133219101941108420e+02;
  const LN2HI = 6.93147180369123816490e-01, LN2LO = 1.90821492927058770002e-10, INVLN2 = 1.44269504088896338700e+00;
  const P1 = 1.66666666666666019037e-01, P2 = -2.77777777770155933842e-03, P3 = 6.61375632143793436117e-05,
    P4 = -1.65339022054652515390e-06, P5 = 4.13813679705723846039e-08;
  const E = 2.718281828459045, HUGE = 1.0e+300, TWOM1000 = 9.33263618503218878990e-302, TWO1023 = 8.988465674311579539e307;
  // the original code compares the high 32 bits of |x| with a threshold, which is equivalent to comparing |x| with the floats below
  const HX_OVER = 709.7822265625, HX_HALF_LN2 = 0.3465735912322998, HX_1P5_LN2 = 1.0397205352783203, HX_TINY = 3.725290298461914e-09;
  // constants from fdlibm e_log.c
  const LG1 = 6.666666666666735130e-01, LG2 = 3.999999999940941908e-01, LG3 = 2.857142874366239149e-01, LG4 = 2.222219843214978396e-01,
    LG5 = 1.818357216161805012e-01, LG6 = 1.531383769920937332e-01, LG7 = 1.479819860511658591e-01;

  // 2 to the power k, built by repeated multiplying or dividing by 2, which is exact; Math.pow is not used because it is not guaranteed to round correctly
  const POW2 = new Float64Array(2 * 1100 + 1);
  POW2[1100] = 1;
  for (let k = 1; k <= 1023; k++) POW2[1100 + k] = POW2[1100 + k - 1] * 2;
  for (let k = 1; k <= 1074; k++) POW2[1100 - k] = POW2[1100 - k + 1] / 2;

  function exp(x) {
    if (x !== x) return x + x;
    const ax = Math.abs(x), neg = x < 0;
    if (ax >= HX_OVER) {
      if (ax === Infinity) return neg ? 0 : x;
      if (x > O_THRESHOLD) return Infinity;
      if (x < U_THRESHOLD) return 0;
    }
    let hi = 0, lo = 0, k = 0;
    if (ax >= HX_HALF_LN2) {
      if (ax < HX_1P5_LN2) {
        if (x === 1) return E;
        if (neg) { hi = x + LN2HI; lo = -LN2LO; k = -1; } else { hi = x - LN2HI; lo = LN2LO; k = 1; }
      } else {
        k = Math.trunc(INVLN2 * x + (neg ? -0.5 : 0.5));
        hi = x - k * LN2HI;
        lo = k * LN2LO;
      }
      x = hi - lo;
    } else if (ax < HX_TINY) {
      if (HUGE + x > 1) return 1 + x;
    }
    const t = x * x;
    const c = x - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    if (k === 0) return 1 - ((x * c) / (c - 2) - x);
    const y = 1 - ((lo - (x * c) / (2 - c)) - hi);
    if (k >= -1021) {
      if (k === 1024) return y * 2 * TWO1023;
      return y * POW2[1100 + k];
    }
    return y * POW2[1100 + k + 1000] * TWOM1000;
  }

  // take the high 32 bits. Float64Array and Uint32Array share one buffer, and the actual byte order decides the index of the high word
  const F = new Float64Array(1), U = new Uint32Array(F.buffer);
  F[0] = 1;
  const HI = U[1] === 0x3ff00000 ? 1 : 0;

  function log(x) {
    if (x !== x || x < 0) return NaN;
    if (x === 0) return -Infinity;
    if (x === Infinity) return x;
    let k = 0;
    if (x < 2.2250738585072014e-308) { x *= 18014398509481984; k = -54; }   // subnormal numbers are first multiplied by 2 to the power 54
    F[0] = x;
    let hx = U[HI];
    k += (hx >>> 20) - 1023;
    hx &= 0x000fffff;
    const ii = (hx + 0x95f64) & 0x100000;
    U[HI] = hx | (ii ^ 0x3ff00000);                 // normalize to 1.f or 0.5 * 1.f
    k += ii >>> 20;
    const f = F[0] - 1;
    if ((0x000fffff & (2 + hx)) < 3) {              // |f| is less than 2 to the power -20
      if (f === 0) {
        if (k === 0) return 0;
        return k * LN2HI + k * LN2LO;
      }
      const R = f * f * (0.5 - 0.33333333333333333 * f);
      if (k === 0) return f - R;
      return k * LN2HI - ((R - k * LN2LO) - f);
    }
    const s = f / (2 + f), z = s * s, w = z * z;
    const t1 = w * (LG2 + w * (LG4 + w * LG6));
    const t2 = z * (LG1 + w * (LG3 + w * (LG5 + w * LG7)));
    const i = (hx - 0x6147a) | (0x6b851 - hx);
    const R = t2 + t1;
    if (i > 0) {
      const hfsq = 0.5 * f * f;
      if (k === 0) return f - (hfsq - s * (hfsq + R));
      return k * LN2HI - ((hfsq - (s * (hfsq + R) + k * LN2LO)) - f);
    }
    if (k === 0) return f - s * (f - R);
    return k * LN2HI - ((s * (f - R) - k * LN2LO) - f);
  }

  // same steps as V8 Math.hypot (two arguments), scale by the larger value, then sum and take the square root
  function hypot(a, b) {
    a = Math.abs(a); b = Math.abs(b);
    if (a === Infinity || b === Infinity) return Infinity;
    if (a !== a || b !== b) return NaN;
    const mx = a > b ? a : b;
    if (mx === 0) return 0;
    const n1 = a / mx, n2 = b / mx;
    return Math.sqrt(n1 * n1 + n2 * n2) * mx;
  }

  return { exp, log, hypot };
}
const FPMATH = fpmathFactory();
if (typeof module !== 'undefined') module.exports = FPMATH;
