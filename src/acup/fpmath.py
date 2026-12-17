"""
fpmath.py, exp, log and hypot that are bit-identical to JavaScript (V8 engine)
============================
The web page computes the same model in the browser. For Python and JavaScript to give exactly the same
numbers, the three basic functions must behave like V8. V8's Math.exp and Math.log are C++ ports of fdlibm
(e_exp.c and e_log.c of FreeBSD msun). On Apple silicon clang compiles them with the default
-ffp-contract=on, so a*b+c in one expression is fused into one fma with a single rounding. Math.hypot
normalises by the maximum and then uses Kahan summation. The system libm exp and log differ from V8 in the
last bit for about 1% to 9% of inputs, and hypot for about 36%. This module rewrites them with the same
steps and the same fma positions (fma is LLVM llvm.fma.f64, one rounding) and is only called after numba
compilation.
tests/parity/check_fpmath.py checks two million inputs generated with node, bit by bit. The checking
environment is node v25.3.0 on Apple silicon.
JavaScript engines on other platforms and in browsers may not use the same compile options. Chrome and
Safari were measured to differ from node (tests/parity/browser_probe.py).
Pure mode (environment variable ACUP_FPMATH=pure, off by default) is for matching against the web page.
The same fdlibm formulas are written with plain add, subtract, multiply and divide and no fma. They are
bit-identical to web/js/fpmath.js shipped with the page, which gives the same result in every browser
(tests/parity/check_fpmath_pure.py).
In pure mode the numba cache goes to a separate directory, because the numba cache only looks at the
timestamp of the file that holds the function and cannot tell which exp was called.

Input  float64; environment variable ACUP_FPMATH (v8 or pure, default v8)
Output  float64

Usage
  from acup.fpmath import js_exp, js_log, js_hypot     # only inside numba-compiled functions or called directly
  ACUP_FPMATH=pure PYTHONPATH=src python -m acup.engine ...
"""
import math
import os
from pathlib import Path

import numba

from llvmlite import ir
from numba import njit
from numba.core import cgutils, types
from numba.extending import intrinsic

MODE = os.environ.get('ACUP_FPMATH', 'v8')
if MODE == 'pure':          # must be set before any @njit(cache=True)
    numba.config.CACHE_DIR = str(Path(numba.config.CACHE_DIR or Path(__file__).resolve().parent / '__pycache__') / 'numba_pure')
elif MODE != 'v8':
    raise ValueError(f'ACUP_FPMATH must be v8 or pure, got {MODE}')


@intrinsic
def fma(typingctx, a, b, c):
    """a * b + c with a single rounding."""
    sig = types.float64(types.float64, types.float64, types.float64)

    def codegen(context, builder, signature, args):
        d = ir.DoubleType()
        fn = cgutils.get_or_insert_function(builder.module, ir.FunctionType(d, [d, d, d]), 'llvm.fma.f64')
        return builder.call(fn, args)
    return sig, codegen


# constants of fdlibm e_exp.c
_O_THRESHOLD = 7.09782712893383973096e+02
_U_THRESHOLD = -7.45133219101941108420e+02
_LN2HI = 6.93147180369123816490e-01
_LN2LO = 1.90821492927058770002e-10
_INVLN2 = 1.44269504088896338700e+00
_P1 = 1.66666666666666019037e-01
_P2 = -2.77777777770155933842e-03
_P3 = 6.61375632143793436117e-05
_P4 = -1.65339022054652515390e-06
_P5 = 4.13813679705723846039e-08
_E = 2.718281828459045
_HUGE = 1.0e+300
_TWOM1000 = 9.33263618503218878990e-302
_TWO1023 = 8.988465674311579539e307
# The original code compares the high 32 bits of |x| with a threshold. This is the same as comparing |x| with the floats below.
_HX_OVER = 709.7822265625            # high word 0x40862E42
_HX_HALF_LN2 = 0.3465735912322998    # high word 0x3FD62E43, i.e. hx > 0x3FD62E42
_HX_1P5_LN2 = 1.0397205352783203     # high word 0x3FF0A2B2
_HX_TINY = 3.725290298461914e-09     # high word 0x3E300000

# constants of fdlibm e_log.c
_LG1 = 6.666666666666735130e-01
_LG2 = 3.999999999940941908e-01
_LG3 = 2.857142874366239149e-01
_LG4 = 2.222219843214978396e-01
_LG5 = 1.818357216161805012e-01
_LG6 = 1.531383769920937332e-01
_LG7 = 1.479819860511658591e-01


@njit(cache=True)
def js_exp(x):
    if x != x:
        return x + x
    ax = abs(x)
    xsb = 1 if x < 0.0 else 0
    if ax >= _HX_OVER:
        if ax == math.inf:
            return 0.0 if xsb else x
        if x > _O_THRESHOLD:
            return math.inf
        if x < _U_THRESHOLD:
            return 0.0
    hi = 0.0
    lo = 0.0
    k = 0
    if ax >= _HX_HALF_LN2:
        if ax < _HX_1P5_LN2:
            if x == 1.0:
                return _E
            if xsb:
                hi = x + _LN2HI
                lo = -_LN2LO
                k = -1
            else:
                hi = x - _LN2HI
                lo = _LN2LO
                k = 1
        else:
            k = int(fma(_INVLN2, x, -0.5 if xsb else 0.5))
            t = float(k)
            hi = fma(-t, _LN2HI, x)
            lo = t * _LN2LO
        x = hi - lo
    elif ax < _HX_TINY:
        if _HUGE + x > 1.0:
            return 1.0 + x
    t = x * x
    c = fma(-t, fma(t, fma(t, fma(t, fma(t, _P5, _P4), _P3), _P2), _P1), x)
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    if k >= -1021:
        if k == 1024:
            return y * 2.0 * _TWO1023
        return y * math.ldexp(1.0, k)
    return y * math.ldexp(1.0, k + 1000) * _TWOM1000


@njit(cache=True)
def js_log(x):
    # Only positive normal numbers are handled (log arguments in the model lie between 1e-3 and 1e3). Everything else goes to math.log.
    if not (x >= 2.2250738585072014e-308) or x == math.inf:
        return math.log(x)
    m, e = math.frexp(x)                 # x = m * 2**e, m in [0.5, 1)
    k = e - 1
    xn = m * 2.0                         # 1.f, in [1, 2)
    hx = int((xn - 1.0) * 1048576.0)     # high 20 bits of the mantissa, i.e. hx & 0xfffff of the original code
    if (hx + 0x95f64) & 0x100000:        # when 1.f is at least about sqrt(2), use 0.5 * 1.f instead
        xn = m
        k += 1
    f = xn - 1.0
    if (0x000fffff & (2 + hx)) < 3:
        if f == 0.0:
            if k == 0:
                return 0.0
            dk = float(k)
            return fma(dk, _LN2HI, dk * _LN2LO)
        R = f * f * fma(-0.33333333333333333, f, 0.5)
        if k == 0:
            return f - R
        dk = float(k)
        return fma(dk, _LN2HI, -(fma(-dk, _LN2LO, R) - f))
    s = f / (2.0 + f)
    dk = float(k)
    z = s * s
    i = hx - 0x6147a
    w = z * z
    j = 0x6b851 - hx
    t1 = w * fma(w, fma(w, _LG6, _LG4), _LG2)
    t2 = z * fma(w, fma(w, fma(w, _LG7, _LG5), _LG3), _LG1)
    i |= j
    R = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - fma(-s, hfsq + R, hfsq)
        return fma(dk, _LN2HI, -((hfsq - fma(s, hfsq + R, dk * _LN2LO)) - f))
    if k == 0:
        return fma(-s, f - R, f)
    return fma(dk, _LN2HI, -(fma(s, f - R, -(dk * _LN2LO)) - f))


@njit(cache=True)
def js_hypot(a, b):
    # V8 Math.hypot (two arguments), normalise by the maximum and then Kahan summation. The compensation of the first term is always 0.
    a = abs(a)
    b = abs(b)
    if a == math.inf or b == math.inf:
        return math.inf
    if a != a or b != b:
        return math.nan
    mx = 0.0
    if a > mx:
        mx = a
    if b > mx:
        mx = b
    if mx == 0.0:
        return 0.0
    n = a / mx
    sm = n * n
    n = b / mx
    return math.sqrt(sm + n * n) * mx


@njit(cache=True)
def pure_exp(x):
    # original fdlibm e_exp.c formula with only add, subtract, multiply and divide, same steps as exp in web/js/fpmath.js
    if x != x:
        return x + x
    ax = abs(x)
    xsb = 1 if x < 0.0 else 0
    if ax >= _HX_OVER:
        if ax == math.inf:
            return 0.0 if xsb else x
        if x > _O_THRESHOLD:
            return math.inf
        if x < _U_THRESHOLD:
            return 0.0
    hi = 0.0
    lo = 0.0
    k = 0
    if ax >= _HX_HALF_LN2:
        if ax < _HX_1P5_LN2:
            if x == 1.0:
                return _E
            if xsb:
                hi = x + _LN2HI
                lo = -_LN2LO
                k = -1
            else:
                hi = x - _LN2HI
                lo = _LN2LO
                k = 1
        else:
            k = int(_INVLN2 * x + (-0.5 if xsb else 0.5))
            t = float(k)
            hi = x - t * _LN2HI
            lo = t * _LN2LO
        x = hi - lo
    elif ax < _HX_TINY:
        if _HUGE + x > 1.0:
            return 1.0 + x
    t = x * x
    c = x - t * (_P1 + t * (_P2 + t * (_P3 + t * (_P4 + t * _P5))))
    if k == 0:
        return 1.0 - ((x * c) / (c - 2.0) - x)
    y = 1.0 - ((lo - (x * c) / (2.0 - c)) - hi)
    if k >= -1021:
        if k == 1024:
            return y * 2.0 * _TWO1023
        return y * math.ldexp(1.0, k)
    return y * math.ldexp(1.0, k + 1000) * _TWOM1000


@njit(cache=True)
def pure_log(x):
    # original fdlibm e_log.c formula, same steps as log in web/js/fpmath.js. Only positive normal numbers are handled, everything else goes to math.log (not needed by the model).
    if not (x >= 2.2250738585072014e-308) or x == math.inf:
        return math.log(x)
    m, e = math.frexp(x)
    k = e - 1
    xn = m * 2.0
    hx = int((xn - 1.0) * 1048576.0)
    if (hx + 0x95f64) & 0x100000:
        xn = m
        k += 1
    f = xn - 1.0
    dk = float(k)
    if (0x000fffff & (2 + hx)) < 3:
        if f == 0.0:
            if k == 0:
                return 0.0
            return dk * _LN2HI + dk * _LN2LO
        R = f * f * (0.5 - 0.33333333333333333 * f)
        if k == 0:
            return f - R
        return dk * _LN2HI - ((R - dk * _LN2LO) - f)
    s = f / (2.0 + f)
    z = s * s
    i = hx - 0x6147a
    w = z * z
    j = 0x6b851 - hx
    t1 = w * (_LG2 + w * (_LG4 + w * _LG6))
    t2 = z * (_LG1 + w * (_LG3 + w * (_LG5 + w * _LG7)))
    i |= j
    R = t2 + t1
    if i > 0:
        hfsq = 0.5 * f * f
        if k == 0:
            return f - (hfsq - s * (hfsq + R))
        return dk * _LN2HI - ((hfsq - (s * (hfsq + R) + dk * _LN2LO)) - f)
    if k == 0:
        return f - s * (f - R)
    return dk * _LN2HI - ((s * (f - R) - dk * _LN2LO) - f)


if MODE == 'pure':
    js_exp = pure_exp
    js_log = pure_log
