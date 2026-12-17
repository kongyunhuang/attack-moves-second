"""
check_fpmath.py, bit-for-bit check of acup.fpmath against V8 for exp, log and hypot
============================
Reads the samples written by gen_fpmath.js and recomputes them with acup.fpmath (compiled by numba).
It counts the values that differ from V8, and also reports the count for the system libm (the math module)
as a comparison. The check passes only if acup.fpmath has 0 differences.

Input  <dir>/fpmath_v8.bin
Output  terminal print; exit code 1 on failure

Usage
  node tests/parity/gen_fpmath.js /tmp/x && python tests/parity/check_fpmath.py /tmp/x
"""
import math
import sys
from pathlib import Path

import numpy as np
from numba import njit

from acup.fpmath import js_exp, js_hypot, js_log

d = np.fromfile(Path(sys.argv[1] if len(sys.argv) > 1 else '.') / 'fpmath_v8.bin').reshape(-1, 7)
a, b, h, e, ex, q, lg = (np.ascontiguousarray(d[:, k]) for k in range(7))


@njit(cache=True)
def run(a, b, e, q):
    n = a.shape[0]
    H = np.empty(n); X = np.empty(n); L = np.empty(n)
    for i in range(n):
        H[i] = js_hypot(a[i], b[i]); X[i] = js_exp(e[i]); L[i] = js_log(q[i])
    return H, X, L


def same(x, y):
    return (x == y) | (np.isnan(x) & np.isnan(y))


H, X, L = run(a, b, e, q)
bad = {'hypot': int((~same(H, h)).sum()), 'exp': int((~same(X, ex)).sum()), 'log': int((~same(L, lg)).sum())}
print(f'acup.fpmath  differs from V8 in {bad} of {len(a)} samples')
m = 200000
lib = {'hypot': sum(math.hypot(a[i], b[i]) != h[i] for i in range(m)),
       'exp': sum(not same(np.float64(math.exp(e[i]) if e[i] < 709 else math.inf), ex[i]) for i in range(m)),
       'log': sum(math.log(q[i]) != lg[i] for i in range(m))}
print(f'system libm for comparison  differs from V8 in {lib} of the first {m} samples')
sys.exit(0 if sum(bad.values()) == 0 else 1)
