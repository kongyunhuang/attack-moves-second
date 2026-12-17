"""
check_fpmath_pure.py, bit-for-bit check of pure_exp, pure_log and js_hypot in acup.fpmath against web/js/fpmath.js
============================
Reads the samples written by gen_fpmath_pure.js (hypot, exp and log computed by running fpmath.js in node)
and the inputs written by gen_fpmath.js. It recomputes them with the numba-compiled pure_exp, pure_log and
js_hypot and counts the values that differ. The check passes only if all counts are 0.

Input  <dir>/fpmath_v8.bin, <dir>/fpmath_pure.bin
Output  terminal print; exit code 1 on failure

Usage
  node tests/parity/gen_fpmath.js OUT && node tests/parity/gen_fpmath_pure.js OUT && PYTHONPATH=src python tests/parity/check_fpmath_pure.py OUT
"""
import sys
from pathlib import Path

import numpy as np
from numba import njit

from acup.fpmath import js_hypot, pure_exp, pure_log

D = Path(sys.argv[1] if len(sys.argv) > 1 else '.')
d = np.fromfile(D / 'fpmath_v8.bin').reshape(-1, 7)
ref = np.fromfile(D / 'fpmath_pure.bin').reshape(-1, 3)
a, b, e, q = (np.ascontiguousarray(d[:, k]) for k in (0, 1, 3, 5))


@njit
def run(a, b, e, q):
    n = a.shape[0]
    H = np.empty(n); X = np.empty(n); L = np.empty(n)
    for i in range(n):
        H[i] = js_hypot(a[i], b[i]); X[i] = pure_exp(e[i]); L[i] = pure_log(q[i])
    return H, X, L


def same(x, y):
    return (x == y) | (np.isnan(x) & np.isnan(y))


H, X, L = run(a, b, e, q)
bad = {'hypot': int((~same(H, ref[:, 0])).sum()), 'exp': int((~same(X, ref[:, 1])).sum()), 'log': int((~same(L, ref[:, 2])).sum())}
print(f'pure mode, mismatches against web/js/fpmath.js in {len(a)} samples  {bad}')
print(f"pure vs V8 versions differ  exp {int((~same(X, d[:, 4])).sum())}  log {int((~same(L, d[:, 6])).sum())}")
sys.exit(0 if sum(bad.values()) == 0 else 1)
