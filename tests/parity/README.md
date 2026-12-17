# Parity with the JavaScript implementation

The interactive page computes the same model in JavaScript. These scripts check that `acup` returns the same numbers, bit for bit.

| Script | What it checks |
| --- | --- |
| `gen_fpmath.js` + `check_fpmath.py` | `acup.fpmath.js_exp`, `js_log`, `js_hypot` against V8's `Math.exp`, `Math.log`, `Math.hypot` on 2,000,000 inputs |
| `js_reference.js options` + `compare.py options` | danger D and every passing option (success probability, threat, distance, forward progress) for all passes |
| `js_reference.js joint` + `compare.py joint` | joint static optimum, attackers' best response and joint robust optimum, values and positions |
| `js_reference.js single` + `compare.py single` | the single-defender analysis of the interactive page (`solveSingle` in `web/js/engine.js`) |
| `check_c1c_artifact.py` | per-pass results and summary of the JavaScript version of the analysis, stored at 5 decimals (its output files are not part of the repository) |
| `gen_fpmath_pure.js` + `check_fpmath_pure.py` | `acup.fpmath` pure mode (`ACUP_FPMATH=pure`) against the page's own `web/js/fpmath.js` on the same 2,000,000 inputs |
| `browser_probe.py` | real browsers (Chrome, Edge, Safari) against Node: `Math.exp`, `Math.log`, `Math.hypot` and `fpmath.js` |
| `../web/browser_report.py`, `../web/headless_check.py` | the page itself in real browsers and in headless Chromium: self-check of 12 scenes, six values each, console errors, screenshots |

The pass criterion is a maximum absolute difference of 1e-6 for every value and exact equality for every position and player id. With Node.js v25.3.0 on Apple silicon, every value and position is bit-identical, with numpy 1.26 and numpy 2.2. `js_reference.js` runs the page's engine (`web/js/engine.js`); with `ACUP_JS_MATH=pure` it uses `fpmath.js` and is compared against Python in pure mode, which is what the page does in the browser.

```bash
node tests/parity/gen_fpmath.js OUT && python tests/parity/check_fpmath.py OUT
node tests/parity/gen_fpmath_pure.js OUT && python tests/parity/check_fpmath_pure.py OUT
node tests/parity/js_reference.js options results/passes.jsonl OUT/js_options.jsonl
python tests/parity/compare.py options results/passes.jsonl OUT/js_options.jsonl
node tests/parity/js_reference.js joint results/passes.jsonl OUT/js_joint.jsonl 13 2 -
python tests/parity/compare.py joint results/passes.jsonl OUT/js_joint.jsonl 4
ACUP_JS_MATH=pure node tests/parity/js_reference.js joint results/passes.jsonl OUT/js_joint_pure.jsonl 13 2 -
ACUP_FPMATH=pure python tests/parity/compare.py joint results/passes.jsonl OUT/js_joint_pure.jsonl 4
```

Run Python commands after `pip install -e .`.
