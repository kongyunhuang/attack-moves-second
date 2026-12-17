"""
browser_probe.py, measure in real browsers whether Math.exp, Math.log and Math.hypot agree bit for bit with node and with the page's own fpmath.js
============================
Starts a small server that listens on localhost only and serves one probe page. The page computes Math.exp,
Math.log, Math.hypot and FPMATH.exp, FPMATH.log, FPMATH.hypot on the same pseudo-random inputs as
gen_fpmath.js and POSTs the results back. Here they are compared with fpmath_v8.bin (computed by node) and
fpmath_pure.bin (computed by running fpmath.js in node), and the number of last-digit differences is printed
for each function. The browser is chosen by argument. chrome and edge run headless from the command line with
a temporary profile directory, so the user profile is not touched. safari opens a background tab with
open -g (no Safari setting needs to change). webkit uses the WebKit bundled with Playwright.
The webkit, pw-chromium and firefox modes need playwright (pip install playwright, then python -m playwright install).
They run it with the Python given in the environment variable PW_PYTHON (default, the current interpreter).

Input  <dir>/fpmath_v8.bin (from gen_fpmath.js), web/js/fpmath.js
Output  terminal print, <dir>/probe_<browser>.json

Usage
  node tests/parity/gen_fpmath.js OUT && node tests/parity/gen_fpmath_pure.js OUT
  python tests/parity/browser_probe.py OUT chrome safari
"""
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FP_JS = HERE.parent.parent / 'web' / 'js' / 'fpmath.js'
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
EDGE = '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'
PW_PY = os.environ.get('PW_PYTHON', sys.executable)

PAGE = """<!doctype html><meta charset=utf-8><title>fp probe</title><body><pre id=o>running</pre>
<script src="/fpmath.js"></script><script>
const N = 2000000, buf = new Float64Array(N * 9);
let s = 12345;
const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 2147483648; };
const t0 = performance.now();
for (let i = 0; i < N; i++) {
  const a = (rnd() - 0.5) * 120, b = (rnd() - 0.5) * 80;
  const e = i % 4 === 0 ? (rnd() - 0.5) * 1600 : (rnd() - 0.5) * 60;
  const l = rnd() * 0.998 + 0.001, q = l / (1 - l);
  const k = i * 9;
  buf[k] = a; buf[k + 1] = b; buf[k + 2] = e; buf[k + 3] = q;
  buf[k + 4] = Math.hypot(a, b); buf[k + 5] = Math.exp(e); buf[k + 6] = Math.log(q);
  buf[k + 7] = FPMATH.exp(e); buf[k + 8] = FPMATH.log(q);
}
fetch('/result?ms=' + Math.round(performance.now() - t0) + '&ua=' + encodeURIComponent(navigator.userAgent), { method: 'POST', body: buf.buffer })
  .then(() => { document.getElementById('o').textContent = 'done'; });
</script>"""


class H(http.server.BaseHTTPRequestHandler):
    result = None

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith('/fpmath.js'):
            b, t = FP_JS.read_bytes(), 'text/javascript'
        else:
            b, t = PAGE.encode(), 'text/html'
        self.send_response(200); self.send_header('Content-Type', t); self.send_header('Content-Length', str(len(b))); self.end_headers()
        self.wfile.write(b)

    def do_POST(self):
        n = int(self.headers['Content-Length'])
        H.result = (self.path, self.rfile.read(n))
        self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()


def launch(name, url, tmp):
    if name in ('chrome', 'edge'):
        exe = CHROME if name == 'chrome' else EDGE
        return subprocess.Popen([exe, '--headless=new', '--disable-gpu', f'--user-data-dir={tmp}', '--no-first-run', url],
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if name == 'safari':
        subprocess.run(['open', '-g', '-a', 'Safari', url], check=True)
        return None
    if name in ('webkit', 'pw-chromium', 'firefox'):
        kind = 'chromium' if name == 'pw-chromium' else name
        code = ('from playwright.sync_api import sync_playwright\nimport time\nwith sync_playwright() as p:\n'
                f'  b = p.{kind}.launch(); g = b.new_page(); g.goto({url!r}); g.wait_for_selector("text=done", timeout=120000); b.close()\n')
        return subprocess.Popen([PW_PY, '-c', code], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    raise SystemExit(f'unknown browser {name}')


def compare(outdir, name, path, raw):
    d = np.frombuffer(raw).reshape(-1, 9)
    v8 = np.fromfile(Path(outdir) / 'fpmath_v8.bin').reshape(-1, 7)
    pure = np.fromfile(Path(outdir) / 'fpmath_pure.bin').reshape(-1, 3)   # hypot exp log, from running fpmath.js in node
    same = lambda x, y: (x == y) | (np.isnan(x) & np.isnan(y))
    assert (d[:, 0] == v8[:, 0]).all() and (d[:, 2] == v8[:, 3]).all() and (d[:, 3] == v8[:, 5]).all(), 'inputs differ from gen_fpmath.js'
    q = {k: v[0] for k, v in __import__('urllib.parse').parse.parse_qs(path.split('?', 1)[1]).items()}
    r = dict(browser=name, ua=q.get('ua'), ms=int(q.get('ms', 0)), n=len(d),
             math_vs_node={'hypot': int((~same(d[:, 4], v8[:, 2])).sum()), 'exp': int((~same(d[:, 5], v8[:, 4])).sum()), 'log': int((~same(d[:, 6], v8[:, 6])).sum())},
             math_vs_fpmath_js={'exp': int((~same(d[:, 5], pure[:, 1])).sum()), 'log': int((~same(d[:, 6], pure[:, 2])).sum()), 'hypot': int((~same(d[:, 4], pure[:, 0])).sum())},
             fpmath_js_vs_node={'exp': int((~same(d[:, 7], pure[:, 1])).sum()), 'log': int((~same(d[:, 8], pure[:, 2])).sum())})
    (Path(outdir) / f'probe_{name}.json').write_text(json.dumps(r, indent=1, ensure_ascii=False))
    print(json.dumps(r, ensure_ascii=False), flush=True)


def main():
    outdir, names = sys.argv[1], sys.argv[2:]
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f'http://127.0.0.1:{srv.server_address[1]}/'
    for name in names:
        H.result = None
        with tempfile.TemporaryDirectory() as tmp:
            pr = launch(name, url, tmp)
            t0 = time.time()
            while H.result is None and time.time() - t0 < 180:
                time.sleep(0.2)
            if pr is not None:
                pr.terminate()
                time.sleep(0.5)
        if H.result is None:
            print(f'{name} sent no result within 180 s', flush=True)
            continue
        compare(outdir, name, *H.result)


if __name__ == '__main__':
    main()
