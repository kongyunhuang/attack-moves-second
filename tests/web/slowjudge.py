"""
slowjudge.py, helpers for testing the page with a slow judge
============================
The page judges a visitor's spot in a Web Worker when it is served over HTTP (browsers refuse workers on file://). serve() starts
a local HTTP server for web/ in a background thread, and slow_worker() makes the worker wait before every answer, by rewriting
js/worker.js as the browser receives it, so a test can check that the page waits for the judge instead of recording the quick
reply. Works in Chromium, WebKit and Firefox (Playwright's route, no DevTools protocol needed).

Input   the web/ folder of the repository
Output  a base URL (http://127.0.0.1:<port>/) and a route on the browser context

Usage
  from slowjudge import serve, slow_worker
  base, srv = serve(ROOT / 'web'); slow_worker(context, 9000); page.goto(base + 'index.html?round=1'); ...; srv.shutdown()
"""
import functools
import threading
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class _Quiet(SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


def serve(web):
    """A local HTTP server for the page, on a free port, in a daemon thread."""
    srv = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(_Quiet, directory=str(web)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f'http://127.0.0.1:{srv.server_address[1]}/', srv


def slow_worker(context, delay_ms, web=None):
    """Every answer of js/worker.js is held back by delay_ms of busy waiting inside the worker."""
    src = Path(web or Path(__file__).resolve().parents[2] / 'web') / 'js' / 'worker.js'
    body = ("const __post = self.postMessage.bind(self);\n"
            f"self.postMessage = m => {{ const t = Date.now() + {int(delay_ms)}; while (Date.now() < t) {{}} __post(m); }};\n") + src.read_text()
    context.route('**/js/worker.js', lambda route: route.fulfill(status=200, content_type='application/javascript', body=body))
