"""
browser_report.py, open the interactive page in real Safari, Chrome and Edge and collect the page's self-check results
============================
Starts a small server that listens on localhost only and serves the web/ directory, then opens index.html with ?report=<address>.
After loading, the page runs its self-check automatically (12 scenes, staying put and both plans at their stored spots, compared bit for bit with the Python reference values) and POSTs the result back. This script prints it and writes <output dir>/report_<browser>.json.
It uses http instead of file:// because the open command treats a question-mark parameter after a file:// URL as part of the path. The file:// path opened by double-click is checked by hand.
Safari opens a background tab with open -g, so no Safari setting needs to change. safari-file uses AppleScript to make Safari open the file:// page (the path of a double-click). Chrome and Edge run headless from the command line with a temporary profile directory, so the user profile is not touched.
After the Safari test the tab stays open in Safari and the user closes it.

Input  web/index.html and web/data/
Output  terminal print, report_<browser>.json; exit code 1 if the self-check differs or the page has errors

Usage
  python tests/web/browser_report.py results/web_check safari safari-file chrome edge
"""
import http.server
import json
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WEB = str(ROOT / 'web')
CHROME = '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'
EDGE = '/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge'


class H(http.server.SimpleHTTPRequestHandler):
    result = None

    def __init__(self, *a, **k):
        super().__init__(*a, directory=WEB, **k)

    def log_message(self, *a):
        pass

    def do_POST(self):
        H.result = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.send_response(200); self.send_header('Content-Length', '0'); self.end_headers()


def main():
    out, names = Path(sys.argv[1]), sys.argv[2:]
    out.mkdir(parents=True, exist_ok=True)
    srv = http.server.ThreadingHTTPServer(('127.0.0.1', 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f'http://127.0.0.1:{srv.server_address[1]}/'
    bad = False
    for name in names:
        H.result = None
        url = f'{base}index.html?report={base}__report'
        with tempfile.TemporaryDirectory() as tmp:
            if name == 'safari':
                # Safari throttles or even suspends background tabs, so after opening, make it the current tab of its window (without bringing Safari to the front)
                subprocess.run(['open', '-g', '-a', 'Safari', url], check=True); pr = None
                time.sleep(1.5)
                subprocess.run(['osascript', '-e', 'tell application "Safari" to repeat with w in windows\nrepeat with t in tabs of w\nif URL of t contains "report=http" then set current tab of w to t\nend repeat\nend repeat'], capture_output=True)
            elif name == 'safari-file':
                # The double-click path. With a question-mark parameter on file://, the open command treats it as a file name, so use AppleScript open location (does not take the foreground)
                furl = (ROOT / 'web' / 'index.html').resolve().as_uri() + f'?report={base}__report'
                subprocess.run(['osascript', '-e', f'tell application "Safari" to open location "{furl}"'], check=True); pr = None
            else:
                pr = subprocess.Popen([CHROME if name == 'chrome' else EDGE, '--headless=new', '--enable-unsafe-swiftshader',
                                       f'--user-data-dir={tmp}', '--no-first-run', url], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            t0 = time.time()
            title = None
            limit = 900 if name.startswith("safari") else 240
            while H.result is None and time.time() - t0 < limit:
                time.sleep(0.5)
                if name == 'safari-file' and int(time.time() - t0) % 3 == 0:
                    # A file:// page may be unable to send requests, so read the Safari tab title instead (the page writes the result in the title)
                    q = subprocess.run(['osascript', '-e', 'tell application "Safari" to get name of every tab of every window'], capture_output=True, text=True)
                    for tname in q.stdout.split(', '):
                        if '· check ' in tname or '· report failed' in tname:
                            title = tname.strip(); break
                    if title:
                        break
            if pr is not None:
                pr.terminate(); time.sleep(0.5)
        r = H.result
        if r is None and title:
            print(f'{name}: the page cannot send requests, read from the tab title  {title}', flush=True)
            (out / f'report_{name}.txt').write_text(title)
            m = re.search(r'· check (\d+)/(\d+)', title)
            bad |= (not m or m.group(1) != m.group(2)) or ('parity ok' not in title) or ('errors 0' not in title)
            continue
        if r is None:
            print(f'{name}: no result within {limit} s', flush=True); bad = True; continue
        r['browser'] = name; r.pop('out', None)
        (out / f'report_{name}.json').write_text(json.dumps(r, indent=1, ensure_ascii=False))
        ok = r['ok'] == r['n'] == r['total'] and r['parity']['ok'] and not r['errors']
        bad |= not ok
        print(json.dumps(dict(browser=name, selfcheck=f"{r['ok']}/{r['total']}", parity=r['parity']['ok'], three=r['three'], errors=r['errors'], sec=r['sec'], ua=r['ua']), ensure_ascii=False), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
