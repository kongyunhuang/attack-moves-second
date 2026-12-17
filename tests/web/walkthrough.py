"""
walkthrough.py, walk through every operation a user would do in headless Chromium, with an assertion and a screenshot at each step
============================
Needs playwright (pip install playwright, then python -m playwright install).
Opens web/index.html (file://) and operates in the order below. Each step checks the console and page errors, and key numbers are checked against the Python results.
  1 the default scene loads, the badge is green, the six numbers of the matrix equal res, the scene time equals the clock of the release frame
  2 move to S, move to R; after the animation the big number equals BR_S, BR_R; the stage caption bar and the matrix highlight correspond; visible timeline labels do not overlap; switch off "attack responds", move to R again, and the big number equals D_R
  3 click one defender (a real click on the canvas); the table appears and the sum of contributions equals D; "Only him" computes the single-defender result; move to the single defender's R
  4 drag one defender with the mouse; after release the attackers react, the big number changes, and it equals the judged value (ENGINE.judgeReply) in the browser
  5 the reach slider (how far the attackers can move) reads the stored values at each radius; back at 3.5 m the Python numbers
  6 play the clip to its end; the clock advances, the status text changes, the live danger is a finite number; space bar and left and right keys
  7 change category and match (including attacks from right to left, a 104 m pitch, a start of half, R equal to S, scenes with poses); the badge is green in every scene
  8 five 3D cameras, playback, click a player in 3D to select, the skeleton is visible in a pose scene; the top bar is not crowded at 1280 and 1024 width
  9 phone width; the page does not overflow horizontally; the camera drop-down, the back-to-pass icon and the scene drawer really open inside the screen
  2b for four scenes and all three setups, switching the attack off and on again gives the numbers in the chart, and the headline follows the state
  10 the simple first screen (default, without full=1), at most nine things to click, the five captions of the opening comparison, More and Simple
  11 the play (default first screen): the spotlight guide walked with a real mouse in three languages (tests/web/coach_walk.py), the task, one drag, the four results equal Python, a verdict, the address opens a step, next moment, All controls
Every message the page pops up (the toast) is recorded; opening the default scene and the simple board must show none, a bad address only
the no-such-match message.
Screenshots go to <output dir>/walk_*.png and the report to walkthrough.json.

Input  web/index.html and web/data/
Output  screenshots, walkthrough.json; exit code 1 if any assertion fails or any error occurs

Usage
  python tests/web/walkthrough.py results/web_check [chromium|webkit|firefox]
  WALK_TIMEOUT=2400 (seconds, the default) stops the whole walk past that time, with the last step done
"""
import json
import math
import re
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
BASE = (ROOT / 'web' / 'index.html').resolve().as_uri()
URL = BASE + '?view=board&nodemo=1&full=1'
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/web_check'); OUT.mkdir(parents=True, exist_ok=True)
KIND = sys.argv[2] if len(sys.argv) > 2 else 'chromium'
PREFIX = '' if KIND == 'chromium' else KIND + '_'
rep = dict(steps=[], errors=[], shots=[])
fails = []


def step(name, ok, detail=''):
    rep['steps'].append(dict(step=name, ok=bool(ok), detail=str(detail)[:300]))
    if not ok:
        fails.append(f'{name}: {detail}')
    print(('ok   ' if ok else 'FAIL ') + name + ('' if ok else f'  {detail}'), flush=True)


# every toast the page shows is recorded in window.__toasts, so a message that comes and goes between two checks is not missed
TOAST_HOOK = '''document.addEventListener('DOMContentLoaded', () => { window.__toasts = []; const t = document.getElementById('toast');
  if (t) new MutationObserver(() => { if (t.classList.contains('show') && t.textContent) window.__toasts.push(t.textContent); }).observe(t, { attributes: true, childList: true, characterData: true, subtree: true }); });'''


def toasts(pg):
    return sorted(set(pg.evaluate('window.__toasts || []')))


def shot(pg, name):
    p = OUT / f'walk_{PREFIX}{name}.png'; pg.screenshot(path=str(p)); rep['shots'].append(p.name)


def ev(pg, js):
    return pg.evaluate(js)


def wait_anim(pg):
    try:
        # the judge of a visitor's own set-up arrives a moment after the quick reply (Worker, or a frame later on file://)
        # and until the next frame has drawn the board and the panel, so a slow machine does not read the number of the frame before
        pg.wait_for_function('!window.__acup.st.anim && !window.__acup.st.pending && !window.__acup.st.refining && !(window.__acup.st.mine && window.__acup.st.mine.refining)', timeout=20000)
        pg.wait_for_function('!window.__acup.st.dirty && !window.__acup.st.panelDirty && !window.__acup.counting', timeout=20000); pg.wait_for_timeout(150)
    except Exception:
        LAST['err'] = pg.evaluate('window.__acup.lastError'); raise


def big(pg):
    pg.wait_for_function('!window.__acup.counting', timeout=5000)      # read after the big number has finished counting
    return float(ev(pg, 'document.getElementById("bigD").textContent').rstrip('%').replace(',', '.')) / 100   # Spanish writes a decimal comma


def res(pg):
    return ev(pg, '(() => { const r = window.__acup.st.live || window.__acup.st.pass.res; return { D0: r.D0, BR0: r.BR0, D_S: r.D_S, BR_S: r.BR_S, BR_R: r.BR_R, D_R: r.D_R, defs: r.defs.map(d => d.id), R_is_S: !!r.R_is_S, by_radius: r.by_radius, radii: r.radii }; })()')


def open_disc(pg, did):
    ev(pg, f'(() => {{ window.__acup.openNotes(); const d = document.getElementById("{did}"); if (!d.open) d.open = true; }})()'); pg.wait_for_timeout(280)


def close_notes(pg):
    ev(pg, 'window.__acup.closeNotes()'); pg.wait_for_timeout(240)


def px(pg, pid):
    return ev(pg, f'(() => {{ const a = window.__acup, p = a.current.players.get({pid}); const q = a.toPx(p.x, p.y); const r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')


def _watchdog_start():
    """A limit on the whole walk (WALK_TIMEOUT seconds, 2400 by default; a clean run with the guide's walks in three languages takes about 27 minutes on an Apple M4). Past it
    the last step done is printed and the script stops its own child processes (the Playwright driver and its browser) and exits,
    so a step that hangs (a busy machine under the throttled CPU of step 12, 1 December) does not keep the browser burning."""
    import os, subprocess, threading
    limit = int(os.environ.get('WALK_TIMEOUT', '2400'))
    def kids(pid):
        out = subprocess.run(['pgrep', '-P', str(pid)], capture_output=True, text=True).stdout.split()
        return out + [g for c in out for g in kids(int(c))]
    def fire():
        last = rep['steps'][-1]['step'] if rep['steps'] else 'none'
        print(f'ABORT the walk passed {limit} s; last step done: {last}; {sum(q["ok"] for q in rep["steps"])}/{len(rep["steps"])} steps passed so far', flush=True)
        for c in reversed(kids(os.getpid())):
            subprocess.run(['kill', '-9', c], capture_output=True)
        os._exit(3)
    t = threading.Timer(limit, fire); t.daemon = True; t.start()


def main():
    _watchdog_start()
    try:
        run()
    except Exception as e:
        print('ABORT', str(e).split('\n')[0], 'lastError', LAST.get('err'), 'page errors', rep['errors'][:3], flush=True)
        raise


LAST = {}


def run():
    with sync_playwright() as p:
        b = p.chromium.launch(args=['--enable-unsafe-swiftshader']) if KIND == 'chromium' else getattr(p, KIND).launch()
        pg = b.new_page(viewport=dict(width=1440, height=900))
        pg.on('console', lambda m: rep['errors'].append('console ' + m.text) if m.type == 'error' else None)
        pg.on('pageerror', lambda e: rep['errors'].append('page ' + str(e)))
        pg.add_init_script(TOAST_HOOK)
        pg.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}""")   # the main walk plays with the guide already seen; the guide has its own walk in step 11
        pg.goto(URL); pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg.wait_for_timeout(600)
        step('1 no message pops up when the default scene opens', toasts(pg) == [], toasts(pg))

        # 1 default scene
        pg.wait_for_function('window.__acup.st.parity', timeout=60000)   # the badge re-judges the stored set-ups after load (in a Worker, or on the main thread on file://)
        r = res(pg); par = ev(pg, 'window.__acup.st.parity')
        step('1 parity badge', par['ok'], par)
        nums = ev(pg, '["nD0","nDS","nDR","nBR0","nBRS","nBRR"].map(i => document.querySelector("#" + i + " .v").textContent)')
        step('1 matrix numbers', nums == [f"{r[k] * 100:.1f}%" for k in ('D0', 'D_S', 'D_R', 'BR0', 'BR_S', 'BR_R')], nums)
        ti = ev(pg, '[document.getElementById("sceneInfo").textContent.split(" ")[0], document.getElementById("clock").textContent]')
        step('1 scene time equals the clock at release', ti[0] == ti[1], ti)
        wait_anim(pg); wait_anim(pg)
        step('1 big equals BR0 (attack adjusts by default)', abs(big(pg) - r['BR0']) < 5e-4, (big(pg), r['BR0']))
        step('1 key defender preselected', ev(pg, 'window.__acup.st.sel') is not None, ev(pg, 'window.__acup.st.sel'))
        shot(pg, '01_default')

        # 2 move to S and R
        pg.click('#toS'); wait_anim(pg); wait_anim(pg)
        step('2 at S after reaction big = BR_S', abs(big(pg) - r['BR_S']) < 5e-4, (big(pg), r['BR_S']))
        shot(pg, '02_S')
        pg.click('#toR'); wait_anim(pg); wait_anim(pg)
        step('2 at R after reaction big = BR_R', abs(big(pg) - r['BR_R']) < 5e-4, (big(pg), r['BR_R']))
        cap = ev(pg, '[document.getElementById("stageCap").classList.contains("show"), document.querySelector("#stageCap b").textContent, document.querySelector("#stageCap span").textContent]')
        step('2 stage caption says robust plan, attack reacts', cap[0] and cap[1] == 'Robust plan' and cap[2] == 'attack reacts', cap)
        tl = []
        for sel in ('#toAct', '#toS', '#toR'):
            pg.click(sel); wait_anim(pg); tl.append(ev(pg, 'document.querySelector(".timeline").getBoundingClientRect().top'))
        step('2 transport bar stays put across the three plans', max(tl) - min(tl) < 1, tl)
        step('2 matrix highlights BR_R cell', ev(pg, '[...document.querySelectorAll("#nums .num.cur")].map(e => e.id)') == ['nBRR'])
        mk = ev(pg, '[...document.querySelectorAll(".mark:not(.dim)")].map(e => { const r = e.getBoundingClientRect(); return [r.left, r.right]; })')
        step('2 visible timeline labels do not overlap', all(mk[i][1] <= mk[j][0] + 1 or mk[j][1] <= mk[i][0] + 1 for i in range(len(mk)) for j in range(i + 1, len(mk))), mk)
        shot(pg, '02_R')
        pg.click('#reactOff'); wait_anim(pg)
        step('2 react off at R big = D_R', abs(big(pg) - r['D_R']) < 5e-4, (big(pg), r['D_R']))
        pg.click('#reactOn'); wait_anim(pg); wait_anim(pg)
        pg.click('#toAct'); wait_anim(pg); wait_anim(pg)
        step('2 back to actual with reaction big = BR0', abs(big(pg) - r['BR0']) < 5e-4, (big(pg), r['BR0']))
        pg.click('#toAct'); wait_anim(pg)

        # 2b switching the attack off and on again gives the chart's number for every setup
        dflt = ev(pg, 'window.__acup.D.index.defaults[0]')
        for m, e in ((2017461, '8_79'), (2006363, '8_612'), (1874553, '8_152'), (1927964, '8_953')):
            ev(pg, f'window.__acup.setMatch({m}, "{e}")'); pg.wait_for_function(f'window.__acup.st.ev === "{e}" && !!window.__acup.st.parity', timeout=60000)
            pg.wait_for_timeout(500); wait_anim(pg); wait_anim(pg)
            q = res(pg); bad = []
            for row, kf, kr, cell in (('#toAct', 'D0', 'BR0', 'nBR0'), ('#toS', 'D_S', 'BR_S', 'nBRS'), ('#toR', 'D_R', 'BR_R', 'nBRR')):
                pg.click(row); wait_anim(pg); wait_anim(pg)
                pg.click('#reactOff'); wait_anim(pg); b0 = big(pg)
                pg.click('#reactOn'); wait_anim(pg); wait_anim(pg); b1 = big(pg)
                txt = ev(pg, f'document.querySelector("#{cell} .v").textContent')
                if abs(b0 - q[kf]) >= 5e-4 or abs(b1 - q[kr]) >= 5e-4 or txt != f"{b1 * 100:.1f}%":
                    bad.append((row, b0, q[kf], b1, q[kr], txt))
            step(f'2b {m} {e} off then on gives the chart numbers for all three setups', not bad, bad)
            if (m, e) == (2017461, '8_79'):
                pg.click('#toS'); wait_anim(pg); wait_anim(pg)
                hl = ev(pg, 'document.getElementById("story").textContent')
                bf = q['BR_S'] > q['BR0'] + 1e-9   # whether the static plan backfires in this scene depends on the model (it stopped here with the lane term)
                step('2b headline follows the state (backfire named only when the static plan backfires)', ('backfire' in hl) == bf and f"{q['BR_S'] * 100:.1f}%" in hl, (bf, hl))
                pg.click('#reactOff'); wait_anim(pg)
                hl2 = ev(pg, 'document.getElementById("story").textContent')
                step('2b headline changes with the attack frozen', 'frozen' in hl2 and hl2 != hl, hl2)
                pg.click('#reactOn'); wait_anim(pg); wait_anim(pg)
        ev(pg, f'window.__acup.setMatch({dflt[0]}, "{dflt[1]}")'); pg.wait_for_function(f'window.__acup.st.ev === "{dflt[1]}" && !!window.__acup.st.parity', timeout=60000)
        pg.wait_for_timeout(500); wait_anim(pg); wait_anim(pg); pg.click('#toAct'); wait_anim(pg); wait_anim(pg)
        if ev(pg, 'window.__acup.st.sel') is None:
            ev(pg, '(() => { const a = window.__acup.st; a.sel = a.autoSel; a.panelDirty = true; })()')

        # 3 click a defender
        pid = r['defs'][0]
        x, y = px(pg, pid); pg.mouse.click(x, y); pg.wait_for_timeout(300)
        step('3 click selects defender', ev(pg, 'window.__acup.st.sel') == pid, ev(pg, 'window.__acup.st.sel'))
        rows = ev(pg, '[...document.querySelectorAll("#recvTbl tbody tr")].map(tr => [...tr.children].map(td => td.textContent))')
        tot = [q for q in rows if q[0] == 'All receivers']
        step('3 receiver table has rows and total', len(rows) > 3 and tot and abs(float(tot[0][4].rstrip('%')) / 100 - big(pg)) < 2e-3, (len(rows), tot and tot[0]))
        num = lambda t: float(t.replace('−', '-').replace('+', ''))
        at_r = [num(q[6]) for q in rows if q[0] != 'All receivers']
        step('3 At R column adds up to its total', abs(sum(at_r) - num(tot[0][6])) <= 0.06 * len(at_r), (sum(at_r), tot[0][6]))
        shot(pg, '03_selected')
        pg.click('#single'); pg.wait_for_timeout(400)
        sg = ev(pg, '(() => { const s = window.__acup.st.single; return s && { D0: s.D0, BR0: s.BR0, S: s.S, R: s.R, sBR: s.sBR }; })()')
        step('3 single read from the offline analysis', sg and sg['D0'] == r['D0'] and math.isfinite(sg['R'][0]) and sg['S'][0] <= sg['D0'] + 1e-12, sg)
        if ev(pg, '!!document.getElementById("sgR")'):
            pg.click('#sgR'); wait_anim(pg); wait_anim(pg)
            step('3 single placed at R big = R value', abs(big(pg) - sg['R'][0]) < 5e-4, (big(pg), sg['R'][0]))
            # the same at once after "Move only him": the reply that entering started must not take over the placement's reply
            ev(pg, f'(() => {{ const a = window.__acup.st; a.single = null; a.singleSetup = null; a.sel = {pid}; a.panelDirty = a.dirty = true; }})()'); pg.wait_for_timeout(1200)
            pg.click('#single'); pg.click('#sgR'); wait_anim(pg); wait_anim(pg)
            step('3 placed at R straight after Move only him, big = R value', abs(big(pg) - sg['R'][0]) < 5e-4, (big(pg), sg['R'][0]))
        else:   # when his R is as good as staying put there is no "Place him at R", so move to S and check
            pg.click('#sgS'); wait_anim(pg); wait_anim(pg)
            step('3 single placed at S big = sBR', abs(big(pg) - sg['sBR']) < 5e-4, (big(pg), sg['sBR']))
        shot(pg, '03_single_R')
        pg.click('#clearSel'); pg.wait_for_timeout(200)

        # 4 drag
        pid = r['defs'][1]
        x, y = px(pg, pid)
        pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 30, y - 25, steps=8); pg.mouse.up()
        wait_anim(pg); pg.wait_for_timeout(200)
        st = ev(pg, '(() => { const a = window.__acup.st; return { edits: a.edits.size, replies: a.replies.size, rv: a.replyValue }; })()')
        step('4 drag creates edit and replies', st['edits'] == 1 and st['replies'] >= 1 and abs(big(pg) - st['rv']) < 5e-4, (st, big(pg)))
        pg.mouse.move(x + 30, y - 25); pg.mouse.down(); pg.mouse.move(x + 400, y - 300, steps=6); pg.mouse.up(); wait_anim(pg)
        inside = ev(pg, '(() => { const a = window.__acup, p = a.current.players.get(' + str(pid) + '); return Math.abs(p.x) <= a.st.pitch.L / 2 + 1e-9 && Math.abs(p.y) <= a.st.pitch.W / 2 + 1e-9; })()')
        step('4 drag is clamped to the pitch and warns', inside and 'beyond' in ev(pg, 'document.getElementById("dDesc").textContent'), ev(pg, 'document.getElementById("dDesc").textContent')[:120])
        shot(pg, '04_drag')
        open_disc(pg, 'dLayers'); pg.click('#reset'); wait_anim(pg); wait_anim(pg); close_notes(pg)
        step('4 reset restores', ev(pg, 'window.__acup.st.edits.size') == 0 and abs(big(pg) - r['BR0']) < 5e-4 or abs(big(pg) - r['D0']) < 5e-4, (ev(pg, 'window.__acup.st.edits.size'), ev(pg, 'window.__acup.st.replies.size'), big(pg), r['BR0'], r['D0'], ev(pg, 'window.__acup.st.setup'), ev(pg, 'document.getElementById("dDesc").textContent')[:80]))
        pg.click('#toAct'); wait_anim(pg)

        # 5 the reach slider (how far the attackers can move) reads the stored table at each radius
        sl = pg.locator('#sReach'); bb = sl.bounding_box()
        pg.mouse.click(bb['x'] + bb['width'] * 0.2, bb['y'] + bb['height'] / 2); pg.wait_for_timeout(400)   # a real click on the track, one step from the left
        idx = ev(pg, 'window.__acup.st.reachIdx')
        cells = ev(pg, '["nBR0","nBRS","nBRR"].map(i => document.querySelector("#" + i + " .v").textContent)')
        want = [f"{r['by_radius'][k][idx] * 100:.1f}%" for k in ('stay', 'S', 'R')]
        step('5 reach slider shows the stored values at that radius', idx != 4 and cells == want, (idx, cells, want))
        note = ev(pg, 'document.getElementById("reachNote2").textContent').replace('\u00a0', ' ')   # numbers and m are joined by a no-break space
        shown = '0.9' if abs(r['radii'][idx] - 0.875) < 1e-9 else f"{r['radii'][idx]:g}"   # the page writes 0.875 m as 0.9 m
        step('5 reach line names the radius and the three values', f"{shown} m" in note and want[0] in note, note[:160])
        shot(pg, '05_slider')
        ev(pg, '(() => { const s = document.getElementById("sReach"); s.value = 4; s.dispatchEvent(new Event("change")); })()'); pg.wait_for_timeout(300)
        cells = ev(pg, '["nBR0","nBRS","nBRR"].map(i => document.querySelector("#" + i + " .v").textContent)')
        step('5 slider back to 3.5 m gives the Python numbers', cells == [f"{r[k] * 100:.1f}%" for k in ('BR0', 'BR_S', 'BR_R')], cells)

        # 6 playback
        pg.click('#toKey'); pg.keyboard.press('ArrowRight'); pg.wait_for_timeout(100)
        step('6 arrow right moves one frame', ev(pg, 'window.__acup.st.fi') == ev(pg, 'window.__acup.st.rel') + 1)
        v1 = big(pg); step('6 live danger finite off release', math.isfinite(v1), v1)
        pg.keyboard.press('ArrowLeft'); wait_anim(pg); wait_anim(pg)
        step('6 arrow back to release restores the adjusted state', abs(big(pg) - r['BR0']) < 5e-4, big(pg))
        ev(pg, 'window.__acup.setFrame(0)'); pg.wait_for_timeout(100)
        c0 = ev(pg, 'document.getElementById("clock").textContent'); t0 = ev(pg, 'document.getElementById("stateText").textContent')
        pg.keyboard.press('Space'); pg.wait_for_timeout(2500)
        pg.keyboard.press('Space'); pg.wait_for_timeout(200)
        fi = ev(pg, 'window.__acup.st.fi'); c1 = ev(pg, 'document.getElementById("clock").textContent')
        step('6 play advances about 25 frames in 2.5 s', 18 <= fi <= 32 and c1 != c0, (fi, c0, c1))
        shot(pg, '06_playing')
        pg.keyboard.press('Space'); pg.wait_for_function('!window.__acup.st.playing', timeout=15000)
        step('6 plays to the end and stops', ev(pg, 'window.__acup.st.fi') == ev(pg, 'window.__acup.st.n - 1'))
        # pan and zoom of the tactical board; check at the position after the clip has played, then go back to the release frame and check the reset
        pg.click('#toKey'); wait_anim(pg); pg.wait_for_timeout(900)
        s0 = ev(pg, 'window.__acup.debug().scale'); box = pg.locator('#top').bounding_box(); cx, cy = box['x'] + box['width'] * 0.5, box['y'] + box['height'] * 0.2
        pg.mouse.move(cx, cy); pg.mouse.wheel(0, -400); pg.wait_for_timeout(250)
        s1 = ev(pg, 'window.__acup.debug().scale')
        step('3 wheel zooms the board', s1 > s0 * 1.05, (s0, s1))
        p0 = ev(pg, 'window.__acup.toPx(window.__acup.current.ball.x, window.__acup.current.ball.y)')
        pg.mouse.move(box['x'] + 30, box['y'] + box['height'] * 0.75); pg.mouse.down(); pg.mouse.move(box['x'] + 150, box['y'] + box['height'] * 0.65, steps=4); pg.mouse.up(); pg.wait_for_timeout(250)
        p1 = ev(pg, 'window.__acup.toPx(window.__acup.current.ball.x, window.__acup.current.ball.y)')
        step('3 dragging empty grass pans the board', abs(p1[0] - p0[0]) > 40, (p0, p1))
        pg.click('#zoomFit'); pg.wait_for_timeout(500)
        s2 = ev(pg, 'window.__acup.debug().scale')
        step('3 fit button restores the frame', abs(s2 - s0) < s0 * 0.02, (s0, s2))
        texts = set()
        for i in range(0, ev(pg, 'window.__acup.st.n'), 10):
            ev(pg, f'window.__acup.setFrame({i})'); pg.wait_for_timeout(60)
            texts.add(ev(pg, 'document.getElementById("stateText").textContent'))
            d = ev(pg, 'document.getElementById("bigD").textContent')
            if d != '--' and not math.isfinite(float(d.rstrip('%'))):
                step('6 danger finite at every frame', False, (i, d)); break
        step('6 state text changes over the clip', len(texts) >= 2, texts)
        atts = set()
        for i in range(0, ev(pg, 'window.__acup.st.n'), 15):
            ev(pg, f'window.__acup.setFrame({i})'); pg.wait_for_timeout(40)
            atts.add(ev(pg, 'JSON.stringify([...window.__acup.current.players.values()].filter(p => p.att).map(p => p.id).sort())'))
        step('6 attacking team colours fixed over the clip', len(atts) == 1, len(atts))
        ev(pg, 'window.__acup.setFrame(0)'); pg.wait_for_timeout(60)
        dd = ev(pg, 'document.getElementById("dDesc").textContent')
        step('6 off-release passer is not the goalkeeper', 'Langerak' not in dd and 'Cook' not in dd, dd[:100])
        pg.click('#toKey')

        # 7 other scenes
        open_disc(pg, 'dLayers'); pg.click('#cPC'); pg.wait_for_timeout(400); close_notes(pg); shot(pg, '07_pitch_control'); open_disc(pg, 'dLayers'); pg.click('#cPC'); close_notes(pg)
        cases = []
        rows = ev(pg, 'window.__acup.D.index.rows')
        matches = {m['id']: m for m in ev(pg, 'window.__acup.D.index.matches')}
        pick = {}
        for q in rows:
            m = matches[q[0]]
            if m['L'] == 104 and 'L104' not in pick: pick['L104'] = q
            if q[14] and 'R_is_S' not in pick: pick['R_is_S'] = q
            if 'goal' in q[15] and 'goal' not in pick: pick['goal'] = q
            if m['pose'] and 'pose' not in pick: pick['pose'] = q
        # start of half (the release frame is less than 60 frames from the start of play)
        for q in rows:
            if q[2] < 70 and 'half_start' not in pick: pick['half_start'] = q
        for name, q in pick.items():
            print('   scene', name, q[0], q[1], flush=True)
            ev(pg, f'window.__acup.setMatch({q[0]}, "{q[1]}")'); pg.wait_for_function(f'window.__acup.st.ev === "{q[1]}" && !!window.__acup.st.parity', timeout=60000); pg.wait_for_timeout(400)
            par = ev(pg, 'window.__acup.st.parity'); sg = ev(pg, 'window.__acup.st.pass.rec.sgn'); n = ev(pg, 'window.__acup.st.n'); rel = ev(pg, 'window.__acup.st.rel')
            step(f'7 scene {name} {q[0]}/{q[1]} parity, sgn {sg}, clip {n} frames, release idx {rel}', par['ok'] and rel <= 60 and n > rel, par)
            shot(pg, f'07_{name}')
            if name == 'R_is_S':
                step('7 R_is_S note shown', 'R equals S' in ev(pg, 'document.getElementById("setupNote").textContent'))
            step(f'7 story line for {name}', len(ev(pg, 'document.getElementById("story").textContent')) > 40)
        # scenes attacking from right to left
        ev(pg, 'window.__acup.setMatch(1996435)'); pg.wait_for_function('window.__acup.st.mid === 1996435 && !!window.__acup.st.parity', timeout=60000)
        sgns = ev(pg, '[...window.__acup.st.M.passes.values()].map(p => p.rec.sgn)')
        neg = ev(pg, '(() => { const p = [...window.__acup.st.M.passes.values()].find(p => p.rec.sgn < 0); return p && p.rec.event_id; })()')
        if neg:
            ev(pg, f'window.__acup.setScene("{neg}")'); pg.wait_for_function(f'window.__acup.st.ev === "{neg}"', timeout=30000); pg.wait_for_timeout(400)
            step('7 right-to-left scene parity', ev(pg, 'window.__acup.st.parity.ok'))
            shot(pg, '07_right_to_left')
        # category switch and previous and next keys
        ev(pg, 'window.__acup.openDrawer()'); pg.wait_for_timeout(300)
        pg.select_option('#catSel', 'all'); pg.wait_for_timeout(500)
        n_all = ev(pg, 'document.getElementById("sceneSel").options.length')
        ev(pg, 'window.__acup.openDrawer()'); pg.wait_for_timeout(300)
        pg.click('#nextScene'); pg.wait_for_timeout(500)
        step('7 category all and next scene', n_all > 50 and ev(pg, 'document.getElementById("sceneSel").selectedIndex') == 1, n_all)
        # reload with a hash
        h = ev(pg, 'location.hash')
        pg.reload(); pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg.wait_for_timeout(300)
        step('7 reload keeps hash scene', ev(pg, 'location.hash') == h, (h, ev(pg, 'location.hash')))
        pg.goto(URL + '#999/zzz'); pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg.wait_for_timeout(300)
        step('7 bad hash falls back to the opening scene', ev(pg, 'window.__acup.st.pass') is not None and ev(pg, 'window.__acup.st.mid') == ev(pg, 'window.__acup.D.index.defaults[0][0]'))
        step('7 bad hash shows only the no-such-match message', toasts(pg) == [ev(pg, 'window.I18N.en.toastNoMatch')], toasts(pg))

        # 8 3D
        ev(pg, 'window.__acup.setMatch(1925299)'); pg.wait_for_function('window.__acup.st.mid === 1925299 && !!window.__acup.st.parity', timeout=60000); pg.wait_for_timeout(500)
        pg.click('#mode3d'); pg.wait_for_timeout(1200)
        step('8 3D canvas present', ev(pg, '!!document.querySelector("#view3d canvas")'))
        step('8 minimap hidden in broadcast', ev(pg, 'getComputedStyle(document.getElementById("minimap")).display') == 'none')
        step('8 pose loaded', ev(pg, '!!window.__acup.st.poseKey'))
        for cam in ('broadcast', 'tactical', 'free', 'follow', 'eyes'):
            ev(pg, f'window.__acup.setCam("{cam}")'); pg.wait_for_timeout(600); shot(pg, f'08_3d_{cam}')
        open_disc(pg, 'dLayers'); pg.click('#cNames'); pg.click('#cVel'); close_notes(pg); ev(pg, 'window.__acup.setCam("broadcast")'); pg.wait_for_timeout(500); shot(pg, '08_3d_names_vel'); open_disc(pg, 'dLayers'); pg.click('#cNames'); pg.click('#cVel'); close_notes(pg)
        ev(pg, 'window.__acup.setCam("broadcast")'); pg.wait_for_timeout(300)
        pg.click('#toS'); wait_anim(pg); wait_anim(pg); shot(pg, '08_3d_S')
        pg.click('#toAct'); wait_anim(pg); wait_anim(pg)
        pg.keyboard.press('Space'); pg.wait_for_timeout(1500); shot(pg, '08_3d_playing'); pg.keyboard.press('Space'); pg.wait_for_timeout(200)
        pg.click('#toKey'); pg.wait_for_timeout(300)
        # click one defender in 3D. view3d.screenPos gives his position on screen; click there under the broadcast camera
        ev(pg, 'window.__acup.setCam("broadcast")'); pg.wait_for_timeout(600)
        found = None
        for pid in res(pg)['defs']:
            pt = ev(pg, f'window.__acup.view3d.screenPos({pid})')
            if not pt or not (0 < pt[0] < 1060 and 60 < pt[1] < 790):
                continue
            pg.mouse.click(pt[0], pt[1]); pg.wait_for_timeout(250)
            if ev(pg, 'window.__acup.st.sel') == pid:
                found = pid; break
        step('8 clicking a defender in 3D selects', found is not None, ev(pg, 'window.__acup.st.sel'))
        shot(pg, '08_3d_selected')
        ev(pg, 'window.__acup.setMatch(2007721)'); pg.wait_for_function('window.__acup.st.mid === 2007721 && !!window.__acup.st.parity', timeout=60000); pg.wait_for_timeout(800)
        shot(pg, '08_3d_104m_figures')
        step('8 figures match without pose', ev(pg, 'window.__acup.st.poseKey') is None)
        ev(pg, 'window.__acup.setCam("free")'); pg.wait_for_timeout(300)
        step('8 minimap shown in free camera', ev(pg, 'getComputedStyle(document.getElementById("minimap")).display') == 'block')
        ev(pg, 'window.__acup.setCam("broadcast")'); pg.wait_for_timeout(200)
        # laptop and tablet widths; in 3D the top bar is not crowded. The title is still there, the camera becomes a drop-down, and the page does not overflow horizontally
        ev(pg, 'window.__acup.openNotes()'); pg.wait_for_timeout(300)
        nb = ev(pg, '[document.getElementById("notes").getBoundingClientRect().bottom, document.querySelector(".timeline").getBoundingClientRect().top]')
        step('8 method panel leaves the transport bar and lower third uncovered', nb[0] <= nb[1] + 1, nb)
        ev(pg, 'window.__acup.closeNotes()'); pg.wait_for_timeout(200)
        for w, h in ((1280, 720), (1024, 768)):
            pg.set_viewport_size(dict(width=w, height=h)); pg.wait_for_timeout(400)
            tb = ev(pg, '[document.querySelector(".topbar h1").offsetWidth, document.getElementById("camSel").offsetWidth, document.getElementById("langSel").offsetWidth, document.documentElement.scrollWidth]')
            step(f'8 topbar fits at {w} px in 3D', tb[0] > 150 and tb[1] > 60 and tb[2] > 50 and tb[3] <= w, tb)
        pg.set_viewport_size(dict(width=1440, height=900)); pg.wait_for_timeout(400)
        pg.click('#mode2d'); pg.wait_for_timeout(300)
        # the lower third folds away with a real click on the button at the right end of the transport bar; the board takes the height above
        # the bar, keeps its proportions (one metre is as long across as along), and a second click brings back the same board
        def fold():
            return ev(pg, '(() => { const a = window.__acup, s = document.getElementById("stage").getBoundingClientRect(), c = document.getElementById("top"), p0 = a.toPx(0, 0), px = a.toPx(10, 0), py = a.toPx(0, 10), t = document.querySelector(".timeline").getBoundingClientRect(); return { h: s.height, cw: c.width, ch: c.height, sx: Math.hypot(px[0] - p0[0], px[1] - p0[1]), sy: Math.hypot(py[0] - p0[0], py[1] - p0[1]), low: document.getElementById("lower").offsetHeight, tb: t.bottom, exp: document.getElementById("lowerBtn").getAttribute("aria-expanded"), lbl: document.getElementById("lowerBtn").textContent }; })()')
        def fold_click():
            bx = pg.locator('#lowerBtn').bounding_box(); pg.mouse.click(bx['x'] + bx['width'] / 2, bx['y'] + bx['height'] / 2); pg.wait_for_timeout(700)
        f0 = fold(); fold_click(); f1 = fold()
        step('8 the fold button hides the lower third; the board fills the height above the transport bar and keeps its proportions',
             f0['low'] > 100 and f1['low'] == 0 and f1['h'] > f0['h'] + 100 and abs(f1['tb'] - 900) < 1.5 and abs(f1['sx'] - f1['sy']) < 1e-6 * f1['sx'] and f1['ch'] > f0['ch'] and f1['exp'] == 'false' and f1['lbl'] != f0['lbl'], (f0, f1))
        pg.screenshot(path=str(OUT / f'walk_{PREFIX}08_folded.png')); rep['shots'].append(f'walk_{PREFIX}08_folded.png')
        fold_click(); f2 = fold()
        step('8 a second click brings the lower third back and the board as it was', f2['low'] == f0['low'] and abs(f2['h'] - f0['h']) < 1 and f2['cw'] == f0['cw'] and f2['ch'] == f0['ch'] and f2['exp'] == 'true' and f2['lbl'] == f0['lbl'], (f0, f2))
        # with the data folded the opening walkthrough waits: a reload starts none and keeps the fold, and Replay brings the rows back before
        # its first caption, since the walkthrough talks about them (a page of its own, so the first page's state is not touched)
        pf = b.new_page(viewport=dict(width=1440, height=900))
        pf.goto(URL); pf.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pf.wait_for_timeout(800)
        bx = pf.locator('#lowerBtn').bounding_box(); pf.mouse.click(bx['x'] + bx['width'] / 2, bx['y'] + bx['height'] / 2); pf.wait_for_timeout(500)
        pf.goto(URL.replace('&nodemo=1', '')); pf.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pf.wait_for_timeout(3000)
        q1 = pf.evaluate('({ demo: !!window.__acup.st.demoHold, sub: document.getElementById("subtitle").classList.contains("show"), low: document.getElementById("lower").offsetHeight, exp: document.getElementById("lowerBtn").getAttribute("aria-expanded"), setup: window.__acup.st.setup })')
        step('8 with the data folded a reload plays no walkthrough and keeps the fold', not q1['demo'] and not q1['sub'] and q1['low'] == 0 and q1['exp'] == 'false', q1)
        pf.evaluate('window.__subLow = null; new MutationObserver(() => { if (window.__subLow === null && document.getElementById("subtitle").classList.contains("show")) window.__subLow = document.getElementById("lower").offsetHeight; }).observe(document.getElementById("subtitle"), { attributes: true, attributeFilter: ["class"] })')
        bx = pf.locator('#demo').bounding_box(); pf.mouse.click(bx['x'] + bx['width'] / 2, bx['y'] + bx['height'] / 2)
        try: pf.wait_for_function('window.__subLow !== null', timeout=15000)
        except Exception: pass
        q2 = pf.evaluate('({ subLow: window.__subLow, low: document.getElementById("lower").offsetHeight, exp: document.getElementById("lowerBtn").getAttribute("aria-expanded"), stored: localStorage.getItem("acup_lower_off"), demo: !!window.__acup.st.demoHold })')
        step('8 Replay with the data folded unfolds it before the walkthrough\'s first caption', (q2['subLow'] or 0) > 100 and q2['exp'] == 'true' and q2['stored'] == '0' and q2['demo'], q2)
        pf.close()
        # on a high-density screen (devicePixelRatio 2) the 3D canvas must not exceed the stage, and the passer must be in view
        pg2 = b.new_page(viewport=dict(width=1440, height=900), device_scale_factor=2)
        pg2.goto(URL); pg2.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg2.wait_for_timeout(800)
        # the page answers a 3D request made before three.js has loaded with a note and stays on the board, so the test waits for the 3D
        # view to register first (with the first page still rendering in 3D it can take longer than the board's ready)
        pg2.wait_for_function('!!window.__acup.view3d', timeout=60000)
        pg2.evaluate('window.__acup.setMode("3d")')
        # the 3D view starts once three.js has loaded, which can take a few seconds while the machine is busy with the other pages
        # with the first page still rendering 3D in software (SwiftShader, about 3 frames a second) the second page's first 3D frame took
        # 21 to 22 s timed on an Apple M4, so the wait is 60 s
        try: pg2.wait_for_function('window.__acup.st.mode === "3d" && document.querySelector("#view3d canvas").getBoundingClientRect().width > 0', timeout=60000)
        except Exception: pass
        pg2.wait_for_timeout(1200)
        cw = pg2.evaluate('(() => { const c = document.querySelector("#view3d canvas"), s = document.getElementById("stage").getBoundingClientRect(); return [c.getBoundingClientRect().width, s.width, c.width]; })()')
        pp = pg2.evaluate('window.__acup.view3d.screenPos(window.__acup.st.sel)')
        step('8 dpr2 3D canvas fits the stage and the selected defender is on screen in the close-up', abs(cw[0] - cw[1]) < 2 and cw[2] >= 1.5 * cw[1] and pp and 0 < pp[0] < cw[1] and 40 < pp[1] < 800, (cw, pp, pg2.evaluate('window.__acup.st.mode')))
        pg2.evaluate('window.__acup.setCam("broadcast")'); pg2.wait_for_timeout(1200)
        pb = pg2.evaluate('window.__acup.view3d.screenPos(window.__acup.st.pass.rec.passer)')
        step('8 passer is on screen in the broadcast camera', pb and 0 < pb[0] < cw[1] and 40 < pb[1] < 800, pb)
        pg2.screenshot(path=str(OUT / f'walk_{PREFIX}08_3d_dpr2.png')); rep['shots'].append(f'walk_{PREFIX}08_3d_dpr2.png')
        pg2.close()
        # automatic comparison. Open without nodemo; after a few seconds it should rest at R
        pg3 = b.new_page(viewport=dict(width=1440, height=900))
        pg3.goto(URL.replace('&nodemo=1', '')); pg3.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg3.wait_for_timeout(3000)
        pg3.wait_for_function('!window.__acup.st.demoHold && !window.__acup.st.anim && !window.__acup.st.pending', timeout=60000); pg3.wait_for_timeout(300)
        step('8 opening camera is the close-up', pg3.evaluate('window.__acup.st.cam') == 'close')
        step('8 opening comparison ends at R', pg3.evaluate('window.__acup.st.setup') == 'R' and abs(float(pg3.evaluate('document.getElementById("bigD").textContent').rstrip('%')) / 100 - pg3.evaluate('window.__acup.st.pass.res.BR_R')) < 5e-4, pg3.evaluate('window.__acup.st.setup'))
        pg3.screenshot(path=str(OUT / f'walk_{PREFIX}08_demo_end.png')); rep['shots'].append(f'walk_{PREFIX}08_demo_end.png')
        pg3.close()

        # 8b language switch. Under Spanish and Chinese the story sentence, panels and legend all change, the numbers do not, and no English is left; going back to English gives the same as before
        ev(pg, 'window.__acup.setMatch(2006363, "8_612")'); pg.wait_for_function('window.__acup.st.ev === "8_612"', timeout=60000)
        pg.wait_for_timeout(500); wait_anim(pg); wait_anim(pg)      # the positioning animation starts 350 ms after loading, so wait for it first
        en_story = ev(pg, 'document.getElementById("story").textContent'); en_big = big(pg)
        en_tiles = ev(pg, '[...document.querySelectorAll("#nums .v")].map(e => e.textContent)')
        for lang, probe, bad in (('es', 'remate', 'attack'), ('zh', '射门', 'attack')):
            ev(pg, f'window.__acup.setLang("{lang}")'); pg.wait_for_timeout(400)
            txt = ev(pg, '[document.querySelector(".topbar h1").textContent, document.getElementById("story").textContent, document.getElementById("setupNote").textContent, document.getElementById("lgAtt").textContent, document.getElementById("reachNote").textContent, document.getElementById("stateText").textContent, document.getElementById("method1").textContent, document.querySelector("#catSel option").textContent, document.getElementById("sceneSel").selectedOptions[0].textContent].join(" | ")')
            step(f'8b {lang} text applied', probe in txt and bad not in txt.lower() and txt != en_story, txt[:160])
            tiles = ev(pg, '[...document.querySelectorAll("#nums .v")].map(e => e.textContent)')
            same = [t.replace(',', '.') for t in tiles] == en_tiles if lang == 'es' else tiles == en_tiles
            comma = lang != 'es' or not any('.' in t for t in en_tiles) or (any(',' in t for t in tiles) and not any(re.search(r'\d\.\d', t) for t in tiles))
            step(f'8b {lang} numbers unchanged (Spanish with a decimal comma)', abs(big(pg) - en_big) < 1e-9 and same and comma, (tiles, en_tiles))
            step(f'8b {lang} html lang set', ev(pg, 'document.documentElement.lang') == lang)
            shot(pg, f'08b_lang_{lang}')
        ev(pg, 'window.__acup.setLang("en")'); pg.wait_for_timeout(300)
        step('8b back to English', ev(pg, 'document.getElementById("story").textContent') == en_story)
        pg.goto(URL + '&lang=es#2006363/8_612'); pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000); pg.wait_for_timeout(500)
        step('8b ?lang=es honoured on load', ev(pg, 'document.querySelector(".topbar h1").textContent').startswith('¿'))
        ev(pg, 'window.__acup.setLang("en")'); pg.wait_for_timeout(200)

        # 9 phone
        pg.set_viewport_size(dict(width=390, height=844)); pg.wait_for_timeout(600)
        sw = ev(pg, '[document.documentElement.scrollWidth, document.documentElement.clientWidth]')
        step('9 no horizontal overflow at 390 px', sw[0] <= sw[1] + 1, sw)
        shot(pg, '09_mobile_top')
        pg.screenshot(path=str(OUT / f'walk_{PREFIX}09_mobile_full.png'), full_page=True); rep['shots'].append(f'walk_{PREFIX}09_mobile_full.png')
        pg.click('#toR'); wait_anim(pg); wait_anim(pg); shot(pg, '09_mobile_R')
        pg.click('#mode3dM'); pg.wait_for_timeout(1000); shot(pg, '09_mobile_3d')
        step('9 phone 3D canvas fits stage', abs(ev(pg, 'document.querySelector("#view3d canvas").getBoundingClientRect().width') - 390) < 2)
        step('9 phone camera select shown in 3D', ev(pg, 'document.getElementById("camSelM").offsetWidth') > 40)
        step('9 phone back-to-pass button has an icon', all(a >= b for a, b in zip(ev(pg, '[document.getElementById("toKey").offsetWidth, document.querySelector("#toKey .ico").getBoundingClientRect().width]'), [28, 10])))
        pg.click('#sceneBtn'); pg.wait_for_timeout(500)
        dr = ev(pg, '(() => { const r = document.getElementById("drawer").getBoundingClientRect(); return [r.top, r.bottom, innerHeight]; })()')
        step('9 phone scene drawer opens inside the screen', 0 <= dr[0] < dr[2] - 100 and dr[1] <= dr[2] + 1, dr)
        shot(pg, '09_mobile_drawer')
        pg.keyboard.press('Escape'); pg.wait_for_timeout(300)

        # 10 the simple first screen and its opening comparison (no full=1). Few things to click, captions that follow the picture, More shows the rest
        pg.set_viewport_size(dict(width=1440, height=900))
        pg.goto(BASE + '?lang=en&play=0'); pg.wait_for_function('window.__acup && window.__acup.ready', timeout=60000)
        pg.wait_for_timeout(300)
        step('10 no message pops up when the simple board opens (the opening scene is in Featured scenes)', toasts(pg) == [] and ev(pg, 'document.getElementById("catSel").value') == 'default', (toasts(pg), ev(pg, 'document.getElementById("catSel").value')))
        pg.wait_for_function('document.getElementById("subtitle").classList.contains("show")', timeout=10000)
        cap0 = ev(pg, 'document.getElementById("subtitle").textContent')
        step('10 opening comparison starts with a caption', 'where the defence actually stood' in cap0, cap0)
        clickable = ev(pg, '''[...document.querySelectorAll("button, select, input, a[href]")].filter(e => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
            return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight && cs.visibility !== "hidden" && cs.pointerEvents !== "none" && !e.closest("#notes, #drawer"); }).map(e => e.id || e.className)''')
        step('10 simple screen has at most nine things to click', len(clickable) <= 9, clickable)
        caps = []
        for _ in range(60):
            t = ev(pg, 'document.getElementById("subtitle").classList.contains("show") ? document.getElementById("subtitle").textContent : ""')
            if t and (not caps or caps[-1] != t): caps.append(t)
            if not ev(pg, 'window.__acup.st.demoHold') and len(caps) > 1: break
            pg.wait_for_timeout(500)
        step('10 five captions in order, world switched on at the third', len(caps) == 5 and caps[2].startswith('Now let the attack react') and caps[4].startswith('Your turn'), caps)
        wait_anim(pg)
        step('10 the comparison ends on the robust plan with the attack reacting', ev(pg, '[window.__acup.st.setup, window.__acup.st.react]') == ['R', True])
        shot(pg, '10_simple')
        tagq = '[document.querySelector("#stageCap b").textContent, document.querySelector("#stageCap span").textContent]'
        step('10 tag agrees with the switch and has no S or R letters', ev(pg, tagq) == ['Robust plan', 'attack reacts'], ev(pg, tagq))
        # drag a defender on the simple screen: a fourth row keeps the visitor's arrangement, and it survives a click on another row
        d0 = ev(pg, '(window.__acup.st.live || window.__acup.st.pass.res).defs[0].id')
        x, y = px(pg, d0); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x - 25, y + 20, steps=8); pg.mouse.up(); wait_anim(pg); pg.wait_for_timeout(200)
        mine = ev(pg, '(() => { const a = window.__acup.st; return a.mine && { D: a.mine.D, BR: a.mine.BR, edits: a.edits.size, shown: document.getElementById("toMine").offsetParent !== null }; })()')
        step('10 drag adds the Your move row with its two numbers', mine and mine['shown'] and mine['edits'] == 1 and abs(big(pg) - mine['BR']) < 5e-4, (mine, big(pg)))
        step('10 headline says what was moved', 'You moved' in ev(pg, 'document.getElementById("story").textContent'))
        step('10 no panning on the simple screen', ev(pg, 'window.__acup.debug().mode') == '2d')
        pg.click('#toS'); wait_anim(pg); wait_anim(pg)
        pg.click('#toMine'); wait_anim(pg); wait_anim(pg)
        step('10 Your move row brings the arrangement back', ev(pg, 'window.__acup.st.edits.size') == 1 and abs(big(pg) - mine['BR']) < 5e-4, (ev(pg, 'window.__acup.st.edits.size'), big(pg), mine['BR']))
        shot(pg, '10_simple_mine')
        pg.click('#moreBtn'); pg.wait_for_timeout(500)
        vis = ev(pg, '["segView", "notesBtn", "play", "single"].map(i => { const e = document.getElementById(i); return !!(e && e.offsetParent !== null); })')
        step('10 All controls shows the full controls', all(vis[:3]) and ev(pg, 'document.getElementById("moreBtn").textContent') == 'Simple view', vis)
        pg.click('#moreBtn'); pg.wait_for_timeout(300); wait_anim(pg); wait_anim(pg)
        step('10 Simple view hides them again', ev(pg, 'document.getElementById("play").offsetParent === null'))
        st2 = ev(pg, '(() => { const a = window.__acup.st; return [a.sel, a.single, a.react, a.replyDone || a.replies.size > 0]; })()')
        step('10 back in the simple view nothing is left selected and the picture matches the switch', st2[0] is None and st2[1] is None and st2[2] == st2[3], st2)

        # 11 the play (default first screen). One defender, one drag, the attack reacts, then staying put, the tool's advice (frozen, then reacting)
        # and the plan made for the reaction. The four numbers must be the Python single-defender results bit for bit
        pg.goto(BASE + '?lang=en'); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.single', timeout=60000); pg.wait_for_timeout(800)
        step('11 no message pops up when the first screen opens', toasts(pg) == [], toasts(pg))
        # the page opens on a short broadcast shot of the first moment (3D only), then wipes to the board for the drag
        step('11 the opening shot ends on its own on the board', pg.wait_for_function('!window.__acup.st.play.intro', timeout=15000) is not None)
        # the spotlight guide of a first visit, walked with a real mouse in three languages, each in a fresh browser context
        from coach_walk import walk as coach_walk, extras as coach_extras, more_walk as coach_more, step_ok
        for lang in ('en', 'zh', 'es'):
            cw, cdone = coach_walk(b, BASE, lang, phone=False)
            step(f'11 {lang} the spotlight guide, six steps done with a real mouse (drag, Got it, Continue, Got it, the static plan\'s view, the last button): each hole lit on its own element, every grid point outside it and the strap on the dimmed layer (at least 60%), the strap clear of the hole, on screen, within 24 px with its white line, no line of it ending on one or two characters, the first step\'s name tag and number chip above the dimmed layer, the Chinese note\'s digits as tall as its characters, then remembered', cdone and len(cw) == 6 and [r['k'] for r in cw] == [0, 1, 2, 3, 4, 5] and all(step_ok(r) for r in cw), cw)
        ce = coach_extras(b, BASE, 'en', phone=False)
        step('11 the guide\'s other paths by a real mouse and the keyboard: Leave him where he is answers step 1, Esc closes it and it is remembered, ? opens it again at the step that fits the screen (the hold at 2, the end frame at 4, the task at 1), Skip closes it, a seen guide does not open by itself', all(ce.values()), ce)
        for lang in ('en', 'zh', 'es'):
            cm, cr = coach_more(b, BASE, lang, phone=False)
            step(f'11 {lang} the result card\'s own step by a real mouse: it comes by itself the first time, All data and controls alone lit (every check of a step), a real press ends it and opens the full page, reloaded the card opens without it, ? on the card shows it again', all(cm.values()), (cm, cr))
        pg.wait_for_timeout(500)
        ch = ev(pg, 'window.__acup.D.index.challenge')
        step('11 the page has play moments', len(ch) >= 2, len(ch))   # one funnelled and one runner moment (acup.challenge)
        head = ev(pg, 'document.getElementById("playHead").textContent')
        step('11 the task names the defender and asks for a drag', head.startswith('Drag ') and 'should stand' in head, head)
        tsub = ev(pg, 'document.getElementById("playSub").textContent')
        step('11 the task card says first what the static plan is, and leaves the one-metre rule to the result', tsub.startswith('You play against the static plan') and 'within a metre' not in tsub, tsub[:120])
        nm_task = ev(pg, '''(() => { const a = window.__acup, ro = a.st.M.roster, nm = id => (ro.find(p => p.id === id) || {}).name, logs = (a.st.labelLog || []).map(l => l.s);
            return { want: [a.st.single.id, a.st.pass.rec.passer, a.st.play.threat].filter(x => x != null).map(nm).sort(), named: ro.map(p => p.name).filter(n => n && logs.some(s => s === n || s.endsWith(' ' + n))).sort() }; })()''')
        step('11 the task frame names three men, the defender, the passer and the main threat', len(nm_task['want']) == 3 and nm_task['named'] == nm_task['want'], nm_task)
        clickable = ev(pg, '''[...document.querySelectorAll("button, select, input, a[href]")].filter(e => { const r = e.getBoundingClientRect(); const cs = getComputedStyle(e);
            return r.width > 0 && r.height > 0 && r.bottom > 0 && r.top < innerHeight && cs.visibility !== "hidden" && cs.pointerEvents !== "none" && !e.closest("#notes, #drawer"); }).map(e => e.id || e.className)''')
        step('11 the task screen has at most three controls besides the pitch and the guide\'s ? button', len([c for c in clickable if c != 'helpBtn']) <= 3, clickable)
        shot(pg, '11_play_task')
        sv = ev(pg, '(() => { const s = window.__acup.st.single; return { D0: s.D0, BR0: s.BR0, S: s.S, sBR: s.sBR, R: s.R }; })()')
        step('11 the single-defender values of this moment equal Python', sv == ch[0]['ref'], (sv, ch[0]['ref']))
        did = ch[0]['def']
        x, y = px(pg, did); pg.mouse.move(x, y); pg.mouse.down(); pg.mouse.move(x + 18, y + 12, steps=8); pg.wait_for_timeout(300)
        chip = ev(pg, '(window.__acup.st.labelLog || []).map(l => l.s).filter(s => s.includes("%"))')
        step('11 while he is dragged, the number beside him says it is with the attack standing still', any(s.endswith('if they stood still') for s in chip), chip)
        pg.mouse.up()
        pg.wait_for_function('window.__acup.st.play.holdMine === true', timeout=120000); pg.wait_for_timeout(3000)
        hold = ev(pg, '[window.__acup.st.play.phase, getComputedStyle(document.getElementById("pauseChip")).display, document.getElementById("pauseChip").textContent, document.getElementById("playRetry").textContent]')
        # in the 3D replay no name tag and no number tag touch: the visitor's beat, the static plan's two beats and the end frame
        LBL = '''(() => { const a = window.__acup, v = a.view3d; if (!v || a.st.mode !== "3d") return null; const s = v.nameState();
            const bx = s.labels.filter(l => l.id != null && l.visible && l.rect).map(l => ["name " + l.id, l.rect]).concat(s.tags.map(t => ["tag " + t.id, t.rect])), hit = [];
            for (let i = 0; i < bx.length; i++) for (let j = i + 1; j < bx.length; j++) { const p = bx[i][1], q = bx[j][1]; if (p[0] < q[2] && q[0] < p[2] && p[1] < q[3] && q[1] < p[3]) hit.push([bx[i][0], bx[j][0]]); }
            return { phase: a.st.play.phase, n: bx.length, hit }; })()'''
        lb = {'mine': ev(pg, LBL)}
        step('11 the replay holds on the visitor\'s own beat, the chip says Continue leads to the tool\'s spot', hold[0] == 'mine' and hold[1] != 'none' and 'Continue' in hold[2] and hold[3] == 'Continue', hold)
        cb = pg.locator('#playRetry').bounding_box(); pg.mouse.click(cb['x'] + cb['width'] / 2, cb['y'] + cb['height'] / 2)
        pg.wait_for_function('window.__acup.st.play.phase !== "mine"', timeout=20000)
        step('11 a click on Continue goes on to the tool\'s spot', ev(pg, 'window.__acup.st.play.phase') in ('staticFrozen', 'staticReact'), ev(pg, 'window.__acup.st.play.phase'))
        for _ in range(400):
            ph = ev(pg, 'window.__acup.st.play.phase')
            if ph in ('staticFrozen', 'staticReact') and ph not in lb: pg.wait_for_timeout(900); lb[ph] = ev(pg, LBL)
            if ph == 'done': break
            pg.wait_for_timeout(200)
        pg.wait_for_function('window.__acup.st.play.phase === "done"', timeout=120000); wait_anim(pg); pg.wait_for_timeout(400)
        lb['done'] = ev(pg, LBL)
        step('11 in the 3D replay no name tag touches another name or a number tag (own beat, static plan frozen and reacting, end frame)', all(lb.get(k) and lb[k]['n'] and not lb[k]['hit'] for k in ('mine', 'staticReact', 'done')) and all(not x['hit'] for x in lb.values() if x), lb)   # the whole replay, each caption held long enough to read
        vals = ev(pg, 'window.__acup.st.play.vals')
        ref = ch[0]['ref']
        step('11 after a drag the four results are the stored single-defender numbers', vals['stay'] == ref['BR0'] and vals['staticFrozen'] == ref['S'][0] and vals['staticReact'] == ref['sBR'] and vals['robust'] == ref['R'][0], (vals, ref))
        verdict = ev(pg, 'document.getElementById("playHead").textContent')
        step('11 a verdict follows', len(verdict) > 20 and ev(pg, 'getComputedStyle(document.getElementById("playNext")).visibility') == 'visible', verdict)
        shot(pg, '11_play_done')
        # the end frame's switches start with the visitor's own spot, and on the board the tag names the spot the switches picked
        sw = ev(pg, '[...document.querySelectorAll("#playViews button")].map(e => e.id + ":" + e.textContent)')
        # every view cell of the end frame is under the pointer at its centre, on the desktop and on a phone after its scroll to the four bars
        VJS = '''[...document.querySelectorAll("#playViews button")].filter(b => b.offsetParent && getComputedStyle(b).display !== "none").map(b => { const r = b.getBoundingClientRect(), h = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return [b.id, !!h && (h === b || b.contains(h)), h ? (h.id || String(h.className)) : null]; })'''
        vc = ev(pg, VJS)
        step('11 on the desktop the four view cells of the end frame are each the element under their centre', len(vc) == 4 and all(x[1] for x in vc), vc)
        CON = '''(() => { const lum = c => { const v = c.match(/[0-9.]+/g).slice(0, 3).map(x => +x / 255).map(x => x <= 0.03928 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4)); return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]; };
            return [...document.querySelectorAll("#playViews button.on")].map(b => { const cs = getComputedStyle(b), a = lum(cs.color), c = lum(cs.backgroundColor); return [b.id, +((Math.max(a, c) + 0.05) / (Math.min(a, c) + 0.05)).toFixed(2)]; }); })()'''
        cons = []
        for cell in ('#pvMine', '#pvTool', '#pvPlan'):
            cb2 = pg.locator(cell).bounding_box(); pg.mouse.click(cb2['x'] + cb2['width'] / 2, cb2['y'] + cb2['height'] / 2); wait_anim(pg); pg.mouse.move(5, 5); cons += ev(pg, CON)
        step('11 the current view cell reads, its text against its ground above 4.5 for each of the three', len(cons) == 3 and all(x[1] > 4.5 for x in cons), cons)
        pg.click('#pvPlan'); wait_anim(pg)
        orph, splits = {}, {}   # the card's lines per language and size, and the Chinese lines for words split across them
        cph = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=2, is_mobile=True, has_touch=True); pph = cph.new_page()
        pph.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}""")
        for lang in ('en', 'zh', 'es'):
            pph.goto(BASE + f"?lang={lang}&round=1&m=1&step=done&drop={ref['R'][1]},{ref['R'][2]}"); pph.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); pph.wait_for_timeout(1500)
            vp = pph.evaluate(VJS)
            in0 = pph.evaluate('''(() => Math.max(0, ...[...document.querySelectorAll("#playBars .bv, #playBars .bv small")].filter(e => e.getClientRects().length).map(e => e.getBoundingClientRect().right)) <= innerWidth + 0.5)()''')
            rows = pph.evaluate('(() => { const r = document.querySelector("#playBars .brows").getBoundingClientRect(), t = document.getElementById("playBtns").getBoundingClientRect(); return [Math.round(r.bottom), Math.round(t.top), scrollY]; })()')
            step(f'11 {lang} on a phone the end frame\'s view cells are in sight and each under its centre, with the four bars whole above the button bar', len(vp) >= 3 and all(x[1] for x in vp) and rows[0] <= rows[1], (vp, rows))
            # every number and its note inside the 390 px screen, in the end frame of a kept spot and on the result card; the kept spot's name never broken inside a word
            RIGHT = '''(sel => Math.max(0, ...[...document.querySelectorAll(sel + " .bv, " + sel + " .bv small, " + sel + " .bl")].filter(e => e.getClientRects().length).map(e => e.getBoundingClientRect().right)) <= innerWidth + 0.5)'''
            pph.goto(BASE + f"?lang={lang}&round=1&m=2&step=done&drop=stay"); pph.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); pph.wait_for_timeout(1500)
            kd = pph.evaluate('(() => { const b = document.querySelector("#playBars .brow[data-w=mine] .bl"), sm = b.querySelector("small"); return [!!sm, sm ? b.firstChild.textContent.trim() === window.I18N["' + lang + '"].playMine : false]; })()')
            in1 = pph.evaluate(RIGHT + '("#playBars")')
            pph.locator('#playNext').click(); pph.wait_for_function('window.__acup.st.play.phase === "final"', timeout=30000); pph.wait_for_timeout(1200)
            in2 = pph.evaluate(RIGHT + '("#fMoments")') and pph.evaluate(RIGHT + '("#fAllBars")')
            from coach_walk import ORPHAN, orphan_ok, LINES, lead_walk, zh_splits
            orph[lang + ' phone'] = pph.evaluate(f'[...document.querySelectorAll("#finalCard .fh1, #finalCard .fh2, #fMoments .fsaid, #fMid, #fYou, #fWorse .fwt, #fWorse .fgain, #fNote, #fHonest")].filter(e => e.textContent.trim()).map({ORPHAN})')
            if lang == 'zh': splits['phone'] = pph.evaluate(f'[...document.querySelectorAll("#finalCard .fh1, #finalCard .fh2, #fMoments .fsaid, #fMid, #fYou, #fWorse .fwt, #fWorse .fgain, #fNote, #fHonest")].filter(e => e.textContent.trim()).map({LINES})')
            step(f'11 {lang} on a phone every number and note stays inside the screen, in the kept end frame and on the card, and the kept name breaks only before its brackets', kd == [True, True] and in0 and in1 and in2, (kd, in0, in1, in2))
        cph.close()
        # the card's moment lines on a desktop too, then: no line of them ends on one or two characters (Range per character, grouped by line)
        cdk = b.new_context(viewport=dict(width=1440, height=900)); pdk = cdk.new_page(); pdk.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}""")
        for lang in ('en', 'zh', 'es'):
            # both moments played (the first dropped on the robust plan's spot from its address, the second left in place by a click), two different lines
            rx, ry = ch[0]['ref']['R'][1:]
            pdk.goto(BASE + f"?lang={lang}&round=1&m=1&step=done&drop={rx!r},{ry!r}"); pdk.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); pdk.wait_for_timeout(1200)
            pdk.locator('#playNext').click(); pdk.wait_for_function('window.__acup.st.play.phase === "task" && !window.__acup.st.play.intro && !window.__acup.st.play.introWanted', timeout=30000); pdk.wait_for_timeout(800)
            pdk.locator('#playStayBtn').click(); pdk.wait_for_function('window.__acup.st.play.holdMine === true', timeout=120000); pdk.wait_for_timeout(300)
            pdk.locator('#playRetry').click(); pdk.wait_for_function('window.__acup.st.play.phase === "done"', timeout=120000); pdk.wait_for_timeout(1200)
            pdk.locator('#playNext').click(); pdk.wait_for_function('window.__acup.st.play.phase === "final"', timeout=30000); pdk.wait_for_timeout(1000)
            orph[lang + ' desktop'] = pdk.evaluate(f'[...document.querySelectorAll("#finalCard .fh1, #finalCard .fh2, #fMoments .fsaid, #fMid, #fYou, #fWorse .fwt, #fWorse .fgain, #fNote, #fHonest")].filter(e => e.textContent.trim()).map({ORPHAN})')
            if lang == 'zh': splits['desktop'] = pdk.evaluate(f'[...document.querySelectorAll("#finalCard .fh1, #finalCard .fh2, #fMoments .fsaid, #fMid, #fYou, #fWorse .fwt, #fWorse .fgain, #fNote, #fHonest")].filter(e => e.textContent.trim()).map({LINES})')
        cdk.close()
        for lang in ('en', 'zh', 'es'):
            lw = lead_walk(b, BASE, lang)
            step(f'11 {lang} the 3D names, both moments, the visitor\'s own beat and the end frame: no stem or slanted leader passes behind another man\'s number tag, a name or a label', len(lw) == 4 and all(x and x['names'] and not x['bad'] for x in lw.values()), lw)
        split = [x for sz in splits.values() for x in zh_splits(sz)]
        step('11 every heading and paragraph of the result card, three languages, desktop and phone: none ends on one or two characters, and in Chinese no line splits 防守者, 射门概率, 百分点, a number from its 个百分点 or 一名防守者', len(splits) == 2 and not split and len(orph) == 6 and all(len(v) >= 8 and all(orphan_ok(o) for o in v) for k, v in orph.items()), (orph, split))
        step('11 the end frame\'s first switch is Your spot', sw and sw[0] == 'pvMine:Your spot', sw)
        mb = pg.locator('#pvMine').bounding_box(); pg.mouse.click(mb['x'] + mb['width'] / 2, mb['y'] + mb['height'] / 2); wait_anim(pg)
        step('11 a click on Your spot shows his spot again', ev(pg, 'window.__acup.st.play.show') == 'mine' and ev(pg, 'document.getElementById("pvMine").classList.contains("on")'), ev(pg, 'window.__acup.st.play.show'))
        tb = pg.locator('#pvTool').bounding_box(); pg.mouse.click(tb['x'] + tb['width'] / 2, tb['y'] + tb['height'] / 2); wait_anim(pg)
        bb2 = pg.locator('#pvBoard').bounding_box(); pg.mouse.click(bb2['x'] + bb2['width'] / 2, bb2['y'] + bb2['height'] / 2); pg.wait_for_timeout(1200)
        tagb = ev(pg, '[window.__acup.st.mode, document.querySelector("#stageCap b").textContent, document.querySelector("#stageCap span").textContent]')
        step('11 on the board the tag names the picked spot, here the static plan', tagb[0] == '2d' and tagb[1] == "Static plan" and 'other spots' in tagb[2], tagb)
        # dropped exactly on the tool's point, the visitor gets exactly the tool's number
        sx, sy = ref['S'][1], ref['S'][2]
        pg.goto(BASE + f'?lang=en&round=1&m=1&step=done&drop={sx},{sy}'); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); wait_anim(pg)
        v2 = ev(pg, 'window.__acup.st.play.vals')
        step('11 the address opens a step, and the tool\'s own spot scores the tool\'s number', abs(v2['mine'] - ref['sBR']) < 1e-12 and 'round=1' in ev(pg, 'location.search'), (v2.get('mine'), ref['sBR']))
        hd = ev(pg, 'document.getElementById("playHead").textContent'); sb = ev(pg, 'document.getElementById("playSub").textContent')
        step('11 the verdict for a drop on the tool\'s own spot says the visitor fell into the same trap and never "counts as"', 'same trap' in hd + sb and 'counts as' not in hd + sb, (hd + ' | ' + sb)[:160])   # a drop near it, not on it, is b1202 p2
        sc = ev(pg, '''(() => { const v = window.__acup.st.play.vals, f3 = x => (Math.abs(x) < 0.0005 ? 0 : x * 100).toFixed(1) + '%', want = { mine: v.mine, stay: v.stay, tool: v.staticReact, plan: v.robust };
                const rows = [...document.querySelectorAll("#playBars .brow")].map(r => { const b = r.querySelector(".bl"), bv = r.querySelector(".bv"), x = want[r.dataset.w];
                  return { w: r.dataset.w, on: r.classList.contains("on"), val: bv.childNodes[0] ? bv.childNodes[0].textContent : "", want: x == null ? null : f3(x), k: x ? parseFloat(r.querySelector(".bf").style.width) / x : null, cut: b.scrollWidth > b.clientWidth + 1 }; });
                const ks = rows.map(r => r.k).filter(k => k != null), spread = ks.length ? Math.max(...ks) / Math.min(...ks) : 9;
                return { rows, bad: rows.filter(r => !r.on || r.val !== r.want || r.cut).map(r => r.w), spread }; })()''')
        step('11 the four bars carry the four results, drawn to one scale from zero, and no label is cut', not sc['bad'] and sc['spread'] < 1.001, sc)
        step('11 the end frame stays on the plan, its white strap carries the verdict and the numbers stay in the bars', 'same trap' in hd and '%' not in hd and ev(pg, 'window.__acup.st.play.show') == 'R', (hd, sb))
        pg.click('#pvTool'); wait_anim(pg)
        hd = ev(pg, 'document.getElementById("playHead").textContent')
        step('11 the tool\'s tab gives the twist (the tool\'s promise, then what it gives)', f"{ref['S'][0] * 100:.1f}%" in hd and f"{ref['sBR'] * 100:.1f}%" in hd, hd)
        pg.click('#playNext'); pg.wait_for_function(f'window.__acup.st.play.i === 1 && window.__acup.st.play.phase === "task" && window.__acup.st.single && window.__acup.st.single.id === {ch[1]["def"]}', timeout=60000)
        sv2 = ev(pg, '(() => { const s = window.__acup.st.single; return { D0: s.D0, BR0: s.BR0, S: s.S, sBR: s.sBR, R: s.R }; })()')
        step('11 next moment loads and matches Python', sv2 == ch[1]['ref'], (sv2, ch[1]['ref']))
        # answering "leave him where he is" needs no drag: the button is on the first screen and records the stored value of staying put
        pg.wait_for_function('!window.__acup.st.play.intro && !window.__acup.st.anim', timeout=30000); pg.wait_for_timeout(500)
        sb2 = ev(pg, '(() => { const e = document.getElementById("playStayBtn"), r = e.getBoundingClientRect(); return [!!e.offsetParent, r.top >= 0 && r.bottom <= innerHeight]; })()')
        step('11 the task shows "Leave him where he is" on the first screen', sb2 == [True, True], sb2)
        if sb2[0]:
            bb = pg.locator('#playStayBtn').bounding_box(); pg.mouse.click(bb['x'] + bb['width'] / 2, bb['y'] + bb['height'] / 2)
            pg.wait_for_function('window.__acup.st.play.vals.mine != null && !window.__acup.st.refining', timeout=120000)
            step('11 a click on it records staying put, the stored value bit for bit', ev(pg, 'window.__acup.st.play.vals.mine') == ch[1]['ref']['BR0'], (ev(pg, 'window.__acup.st.play.vals.mine'), ch[1]['ref']['BR0']))
            # from the end frame, All controls and then Back to the moments returns to that end frame, not to the task as practice
            for _ in range(8):
                if ev(pg, 'window.__acup.st.play.phase') == 'done': break
                nb = pg.locator('#playNext').bounding_box()
                if nb: pg.mouse.click(nb['x'] + nb['width'] / 2, nb['y'] + nb['height'] / 2)
                pg.wait_for_timeout(1500)
            pg.wait_for_function('window.__acup.st.play.phase === "done" && !window.__acup.st.anim', timeout=60000)
            kl = ev(pg, '[...document.querySelectorAll("#playBars .brow .bl")].slice(0, 2).map(e => e.textContent)')
            step('11 left in place, the visitor\'s row is named apart from staying put', len(kl) == 2 and kl[0] != kl[1] and kl[0] == ev(pg, 'window.I18N.en.barsKept'), kl)
            pg.click('#moreBtn'); pg.wait_for_timeout(800)
            back_lbl = ev(pg, 'document.getElementById("moreBtn").textContent')
            pg.click('#moreBtn'); pg.wait_for_function('window.__acup.st.play && window.__acup.st.play.phase === "done" && !window.__acup.st.anim', timeout=60000); pg.wait_for_timeout(600)
            bk = ev(pg, '[window.__acup.st.play.i, window.__acup.st.play.practice, window.__acup.st.play.vals.mine]')
            step('11 Back to the moments returns to the end frame the visitor left, not as practice', bk[0] == 1 and bk[1] is False and bk[2] == ch[1]['ref']['BR0'], (back_lbl, bk))
        pg.click('#moreBtn'); pg.wait_for_timeout(600)
        step('11 All controls leaves the play for the full page', ev(pg, '!window.__acup.st.play && !window.__acup.st.simple'))
        # 11b the rounds: round 1 ends on a card that asks whether the tool is always wrong; Play again opens round 2, which has a control
        # where the tool's advice holds; the control's end frame says so and, where the plan lands on the tool's spot, that the plan agrees
        r1 = [m for m in ch if m['round'] == 1]; r2 = [m for m in ch if m['round'] == 2]
        step('11b round 1 has two backfires and round 2 one backfire and one control', [m['kind'] for m in r1] == ['backfire', 'backfire'] and sorted(m['kind'] for m in r2) == ['backfire', 'holds'], [(m['round'], m['kind']) for m in ch[:4]])
        m2 = r1[1]
        pg.goto(BASE + f"?lang=en&round=1&m=2&step=done&drop={m2['ref']['S'][1]},{m2['ref']['S'][2]}"); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); wait_anim(pg); pg.wait_for_timeout(1000)
        pg.click('#playNext'); pg.wait_for_function('window.__acup.st.play.phase === "final"', timeout=30000); pg.wait_for_timeout(600)
        hook = ev(pg, 'document.getElementById("fHook").textContent')
        step('11b the round 1 card asks whether the tool is always wrong, next to Play again', hook == ev(pg, 'window.I18N.en.fHook') and ev(pg, '!!document.getElementById("fHook").offsetParent'), hook)
        fs = ev(pg, '''(() => { const ms = [...document.querySelectorAll("#fMoments .fmom")], a = document.getElementById("fAgain"), ra = a.getBoundingClientRect(), h = document.elementFromPoint(ra.left + ra.width / 2, ra.top + ra.height / 2);
            return [ms.length, ms.every(m => { const r = m.querySelector(".brows").getBoundingClientRect(); return r.top >= 0 && r.bottom <= innerHeight; }), ra.bottom <= innerHeight && !!h && (h === a || a.contains(h))]; })()''')
        step('11b the card\'s first screen shows both moments\' four bars and Play again, without scrolling', fs == [2, True, True], fs)
        shot(pg, '11b_round1_card')
        # scrolled to its end, the card's model line stands clear above the sticky button bar (a click there once landed on Play again)
        fh = ev(pg, '''(() => { const c = document.getElementById("finalCard"); c.scrollTop = c.scrollHeight; return new Promise(r => setTimeout(() => { const e = document.getElementById("fHonest"), q = e.getBoundingClientRect(), h = document.elementFromPoint(q.left + Math.min(40, q.width / 2), q.top + q.height / 2); r([!!e.offsetParent, !!h && (h === e || e.contains(h)), h ? (h.id || String(h.className)) : null]); }, 300)); })()''')
        step('11b scrolled to its end, the card shows its model line above the button bar', fh[0] and fh[1], fh)
        ev(pg, 'document.getElementById("finalCard").scrollTop = 0')
        pg.click('#fAgain'); pg.wait_for_function(f"window.__acup.st.play && window.__acup.st.play.round === 2 && window.__acup.st.play.phase === 'task' && window.__acup.st.single && window.__acup.st.single.id === {r2[0]['def']}", timeout=60000)
        step('11b Play again opens round 2 at its first moment, and the address says so', 'round=2' in ev(pg, 'location.search') and 'm=1' in ev(pg, 'location.search'), ev(pg, 'location.search'))
        hc = next(m for m in r2 if m['kind'] == 'holds'); jm = r2.index(hc) + 1
        pg.goto(BASE + f"?lang=en&round=2&m={jm}&step=done&drop={hc['ref']['S'][1]},{hc['ref']['S'][2]}"); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "done"', timeout=60000); wait_anim(pg); pg.wait_for_timeout(1000)
        sb3 = ev(pg, 'document.getElementById("playSub").textContent'); sv3 = ev(pg, '(() => { const s = window.__acup.st.single; return { D0: s.D0, BR0: s.BR0, S: s.S, sBR: s.sBR, R: s.R }; })()')
        step('11b the control loads with the plan for him alone and its stored values', sv3 == hc['ref'], (sv3, hc['ref']))
        step('11b the control\'s end frame says the static plan holds' + (', and that the robust plan agrees' if hc['agree'] else ''), 'static plan holds' in sb3 and (not hc['agree'] or 'plan agrees' in sb3) and 'trap' not in sb3, sb3)
        shot(pg, '11b_control_done')
        pg.click('#playNext'); pg.wait_for_function('window.__acup.st.play.phase === "final"', timeout=30000); pg.wait_for_timeout(600)
        note = ev(pg, 'document.getElementById("fNote").textContent'); hook2 = ev(pg, 'document.getElementById("fHook").textContent')
        step('11b the round 2 card says how the moment played was picked (the control only, opened from its address) and drops the hook', note.startswith('This one was picked') and 'better' in note and hook2 == '', (note[:60], hook2))
        # 12 a slow judge in the worker (the page served over HTTP, every answer of js/worker.js held back 9 s), in every engine: nothing is recorded
        #    while the judge works, then the visitor dropped exactly on the plan's spot or the tool's spot scores the stored value bit for bit
        from slowjudge import serve, slow_worker
        base, srv = serve(ROOT / 'web')
        for k, m in enumerate(ch[:2]):
            for lab, spot, want in (('plan', m['ref']['R'][1:], m['ref']['R'][0]), ('tool', m['ref']['S'][1:], m['ref']['sBR'])):
                cx = b.new_context(viewport=dict(width=1440, height=900)); slow_worker(cx, 9000); sp = cx.new_page()
                try:
                    sp.goto(base + f'index.html?round=1&m={k + 1}&step=done&drop={spot[0]!r},{spot[1]!r}', timeout=600000)
                    sp.wait_for_function('window.__acup && window.__acup.st.play && window.__acup.st.play.drop', timeout=120000); sp.wait_for_timeout(6000)
                    early = sp.evaluate('[window.__acup.st.play.vals.mine, document.getElementById("playHead").textContent]')
                    sp.wait_for_function('window.__acup.st.play.phase === "done" && window.__acup.st.play.vals.mine != null', timeout=600000, polling=1000)
                    got = sp.evaluate('window.__acup.st.play.vals.mine')
                except Exception as ex:
                    early, got = [None, str(ex)[:80]], None
                step(f'12 slow judge, moment {k + 1}, dropped on the {lab}\'s spot, nothing recorded while judging, then the stored value', early[0] is None and got == want, (early, got, want))
                cx.close()
        srv.shutdown()
        # 12 a slow machine (CPU throttled 20 times in Chromium): the visitor dropped exactly on the plan's spot or the tool's spot must score the stored
        #    value bit for bit, so the page never records the quick reply before the judge is in
        if KIND == 'chromium':
            for k, m in enumerate(ch[:2]):
                for lab, spot, want in (('plan', m['ref']['R'][1:], m['ref']['R'][0]), ('tool', m['ref']['S'][1:], m['ref']['sBR'])):
                    sp = b.new_page(viewport=dict(width=1440, height=900)); cdp = sp.context.new_cdp_session(sp)
                    cdp.send('Emulation.setCPUThrottlingRate', dict(rate=20))
                    try:
                        sp.goto(BASE + f'?round=1&m={k + 1}&step=done&drop={spot[0]!r},{spot[1]!r}', timeout=600000)
                        sp.wait_for_function('window.__acup && window.__acup.st.play && window.__acup.st.play.phase === "done" && window.__acup.st.play.vals.mine != null', timeout=600000, polling=1000)
                        got = sp.evaluate('[window.__acup.st.play.vals.mine, window.__acup.st.play.drop]')
                    except Exception as ex:
                        got = [None, str(ex)[:80]]
                    step(f'12 slow CPU, moment {k + 1}, dropped on the {lab}\'s spot, the recorded result is the stored value', got[0] == want, (got, want))
                    sp.close()
        b.close()
    rep['fails'] = fails
    rep['browser'] = KIND
    (OUT / f'walkthrough_{KIND}.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f'{len(rep["steps"]) - len(fails)}/{len(rep["steps"])} steps passed, errors {len(rep["errors"])}', flush=True)
    for e in rep['errors'][:10]:
        print('  ', e[:200])
    sys.exit(1 if fails or rep['errors'] else 0)


if __name__ == '__main__':
    main()
