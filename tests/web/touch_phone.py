"""
touch_phone.py, the page on a phone-sized screen driven only by touch
============================
Opens web/index.html in Chrome as a 390 x 844 phone (devicePixelRatio 3, touch screen, mobile viewport) and plays both moments with
real touch input (Chrome's input pipeline through the DevTools protocol, touchStart, touchMove, touchEnd; taps through Playwright's
touchscreen). It walks the spotlight guide by touch in three languages (tests/web/coach_walk.py), drags the defender, skips to the end, goes on to the next moment and the result card, then opens the full page, where it
drags a defender on the board and taps the reach slider and the fixed-reach switch. Last, for both moments, a slow phone (CPU throttled
20 times) and a slow judge (the page over HTTP, each worker answer held back 9 s, tests/web/slowjudge.py): a touch drop must not be recorded
while the judge works, and is then the page's own judge of the dropped spot. Each step prints ok or FAIL; screenshots go to the output folder.

Input   web/index.html and web/data (python -m acup.webdata)
Output  <out>/touch_*.png and <out>/touch_phone.json, one line per step on stdout

Usage
  python tests/web/touch_phone.py <out>
"""
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
BASE = (ROOT / 'web' / 'index.html').resolve().as_uri()
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'results/web_check'); OUT.mkdir(parents=True, exist_ok=True)
rep = dict(steps=[], errors=[])


def step(name, ok, detail=''):
    rep['steps'].append(dict(step=name, ok=bool(ok), detail=str(detail)[:300]))
    print(('ok   ' if ok else 'FAIL ') + name + ('' if ok else f'  {detail}'), flush=True)


def run():
    with sync_playwright() as p:
        b = p.chromium.launch(channel='chrome')
        ctx = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True)
        pg = ctx.new_page(); cdp = ctx.new_cdp_session(pg); pg.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}""")   # the main walk plays with the guide seen; the guide has its own walk at the end
        pg.on('pageerror', lambda e: rep['errors'].append(str(e)))
        ev = pg.evaluate

        def tap_el(sel):   # scrolled into view first, as a visitor would scroll down to it
            pg.locator(sel).scroll_into_view_if_needed(); pg.wait_for_timeout(250)
            bb = pg.locator(sel).bounding_box(); pg.touchscreen.tap(bb['x'] + bb['width'] / 2, bb['y'] + bb['height'] / 2)

        def drag(x0, y0, x1, y1, n=12):
            cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=x0, y=y0)]))
            for k in range(1, n + 1):
                cdp.send('Input.dispatchTouchEvent', dict(type='touchMove', touchPoints=[dict(x=x0 + (x1 - x0) * k / n, y=y0 + (y1 - y0) * k / n)])); pg.wait_for_timeout(16)
            cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))

        def at(x, y):   # pitch metres to page pixels
            return ev(f'(() => {{ const q = window.__acup.toPx({x}, {y}), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')

        def pos(pid):
            return ev(f'(() => {{ const p = window.__acup.current.players.get({pid}); return [p.x, p.y]; }})()')

        def moment(k):
            pg.wait_for_function(f'window.__acup.st.play && window.__acup.st.play.i === {k} && window.__acup.st.play.phase === "task" && window.__acup.st.single && !window.__acup.st.anim', timeout=30000); pg.wait_for_timeout(800)
            sid = ev('window.__acup.st.single.id')
            pg.screenshot(path=str(OUT / f'touch_m{k + 1}_task.png'))
            ev('window.scrollTo(0, 0)'); pg.wait_for_timeout(250)
            sb = ev('(() => { const e = document.getElementById("playStayBtn"), r = e.getBoundingClientRect(); return [!!e.offsetParent, Math.round(r.top), Math.round(r.bottom), innerHeight]; })()')
            step(f'moment {k + 1} "Leave him where he is" is on the first screen, without scrolling', sb[0] and sb[1] >= 0 and sb[2] <= sb[3], sb)
            x, y = pos(sid); ball = ev('window.__acup.st.pass.rec.ball')
            d = ((ball[0] - x) ** 2 + (ball[1] - y) ** 2) ** 0.5
            tx, ty = x + (ball[0] - x) / d * 2.0, y + (ball[1] - y) / d * 2.0   # two metres towards the ball
            ev('window.scrollTo(0, 0)'); pg.wait_for_timeout(250)
            (x0, y0), (x1, y1) = at(x, y), at(tx, ty)
            drag(x0, y0, x1, y1)
            try: pg.wait_for_function('window.__acup.st.play.vals.mine != null && !window.__acup.st.refining', timeout=30000); ok = True
            except Exception: ok = False
            v = ev('window.__acup.st.play.vals'); dr = ev('window.__acup.st.play.drop'); raw = ev('window.__acup.st.play.raw'); at_s = ev('window.__acup.st.play.at')
            step(f'moment {k + 1} a touch drag of the defender sets his spot and the attack reacts', ok and dr is not None, (dr, v))
            moved = raw and ((raw[0] - tx) ** 2 + (raw[1] - ty) ** 2) ** 0.5   # where the finger lifted, to the centimetre (the spot itself moves onto the tool's spot within a metre of it)
            step(f'moment {k + 1} the dropped spot is where the finger lifted (within 0.3 m), or the tool\'s spot when that is within a metre', moved is not None and moved < 0.3, (moved, at_s))
            pg.screenshot(path=str(OUT / f'touch_m{k + 1}_mine.png'))
            try: pg.wait_for_function('window.__acup.st.play.holdMine === true', timeout=30000); pg.wait_for_timeout(2500); held = ev('[window.__acup.st.play.phase, document.getElementById("playRetry").textContent]')
            except Exception: held = None
            step(f'moment {k + 1} the replay holds on the visitor\'s own beat and offers Continue', held == ['mine', 'Continue'], held)
            pg.wait_for_timeout(300); tap_el('#playNext')   # during the replay this button skips to the end
            pg.wait_for_function('window.__acup.st.play.phase === "done" && window.__acup.st.replyDone && !window.__acup.st.anim', timeout=30000); pg.wait_for_timeout(1200)
            r = ev('[document.getElementById("playHead").textContent, document.getElementById("playSub").textContent, window.__acup.st.play.vals]')
            step(f'moment {k + 1} a tap on Skip to the end shows the end frame with its verdict', r[0] and 'Your spot' in r[0] + ' ' + r[1], r[:2])
            ev('window.scrollTo(0, 0)'); pg.wait_for_timeout(300)
            nb = ev('(() => { const r = document.getElementById("playNext").getBoundingClientRect(); return [Math.round(r.top), Math.round(r.bottom), innerHeight]; })()')
            step(f'moment {k + 1} the end frame\'s Next button is on the first screen, without scrolling', nb[0] >= 0 and nb[1] <= nb[2], nb)
            sc = ev('''(() => { const v = window.__acup.st.play.vals, f3 = x => (Math.abs(x) < 0.0005 ? 0 : x * 100).toFixed(1) + '%', want = { mine: v.mine, stay: v.stay, tool: v.staticReact, plan: v.robust };
                const rows = [...document.querySelectorAll("#playBars .brow")].map(r => { const b = r.querySelector(".bl"), bv = r.querySelector(".bv"), x = want[r.dataset.w];
                  return { w: r.dataset.w, on: r.classList.contains("on"), val: bv.childNodes[0] ? bv.childNodes[0].textContent : "", want: x == null ? null : f3(x), k: x ? parseFloat(r.querySelector(".bf").style.width) / x : null, cut: b.scrollWidth > b.clientWidth + 1 }; });
                const ks = rows.map(r => r.k).filter(k => k != null), spread = ks.length ? Math.max(...ks) / Math.min(...ks) : 9;
                return { rows, bad: rows.filter(r => !r.on || r.val !== r.want || r.cut).map(r => r.w), spread }; })()''')
            step(f'moment {k + 1} on the phone the four bars carry the four results, drawn to one scale from zero, and no label is cut', not sc['bad'] and sc['spread'] < 1.001, sc)
            if 'counts as' in r[1]:
                step(f'moment {k + 1} the verdict never says the spot "counts as" the tool\'s', False, r[1][:160])
            pg.screenshot(path=str(OUT / f'touch_m{k + 1}_done.png'))
            # the view cells as the end frame opens, without scrolling: each is the element under its centre, and a tap there switches the view
            for cell, want in (('#pvTool', 'S'), ('#pvMine', 'mine')):
                h = ev(f'''(() => {{ const b = document.querySelector("{cell}"), r = b.getBoundingClientRect(), e = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2); return [r.left + r.width / 2, r.top + r.height / 2, !!e && (e === b || b.contains(e))]; }})()''')
                cdp.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=h[0], y=h[1])])); pg.wait_for_timeout(60); cdp.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
                pg.wait_for_function('window.__acup.st.replyDone && !window.__acup.st.anim', timeout=30000); pg.wait_for_timeout(300)
                step(f'moment {k + 1} the end frame\'s {cell[3:]} cell is in sight and a tap on it, without scrolling, switches the view', h[2] and ev('window.__acup.st.play.show') == want, (h, ev('window.__acup.st.play.show')))
            step(f'moment {k + 1} a tap on Your spot shows his spot again', ev('window.__acup.st.play.show') == 'mine', ev('window.__acup.st.play.show'))
            return sid, r

        pg.goto(BASE); pg.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play', timeout=90000)
        step('the phone opens on the first moment, on the board', ev('[window.__acup.st.play.i, window.__acup.st.mode]') == [0, '2d'], ev('[window.__acup.st.play.i, window.__acup.st.mode]'))
        pg.wait_for_function('window.__acup.st.play.phase === "task" && !window.__acup.st.anim', timeout=30000); pg.wait_for_timeout(900)
        tk = ev('''(() => { const a = window.__acup, ro = a.st.M.roster, nm = id => (ro.find(p => p.id === id) || {}).name, logs = (a.st.labelLog || []).map(l => l.s);
            return { sub: document.getElementById("playSub").textContent, want: [a.st.single.id, a.st.pass.rec.passer, a.st.play.threat].filter(x => x != null).map(nm).sort(), named: ro.map(p => p.name).filter(n => n && logs.some(s => s === n || s.endsWith(' ' + n))).sort() }; })()''')
        step('the task card says first what the static plan is, with no one-metre rule yet', tk['sub'].startswith('You play against the static plan') and 'within a metre' not in tk['sub'], tk['sub'][:120])
        step('the phone\'s task board names three men, the defender, the passer and the main threat', len(tk['want']) == 3 and tk['named'] == tk['want'], (tk['want'], tk['named']))
        s1, _ = moment(0)
        pg.wait_for_timeout(1000); tap_el('#playNext')
        s2, _ = moment(1)
        want = ev('window.__acup.D.index.challenge.filter(m => m.round === 1).map(m => m.def)')
        step('the two moments are those of round 1 (H. Steele and T. Uskok)', [s1, s2] == want, ([s1, s2], want))
        pg.wait_for_timeout(1000); tap_el('#playNext')
        pg.wait_for_function('window.__acup.st.play.phase === "final"', timeout=20000); pg.wait_for_timeout(1200)
        fc = ev('[document.getElementById("fHead").textContent, !!document.querySelector("#fWorse svg"), (document.querySelector("#fWorse .fwt") || {}).textContent, (document.querySelector("#fWorse .fgain") || {}).textContent, document.querySelectorAll("#fMoments .fmom .brow").length, document.querySelectorAll("#fAllBars .brow").length]')
        step('the result card shows the moments as four bars each, the finding as three bars, the chart with its title and the weighted gain', fc[0] and fc[1] and fc[2] and fc[3] and 'Weighted by how far real receivers' in fc[3] and fc[4] == 8 and fc[5] == 3, fc)
        sw = ev('[document.documentElement.scrollWidth, window.innerWidth]')
        step('no horizontal scroll on the result card', sw[0] <= sw[1] + 1, sw)
        ev('(() => { const c = document.querySelector(".fcard"); c.scrollTop = c.scrollHeight; })()'); pg.wait_for_timeout(500)
        hd = ev('''["fNote", "fHonest"].map(id => { const t = document.getElementById(id); t.scrollIntoView({ block: "nearest" }); const r = t.getBoundingClientRect(), e = document.elementFromPoint(r.left + 8, r.top + r.height / 2); return !!e && t.contains(e); })''')
        step('scrolled to the bottom of the result card, its two notes at the foot are not covered', hd and all(hd), hd)
        pg.screenshot(path=str(OUT / 'touch_final.png'), full_page=True)
        tap_el('#fExplore'); pg.wait_for_function('!window.__acup.st.play', timeout=20000); pg.wait_for_timeout(1500)
        step('Explore every pass leaves the play for the full page', ev('[!window.__acup.st.play, window.__acup.st.simple]') == [True, False], ev('[!window.__acup.st.play, window.__acup.st.simple]'))
        step('Explore every pass opens the list of matches and passes', ev('document.getElementById("drawer").classList.contains("open")'))
        tap_el('#sceneBtn'); pg.wait_for_timeout(400)   # the visitor closes the list to work on this pass
        # the full page: drag a defender with a finger
        pg.evaluate('window.scrollTo(0, 0)'); pg.wait_for_timeout(300)
        did = ev('(() => { const R = window.__acup.st.pass.res; const d = R.defs.find(q => q.det) || R.defs[0]; return d.id; })()')
        x, y = pos(did); (x0, y0), (x1, y1) = at(x, y), at(x + 1.5, y - 1.0)
        drag(x0, y0, x1, y1)
        try: pg.wait_for_function('window.__acup.st.mine && !window.__acup.st.mine.refining && !window.__acup.st.refining', timeout=30000); ok = True
        except Exception: ok = False
        m = ev('window.__acup.st.mine ? [window.__acup.st.mine.D, window.__acup.st.mine.BR, document.querySelector("#nBRM .v").textContent] : null')
        step('a touch drag on the board gives the visitor\'s own row with the judged number', ok and m and m[2].endswith('%'), m)
        pg.screenshot(path=str(OUT / 'touch_board_mine.png'), full_page=True)
        pg.locator('#sReach').scroll_into_view_if_needed(); pg.wait_for_timeout(300)
        bb = pg.locator('#sReach').bounding_box(); pg.touchscreen.tap(bb['x'] + bb['width'] * 0.21, bb['y'] + bb['height'] / 2); pg.wait_for_timeout(600)
        rv = ev('[document.getElementById("vReach").textContent, document.getElementById("reachNote2").textContent, document.querySelector("#nBRM .v").textContent]')
        step('a tap on the reach slider moves it and the sentence follows', rv[0].replace('\u00a0', ' ') != '3.5 m' and rv[0] in rv[1], rv)
        try: pg.wait_for_function('window.__acup.st.mine && window.__acup.st.mine.byRad && window.__acup.st.mine.byRad[window.__acup.st.reachIdx] != null', timeout=60000); pg.wait_for_timeout(400)
        except Exception: pass
        own = ev('(() => { const a = window.__acup.st; const v = a.mine && a.mine.byRad ? a.mine.byRad[a.reachIdx] : null; return [document.querySelector("#nBRM .v").textContent, v]; })()')
        step('the visitor\'s own row gives his spot judged at that reach, like the other rows', own[1] is not None and own[0] == f"{own[1] * 100:.1f}%", own)
        tap_el('#frToggle'); pg.wait_for_timeout(500)
        step('a tap on the advanced switch shows the fixed-reach row', ev('getComputedStyle(document.getElementById("toFR")).display') != 'none')
        tap_el('#toFR'); pg.wait_for_timeout(3500)
        step('a tap on that row puts the defence on the fixed-reach plan', ev('window.__acup.st.setup') == 'FR', ev('window.__acup.st.setup'))
        sw = ev('[document.documentElement.scrollWidth, window.innerWidth]')
        step('no horizontal scroll on the full page', sw[0] <= sw[1] + 1, sw)
        pg.screenshot(path=str(OUT / 'touch_board_fr.png'), full_page=True)
        # "Leave him where he is" with a tap, no drag: the result is the stored value of staying put
        c4 = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True)
        p4 = c4.new_page(); p4.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}"""); p4.on('pageerror', lambda e: rep['errors'].append(str(e)))
        p4.goto(BASE + '?round=1&m=2'); p4.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "task" && !window.__acup.st.play.intro && !window.__acup.st.anim', timeout=90000); p4.wait_for_timeout(800)
        bb = p4.locator('#playStayBtn').bounding_box(); p4.touchscreen.tap(bb['x'] + bb['width'] / 2, bb['y'] + bb['height'] / 2)
        try: p4.wait_for_function('window.__acup.st.play.vals.mine != null && !window.__acup.st.refining', timeout=60000); ok = True
        except Exception: ok = False
        st4 = p4.evaluate('[window.__acup.st.play.vals.mine, window.__acup.st.single.BR0]')
        step('a tap on "Leave him where he is" records staying put, the stored value bit for bit', ok and st4[0] == st4[1], st4)
        c4.close()
        # a slow phone (CPU throttled 20 times): a touch drop near the plan's spot is recorded only once the judge is in, so the recorded
        # result equals the page's own judge of the dropped spot, run afresh
        for k in (1, 2):
            c2 = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True)
            p2 = c2.new_page(); p2.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}"""); cd2 = c2.new_cdp_session(p2); p2.on('pageerror', lambda e: rep['errors'].append(str(e)))
            p2.goto(BASE + f'?round=1&m={k}'); p2.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "task" && !window.__acup.st.anim', timeout=90000); p2.wait_for_timeout(800)
            cd2.send('Emulation.setCPUThrottlingRate', dict(rate=20))
            sid, plan = p2.evaluate('[window.__acup.st.single.id, window.__acup.st.single.R.slice(1)]')
            x, y = p2.evaluate(f'(() => {{ const p = window.__acup.current.players.get({sid}); return [p.x, p.y]; }})()')
            q0 = p2.evaluate(f'(() => {{ const q = window.__acup.toPx({x}, {y}), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')
            q1 = p2.evaluate(f'(() => {{ const q = window.__acup.toPx({plan[0]}, {plan[1]}), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')
            cd2.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=q0[0], y=q0[1])]))
            for i in range(1, 13):
                cd2.send('Input.dispatchTouchEvent', dict(type='touchMove', touchPoints=[dict(x=q0[0] + (q1[0] - q0[0]) * i / 12, y=q0[1] + (q1[1] - q0[1]) * i / 12)]))
            cd2.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
            try:
                p2.wait_for_function('window.__acup.st.play.vals.mine != null', timeout=600000, polling=1000)
                got = p2.evaluate('[window.__acup.st.play.vals.mine, window.__acup.judgeSingleNow(window.__acup.st.play.drop), window.__acup.st.play.drop]')
            except Exception as ex:
                got = [None, None, str(ex)[:80]]
            step(f'slow phone, moment {k}, a touch drop near the plan\'s spot is recorded as the judged value', got[0] is not None and got[0] == got[1], got)
            c2.close()
        # a slow judge in the worker (the page served over HTTP, every worker answer held back 9 s): a touch drop near the plan's spot is not
        # recorded while the judge works, and then equals the page's own judge of the dropped spot
        from slowjudge import serve, slow_worker
        base, srv = serve(ROOT / 'web')
        for k in (1, 2):
            c3 = b.new_context(viewport=dict(width=390, height=844), device_scale_factor=3, is_mobile=True, has_touch=True); slow_worker(c3, 9000)
            p3 = c3.new_page(); p3.add_init_script("""try { localStorage.setItem('acup_coach', '1'); localStorage.setItem('acup_coach_more', '1'); } catch (e) {}"""); cd3 = c3.new_cdp_session(p3); p3.on('pageerror', lambda e: rep['errors'].append(str(e)))
            p3.goto(base + f'index.html?round=1&m={k}', timeout=600000); p3.wait_for_function('window.__acup && window.__acup.ready && window.__acup.st.play && window.__acup.st.play.phase === "task" && !window.__acup.st.anim', timeout=120000); p3.wait_for_timeout(800)
            sid, plan = p3.evaluate('[window.__acup.st.single.id, window.__acup.st.single.R.slice(1)]')
            x, y = p3.evaluate(f'(() => {{ const p = window.__acup.current.players.get({sid}); return [p.x, p.y]; }})()')
            q0 = p3.evaluate(f'(() => {{ const q = window.__acup.toPx({x}, {y}), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')
            q1 = p3.evaluate(f'(() => {{ const q = window.__acup.toPx({plan[0]}, {plan[1]}), r = document.getElementById("top").getBoundingClientRect(); return [q[0] + r.left, q[1] + r.top]; }})()')
            cd3.send('Input.dispatchTouchEvent', dict(type='touchStart', touchPoints=[dict(x=q0[0], y=q0[1])]))
            for i in range(1, 13):
                cd3.send('Input.dispatchTouchEvent', dict(type='touchMove', touchPoints=[dict(x=q0[0] + (q1[0] - q0[0]) * i / 12, y=q0[1] + (q1[1] - q0[1]) * i / 12)]))
            cd3.send('Input.dispatchTouchEvent', dict(type='touchEnd', touchPoints=[]))
            p3.wait_for_timeout(5000)
            early = p3.evaluate('[window.__acup.st.play.vals.mine, document.getElementById("playHead").textContent]')
            try:
                p3.wait_for_function('window.__acup.st.play.vals.mine != null', timeout=600000, polling=1000)
                got = p3.evaluate('[window.__acup.st.play.vals.mine, window.__acup.judgeSingleNow(window.__acup.st.play.drop)]')
            except Exception as ex:
                got = [None, str(ex)[:80]]
            step(f'slow judge, moment {k}, a touch drop is not recorded while judging and then equals the judge of the dropped spot', early[0] is None and got[0] is not None and got[0] == got[1], (early, got))
            c3.close()
        srv.shutdown()
        # the spotlight guide of a first visit, walked by touch in three languages, each in a fresh phone context
        from coach_walk import walk as coach_walk, extras as coach_extras, more_walk as coach_more, step_ok
        for lang in ('en', 'zh', 'es'):
            cw, cdone = coach_walk(b, BASE, lang, phone=True)
            step(f'{lang} on the phone the spotlight guide, six steps done by touch (drag, Got it, Continue, Got it, the static plan\'s view, the last button): each hole lit on its own element, every grid point outside it and the strap on the dimmed layer (at least 60%), the strap clear of the hole, on screen, within 24 px with its white line, no line of it ending on one or two characters, the first step\'s name tag and number chip above the dimmed layer, the Chinese note\'s digits as tall as its characters, then remembered', cdone and len(cw) == 6 and [r['k'] for r in cw] == [0, 1, 2, 3, 4, 5] and all(step_ok(r) for r in cw), cw)
        ce = coach_extras(b, BASE, 'en', phone=True)
        step('on the phone the guide\'s other paths by touch: Leave him where he is answers step 1, Skip closes it and it is remembered, ? opens it again at the step that fits the screen (the hold at 2, the end frame at 4, the task at 1), Skip closes it, a seen guide does not open by itself', all(ce.values()), ce)
        for lang in ('en', 'zh', 'es'):
            cm, cr = coach_more(b, BASE, lang, phone=True)
            step(f'on the phone {lang} the result card\'s own step by touch: it comes by itself the first time, All data and controls alone lit (every check of a step), a real press ends it and opens the full page, reloaded the card opens without it, ? on the card shows it again', all(cm.values()), (cm, cr))
        b.close()
    step('no page errors', not rep['errors'], rep['errors'])


if __name__ == '__main__':
    run()
    n = sum(s['ok'] for s in rep['steps'])
    (OUT / 'touch_phone.json').write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(f'{n}/{len(rep["steps"])} steps passed')
