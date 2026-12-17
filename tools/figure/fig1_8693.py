"""
fig1_8693.py, the offside-trap pass 2010085 8_693, one of the page's featured passes, where the static plan sets an offside trap and the striker breaks it with half a step back
============================
The edge of the penalty area in match 2010085, event 8_693 (Melbourne City v Central Coast Mariners, 65th minute, A. Kuen on the ball,
M. Caputo the real target). Small grey dots are where the defenders stood; the orange dot is the static plan's spot for the centre-back
T. Sainsbury and the magenta diamond his spot under the robust plan (half real movement, half the reaction; lam 0.5), each joined to
where he stood. Both plans move six defenders; only Sainsbury's two spots are drawn, the other five where they stood. Open circles are
attackers, the thick circle is Caputo after his reaction when the attackers can move 0.875 m (the same point against the static and the
robust plan), and the dotted line is the pass from the ball to that point. The thin dashed line across the picture is the offside
line under the static plan (the second-last defender once Sainsbury has stepped up, named from the match file as now the last
defender): Caputo stands about 0.6 m beyond it and is back level with it after half a step. Sainsbury's name sits where he stood, the
grey line to his static spot bends round Caputo, the attacking direction is at the top left and a 1 m scale bar at the bottom left.
Under the pitch, per set-up, the chance of a shot with the attack frozen and when the attackers can move 0.9 m (the values at 3.5 m
are in results/evidence/figure1_2010085_8_693.json and numbers.json, not in the figure). The reaction is computed here as everywhere (the larger of
the solver's reaction and the reaction on a grid of step rad / 28); the values are the stored ones. The gaps from Sainsbury to the
pass line are written to results/evidence/figure1_2010085_8_693.json for numbers.json.

Input   results/passes.jsonl (all 22 players and the ball), results/engine/engine_passes.jsonl (the six defenders' actual and static spots,
        the values of staying put and the static plan), results/robust/blend_plan/per_pass_lam0.5.jsonl (the robust plan's spots and
        values), results/evidence/cases.json (names and match time), the match file under ACUP_DATA (the last defender's name)
Output  docs/figures/fig1_2010085_8_693.png, <results>/evidence/figure1_2010085_8_693.json (the featured pass of the 3-minute video is
        cases.FEATURED[0], drawn on the pitch by tools/figure/fig1.py; this script draws the offside-trap pass, which the page lists among its
        featured passes and KNOWN_ISSUES.md describes, and writes the offside geometry those sentences quote)

Usage
  PYTHONPATH=src python tools/figure/fig1_8693.py
  PYTHONPATH=src python tools/figure/fig1_8693.py --results <folder>     (scripts/reproduce.sh passes its RESULTS folder)
"""
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from mplsoccer import VerticalPitch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"   # the results folder; --results (or RESULTS, as scripts/reproduce.sh sets it) points elsewhere
sys.path.insert(0, str(REPO / "src"))
OUT = REPO / "docs" / "figures" / "fig1_2010085_8_693.png"
MATCH, EVENT = 2010085, "8_693"
RUNNER = "M. Caputo"             # the receiver who steps back half a step
COVER = "T. Sainsbury"           # the defender who decides the outcome
X_MIN, X_MAX, Y_LO, Y_HI = 22.5, 37.5, -2.5, 28.5   # view (m), x towards the goal, to 1.5 m outside the penalty area line
R_MARK = 0.3                     # radius of a player marker (m); lines stop at its edge
REACH = 0.875                    # the reaction drawn
J_REACH, J_FULL = 1, 4           # positions of 0.875 m and 3.5 m in by_radius
LANE_TRIM = 2.0                  # metres left out at each end of the pass line, as the lane term of the pass success model
GREY = sp.GREY

# one colour and marker per object; magenta is the page's --signal colour, for the robust plan only
SEM = {
    "static": "#c24e00",            # the static plan's spot, filled orange dot
    "stood": GREY["mid"],           # where a defender stood, small grey dot
    "robust": "#ff1f8f",            # the robust spot, magenta diamond
    "attack": GREY["ink"],          # attackers, open circles with a black edge
    "line": GREY["mid"],            # joining line
}
DOT_PASS = (0, (0.6, 1.6))          # the pass line, dotted
DASH_OFF = (0, (4, 2.5))            # the offside line, dashed


def find(path):
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r["match"] == MATCH and r["event_id"] == EVENT:
                return r
    raise SystemExit(f"{MATCH} {EVENT} is not in {path}")


def trim(p, q, r0=R_MARK, r1=R_MARK):
    """The segment p to q shortened at each end, so a line stops at the markers' edges."""
    d = math.dist(p, q)
    if d <= r0 + r1:
        return p, q
    ux, uy = (q[0] - p[0]) / d, (q[1] - p[1]) / d
    return (p[0] + ux * r0, p[1] + uy * r0), (q[0] - ux * r1, q[1] - uy * r1)


def lane_gap(p, a, b, trim_m=LANE_TRIM):
    """Distance from p to the segment a to b with trim_m metres left out at each end (the lane term's distance)."""
    L = math.dist(a, b)
    ux, uy = (b[0] - a[0]) / L, (b[1] - a[1]) / L
    t = min(max((p[0] - a[0]) * ux + (p[1] - a[1]) * uy, trim_m), L - trim_m)
    return math.hypot(p[0] - (a[0] + t * ux), p[1] - (a[1] + t * uy))


def reactions(rec, eng, bl):
    """The four receivers' spots after the reaction within REACH to staying put, the static plan and the robust plan."""
    from acup.converged import JUDGE_DIV, fine_reply, movers, steps
    from acup.danger import load_model
    from acup.engine import Config
    from acup.grid_converge import CAP, reply
    M, cfg = load_model(), Config()
    sc, args, dfn, rcv, dcx, dcy, rcx, rcy = movers(rec, M, cfg)
    assert [int(sc.def_ids[k]) for k in dfn] == [d["id"] for d in eng["defs"]]
    att, de = sc.att, sc.def_
    act = de[dfn, :2].copy()
    agx, agy, ox, oy = steps(REACH)
    st = np.zeros(2, dtype=np.int64)
    out = {}
    for k, pos in (("stay", act), ("S", np.array([d["S"] for d in eng["defs"]])), ("B", np.array(bl["spots"]))):
        de[dfn, :2] = pos
        p1, p2 = np.empty((len(rcv), 2)), np.empty((len(rcv), 2))
        vo = reply(att, de, *args, rcv, rcx, rcy, agx, agy, cfg.att_rounds, True, ox, oy, REACH, CAP, p1, st)
        vf = fine_reply(att, de, args, rcv, rcx, rcy, REACH, cfg.att_rounds, JUDGE_DIV, p2, st)
        out[k] = dict(value=float(max(vo, vf)), at=(p1 if vo >= vf else p2).tolist())
        de[dfn, :2] = act
    return [int(sc.att_ids[k]) for k in rcv], out


def main():
    global RES
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS", str(RES)), help="the results folder (default results/, or RESULTS)")
    RES = Path(ap.parse_args().results)
    if not any(f'"event_id": "{EVENT}"' in line and json.loads(line)["match"] == MATCH for line in open(RES / "engine/engine_passes.jsonl")):
        print(f"{MATCH} {EVENT} is not in {RES / 'engine'} (a run over some of the matches), the offside-trap pass not drawn", flush=True)
        return
    eng = find(RES / "engine/engine_passes.jsonl")
    rec = find(RES / "passes.jsonl")
    bl = find(RES / "robust/blend_plan/per_pass_lam0.5.jsonl")
    case = next(c for c in json.loads((RES / "evidence/cases.json").read_text())["cases"]["featured"] if c["match"] == MATCH and c["event_id"] == EVENT)
    s = rec["sgn"]
    fl = lambda p: (s * p[0], s * p[1])  # noqa: E731
    inview = lambda p: X_MIN + 0.4 < p[0] < X_MAX - 0.4 and Y_LO + 0.4 < p[1] < Y_HI - 0.4  # noqa: E731

    name = {d["id"]: d["name"] for d in case["defenders"]} | {a["id"]: a["name"] for a in case["receivers"]}
    from acup.data import data_root
    mj = json.loads((data_root() / "matches" / str(MATCH) / f"{MATCH}_match.json").read_text())
    names_all = {p["id"]: p["short_name"] for p in mj["players"]}
    defs = eng["defs"]
    bspot = {d["id"]: q for d, q in zip(defs, bl["spots"])}
    cover = next(d for d in defs if name[d["id"]] == COVER)
    recs, R = reactions(rec, eng, bl)
    k_run = next(i for i, pid in enumerate(recs) if name[pid] == RUNNER)
    assert rec["target"] == recs[k_run] and case["target"] == RUNNER, "the real pass did not go to him"
    reply = {k: fl(R[k]["at"][k_run]) for k in ("stay", "S", "B")}
    assert math.dist(reply["S"], reply["B"]) < 1e-6, "his reactions to the static and the robust plan differ, the figure needs redesigning"
    by = dict(stay=eng["by_radius"]["stay"], S=eng["by_radius"]["S"], B=bl["by_radius"])
    for k in by:                                   # the reaction computed here gives back the stored value
        assert abs(R[k]["value"] - by[k][J_REACH]) < 1e-9, k
    det = {p[0]: p[7] for p in rec["players"]}

    sp.use()
    W_MM = 116.0
    mm_per_m = W_MM / (Y_HI - Y_LO)
    H_MM = (X_MAX - X_MIN) * mm_per_m
    fig = sp.figure(round(H_MM + 26.5, 1), 120)
    ax = sp.ax_mm(fig, 2, 2, W_MM, H_MM)
    # vertical pitch, the positive y side on the left; a negative pad_top crops the stretch inside the goal line
    pitch = VerticalPitch(pitch_type="skillcorner", pitch_length=105, pitch_width=68, half=True,
                          line_color=GREY["ink"], linewidth=0.7, goal_type="box", spot_scale=0,
                          pad_top=-(52.5 - X_MAX), pad_bottom=-X_MIN, pad_left=-(34 - Y_HI), pad_right=-(34 + Y_LO))
    pitch.draw(ax=ax)
    lab = dict(fontsize=6, color=GREY["ink"], gid="direct_label")
    note = dict(fontsize=5.5, color=GREY["dark"], gid="direct_label")
    drawn = []
    pitch.text(X_MAX - 0.75, 0.6, "penalty area", ax=ax, ha="center", va="center", **note)

    # the offside line under the static plan, the second-last defender once Sainsbury has stepped up
    pos_S = {p[0]: fl((p[1], p[2])) for p in rec["players"] if not p[5]}
    pos_S.update({d["id"]: fl(d["S"]) for d in defs})
    x_off = sorted((q[0] for q in pos_S.values()), reverse=True)[1]
    pos_act = {p[0]: fl((p[1], p[2])) for p in rec["players"] if not p[5]}
    x_off_act = sorted((q[0] for q in pos_act.values()), reverse=True)[1]
    a0 = fl(next((p[1], p[2]) for p in rec["players"] if p[0] == rec["target"]))
    assert a0[0] > x_off + 0.2 and a0[0] <= x_off_act + 0.2, "the offside situation is not the one the caption describes"
    pitch.lines(x_off, Y_LO + 0.3, x_off, Y_HI - 0.3, ax=ax, color=SEM["static"], lw=0.6, ls=DASH_OFF, zorder=2.5)
    pitch.text(x_off + 0.7, Y_LO + 0.6, "offside line under the static plan", ax=ax, ha="right", va="center", **note)
    last = next(pid for pid, q in pos_S.items() if abs(q[0] - x_off) < 1e-9)
    pitch.text(x_off - 0.7, pos_S[last][1] + 0.3, f"{names_all[last]}, now the last defender", ax=ax, ha="right", va="center", **note)
    # a 1 m scale bar and the attacking direction
    sx, sy = X_MIN + 1.0, Y_HI - 1.2
    pitch.lines(sx, sy, sx, sy - 1.0, ax=ax, color=GREY["ink"], lw=0.9, zorder=3)
    pitch.text(sx + 0.6, sy - 0.5, "1 m", ax=ax, ha="center", va="center", **note)
    pitch.arrows(X_MAX - 2.6, Y_HI - 1.0, X_MAX - 0.9, Y_HI - 1.0, ax=ax, color=GREY["ink"], width=0.7, headwidth=4.5, headlength=4.5, zorder=3)
    pitch.text(X_MAX - 1.75, Y_HI - 2.2, "to goal", ax=ax, ha="center", va="center", **note)

    # the pass line, from the ball to Caputo after his step back
    ball = fl(rec["ball"])
    a, b = trim(ball, reply["S"], 0.22, R_MARK + 0.1)
    pitch.lines(a[0], a[1], b[0], b[1], ax=ax, color=SEM["attack"], lw=0.7, ls=DOT_PASS, zorder=3.5)

    # defenders: every outfield defender in view where he stood; Sainsbury's two spots
    for pid, x, y, vx, vy, is_att, gk, _ in rec["players"]:
        p = fl((x, y))
        if not is_att and not gk and inview(p):
            pitch.scatter(p[0], p[1], ax=ax, s=10, color=SEM["stood"], edgecolor="white", linewidth=0.4, zorder=6)
            drawn.append(pid)
    ca, cS, cB = fl(cover["act"]), fl(cover["S"]), fl(bspot[cover["id"]])
    h1 = reply["S"]
    assert inview(ca) and inview(cS) and inview(cB)
    # the grey line from where he stood to his static spot, a curve bulging away from Caputo so it does not cross his two circles
    mx, my = (ca[0] + cS[0]) / 2, (ca[1] + cS[1]) / 2
    nx, ny = -(cS[1] - ca[1]), cS[0] - ca[0]
    nl = math.hypot(nx, ny)
    sgn_c = 1.0 if ((h1[0] - mx) * nx + (h1[1] - my) * ny) > 0 else -1.0
    cx, cy = mx + sgn_c * nx / nl * 3.0, my + sgn_c * ny / nl * 3.0
    ts = [i / 30 for i in range(31)]
    bx = [(1 - u) ** 2 * ca[0] + 2 * (1 - u) * u * cx + u ** 2 * cS[0] for u in ts]
    by_ = [(1 - u) ** 2 * ca[1] + 2 * (1 - u) * u * cy + u ** 2 * cS[1] for u in ts]
    keep = [i for i in range(31) if math.dist((bx[i], by_[i]), ca) > 0.18 and math.dist((bx[i], by_[i]), cS) > 0.33]
    pitch.plot([bx[i] for i in keep], [by_[i] for i in keep], ax=ax, color=SEM["line"], lw=0.7, zorder=4)
    pitch.scatter(cS[0], cS[1], ax=ax, s=42, color=SEM["static"], zorder=5, linewidth=0)
    p, q = trim(ca, cB, 0.18, 0.4)
    pitch.lines(p[0], p[1], q[0], q[1], ax=ax, color=SEM["robust"], lw=0.9, zorder=4)
    pitch.scatter(cB[0], cB[1], ax=ax, s=26, marker="D", color=SEM["robust"], zorder=8)
    pitch.text(ca[0] + 0.55, ca[1] + 0.35, COVER, ax=ax, ha="right", va="center", **lab)     # his name where he stood
    pitch.text(cS[0] - 0.95, cS[1], "static plan", ax=ax, ha="center", va="center", **note)
    pitch.text(cB[0] - 0.95, cB[1] + 0.3, "robust plan", ax=ax, ha="center", va="center", **note)

    # attackers, open circles; Caputo after his step back, a thick circle
    for pid, x, y, vx, vy, is_att, gk, _ in rec["players"]:
        p = fl((x, y))
        if is_att and inview(p):
            pitch.scatter(p[0], p[1], ax=ax, s=42, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8, zorder=6)
            drawn.append(pid)
            if pid == rec["passer"]:
                pitch.text(p[0] + 1.0, p[1] + 0.2, case["passer"], ax=ax, ha="center", va="center", **lab)
            if pid == rec["target"]:
                pitch.text(p[0] + 1.0, p[1] - 0.5, RUNNER, ax=ax, ha="left", va="center", **lab)      # above right of his circle, clear of Sainsbury's grey dot
    pitch.scatter(h1[0], h1[1], ax=ax, s=42, facecolor="white", edgecolor=SEM["attack"], linewidth=1.6, zorder=8)
    pitch.scatter(ball[0], ball[1], ax=ax, s=12, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8, zorder=9)
    assert all(det[pid] for pid in drawn) and rec["ball_detected"], "a player or the ball drawn was not seen by the camera"

    # the table under the pitch
    cv = sp.canvas_ax(fig)
    rows = [("Staying put", by["stay"], dict(s=10, color=SEM["stood"])),
            ("Static plan", by["S"], dict(s=42, color=SEM["static"])),
            ("Robust plan", by["B"], dict(s=26, marker="D", color=SEM["robust"]))]
    y0, dy = H_MM + 12.5, 5.0
    xm, xn, x1, x2 = 4.5, 7.5, 38.0, 56.0
    grey = GREY["mid"]
    hd = dict(fontsize=5.5, ha="right", va="bottom", gid="title", linespacing=1.1)
    cv.text(xn, y0 - 3.4, "Model's chance\nof a shot", color=GREY["ink"], fontsize=5.5, ha="left", va="bottom", gid="title", linespacing=1.1)
    cv.text(x1, y0 - 3.4, "attack\nfrozen", color=grey, **hd)
    cv.text(x2, y0 - 3.4, "attack moves\n0.9 m", color=GREY["ink"], **hd)
    for i, (rname, v, kw) in enumerate(rows):
        y = y0 + i * dy
        cv.scatter(xm, y, **kw)
        cv.text(xn, y, rname, fontsize=7, color=GREY["ink"], ha="left", va="center", gid="direct_label")
        cv.text(x1, y, f"{v[0] * 100:.1f}%", fontsize=6, color=grey, ha="right", va="center", gid="stat")
        cv.text(x2, y, f"{v[J_REACH] * 100:.1f}%", fontsize=7, color=GREY["ink"], ha="right", va="center", gid="stat")
    xl, xt = 70.0, 73.5
    open_kw = dict(s=42, facecolor="white", edgecolor=SEM["attack"])
    legend = [("attacker", "pt", dict(linewidth=0.8, **open_kw)),
              ("Caputo, half a step back", "pt", dict(linewidth=1.6, **open_kw)),
              ("pass to him there", "ln", None),
              ("ball", "pt", dict(s=12, facecolor="white", edgecolor=SEM["attack"], linewidth=0.8))]
    for j, (lname, kind, kw) in enumerate(legend):
        y = y0 + (j - 1) * dy
        if kind == "pt":
            cv.scatter(xl, y, **kw)
        else:
            cv.plot([xl - 1.6, xl + 1.6], [y, y], color=SEM["attack"], lw=0.7, ls=DOT_PASS)
        cv.text(xt, y, lname, fontsize=6, color=GREY["ink"], ha="left", va="center", gid="direct_label")

    sp.save(fig, OUT)
    gaps = {k: lane_gap(q, ball, h1) for k, q in (("staying_put", ca), ("static", cS), ("robust", cB))}
    (RES / "evidence/figure1_2010085_8_693.json").write_text(json.dumps(dict(
        match=MATCH, event_id=EVENT, cover=COVER, runner=RUNNER, reach_m=REACH,
        gap_to_pass_line_m=gaps,
        gap_rule="Sainsbury to the line from the ball to Caputo after his reaction within 0.875 m, 2 m left out at each end as the lane term does",
        offside_line_x=dict(actual=x_off_act, static=x_off), last_defender_static=dict(id=last, name=names_all[last]),
        caputo_x=dict(actual=a0[0], after_reaction=h1[0]), step_back_m=math.dist(a0, h1),
        values=dict(stay=dict(frozen=by["stay"][0], r0_875=by["stay"][J_REACH], r3_5=by["stay"][J_FULL]),
                    static=dict(frozen=by["S"][0], r0_875=by["S"][J_REACH], r3_5=by["S"][J_FULL]),
                    robust=dict(frozen=by["B"][0], r0_875=by["B"][J_REACH], r3_5=by["B"][J_FULL]))), indent=1))
    print("saved", OUT, "| gap to pass line (staying put, static, robust)", [round(g, 2) for g in gaps.values()],
          "| offside line under static", round(x_off, 2), "actual", round(x_off_act, 2), "| Caputo", round(a0[0], 2), "->", round(h1[0], 2))


if __name__ == "__main__":
    main()
