"""
fig2.py, figure 2 with its intervals, the robust plan removes more shot chance than the static plan and almost never backfires
============================
The README shows these numbers as a card (tools/figure/readme_cards); this is the same comparison with every match and the 95%
intervals, in docs/figures/.
Two panels, in the README's words. a, the shot chance the robust plan removes beyond the static plan (percentage points) after a
realistic reaction (the 20 test draws of real movement) and after a worst case of 3.5 m, one light dot per match, the mean of all
passes as a diamond with its 95% interval, the static plan as the orange line at 0. b, the share of passes where each plan
backfires (ends above staying put by more than 1e-9) after a realistic reaction and after worst cases of 0.875 m (written 0.9 m)
and 3.5 m, the static plan as orange dots and the robust plan (half realistic reactions, half worst cases; lam 0.5) as magenta
diamonds. Thin vertical lines are 95% intervals from resampling the 20 matches 2,000 times (seed 7, as acup.evidence._boot_idx).
Every point is computed from the per-pass results and checked against results/evidence/numbers.json.

Input   results/evidence/numbers.json (radius.radii.<r>.* and headline.real_movement.*, the checks)
        results/engine/engine_passes.jsonl (per-pass by_radius of staying put and the static plan, the worst cases)
        results/robust/blend_plan/per_pass_lam0.5.jsonl (the robust plan's per-pass values, the worst cases and the test draws)
        results/robust/expected_plan/per_pass.jsonl (staying put and the static plan under the test draws)
Output  docs/figures/fig2_intervals.png

Usage
  python tools/figure/fig2.py
  python tools/figure/fig2.py --results <folder>     (scripts/reproduce.sh passes its RESULTS folder)
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style as sp  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
RES = REPO / "results"   # the results folder; --results (or RESULTS, as scripts/reproduce.sh sets it) points elsewhere
OUT = REPO / "docs" / "figures" / "fig2_intervals.png"
GREY = sp.GREY
SEM = {
    "static": "#c24e00",            # the page's orange for the tool's spot on white, as figure 1
    "robust": "#ff1f8f",
}
TOP, H = 3.5, 52.0                  # the frames' top and height, millimetres
FIG_H, XLABEL_Y = 69.0, 10.0        # the figure's height and the axis titles' distance below the frames, millimetres


def load():
    N = json.load(open(RES / "evidence/numbers.json"))
    radii = [float(r) for r in N["radius.true_radii"]]
    get = lambda k: np.array([N[f"radius.radii.{r:g}.{k}"] for r in radii]) * 100  # noqa: E731
    D = dict(radii=np.array(radii), S_worse=get("S_worse"), Ua_worse=get("robust_worse"))   # the key Ua holds the robust plan in this script

    # per-pass data, to compute every point and its interval and check them against numbers.json
    X = {k: [] for k in ("stay", "S")}
    match, keys = [], []
    with open(RES / "engine/engine_passes.jsonl") as f:
        for line in f:
            p = json.loads(line)
            assert [float(r) for r in p["true_radii"]] == radii
            match.append(p["match"])
            keys.append((p["match"], p["event_id"]))
            for k in X:
                X[k].append(p["by_radius"][k])
    X = {k: np.array(v) for k, v in X.items()}
    B = {(q["match"], q["event_id"]): q for q in map(json.loads, open(RES / "robust/blend_plan/per_pass_lam0.5.jsonl"))}
    assert set(B) == set(keys)
    X["Ua"] = np.array([B[k]["by_radius"] for k in keys])
    T = {(q["match"], q["event_id"]): q["test"] for q in map(json.loads, open(RES / "robust/expected_plan/per_pass.jsonl"))}
    j35 = radii.index(3.5)
    # panel a, the static plan minus the robust plan in points (positive, the robust plan removes more), after the two reactions
    D["diff"] = dict(real=np.array([T[k]["S"] - B[k]["test"] for k in keys]) * 100, react=(X["S"][:, j35] - X["Ua"][:, j35]) * 100)
    # panel b's realistic column, the passes where a plan ends above staying put under the test draws (as headline.real_movement.*_worse)
    st = np.array([T[k]["stay"] for k in keys])
    D["real_worse"] = dict(S=np.array([T[k]["S"] for k in keys]) - st > 1e-9, Ua=np.array([B[k]["test"] for k in keys]) - st > 1e-9)
    assert abs(D["real_worse"]["S"].mean() - N["headline.real_movement.S_worse"]) < 1e-12
    assert abs(D["real_worse"]["Ua"].mean() - N["headline.real_movement.robust_worse"]) < 1e-12
    match = np.array(match)
    D["n_passes"], D["n_matches"] = len(match), len(set(match.tolist()))

    worse = {p: X[p] - X["stay"] > 1e-9 for p in ("S", "Ua")}       # the rule of acup.evidence.radius_section
    for p in ("S", "Ua"):
        assert np.allclose(worse[p].mean(0) * 100, D[p + "_worse"], atol=1e-9), p

    # match resampling, as acup.evidence._boot_idx(match, seed=7)
    ms = sorted(set(match.tolist()))
    idx = [np.where(match == m)[0] for m in ms]
    rng = np.random.default_rng(7)
    boot = [np.concatenate([idx[k] for k in rng.choice(len(ms), len(ms))]) for _ in range(2000)]
    for p in ("S", "Ua"):
        v = np.array([worse[p][b].mean(0) for b in boot]) * 100
        D[p + "_worse_ci"] = np.percentile(v, [2.5, 97.5], axis=0)
    D["real_worse_ci"] = {p: np.percentile([D["real_worse"][p][b].mean() * 100 for b in boot], [2.5, 97.5]) for p in ("S", "Ua")}
    D["tests"] = {k: dict(mean=float(v.mean()), ci=np.percentile([v[b].mean() for b in boot], [2.5, 97.5]),
                          by_match=np.array([v[i].mean() for i in idx])) for k, v in D["diff"].items()}
    return D


def frame(fig, left, w):
    ax = sp.ax_mm(fig, left, TOP, w, H)
    for s in ("left", "bottom"):
        ax.spines[s].set_position(("outward", 3))    # spines moved out, so the points at 0 are not hidden by the axis line
    sp.tidy(ax)
    return ax


def draw_gain(D, fig, left, w):
    """Panel a, the shot chance the robust plan removes beyond the static plan after the two reactions, by match and over all passes."""
    ax = frame(fig, left, w)
    rng = np.random.default_rng(3)   # the horizontal spread of the match dots only
    for i, key in enumerate(("real", "react")):
        t = D["tests"][key]
        jit = (rng.permutation(len(t["by_match"])) / (len(t["by_match"]) - 1) - 0.5) * 0.44
        ax.plot(i + jit, t["by_match"], "o", ms=2.6, color=sp.tint(SEM["robust"], 0.55), mec="white", mew=0.3, zorder=3, clip_on=False)
        ax.vlines(i, *t["ci"], color=GREY["ink"], lw=0.9, zorder=4)
        ax.plot([i], [t["mean"]], "D", ms=4.2, color=SEM["robust"], mec="white", mew=0.5, zorder=5)
        ax.text(i + 0.33, t["mean"], f"{t['mean']:.1f}", ha="left", va="center", fontsize=sp.FS["tick"], color=GREY["ink"], gid="stat")
    ax.axhline(0, color=SEM["static"], lw=0.9, zorder=2)
    ax.text(-0.47, 0.03, "static plan", ha="left", va="bottom", fontsize=sp.FS["note"], color=GREY["dark"], gid="direct_label")   # above the left end of the line
    ax.set_xlim(-0.5, 1.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["realistic\nreaction", "worst case,\n3.5 m"])
    ax.set_xlabel("Attackers' reaction")
    ax.xaxis.set_label_coords(0.5, -XLABEL_Y / H)
    top = float(np.ceil(max(D["tests"]["react"]["by_match"].max(), 1.0)))
    ax.set_ylim(min(-0.25, float(np.floor(min(t["by_match"].min() for t in D["tests"].values()) * 2) / 2)), top)
    ax.set_ylabel("Shot chance the robust plan removes beyond\nthe static plan (percentage points)")
    return ax


def draw_backfires(D, fig, left, w):
    """Panel b, the share of passes where each plan backfires after the three reactions the README quotes. The realistic column comes
    from the test draws, the two worst cases from by_radius at 0.875 and 3.5 m; the thin lines are the 95% intervals over matches."""
    ax = frame(fig, left, w)
    x = D["radii"]
    j09, j35 = int(np.argmin(np.abs(x - 0.875))), int(np.argmin(np.abs(x - 3.5)))
    vals = {p: [D["real_worse"][p].mean() * 100, D[p + "_worse"][j09], D[p + "_worse"][j35]] for p in ("S", "Ua")}
    cis = {p: [D["real_worse_ci"][p], D[p + "_worse_ci"][:, j09], D[p + "_worse_ci"][:, j35]] for p in ("S", "Ua")}
    for p, key, mk, ms, dx in (("S", "static", "o", 4.0, -0.14), ("Ua", "robust", "D", 3.5, 0.14)):
        col = SEM[key]
        for i in range(3):
            ax.vlines(i + dx, *cis[p][i], color=col, lw=0.8, zorder=3)
            ax.plot([i + dx], [vals[p][i]], mk, ms=ms, color=col, mec="white", mew=0.4, zorder=5, clip_on=False)
            v = vals[p][i]
            lab = "0%" if v == 0 else f"{v:.1f}%"
            if p == "S":
                ax.text(i + dx - 0.09, v, lab, ha="right", va="center", fontsize=sp.FS["tick"], color=GREY["ink"], gid="stat")
            else:
                ax.text(i + dx + 0.09, v + 0.35, lab, ha="left", va="bottom", fontsize=sp.FS["tick"], color=GREY["ink"], gid="stat")
    for k, (key, mk, ms, name) in enumerate((("static", "o", 4.0, "static plan"), ("robust", "D", 3.5, "robust plan"))):
        y = 12.6 - k * 1.5
        ax.plot([-0.35], [y], mk, ms=ms, color=SEM[key], mec="white", mew=0.4, clip_on=False)
        ax.text(-0.25, y, name, ha="left", va="center", fontsize=sp.FS["label"], color=GREY["ink"], gid="direct_label")
    ax.set_xlim(-0.5, 2.5)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["realistic\nreaction", "worst case,\n0.9 m", "worst case,\n3.5 m"])
    ax.set_xlabel("Attackers' reaction")
    ax.xaxis.set_label_coords(0.5, -XLABEL_Y / H)
    ax.set_ylim(0, 13.5)
    ax.set_yticks([0, 5, 10])
    ax.set_ylabel("Passes where the plan backfires (%)")
    return ax, vals


def draw(D):
    fig = sp.figure(FIG_H, sp.DOUBLE_MM)
    la, wa = 15.0, 38.0
    draw_gain(D, fig, la, wa)
    sp.letter(fig, "a", la - 13.0, 1.5)
    lb = la + wa + 27.0
    _, vals = draw_backfires(D, fig, lb, 88.0)   # 88 mm wide, so the figure has no wide blank on the right
    sp.letter(fig, "b", lb - 12.5, 1.5)
    return fig, vals


def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.environ.get("RESULTS", str(RES)), help="the results folder (default results/, or RESULTS)")
    a = ap.parse_args()
    RES = Path(a.results)
    D = load()
    sp.use()
    fig, vals = draw(D)
    sp.save(fig, OUT)
    r = lambda v: [round(float(t), 2) for t in v]  # noqa: E731
    print("saved", OUT, "|", D["n_passes"], "passes,", D["n_matches"], "matches")
    print("backfires (realistic, worst case 0.875 m, worst case 3.5 m), static", r(vals["S"]), "robust", r(vals["Ua"]))
    for k, t in D["tests"].items():
        print("removed beyond the static plan,", "realistic" if k == "real" else "worst case 3.5 m", "mean", round(t["mean"], 2), "ci", r(t["ci"]),
              "matches above 0", int((t["by_match"] > 0).sum()), "of", len(t["by_match"]))


if __name__ == "__main__":
    main()
