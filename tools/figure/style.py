"""
style.py, the figure style shared by fig1.py, fig1_8693.py and fig2.py, plain matplotlib
============================
Arial (or Helvetica, or DejaVu Sans when neither is installed) at 5 to 7 pt, thin axes, no grid, true minus signs; figures sized
and axes placed in millimetres from the top left corner; PNG saved at the exact size (no tight bounding box). The grey scale and the
colours follow the README figures.

Input   none (imported)
Output  use, figure, ax_mm, canvas_ax, tidy, save, letter, tint, FS, GREY, DOUBLE_MM

Usage
  from style import use, figure, ax_mm
  use(); fig = figure(70, 120); ax = ax_mm(fig, 13.5, 3.5, 88, 52)
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MM = 1 / 25.4
INK = "#1a1a1a"
GREY = {"ink": "#1a1a1a", "dark": "#4d4d4d", "mid": "#8c8c8c", "light": "#bfbfbf", "pale": "#e6e6e6", "paper": "#f5f5f5"}
FS = {"letter": 7.0, "label": 7.0, "tick": 6.0, "note": 5.5, "min": 5.0}   # axis titles, ticks and direct labels, notes, print minimum

RC = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
    "font.size": FS["label"], "axes.labelsize": FS["label"], "axes.titlesize": FS["label"],
    "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "legend.fontsize": FS["tick"],
    "axes.titlelocation": "left", "axes.titlepad": 3, "axes.titleweight": "normal",
    "axes.labelpad": 2.0, "xtick.major.pad": 1.6, "ytick.major.pad": 1.6,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.minor.size": 1.2, "ytick.minor.size": 1.2,
    "lines.linewidth": 1.0, "lines.markersize": 3, "lines.markeredgewidth": 0.0, "patch.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "axes.edgecolor": INK, "axes.labelcolor": INK, "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "legend.frameon": False, "legend.handlelength": 1.4, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
    "legend.labelspacing": 0.3, "legend.columnspacing": 1.0,
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "figure.dpi": 100, "savefig.dpi": 600, "axes.unicode_minus": True,
    "image.interpolation": "nearest",
}


def use():
    plt.rcParams.update(RC)


use()


def figure(height_mm, width_mm=120):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def _wh(fig):
    return fig.get_figwidth() / MM, fig.get_figheight() / MM


def ax_mm(fig, left, top, width, height, **kw):
    """Axes placed in millimetres, from the top left corner of the figure."""
    W, H = _wh(fig)
    return fig.add_axes([left / W, 1 - (top + height) / H, width / W, height / H], **kw)


def canvas_ax(fig):
    """A transparent axes over the whole figure whose data coordinates are millimetres (x to the right, y down)."""
    W, H = _wh(fig)
    ax = fig.add_axes([0, 0, 1, 1], zorder=5)
    ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis("off")
    ax.patch.set_alpha(0)
    return ax


def tidy(ax, x=True, y=True):
    """Thin axes with outward ticks; x or y False hides that axis line and its ticks."""
    ax.tick_params(length=2.0, width=0.6)
    if not x:
        ax.spines["bottom"].set_visible(False); ax.tick_params(axis="x", length=0)
    if not y:
        ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)


DOUBLE_MM = 180   # a two-panel figure's width


def letter(fig, s, left, top):
    """A panel letter, bold lower case, its top left corner at (left, top) millimetres."""
    W, H = _wh(fig)
    fig.text(left / W, 1 - top / H, s, fontsize=FS["letter"], fontweight="bold", va="top", ha="left", color="black")


def tint(hex_color, f):
    """The colour faded towards white by f (0 unchanged, 1 white), a light version of the same object."""
    from matplotlib.colors import to_rgb
    r = [float(c) for c in to_rgb(hex_color)]
    return tuple(c + (1 - c) * f for c in r)


def save(fig, png, dpi=600):
    """The PNG at the exact figure size."""
    png = Path(png)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=dpi)
    return png
