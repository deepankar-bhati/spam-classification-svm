"""Shared figure style: one palette, hairline chrome, 300 DPI PNGs.

Colour follows the entity everywhere in the report (fixed slot order, validated
reference palette): easy_ham = blue, spam = orange, hard_ham = aqua. Model
comparisons use slot 1 for the selected LinearSVC and neutral grey for the rest.
Text never wears a series colour; identity is also carried by labels/legends.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOT = {1: "#257de0", 2: "#f47230", 3: "#00b894", 4: "#f2a600", 5: "#ee7fac", 6: "#008a17",
        7: "#6a4ce2", 8: "#ec4647"}
CLASS_COLOR = {"easy_ham": SLOT[1], "spam": SLOT[2], "hard_ham": SLOT[3]}
CLASS_ORDER = ("easy_ham", "hard_ham", "spam")
INK, INK2, GRID, AXIS, NEUTRAL = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
DPI = 300


def _installed(family: str) -> bool:
    from matplotlib import font_manager
    return any(f.name == family for f in font_manager.fontManager.ttflist)


def setup() -> None:
    plt.rcParams.update({
        # Per-glyph fallback chain (matplotlib >= 3.6 falls back across the font.family list):
        # CJK and Arabic-script glyphs (Chinese spam tokens, charset remnants) come from
        # Microsoft YaHei (CJK) and DejaVu Sans (Arabic script; bundled with matplotlib) where
        # Segoe UI lacks them. Fonts that are not installed are skipped.
        "font.family": [f for f in ("Segoe UI", "Microsoft YaHei", "DejaVu Sans")
                        if f == "DejaVu Sans" or _installed(f)],
        "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.labelsize": 9,
        "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
        "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 8,
        "lines.linewidth": 2.0, "figure.dpi": 100, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def save(fig, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=DPI)
    plt.close(fig)
    return dest


def bar_end_labels(ax, bars, fmt="{:.0f}", inside=False, pad=3, fontsize=7.5) -> None:
    """Value labels just past the end of horizontal bars, in the text ink (never series colour)."""
    for b in bars:
        w = b.get_width()
        ax.annotate(fmt.format(w), (w, b.get_y() + b.get_height() / 2), xytext=(pad, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=fontsize, color=INK2)
