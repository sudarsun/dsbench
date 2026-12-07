"""Static SVG charts for PDF reports (matplotlib). Single-hue magnitude bars; status colours are reserved for
pass/warn/fail and always paired with a text label, so meaning never relies on colour alone."""
from __future__ import annotations

import io

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

INK = "#191919"
INK2 = "#666666"
GRID = "#e6e6e6"
SERIES = "#257de0"
STATUS = {"pass": "#0aac23", "warn": "#fbb315", "fail": "#dc3c3d", "n/a": "#9c9c9c"}
STATUS_TXT = {"pass": "Pass", "warn": "Warn", "fail": "Fail", "n/a": "n/a"}

plt.rcParams.update({"font.family": ["DejaVu Sans", "Noto Sans", "sans-serif"], "font.size": 8, "axes.edgecolor": GRID,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK, "svg.fonttype": "path"})


def _svg(fig) -> str:
    buf = io.StringIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", transparent=True)
    plt.close(fig)
    s = buf.getvalue()
    return s[s.find("<svg"):]


def _clean(ax):
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def dimension_bars(dims: list[dict], width=4.2, bar_h=0.16, thresholds=(75, 60)) -> str:
    """Horizontal bars of dimension scores, worst first; status shown as coloured end-cap + text."""
    dims = sorted(dims, key=lambda d: d["score"])
    n = len(dims)
    fig, ax = plt.subplots(figsize=(width, max(1.2, 0.2 + n * (bar_h + 0.05))))
    y = list(range(n))
    ax.barh(y, [d["score"] for d in dims], height=0.62, color=SERIES, edgecolor="white", linewidth=1)
    for i, d in enumerate(dims):
        st = d["status"]
        ax.plot([d["score"]], [i], marker="o", markersize=5, color=STATUS[st], markeredgecolor="white", markeredgewidth=1)
        ax.text(101.5, i, f"{d['score']:.0f}  {STATUS_TXT[st]}", va="center", ha="left", fontsize=7, color=INK)
    ax.axvline(thresholds[0], color=INK2, linewidth=0.6, linestyle=(0, (2, 2)))
    ax.axvline(thresholds[1], color=INK2, linewidth=0.6, linestyle=(0, (1, 2)))
    ax.set_yticks(y, [d["label"] for d in dims])
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 25, 50, 75, 100])
    _clean(ax)
    return _svg(fig)


def simple_hbar(labels: list[str], values: list[float], width=5.5, unit: str = "", max_items=15, fmt="{:.1f}") -> str:
    pairs = list(zip(labels, values))[:max_items][::-1]
    if not pairs:
        return ""
    fig, ax = plt.subplots(figsize=(width, 0.25 + 0.22 * len(pairs)))
    ax.barh(range(len(pairs)), [v for _, v in pairs], height=0.62, color=SERIES, edgecolor="white", linewidth=1)
    mx = max(v for _, v in pairs) or 1
    for i, (_, v) in enumerate(pairs):
        ax.text(v + mx * 0.01, i, fmt.format(v) + unit, va="center", fontsize=7, color=INK)
    ax.set_yticks(range(len(pairs)), [str(l)[:38] for l, _ in pairs])
    ax.set_xlim(0, mx * 1.15)
    _clean(ax)
    return _svg(fig)
