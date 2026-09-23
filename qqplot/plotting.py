"""Matplotlib rendering of QQ plots.

Everything here is presentation only: the quantile mathematics lives in
:mod:`qqplot.quantiles`, :mod:`qqplot.qqplot` and
:mod:`qqplot.reference_line`. Rendering is kept separate so the point
set can be computed, tested and reused without ever touching a figure.

The backend is not forced here; scripts that must run headless should
call ``matplotlib.use("Agg")`` before importing this module.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np

from .qqplot import QQPoints
from .reference_line import Line, deviation, ols_line, quartile_line

__all__ = ["plot_qq", "plot_qq_grid", "plot_percentile_construction"]

_LINE_STYLES = {
    "quartile line": dict(color="tab:green", linestyle="-", linewidth=2.0),
    "OLS line": dict(color="tab:red", linestyle="--", linewidth=2.0),
    "identity (y = x)": dict(color="0.4", linestyle=":", linewidth=1.5),
}


def _style_for(line: Line) -> dict:
    return _LINE_STYLES.get(line.method, dict(color="tab:purple", linestyle="-."))


def plot_qq(
    points: QQPoints,
    lines: Iterable[Line] = (),
    *,
    ax=None,
    title: str | None = None,
    annotate_deviation: bool = True,
    point_kwargs: dict | None = None,
):
    """Draw a QQ scatter with zero or more reference lines.

    Parameters
    ----------
    points :
        The quantile pairs to draw.
    lines :
        Reference lines to overlay; each is drawn across the full x span
        and labelled with its equation (and, optionally, the normalised
        deviation of the scatter from it).
    ax :
        Existing axes to draw on; a new figure is created when omitted.
    title :
        Axes title.
    annotate_deviation :
        Append the normalised RMS deviation to each line's legend entry.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5.5, 5.0))

    kwargs = dict(s=28, color="tab:blue", zorder=3, edgecolor="white", linewidth=0.5)
    kwargs.update(point_kwargs or {})
    ax.scatter(points.x, points.y, label=f"{len(points)} quantile pairs", **kwargs)

    x = np.asarray(points.x, dtype=float)
    if x.size:
        pad = 0.05 * (x.max() - x.min() or 1.0)
        span = np.linspace(x.min() - pad, x.max() + pad, 100)
        for line in lines:
            label = str(line)
            if annotate_deviation:
                label += f"  (dev {deviation(points, line):.3f})"
            ax.plot(span, line.predict(span), label=label, zorder=2, **_style_for(line))

    ax.set_xlabel(points.x_label)
    ax.set_ylabel(points.y_label)
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.25, zorder=0)
    ax.legend(fontsize=7, loc="best")
    return ax


def plot_qq_grid(
    panels: Sequence[tuple[str, QQPoints, Sequence[Line]]],
    *,
    ncols: int = 3,
    suptitle: str | None = None,
    figsize_per_panel: tuple[float, float] = (4.6, 4.3),
):
    """Draw several QQ plots side by side.

    ``panels`` is a sequence of ``(title, points, lines)`` triples.
    Returns the created figure.
    """
    n = len(panels)
    ncols = max(1, min(ncols, n))
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(figsize_per_panel[0] * ncols, figsize_per_panel[1] * nrows),
        squeeze=False,
    )
    flat = axes.ravel()
    for ax, (title, points, lines) in zip(flat, panels):
        plot_qq(points, lines, ax=ax, title=title)
    for ax in flat[n:]:
        ax.axis("off")
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.tight_layout()
    return fig


def plot_percentile_construction(
    points: QQPoints,
    highlight: Sequence[float] = (0.25, 0.5, 0.75),
    *,
    title: str | None = None,
):
    """Illustrate *how* a QQ point is built.

    For each highlighted percentile level a vertical line is drawn at the
    x-quantile and a horizontal line at the y-quantile; their crossing is
    the QQ point. This is the construction the whole plot repeats.
    """
    fig, ax = plt.subplots(figsize=(6.0, 5.5))
    plot_qq(points, [quartile_line(points), ols_line(points)], ax=ax, title=title)

    probs = np.asarray(points.probs, dtype=float)
    for p in highlight:
        xq = float(np.interp(p, probs, points.x))
        yq = float(np.interp(p, probs, points.y))
        ax.axvline(xq, color="tab:orange", alpha=0.5, linewidth=1.0, zorder=1)
        ax.axhline(yq, color="tab:orange", alpha=0.5, linewidth=1.0, zorder=1)
        ax.annotate(
            f"p={p:.2f}",
            xy=(xq, yq),
            xytext=(6, -12),
            textcoords="offset points",
            fontsize=8,
            color="tab:orange",
        )
    fig.tight_layout()
    return fig
