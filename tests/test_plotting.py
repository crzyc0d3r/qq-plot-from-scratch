"""Smoke tests for the rendering layer (headless)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from qqplot import identity_line, ols_line, qq_points, quartile_line
from qqplot.plotting import plot_percentile_construction, plot_qq, plot_qq_grid


def _points():
    rng = np.random.default_rng(77)
    return qq_points(rng.lognormal(0.0, 0.5, 500), rng.normal(size=500), n_levels=19)


def test_plot_qq_returns_axes_with_content():
    pts = _points()
    ax = plot_qq(pts, [quartile_line(pts), ols_line(pts), identity_line()],
                 title="test")
    assert ax.get_title() == "test"
    assert len(ax.collections) == 1      # the scatter
    assert len(ax.lines) == 3            # the three reference lines
    plt.close(ax.figure)


def test_plot_qq_grid_lays_out_all_panels():
    pts = _points()
    panels = [(f"panel {i}", pts, [quartile_line(pts)]) for i in range(5)]
    fig = plot_qq_grid(panels, ncols=3)
    assert len(fig.axes) == 6            # 2 rows x 3 cols, last one blank
    plt.close(fig)


def test_construction_plot_draws_guide_lines(tmp_path):
    fig = plot_percentile_construction(_points(), highlight=(0.25, 0.75))
    out = tmp_path / "construction.png"
    fig.savefig(out)
    assert out.exists() and out.stat().st_size > 0
    plt.close(fig)
