"""Illustrative QQ plot demonstrations.

Runs six studies, saves a PNG for each into ``output/`` and prints a
short numeric summary. Non-interactive: the Agg backend is selected
before any pyplot import, so this works fine over SSH or in CI.

Run with::

    python3 demo.py
"""

from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")  # headless rendering; must precede pyplot import

import matplotlib.pyplot as plt
import numpy as np

from qqplot import (
    deviation,
    identity_line,
    ols_line,
    qq_points,
    quantiles,
    quartile_line,
    theoretical_qq_points,
)
from qqplot.plotting import plot_percentile_construction, plot_qq, plot_qq_grid

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
RNG = np.random.default_rng(20240517)
N = 2000


def _save(fig, name: str) -> str:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, name)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def _summary_row(label: str, points) -> tuple[str, float, float]:
    """Return (label, deviation from quartile line, deviation from OLS line)."""
    return (
        label,
        deviation(points, quartile_line(points)),
        deviation(points, ols_line(points)),
    )


# --------------------------------------------------------------------------
# 1. Sample-vs-sample comparisons
# --------------------------------------------------------------------------
def demo_sample_comparisons() -> list[tuple[str, float, float]]:
    """Normal vs normal, vs lognormal (skewed), vs Student-t (heavy tailed)."""
    baseline = RNG.normal(0.0, 1.0, N)
    same = RNG.normal(0.0, 1.0, N)
    shifted = RNG.normal(1.5, 2.0, N)
    skewed = RNG.lognormal(0.0, 0.6, N)
    heavy = RNG.standard_t(df=3, size=N)

    cases = [
        ("normal vs normal (same law)", same),
        ("normal(1.5, 2) vs normal(0, 1)", shifted),
        ("lognormal vs normal (right skew)", skewed),
        ("Student-t(3) vs normal (heavy tails)", heavy),
    ]

    panels, rows = [], []
    for title, d1 in cases:
        pts = qq_points(d1, baseline, n_levels=49, d1_label="D1 quantiles",
                        d2_label="D2 quantiles (normal baseline)")
        lines = [quartile_line(d1, baseline), ols_line(pts), identity_line()]
        panels.append((title, pts, lines))
        rows.append(_summary_row(title, pts))

    fig = plot_qq_grid(panels, ncols=2,
                       suptitle="QQ plots: one sample against a normal baseline")
    _save(fig, "01_sample_vs_sample.png")
    return rows


# --------------------------------------------------------------------------
# 2. Theoretical QQ plot: the normality check
# --------------------------------------------------------------------------
def demo_normality_check() -> list[tuple[str, float, float]]:
    """Check three 'measurement-like' datasets against the normal law."""
    # Plausible-looking measurements: heights (near normal), reaction times
    # (right skewed) and an income-like variable (heavily right skewed).
    heights_cm = RNG.normal(171.0, 7.2, N)
    reaction_ms = 250.0 + RNG.gamma(shape=2.0, scale=45.0, size=N)
    income = RNG.lognormal(mean=10.6, sigma=0.75, size=N)

    panels, rows = [], []
    for label, data in [
        ("heights (cm)", heights_cm),
        ("reaction times (ms)", reaction_ms),
        ("income (currency units)", income),
    ]:
        # standardize=False puts the reference on the sample's own scale,
        # so the ideal outcome is the identity line.
        pts = theoretical_qq_points(data, dist="normal", n_levels=49,
                                    standardize=False, sample_label=f"{label} quantiles")
        lines = [quartile_line(pts), ols_line(pts), identity_line()]
        panels.append((f"normality check: {label}", pts, lines))
        rows.append(_summary_row(f"normality check: {label}", pts))

    fig = plot_qq_grid(panels, ncols=3,
                       suptitle="Theoretical QQ plots against the normal distribution")
    _save(fig, "02_normality_check.png")
    return rows


# --------------------------------------------------------------------------
# 3. Robustness: one outlier, two reference lines
# --------------------------------------------------------------------------
def demo_outlier_robustness() -> dict[str, float]:
    """Show the OLS line moving under an outlier while the quartile line holds.

    A moderate sample and a percentile grid that reaches the endpoints are
    used deliberately: the extreme order statistics then appear as plotted
    points, which is exactly where a contaminating observation lands.
    """
    n_small = 80
    baseline = RNG.normal(0.0, 1.0, n_small)
    clean = RNG.normal(0.0, 1.0, n_small)
    contaminated = np.concatenate([clean[:-1], [22.0]])  # one absurd observation

    grid = np.linspace(0.0, 1.0, 41)  # includes the sample min and max
    pts_clean = qq_points(clean, baseline, probs=grid)
    pts_dirty = qq_points(contaminated, baseline, probs=grid)

    q_clean, q_dirty = quartile_line(clean, baseline), quartile_line(contaminated, baseline)
    o_clean, o_dirty = ols_line(pts_clean), ols_line(pts_dirty)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    plot_qq(pts_clean, [q_clean, o_clean], ax=axes[0], title="clean sample")
    plot_qq(pts_dirty, [q_dirty, o_dirty], ax=axes[1],
            title="same sample, one value replaced by 22")
    fig.suptitle("The quartile line resists an outlier; the OLS line does not")
    fig.tight_layout()
    _save(fig, "03_outlier_robustness.png")

    return {
        "quartile_slope_clean": q_clean.slope,
        "quartile_slope_dirty": q_dirty.slope,
        "quartile_shift_pct": 100.0 * abs(q_dirty.slope - q_clean.slope) / abs(q_clean.slope),
        "ols_slope_clean": o_clean.slope,
        "ols_slope_dirty": o_dirty.slope,
        "ols_shift_pct": 100.0 * abs(o_dirty.slope - o_clean.slope) / abs(o_clean.slope),
    }


# --------------------------------------------------------------------------
# 4. Resolution: more percentile levels, finer plot
# --------------------------------------------------------------------------
def demo_resolution() -> list[tuple[int, float]]:
    """More percentile levels resolve the shape difference more faithfully."""
    baseline = RNG.normal(0.0, 1.0, N)
    skewed = RNG.lognormal(0.0, 0.6, N)

    panels, rows = [], []
    for n_levels in (4, 9, 24, 199):
        pts = qq_points(skewed, baseline, n_levels=n_levels,
                        d1_label="lognormal quantiles", d2_label="normal quantiles")
        lines = [quartile_line(skewed, baseline), identity_line()]
        panels.append((f"{n_levels} percentile levels", pts, lines))
        rows.append((n_levels, deviation(pts, quartile_line(skewed, baseline))))

    fig = plot_qq_grid(panels, ncols=4,
                       suptitle="More percentile levels give a more faithful QQ plot")
    _save(fig, "04_resolution.png")
    return rows


# --------------------------------------------------------------------------
# 5. The construction itself
# --------------------------------------------------------------------------
def demo_construction() -> None:
    """Draw the crossing lines that define individual QQ points."""
    baseline = RNG.normal(0.0, 1.0, N)
    skewed = RNG.lognormal(0.0, 0.5, N)
    pts = qq_points(skewed, baseline, n_levels=19,
                    d1_label="D1 (lognormal) quantiles",
                    d2_label="D2 (normal) quantiles")
    fig = plot_percentile_construction(
        pts,
        highlight=(0.25, 0.5, 0.75),
        title="Each QQ point is the crossing of two quantile lines",
    )
    _save(fig, "05_construction.png")


def main() -> None:
    print("=" * 74)
    print("QQ plot from scratch - demonstrations")
    print("=" * 74)

    print("\n[1] Sample vs sample (normalised deviation from each reference line)")
    print(f"    {'case':<40}{'quartile':>10}{'OLS':>10}")
    for label, dq, do in demo_sample_comparisons():
        print(f"    {label:<40}{dq:>10.4f}{do:>10.4f}")

    print("\n[2] Normality checks against the theoretical normal law")
    print(f"    {'dataset':<40}{'quartile':>10}{'OLS':>10}")
    for label, dq, do in demo_normality_check():
        print(f"    {label:<40}{dq:>10.4f}{do:>10.4f}")

    print("\n[3] Outlier robustness of the reference lines")
    stats = demo_outlier_robustness()
    print(f"    quartile line slope: {stats['quartile_slope_clean']:.4f} -> "
          f"{stats['quartile_slope_dirty']:.4f}  ({stats['quartile_shift_pct']:.2f}% change)")
    print(f"    OLS line slope:      {stats['ols_slope_clean']:.4f} -> "
          f"{stats['ols_slope_dirty']:.4f}  ({stats['ols_shift_pct']:.2f}% change)")

    print("\n[4] Resolution: deviation estimate as the percentile grid is refined")
    print(f"    {'levels':>8}{'deviation':>12}")
    for n_levels, dev in demo_resolution():
        print(f"    {n_levels:>8}{dev:>12.4f}")

    print("\n[5] Construction illustration")
    demo_construction()
    sample = RNG.normal(0.0, 1.0, N)
    q = quantiles(sample, [0.25, 0.5, 0.75])
    print(f"    sanity check - quartiles of a standard normal sample: "
          f"{q[0]:.3f}, {q[1]:.3f}, {q[2]:.3f}  (expected about -0.674, 0.000, 0.674)")

    print(f"\nFigures written to: {OUTPUT_DIR}")
    for name in sorted(os.listdir(OUTPUT_DIR)):
        print(f"  - {name}")


if __name__ == "__main__":
    main()
