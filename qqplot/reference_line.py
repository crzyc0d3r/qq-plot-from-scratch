"""Reference lines for a QQ plot, and how far the points stray from them.

A QQ scatter on its own is hard to read: the eye needs a straight line
to judge it against. Two ways of drawing that line are implemented
here, and they behave very differently.

Quartile line (robust, preferred)
    The line through the two points ``(Q2_25, Q1_25)`` and
    ``(Q2_75, Q1_75)`` -- that is, through the QQ points at the 25th and
    75th percentile levels. It depends only on the middle of both
    distributions, so a single wild observation in either tail barely
    moves it.

Ordinary least squares (convenient, fragile)
    The line minimising squared vertical distance to *all* the QQ
    points. Every point pulls on it, so an outlier in the tail -- which
    is precisely where QQ plots put the most extreme quantiles -- can
    tilt the line noticeably and disguise the very departure the plot
    exists to reveal.

Given a line, ``deviation`` summarises how far the scatter sits from it:
small values mean the percentiles of the two distributions line up,
larger values mean they do not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .quantiles import quantiles

__all__ = ["Line", "quartile_line", "ols_line", "identity_line", "deviation", "deviation_from_identity"]


@dataclass(frozen=True)
class Line:
    """A straight line ``y = slope * x + intercept``."""

    slope: float
    intercept: float
    method: str = "line"

    def predict(self, x) -> np.ndarray:
        """Evaluate the line at ``x``."""
        return self.slope * np.asarray(x, dtype=float) + self.intercept

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return f"{self.method}: y = {self.slope:.4f}x + {self.intercept:.4f}"


def _xy(points_or_x, y=None) -> tuple[np.ndarray, np.ndarray]:
    """Accept either a ``QQPoints``-like object or explicit ``x, y`` arrays."""
    if y is None:
        return (
            np.asarray(points_or_x.x, dtype=float),
            np.asarray(points_or_x.y, dtype=float),
        )
    return (
        np.asarray(points_or_x, dtype=float),
        np.asarray(y, dtype=float),
    )


def quartile_line(d1, d2=None) -> Line:
    """Fit the robust quartile reference line.

    Two call styles are supported:

    * ``quartile_line(qq_points_object)`` -- fit through the 25th/75th
      percentile pair recomputed from the plotted quantiles;
    * ``quartile_line(d1, d2)`` -- fit directly from the two samples,
      where ``d1`` is the y-axis sample and ``d2`` the x-axis sample.

    The second style is the more faithful one when a coarse percentile
    grid is in use, because it takes the quartiles from the raw data
    rather than interpolating a handful of plotted points.
    """
    if d2 is None:
        x, y = _xy(d1)
        # Read the quartile pair off the plotted quantile curves.
        x25, x75 = np.interp(0.25, d1.probs, x), np.interp(0.75, d1.probs, x)
        y25, y75 = np.interp(0.25, d1.probs, y), np.interp(0.75, d1.probs, y)
    else:
        x25, x75 = quantiles(d2, [0.25, 0.75])
        y25, y75 = quantiles(d1, [0.25, 0.75])

    dx = float(x75 - x25)
    if dx == 0.0:
        raise ValueError("x-sample has zero interquartile range; quartile line undefined")
    slope = float(y75 - y25) / dx
    intercept = float(y25) - slope * float(x25)
    return Line(slope=slope, intercept=intercept, method="quartile line")


def ols_line(points_or_x, y=None) -> Line:
    """Fit an ordinary-least-squares line to the QQ scatter.

    Minimises the sum of squared vertical residuals. Sensitive to
    outliers by construction: every point contributes, and contributes
    in proportion to the *square* of its residual.
    """
    x, y_ = _xy(points_or_x, y)
    if x.size < 2:
        raise ValueError("need at least two points for an OLS fit")

    x_mean, y_mean = x.mean(), y_.mean()
    sxx = float(np.sum((x - x_mean) ** 2))
    if sxx == 0.0:
        raise ValueError("x values are constant; OLS line undefined")
    sxy = float(np.sum((x - x_mean) * (y_ - y_mean)))
    slope = sxy / sxx
    intercept = float(y_mean) - slope * float(x_mean)
    return Line(slope=slope, intercept=intercept, method="OLS line")


def identity_line() -> Line:
    """The line ``y = x``, i.e. perfect percentile agreement."""
    return Line(slope=1.0, intercept=0.0, method="identity (y = x)")


def deviation(points_or_x, line: Line, y=None, *, normalize: bool = True) -> float:
    """Root-mean-square vertical distance from the points to ``line``.

    With ``normalize=True`` (default) the residuals are divided by the
    spread of the y quantiles, giving a scale-free readout that can be
    compared across different pairs of distributions: roughly "what
    fraction of the data's own spread do the percentiles miss by?".
    """
    x, y_ = _xy(points_or_x, y)
    residuals = y_ - line.predict(x)
    rms = float(np.sqrt(np.mean(residuals**2)))
    if not normalize:
        return rms
    spread = float(np.std(y_))
    return rms / spread if spread > 0 else rms


def deviation_from_identity(points_or_x, y=None, *, normalize: bool = True) -> float:
    """Convenience wrapper: deviation from ``y = x``."""
    return deviation(points_or_x, identity_line(), y, normalize=normalize)
