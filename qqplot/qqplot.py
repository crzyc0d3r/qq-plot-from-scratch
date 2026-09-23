"""Construction of the QQ point set.

A quantile-quantile plot answers one question: *do two distributions
line up percentile for percentile?*

The construction is mechanical:

1. Pick a grid of percentile levels, e.g. ``0.1, 0.2, ..., 0.9``.
2. For each level ``p``, read off the ``p``-quantile of the x-sample and
   the ``p``-quantile of the y-sample. Imagine a vertical line at the
   x-quantile and a horizontal line at the y-quantile: their
   intersection is one point of the plot.
3. Repeat for every level. The resulting scatter is the QQ plot.

If the two distributions have the same shape (up to a shift and a
scale) the points fall on a straight line. Systematic departures from
that line are exactly the ways in which the distributions differ.

The theoretical variant replaces the x-sample with the quantiles of a
named reference distribution (normal by default). That is the usual
normality check.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Callable, Sequence

import numpy as np

from .quantiles import percentile_grid, quantiles

__all__ = [
    "QQPoints",
    "qq_points",
    "theoretical_qq_points",
    "theoretical_quantile_function",
    "REFERENCE_DISTRIBUTIONS",
]


@dataclass(frozen=True)
class QQPoints:
    """The output of a QQ construction.

    Attributes
    ----------
    probs :
        The percentile levels used, in ``[0, 1]``.
    x :
        Quantiles of the reference sample / distribution (x-axis).
    y :
        Quantiles of the sample under study (y-axis).
    x_label, y_label :
        Human-readable axis names, carried along for plotting.
    """

    probs: np.ndarray
    x: np.ndarray
    y: np.ndarray
    x_label: str = "reference quantiles"
    y_label: str = "sample quantiles"

    def __len__(self) -> int:
        return int(self.probs.size)

    def as_array(self) -> np.ndarray:
        """Return the points as an ``(n, 2)`` array of ``(x, y)`` rows."""
        return np.column_stack([self.x, self.y])


# --------------------------------------------------------------------------
# Sample vs sample
# --------------------------------------------------------------------------
def qq_points(
    d1,
    d2,
    *,
    n_levels: int = 9,
    probs: Sequence[float] | None = None,
    d1_label: str = "D1 quantiles",
    d2_label: str = "D2 quantiles",
) -> QQPoints:
    """Build QQ points comparing sample ``d1`` (y-axis) to ``d2`` (x-axis).

    Parameters
    ----------
    d1 :
        The sample under study; its quantiles become the y coordinates.
    d2 :
        The reference sample; its quantiles become the x coordinates.
    n_levels :
        Number of evenly spaced interior percentile levels. More levels
        give a finer, more faithful picture of the comparison.
    probs :
        Explicit probability levels; overrides ``n_levels`` when given.
    """
    p = percentile_grid(n_levels) if probs is None else np.asarray(probs, float)
    return QQPoints(
        probs=p,
        x=quantiles(d2, p),
        y=quantiles(d1, p),
        x_label=d2_label,
        y_label=d1_label,
    )


# --------------------------------------------------------------------------
# Sample vs theoretical distribution
# --------------------------------------------------------------------------
def _normal_ppf(p: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Inverse CDF of the normal distribution (standard library based)."""
    return NormalDist(loc, scale).inv_cdf(p)


def _uniform_ppf(p: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Inverse CDF of ``Uniform(loc, loc + scale)``."""
    return loc + scale * p


def _exponential_ppf(p: float, loc: float = 0.0, scale: float = 1.0) -> float:
    """Inverse CDF of the exponential distribution with mean ``scale``."""
    return loc - scale * math.log1p(-p)


#: Named reference distributions available to the theoretical QQ plot.
#: Each entry maps a name to an inverse-CDF (percent point function).
REFERENCE_DISTRIBUTIONS: dict[str, Callable[..., float]] = {
    "normal": _normal_ppf,
    "uniform": _uniform_ppf,
    "exponential": _exponential_ppf,
}


def theoretical_quantile_function(name: str) -> Callable[..., float]:
    """Look up the inverse CDF of a named reference distribution."""
    try:
        return REFERENCE_DISTRIBUTIONS[name]
    except KeyError:
        known = ", ".join(sorted(REFERENCE_DISTRIBUTIONS))
        raise ValueError(f"unknown reference distribution {name!r}; known: {known}") from None


def theoretical_qq_points(
    sample,
    *,
    dist: str = "normal",
    n_levels: int = 9,
    probs: Sequence[float] | None = None,
    standardize: bool = True,
    sample_label: str = "sample quantiles",
) -> QQPoints:
    """Build QQ points comparing ``sample`` against a theoretical distribution.

    This is the normality-check use case: the x coordinates come from the
    reference distribution's inverse CDF instead of from a second sample.

    Parameters
    ----------
    sample :
        Observations under study.
    dist :
        Name of the reference distribution (see ``REFERENCE_DISTRIBUTIONS``).
    n_levels, probs :
        Percentile grid, as in :func:`qq_points`.
    standardize :
        When True the reference quantiles are taken from the *standard*
        member of the family (loc 0, scale 1), so the expected reference
        line has the sample's mean as intercept and standard deviation as
        slope. When False the reference is matched to the sample's own
        location and scale, so the expected line is ``y = x``.
    """
    p = percentile_grid(n_levels) if probs is None else np.asarray(probs, float)
    ppf = theoretical_quantile_function(dist)

    data = np.asarray(sample, dtype=float).ravel()
    data = data[~np.isnan(data)]
    if standardize:
        loc, scale = 0.0, 1.0
    else:
        loc, scale = float(np.mean(data)), float(np.std(data, ddof=1))
        if scale == 0.0:
            scale = 1.0

    x = np.array([ppf(float(pi), loc, scale) for pi in p], dtype=float)
    return QQPoints(
        probs=p,
        x=x,
        y=quantiles(data, p),
        x_label=f"theoretical {dist} quantiles",
        y_label=sample_label,
    )
