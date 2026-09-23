"""Quantile estimation from first principles.

The only primitive a QQ plot really needs is a way to ask a sample:
"what value sits at percentile level p?"  This module implements that
from the order statistics of the sample, using the standard *type-7*
definition (the default used by most numerical libraries).

Type-7 definition
-----------------
Given a sample of ``n`` observations sorted ascending as
``x[0] <= x[1] <= ... <= x[n-1]`` and a probability ``p`` in ``[0, 1]``:

    h = (n - 1) * p
    lo = floor(h), hi = ceil(h)
    Q(p) = x[lo] + (h - lo) * (x[hi] - x[lo])

That is: map ``p`` onto a fractional position in the array of order
statistics and linearly interpolate between the two neighbours. When
``h`` lands exactly on an integer the interpolation weight is zero and
the order statistic is returned unchanged.
"""

from __future__ import annotations

import numpy as np

__all__ = ["order_statistics", "quantile", "quantiles", "percentile_grid"]


def order_statistics(sample) -> np.ndarray:
    """Return the sample sorted ascending, as a 1-D float array.

    NaNs are dropped: a missing observation has no rank.
    """
    arr = np.asarray(sample, dtype=float).ravel()
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise ValueError("cannot compute quantiles of an empty sample")
    return np.sort(arr)


def quantile(sample, p: float) -> float:
    """Estimate the ``p``-quantile of ``sample`` (type-7, ``p`` in [0, 1])."""
    return float(quantiles(sample, [p])[0])


def quantiles(sample, probs) -> np.ndarray:
    """Estimate several quantiles at once.

    Parameters
    ----------
    sample :
        Observations; order does not matter.
    probs :
        Iterable of probability levels in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        One estimated quantile per requested level, same order as input.
    """
    probs = np.asarray(probs, dtype=float).ravel()
    if probs.size and (np.nanmin(probs) < 0.0 or np.nanmax(probs) > 1.0):
        raise ValueError("probability levels must lie in [0, 1]")

    x = order_statistics(sample)
    n = x.size
    if n == 1:
        return np.full(probs.shape, x[0])

    # Fractional index into the order statistics.
    h = (n - 1) * probs
    lo = np.floor(h).astype(int)
    hi = np.ceil(h).astype(int)
    # Guard the top end against floating point overshoot.
    lo = np.clip(lo, 0, n - 1)
    hi = np.clip(hi, 0, n - 1)

    weight = h - lo
    return x[lo] + weight * (x[hi] - x[lo])


def percentile_grid(n_levels: int = 9, *, endpoints: bool = False) -> np.ndarray:
    """Build an evenly spaced grid of probability levels.

    With ``endpoints=False`` (the default) the grid excludes 0 and 1, so
    the returned levels for ``n_levels=9`` are the deciles
    ``0.1, 0.2, ..., 0.9``. Excluding the endpoints keeps the plot away
    from the sample minimum and maximum, which are the noisiest points.

    With ``endpoints=True`` the grid spans ``[0, 1]`` inclusive.
    """
    if n_levels < 2:
        raise ValueError("need at least two percentile levels")
    if endpoints:
        return np.linspace(0.0, 1.0, n_levels)
    return np.linspace(0.0, 1.0, n_levels + 2)[1:-1]
