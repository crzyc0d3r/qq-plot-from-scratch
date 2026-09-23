"""A from-scratch quantile-quantile plot.

Public surface
--------------
``quantiles``       type-7 quantile estimation from order statistics
``qq_points``       QQ point set from two samples
``theoretical_qq_points``
                    QQ point set from one sample against a reference law
``quartile_line``   robust reference line through the 25th/75th pairs
``ols_line``        least-squares reference line (outlier sensitive)
``deviation``       normalised RMS distance of the scatter from a line
``plot_qq``         matplotlib rendering
"""

from .quantiles import order_statistics, percentile_grid, quantile, quantiles
from .qqplot import (
    REFERENCE_DISTRIBUTIONS,
    QQPoints,
    qq_points,
    theoretical_qq_points,
    theoretical_quantile_function,
)
from .reference_line import (
    Line,
    deviation,
    deviation_from_identity,
    identity_line,
    ols_line,
    quartile_line,
)

__version__ = "1.0.0"

__all__ = [
    "order_statistics",
    "quantile",
    "quantiles",
    "percentile_grid",
    "QQPoints",
    "qq_points",
    "theoretical_qq_points",
    "theoretical_quantile_function",
    "REFERENCE_DISTRIBUTIONS",
    "Line",
    "quartile_line",
    "ols_line",
    "identity_line",
    "deviation",
    "deviation_from_identity",
    "__version__",
]


def __getattr__(name):
    """Lazily expose the plotting helpers.

    Importing matplotlib is comparatively slow and pulls in a GUI
    backend, so the rendering functions are only imported on first use.
    """
    if name in {"plot_qq", "plot_qq_grid", "plot_percentile_construction"}:
        from . import plotting

        return getattr(plotting, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
