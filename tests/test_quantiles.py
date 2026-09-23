"""The hand-rolled quantile estimator must agree with the reference one."""

import numpy as np
import pytest

from qqplot.quantiles import order_statistics, percentile_grid, quantile, quantiles


@pytest.mark.parametrize("n", [1, 2, 3, 5, 17, 100, 1001])
def test_matches_numpy_quantile_on_random_samples(n):
    rng = np.random.default_rng(n)
    sample = rng.normal(size=n)
    probs = np.linspace(0.0, 1.0, 51)

    ours = quantiles(sample, probs)
    theirs = np.quantile(sample, probs, method="linear")  # method="linear" is type-7

    np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "sample",
    [
        [1, 2, 3, 4],
        [5.0],
        [2, 2, 2, 2, 2],
        [-3.5, 0.0, 1e6],
        list(range(10))[::-1],
    ],
)
def test_matches_numpy_quantile_on_edge_cases(sample):
    probs = [0.0, 0.01, 0.25, 0.5, 0.75, 0.99, 1.0]
    np.testing.assert_allclose(
        quantiles(sample, probs), np.quantile(sample, probs), atol=1e-12
    )


def test_known_interpolated_value():
    # n = 4, p = 0.5 -> h = 1.5 -> midpoint of x[1] and x[2].
    assert quantile([10, 20, 30, 40], 0.5) == pytest.approx(25.0)
    # p = 0.25 -> h = 0.75 -> three quarters of the way from x[0] to x[1].
    assert quantile([10, 20, 30, 40], 0.25) == pytest.approx(17.5)


def test_order_statistics_sorts_and_drops_nan():
    out = order_statistics([3.0, np.nan, 1.0, 2.0])
    np.testing.assert_allclose(out, [1.0, 2.0, 3.0])


def test_empty_sample_rejected():
    with pytest.raises(ValueError):
        quantile([], 0.5)


def test_probability_range_validated():
    with pytest.raises(ValueError):
        quantiles([1, 2, 3], [0.5, 1.5])


def test_percentile_grid_shapes():
    deciles = percentile_grid(9)
    np.testing.assert_allclose(deciles, np.arange(1, 10) / 10.0)
    assert deciles.min() > 0.0 and deciles.max() < 1.0

    inclusive = percentile_grid(5, endpoints=True)
    assert inclusive[0] == 0.0 and inclusive[-1] == 1.0

    with pytest.raises(ValueError):
        percentile_grid(1)
