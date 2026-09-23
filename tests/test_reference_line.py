"""Reference-line fitting: robustness and the deviation metric."""

import numpy as np
import pytest

from qqplot import (
    Line,
    deviation,
    identity_line,
    ols_line,
    qq_points,
    quartile_line,
    theoretical_qq_points,
)


def test_line_predict():
    line = Line(slope=2.0, intercept=-1.0)
    np.testing.assert_allclose(line.predict([0.0, 1.0, 2.0]), [-1.0, 1.0, 3.0])


def test_ols_recovers_an_exact_linear_relationship():
    x = np.linspace(-3.0, 3.0, 25)
    y = 2.5 * x - 0.75
    line = ols_line(x, y)
    assert line.slope == pytest.approx(2.5)
    assert line.intercept == pytest.approx(-0.75)
    assert deviation(x, line, y, normalize=False) == pytest.approx(0.0, abs=1e-12)


def test_quartile_line_uses_only_the_quartile_pair():
    rng = np.random.default_rng(1)
    d2 = rng.normal(size=1000)
    d1 = 2.0 * d2 + 1.0
    line = quartile_line(d1, d2)
    assert line.slope == pytest.approx(2.0, rel=1e-9)
    assert line.intercept == pytest.approx(1.0, abs=1e-9)


def test_quartile_line_is_robust_while_ols_shifts_materially():
    """One contaminating observation should move OLS far more than the quartile line."""
    rng = np.random.default_rng(2024)
    n = 80
    baseline = rng.normal(0.0, 1.0, n)
    clean = rng.normal(0.0, 1.0, n)
    contaminated = np.concatenate([clean[:-1], [25.0]])

    # A grid reaching the endpoints puts the extreme order statistics on the plot.
    grid = np.linspace(0.0, 1.0, 41)
    pts_clean = qq_points(clean, baseline, probs=grid)
    pts_dirty = qq_points(contaminated, baseline, probs=grid)

    q_shift = abs(quartile_line(contaminated, baseline).slope
                  - quartile_line(clean, baseline).slope)
    o_shift = abs(ols_line(pts_dirty).slope - ols_line(pts_clean).slope)

    assert q_shift < 0.15, "quartile line should barely move"
    assert o_shift > 0.5, "OLS line should be dragged by the outlier"
    assert o_shift > 5 * max(q_shift, 1e-9)


def test_deviation_is_larger_for_mismatched_distributions():
    rng = np.random.default_rng(99)
    baseline = rng.normal(0.0, 1.0, 5000)
    matched = rng.normal(0.0, 1.0, 5000)
    skewed = rng.lognormal(0.0, 0.8, 5000)
    heavy = rng.standard_t(df=3, size=5000)

    dev_matched = deviation(qq_points(matched, baseline, n_levels=49), identity_line())
    dev_skewed = deviation(qq_points(skewed, baseline, n_levels=49),
                           quartile_line(skewed, baseline))
    dev_heavy = deviation(qq_points(heavy, baseline, n_levels=49),
                          quartile_line(heavy, baseline))
    dev_matched_q = deviation(qq_points(matched, baseline, n_levels=49),
                              quartile_line(matched, baseline))

    assert dev_skewed > dev_matched_q
    assert dev_heavy > dev_matched_q
    assert dev_matched < 0.1


def test_deviation_normalisation_is_scale_free():
    rng = np.random.default_rng(31)
    baseline = rng.normal(0.0, 1.0, 3000)
    skewed = rng.lognormal(0.0, 0.7, 3000)

    pts = qq_points(skewed, baseline, n_levels=49)
    pts_scaled = qq_points(1000.0 * skewed, baseline, n_levels=49)

    d1 = deviation(pts, quartile_line(skewed, baseline))
    d2 = deviation(pts_scaled, quartile_line(1000.0 * skewed, baseline))
    assert d1 == pytest.approx(d2, rel=1e-9)

    # Unnormalised deviation does scale with the data.
    raw1 = deviation(pts, quartile_line(skewed, baseline), normalize=False)
    raw2 = deviation(pts_scaled, quartile_line(1000.0 * skewed, baseline), normalize=False)
    assert raw2 == pytest.approx(1000.0 * raw1, rel=1e-6)


def test_degenerate_inputs_rejected():
    with pytest.raises(ValueError):
        ols_line([1.0, 1.0, 1.0], [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        quartile_line([1.0, 2.0, 3.0], [5.0, 5.0, 5.0])
    with pytest.raises(ValueError):
        ols_line([1.0], [1.0])


def test_quartile_line_from_points_matches_fit_from_samples():
    rng = np.random.default_rng(41)
    baseline = rng.normal(size=4000)
    sample = rng.lognormal(0.0, 0.5, 4000)
    pts = qq_points(sample, baseline, n_levels=199)

    from_points = quartile_line(pts)
    from_samples = quartile_line(sample, baseline)
    assert from_points.slope == pytest.approx(from_samples.slope, rel=0.02)
    assert from_points.intercept == pytest.approx(from_samples.intercept, abs=0.02)


def test_theoretical_points_accept_both_line_fits():
    rng = np.random.default_rng(43)
    pts = theoretical_qq_points(rng.normal(3.0, 2.0, 2000), n_levels=49, standardize=True)
    for line in (quartile_line(pts), ols_line(pts)):
        assert np.isfinite(line.slope) and np.isfinite(line.intercept)
        assert deviation(pts, line) < 0.15
