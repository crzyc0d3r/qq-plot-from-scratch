"""QQ point construction: identical laws hug y = x, different ones do not."""

import numpy as np
import pytest

from qqplot import (
    deviation,
    deviation_from_identity,
    identity_line,
    qq_points,
    quartile_line,
    theoretical_qq_points,
    theoretical_quantile_function,
)


def test_sample_against_itself_is_exactly_the_identity_line():
    rng = np.random.default_rng(0)
    sample = rng.normal(size=500)
    pts = qq_points(sample, sample, n_levels=49)
    np.testing.assert_allclose(pts.x, pts.y)
    assert deviation_from_identity(pts) == pytest.approx(0.0, abs=1e-12)


def test_identical_distributions_hug_the_identity_line():
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, 5000)
    b = rng.normal(0.0, 1.0, 5000)
    pts = qq_points(a, b, n_levels=49)

    # Points sit close to y = x, and the fitted quartile line is near y = x.
    assert deviation_from_identity(pts) < 0.1
    line = quartile_line(a, b)
    assert line.slope == pytest.approx(1.0, abs=0.1)
    assert line.intercept == pytest.approx(0.0, abs=0.1)


def test_shifted_and_scaled_sample_is_still_a_straight_line():
    rng = np.random.default_rng(11)
    base = rng.normal(0.0, 1.0, 4000)
    transformed = 3.0 * base + 5.0
    pts = qq_points(transformed, base, n_levels=99)

    line = quartile_line(transformed, base)
    assert line.slope == pytest.approx(3.0, rel=1e-6)
    assert line.intercept == pytest.approx(5.0, abs=1e-6)
    # A linear transform preserves straightness exactly.
    assert deviation(pts, line, normalize=False) == pytest.approx(0.0, abs=1e-9)


def test_point_count_follows_the_percentile_grid():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=300), rng.normal(size=300)
    for n_levels in (4, 9, 49, 199):
        assert len(qq_points(a, b, n_levels=n_levels)) == n_levels


def test_explicit_probs_override_n_levels():
    rng = np.random.default_rng(4)
    a, b = rng.normal(size=200), rng.normal(size=200)
    pts = qq_points(a, b, n_levels=99, probs=[0.25, 0.5, 0.75])
    assert len(pts) == 3
    np.testing.assert_allclose(pts.probs, [0.25, 0.5, 0.75])


def test_as_array_round_trip():
    rng = np.random.default_rng(5)
    pts = qq_points(rng.normal(size=100), rng.normal(size=100), n_levels=9)
    arr = pts.as_array()
    assert arr.shape == (9, 2)
    np.testing.assert_allclose(arr[:, 0], pts.x)
    np.testing.assert_allclose(arr[:, 1], pts.y)


# -- theoretical QQ ---------------------------------------------------------
def test_normal_ppf_known_values():
    ppf = theoretical_quantile_function("normal")
    assert ppf(0.5) == pytest.approx(0.0, abs=1e-12)
    assert ppf(0.975) == pytest.approx(1.959963985, abs=1e-6)
    assert ppf(0.25) == pytest.approx(-0.6744897502, abs=1e-6)


def test_unknown_reference_distribution_rejected():
    with pytest.raises(ValueError):
        theoretical_quantile_function("cauchy")


def test_normal_sample_passes_its_own_normality_check():
    rng = np.random.default_rng(13)
    sample = rng.normal(50.0, 4.0, 5000)
    pts = theoretical_qq_points(sample, dist="normal", n_levels=49, standardize=False)
    assert deviation_from_identity(pts) < 0.05


def test_skewed_sample_fails_the_normality_check():
    rng = np.random.default_rng(17)
    normalish = rng.normal(0.0, 1.0, 5000)
    skewed = rng.lognormal(0.0, 0.8, 5000)

    dev_normal = deviation(
        theoretical_qq_points(normalish, n_levels=49, standardize=False), identity_line()
    )
    dev_skewed = deviation(
        theoretical_qq_points(skewed, n_levels=49, standardize=False), identity_line()
    )
    assert dev_skewed > 5 * dev_normal


def test_standardized_reference_recovers_location_and_scale():
    rng = np.random.default_rng(19)
    sample = rng.normal(12.0, 3.0, 20000)
    pts = theoretical_qq_points(sample, dist="normal", n_levels=99, standardize=True)
    line = quartile_line(pts)
    assert line.slope == pytest.approx(3.0, rel=0.05)
    assert line.intercept == pytest.approx(12.0, abs=0.15)


def test_uniform_and_exponential_references_available():
    rng = np.random.default_rng(23)
    uni = theoretical_qq_points(rng.uniform(0, 1, 4000), dist="uniform",
                                n_levels=49, standardize=True)
    exp = theoretical_qq_points(rng.exponential(1.0, 4000), dist="exponential",
                                n_levels=49, standardize=True)
    assert deviation_from_identity(uni) < 0.05
    assert deviation_from_identity(exp) < 0.10
