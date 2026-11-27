import numpy as np
import pytest

from arbitration import stats


def test_boot_ci_brackets_the_mean_and_is_seeded():
    values = np.random.default_rng(1).normal(2.0, 1.0, 400)
    low, high = stats.boot_ci(values)
    assert low < values.mean() < high
    assert stats.boot_ci(values) == (low, high)


def test_boot_ci_needs_three_values():
    assert np.isnan(stats.boot_ci([1.0, 2.0])).all()


def test_paired_boot_is_tighter_than_the_spread_of_either_arm():
    rng = np.random.default_rng(2)
    item = rng.normal(0, 3.0, 300)
    a, b = item + 0.5 + rng.normal(0, 0.1, 300), item + rng.normal(0, 0.1, 300)
    out = stats.paired_boot(a, b)
    assert out["n"] == 300
    assert out["ci"][0] < 0.5 < out["ci"][1]
    assert out["ci"][1] - out["ci"][0] < 0.1


def test_paired_boot_drops_items_missing_in_either_arm():
    a = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    b = np.array([0.0, np.nan, 1.0, 2.0, 3.0])
    assert stats.paired_boot(a, b)["n"] == 3


def test_dose_trend_is_minus_one_for_a_falling_curve():
    rho, _ = stats.dose_trend([0, 1, 2, 4, 8], [0.8, 0.78, 0.7, 0.6, 0.4])
    assert rho == pytest.approx(-1.0)
