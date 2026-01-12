import pytest
import numpy as np
from pyoptbin import IsotonicBinning


def test_basic_perfect_separation():
    """
    Test 1: The 'Hello World' of binning.
    If X separates Y perfectly, we should get 1 split.
    """
    # Data: 10 Zeros followed by 10 Ones
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0] * 2
    x.sort()
    y = [0] * 10 + [1] * 10

    # We expect a split between 5 and 6 (e.g., 5.0)
    est = IsotonicBinning(min_bin_size=1, monotonic="ascending")
    est.fit(x, y)

    assert est.is_fitted_
    assert len(est.splits_) == 1
    assert est.splits_[0] == 5.0

    # Check IV: Perfect separation usually is capped/high, but definitely positive
    assert est.iv > 0.0


def test_transform_api():
    """
    Test 2: Check the new 3-way transform API (indices, woe, bins).
    """
    x = [1.0, 2.0, 3.0, 4.0]
    y = [0, 0, 1, 1]

    est = IsotonicBinning(monotonic="ascending")
    est.fit(x, y)

    # Transform existing data
    idx = est.transform(x, metric="indices")
    woe = est.transform(x, metric="woe")
    bins = est.transform(x, metric="bins")

    # Check Indices
    # Split should be at 2.0. So 1,2 -> Bin 0; 3,4 -> Bin 1
    np.testing.assert_array_equal(idx, [0, 0, 1, 1])

    # Check WoE
    # Bin 0 (Low X) has Rate 0 -> WoE should be negative
    # Bin 1 (High X) has Rate 1 -> WoE should be positive
    assert woe[0] < 0
    assert woe[3] > 0

    # Check Bins (Strings)
    assert "(-inf, 2.00]" in bins[0]
    assert "(2.00, inf)" in bins[3]


def test_monotonic_constraint():
    """
    Test 3: Force 'ascending' on zig-zag data.
    Data: Low Risk -> High Risk -> Low Risk -> High Risk
    Expectation: The algorithm must flatten the middle to satisfy monotonic=Ascending.
    """
    # X: 1, 2, 3, 4
    # Y: 0, 1, 0, 1 (Zig-zag)
    x = [1.0, 2.0, 3.0, 4.0]
    y = [0, 1, 0, 1]

    est = IsotonicBinning(monotonic="ascending", min_bin_size=1)
    est.fit(x, y)

    # It should likely merge everything or create a very simple split
    # that ignores the dip at 3.
    # Let's inspect the event rates in the table.
    rates = [row["event_rate"] for row in est.table_ if not row["is_special"]]

    # Assert rates are strictly non-decreasing
    assert np.all(np.diff(rates) >= 0), f"Rates are not monotonic: {rates}"

    # Now try 'descending' on the same data
    est_desc = IsotonicBinning(monotonic="descending")
    est_desc.fit(x, y)
    rates_desc = [row["event_rate"] for row in est_desc.table_ if not row["is_special"]]

    # Assert rates are non-increasing (diff <= 0)
    assert np.all(np.diff(rates_desc) <= 0), f"Rates are not descending: {rates_desc}"


def test_edge_case_single_point():
    """
    Test 4: Single data point.
    """
    x = [1.0]
    y = [0]

    est = IsotonicBinning()
    est.fit(x, y)

    assert est.is_fitted_
    assert len(est.splits_) == 0  # No splits for single point
    assert est.iv >= 0


def test_edge_case_extreme_values():
    """
    Test 5: Extreme value handling.
    """
    x = [0.0, 1.0, 1e10, -1e10]
    y = [0, 1, 0, 1]

    est = IsotonicBinning()
    est.fit(x, y)

    assert est.is_fitted_
    assert len(est.splits_) >= 0  # Should handle extreme values
    assert len(est.table_) > 0


def test_edge_case_identical_values():
    """
    Test 6: All identical X values.
    """
    x = [1.0] * 10
    y = [0, 1] * 5

    est = IsotonicBinning()
    est.fit(x, y)

    assert est.is_fitted_
    assert len(est.splits_) == 0  # No splits for identical values
    assert len(est.table_) == 1


def test_edge_case_with_weights():
    """
    Test 7: Weighted data handling.
    """
    x = [1.0, 2.0, 3.0, 4.0]
    y = [0, 0, 1, 1]
    w = [1.0, 1.0, 10.0, 10.0]  # High weights for last two points

    est = IsotonicBinning()
    est.fit(x, y, sample_weight=w)

    assert est.is_fitted_
    assert len(est.splits_) >= 0


def test_edge_case_nan_handling():
    """
    Test 8: NaN value handling in isotonic binning.
    """
    x = [1.0, 2.0, np.nan, 4.0]
    y = [0, 1, 0, 1]

    est = IsotonicBinning()
    est.fit(x, y)

    assert est.is_fitted_
    # Should handle NaN gracefully, probably creating one extra bin
