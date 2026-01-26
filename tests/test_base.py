import pytest
import numpy as np
from pyoptbin.base import ContinuousBinning


# --- MOCK CLASS ---
class MockBinning(ContinuousBinning):
    def fit_manual(self, X, y, splits, sample_weight=None):
        X_clean, y_clean, w_clean, total_weight = self._prepare_data(
            X, y, sample_weight
        )
        self.splits_ = splits
        self.table_ = self._build_table(splits, X_clean, y_clean, w_clean, total_weight)
        self.is_fitted_ = True
        return self


# --- TESTS ---


def test_iv_calculation_exact():
    """
    Test 1: Verify IV math against a manual calculation.
    """
    # Bin A: 10 Good, 10 Bad (Total 20)
    # Bin B: 90 Good, 10 Bad (Total 100)
    X = [0.1] * 20 + [0.9] * 100
    y = [1] * 10 + [0] * 10 + [1] * 10 + [0] * 90

    est = MockBinning()
    est.fit_manual(X, y, splits=[0.5])

    row_a = est.table_[0]
    row_b = est.table_[1]

    # FIX: Use 'weighted_events' instead of 'events'
    assert row_a["weighted_events"] == 10
    assert row_a["weighted_non_events"] == 10
    assert row_b["weighted_events"] == 10
    assert row_b["weighted_non_events"] == 90

    # Check IV (approx 0.878)
    assert np.isclose(est.iv, 0.878, atol=0.01)


def test_missing_value_logic():
    """
    Test 2: Does the base class correctly separate NaNs into a special bin?
    """
    X = [1.0] * 5 + [np.nan] * 5
    y = [0] * 5 + [1] * 5

    est = MockBinning()
    est.fit_manual(X, y, splits=[])

    # Expect 2 rows in table
    assert len(est.table_) == 2

    row_num = est.table_[0]
    row_nan = est.table_[1]

    assert row_num["is_special"] is False
    assert row_nan["is_special"] is True
    assert row_nan["bin"] == "Missing"

    # FIX: Use 'weighted_events'
    assert row_nan["weighted_events"] == 5

    # Check Transform handles NaN
    idx = est.transform(X, metric="indices")
    assert np.all(idx[:5] == 0)
    assert np.all(idx[5:] == 1)


def test_empty_bin_handling():
    """
    Test 3: What if a split exists but nobody lives there?
    """
    X = [10.0] * 10
    y = [0] * 10

    est = MockBinning()
    est.fit_manual(X, y, splits=[5.0])

    assert len(est.table_) == 1
    assert est.table_[0]["min_value"] == 5.0

    idx = est.transform([10], metric="indices")
    assert idx[0] == 1

    idx_empty = est.transform([2], metric="indices")
    assert idx_empty[0] == 0


def test_woe_smoothing():
    """
    Test 4: Avoid Infinity IV.
    """
    X = [1] * 10
    y = [0] * 10

    est = MockBinning()
    est.fit_manual(X, y, splits=[])

    woe = est.table_[0]["woe"]
    assert np.isfinite(woe)
    assert woe < -5.0
