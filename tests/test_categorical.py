import pytest
import numpy as np
from pyoptbin import CategoricalBinning


def test_categorical_sort_by_rate():
    """
    Test 1: The Core Logic.
    The algorithm should discover that A is safe, B is medium, C is risky,
    and bin them based on that order, NOT alphabetical order.
    """
    # Categories:
    # "A": 0% Bad (Safe)
    # "B": 50% Bad (Medium)
    # "C": 100% Bad (Risky)
    X = ["A"] * 10 + ["B"] * 10 + ["C"] * 10
    y = [0] * 10 + [0] * 5 + [1] * 5 + [1] * 10

    # We want 3 bins.
    est = CategoricalBinning(max_bins=3)
    est.fit(X, y)

    # Check Transform logic
    # We expect indices to follow risk: A(Low) < B(Medium) < C(High)
    idx = est.transform(["A", "B", "C"], metric="indices")

    assert idx[0] <= idx[1] <= idx[2]

    # Check that we actually have 3 distinct bins (since max_bins=3 and data allows it)
    # Note: If min_bin_size is default (0), it should keep them separate.
    assert len(est.splits_) == 2  # 2 splits = 3 bins


def test_categorical_weighted_rate():
    """
    Test 2: Do weights change the sort order?
    """
    # Cat "A": 1 Bad, 1 Good. Raw Rate = 50%.
    # Cat "B": 1 Bad, 1 Good. Raw Rate = 50%.

    # BUT we add weights:
    # For "A": The Bad is tiny weight (1), Good is huge (100) -> Weighted Rate ~ 1%
    # For "B": The Bad is huge (100), Good is tiny (1)       -> Weighted Rate ~ 99%

    X = ["A", "A", "B", "B"]
    y = [1, 0, 1, 0]
    w = [1, 100, 100, 1]

    est = CategoricalBinning(max_bins=2)
    est.fit(X, y, sample_weight=w)

    # Verify "A" is treated as Safe (Bin 0) and "B" as Risky (Bin 1)
    idx = est.transform(["A", "B"], metric="indices")

    # A should be lower index than B
    assert idx[0] < idx[1]

    # Verify WoE
    woe = est.transform(["A", "B"], metric="woe")
    assert woe[0] < 0  # Safe = Negative WoE (usually) or at least lower
    assert woe[1] > 0  # Risky = Positive WoE
    assert woe[0] < woe[1]


def test_categorical_unknown_handling():
    """
    Test 3: What happens when we see a ghost? 👻
    Input category "Z" was never seen during fit.
    """
    X = ["A", "B"]
    y = [0, 1]

    est = CategoricalBinning()
    est.fit(X, y)

    # 1. Transform Indices
    # Unknowns map to -1 internally
    idx = est.transform(["Z"], metric="indices")
    assert idx[0] == -1

    # 2. Transform WoE
    # Unknowns map to 0.0 (Neutral WoE)
    woe = est.transform(["Z"], metric="woe")
    assert woe[0] == 0.0

    # 3. Transform Strings
    # Unknowns map to "Unknown" string
    lbl = est.transform(["Z"], metric="bins")
    assert lbl[0] == "Unknown"


def test_categorical_rare_merging():
    """
    Test 4: Does it merge rare categories?
    If we have many tiny categories, min_bin_size should force them together.
    """
    # 20 categories, each with 1 observation.
    # 10 are Good, 10 are Bad.
    # If we run with min_bin_size=5, it CANNOT keep them separate.
    # It must group them into larger buckets.

    X = [str(i) for i in range(20)]
    y = [0] * 10 + [1] * 10

    est = CategoricalBinning(min_bin_size=5)
    est.fit(X, y)

    # We expect fewer than 20 bins. Likely 2 bins (All Goods merged, All Bads merged)
    # or just 1 bin if strictly constrained.
    assert len(est.table_) < 20

    # Check that table contains the actual category names in the "categories" list
    # The 'categories' field in table is a list of strings
    assert isinstance(est.table_[0]["categories"], list)
    assert len(est.table_[0]["categories"]) > 0
