import pytest
import numpy as np
from pyoptbin import MonotonicTreeBinning

def test_hybrid_flattening_ushape():
    """
    Test: Can we force a Tree to be Monotonic?
    Data: Bad (0-3) -> Good (4-7) -> Bad (8-11). U-Shape.
    
    1. CART alone would split into 3 groups (High, Low, High).
    2. MonotonicTree (Ascending) should merge the first 'High' and 'Low' 
       into an 'Average' block to preserve trend.
    """
    # X: 0..11
    x = list(range(12))
    # Y: 1 (Bad), 0 (Good), 1 (Bad)
    y = [1]*4 + [0]*4 + [1]*4
    
    # We allow plenty of pre-bins (max_prebins=10) so the tree *could* capture the U-shape.
    # But we enforce monotonic='ascending'.
    est = MonotonicTreeBinning(monotonic='ascending', max_prebins=10, min_prebin_size=1)
    est.fit(x, y)
    
    # Analysis:
    # CART likely finds splits at 3.5 and 7.5.
    # Indices: 0 (High risk), 1 (Low risk), 2 (High risk).
    # Ascending constraint on [High, Low, High]:
    #   Step 1: Merge 0(High) and 1(Low) -> Average.
    #   Step 2: Compare Average vs 2(High). If Avg < High, keep split.
    # Result: [Merged 0+1] < [2].
    # We expect 1 split total. The split at 7.5 (separating the final Bad block).
    
    assert len(est.splits_) == 1
    # The split should be around 7.5 (boundary between Good and 2nd Bad group)
    assert 7.0 <= est.splits_[0] <= 8.0
    
    # Check rates in table
    rates = [r['event_rate'] for r in est.table_ if not r['is_special']]
    assert sorted(rates) == rates # Strictly ascending (or flat)

def test_hybrid_prebinning_limit():
    """
    Test: Does max_prebins actually limit the granularity?
    """
    # 100 points, strictly linear risk.
    x = np.linspace(0, 100, 100)
    y = [0 if val < 50 else 1 for val in x]
    
    # We force CART to only produce 1 split (2 bins) initially.
    est = MonotonicTreeBinning(max_prebins=2, monotonic='ascending')
    est.fit(x, y)
    
    # Isotonic cannot create MORE splits than CART gave it.
    # So we expect max 1 split.
    assert len(est.splits_) <= 1
