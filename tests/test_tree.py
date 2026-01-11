import pytest
import numpy as np
from pyoptbin import DecisionTreeBinning

def test_tree_u_shape_pattern():
    """
    Test 1: The 'Killer Feature' of Trees.
    Isotonic would flatten a U-shape (High-Low-High risk). 
    A Tree should be able to capture it by creating splits at both inflection points.
    """
    # Data Pattern:
    # 0..3:   Bad (Target=1)
    # 4..7:   Good (Target=0)
    # 8..11:  Bad (Target=1)
    x = list(range(12))
    y = [1, 1, 1, 1,  0, 0, 0, 0,  1, 1, 1, 1]
    
    # We ask for exactly 3 bins.
    est = DecisionTreeBinning(max_bins=3, min_bin_size=2)
    est.fit(x, y)
    
    # Expect 2 splits -> 3 bins.
    # Split 1: Around 3.5 (Separates first Bad from Good)
    # Split 2: Around 7.5 (Separates Good from second Bad)
    assert len(est.splits_) == 2
    
    # Verify split locations approximately
    splits = sorted(est.splits_)
    assert 3.0 <= splits[0] <= 4.0
    assert 7.0 <= splits[1] <= 8.0
    
    # Check that IV is high (perfect separation > 0)
    assert est.iv > 0.0

def test_tree_weighted_split():
    """
    Test 2: Do weights actually change the outcome?
    We set up a scenario where 'Count' logic would ignore a point, 
    but 'Weight' logic is forced to split it.
    """
    # X=1:  Two 'Good' records (Weight 1 each)
    # X=10: One 'Bad' record (Weight 100) -> HUGE risk mass
    x = [1, 1, 10]
    y = [0, 0, 1]
    w = [1, 1, 100] 
    
    # With min_bin_size=5 (interpreted as weight), unweighted count (size=1) 
    # would be too small to split. But weighted size (100) is plenty.
    est = DecisionTreeBinning(max_bins=2, min_bin_size=2)
    est.fit(x, y, sample_weight=w)
    
    # It MUST find a split to isolate the massive weighted risk at X=10
    assert len(est.splits_) == 1
    assert 1.0 <= est.splits_[0] <= 10.0
    
    # Verify table weights
    table = est.table_
    # Bin 0 (Low X) -> Weight 2.0
    # Bin 1 (High X) -> Weight 100.0
    assert table[0]['weight'] == 2.0
    assert table[1]['weight'] == 100.0

def test_tree_pruning_noise():
    """
    Test 3: Does min_impurity_decrease stop us from splitting noise?
    """
    # 50 samples of random noise.
    # Even if max_bins=10, we shouldn't make splits if they don't gain information.
    np.random.seed(42)
    x = np.random.rand(50).tolist()
    y = np.random.randint(0, 2, 50).tolist()
    
    # Set a very high barrier for splitting
    est = DecisionTreeBinning(max_bins=10, min_impurity_decrease=10.0)
    est.fit(x, y)
    
    # Expect 0 splits (1 single bucket) because no split yields Gain > 10.0
    assert len(est.splits_) == 0
    assert len(est.table_) == 1 

def test_exact_max_bins():
    """
    Test 4: Best-First growth should hit max_bins exactly (if splits are valid).
    We provide 5 distinct blocks of alternating risk (0, 1, 0, 1, 0).
    The tree MUST split 4 times to isolate these blocks.
    """
    # X: 0..99
    x = list(range(100))
    
    # Y: Five blocks of 20 records each
    # Block 1 (0-19):  Target 0
    # Block 2 (20-39): Target 1
    # Block 3 (40-59): Target 0
    # Block 4 (60-79): Target 1
    # Block 5 (80-99): Target 0
    y = [0]*20 + [1]*20 + [0]*20 + [1]*20 + [0]*20
    
    # Request exactly 5 bins
    # min_bin_size=5 is safe (each block is 20)
    est = DecisionTreeBinning(max_bins=5, min_bin_size=5)
    est.fit(x, y)
    
    # Now it should successfully find the 4 boundaries (approx 19.5, 39.5, etc.)
    assert len(est.splits_) == 4
    assert len(est.table_) == 5
    
    # Optional: Verify splits are roughly correct
    splits = sorted(est.splits_)
    assert 19 <= splits[0] <= 20
    assert 39 <= splits[1] <= 40
    assert 59 <= splits[2] <= 60
    assert 79 <= splits[3] <= 80

