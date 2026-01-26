from typing import Any, List

class IsotonicOptions:
    max_bins: int
    min_bin_size: int
    min_bin_difference: float
    monotonic: int
    def __init__(self) -> None: ...

class CartOptions:
    max_bins: int
    min_bin_size: int
    min_impurity_decrease: float
    def __init__(self) -> None: ...

def isotonic_regression(
    x: List[float], 
    y: List[int], 
    weights: List[float], 
    options: IsotonicOptions
) -> List[float]: ...

def cart_binning(
    x: List[float], 
    y: List[int], 
    weights: List[float], 
    options: CartOptions
) -> List[float]: ...
