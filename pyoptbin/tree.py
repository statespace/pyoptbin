import numpy as np
from .base import ContinuousBinning
from ._pyoptbin import cart_binning, CartOptions as _CartOptions

class DecisionTreeBinning(ContinuousBinning):
    def __init__(self, 
                 max_bins: int = 10,
                 min_bin_size: int = 5,
                 min_impurity_decrease: float = 0.0):
        super().__init__()
        self.max_bins = max_bins
        self.min_bin_size = min_bin_size
        self.min_impurity_decrease = min_impurity_decrease

    def fit(self, 
            X: list[float] | np.ndarray, 
            y: list[int] | np.ndarray,
            sample_weight: list[float] | np.ndarray | None = None) -> "DecisionTreeBinning":
        
        X_clean, y_clean, w_clean, total_weight = self._prepare_data(X, y, sample_weight)
        
        opts = _CartOptions()
        opts.max_bins = self.max_bins
        opts.min_bin_size = self.min_bin_size
        opts.min_impurity_decrease = self.min_impurity_decrease
        
        # Pass weights to C++
        self.splits_ = cart_binning(X_clean.tolist(), y_clean.tolist(), w_clean.tolist(), opts)
        
        self.table_ = self._build_table(self.splits_, X_clean, y_clean, w_clean, total_weight)
        
        self.is_fitted_ = True
        return self
