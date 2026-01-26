import numpy as np
from typing import Literal
from .base import ContinuousBinning, BinTable
from ._pyoptbin import isotonic_regression, IsotonicOptions as _IsotonicOptions

class IsotonicBinning(ContinuousBinning):
    def __init__(self, 
                 monotonic: Literal["auto", "ascending", "descending"] = "auto", 
                 min_bin_size: int = 0, 
                 min_bin_difference: float = 0.0,
                 max_bins: int = 0):
        super().__init__()
        self.monotonic = monotonic
        self.min_bin_size = min_bin_size
        self.min_bin_difference = min_bin_difference
        self.max_bins = max_bins
        
        self.monotonic_actual_: str = ""
        self.table_asc_: BinTable = []  
        self.table_desc_: BinTable = [] 

    def fit(self, 
            X: list[float] | np.ndarray, 
            y: list[int] | np.ndarray,
            sample_weight: list[float] | np.ndarray | None = None) -> "IsotonicBinning":
            
        X_clean, y_clean, w_clean, total_weight = self._prepare_data(X, y, sample_weight)

        opts = _IsotonicOptions()
        opts.min_bin_size = self.min_bin_size
        opts.min_bin_difference = self.min_bin_difference
        opts.max_bins = self.max_bins

        if self.monotonic == 'auto':
            # Ascending
            opts.monotonic = 1
            splits_asc = isotonic_regression(X_clean.tolist(), y_clean.tolist(), w_clean.tolist(), opts)
            self.table_asc_ = self._build_table(splits_asc, X_clean, y_clean, w_clean, total_weight)
            iv_asc = sum(r['iv'] for r in self.table_asc_)

            # Descending
            opts.monotonic = -1
            splits_desc = isotonic_regression(X_clean.tolist(), y_clean.tolist(), w_clean.tolist(), opts)
            self.table_desc_ = self._build_table(splits_desc, X_clean, y_clean, w_clean, total_weight)
            iv_desc = sum(r['iv'] for r in self.table_desc_)

            # Compare
            if iv_desc > iv_asc:
                self.splits_ = splits_desc
                self.table_ = self.table_desc_
                self.monotonic_actual_ = 'descending'
            else:
                self.splits_ = splits_asc
                self.table_ = self.table_asc_
                self.monotonic_actual_ = 'ascending'
        else:
            opts.monotonic = 1 if self.monotonic == 'ascending' else -1
            self.splits_ = isotonic_regression(X_clean.tolist(), y_clean.tolist(), w_clean.tolist(), opts)
            self.table_ = self._build_table(self.splits_, X_clean, y_clean, w_clean, total_weight)
            self.monotonic_actual_ = self.monotonic

            if self.monotonic == 'ascending':
                self.table_asc_ = self.table_
            else:
                self.table_desc_ = self.table_

        self.is_fitted_ = True
        return self
