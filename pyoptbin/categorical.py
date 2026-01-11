import numpy as np
from typing import Literal
from .base import BaseBinning
from ._pyoptbin import isotonic_regression, IsotonicOptions as _IsotonicOptions

class CategoricalBinning(BaseBinning):
    def __init__(self, 
                 min_bin_size: int = 0, 
                 min_bin_difference: float = 0.0,
                 max_bins: int = 0):
        """
        Categorical Binning using Sort-by-Rate (Ordered Binning).
        Transforms categories to their event rate, sorts them, and applies Isotonic Regression.
        """
        super().__init__()
        self.min_bin_size = min_bin_size
        self.min_bin_difference = min_bin_difference
        self.max_bins = max_bins
        
        # Mappings
        self.cat_to_rate_: dict[str, float] = {}   # "Teacher" -> 0.05
        self.cat_to_bin_: dict[str, int] = {}      # "Teacher" -> 0
        self.unknown_bin_idx_: int = -1            # Index for unseen categories

    def fit(self, 
            X: list[str] | np.ndarray, 
            y: list[int] | np.ndarray, 
            sample_weight: list[float] | np.ndarray | None = None) -> "CategoricalBinning":
        
        X = np.asarray(X, dtype=str)
        y = np.asarray(y, dtype=np.int32)
        
        if sample_weight is None:
            w = np.ones(len(y), dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)

        # 1. Aggregate Data by Category
        # We need sums of Weight and Weighted Events per category
        unique_cats, inverse_idx = np.unique(X, return_inverse=True)
        
        # Fast aggregation using bincount
        cat_weights = np.bincount(inverse_idx, weights=w)
        cat_events = np.bincount(inverse_idx, weights=y * w)
        
        # Calculate Rates
        # Avoid div/0; if weight is 0, rate is 0 (though weight 0 shouldn't exist ideally)
        with np.errstate(divide='ignore', invalid='ignore'):
            cat_rates = cat_events / cat_weights
            cat_rates = np.nan_to_num(cat_rates, nan=0.0)

        # Store the mapping (Category -> Raw Rate)
        self.cat_to_rate_ = dict(zip(unique_cats, cat_rates))

        # 2. Transform Input for Isotonic
        # We Map every row X[i] -> Rate
        # This creates a numeric problem: "Bin the Rates"
        X_rates = cat_rates[inverse_idx]
        
        # 3. Run Isotonic Regression (on Rates)
        opts = _IsotonicOptions()
        opts.min_bin_size = self.min_bin_size
        opts.min_bin_difference = self.min_bin_difference
        opts.max_bins = self.max_bins
        opts.monotonic = 1 # We always want monotonic on the *rates*
        
        # Pass data to C++
        self.splits_ = isotonic_regression(X_rates.tolist(), y.tolist(), w.tolist(), opts)
        
        # 4. Finalize Mappings (Category -> Bin Index)
        # We apply the splits to the unique category rates to build a lookup table
        bin_indices = np.digitize(cat_rates, self.splits_, right=True)
        self.cat_to_bin_ = dict(zip(unique_cats, bin_indices))
        
        # Set Unknown/New categories to go to a special bin or largest bin?
        # Standard: Map to the bin that corresponds to the global average rate? 
        # Or treat as Missing? Let's use -1 for now (handled as "Unknown" in transform)
        self.unknown_bin_idx_ = -1

        # 5. Build Summary Table
        # We use X_rates to build the table so "Min/Max Value" refers to the Rates
        total_weight = float(np.sum(w))
        self.table_ = self._build_table(self.splits_, X_rates, y, w, total_weight)
        
        # Enrich table with category names
        # We iterate bins and find which categories belong to them
        for i, row in enumerate(self.table_):
            if row['is_special']: 
                continue
            
            # Find cats in this bin
            cats_in_bin = [cat for cat, b_idx in self.cat_to_bin_.items() if b_idx == i]
            # If too many, just show count
            if len(cats_in_bin) > 5:
                row['categories'] = cats_in_bin[:5] + ["..."]
            else:
                row['categories'] = cats_in_bin

        self.is_fitted_ = True
        return self

    def transform(self, X: list[str] | np.ndarray, metric: Literal["indices", "woe", "bins"] = "indices") -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Instance is not fitted yet.")
        
        X = np.asarray(X, dtype=str)
        
        # 1. Map String -> Bin Index
        # Use np.vectorize or a list comp for lookup (Dictionary lookup is fast)
        # Fallback for unknown keys is self.unknown_bin_idx_
        
        # Optimization: np.vectorize can be slow. 
        # For large data, pandas map is faster, but we avoid pandas dependency.
        # List comprehension is usually fastest pure-python approach.
        
        lookup = self.cat_to_bin_
        fallback = self.unknown_bin_idx_
        indices = np.array([lookup.get(x, fallback) for x in X], dtype=np.int32)
        
        if metric == "indices":
            return indices

        # 2. Map to Values (WoE / Strings)
        table_len = len(self.table_)
        
        if metric == "woe":
            vals = np.zeros(table_len + 1, dtype=np.float64)
            for i, row in enumerate(self.table_):
                vals[i] = row['woe']
            vals[-1] = 0.0 # Unknown
            
            safe_indices = np.where(indices == -1, table_len, indices)
            return vals[safe_indices]
            
        elif metric == "bins":
            vals = np.empty(table_len + 1, dtype=object)
            for i, row in enumerate(self.table_):
                vals[i] = row['bin']
            vals[-1] = "Unknown"
            
            safe_indices = np.where(indices == -1, table_len, indices)
            return vals[safe_indices]
            
        else:
            raise ValueError("metric must be 'indices', 'woe', or 'bins'")
