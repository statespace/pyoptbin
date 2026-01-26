import numpy as np
from typing import Literal, List, Union
from .base import ContinuousBinning
from ._pyoptbin import cart_binning, CartOptions, isotonic_regression, IsotonicOptions


class MonotonicTreeBinning(ContinuousBinning):
    def __init__(
        self,
        monotonic: Literal["auto", "ascending", "descending"] = "auto",
        max_prebins: int = 20,
        min_prebin_size: int = 5,
        min_bin_difference: float = 0.0,
        max_bins: int = 10,
    ):
        """
        Hybrid Binning: CART Pre-binning + Isotonic Monotonicity Constraint.

        1. Fits a Decision Tree to find 'max_prebins' candidate splits.
        2. Applies Isotonic Regression on the resulting leaves to enforce monotonicity
           and reduce the number of bins to 'max_bins' or fewer.

        Parameters
        ----------
        monotonic : str
            Direction of the trend ('auto', 'ascending', 'descending').
        max_prebins : int
            Number of initial bins proposed by the Decision Tree (CART).
            Higher values allow more granular initial cuts.
        min_prebin_size : int
            Minimum size (weight) for the CART leaf nodes.
        min_bin_difference : float
            Minimum event rate difference required between final monotonic bins.
        max_bins : int
            Maximum number of final monotonic bins.
        """
        super().__init__()
        self.monotonic = monotonic
        self.max_prebins = max_prebins
        self.min_prebin_size = min_prebin_size
        self.min_bin_difference = min_bin_difference
        self.max_bins = max_bins

        self.monotonic_actual_: str = ""
        self.tree_splits_: List[float] = []

    def fit(
        self,
        X: Union[List[float], np.ndarray],
        y: Union[List[int], np.ndarray],
        sample_weight: Union[List[float], np.ndarray, None] = None,
    ) -> "MonotonicTreeBinning":
        X_clean, y_clean, w_clean, total_weight = self._prepare_data(
            X, y, sample_weight
        )

        # --- STEP 1: CART Pre-binning ---
        cart_opts = CartOptions()
        cart_opts.max_bins = self.max_prebins
        cart_opts.min_bin_size = self.min_prebin_size
        cart_opts.min_impurity_decrease = 0.0  # We want granular splits first

        self.tree_splits_ = cart_binning(
            X_clean.tolist(), y_clean.tolist(), w_clean.tolist(), cart_opts
        )

        if not self.tree_splits_:
            # If CART fails to find any splits (e.g. pure data), we rely on Isotonic on raw data?
            # Or just return empty. Returning empty is safer.
            self.splits_ = []
            self.table_ = self._build_table([], X_clean, y_clean, w_clean, total_weight)
            self.is_fitted_ = True
            return self

        # --- STEP 2: Map X to "Bin Indices" ---
        # We treat the Tree Leaves as an ordered ordinal variable: 0, 1, 2...
        # digitize returns 0..len(splits).
        X_binned = np.digitize(X_clean, self.tree_splits_, right=True).astype(float)

        # --- STEP 3: Isotonic Regression on Indices ---
        iso_opts = IsotonicOptions()
        iso_opts.min_bin_size = 0  # Handled by pre-binning mostly, but could set
        iso_opts.min_bin_difference = self.min_bin_difference
        iso_opts.max_bins = self.max_bins

        # Determine direction
        direction = 0
        if self.monotonic == "ascending":
            direction = 1
        elif self.monotonic == "descending":
            direction = -1

        if self.monotonic == "auto":
            # Try both and pick best IV
            iso_opts.monotonic = 1
            idx_splits_asc = isotonic_regression(
                X_binned.tolist(), y_clean.tolist(), w_clean.tolist(), iso_opts
            )

            iso_opts.monotonic = -1
            idx_splits_desc = isotonic_regression(
                X_binned.tolist(), y_clean.tolist(), w_clean.tolist(), iso_opts
            )

            # Helper to calculate IV for candidates
            splits_asc = self._indices_to_splits(idx_splits_asc)
            table_asc = self._build_table(
                splits_asc, X_clean, y_clean, w_clean, total_weight
            )
            iv_asc = sum(r["iv"] for r in table_asc)

            splits_desc = self._indices_to_splits(idx_splits_desc)
            table_desc = self._build_table(
                splits_desc, X_clean, y_clean, w_clean, total_weight
            )
            iv_desc = sum(r["iv"] for r in table_desc)

            if iv_desc > iv_asc:
                self.splits_ = splits_desc
                self.table_ = table_desc
                self.monotonic_actual_ = "descending"
            else:
                self.splits_ = splits_asc
                self.table_ = table_asc
                self.monotonic_actual_ = "ascending"
        else:
            iso_opts.monotonic = direction
            idx_splits = isotonic_regression(
                X_binned.tolist(), y_clean.tolist(), w_clean.tolist(), iso_opts
            )
            self.splits_ = self._indices_to_splits(idx_splits)
            self.table_ = self._build_table(
                self.splits_, X_clean, y_clean, w_clean, total_weight
            )
            self.monotonic_actual_ = self.monotonic

        self.is_fitted_ = True
        return self

    def _indices_to_splits(self, idx_splits: List[float]) -> List[float]:
        """
        Maps Isotonic splits (on indices 0, 1, 2...) back to original X values.

        Example:
        tree_splits_ = [10, 20, 30] (Bins: 0->(-inf,10], 1->(10,20], 2->(20,30], 3->(30,inf))

        If Isotonic splits at index 0.0:
           It means Bin 0 is separated from Bin 1.
           The boundary is tree_splits_[0] -> 10.

        If Isotonic splits at index 1.0:
           It means Bin 1 is separated from Bin 2.
           The boundary is tree_splits_[1] -> 20.
        """
        real_splits = []
        for idx_val in idx_splits:
            # PAVA returns values present in input X.
            # Since our input X are integers 0, 1, 2..., idx_val should be integer-like (e.g. 1.0).
            # The split corresponds to the Upper Bound of that bin index.
            idx = int(idx_val)

            # Safety check: indices must be within tree_splits range
            if 0 <= idx < len(self.tree_splits_):
                real_splits.append(self.tree_splits_[idx])

        return sorted(list(set(real_splits)))
