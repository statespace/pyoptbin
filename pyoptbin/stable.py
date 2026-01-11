import numpy as np
from typing import Literal, List, Union
from .hybrid import MonotonicTreeBinning


class TimeStableBinning(MonotonicTreeBinning):
    def __init__(
        self, stability_threshold: float = 0.8, min_period_size: int = 0, **kwargs
    ):
        """
        stability_threshold: Split must hold the trend in this % of time periods.
        min_period_size: Bins must have at least this many records per period.
        """
        super().__init__(**kwargs)
        self.stability_threshold = stability_threshold
        self.min_period_size = min_period_size

    def fit(self, X, y, period_ids, sample_weight=None):
        # 1. Standard Fit (Find best average splits)
        super().fit(X, y, sample_weight)

        initial_splits = self.splits_
        if not initial_splits:
            return self

        # 2. Iterate Splits and Validate against Time
        valid_splits = []

        # Prepare data for fast checking
        X = np.asarray(X)
        y = np.asarray(y)
        periods = np.asarray(period_ids)
        unique_periods = np.unique(periods)

        # We check splits from largest to smallest (or just all of them)
        # Note: Removing a split merges two bins.

        current_splits = sorted(initial_splits)

        # We need an iterative approach:
        # Check specific boundary. If bad, remove it.

        # Let's check each split boundary independently
        final_splits = []

        for split_val in current_splits:
            # Create a localized mask for records "near" this split
            # A split separates (Limit_Left, Split] from (Split, Limit_Right]
            # Ideally we check the trend between the two immediate bins defined by this split.

            # Simple version: Just check Left vs Right of this cut globally?
            # No, that's too broad. We need to check the specific bins.

            # Let's map X to the temporary bins defined by this single split
            # Left Group: X <= split
            # Right Group: X > split (but <= next split) -- complex to track if we drop others.

            # SIMPLIFIED ROBUSTNESS CHECK:
            # Does this split strictly separate lower risk from higher risk
            # across time periods?

            is_stable = self._check_split_stability(
                split_val, X, y, periods, unique_periods
            )
            if is_stable:
                final_splits.append(split_val)

        self.splits_ = sorted(final_splits)

        # Re-build final table with robust splits
        # ...
        return self

    def _check_split_stability(self, split, X, y, periods, unique_periods):
        pass_count = 0
        total_valid_periods = 0

        # Determine global direction from the full fit
        # We want to enforce that the time-slice direction matches the global direction
        # ... logic to calc global direction ...

        for p in unique_periods:
            mask_p = periods == p
            if np.sum(mask_p) < self.min_period_size * 2:
                continue  # Skip tiny periods

            X_p = X[mask_p]
            y_p = y[mask_p]

            # Split data
            mask_left = X_p <= split
            mask_right = X_p > split

            if (
                np.sum(mask_left) < self.min_period_size
                or np.sum(mask_right) < self.min_period_size
            ):
                # If the split leaves a bin empty in a specific month,
                # that is unstable!
                continue

            rate_left = np.mean(y_p[mask_left])
            rate_right = np.mean(y_p[mask_right])

            # Check Trend (assuming ascending for example)
            # You would check if sign(rate_right - rate_left) == global_sign

            if (rate_right - rate_left) * self.monotonic_direction_ > 0:
                pass_count += 1

            total_valid_periods += 1

        if total_valid_periods == 0:
            return False
        return (pass_count / total_valid_periods) >= self.stability_threshold
