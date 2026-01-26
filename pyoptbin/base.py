import numpy as np
from typing import Any, Literal, List, Union

BinRow = dict[str, Any]
BinTable = list[BinRow]


class BaseBinning:
    """
    Abstract base class for all binning types.
    Handles storage of splits, summary tables, and IV calculation.
    """

    def __init__(self) -> None:
        self.splits_: list[float] = []
        self.is_fitted_: bool = False
        self.table_: BinTable = []
        self.has_missing_: bool = False
        self.missing_weight_: float = 0.0
        self.missing_weighted_events_: float = 0.0

    @property
    def iv(self) -> float:
        if not self.is_fitted_:
            return 0.0
        return sum(r["iv"] for r in self.table_)

    @property
    def bin_edges_(self) -> list[float]:
        return [-np.inf] + self.splits_ + [np.inf]

    def transform(
        self, X: Any, metric: Literal["indices", "woe", "bins"] = "indices"
    ) -> np.ndarray:
        """Subclasses must implement this based on their input type (float vs str)."""
        raise NotImplementedError("Subclasses must implement transform.")

    def _build_table(
        self,
        splits: list[float],
        X_clean: np.ndarray,
        y_clean: np.ndarray,
        w_clean: np.ndarray,
        total_weight: float,
    ) -> BinTable:
        """
        Shared logic to build the event rate table.
        Note: For CategoricalBinning, X_clean represents the 'rates', not raw strings.
        """
        table = []

        # Calculate totals including the Missing bin
        total_weighted_events = (
            np.sum(y_clean * w_clean) + self.missing_weighted_events_
        )
        total_weighted_non_events = total_weight - total_weighted_events
        epsilon = 1e-10

        # A. Numeric Bins (or Rate Bins for Categorical)
        if len(X_clean) > 0:
            if len(splits) > 0:
                indices = np.digitize(X_clean, splits, right=True)
                n_bins = len(splits) + 1
            else:
                indices = np.zeros(len(X_clean), dtype=int)
                n_bins = 1

            for i in range(n_bins):
                mask = indices == i
                bin_weight = np.sum(w_clean[mask])
                if bin_weight == 0:
                    continue

                bin_events = np.sum(y_clean[mask] * w_clean[mask])
                bin_non_events = bin_weight - bin_events

                # Boundaries
                lower = -np.inf if i == 0 else splits[i - 1]
                upper = np.inf if i == len(splits) else splits[i]

                # Default Labeling
                if i == 0:
                    lbl = f"(-inf, {upper:.2f}]"
                elif i == len(splits):
                    lbl = f"({lower:.2f}, inf)"
                else:
                    lbl = f"({lower:.2f}, {upper:.2f}]"

                row = self._calc_stats(
                    lbl,
                    bin_weight,
                    bin_events,
                    bin_non_events,
                    total_weight,
                    total_weighted_events,
                    total_weighted_non_events,
                    epsilon,
                )
                row["min_value"] = lower
                row["max_value"] = upper
                row["is_special"] = False
                table.append(row)

        # B. Missing Bin
        if self.has_missing_:
            bin_non_events = self.missing_weight_ - self.missing_weighted_events_
            row = self._calc_stats(
                "Missing",
                self.missing_weight_,
                self.missing_weighted_events_,
                bin_non_events,
                total_weight,
                total_weighted_events,
                total_weighted_non_events,
                epsilon,
            )
            row["min_value"] = np.nan
            row["max_value"] = np.nan
            row["is_special"] = True
            table.append(row)

        return table

    def _calc_stats(
        self,
        label: str,
        weight: float,
        events: float,
        non_events: float,
        total_weight: float,
        total_events: float,
        total_non_events: float,
        epsilon: float,
    ) -> BinRow:
        dist_event = events / total_events if total_events > 0 else 0.0
        dist_non_event = non_events / total_non_events if total_non_events > 0 else 0.0

        num = np.clip(dist_event, epsilon, 1.0)
        denom = np.clip(dist_non_event, epsilon, 1.0)
        woe = np.log(num / denom)
        iv = (dist_event - dist_non_event) * woe

        return {
            "bin": label,
            "weight": float(weight),
            "weight_dist": float(weight / total_weight),
            "weighted_events": float(events),
            "weighted_non_events": float(non_events),
            "event_rate": float(events / weight) if weight > 0 else 0.0,
            "woe": float(woe),
            "iv": float(iv),
        }


class ContinuousBinning(BaseBinning):
    """
    Intermediate class for binning continuous variables (floats).
    Implements standard data preparation and numerical transformation.
    """

    def _prepare_data(
        self,
        X: Union[List[float], np.ndarray],
        y: Union[List[int], np.ndarray],
        sample_weight: Union[List[float], np.ndarray, None] = None,
    ):
        """Standardizes input, handles weights, and isolates missing values."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.int32)

        if sample_weight is None:
            w = np.ones(len(y_arr), dtype=np.float64)
        else:
            w = np.asarray(sample_weight, dtype=np.float64)

        unique_y = np.unique(y_arr)
        if not np.all(np.isin(unique_y, [0, 1])):
            raise ValueError(f"Target 'y' must be binary (0 or 1). Found: {unique_y}")

        mask_missing = np.isnan(X_arr)
        self.missing_weight_ = float(np.sum(w[mask_missing]))

        if self.missing_weight_ > 0:
            self.has_missing_ = True
            self.missing_weighted_events_ = float(
                np.sum(y_arr[mask_missing] * w[mask_missing])
            )
        else:
            self.has_missing_ = False
            self.missing_weighted_events_ = 0.0

        return (
            X_arr[~mask_missing],
            y_arr[~mask_missing],
            w[~mask_missing],
            float(np.sum(w)),
        )

    def transform(
        self,
        X: Union[List[float], np.ndarray],
        metric: Literal["indices", "woe", "bins"] = "indices",
    ) -> np.ndarray:
        if not self.is_fitted_:
            raise RuntimeError("Instance is not fitted yet.")

        X_arr = np.asarray(X, dtype=np.float64)
        indices = np.empty(X_arr.shape, dtype=np.int32)
        mask_missing = np.isnan(X_arr)

        # 1. Assign Indices
        if np.any(~mask_missing):
            indices[~mask_missing] = np.digitize(
                X_arr[~mask_missing], self.splits_, right=True
            )

        numeric_bin_count = len(self.splits_) + 1
        missing_idx = numeric_bin_count if self.has_missing_ else -1
        indices[mask_missing] = missing_idx

        if metric == "indices":
            return indices

        # 2. Map to Values
        table_len = len(self.table_)

        if metric == "woe":
            lookup = np.zeros(table_len + 1, dtype=np.float64)
            for i, row in enumerate(self.table_):
                lookup[i] = row["woe"]
            lookup[-1] = 0.0  # Fallback

            safe_indices = np.where(indices == -1, table_len, indices)
            return lookup[safe_indices]

        elif metric == "bins":
            lookup = np.empty(table_len + 1, dtype=object)
            for i, row in enumerate(self.table_):
                lookup[i] = row["bin"]
            lookup[-1] = "Unknown"

            safe_indices = np.where(indices == -1, table_len, indices)
            return lookup[safe_indices]

        else:
            raise ValueError("metric must be 'indices', 'woe', or 'bins'")
