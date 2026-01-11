#pragma once
#include <vector>

struct IsotonicOptions {
  int max_bins = 0;
  int min_bin_size = 0;            // Renamed from min_leaf_size
  double min_bin_difference = 0.0; // Renamed from min_leaf_difference
  int monotonic = 1; // 1=Ascending, -1=Descending. No '0/Auto' here.
};

/**
 * Core Isotonic Regression Engine.
 * * Assumes inputs X and Y are valid (no NaNs).
 * * Supports optional weights (default to 1.0 if empty/omitted in caller
 * logic). Performs PAVA followed by constraint-based pruning.
 */
std::vector<double> isotonic_regression(const std::vector<double> &x,
                                        const std::vector<int> &y,
                                        const std::vector<double> &weights,
                                        const IsotonicOptions &options);
