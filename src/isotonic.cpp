#include "isotonic.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

// Internal helper struct
struct Bin {
  double value;          // Upper boundary
  double weight;         // Sum of weights (was count)
  double weighted_event; // Weighted sum of targets (was event_count)

  double rate() const { return (weight <= 0) ? 0.0 : weighted_event / weight; }

  void merge(const Bin &other) {
    // Merge 'other' (right neighbor) into 'this' (left neighbor)
    value = other.value;
    weight += other.weight;
    weighted_event += other.weighted_event;
  }
};

// Internal PAVA Implementation
std::vector<Bin> run_pava(const std::vector<double> &x,
                          const std::vector<int> &y,
                          const std::vector<double> &w, int monotonic) {
  if (x.empty())
    return {};

  size_t n = x.size();
  bool use_weights = !w.empty();

  std::vector<size_t> idx(n);
  std::iota(idx.begin(), idx.end(), 0);
  std::sort(idx.begin(), idx.end(),
            [&](size_t i, size_t j) { return x[i] < x[j]; });

  // Step 1: Pre-Aggregation (Group by Unique X)
  std::vector<Bin> unique_x_bins;

  // Initialize first bin
  double initial_w = use_weights ? w[idx[0]] : 1.0;
  Bin current_bin = {x[idx[0]], initial_w,
                     static_cast<double>(y[idx[0]]) * initial_w};

  for (size_t i = 1; i < n; ++i) {
    double val = x[idx[i]];
    double weight = use_weights ? w[idx[i]] : 1.0;
    double target = static_cast<double>(y[idx[i]]) * weight;

    if (val == current_bin.value) {
      current_bin.weight += weight;
      current_bin.weighted_event += target;
    } else {
      unique_x_bins.push_back(current_bin);
      current_bin = {val, weight, target};
    }
  }
  unique_x_bins.push_back(current_bin);

  // Step 2: PAVA Stack
  std::vector<Bin> stack;
  for (auto &bin : unique_x_bins) {
    while (!stack.empty()) {
      Bin &prev = stack.back();
      bool merge = false;

      // Strict Monotonicity
      if (monotonic == 1 && prev.rate() >= bin.rate())
        merge = true;
      if (monotonic == -1 && prev.rate() <= bin.rate())
        merge = true;

      if (merge) {
        // Merge PREV into CURRENT (bin) - effectively merging stack top into
        // current then popping stack. Actually the standard way is merge 'bin'
        // into 'prev' but since we iterate forward, we merge prev into bin and
        // keep 'bin' as the new tail? Wait. PAVA typically merges back. Let's
        // stick to the logic: we have (Prev, Current). If violation, merge
        // them. The new merged bin is at the back of the stack. Re-check
        // monotonicity against the one before that.

        // My previous implementation:
        // bin.count += prev.count... stack.pop_back().
        // This effectively merges Prev into Current. And Current is effectively
        // the new top. Yes, that works.
        bin.weight += prev.weight;
        bin.weighted_event += prev.weighted_event;
        // bin.value remains the current bin's value (which is correct for the
        // merged block)
        stack.pop_back();
      } else {
        break;
      }
    }
    stack.push_back(bin);
  }
  return stack;
}

// Internal Pruning Implementation
void apply_constraints(std::vector<Bin> &bins, const IsotonicOptions &opts) {
  bool changed = true;
  while (changed && bins.size() > 1) {
    changed = false;

    // --- Priority 1: Min Bin Size (Weight) ---
    // Note: With weights, min_bin_size refers to total weight.
    if (opts.min_bin_size > 0) {
      int target_idx = -1;
      for (size_t i = 0; i < bins.size(); ++i) {
        if (bins[i].weight < opts.min_bin_size) {
          target_idx = i;
          break;
        }
      }

      if (target_idx != -1) {
        // Merge with neighbor having closest rate to minimize information loss
        // Or simply neighbor? standard is usually closest rate or smallest bin.
        // The previous code checked rate diff.
        double diff_left = 1e9, diff_right = 1e9;
        if (target_idx > 0)
          diff_left =
              std::abs(bins[target_idx].rate() - bins[target_idx - 1].rate());
        if (target_idx < bins.size() - 1)
          diff_right =
              std::abs(bins[target_idx].rate() - bins[target_idx + 1].rate());

        if (diff_left < diff_right) {
          bins[target_idx - 1].merge(bins[target_idx]);
          bins.erase(bins.begin() + target_idx);
        } else {
          bins[target_idx].merge(bins[target_idx + 1]);
          bins.erase(bins.begin() + target_idx + 1);
        }
        changed = true;
        continue; // Restart loop to prioritize size constraints
      }
    }

    // --- Priority 2: Min Bin Difference ---
    if (opts.min_bin_difference > 0.0) {
      for (size_t i = 0; i < bins.size() - 1; ++i) {
        double diff = std::abs(bins[i].rate() - bins[i + 1].rate());
        if (diff < opts.min_bin_difference) {
          bins[i].merge(bins[i + 1]);
          bins.erase(bins.begin() + i + 1);
          changed = true;
          break;
        }
      }
      if (changed)
        continue;
    }

    // --- Priority 3: Max Bins (Soft Constraint) ---
    if (opts.max_bins > 0 && bins.size() > opts.max_bins) {
      double min_diff = 1e9;
      int best_idx = -1;
      for (size_t i = 0; i < bins.size() - 1; ++i) {
        double diff = std::abs(bins[i].rate() - bins[i + 1].rate());
        if (diff < min_diff) {
          min_diff = diff;
          best_idx = i;
        }
      }
      if (best_idx != -1) {
        bins[best_idx].merge(bins[best_idx + 1]);
        bins.erase(bins.begin() + best_idx + 1);
        changed = true;
      }
    }
  }
}

std::vector<double> isotonic_regression(const std::vector<double> &x,
                                        const std::vector<int> &y,
                                        const std::vector<double> &weights,
                                        const IsotonicOptions &options) {
  // 1. Run PAVA
  std::vector<Bin> bins = run_pava(x, y, weights, options.monotonic);

  // 2. Apply Constraints
  apply_constraints(bins, options);

  // 3. Extract Splits
  std::vector<double> splits;
  if (bins.size() > 1) {
    splits.reserve(bins.size() - 1);
    for (size_t i = 0; i < bins.size() - 1; ++i) {
      splits.push_back(bins[i].value);
    }
  }
  return splits;
}
