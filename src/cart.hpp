#pragma once
#include <vector>

struct CartOptions {
    int max_bins = 10;
    int min_bin_size = 5;               // interpreted as Min Weight if weights provided
    double min_impurity_decrease = 0.0;
};

/**
 * Weighted CART for 1D Binning.
 */
std::vector<double> cart_binning(const std::vector<double>& x, 
                                 const std::vector<int>& y, 
                                 const std::vector<double>& w, // <--- New parameter
                                 const CartOptions& options);
