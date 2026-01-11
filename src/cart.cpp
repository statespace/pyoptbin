#include "cart.hpp"
#include <algorithm>
#include <numeric>
#include <queue>
#include <cmath>
#include <vector>

// --- INTERNAL DATA STRUCTURES ---

struct DataPoint {
    double x;
    int y;
    double w;
};

struct Node {
    // Inputs (Initialized to 0 to be safe)
    int start_idx = 0;
    int end_idx = 0;
    
    // Weighted Stats
    double weight = 0.0;          
    double weighted_events = 0.0; 
    
    // Split Info (Initialized to "Invalid" state)
    double best_gain = -1.0;
    int split_idx = -1;
    double split_val = 0.0;
    double left_weighted_events = 0.0;
    double left_weight = 0.0;
    
    // Priority Queue Operator
    bool operator<(const Node& other) const {
        return best_gain < other.best_gain;
    }
};

// --- HELPER FUNCTIONS ---

// Gini Impurity: 2 * p * (1 - p)
inline double calc_gini(double total_weight, double weighted_events) {
    if (total_weight <= 0.0) return 0.0;
    double p = weighted_events / total_weight;
    return 2.0 * p * (1.0 - p);
}

// Returns true if a valid split was found, updates 'node' with details
bool find_best_split(Node& node, const std::vector<DataPoint>& data, const CartOptions& opts) {
    node.best_gain = -1.0; // Reset gain before searching
    node.split_idx = -1;

    double n = node.weight;
    double total_events = node.weighted_events;
    
    // 1. Pre-check: Is node strictly too small to split?
    if (n < 2.0 * opts.min_bin_size) return false;

    double current_impurity = calc_gini(n, total_events);
    
    // Running sums for Left child
    double left_weight = 0.0;
    double left_events = 0.0;
    
    double best_gain = 0.0;
    int best_idx = -1;
    double best_val = 0.0;
    double best_left_events = 0.0;
    double best_left_weight = 0.0;

    // 2. Linear Scan
    for (int i = node.start_idx; i < node.end_idx - 1; ++i) {
        double w = data[i].w;
        double y_w = data[i].y * w;

        left_weight += w;
        left_events += y_w;

        // Constraint A: Left child too small?
        if (left_weight < opts.min_bin_size) continue;
        
        // Constraint B: Right child too small?
        double right_weight = n - left_weight;
        if (right_weight < opts.min_bin_size) break; // Optimization

        // Constraint C: Distinct X values?
        if (data[i].x == data[i+1].x) continue;

        // Calculate Weighted Gain
        double w_left_ratio = left_weight / n;
        double w_right_ratio = 1.0 - w_left_ratio;
        
        double right_events = total_events - left_events;
        
        double impurity_left = calc_gini(left_weight, left_events);
        double impurity_right = calc_gini(right_weight, right_events);
        
        double gain = current_impurity - (w_left_ratio * impurity_left + w_right_ratio * impurity_right);
        
        if (gain > best_gain) {
            best_gain = gain;
            best_idx = i;
            best_val = data[i].x; 
            best_left_events = left_events;
            best_left_weight = left_weight;
        }
    }

    // 3. Output
    if (best_gain > opts.min_impurity_decrease) {
        node.best_gain = best_gain;
        node.split_idx = best_idx + 1; 
        node.split_val = best_val;
        node.left_weighted_events = best_left_events;
        node.left_weight = best_left_weight;
        return true;
    }
    
    return false;
}

// --- MAIN ALGORITHM ---

std::vector<double> cart_binning(const std::vector<double>& x, 
                                 const std::vector<int>& y, 
                                 const std::vector<double>& w,
                                 const CartOptions& options) {
    if (x.empty() || x.size() != y.size()) return {};
    
    // Validate weights
    bool use_weights = !w.empty();
    if (use_weights && w.size() != x.size()) return {}; 

    // 1. Prepare Data
    size_t n = x.size();
    std::vector<DataPoint> data(n);
    double total_weight = 0.0;
    double total_events = 0.0;
    
    for (size_t i = 0; i < n; ++i) {
        double weight = use_weights ? w[i] : 1.0;
        data[i] = {x[i], y[i], weight};
        total_weight += weight;
        total_events += (y[i] * weight);
    }
    
    std::sort(data.begin(), data.end(), [](const DataPoint& a, const DataPoint& b) {
        return a.x < b.x;
    });

    // 2. Queue
    std::priority_queue<Node> queue;
    
    // 3. Root (Populated with full dataset stats)
    Node root;
    root.start_idx = 0;
    root.end_idx = n;
    root.weight = total_weight;
    root.weighted_events = total_events;
    
    // Initial split search
    if (find_best_split(root, data, options)) {
        queue.push(root);
    }

    // 4. Grow Tree (Best-First)
    std::vector<double> splits;
    int current_bins = 1;

    while (!queue.empty() && current_bins < options.max_bins) {
        Node parent = queue.top();
        queue.pop();
        
        splits.push_back(parent.split_val);
        current_bins++;
        
        // Create Children (Left)
        Node left;
        left.start_idx = parent.start_idx;
        left.end_idx = parent.split_idx;
        left.weight = parent.left_weight;
        left.weighted_events = parent.left_weighted_events;
        
        // Create Children (Right)
        Node right;
        right.start_idx = parent.split_idx;
        right.end_idx = parent.end_idx;
        right.weight = parent.weight - parent.left_weight;
        right.weighted_events = parent.weighted_events - parent.left_weighted_events;
        
        // Add to queue if splitable
        if (find_best_split(left, data, options)) queue.push(left);
        if (find_best_split(right, data, options)) queue.push(right);
    }

    std::sort(splits.begin(), splits.end());
    splits.erase(std::unique(splits.begin(), splits.end()), splits.end());

    return splits;
}
