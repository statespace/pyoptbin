#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include "isotonic.hpp"
#include "cart.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_pyoptbin, m) {
    m.doc() = "Optimized Binning Library Backend";

    // --- Isotonic ---
    py::class_<IsotonicOptions>(m, "IsotonicOptions")
        .def(py::init<>()) 
        .def_readwrite("max_bins", &IsotonicOptions::max_bins)
        .def_readwrite("min_bin_size", &IsotonicOptions::min_bin_size)
        .def_readwrite("min_bin_difference", &IsotonicOptions::min_bin_difference)
        .def_readwrite("monotonic", &IsotonicOptions::monotonic);

    // Updated signature with weights
    m.def("isotonic_regression", &isotonic_regression, 
          "Core Isotonic Regression Engine",
          py::arg("x"), py::arg("y"), py::arg("weights"), py::arg("options"));

    // --- CART ---
    py::class_<CartOptions>(m, "CartOptions")
        .def(py::init<>())
        .def_readwrite("max_bins", &CartOptions::max_bins)
        .def_readwrite("min_bin_size", &CartOptions::min_bin_size)
        .def_readwrite("min_impurity_decrease", &CartOptions::min_impurity_decrease);

    // Updated signature with weights
    m.def("cart_binning", &cart_binning, 
          "Decision Tree Binning Engine",
          py::arg("x"), py::arg("y"), py::arg("weights"), py::arg("options"));
}
