cmake_minimum_required(VERSION 3.15)
project(pyoptbin)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(PYBIND11_FINDPYTHON ON)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_pyoptbin 
    src/bindings.cpp 
    src/isotonic.cpp
    src/cart.cpp
)

install(TARGETS _pyoptbin DESTINATION pyoptbin)

