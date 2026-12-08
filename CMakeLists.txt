cmake_minimum_required(VERSION 3.16)
project(parallel_visual_product_search VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(ANN_ENABLE_OPENMP "Build the OpenMP backend (requires an OpenMP runtime)" OFF)

add_library(ann_core STATIC src/ivf_flat.cpp)
target_include_directories(ann_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
if(ANN_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(ann_core PUBLIC OpenMP::OpenMP_CXX)
endif()
if(MSVC)
    target_compile_options(ann_core PRIVATE /W4)
else()
    target_compile_options(ann_core PRIVATE -Wall -Wextra -Wpedantic)
endif()

add_executable(ann_cli src/main.cpp)
target_link_libraries(ann_cli PRIVATE ann_core)

enable_testing()
add_executable(ann_tests tests/test_ann.cpp)
target_link_libraries(ann_tests PRIVATE ann_core)
# Make assert() active even when the rest of the project is built in Release.
if(MSVC)
    target_compile_options(ann_tests PRIVATE /UNDEBUG)
else()
    target_compile_options(ann_tests PRIVATE -UNDEBUG)
endif()
add_test(NAME sequential_ivf_flat COMMAND ann_tests)
