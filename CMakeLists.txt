cmake_minimum_required(VERSION 3.20)

project(
    gnc_compensator_sil
    VERSION 0.1.0
    DESCRIPTION "Analytical Lead-Lag Synthesis, Frequency-Domain Analyzer & Hybrid SIL Simulator"
    LANGUAGES CXX
)

# ------------------------------------------------------------------------------
# Build Options & C++20 Standard
# ------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(GNC_BUILD_TESTS "Build GoogleTest unit test suite" ON)
option(GNC_WARNINGS_AS_ERRORS "Treat compiler warnings as errors" ON)
option(GNC_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer (GCC/Clang)" OFF)

# Export compile_commands.json for IDE/static analysis tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ------------------------------------------------------------------------------
# Dependencies via FetchContent (Eigen3 & GoogleTest)
# ------------------------------------------------------------------------------
include(FetchContent)

# Eigen3 (header-only linear algebra)
set(EIGEN_BUILD_DOC OFF CACHE BOOL "" FORCE)
set(EIGEN_BUILD_PKGCONFIG OFF CACHE BOOL "" FORCE)
set(BUILD_TESTING_SAVED ${BUILD_TESTING})
set(BUILD_TESTING OFF CACHE BOOL "" FORCE)

FetchContent_Declare(
    eigen
    GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
    GIT_TAG 3.4.0
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(eigen)

set(BUILD_TESTING ${BUILD_TESTING_SAVED} CACHE BOOL "" FORCE)

# ------------------------------------------------------------------------------
# Compiler Warning & Sanitizer Interface Target (applied only to project code)
# ------------------------------------------------------------------------------
add_library(gnc_project_options INTERFACE)

if(MSVC)
    target_compile_options(gnc_project_options INTERFACE /W4 /permissive- /utf-8)
    if(GNC_WARNINGS_AS_ERRORS)
        target_compile_options(gnc_project_options INTERFACE /WX)
    endif()
else()
    target_compile_options(
        gnc_project_options
        INTERFACE
            -Wall
            -Wextra
            -Wpedantic
            -Wconversion
            -Wsign-conversion
    )
    if(GNC_WARNINGS_AS_ERRORS)
        target_compile_options(gnc_project_options INTERFACE -Werror)
    endif()
    if(GNC_ENABLE_SANITIZERS)
        target_compile_options(
            gnc_project_options
            INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer
        )
        target_link_options(
            gnc_project_options
            INTERFACE -fsanitize=address,undefined
        )
    endif()
endif()

# ------------------------------------------------------------------------------
# Core Header-Only Library Target
# ------------------------------------------------------------------------------
add_library(gnc_core INTERFACE)
add_library(gnc::core ALIAS gnc_core)

target_include_directories(
    gnc_core
    INTERFACE
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
        $<INSTALL_INTERFACE:include>
)

# Treat Eigen3 include directories as SYSTEM to suppress third-party warnings under strict flags
get_target_property(EIGEN_INCLUDE_DIRS Eigen3::Eigen INTERFACE_INCLUDE_DIRECTORIES)
if(EIGEN_INCLUDE_DIRS)
    target_include_directories(gnc_core SYSTEM INTERFACE ${EIGEN_INCLUDE_DIRS})
endif()
target_link_libraries(gnc_core INTERFACE Eigen3::Eigen)

# ------------------------------------------------------------------------------
# CLI Benchmark Executable (sil_benchmark)
# ------------------------------------------------------------------------------
add_executable(sil_benchmark cpp/src/main_sil_demo.cpp)
target_link_libraries(
    sil_benchmark
    PRIVATE
        gnc::core
        gnc_project_options
)

# ------------------------------------------------------------------------------
# Unit Tests (GoogleTest + CTest)
# ------------------------------------------------------------------------------
if(GNC_BUILD_TESTS)
    enable_testing()

    set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
    set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(googletest)

    include(GoogleTest)

    add_executable(
        gnc_unit_tests
        cpp/tests/test_types.cpp
        cpp/tests/test_state_space.cpp
        cpp/tests/test_hankel.cpp
        cpp/tests/test_nyquist_delay.cpp
        cpp/tests/test_nichols.cpp
        cpp/tests/test_lead_lag.cpp
        cpp/tests/test_hybrid_sil.cpp
    )

    target_link_libraries(
        gnc_unit_tests
        PRIVATE
            gnc::core
            gnc_project_options
            GTest::gtest_main
    )

    gtest_discover_tests(
        gnc_unit_tests
        DISCOVERY_TIMEOUT 30
    )
endif()
