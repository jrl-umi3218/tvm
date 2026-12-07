cmake_minimum_required(VERSION 3.22)

set(PROJECT_NAME TVM)
set(PROJECT_DESCRIPTION "...")
set(PROJECT_URL "https://github.com/jrl-umi3218/tvm")
set(PROJECT_DEBUG_POSTFIX "_d")
set(PROJECT_VERSION 0.10.0)
set(PROJECT_USE_KEYWORD_LINK_LIBRARIES TRUE)
set(PROJECT_USE_CMAKE_EXPORT TRUE)

if(NOT DEFINED CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Disable -Werror on Unix for now.
set(CXX_DISABLE_WERROR True)
set(DOXYGEN_USE_MATHJAX "YES")
set(DOXYGEN_DISTRIBUTE_GROUP_DOC YES)

# Check if the submodule cmake have been initialized
set(JRL_CMAKE_MODULES "${CMAKE_CURRENT_LIST_DIR}/cmake")
if(EXISTS "${JRL_CMAKE_MODULES}/base.cmake")
  message(STATUS "JRL cmakemodules found in 'cmake/' git submodule")
else()
  find_package(jrl-cmakemodules QUIET CONFIG)
  if(jrl-cmakemodules_FOUND)
    get_property(
      JRL_CMAKE_MODULES
      TARGET jrl-cmakemodules::jrl-cmakemodules
      PROPERTY INTERFACE_INCLUDE_DIRECTORIES)
    message(STATUS "JRL cmakemodules found on system at ${JRL_CMAKE_MODULES}")
  else()
    message(STATUS "JRL cmakemodules not found. Let's fetch it.")
    include(FetchContent)
    FetchContent_Declare(
      "jrl-cmakemodules"
      GIT_REPOSITORY "https://github.com/jrl-umi3218/jrl-cmakemodules.git")
    FetchContent_MakeAvailable("jrl-cmakemodules")
    FetchContent_GetProperties("jrl-cmakemodules" SOURCE_DIR JRL_CMAKE_MODULES)
  endif()
endif()

include(${JRL_CMAKE_MODULES}/base.cmake)
include(${JRL_CMAKE_MODULES}/msvc-specific.cmake)

project(
  TVM
  LANGUAGES CXX
  HOMEPAGE_URL "https://github.com/jrl-umi3218/tvm"
  VERSION ${PROJECT_VERSION})

if(NOT WIN32)
  set(CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wno-sign-conversion -pedantic")
else()
  set(CMAKE_CXX_FLAGS
      "${CMAKE_CXX_FLAGS} -D_ENABLE_EXTENDED_ALIGNED_STORAGE -D_SILENCE_CXX17_NEGATORS_DEPRECATION_WARNING"
  )
endif()

option(TVM_TREAT_WARNINGS_AS_ERRORS "Treat warnings as errors" OFF)
option(BUILD_TESTING "Build and run unit tests" ON)

set(USING_SOLVER FALSE)
set(SOLVER_FLAGS "")
set(SOLVER_LIBS "")

# If we were given coverage options, we will only pass them to the core library.
set(GENERATE_COVERAGE
    FALSE
    CACHE BOOL "Generate coverage data")
if("${CMAKE_CXX_FLAGS}" MATCHES "--coverage")
  set(GENERATE_COVERAGE
      TRUE
      CACHE BOOL "Generate coverage data" FORCE)
  string(REPLACE "--coverage" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
  string(REPLACE "--coverage" "" CMAKE_EXE_LINKER_FLAGS
                 "${CMAKE_EXE_LINKER_FLAGS}")
  string(REPLACE "--coverage" "" CMAKE_MODULE_LINKER_FLAGS
                 "${CMAKE_MODULE_LINKER_FLAGS}")
endif()

# ##############################################################################
# * External dependencies - #
# ##############################################################################

install(
  FILES ${CMAKE_CURRENT_SOURCE_DIR}/3rd-party/include/tvm/mpark/variant.hpp
  DESTINATION include/tvm/mpark)

# Try to find system google benchmark library
find_package(benchmark CONFIG QUIET)
if(NOT benchmark_FOUND)
  include(FetchContent)

  # Disable Google Benchmark's own tests to avoid needing GoogleTest
  set(BENCHMARK_ENABLE_TESTING
      OFF
      CACHE BOOL "" FORCE)

  # Disable Google Benchmark's installation rules so it doesn't install .pc
  # files, headers, etc.
  set(BENCHMARK_ENABLE_INSTALL
      OFF
      CACHE BOOL "" FORCE)

  FetchContent_Declare(
    benchmark_proj
    QUIET
    GIT_REPOSITORY https://github.com/google/benchmark.git
    GIT_TAG v1.10.0)
  FetchContent_MakeAvailable(benchmark_proj)
  # Alias target for compatibility if needed
  if(NOT TARGET benchmark::benchmark AND TARGET benchmark)
    add_library(benchmark::benchmark ALIAS benchmark)
  endif()
endif()

# Allow users or packagers (like Nix) to supply the path manually
set(DOXYGEN_AWESOME_CSS_PATH
    ""
    CACHE PATH "Path to doxygen-awesome-css directory")

if(DOXYGEN_AWESOME_CSS_PATH STREQUAL "")
  message(
    STATUS "DOXYGEN_AWESOME_CSS_PATH not provided. Fetching via FetchContent..."
  )
  include(FetchContent)
  FetchContent_Declare(
    doxygen_awesome_css
    URL https://github.com/jothepro/doxygen-awesome-css/archive/refs/heads/main.zip
  )
  FetchContent_MakeAvailable(doxygen_awesome_css)

  # Point to the downloaded FetchContent directory
  set(AWESOME_CSS_DIR "${doxygen_awesome_css_SOURCE_DIR}")
else()
  message(
    STATUS
      "Using user-provided doxygen-awesome-css at: ${DOXYGEN_AWESOME_CSS_PATH}")
  set(AWESOME_CSS_DIR "${DOXYGEN_AWESOME_CSS_PATH}")
endif()

# ##############################################################################
# * Eigen - #
# ##############################################################################
add_project_dependency(Eigen3 REQUIRED)

# ##############################################################################
# * eigen-lssol - #
# ##############################################################################
option(TVM_WITH_LSSOL "Build with LSSOL support" OFF)
if(TVM_WITH_LSSOL)
  add_project_dependency(eigen-lssol REQUIRED)
  set(TVM_USE_LSSOL "#define TVM_USE_LSSOL")
  list(APPEND SOLVER_LIBS eigen-lssol::eigen-lssol)
  set(USING_SOLVER TRUE)
else()
  set(TVM_USE_LSSOL "")
endif()

# ##############################################################################
# * eigen-qld - #
# ##############################################################################
option(TVM_WITH_QLD "Build with QLD support" ON)
if(TVM_WITH_QLD)
  add_project_dependency(eigen-qld REQUIRED)
  set(TVM_USE_QLD "#define TVM_USE_QLD")
  list(APPEND SOLVER_LIBS eigen-qld::eigen-qld)
  set(USING_SOLVER TRUE)
else()
  set(TVM_USE_QLD "")
endif()

# ##############################################################################
# * eigen-quadprog - #
# ##############################################################################
option(TVM_WITH_QUADPROG "Build with Quadprog support" OFF)
if(TVM_WITH_QUADPROG)
  add_project_dependency(eigen-quadprog REQUIRED)
  set(TVM_USE_QUADPROG "#define TVM_USE_QUADPROG")
  list(APPEND SOLVER_LIBS eigen-quadprog::eigen-quadprog)
  set(USING_SOLVER TRUE)
else()
  set(TVM_USE_QUADPROG "")
endif()

# ##############################################################################
# * LexLS - #
# ##############################################################################
option(TVM_WITH_LEXLS "Build with LEXLS support" OFF)
if(TVM_WITH_LEXLS)
  add_project_dependency(lexls REQUIRED)
  set(TVM_USE_LEXLS "#define TVM_USE_LEXLS")
  list(APPEND SOLVER_LIBS lexls::lexls)
  set(USING_SOLVER TRUE)
else()
  set(TVM_USE_LEXLS "")
endif()

# ##############################################################################
# * Robotic components - #
# ##############################################################################
option(TVM_WITH_ROBOT "Build robots' related components" ON)
if(TVM_WITH_ROBOT)
  # ############################################################################
  # * RBDyn - #
  # ############################################################################
  add_project_dependency(RBDyn 1.2.1 REQUIRED)
  if(NOT TARGET RBDyn::Parsers)
    message(FATAL_ERROR "RBDyn must be built with parsers support")
  endif()

  # ############################################################################
  # * sch-core - #
  # ############################################################################
  add_project_dependency(sch-core REQUIRED)
endif()

# ##############################################################################

if(NOT USING_SOLVER)
  message(FATAL_ERROR "You need to select at least one solver")
endif()

if(MSVC)
  # For MSVC, set local environment variable to enable finding the built dll of
  # the main library when launching ctest with RUN_TESTS
  set(CMAKE_MSVCIDE_RUN_PATH
      "\$(SolutionDir)/src/\$(Configuration);${CMAKE_INSTALL_PREFIX}/bin")
  # increases that address capacity to avoid some link errors
  add_definitions(/bigobj)
endif(MSVC)

# Grouping projects in solution folders
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

add_subdirectory(src)
# if(BUILD_TESTING)
set(TEST_FLAGS "")
option(TVM_THOROUGH_TESTING "Enable the most expansive tests." OFF)
if(TVM_THOROUGH_TESTING)
  list(APPEND TEST_FLAGS "-DTVM_THOROUGH_TESTING")
endif()
add_subdirectory(tests)
add_subdirectory(examples)
# endif()
