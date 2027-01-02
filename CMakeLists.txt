cmake_minimum_required(VERSION 3.20)
project(popso LANGUAGES CXX VERSION 0.30.0)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(POPSO_NATIVE "Optimize for the host CPU (-march=native)" OFF)
option(POPSO_SANITIZE "Build with address/undefined sanitizers" OFF)
option(POPSO_BUILD_TESTS "Build unit tests" ON)
option(POPSO_BUILD_SHARED "Build the shared library popso with the C API" ON)
option(POPSO_WERROR "Treat compiler warnings as errors (CI)" OFF)
option(POPSO_X86_V3 "gcc 12+ on x86-64 Linux: the program also as x86-64-v3 code, run in its place on a v3 CPU" OFF)

find_package(Threads REQUIRED)

if(MSVC)
  # Same warning set as gcc/clang: implicit narrowing conversions (C4244, C4267; -Wconversion is
  # not enabled either) and unused parameters (C4100) are not reported.
  set(MILP_WARNINGS /W4 /permissive- /wd4100 /wd4244 /wd4267)
  if(POPSO_WERROR)
    list(APPEND MILP_WARNINGS /WX)
  endif()
else()
  set(MILP_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wno-unused-parameter)
  if(POPSO_WERROR)
    list(APPEND MILP_WARNINGS -Werror)
  endif()
endif()
if(WIN32)
  # For every target here and in src/api, whatever it links: a test that does not link milp_lib (popso_tests_lp_object)
  # gets nothing from its definitions below, and with /WX cl refuses std::getenv in the tests' own headers (C4996).
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS)
endif()

file(GLOB_RECURSE MILP_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/src/milp/*.cpp)
add_library(milp_lib STATIC ${MILP_SOURCES})
target_include_directories(milp_lib PUBLIC ${CMAKE_SOURCE_DIR}/src)
target_compile_options(milp_lib PRIVATE ${MILP_WARNINGS})
target_link_libraries(milp_lib PUBLIC Threads::Threads)
# PIC so that the shared library (src/api) can link it; hidden so that only the C API is exported.
set_target_properties(milp_lib PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                      VISIBILITY_INLINES_HIDDEN ON)
if(WIN32)
  target_link_libraries(milp_lib PUBLIC psapi)
  # std::getenv / std::fopen are fine here; keep windows.h from defining min/max macros.
  target_compile_definitions(milp_lib PUBLIC _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
endif()
if(MSVC)
  # Sources are plain ASCII but say so; /bigobj for the large search translation unit.
  target_compile_options(milp_lib PUBLIC /utf-8 /bigobj)
endif()

if(POPSO_NATIVE AND NOT MSVC)
  target_compile_options(milp_lib PUBLIC -march=native)
endif()
# No fused multiply-adds from gcc. In C++ gcc contracts a * b + c across statements by default
# (-ffp-contract=fast; -std=c++20 turns that off for C only), and the code that computes the same bits in two
# ways (the LU's sink-row solve and the column loop, the packed Cholesky products, col_dots' lanes) got them in
# one way and not in the other: with an FMA target (-march=x86-64-v3, native) the results differed in the last
# bits (T-0078). The default x86-64 target has no FMA: its object code is the same. (clang contracts only
# within one expression, the same in both ways; MSVC does not contract.)
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(milp_lib PUBLIC -ffp-contract=off)
endif()
if(POPSO_SANITIZE AND NOT MSVC)
  target_compile_options(milp_lib PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(milp_lib PUBLIC -fsanitize=address,undefined)
endif()

# POPSO_X86_V3 (T-0387): the program a second time as x86-64-v3 code (AVX2, BMI1/2, LZCNT, MOVBE), which popso runs
# in its place on a processor that has it (apps/popso_main.cpp; MILP_X86_V3=0 keeps the baseline program), and the
# shared library's copy in glibc-hwcaps/x86-64-v3/ (src/api). The two compute the same bits: -ffp-contract=off
# leaves the FMA unused, and without -ffast-math the vectorizer does not reorder sums. The v3 copy took 0.968 of the
# baseline's time on the server with every count identical (T-0236, T-0387); marking only the hot kernels with
# target_clones got 0.983 at 1 thread and 0.986 at 4 (T-0387). milp_lib_x86_64_v3 has milp_lib's settings as they
# are when the build is generated, and the target.
set(POPSO_X86_V3_BUILD OFF)
if(POPSO_X86_V3)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12 AND
     CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$" AND
     NOT POPSO_NATIVE AND NOT POPSO_SANITIZE AND NOT CMAKE_CXX_FLAGS MATCHES "-march=")
    set(POPSO_X86_V3_BUILD ON)
  else()
    message(WARNING "POPSO_X86_V3 needs gcc 12 or later on x86-64 Linux, building for the baseline target (no -march, "
                    "POPSO_NATIVE or POPSO_SANITIZE); ignored")
  endif()
endif()
if(POPSO_X86_V3_BUILD)
  add_library(milp_lib_x86_64_v3 STATIC ${MILP_SOURCES})
  foreach(prop COMPILE_OPTIONS COMPILE_DEFINITIONS INCLUDE_DIRECTORIES INTERFACE_COMPILE_OPTIONS
               INTERFACE_COMPILE_DEFINITIONS INTERFACE_INCLUDE_DIRECTORIES)
    set_property(TARGET milp_lib_x86_64_v3 PROPERTY ${prop} "$<TARGET_PROPERTY:milp_lib,${prop}>")
  endforeach()
  target_compile_options(milp_lib_x86_64_v3 PUBLIC -march=x86-64-v3)
  target_link_libraries(milp_lib_x86_64_v3 PUBLIC Threads::Threads)
  set_target_properties(milp_lib_x86_64_v3 PROPERTIES POSITION_INDEPENDENT_CODE ON CXX_VISIBILITY_PRESET hidden
                        VISIBILITY_INLINES_HIDDEN ON)
endif()

add_executable(popso apps/popso_main.cpp apps/crash_trace.cpp)
target_link_libraries(popso PRIVATE milp_lib ${CMAKE_DL_LIBS})
target_compile_definitions(popso PRIVATE POPSO_VERSION="${PROJECT_VERSION}")
target_compile_options(popso PRIVATE ${MILP_WARNINGS})
set(POPSO_PROGRAMS popso)
if(POPSO_X86_V3_BUILD)
  # popso-x86-64-v3 beside popso; building popso builds it too.
  add_executable(popso_x86_64_v3 apps/popso_main.cpp apps/crash_trace.cpp)
  target_link_libraries(popso_x86_64_v3 PRIVATE milp_lib_x86_64_v3 ${CMAKE_DL_LIBS})
  target_compile_definitions(popso_x86_64_v3 PRIVATE POPSO_VERSION="${PROJECT_VERSION}" POPSO_X86_V3_COPY)
  target_compile_options(popso_x86_64_v3 PRIVATE ${MILP_WARNINGS})
  set_target_properties(popso_x86_64_v3 PROPERTIES OUTPUT_NAME popso-x86-64-v3)
  target_compile_definitions(popso PRIVATE POPSO_X86_V3_LAUNCH)
  add_dependencies(popso popso_x86_64_v3)
  list(APPEND POPSO_PROGRAMS popso_x86_64_v3)
endif()

if(POPSO_BUILD_TESTS)
  enable_testing()
  file(GLOB MILP_TEST_SOURCES CONFIGURE_DEPENDS ${CMAKE_SOURCE_DIR}/tests/*.cpp)
  add_executable(popso_tests ${MILP_TEST_SOURCES})
  target_link_libraries(popso_tests PRIVATE milp_lib)
  target_compile_definitions(popso_tests PRIVATE MILP_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
  # test_offer.cpp compiles the C API's source into the tests, with src/api's option for it.
  set_source_files_properties(${CMAKE_SOURCE_DIR}/tests/test_offer.cpp PROPERTIES
                              INCLUDE_DIRECTORIES ${CMAKE_SOURCE_DIR}/include
                              COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:MSVC>:/EHc->")
  add_test(NAME unit COMMAND popso_tests)
  if(POPSO_X86_V3_BUILD)
    # The unit tests a second time as x86-64-v3 code, with the program's copy of the solver (T-0557): the release
    # check runs them on both paths (tools/ci_linux.sh --wheel). It needs a processor that has x86-64-v3.
    add_executable(popso_tests_x86_64_v3 ${MILP_TEST_SOURCES})
    target_link_libraries(popso_tests_x86_64_v3 PRIVATE milp_lib_x86_64_v3)
    target_compile_definitions(popso_tests_x86_64_v3 PRIVATE MILP_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    add_test(NAME unit_x86_64_v3 COMMAND popso_tests_x86_64_v3)
  endif()
  # The CLI's user-model tooling (--write-anon, --profile), driven from Python.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME cli_tooling
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_cli_tooling.py $<TARGET_FILE:popso>
                     ${CMAKE_SOURCE_DIR})
    # Regressions under switches that are read once per process.
    add_test(NAME cli_regressions
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_regressions.py $<TARGET_FILE:popso>
                     ${CMAKE_SOURCE_DIR})
    # popso's crash report (MILP_CRASH_TRACE=1 with a forced crash, MILP_DEBUG_CRASH; T-0630); POSIX only. Not in a
    # sanitizer build: the test writes through null on purpose, and UBSan and ASan catch that before the signal.
    if(NOT WIN32 AND NOT POPSO_SANITIZE)
      add_test(NAME cli_crash_trace
               COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_crash_trace.py $<TARGET_FILE:popso>
                       ${CMAKE_SOURCE_DIR})
    endif()
    # benchmarks/reference.py's options (--rel-gap / --abs-gap, --merge); no solver is run.
    add_test(NAME reference_options
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_reference_options.py
                     ${CMAKE_SOURCE_DIR})
    # benchmarks/tools/release_compare.py's tables, judging and queue units; no solver is run.
    add_test(NAME release_compare
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_release_compare.py
                     ${CMAKE_SOURCE_DIR})
    # The judge of the random testers benchmarks/tools/nc_fuzz.py and qc_fuzz.py, and their model families (T-0882,
    # T-1334); the parts that need SCIP run only where pyscipopt imports.
    add_test(NAME nc_fuzz_judge
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_nc_fuzz_judge.py $<TARGET_FILE:popso>
                     ${CMAKE_SOURCE_DIR})
    # The benchmark tools' verdicts (right, in band, WRONG: benchmarks/lib/verdict.py); no solver is run.
    add_test(NAME verdicts
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_verdicts.py ${CMAKE_SOURCE_DIR})
    # The reader of the infeasible set's logs (benchmarks/tools/infeasible32.py, two stored logs); no solver is run.
    add_test(NAME infeasible32
             COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/tests/cli/test_infeasible32.py ${CMAKE_SOURCE_DIR})
  endif()
endif()

# cmake --install: the popso executable (bin), and with POPSO_BUILD_SHARED the shared library and include/popso.h
# (src/api). The executable links the solver statically and needs nothing else at run time.
include(GNUInstallDirs)
if(SKBUILD)
  # Python wheel: the executable as a command on the user's PATH (pip install popso gives `popso`).
  install(TARGETS ${POPSO_PROGRAMS} RUNTIME DESTINATION ${SKBUILD_SCRIPTS_DIR})
else()
  install(TARGETS ${POPSO_PROGRAMS} RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
endif()

if(POPSO_BUILD_SHARED)
  add_subdirectory(src/api)
endif()
