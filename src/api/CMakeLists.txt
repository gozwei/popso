# Shared library `popso` with the C API (include/popso.h); its tests (C and Python).
# Included from the top-level CMakeLists.txt when POPSO_BUILD_SHARED is ON.

add_library(popso_shared SHARED ${CMAKE_CURRENT_SOURCE_DIR}/popso_c.cpp)
target_include_directories(popso_shared PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(popso_shared PRIVATE milp_lib)
target_compile_definitions(popso_shared PRIVATE POPSO_BUILDING_LIBRARY POPSO_VERSION="${PROJECT_VERSION}")
target_compile_options(popso_shared PRIVATE ${MILP_WARNINGS})
if(MSVC)
  # The C API translates C++ exceptions into error codes inside its extern "C" functions. MSVC's
  # default /EHsc assumes extern "C" functions never throw, which can turn such a throw into a
  # fast-fail abort (0xc0000409); /EHc- keeps /EHs only.
  target_compile_options(popso_shared PRIVATE /EHc-)
endif()
# libpopso.so / libpopso.dylib / popso.dll next to the popso executable; only the C API is exported.
set_target_properties(popso_shared PROPERTIES
  OUTPUT_NAME popso
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
  ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
if(POPSO_SANITIZE AND NOT MSVC)
  # milp_lib's sanitizer flags reach this library's own link only (milp_lib is linked PRIVATE).
  # On Linux a shared library does not carry the sanitizer runtimes, the executable loading it
  # must: its consumers link with the same flags.
  target_link_options(popso_shared INTERFACE -fsanitize=address,undefined)
endif()

if(SKBUILD)
  # Python wheel (pyproject.toml, scikit-build-core): the library inside the popso package, where _lib.py looks first.
  install(TARGETS popso_shared RUNTIME DESTINATION popso LIBRARY DESTINATION popso)
else()
  install(TARGETS popso_shared
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
  install(FILES ${CMAKE_SOURCE_DIR}/include/popso.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

if(POPSO_X86_V3_BUILD)
  # The library's x86-64-v3 copy (POPSO_X86_V3, the top-level CMakeLists.txt) as glibc-hwcaps/x86-64-v3/libpopso.so
  # beside it: glibc 2.33 and later load it in its place on a v3 processor when they look the library up by its name
  # (a program linked with it, dlopen of a bare name), and the Python package's _lib.py looks there first on one.
  add_library(popso_shared_x86_64_v3 SHARED ${CMAKE_CURRENT_SOURCE_DIR}/popso_c.cpp)
  target_include_directories(popso_shared_x86_64_v3 PUBLIC ${CMAKE_SOURCE_DIR}/include)
  target_link_libraries(popso_shared_x86_64_v3 PRIVATE milp_lib_x86_64_v3)
  target_compile_definitions(popso_shared_x86_64_v3 PRIVATE POPSO_BUILDING_LIBRARY POPSO_VERSION="${PROJECT_VERSION}")
  target_compile_options(popso_shared_x86_64_v3 PRIVATE ${MILP_WARNINGS})
  set_target_properties(popso_shared_x86_64_v3 PROPERTIES
    OUTPUT_NAME popso
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/glibc-hwcaps/x86-64-v3)
  add_dependencies(popso_shared popso_shared_x86_64_v3)
  if(SKBUILD)
    install(TARGETS popso_shared_x86_64_v3 LIBRARY DESTINATION popso/glibc-hwcaps/x86-64-v3)
  else()
    install(TARGETS popso_shared_x86_64_v3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/glibc-hwcaps/x86-64-v3)
  endif()
endif()

if(POPSO_BUILD_TESTS)
  # The C test is compiled as C99, which also checks that the header is plain C.
  enable_language(C)
  add_executable(popso_c_api_test ${CMAKE_SOURCE_DIR}/tests/c_api/test_c_api.c)
  set_target_properties(popso_c_api_test PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_link_libraries(popso_c_api_test PRIVATE popso_shared)
  target_compile_definitions(popso_c_api_test PRIVATE POPSO_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
                             POPSO_BINARY_DIR="${CMAKE_BINARY_DIR}")
  if(POPSO_SANITIZE AND NOT MSVC)
    target_compile_options(popso_c_api_test PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
    # Link with the C++ driver: the UBSan checks of the C++ library need the C++ part of its
    # runtime, which the C driver leaves out.
    set_target_properties(popso_c_api_test PROPERTIES LINKER_LANGUAGE CXX)
  endif()
  add_test(NAME c_api COMMAND popso_c_api_test)

  # The loaded LP (popso_lp) through the shared library. The solver's own headers are for the test's exact arithmetic
  # (header-only): nothing of the solver is linked in beside the library.
  add_executable(popso_tests_lp_object ${CMAKE_SOURCE_DIR}/tests/c_api/test_lp_object.cpp)
  set_target_properties(popso_tests_lp_object PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})
  target_include_directories(popso_tests_lp_object PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_link_libraries(popso_tests_lp_object PRIVATE popso_shared Threads::Threads)
  target_compile_options(popso_tests_lp_object PRIVATE ${MILP_WARNINGS})
  if(POPSO_SANITIZE AND NOT MSVC)
    target_compile_options(popso_tests_lp_object PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
  endif()
  add_test(NAME c_api_lp COMMAND popso_tests_lp_object)

  # Python bindings (ctypes; no build step), tested against this build's library.
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    add_test(NAME python
             COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/python/tests
             WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(python PROPERTIES
      ENVIRONMENT "POPSO_LIBRARY=$<TARGET_FILE:popso_shared>")
  endif()
endif()
