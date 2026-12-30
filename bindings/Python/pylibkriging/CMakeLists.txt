cmake_minimum_required(VERSION 3.13)
project(pylibkriging)

set(CMAKE_CXX_STANDARD 17)

set(LIBKRIGING_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
if (CMAKE_CXX_COMPILER_ID MATCHES "MSVC")
    # $<CONFIG> is preferred since CMake 3.0
    set(LIBKRIGING_PYTHON_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>")
else()
    set(LIBKRIGING_PYTHON_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
endif()
set(LIBKRIGING_PYTHON_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

include(${LIBKRIGING_SOURCE_DIR}/cmake/version.cmake)

set(CARMA_DEV_TARGET false)
# following CACHE is required (cf https://cmake.org/cmake/help/git-stage/policy/CMP0077.html)
# set(BUILD_TESTS on CACHE BOOL "Enable test in carma") 
add_subdirectory(${LIBKRIGING_SOURCE_DIR}/dependencies/carma carma)

set(pylibkriging_SRCS src/_pylibkriging/pylibkriging.cpp)
list(APPEND pylibkriging_SRCS
        src/_pylibkriging/Kriging_binding.cpp src/_pylibkriging/Kriging_binding.hpp
        src/_pylibkriging/NestedKriging_binding.cpp src/_pylibkriging/NestedKriging_binding.hpp
        src/_pylibkriging/MultiOutputKriging_binding.cpp src/_pylibkriging/MultiOutputKriging_binding.hpp
        src/_pylibkriging/WarpKriging_binding.cpp src/_pylibkriging/WarpKriging_binding.hpp
        src/_pylibkriging/MLPKriging_binding.cpp src/_pylibkriging/MLPKriging_binding.hpp
        src/_pylibkriging/RandomGenerator.cpp src/_pylibkriging/RandomGenerator.hpp
        src/_pylibkriging/py_to_cpp_cast.cpp src/_pylibkriging/py_to_cpp_cast.hpp
        )

# TODO Should be only compiled in Debug Mode
list(APPEND pylibkriging_SRCS
        src/_pylibkriging/ArrayBindingTest.cpp src/_pylibkriging/ArrayBindingTest.hpp
        src/_pylibkriging/DictTest.cpp src/_pylibkriging/DictTest.hpp
        )

pybind11_add_module(_pylibkriging ${pylibkriging_SRCS})
target_link_libraries(_pylibkriging PRIVATE Kriging carma)

# Fix "cannot allocate memory in static TLS block" error
# This occurs because OpenMP (libgomp) uses static TLS which has limited space when loaded via dlopen()
# Solution: Link libgomp/libomp explicitly with RTLD_NOW to load it before our library
if(NOT WIN32)
    find_package(OpenMP)
    if(OpenMP_CXX_FOUND)
        target_link_libraries(_pylibkriging PRIVATE OpenMP::OpenMP_CXX)
        # Set RTLD_NOW flag to ensure OpenMP is loaded before the module initializes
        # (ELF linkers only: the static TLS block is a glibc matter, and Apple's ld rejects "-z", which broke the
        # macOS build as soon as OpenMP was found, e.g. with libomp and -DOpenMP_ROOT)
        if(NOT APPLE)
            set_target_properties(_pylibkriging PROPERTIES LINK_FLAGS "-Wl,-z,now")
        endif()
    endif()
endif()

target_compile_definitions(_pylibkriging PUBLIC KRIGING_VERSION_INFO=\"${KRIGING_VERSION_PEP440}\") # PEP 440 form (2.0.0rc1), as the wheel; renamed to avoid collision with VERSION_INFO from carma
target_compile_definitions(_pylibkriging PUBLIC BUILD_TYPE=\"$<CONFIG>\") # do not use CMAKE_BUILD_TYPE specially for Windows

include(CTest)
if (LIBKRIGING_BUILD_TESTS)  # (not in the Python sdist)
    add_subdirectory(tests)
endif ()

install(TARGETS _pylibkriging
        DESTINATION ${CMAKE_INSTALL_PREFIX}/bindings/Python)
install(FILES src/pylibkriging/__init__.py src/pylibkriging/__main__.py
        DESTINATION ${CMAKE_INSTALL_PREFIX}/bindings/Python/pylibkriging)