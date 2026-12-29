cmake_minimum_required(VERSION 3.13 FATAL_ERROR)

## Forbids in-source builds (placed before PROJECT keyword)
set(CMAKE_DISABLE_IN_SOURCE_BUILD ON)

if (NOT OCTAVE_BINDING_MODE)
    message(FATAL_ERROR "OCTAVE_BINDING_MODE should be defined")
endif ()

if (NOT KRIGING_VERSION)
    message(FATAL_ERROR "KRIGING_VERSION should be defined by parent project")
endif ()

project(libKriging-${OCTAVE_BINDING_MODE}
        VERSION ${KRIGING_VERSION}
        DESCRIPTION "LibKriging's ${OCTAVE_BINDING_MODE} binding")

set(LIBKRIGING_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../..")
set(LIBKRIGING_OCTAVE_BINARY_DIR "${CMAKE_CURRENT_BINARY_DIR}")
set(LIBKRIGING_OCTAVE_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")

include(OctaveMode.cmake)

add_subdirectory(tools)

add_mex_function(NAME mLibKriging
        SOURCES mLibKriging.cpp
        common_binding.cpp common_binding.hpp
        Kriging_binding.cpp Kriging_binding.hpp
        MultiOutputKriging_binding.cpp MultiOutputKriging_binding.hpp
        NestedKriging_binding.cpp NestedKriging_binding.hpp
        WarpKriging_binding.cpp WarpKriging_binding.hpp
        MLPKriging_binding.cpp MLPKriging_binding.hpp
        Optim_binding.cpp Optim_binding.hpp
        Params_binding.cpp Params_binding.hpp
        Params.cpp Params.hpp
        LINK_LIBRARIES Kriging OctaveShared)

install(TARGETS mLibKriging
        DESTINATION ${CMAKE_INSTALL_PREFIX}/bindings/${OCTAVE_BINDING_MODE}
        )

install(FILES
        ${CMAKE_CURRENT_SOURCE_DIR}/Kriging.m
        ${CMAKE_CURRENT_SOURCE_DIR}/WarpKriging.m
        ${CMAKE_CURRENT_SOURCE_DIR}/MLPKriging.m
        ${CMAKE_CURRENT_SOURCE_DIR}/MultiOutputKriging.m
        ${CMAKE_CURRENT_SOURCE_DIR}/NestedKriging.m
        ${CMAKE_CURRENT_SOURCE_DIR}/Optim.m
        ${CMAKE_CURRENT_SOURCE_DIR}/Parallel.m
        ${CMAKE_CURRENT_SOURCE_DIR}/LinearAlgebra.m
        ${CMAKE_CURRENT_SOURCE_DIR}/linearalgebra_check.m
        ${CMAKE_CURRENT_SOURCE_DIR}/Params.m
        ${CMAKE_CURRENT_SOURCE_DIR}/class_saved.m
        ${CMAKE_CURRENT_SOURCE_DIR}/load_kriging.m
        DESTINATION ${CMAKE_INSTALL_PREFIX}/bindings/${OCTAVE_BINDING_MODE}
        )

include(CTest)
add_subdirectory(tests)
