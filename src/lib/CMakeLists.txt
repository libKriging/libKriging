# SHARED or STATIC type if defined using BUILD_SHARED_LIBS variable
# ex: cmake -DBUILD_SHARED_LIBS:BOOL=OFF
# default value is defined in root CMakeLists.txt
add_library(Kriging
        demo/DemoClass.cpp include/libKriging/demo/DemoClass.hpp
        demo/DemoFunction.cpp include/libKriging/demo/DemoFunction.hpp
        demo/DemoArmadilloClass.cpp include/libKriging/demo/DemoArmadilloClass.hpp
        Trend.cpp include/libKriging/Trend.hpp
        Optim.cpp include/libKriging/Optim.hpp
        Parallel.cpp include/libKriging/Parallel.hpp
        Random.cpp include/libKriging/Random.hpp
        LinearAlgebra.cpp include/libKriging/LinearAlgebra.hpp
        LinearAlgebraCheck.cpp
        Covariance.cpp include/libKriging/Covariance.hpp
        KrigingImpl.cpp include/libKriging/KrigingImpl.hpp
        Kriging.cpp include/libKriging/Kriging.hpp
        NestedKriging.cpp include/libKriging/NestedKriging.hpp
        MultiOutputKriging.cpp include/libKriging/MultiOutputKriging.hpp
        WarpKriging.cpp include/libKriging/WarpKriging.hpp
        TaskPool.cpp TaskPool.hpp
        ThreadBudget.cpp ThreadBudget.hpp
        MLPKriging.cpp include/libKriging/MLPKriging.hpp
        KrigingLoader.cpp include/libKriging/KrigingLoader.hpp
        include/libKriging/KrigingException.hpp
        lkalloc.cpp include/libKriging/utils/lkalloc.hpp
        Bench.cpp include/libKriging/Bench.hpp
        include/libKriging/utils/LinearHashStorage.hpp
        include/libKriging/utils/data_from_arma_vec.hpp
        include/libKriging/utils/ExplicitCopySpecifier.hpp
        include/libKriging/utils/utils.hpp
        utils/base64.cpp utils/base64.h
        utils/jsonutils.cpp include/libKriging/utils/jsonutils.hpp
        include/libKriging/version.hpp ${VERSION_FILE})

if (CXX_CLANG_TIDY)
    set_target_properties(Kriging
            PROPERTIES
            CXX_CLANG_TIDY ${CXX_CLANG_TIDY})
endif ()

target_link_libraries(Kriging PUBLIC armadillo lbfgsb_cpp::lbfgsb_cpp) # maybe PRIVATE
# dlsym / dladdr of LinearAlgebra::check (backend identification)
target_link_libraries(Kriging PRIVATE ${CMAKE_DL_LIBS})

# Link OpenMP if found (OpenMP loops, fork handlers in Kriging.cpp)
if(OpenMP_CXX_FOUND)
    target_link_libraries(Kriging PUBLIC OpenMP::OpenMP_CXX)
endif()

# Fix "cannot allocate memory in static TLS block" error when loading as Python module
# This occurs because OpenMP/OpenBLAS use static TLS which has limited space when loaded via dlopen()
# Solution: Add -Wl,-z,nodlopen to prevent dlopen issues, or preload the library
# The Python bindings should use LD_PRELOAD or link libgomp before loading pylibkriging
if(NOT WIN32)
    # Use global-dynamic TLS model for our code
    target_compile_options(Kriging PRIVATE -ftls-model=global-dynamic)
    # Note: The STATIC_TLS flag may still appear due to OpenMP/OpenBLAS dependencies
    # Python bindings need to ensure libgomp.so is loaded before importing pylibkriging
endif()

# Link jemalloc if enabled
if(USE_JEMALLOC AND NOT WIN32)
    add_dependencies(Kriging jemalloc_external)
    target_include_directories(Kriging PRIVATE ${JEMALLOC_INCLUDE_DIR})
    target_link_libraries(Kriging PRIVATE ${JEMALLOC_LIBRARY} pthread dl)
    target_compile_definitions(Kriging PRIVATE LIBKRIGING_USE_JEMALLOC)
endif()

# TODO check if this method is useful
# * https://atomheartother.github.io/c++/2018/07/12/CPPDynLib.html
#   To build shared libraries in Windows, we set CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS to TRUE.
#   See https://cmake.org/cmake/help/v3.11/prop_tgt/WINDOWS_EXPORT_ALL_SYMBOLS.html
#   See https://blog.kitware.com/create-dlls-on-windows-without-declspec-using-new-cmake-export-all-feature/
#   set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

# https://cmake.org/cmake/help/v3.11/module/GenerateExportHeader.html
include(GenerateExportHeader)
GENERATE_EXPORT_HEADER(Kriging # generates the export header `lib`_EXPORTS.h automatically
        BASE_NAME LIBKRIGING
        EXPORT_FILE_NAME libKriging/libKriging_exports.h)

# Version on library name
set_target_properties(Kriging PROPERTIES VERSION ${KRIGING_VERSION})
# and a symlink with major number of version
set_target_properties(Kriging PROPERTIES SOVERSION ${KRIGING_VERSION_MAJOR})

# default visibility is hidden for Kriging lib
set_target_properties(Kriging PROPERTIES CXX_VISIBILITY_PRESET hidden)

# Declare public API of your library.
# This API will be installed for third-party application.
# It is a good practice to isolate it in your project tree (like placing it include/ directory).

# access to includes : https://cmake.org/cmake/help/latest/command/target_include_directories.html
## Pass top directory in included directories to avoid relative include path as ../lib/include/libKriging.h
## target_include_directories(Kriging PRIVATE .)
## target_include_directories (Kriging PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(Kriging
        PUBLIC
        # path of the headers after installation
        $<INSTALL_INTERFACE:include> # <prefix>/include/libKriging
        # path of the headers before installation
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        # path of the generated headers before installation
        $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}>
        PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}
)

# ABI of the Armadillo objects of the API (CMakeLists.txt: add_definitions):
# a program built against the installed library (find_package(libKriging))
# must see the same definitions, else arma::mat has another size (32 / 64-bit
# words) or another allocator and the calls crash. INTERFACE: exported with
# the target, for its users only (the library itself has them already).
target_compile_definitions(Kriging
        INTERFACE
        ARMA_32BIT_WORD
        ARMA_ALIEN_MEM_ALLOC_FUNCTION=lkalloc::malloc
        ARMA_ALIEN_MEM_FREE_FUNCTION=lkalloc::free
)

add_subdirectory(include)

# Create install rule for your library. Use variables CMAKE_INSTALL_*DIR defined in GNUInstallDir
include(GNUInstallDirs)
# https://cmake.org/cmake/help/latest/command/install.html
# https://pabloariasal.github.io/2018/02/19/its-time-to-do-cmake-right/
install(TARGETS Kriging
        EXPORT libKriging-export
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT devel
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT runtime
        PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT devel
)

# CMake package: allows `find_package(libKriging)` then `target_link_libraries(app PRIVATE libKriging::Kriging)`
include(CMakePackageConfigHelpers)
set(LIBKRIGING_CMAKE_INSTALL_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/libKriging)

install(EXPORT libKriging-export
        FILE libKrigingTargets.cmake
        NAMESPACE libKriging::
        DESTINATION ${LIBKRIGING_CMAKE_INSTALL_DIR}
)

# same namespaced name inside the build tree
add_library(libKriging::Kriging ALIAS Kriging)

configure_package_config_file(
        ${PROJECT_SOURCE_DIR}/cmake/libKrigingConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/libKrigingConfig.cmake
        INSTALL_DESTINATION ${LIBKRIGING_CMAKE_INSTALL_DIR}
)
write_basic_package_version_file(
        ${CMAKE_CURRENT_BINARY_DIR}/libKrigingConfigVersion.cmake
        VERSION ${KRIGING_VERSION}
        COMPATIBILITY SameMajorVersion
)
install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/libKrigingConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/libKrigingConfigVersion.cmake
        DESTINATION ${LIBKRIGING_CMAKE_INSTALL_DIR}
)
install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/libKriging/libKriging_exports.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/libKriging
)
