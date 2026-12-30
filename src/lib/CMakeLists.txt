# CUDA-accelerated matvec / CG of the iterative method (method "iterative(rank)")
# (ENABLE_CUDA_ITERATIVE=ON/OFF/AUTO, resolved into LIBKRIGING_CUDA_ITERATIVE
# by the root CMakeLists.txt) -- must be
# enabled/found before the Kriging target below so its .cu source can be
# listed directly in add_library().
set(LIBKRIGING_CUDA_SOURCES "")
if (LIBKRIGING_CUDA_ITERATIVE)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES native)
    endif ()
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # CudaLinearAlgebraKernel.cu (nvcc) holds ONLY the __global__ kernel plus a
    # plain-C, pointer-only launcher; CudaLinearAlgebra.cpp (host compiler,
    # same as the rest of libKriging) holds the arma::mat/arma::vec-facing
    # LinearAlgebraCuda:: API and calls that launcher. Keeping arma types out
    # of the nvcc-compiled TU is deliberate, not stylistic -- nvcc and this
    # project's host compiler were observed to disagree on arma::Col<double>'s
    # memory layout (memptr() came back null on the nvcc side despite n_elem
    # reading correctly), so no Armadillo object may cross that boundary.
    set(LIBKRIGING_CUDA_SOURCES
            cuda/CudaLinearAlgebraKernel.cu cuda/CudaLinearAlgebraKernel.cuh
            cuda/CudaLinearAlgebra.cpp cuda/CudaLinearAlgebra.cuh)
endif ()

# Same feature, AMD/ROCm backend (ENABLE_HIP_ITERATIVE) -- UNVERIFIED, see
# src/lib/hip/HipLinearAlgebra.hpp. Mirrors the CUDA wiring above exactly,
# including the "kernel file stays pointer-only" rule and its reason.
set(LIBKRIGING_HIP_SOURCES "")
if (LIBKRIGING_HIP_ITERATIVE)
    if (${CMAKE_VERSION} VERSION_LESS "3.21")
        message(FATAL_ERROR "ENABLE_HIP_ITERATIVE requires CMake >= 3.21 for native HIP language support "
                "(found ${CMAKE_VERSION}).")
    endif ()
    if (NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES native)
    endif ()
    enable_language(HIP)
    find_package(hip REQUIRED)
    # NOTE: the dense-R fast path (HipLinearAlgebra.cpp's DenseCovCache)
    # deliberately does NOT use hipBLAS/rocBLAS for its matvec, unlike
    # CUDA's cuBLAS-based equivalent -- tried first (2026-09-18,
    # find_package(hipblas) + roc::hipblas), but rocBLAS's Tensile GEMM
    # kernel database ships prebuilt only for gfx1030/1100/1101/1102/1151/
    # 906 on this ROCm 6.2 Windows install, NOT gfx1032 (confirmed: no
    # TensileLibrary.dat, no gfx1032 lazy-load variant either, and
    # HSA_OVERRIDE_GFX_VERSION=10.3.0 does not help -- rocBLAS's own
    # Tensile host init fails outright: "Cannot read TensileLibrary.dat ...
    # for GPU arch: gfx1032"). Since gfx1032 (this project's only verified
    # HIP target, RX 6600) is itself unofficial/unsupported hardware, tying
    # the dense fast path to vendor BLAS would silently break it on exactly
    # the GPU class this backend exists for. Uses a hand-written dense
    # matvec kernel instead (lk_hip_dense_matvec_launch) -- see
    # HipLinearAlgebra.cpp's DenseCovCache doc comment.
    set(LIBKRIGING_HIP_SOURCES
            hip/HipLinearAlgebraKernel.hip.cpp hip/HipLinearAlgebraKernel.hpp
            hip/HipLinearAlgebra.cpp hip/HipLinearAlgebra.hpp)
endif ()

# Intel oneAPI / SYCL backend (ENABLE_SYCL_ITERATIVE) -- UNVERIFIED, see
# src/lib/sycl/SyclLinearAlgebra.hpp. Single-source: only the *Kernel.cpp
# gets -fsycl; SyclLinearAlgebra.cpp is host-only (armadillo, no SYCL
# header) and compiled like the rest of the library, same rule as CUDA/HIP.
set(LIBKRIGING_SYCL_SOURCES "")
if (LIBKRIGING_SYCL_ITERATIVE)
    set(LIBKRIGING_SYCL_SOURCES
            sycl/SyclLinearAlgebraKernel.cpp sycl/SyclLinearAlgebraKernel.hpp
            sycl/SyclLinearAlgebra.cpp sycl/SyclLinearAlgebra.hpp)
endif ()

# Apple Metal backend (ENABLE_METAL_ITERATIVE) -- UNVERIFIED, see
# src/lib/metal/MetalLinearAlgebra.hpp. MetalLinearAlgebra.cpp is host-only;
# MetalLinearAlgebraKernel.cpp uses metal-cpp (METAL_CPP_DIR) and embeds the
# .metal shader source as a string it compiles at runtime.
set(LIBKRIGING_METAL_SOURCES "")
if (LIBKRIGING_METAL_ITERATIVE)
    set(LIBKRIGING_METAL_SOURCES
            metal/MetalLinearAlgebraKernel.cpp metal/MetalLinearAlgebraKernel.hpp
            metal/MetalLinearAlgebra.cpp metal/MetalLinearAlgebra.hpp
            metal/lk_metal_kernels.metal)
endif ()

# SHARED or STATIC type if defined using BUILD_SHARED_LIBS variable
# ex: cmake -DBUILD_SHARED_LIBS:BOOL=OFF
# default value is defined in root CMakeLists.txt
add_library(Kriging
        ${LIBKRIGING_CUDA_SOURCES}
        ${LIBKRIGING_HIP_SOURCES}
        ${LIBKRIGING_SYCL_SOURCES}
        ${LIBKRIGING_METAL_SOURCES}
        demo/DemoClass.cpp include/libKriging/demo/DemoClass.hpp
        demo/DemoFunction.cpp include/libKriging/demo/DemoFunction.hpp
        demo/DemoArmadilloClass.cpp include/libKriging/demo/DemoArmadilloClass.hpp
        Trend.cpp include/libKriging/Trend.hpp
        Optim.cpp include/libKriging/Optim.hpp
        Parallel.cpp include/libKriging/Parallel.hpp
        Gpu.cpp include/libKriging/Gpu.hpp
        IterativeMatvec.hpp
        Random.cpp include/libKriging/Random.hpp
        LinearAlgebra.cpp include/libKriging/LinearAlgebra.hpp
        LinearAlgebraCheck.cpp
        Covariance.cpp include/libKriging/Covariance.hpp
        KrigingImpl.cpp include/libKriging/KrigingImpl.hpp
        Kriging.cpp include/libKriging/Kriging.hpp
        NestedKriging.cpp include/libKriging/NestedKriging.hpp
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

if (LIBKRIGING_CUDA_ITERATIVE)
    # The batched CG scalar/vector kernels (CudaLinearAlgebraKernel.cu) stay
    # hand-written -- they replace what used to be per-column
    # cublasDdot/Daxpy/Dscal/Dnrm2 calls, which paid ncols separate launches.
    # cuBLAS IS used (dense-R matvec, preconditioner GEMM/TRSM, mixed
    # precision GEMM) but is NOT linked: CudaLinearAlgebra.cpp loads it at
    # runtime, and the CUDA runtime is linked statically, so the library has
    # no load-time dependency on the CUDA toolkit and falls back to the CPU
    # path on machines without a GPU. Only the cuBLAS headers are needed.
    # PRIVATE: a shared libKriging already contains the static runtime, so
    # its consumers need nothing CUDA-related; a static libKriging.a still
    # exports it as a link-only dependency for CMake consumers.
    target_link_libraries(Kriging PRIVATE CUDA::cudart_static ${CMAKE_DL_LIBS})
    target_include_directories(Kriging PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
    target_compile_definitions(Kriging PUBLIC LIBKRIGING_USE_CUDA_ITERATIVE)
    # CUDA_RESOLVE_DEVICE_SYMBOLS: perform the device link inside libKriging
    # itself, so a static libKriging.a is self-contained and can be linked by
    # a non-CMake toolchain (the R package's Makevars) without an extra
    # nvcc device-link step.
    set_target_properties(Kriging PROPERTIES
            CUDA_SEPARABLE_COMPILATION ON
            CUDA_RESOLVE_DEVICE_SYMBOLS ON
            CUDA_RUNTIME_LIBRARY Static)
    # Non-CMake consumers of a static libKriging.a (the R package's
    # Makevars, via bindings/R/tools/CMakeLists.txt) must add the static
    # CUDA runtime themselves: record exactly what to link, one item per
    # line (absolute paths or -l flags), installed below.
    set(LIBKRIGING_GPU_LINK_LIBS "${CUDA_cudart_static_LIBRARY}")
    if (UNIX)
        list(APPEND LIBKRIGING_GPU_LINK_LIBS "-ldl" "-lrt" "-lpthread")
    endif ()
    string(REPLACE ";" "\n" LIBKRIGING_GPU_LINK_LIBS_TXT "${LIBKRIGING_GPU_LINK_LIBS}")
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/libKriging_gpu_link_libs.txt "${LIBKRIGING_GPU_LINK_LIBS_TXT}\n")
else ()
    # Always installed (empty without a GPU backend) so a stale file from a
    # previous CUDA build in the same prefix can't leak into a CPU-only one.
    file(WRITE ${CMAKE_CURRENT_BINARY_DIR}/libKriging_gpu_link_libs.txt "")
endif ()

if (LIBKRIGING_HIP_ITERATIVE)
    target_link_libraries(Kriging PUBLIC hip::host hip::device)
    target_compile_definitions(Kriging PUBLIC LIBKRIGING_USE_HIP_ITERATIVE)
endif ()

if (LIBKRIGING_SYCL_ITERATIVE)
    # Only the kernel TU is a SYCL translation unit; SyclLinearAlgebra.cpp
    # is host-only (see its header). -fsycl must also be a link option.
    set_source_files_properties(sycl/SyclLinearAlgebraKernel.cpp PROPERTIES COMPILE_OPTIONS "-fsycl")
    target_link_options(Kriging PUBLIC -fsycl)
    target_compile_definitions(Kriging PUBLIC LIBKRIGING_USE_SYCL_ITERATIVE)
endif ()

if (LIBKRIGING_METAL_ITERATIVE)
    if (NOT DEFINED METAL_CPP_DIR)
        message(FATAL_ERROR "ENABLE_METAL_ITERATIVE requires -DMETAL_CPP_DIR=<path to metal-cpp headers>")
    endif ()
    # Embed the .metal shader source as a string, compiled at runtime by
    # MTL::Device::newLibrary(source:) -- keeps lk_metal_kernels.metal the
    # single source of truth without a .metallib build step. file(READ...)
    # below does NOT register lk_metal_kernels.metal as a dependency of
    # anything (unlike configure_file()'s own input) -- without this,
    # editing the .metal file alone leaves the embedded/generated
    # lk_metal_kernels_msl.hpp stale until someone happens to rerun cmake's
    # configure step by hand (a real footgun: the build silently succeeds
    # against an old kernel source, only failing loudly at Metal-library
    # compile time when a NEW kernel name is looked up and not found).
    # CMAKE_CONFIGURE_DEPENDS is the supported way to add an extra
    # configure-time dependency: CMake re-runs configure automatically
    # (hence regenerating the file(READ...) below) whenever this file's
    # timestamp changes, even via `cmake --build` alone.
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/metal/lk_metal_kernels.metal)
    file(READ ${CMAKE_CURRENT_SOURCE_DIR}/metal/lk_metal_kernels.metal LK_METAL_MSL_SRC)
    configure_file(${CMAKE_CURRENT_SOURCE_DIR}/metal/lk_metal_kernels_msl.hpp.in
            ${CMAKE_CURRENT_BINARY_DIR}/lk_metal_kernels_msl.hpp @ONLY)
    target_include_directories(Kriging PRIVATE ${METAL_CPP_DIR} ${CMAKE_CURRENT_BINARY_DIR})
    target_link_libraries(Kriging PUBLIC "-framework Metal" "-framework Foundation" "-framework QuartzCore")
    target_compile_definitions(Kriging PUBLIC LIBKRIGING_USE_METAL_ITERATIVE)
    set_source_files_properties(metal/lk_metal_kernels.metal PROPERTIES HEADER_FILE_ONLY ON)
endif ()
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

# GPU dependencies of the exported target (cmake/libKrigingConfig.cmake.in):
# the static CUDA runtime is a link-only dependency of a static libKriging.a
# (a shared libKriging contains it); HIP is a public dependency.
set(LIBKRIGING_CONFIG_NEEDS_CUDATOOLKIT OFF)
if (LIBKRIGING_CUDA_ITERATIVE AND NOT BUILD_SHARED_LIBS)
    set(LIBKRIGING_CONFIG_NEEDS_CUDATOOLKIT ON)
endif ()
set(LIBKRIGING_CONFIG_NEEDS_HIP OFF)
if (LIBKRIGING_HIP_ITERATIVE)
    set(LIBKRIGING_CONFIG_NEEDS_HIP ON)
endif ()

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

# Link items of the GPU runtime for non-CMake consumers of a static
# libKriging.a (R package Makevars); empty without a GPU backend
install(FILES
        ${CMAKE_CURRENT_BINARY_DIR}/libKriging_gpu_link_libs.txt DESTINATION ${CMAKE_INSTALL_DATADIR}/libKriging
)
