include(CTest)
include(Catch)

# target_link_libraries links the executable to the library.
# Since the library has public include directories we will use those link directories when building

# Can be enabled if necessary
#if (CXX_CLANG_TIDY)
#    foreach (bin ${all_test_binaries})
#        set_target_properties(${bin}
#                PROPERTIES
#                CXX_CLANG_TIDY ${CXX_CLANG_TIDY})
#    endforeach ()
#endif ()

if (LIBKRIGING_BENCHMARK_TESTS)
    message(STATUS "Benchmark tests are enabled")
    set(PARSE_CATCH_TESTS_NO_HIDDEN_TESTS OFF)
else ()
    message(STATUS "Benchmark tests are disabled; to enable them use -DLIBKRIGING_BENCHMARK_TESTS=ON option")
    set(PARSE_CATCH_TESTS_NO_HIDDEN_TESTS ON)
endif ()
#set(PARSE_CATCH_TESTS_VERBOSE ON)

# Build a list of test binaries
add_custom_target(all_test_binaries COMMENT "all unit tests.")

add_executable(class_unit_test demo/class_unit_test.cpp)
target_link_libraries(class_unit_test LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries class_unit_test)
add_test(NAME class_unit_test COMMAND class_unit_test)

add_executable(function_unit_test demo/function_unit_test.cpp)
target_link_libraries(function_unit_test LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries function_unit_test)
add_test(NAME function_unit_test COMMAND function_unit_test)

add_executable(armadillo_example demo/armadillo_example.cpp)
target_link_libraries(armadillo_example LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries armadillo_example)
add_test(NAME demo/armadillo_example COMMAND armadillo_example)

add_executable(catch2_unit_test catch2_unit_test.cpp)
target_link_libraries(catch2_unit_test LINK_PUBLIC Catch2)
add_dependencies(all_test_binaries catch2_unit_test)
catch_discover_tests(catch2_unit_test)

add_executable(KrigingTest KrigingTest.cpp)
target_link_libraries(KrigingTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingTest)
set(AdditionalCatchParameters --benchmark-samples 10)
# Exclude intensive tests when running in GitHub Actions
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters ${AdditionalCatchParameters} "~[intensive]")
endif()
catch_discover_tests(KrigingTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(CholJitterTest CholJitterTest.cpp)
target_link_libraries(CholJitterTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries CholJitterTest)
catch_discover_tests(CholJitterTest)

add_executable(SettingsTest SettingsTest.cpp)
target_link_libraries(SettingsTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries SettingsTest)
catch_discover_tests(SettingsTest)
# the hidden [.env] case checks that the former LK_* variables are ignored
# (no environment variable since 2.0, #523)
add_test(NAME SettingsTest/LK_environment_ignored COMMAND SettingsTest "[.env]")
set_tests_properties(SettingsTest/LK_environment_ignored PROPERTIES ENVIRONMENT
  "LK_REPARAMETRIZE=0;LK_THETA_LOWER_FACTOR=0.05;LK_THETA_UPPER_FACTOR=20;LK_FLAT_START_CORRELATION=0.03;LK_VARIOGRAM_BOUNDS_HEURISTIC=false;LK_THETA_UPPER_LIMIT_FACTOR=300;LK_LOG_LEVEL=1;LK_MAX_RESTART=4;LK_MAX_ITERATION=33;LK_GRADIENT_TOLERANCE=0.002;LK_OBJECTIVE_REL_TOLERANCE=0.004;LK_NUM_THREADS_PERCENT=0.75;LK_THREAD_POOL_SIZE=3;LK_THREAD_START_DELAY_MS=5;LK_BLAS_THREADS_MIN_N=123;LK_OMP_MIN_ROWS=456;LK_CHOL_JITTER=1e-8;LK_ITERATIVE_GPU=0;LK_GPU_DENSE_MAX_MB=77;LK_GPU_MIXED_PRECISION=1;LK_GPU_VERBOSE=1;LK_CUBLAS_LIBRARY=none.so;LK_CG_AUTO_PRECOND=0;LK_CG_AUTO_PRECOND_MIN_CAPTURED=0.9;LK_ITERATIVE_DENSE_MAX_MB=78"
  FAIL_REGULAR_EXPRESSION "WARNING")

# WarpKriging / MLPKriging multistart fits do not depend on the start delay, at
# each pool size (default start delay 0 ms, #468)
add_executable(MultistartDeterminismTest MultistartDeterminismTest.cpp)
target_link_libraries(MultistartDeterminismTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries MultistartDeterminismTest)
catch_discover_tests(MultistartDeterminismTest)
# same, Accelerate single-threaded in the whole process: macOS only (no effect
# with another BLAS, and ~20 min under valgrind in the Linux Memcheck job)
if(APPLE)
  add_test(NAME MultistartDeterminismTest/VECLIB_MAXIMUM_THREADS=1 COMMAND MultistartDeterminismTest "[idempotent]")
  set_tests_properties(MultistartDeterminismTest/VECLIB_MAXIMUM_THREADS=1 PROPERTIES ENVIRONMENT "VECLIB_MAXIMUM_THREADS=1")
endif()

add_executable(JitterRuleTest JitterRuleTest.cpp)
target_link_libraries(JitterRuleTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries JitterRuleTest)
catch_discover_tests(JitterRuleTest)

add_executable(ThetaUpperExtensionTest ThetaUpperExtensionTest.cpp)
target_link_libraries(ThetaUpperExtensionTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries ThetaUpperExtensionTest)
catch_discover_tests(ThetaUpperExtensionTest)

add_executable(PrematureConvergenceTest PrematureConvergenceTest.cpp)
target_link_libraries(PrematureConvergenceTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries PrematureConvergenceTest)
catch_discover_tests(PrematureConvergenceTest)

add_executable(NuggetShareTest NuggetShareTest.cpp)
target_link_libraries(NuggetShareTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetShareTest)
catch_discover_tests(NuggetShareTest)

add_executable(LongRangeOptimumTest LongRangeOptimumTest.cpp)
target_link_libraries(LongRangeOptimumTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries LongRangeOptimumTest)
catch_discover_tests(LongRangeOptimumTest)

add_executable(FlatStartTest FlatStartTest.cpp)
target_link_libraries(FlatStartTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries FlatStartTest)
catch_discover_tests(FlatStartTest)

add_executable(KrigingFitTest KrigingFitTest.cpp)
target_link_libraries(KrigingFitTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingFitTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingFitTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingNormalizeScaleTest KrigingNormalizeScaleTest.cpp)
target_link_libraries(KrigingNormalizeScaleTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingNormalizeScaleTest)
catch_discover_tests(KrigingNormalizeScaleTest)

add_executable(KrigingUpdateTest KrigingUpdateTest.cpp)
target_link_libraries(KrigingUpdateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingUpdateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingUpdateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingUpdateSimulateTest KrigingUpdateSimulateTest.cpp)
target_link_libraries(KrigingUpdateSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingUpdateSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingUpdateSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingPredictTest KrigingPredictTest.cpp)
target_link_libraries(KrigingPredictTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingPredictTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingPredictTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingSimulateTest KrigingSimulateTest.cpp)
target_link_libraries(KrigingSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingTest NuggetKrigingTest.cpp)
target_link_libraries(NuggetKrigingTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingTest)
set(AdditionalCatchParameters --benchmark-samples 10)
# Exclude intensive tests when running in GitHub Actions
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters ${AdditionalCatchParameters} "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(NuggetKrigingFitTest NuggetKrigingFitTest.cpp)
target_link_libraries(NuggetKrigingFitTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingFitTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingFitTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingUpdateTest NuggetKrigingUpdateTest.cpp)
target_link_libraries(NuggetKrigingUpdateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingUpdateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingUpdateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingUpdateSimulateTest NuggetKrigingUpdateSimulateTest.cpp)
target_link_libraries(NuggetKrigingUpdateSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingUpdateSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingUpdateSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingPredictTest NuggetKrigingPredictTest.cpp)
target_link_libraries(NuggetKrigingPredictTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingPredictTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingPredictTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingSimulateTest NuggetKrigingSimulateTest.cpp)
target_link_libraries(NuggetKrigingSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingTest NoiseKrigingTest.cpp)
target_link_libraries(NoiseKrigingTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingTest)
set(AdditionalCatchParameters --benchmark-samples 10)
# Exclude intensive tests when running in GitHub Actions
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters ${AdditionalCatchParameters} "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(NoiseKrigingFitTest NoiseKrigingFitTest.cpp)
target_link_libraries(NoiseKrigingFitTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingFitTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingFitTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingUpdateTest NoiseKrigingUpdateTest.cpp)
target_link_libraries(NoiseKrigingUpdateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingUpdateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingUpdateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingUpdateSimulateTest NoiseKrigingUpdateSimulateTest.cpp)
target_link_libraries(NoiseKrigingUpdateSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingUpdateSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingUpdateSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingPredictTest NoiseKrigingPredictTest.cpp)
target_link_libraries(NoiseKrigingPredictTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingPredictTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingPredictTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingSimulateTest NoiseKrigingSimulateTest.cpp)
target_link_libraries(NoiseKrigingSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingLogLikTest KrigingLogLikTest.cpp)
target_link_libraries(KrigingLogLikTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingLogLikTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingLogLikTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingLeaveOneOutTest KrigingLeaveOneOutTest.cpp)
target_link_libraries(KrigingLeaveOneOutTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingLeaveOneOutTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingLeaveOneOutTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NuggetKrigingLogLikTest NuggetKrigingLogLikTest.cpp)
target_link_libraries(NuggetKrigingLogLikTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NuggetKrigingLogLikTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NuggetKrigingLogLikTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(NoiseKrigingLogLikTest NoiseKrigingLogLikTest.cpp)
target_link_libraries(NoiseKrigingLogLikTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NoiseKrigingLogLikTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NoiseKrigingLogLikTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(LinearAlgebraTest LinearAlgebraTest.cpp)
target_link_libraries(LinearAlgebraTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries LinearAlgebraTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(LinearAlgebraTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(GetVersion GetVersion.cpp)
target_link_libraries(GetVersion LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries GetVersion)
add_test(NAME GetVersion COMMAND GetVersion)

# Check that the installed CMake package can be used with find_package(libKriging) (issue #127)
# Needs `cmake --install` (CMake >= 3.15); installs only the library and its dependencies, not the tests
# Linker flags of the instrumented library (coverage, sanitizers) that the consumer project has to use too
set(CONSUMER_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")
if (SANITIZE AND NOT SANITIZE STREQUAL "OFF")
    string(TOLOWER "${SANITIZE}" SANITIZE_LOWER)
    set(CONSUMER_LINKER_FLAGS "${CONSUMER_LINKER_FLAGS} -fsanitize=${SANITIZE_LOWER}")
endif ()
# The consumer calls find_dependency(OpenMP) like the library did: where OpenMP is not found by default (Homebrew's
# keg-only libomp with AppleClang), give it the hints this build was configured with.
set(CONSUMER_OPENMP_ARGS "")
if (DEFINED OpenMP_ROOT AND NOT "${OpenMP_ROOT}" STREQUAL "")
    list(APPEND CONSUMER_OPENMP_ARGS "-DOpenMP_ROOT=${OpenMP_ROOT}")
endif ()
# the runtime library found by this build (OpenMP_<name>_LIBRARY, e.g. libomp, gomp)
foreach (name IN LISTS OpenMP_CXX_LIB_NAMES)
    if (DEFINED OpenMP_${name}_LIBRARY AND NOT "${OpenMP_${name}_LIBRARY}" STREQUAL "")
        list(APPEND CONSUMER_OPENMP_ARGS "-DOpenMP_${name}_LIBRARY=${OpenMP_${name}_LIBRARY}")
    endif ()
endforeach ()
string(REPLACE ";" "|" CONSUMER_OPENMP_ARGS "${CONSUMER_OPENMP_ARGS}")
if (NOT CMAKE_VERSION VERSION_LESS 3.15)
    add_test(NAME cmake_package
            COMMAND ${CMAKE_COMMAND}
            -DSRC_DIR=${CMAKE_CURRENT_SOURCE_DIR}/cmake_package
            -DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/cmake_package
            -DCONFIG=$<CONFIG>
            -DGENERATOR=${CMAKE_GENERATOR}
            -DPLATFORM=${CMAKE_GENERATOR_PLATFORM}
            -DCXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DEXPECTED_VERSION=${KRIGING_VERSION_MAJOR}.${KRIGING_VERSION_MINOR}
            -DINSTALLED_PREFIX=${CMAKE_INSTALL_PREFIX}
            "-DCONSUMER_LINKER_FLAGS=${CONSUMER_LINKER_FLAGS}"
            "-DCONSUMER_OPENMP_ARGS=${CONSUMER_OPENMP_ARGS}"
            "-DINSTALL_DIRS=${PROJECT_BINARY_DIR}/dependencies/armadillo-code|${PROJECT_BINARY_DIR}/dependencies/lbfgsb_cpp|$<TARGET_PROPERTY:Kriging,BINARY_DIR>"
            -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake_package/run_test.cmake)
    set_tests_properties(cmake_package PROPERTIES LABELS "install")
endif ()

add_executable(JsonTest demo/JsonTest.cpp)
target_link_libraries(JsonTest LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries JsonTest)
add_test(NAME JsonTest COMMAND JsonTest)

# example of callgrind command line
# valgrind --tool=callgrind --dump-instr=yes --trace-jump=yes -v ./tests/KrigingTest "logLikelihood benchmark" --benchmark-samples 10
# catch2 commande line options: https://github.com/catchorg/Catch2/blob/master/docs/command-line.md#specifying-which-tests-to-run

# list of all tests
# get_directory_property(all_tests TESTS)
add_executable(KSTestValidation KSTestValidation.cpp)
target_link_libraries(KSTestValidation LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KSTestValidation)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KSTestValidation EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(unstableLLTest unstableLLTest.cpp)
target_link_libraries(unstableLLTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries unstableLLTest)
catch_discover_tests(unstableLLTest)

add_executable(WarpKrigingTest WarpKrigingTest.cpp)
target_link_libraries(WarpKrigingTest LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries WarpKrigingTest)
add_test(NAME WarpKrigingTest COMMAND WarpKrigingTest)

add_executable(WarpKrigingUpdateSimulateTest WarpKrigingUpdateSimulateTest.cpp)
target_link_libraries(WarpKrigingUpdateSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries WarpKrigingUpdateSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(WarpKrigingUpdateSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(GradientThreadsTest GradientThreadsTest.cpp)
target_link_libraries(GradientThreadsTest LINK_PUBLIC Kriging Catch2)
# white-box test of the private gradient pair sums (src/lib/SeparableDln.hpp)
target_include_directories(GradientThreadsTest PRIVATE ${PROJECT_SOURCE_DIR}/src/lib)
add_dependencies(all_test_binaries GradientThreadsTest)
catch_discover_tests(GradientThreadsTest)
# bit-identical end-to-end gradients whatever the budget when the BLAS count
# cannot change (the library sets it to the budget: #473)
add_test(NAME GradientThreadsTest/BLAS_NUM_THREADS=1 COMMAND GradientThreadsTest "LL / LMP theta gradients do not depend on the OpenMP thread count")
set_tests_properties(GradientThreadsTest/BLAS_NUM_THREADS=1 PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1")

# own executable: the core count is read at the first call of the library
add_executable(AffinityTest AffinityTest.cpp)
target_link_libraries(AffinityTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries AffinityTest)
catch_discover_tests(AffinityTest PROPERTIES RUN_SERIAL TRUE)

add_executable(ParallelTest ParallelTest.cpp)
target_link_libraries(ParallelTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries ParallelTest)
catch_discover_tests(ParallelTest PROPERTIES RUN_SERIAL TRUE)

add_executable(BlasThreadsTest BlasThreadsTest.cpp)
target_link_libraries(BlasThreadsTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries BlasThreadsTest)
# RUN_SERIAL: these tests count and sample threads; with ctest --parallel (Memcheck
# job) the other tests would load the cores they measure (#505)
catch_discover_tests(BlasThreadsTest PROPERTIES RUN_SERIAL TRUE)
# the hidden [.openblas_env] case needs OPENBLAS_NUM_THREADS at load time
add_test(NAME BlasThreadsTest/OPENBLAS_NUM_THREADS COMMAND BlasThreadsTest "[.openblas_env]")
set_tests_properties(BlasThreadsTest/OPENBLAS_NUM_THREADS PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1" RUN_SERIAL TRUE)
# bit-identical objective / gradient / update whatever the OpenMP count when the
# BLAS count cannot change (MKL's results depend on its count: T9; multithreaded
# Accelerate's may change from one call to the next). The case exists only with
# OpenMP (#ifdef _OPENMP); --warn NoTests fails the variant if its spec matches
# no case (a renamed case, or a comma, which separates names in a Catch2 spec)
if (OpenMP_CXX_FOUND)
  add_test(NAME BlasThreadsTest/BLAS_NUM_THREADS=1 COMMAND BlasThreadsTest --warn NoTests "*do not depend on the OpenMP thread count")
  set_tests_properties(BlasThreadsTest/BLAS_NUM_THREADS=1 PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1;MKL_NUM_THREADS=1;VECLIB_MAXIMUM_THREADS=1" RUN_SERIAL TRUE)
endif ()

add_executable(ConcurrentCallsTest ConcurrentCallsTest.cpp)
target_link_libraries(ConcurrentCallsTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries ConcurrentCallsTest)
# Declared exclusion (decision D3, docs/dev/Rationalization.md section 3): the
# [fork] case is not run under ASan / LSan, whose allocator is not fork-safe in
# a multithreaded process (the child of a fork() made while another thread
# allocates blocks in the sanitizer's allocator lock: GCC 11 / 13 runtimes,
# docs/dev/rationalization/T6-thread-safety.md). It runs in every other build
# (Release / Debug, Memcheck, Coverage; TSan compiles it out).
if (SANITIZE STREQUAL "ADDRESS" OR SANITIZE STREQUAL "LEAK")
  set(CONCURRENT_CALLS_SPEC "~[fork]")
  set(CONCURRENT_CALLS_VARIANT_SPEC "[concurrent]~[fork]")
else ()
  set(CONCURRENT_CALLS_SPEC "")
  set(CONCURRENT_CALLS_VARIANT_SPEC "[concurrent]")
endif ()
catch_discover_tests(ConcurrentCallsTest TEST_SPEC ${CONCURRENT_CALLS_SPEC} PROPERTIES RUN_SERIAL TRUE)
# bit-identical to the sequential results when the OpenBLAS count cannot change
add_test(NAME ConcurrentCallsTest/OPENBLAS_NUM_THREADS=1 COMMAND ConcurrentCallsTest "${CONCURRENT_CALLS_VARIANT_SPEC}")
set_tests_properties(ConcurrentCallsTest/OPENBLAS_NUM_THREADS=1 PROPERTIES ENVIRONMENT "OPENBLAS_NUM_THREADS=1" RUN_SERIAL TRUE)

# BLAS backends (T9): [backend] cases check the backend actually loaded (OpenBLAS,
# MKL linked or preloaded, Accelerate) and skip the others. On Linux the probe
# (backend_probe.c, C: not compiled against Armadillo's prototypes) interposes
# dpotrf_ to read the BLAS counts in the thread of each call.
if (CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_executable(BlasBackendTest BlasBackendTest.cpp backend_probe.c)
    target_compile_definitions(BlasBackendTest PRIVATE LK_BACKEND_PROBE)
else ()
    add_executable(BlasBackendTest BlasBackendTest.cpp)
endif ()
target_link_libraries(BlasBackendTest LINK_PUBLIC Kriging Catch2 ${CMAKE_DL_LIBS})
add_dependencies(all_test_binaries BlasBackendTest)
catch_discover_tests(BlasBackendTest)

add_executable(SimulateStateResetTest SimulateStateResetTest.cpp)
target_link_libraries(SimulateStateResetTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries SimulateStateResetTest)
catch_discover_tests(SimulateStateResetTest)

add_executable(WarpKrigingSimulateNoiseTest WarpKrigingSimulateNoiseTest.cpp)
target_link_libraries(WarpKrigingSimulateNoiseTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries WarpKrigingSimulateNoiseTest)
catch_discover_tests(WarpKrigingSimulateNoiseTest)

add_executable(WarpKrigingPerWarpTest WarpKrigingPerWarpTest.cpp)
target_link_libraries(WarpKrigingPerWarpTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries WarpKrigingPerWarpTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(WarpKrigingPerWarpTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(AdamBFGSTest AdamBFGSTest.cpp)
target_link_libraries(AdamBFGSTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries AdamBFGSTest)
catch_discover_tests(AdamBFGSTest)

add_executable(RestartPolicyTest RestartPolicyTest.cpp)
target_link_libraries(RestartPolicyTest LINK_PUBLIC Kriging Catch2)
target_include_directories(RestartPolicyTest PRIVATE ${PROJECT_SOURCE_DIR}/src/lib)  # private header
add_dependencies(all_test_binaries RestartPolicyTest)
catch_discover_tests(RestartPolicyTest)

add_executable(WarpKrigingCollapseTest WarpKrigingCollapseTest.cpp)
target_link_libraries(WarpKrigingCollapseTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries WarpKrigingCollapseTest)
catch_discover_tests(WarpKrigingCollapseTest)

add_executable(MLPKrigingTest MLPKrigingTest.cpp)
target_link_libraries(MLPKrigingTest LINK_PUBLIC Kriging)
add_dependencies(all_test_binaries MLPKrigingTest)
add_test(NAME MLPKrigingTest COMMAND MLPKrigingTest)

add_executable(MLPKrigingCalibrationTest MLPKrigingCalibrationTest.cpp)
target_link_libraries(MLPKrigingCalibrationTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries MLPKrigingCalibrationTest)
catch_discover_tests(MLPKrigingCalibrationTest)

add_executable(MLPKrigingUpdateSimulateTest MLPKrigingUpdateSimulateTest.cpp)
target_link_libraries(MLPKrigingUpdateSimulateTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries MLPKrigingUpdateSimulateTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(MLPKrigingUpdateSimulateTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(KrigingWarmRestartTest KrigingWarmRestartTest.cpp)
target_link_libraries(KrigingWarmRestartTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingWarmRestartTest)
add_test(NAME KrigingWarmRestartTest COMMAND KrigingWarmRestartTest)


add_executable(NestedKrigingTest NestedKrigingTest.cpp)
target_link_libraries(NestedKrigingTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries NestedKrigingTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(NestedKrigingTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(KrigingVecchiaTest KrigingVecchiaTest.cpp)
target_link_libraries(KrigingVecchiaTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingVecchiaTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingVecchiaTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingNystromTest KrigingNystromTest.cpp)
target_link_libraries(KrigingNystromTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingNystromTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingNystromTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)

add_executable(KrigingCGTest KrigingCGTest.cpp)
target_link_libraries(KrigingCGTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingCGTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingCGTest EXTRA_ARGS ${AdditionalCatchParameters})
if(APPLE)
  # multithreaded Accelerate is not reproducible: the bit-for-bit test needs one thread
  add_test(NAME KrigingCGTest/VECLIB_MAXIMUM_THREADS=1 COMMAND KrigingCGTest "CG: a start does not depend on the one run before by the same worker")
  set_tests_properties(KrigingCGTest/VECLIB_MAXIMUM_THREADS=1 PROPERTIES ENVIRONMENT "VECLIB_MAXIMUM_THREADS=1")
endif()
unset(AdditionalCatchParameters)

add_executable(KrigingPredictCGTest KrigingPredictCGTest.cpp)
target_link_libraries(KrigingPredictCGTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingPredictCGTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingPredictCGTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)


add_executable(KrigingApproxObjectivesTest KrigingApproxObjectivesTest.cpp)
target_link_libraries(KrigingApproxObjectivesTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingApproxObjectivesTest)
catch_discover_tests(KrigingApproxObjectivesTest)


add_executable(KrigingSubsetOfDataTest KrigingSubsetOfDataTest.cpp)
target_link_libraries(KrigingSubsetOfDataTest LINK_PUBLIC Kriging Catch2)
add_dependencies(all_test_binaries KrigingSubsetOfDataTest)
if(DEFINED ENV{GITHUB_ACTIONS})
    set(AdditionalCatchParameters "~[intensive]")
endif()
catch_discover_tests(KrigingSubsetOfDataTest EXTRA_ARGS ${AdditionalCatchParameters})
unset(AdditionalCatchParameters)
