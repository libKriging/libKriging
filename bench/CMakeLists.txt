# Benchmark executables for libKriging
# These benchmarks test performance of Kriging operations with various data sizes

message(STATUS "Configuring benchmark executables")

# Create benchmark executables
add_executable(bench-kriging bench-kriging.cpp)
target_link_libraries(bench-kriging LINK_PUBLIC Kriging)

add_executable(bench-nestedkriging bench-nestedkriging.cpp)
target_link_libraries(bench-nestedkriging LINK_PUBLIC Kriging)

add_executable(bench-vecchia bench-vecchia.cpp)
target_link_libraries(bench-vecchia LINK_PUBLIC Kriging)

add_executable(bench-nystrom bench-nystrom.cpp)
target_link_libraries(bench-nystrom LINK_PUBLIC Kriging)

add_executable(bench-nuggetkriging bench-nuggetkriging.cpp)
target_link_libraries(bench-nuggetkriging LINK_PUBLIC Kriging)

add_executable(bench-noisekriging bench-noisekriging.cpp)
target_link_libraries(bench-noisekriging LINK_PUBLIC Kriging)

add_executable(bench-linearalgebra bench-linearalgebra.cpp)
target_link_libraries(bench-linearalgebra LINK_PUBLIC Kriging)

add_executable(bench-fit-profile bench-fit-profile.cpp)
target_link_libraries(bench-fit-profile LINK_PUBLIC Kriging)

add_executable(bench-adambfgs bench-adambfgs.cpp)
target_link_libraries(bench-adambfgs LINK_PUBLIC Kriging)

add_executable(bench-warpkriging bench-warpkriging.cpp)
target_link_libraries(bench-warpkriging LINK_PUBLIC Kriging)

add_executable(bench-mlpkriging bench-mlpkriging.cpp)
target_link_libraries(bench-mlpkriging LINK_PUBLIC Kriging)

add_executable(bench-blas-threads bench-blas-threads.cpp)
target_link_libraries(bench-blas-threads LINK_PUBLIC Kriging)

add_executable(bench-threads bench-threads.cpp)
target_link_libraries(bench-threads LINK_PUBLIC Kriging)
add_executable(bench-threads-ops bench-threads-ops.cpp)
target_link_libraries(bench-threads-ops LINK_PUBLIC Kriging)

# Method "cg", CPU against GPU: bench/cg/GPU-TODO.md
add_executable(bench-cg-gpu bench-cg-gpu.cpp)
target_link_libraries(bench-cg-gpu LINK_PUBLIC Kriging)

# Statistical benchmark base (T7): bench/fit-protocol/README.md
add_executable(bench-fit-protocol bench-fit-protocol.cpp)
target_link_libraries(bench-fit-protocol LINK_PUBLIC Kriging)

# Optionally install benchmarks
install(TARGETS bench-kriging bench-nuggetkriging bench-noisekriging bench-linearalgebra bench-fit-profile bench-adambfgs bench-warpkriging bench-mlpkriging bench-nestedkriging bench-vecchia bench-nystrom bench-threads bench-threads-ops bench-fit-protocol bench-blas-threads bench-cg-gpu
        RUNTIME DESTINATION bin/bench
        OPTIONAL)  # install.lib does not build them (#384)

# Add custom target to build all benchmarks
add_custom_target(all_benchmarks
    DEPENDS bench-kriging bench-nuggetkriging bench-noisekriging bench-linearalgebra bench-fit-profile bench-adambfgs bench-warpkriging bench-mlpkriging bench-nestedkriging bench-vecchia bench-nystrom bench-threads bench-threads-ops bench-fit-protocol bench-blas-threads bench-cg-gpu
    COMMENT "Building all benchmark executables")

# Smoke run of the fit protocol (always on: a few seconds): every option path of
# bench-fit-protocol, including the jitter-rule candidate columns (#465)
add_test(NAME bench-fit-protocol-smoke
        COMMAND bench-fit-protocol --optim BFGS --kernel gauss,matern5_2 --noise none,nugget
                --objective LL,LOO,LMP --function branin4 --n 15 --sets 1 --ntest 30
                --candidates 1 --rcond-check 0
        WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})
set_tests_properties(bench-fit-protocol-smoke PROPERTIES FAIL_REGULAR_EXPRESSION ",error,|error:")

# Add CTest entries for benchmarks (optional - can be run manually or via CI)
if(ENABLE_BENCH_TESTS)
    add_test(NAME bench-kriging-quick
            COMMAND bench-kriging 3
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    add_test(NAME bench-nuggetkriging-quick
            COMMAND bench-nuggetkriging 3
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    add_test(NAME bench-noisekriging-quick
            COMMAND bench-noisekriging 3
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    add_test(NAME bench-linearalgebra-quick
            COMMAND bench-linearalgebra 3
            WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR})

    set_tests_properties(bench-kriging-quick bench-nuggetkriging-quick bench-noisekriging-quick bench-linearalgebra-quick
            PROPERTIES LABELS "benchmark")
endif()

message(STATUS "Benchmark executables configured successfully")
