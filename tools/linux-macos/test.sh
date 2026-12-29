#!/usr/bin/env bash
set -eo pipefail

if [[ "$DEBUG_CI" == "true" ]]; then
  CTEST_FLAGS="--verbose --output-on-failure"
  set -x
else
  CTEST_FLAGS=--output-on-failure
fi

ROOT_DIR=$(git rev-parse --show-toplevel)
if [[ "$ENABLE_PYTHON_BINDING" == "on" && ! -d "$VIRTUAL_ENV" ]]; then
  echo "Loading virtual environment from ${ROOT_DIR}/venv"
  . "${ROOT_DIR}"/venv/bin/activate
fi

# ThreadSanitizer + GCC/libgomp: libgomp is not TSan-instrumented and keeps a
# pool of parked worker threads across parallel regions, so TSan cannot see the
# implicit end-of-parallel barrier and reports false races between a worker's
# write inside an omp region (e.g. filling dX in LinearAlgebra::compute_dX) and
# a later read on the main thread (e.g. max(abs(...)) in fit_setup_impl). These
# are spurious (the non-TSan parallel builds pass with correct results).
# Run this job with OMP_NUM_THREADS=1 so libgomp executes parallel regions
# inline (no worker threads spawned) -> no OpenMP false positives, while TSan
# still instruments the code and would report any genuine non-OpenMP race.
# The .tsan-suppressions file is kept as a documented fallback and is loaded
# too. Real multi-threaded OpenMP race detection would require building this
# job with Clang + the TSan-aware OpenMP runtime (libarcher): when CMake checked
# that it works (LIBKRIGING_TSAN_OPENMP, LLVM >= 17), the OpenMP loops are
# compiled in (LK_TSAN_OPENMP) and run on 2 threads with Archer loaded, so TSan
# checks them (#420); .tsan-suppressions-archer only silences the uninstrumented
# runtimes (libomp internals, OpenBLAS threads), not code run in an OpenMP region.
if [[ "$(printf %s "${SANITIZE:-}" | tr "[:upper:]" "[:lower:]")" == "thread" ]]; then
  TSAN_OPENMP=$(sed -n 's/^LIBKRIGING_TSAN_OPENMP:INTERNAL=//p' "${BUILD_DIR:-build}"/CMakeCache.txt 2>/dev/null || true)
  ARCHER_LIBRARY=$(sed -n 's/^LIBKRIGING_ARCHER_LIBRARY:FILEPATH=//p' "${BUILD_DIR:-build}"/CMakeCache.txt 2>/dev/null || true)
  if [[ "${TSAN_OPENMP}" == "ON" ]]; then
    export OMP_NUM_THREADS=2
    export OMP_TOOL_LIBRARIES="${ARCHER_LIBRARY}"
    export TSAN_OPTIONS="suppressions=${ROOT_DIR}/.tsan-suppressions-archer${TSAN_OPTIONS:+ ${TSAN_OPTIONS}}"
  else
    export OMP_NUM_THREADS=1
    export TSAN_OPTIONS="suppressions=${ROOT_DIR}/.tsan-suppressions${TSAN_OPTIONS:+ ${TSAN_OPTIONS}}"
  fi
  echo "TSan job: OMP_NUM_THREADS=${OMP_NUM_THREADS}, TSAN_OPTIONS=${TSAN_OPTIONS}"
fi

cd "${BUILD_DIR:-build}"

# jemalloc is statically linked into libKriging (no need for LD_PRELOAD)

# Add MKL library path if MKL is installed
if [[ "$(uname -s)" == "Linux" && -d /opt/intel/oneapi/mkl/latest/lib ]]; then
  export LD_LIBRARY_PATH=/opt/intel/oneapi/mkl/latest/lib:${LD_LIBRARY_PATH}
  echo "Added MKL library path to LD_LIBRARY_PATH"
elif [[ "$(uname -s)" == "Linux" && -d /opt/intel/mkl/lib/intel64 ]]; then
  export LD_LIBRARY_PATH=/opt/intel/mkl/lib/intel64:${LD_LIBRARY_PATH}
  echo "Added MKL library path to LD_LIBRARY_PATH"
fi

# Fix MATLAB libstdc++ compatibility issue
# MATLAB bundles an old libstdc++ that may conflict with system libraries
# Force MATLAB to use system libstdc++ instead
if [[ "${ENABLE_MATLAB_BINDING}" == "on" && "$(uname -s)" == "Linux" ]]; then
  export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
  echo "Forcing MATLAB to use system libstdc++.so.6 via LD_PRELOAD"
  # The MATLAB build is compiled with ARMA_BLAS_LONG (64-bit BLAS integers, as MATLAB's own
  # BLAS / LAPACK, which the MEX file links). The C++ test executables link armadillo's BLAS
  # instead, libmkl_rt, whose default interface is LP64 (32-bit integers): select its ILP64
  # interface, or every BLAS / LAPACK call reads its integer arguments wrong (#180).
  export MKL_INTERFACE_LAYER=ILP64
  # The default Intel threading layer of MKL 2020 (Ubuntu 22.04 intel-mkl) next to the GNU
  # OpenMP runtime of libKriging gives wrong results (docs/dev/FAQ.md, #429)
  export MKL_THREADING_LAYER=GNU
  echo "MKL_INTERFACE_LAYER=ILP64 MKL_THREADING_LAYER=GNU for the C++ tests (ARMA_BLAS_LONG, system MKL)"
fi

if [[ "$ENABLE_COVERAGE" == "on" ]]; then
    cmake --build . --target coverage --config "${MODE}"
elif [[ "$ENABLE_MEMCHECK" == "on" ]]; then
    rc=0
    # Tests in parallel, one per core: valgrind runs the threads of a process
    # one at a time, so a serial run used one core of the runner's 4 (114 min
    # of tests on #539). The tests that measure threads run alone (RUN_SERIAL,
    # tests/CMakeLists.txt). The tests of tests/memcheck-exclude.txt are not run
    # under valgrind (reasons there); their names, anchored, with every regex
    # character replaced by '.' (any character).
    MEMCHECK_EXCLUDE=$(grep -v -e '^#' -e '^[[:space:]]*$' "${ROOT_DIR}/tests/memcheck-exclude.txt" \
      | sed -e 's/[][\\.*^$()+?{}|]/./g' -e 's/^/^/' -e 's/$/$/' | paste -sd '|' -)
    ctest -C "${MODE}" ${CTEST_FLAGS} -T memcheck --parallel "$(nproc)" -E "${MEMCHECK_EXCLUDE}" || rc=$?
    # every excluded name must still name a test (a renamed test would run again
    # under valgrind without notice, or the list would rot)
    while IFS= read -r name; do
      ctest -C "${MODE}" -N -R "^$(printf '%s' "$name" | sed 's/[][\\.*^$()+?{}|]/./g')\$" | grep -q "Total Tests: 1$" \
        || { echo "tests/memcheck-exclude.txt: no test named '$name'"; rc=1; }
    done < <(grep -v -e '^#' -e '^[[:space:]]*$' "${ROOT_DIR}/tests/memcheck-exclude.txt")
    # The records behind the "Defects" counts of the summary (which only counts
    # them), printed whether the tests pass or not: leak records of every kind
    # CTest counts and valgrind errors, each up to the blank line ending it.
    defects=0
    for f in Testing/Temporary/MemoryChecker.*.log; do
      if grep -qE "blocks are (definitely lost|possibly lost|still reachable) in loss record|^==[0-9]+== (Invalid |Conditional jump|Use of uninitialised|Syscall param|Mismatched |Source and destination overlap)" "$f"; then
        echo "==== $f ($(grep -m1 -o 'Command: .*' "$f" | cut -c1-200))"
        awk '/^==[0-9]+== .*(blocks are (definitely lost|possibly lost|still reachable) in loss record|Invalid |Conditional jump|Use of uninitialised|Syscall param|Mismatched |Source and destination overlap)/ {p=1}
             p {print}
             /^==[0-9]+== $/ {p=0}' "$f"
        defects=$((defects + 1))
      fi
    done
    [[ $rc -eq 0 ]] || exit $rc
    # Zero threshold: every record of the runtime and of the test harness is
    # either fixed or suppressed with its reason in .valgrind-suppressions; a
    # new one (a leak, or a library upgrade bringing a benign one) fails the
    # job until it is fixed or classified there.
    if [[ $defects -gt 0 ]]; then
      echo "Memcheck: records in ${defects} test log(s) (printed above); fix them or add a commented suppression to .valgrind-suppressions"
      exit 1
    fi
else
    CTEST_EXCLUDE_FLAGS=()
    if [[ -n "${CTEST_EXCLUDE}" ]]; then
      CTEST_EXCLUDE_FLAGS=(-E "${CTEST_EXCLUDE}")
    fi

    # Known MKL limitation (docs/dev/parallel.md 7, T9, #508): a fork() made while other threads
    # run MKL calls can leave an MKL lock (its fast memory manager) held in the child, which then
    # deadlocks. With MKL, the fork case (also run by the OPENBLAS_NUM_THREADS=1 variant of
    # ConcurrentCallsTest) runs with MKL's documented workaround, MKL_DISABLE_FAST_MM=1, every other
    # test with MKL's defaults, as in blas-backends.yml. The test itself and its checks are unchanged.
    MKL_FORK_TESTS=""
    if [[ "$(uname -s)" == "Linux" ]] && ldd tests/ConcurrentCallsTest 2>/dev/null | grep -q libmkl; then
      MKL_FORK_TESTS="fork\(\) during concurrent fits|ConcurrentCallsTest/OPENBLAS_NUM_THREADS=1"
      echo "MKL loaded: the fork tests run with MKL_DISABLE_FAST_MM=1"
    fi
    run_ctest() {
      if [[ -z "${MKL_FORK_TESTS}" ]]; then
        ctest -C "${MODE}" ${CTEST_FLAGS} "${CTEST_EXCLUDE_FLAGS[@]}"
        return
      fi
      local rc=0 exclude="${MKL_FORK_TESTS}${CTEST_EXCLUDE:+|${CTEST_EXCLUDE}}"
      ctest -C "${MODE}" ${CTEST_FLAGS} -E "${exclude}" || rc=1
      MKL_DISABLE_FAST_MM=1 ctest -C "${MODE}" ${CTEST_FLAGS} -R "${MKL_FORK_TESTS}" "${CTEST_EXCLUDE_FLAGS[@]}" || rc=1
      return $rc
    }

    run_ctest

    # Cleanup compiled libs to check right path finding
    rm -fr src/lib
        
    # add library directory search PATH for executables
    case "$(uname -s)" in
     Darwin)
      export DYLD_LIBRARY_PATH=$PWD/installed/lib:${DYLD_LIBRARY_PATH}
       ;;
    
     *)
      export LD_LIBRARY_PATH=$PWD/installed/lib:${LD_LIBRARY_PATH}
       ;;
    esac

    run_ctest
fi
