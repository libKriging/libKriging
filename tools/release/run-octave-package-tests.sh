#!/usr/bin/env bash
# Runs the tests of the Octave binding on an installed package (the content of a mLibKriging_*.tgz archive), with the
# octave-cli of the PATH. See test-octave-package.sh (Linux, in containers) and macos-archives.yml.
#
# Usage: tools/release/run-octave-package-tests.sh PACKAGE_DIR TESTS_DIR REFERENCES_DIR
#   TESTS_DIR: bindings/Octave/mlibkriging/tests, REFERENCES_DIR: tests/references
set -eo pipefail

PACKAGE_DIR=$(cd "$1" && pwd -P)
TESTS_DIR=$(cd "$2" && pwd -P)
REFERENCES_DIR=$(cd "$3" && pwd -P)

# binding_consistency_test looks for tests/references next to a .git directory (find_dir.m)
RUN_DIR=$(mktemp -d)
mkdir -p "${RUN_DIR}/.git" "${RUN_DIR}/tests"
ln -s "${REFERENCES_DIR}" "${RUN_DIR}/tests/references"
cd "${RUN_DIR}"

LIMIT=()
if command -v timeout >/dev/null; then LIMIT=(timeout 600); fi # not on macOS

failed=0
passed=0
for script in "${TESTS_DIR}"/*_test.m "${TESTS_DIR}"/*_demo.m "${TESTS_DIR}"/test_*.m; do
  name=$(basename "$script" .m)
  code="addpath('${TESTS_DIR}'); try, run('${name}'), catch err, disp(err.message), disp(err.stack), exit(1), end, exit(0)"
  # ${LIMIT[@]+...}: an empty array is an unbound variable in the bash 3.2 of macOS
  if ${LIMIT[@]+"${LIMIT[@]}"} octave-cli --path "${PACKAGE_DIR}" --eval "$code" >"$name.log" 2>&1; then
    passed=$((passed + 1))
  else
    failed=$((failed + 1))
    echo "---- FAILED: $name"
    tail -30 "$name.log"
  fi
done
echo "==== ${passed} passed, ${failed} failed"
[ $failed -eq 0 ] && [ $passed -gt 0 ]
