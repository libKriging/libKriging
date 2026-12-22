#!/usr/bin/env bash
# Tests an installed Octave package (the content of a mLibKriging_*.tgz archive for Linux) in several versions of
# Octave, each in a Docker container: the package is built once, with the Octave of Ubuntu 22.04.
#
# Usage: tools/release/test-octave-package.sh PACKAGE_DIR [IMAGE...]
#   IMAGE: a Debian / Ubuntu image (its octave package is installed) or a gnuoctave/octave one.
#   DOCKER_RUN_OPTIONS: extra options of docker run (proxy, ...)
#
# gnuoctave/octave:11.* are not usable: their Octave loads an OpenBLAS with 64-bit integers, whose symbols have the same
# names as those of the usual BLAS / LAPACK used by the package. The Octave 11 of Ubuntu 26.04 is the one tested.
set -eo pipefail

if [ $# -lt 1 ] || [ ! -e "$1/mLibKriging.mex" ]; then
  echo "Usage: $0 PACKAGE_DIR [IMAGE...] (PACKAGE_DIR contains mLibKriging.mex)"
  exit 1
fi
PACKAGE_DIR=$(cd "$1" && pwd -P)
shift
ROOT_DIR=$(cd "$(dirname "$0")/../.." && pwd -P)

if [ $# -gt 0 ]; then
  IMAGES=("$@")
else
  IMAGES=(
    ubuntu:22.04            # Octave 6.4
    debian:12               # Octave 7.3
    ubuntu:24.04            # Octave 8.4
    debian:13               # Octave 9.4
    gnuoctave/octave:10.3.0 # Octave 10.3 (in no Debian / Ubuntu release)
    ubuntu:26.04            # Octave 11.1
  )
fi

# the mex file must depend on no version of Octave
if readelf -d "${PACKAGE_DIR}/mLibKriging.mex" | grep NEEDED | grep liboct; then
  echo "mLibKriging.mex is linked to the libraries of one version of Octave"
  exit 1
fi

# run in the container
CONTAINER_SCRIPT=$(cat <<'EOF'
set -eo pipefail
export DEBIAN_FRONTEND=noninteractive
if ! command -v octave-cli >/dev/null; then
  apt-get update -qq >/dev/null
  apt-get install -qq -y --no-install-recommends octave libopenblas0 >/dev/null 2>&1
fi
. /etc/os-release
echo "==== ${PRETTY_NAME}, Octave $(octave-config -v 2>/dev/null || octave-cli --eval 'disp(version())' | tail -1)"
if ldd /package/mLibKriging.mex | grep "not found"; then exit 1; fi

# binding_consistency_test looks for tests/references next to a .git directory (find_dir.m)
mkdir -p /tmp/run/.git /tmp/run/tests && cd /tmp/run
ln -s /references tests/references
failed=0
passed=0
for script in /tests/*_test.m /tests/*_demo.m /tests/test_*.m; do
  name=$(basename "$script" .m)
  code="addpath('/tests'); try, run('${name}'), catch err, disp(err.message), disp(err.stack), exit(1), end, exit(0)"
  if timeout 600 octave-cli --path /package --eval "$code" >"$name.log" 2>&1; then
    passed=$((passed + 1))
  else
    failed=$((failed + 1))
    echo "---- FAILED: $name"
    tail -30 "$name.log"
  fi
done
echo "==== ${passed} passed, ${failed} failed"
[ $failed -eq 0 ] && [ $passed -gt 0 ]
EOF
)

LOGS=$(mktemp -d)
trap 'rm -fr "${LOGS}"' EXIT
pids=()
for i in "${!IMAGES[@]}"; do
  # GITHUB_ACTION: no plot in the demo (no display). OPENBLAS_CORETYPE: see .github/workflows/main.yml.
  docker run --rm -v "${PACKAGE_DIR}":/package:ro -v "${ROOT_DIR}/bindings/Octave/mlibkriging/tests":/tests:ro \
    -v "${ROOT_DIR}/tests/references":/references:ro \
    -e GITHUB_ACTION=package-test -e OPENBLAS_CORETYPE="${OPENBLAS_CORETYPE:-Haswell}" ${DOCKER_RUN_OPTIONS} \
    "${IMAGES[$i]}" bash -c "${CONTAINER_SCRIPT}" >"${LOGS}/$i" 2>&1 &
  pids+=($!)
done

status=0
for i in "${!IMAGES[@]}"; do
  result=ok
  wait "${pids[$i]}" || { result=FAILED; status=1; }
  echo "######## ${IMAGES[$i]}: ${result}"
  cat "${LOGS}/$i"
done
exit $status
