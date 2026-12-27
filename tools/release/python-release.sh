#!/usr/bin/env bash
set -eo pipefail

if [[ "$DEBUG_CI" == "true" ]]; then
  set -x
fi

# windows environment requires to load special tools
loadenv_sh="tools/${BUILD_NAME}/loadenv.sh"
if [ -e "$loadenv_sh" ]; then
  . "$loadenv_sh"
fi

ARCH=$(uname -s)
echo "Ready to release from $ARCH"

if [ -z "${GIT_TAG}" ]; then
  echo "No valid version tag found" 
  exit 1
fi
echo "Release tag '${GIT_TAG}' in branch '$(git branch --show-current)'"

case $ARCH in
  Linux)
    docker run --rm \
      -e ROOT_DIR=/data \
      -e DEBUG_CI="${DEBUG_CI}" \
      -w /data \
      -v `pwd`:/data \
      quay.io/pypa/manylinux2014_x86_64 /data/bindings/Python/pylibkriging/tools/build_wheels.sh
    ;;
  Darwin|MSYS_NT*|MINGW64_NT*)
    if [[ "$ARCH" != Darwin ]]; then
      # OpenBLAS / LAPACK from Miniconda (tools/windows/install.sh), as tools/windows/build.sh
      # does. setup.py runs CMake outside of bash: give it a Windows path (cygpath -m), the
      # MSYS path conversion does not apply. Without it, Armadillo finds no LAPACK.
      export EXTRA_SYSTEM_LIBRARY_PATH=$(cygpath -m "${HOME}/Miniconda3/Library/lib")
    fi
    if [[ "$ARCH" == Darwin ]]; then
      # Without a target, the compiler builds for the macOS of the runner, and pip refuses the wheel
      # on any older one. 11.0 is the first macOS on arm64 (and the target of numpy's wheels).
      export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-11.0}
      # Platform of the wheel: python.org's Python says "universal2", the build has one architecture.
      export _PYTHON_HOST_PLATFORM="macosx-${MACOSX_DEPLOYMENT_TARGET}-$(uname -m)"
    fi
    python3 ./bindings/Python/pylibkriging/setup.py bdist_wheel
    if [[ "$ARCH" == Darwin ]]; then
      python3 tools/release/check_macos_package.py --max-macos "${MACOSX_DEPLOYMENT_TARGET}" dist/*.whl
    fi
    # Temporarily disable tests to focus on build
    # pip install pylibkriging --no-index -f ./dist
    # pytest -s ./bindings/Python/pylibkriging/tests/
    ;;
  *)
    echo "Unknown OS [$ARCH]"
    exit 1
    ;;
esac  

















