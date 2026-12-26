#!/usr/bin/env bash
set -eo pipefail

if [[ "$DEBUG_CI" == "true" ]]; then
  set -x
fi

if [ "$MODE" != "Release" ]; then
  echo  "Release mode is required for packaging"
  exit 1
fi

# windows environment requires to load special tools
loadenv_sh="tools/${BUILD_NAME}/loadenv.sh"
if [ -e "$loadenv_sh" ]; then
  . "$loadenv_sh"
fi

ARCH=$(uname -s)
echo "Ready to release for $ARCH"

if [ -z "${GIT_TAG}" ]; then
  echo "No valid version tag found" 
  exit 1
fi
echo "Release tag '${GIT_TAG}' in branch '$(git branch --show-current)'"

PREFIX="${PWD}"/bindings/R/rlibkriging

TMP_DIR=${BUILD_DIR:-build}/tmp
[ -d "${TMP_DIR}" ] && rm -fr "${TMP_DIR}"
mkdir -p "${TMP_DIR}"

RVER=$(awk -F": " '/^Version:/ { print $2 }' "${PREFIX}"/DESCRIPTION)
 
# shorten tag to match R requirements: no '-' in the archive names.
# A release candidate keeps its label (v2.0.0-rc1 -> v2.0.0rc1, as the Python wheels),
# so that its archives are not named like the final release; anything else after
# the first '-' is removed.
GIT_TAG=$(printf '%s' "${GIT_TAG}" | sed -E 's/-(rc[0-9]+)$/\1/; s/-.*//')

case $ARCH in
  Linux)
    ARCHZ="${ARCH}-$(uname -m)"
    tar xzvf "${PREFIX}_${RVER}_R_$(uname -m)-pc-linux-gnu.tar.gz" -C "${TMP_DIR}"
    cp -a ${BUILD_DIR:-build}/installed/lib/libarmadillo.so.* "${TMP_DIR}"/rlibkriging/libs/ || echo "No armadillo shared lib to copy"
    cp -a ${BUILD_DIR:-build}/installed/lib/libKriging.so.* "${TMP_DIR}"/rlibkriging/libs/ || echo "No libKriging shared lib to copy"
    # Bundle the runtime libraries that a base R install does not provide
    # (OpenBLAS and its Fortran runtime, #387): R itself already brings
    # libblas / liblapack / libgomp / libstdc++. They are found next to
    # rlibkriging.so through a $ORIGIN RUNPATH (set on each bundled library
    # too, as RUNPATH is not transitive).
    LIBS_DIR="${TMP_DIR}"/rlibkriging/libs
    # OpenBLAS: always bundle the pthreads build when the runner has it (Debian
    # layout), whatever variant the system alternatives select: an OpenMP
    # build (libopenblaso) is the most deadlock-prone in forked R workers (#325)
    OPENBLAS_PTHREAD_DIR=/usr/lib/$(gcc -print-multiarch 2>/dev/null || echo "$(uname -m)-linux-gnu")/openblas-pthread
    ldd "${LIBS_DIR}"/rlibkriging.so | awk '/=> \// { print $3 }' | grep -E '/lib(openblas|gfortran|quadmath)[^/]*\.so' | while read -r lib; do
      name=$(basename "$lib")
      if [[ "$name" == libopenblas* && -e "${OPENBLAS_PTHREAD_DIR}/${name}" ]]; then
        lib="${OPENBLAS_PTHREAD_DIR}/${name}"
      fi
      echo "Bundling $lib as $name"
      cp -L "$lib" "${LIBS_DIR}/${name}"
    done
    for so in "${LIBS_DIR}"/*.so*; do
      patchelf --set-rpath '$ORIGIN' "$so"
    done
    if ldd "${LIBS_DIR}"/rlibkriging.so | grep -q "not found"; then
      echo "Unresolved libraries in rlibkriging.so:"
      ldd "${LIBS_DIR}"/rlibkriging.so | grep "not found"
      exit 1
    fi
    RELEASE_FILE=${PREFIX}_${GIT_TAG#v}_${ARCHZ}.tgz
    tar czvf "${RELEASE_FILE}" -C "${TMP_DIR}" .
    ;;
  Darwin)
    # The oldest macOS the archive is built for (MACOSX_DEPLOYMENT_TARGET), not the one of the runner
    if [ -z "${MACOSX_DEPLOYMENT_TARGET}" ]; then
      echo "MACOSX_DEPLOYMENT_TARGET is required, from the build of the library on"
      exit 1
    fi
    ARCHZ="macOS${MACOSX_DEPLOYMENT_TARGET}-$(uname -m)"
    tar xzvf "${PREFIX}_${RVER}.tgz" -C "${TMP_DIR}"
    LIBS_DIR="${TMP_DIR}"/rlibkriging/libs
    cp -a ${BUILD_DIR:-build}/installed/lib/libarmadillo.*.dylib "${LIBS_DIR}"/
    cp -a ${BUILD_DIR:-build}/installed/lib/libKriging.*.dylib "${LIBS_DIR}"/
    cp -a ${BUILD_DIR:-build}/installed/lib/liblbfgsb_cpp*.dylib "${LIBS_DIR}"/
    for lib in "${LIBS_DIR}"/*.dylib "${LIBS_DIR}"/rlibkriging.so; do
      [ -L "$lib" ] && continue
      # the libraries are next to rlibkriging.so (@loader_path): drop the paths of the build machine
      otool -l "$lib" | awk '/LC_RPATH/ { r=1 } r && $1 == "path" { print $2; r=0 }' | grep '^/' | while read -r rpath; do
        install_name_tool -delete_rpath "$rpath" "$lib"
      done || true
      otool -l "$lib" | grep -q "path @loader_path" || install_name_tool -add_rpath @loader_path "$lib"
      # libR through the link to the current version of R: the path of the R that built the package
      # (.../Versions/4.2-arm64/...) does not exist with another one
      otool -L "$lib" | awk '/R.framework\/Versions\// { print $1 }' | while read -r libr; do
        install_name_tool -change "$libr" "/Library/Frameworks/R.framework/Resources/lib/$(basename "$libr")" "$lib"
      done
      codesign --force --sign - "$lib"  # the edits invalidate the signature, required on arm64
    done
    RELEASE_FILE=${PREFIX}_${GIT_TAG#v}_${ARCHZ}.tgz
    tar czvf "${RELEASE_FILE}" -C "${TMP_DIR}" .
    python3 tools/release/check_macos_package.py --max-macos "${MACOSX_DEPLOYMENT_TARGET}" "${RELEASE_FILE}"
    ;;
  MSYS_NT*|MINGW64_NT*) # Windows
    ARCHZ="$(uname -s | awk -F- '{ print $1$2 }')-$(uname -m)" # remove trailing release
    unzip "${PREFIX}_${RVER}.zip" -d "${TMP_DIR}"
    cp -a ${BUILD_DIR:-build}/installed/bin/libarmadillo.dll "${TMP_DIR}"/rlibkriging/libs/x64/ || echo "Warning: no armadillo shared lib to copy"
    cp -a ${BUILD_DIR:-build}/installed/bin/libKriging.dll "${TMP_DIR}"/rlibkriging/libs/x64/ || echo "Warning: no libKriging shared lib to copy"
    for extralib in openblas.dll libomp.dll flangrti.dll flang.dll
    do
      cp "${HOME}"/Miniconda3/Library/bin/$extralib "${TMP_DIR}"/rlibkriging/libs/x64/ || echo "Warning: no $extralib lib to copy"
    done
    # RELEASE_FILE=${PREFIX}_${ARCHZ}_${GIT_TAG#v}.zip
    RELEASE_FILE="${PREFIX}_${GIT_TAG#v}.zip" # cannot rename for Windows
    (cd "${TMP_DIR}" && zip -FS -r "${RELEASE_FILE}" rlibkriging)
    ;;
  *)
    echo "Unknown OS [$ARCH]"
    exit 1
    ;;
esac

PACKAGE_DIR=R-package
[ -d "${PACKAGE_DIR}" ] && rm -fr "${PACKAGE_DIR}"
mkdir -p "${PACKAGE_DIR}"

mv "${RELEASE_FILE}" "${PACKAGE_DIR}"  