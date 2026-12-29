#!/usr/bin/env bash
# Rebuild the environment of bench/duqling on Ubuntu 24.04 (or a close Debian/Ubuntu).
# Usage, from the repository root:  bash bench/duqling/setup.sh [RLIB_DIR]
# Installs into RLIB_DIR (default: bench/duqling/.Rlib, git-ignored by bench/duqling/.gitignore):
#   - duqling (knrumsey/duqling, pinned commit, the paper's protocol and reference results)
#   - tictoc: a local shim (tic/toc only) when the real package is not installable
#   - RobustGaSP 0.6.8 (cran/RobustGaSP mirror, pinned) for timing_rgasp.R
# and builds rlibkriging from this checkout into bindings/R/Rlibs.
# On a machine with CRAN access, install.packages(c("tictoc","RobustGaSP")) and
# remotes::install_github("knrumsey/duqling@<commit>") do the same.
set -euo pipefail

ROOT=$(git rev-parse --show-toplevel)
HERE="$ROOT/bench/duqling"
RLIB=${1:-"$HERE/.Rlib"}
SRC="$HERE/.src"
DUQLING_COMMIT=8919b80d01d86dbb2c268292802406cf91dc40bc
ROBUSTGASP_COMMIT=d9d2eee71af31081cee6cfceef43dd5fec44ba4e
mkdir -p "$RLIB" "$SRC"

# 1. R and the CRAN packages available as Debian packages
if ! command -v Rscript >/dev/null; then
  sudo_cmd=""; [ "$(id -u)" -ne 0 ] && sudo_cmd="sudo"
  $sudo_cmd apt-get update
  DEBIAN_FRONTEND=noninteractive $sudo_cmd apt-get install -y r-base-core r-base-dev \
    r-cran-rcpp r-cran-rcpparmadillo r-cran-lhs r-cran-ggplot2 r-cran-nloptr r-cran-rcppeigen cmake ninja-build
fi

fetch() {  # repo commit dir
  if [ ! -d "$SRC/$3" ]; then git clone -q "https://github.com/$1.git" "$SRC/$3"; fi
  git -C "$SRC/$3" fetch -q --depth 1 origin "$2" 2>/dev/null || true
  git -C "$SRC/$3" checkout -q "$2"
}

# 2. tictoc (real package if installable, else the shim)
if ! R_LIBS="$RLIB" Rscript -e 'quit(status = !requireNamespace("tictoc", quietly = TRUE))'; then
  R_LIBS="$RLIB" Rscript -e 'try(install.packages("tictoc", lib = commandArgs(TRUE)[1], repos = "https://cloud.r-project.org"), silent = TRUE)' "$RLIB" || true
  R_LIBS="$RLIB" Rscript -e 'quit(status = !requireNamespace("tictoc", quietly = TRUE))' \
    || R CMD INSTALL -l "$RLIB" "$HERE/tools/tictoc-shim"
fi

# 3. duqling and RobustGaSP, pinned
fetch knrumsey/duqling "$DUQLING_COMMIT" duqling
R_LIBS="$RLIB" R CMD INSTALL -l "$RLIB" "$SRC/duqling"
fetch cran/RobustGaSP "$ROBUSTGASP_COMMIT" RobustGaSP
R_LIBS="$RLIB" R CMD INSTALL -l "$RLIB" "$SRC/RobustGaSP"

# 4. rlibkriging from this checkout (static libKriging built with R's compilers)
cd "$ROOT"
git submodule update --init --recursive
CC=$(R CMD config CC) CXX=$(R CMD config CXX) cmake -B build-r -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_SHARED_LIBS=off -DSTATIC_LIB=on -DCMAKE_INSTALL_PREFIX="$ROOT/build-r/installed" \
  -DENABLE_PYTHON_BINDING=OFF -DENABLE_OCTAVE_BINDING=OFF -DENABLE_MATLAB_BINDING=OFF -DBUILD_TESTING=OFF .
cmake --build build-r --target install
cd bindings/R
mkdir -p Rlibs && date > Rlibs/.prepared   # skip install.R (needs CRAN); Rcpp/RcppArmadillo come from apt
LIBKRIGING_PATH="$ROOT/build-r/installed" MAKE_SHARED_LIBS=off STATIC_LIB=on make build

echo
echo "Done. Use:  export R_LIBS=$RLIB:$ROOT/bindings/R/Rlibs"
