#!/usr/bin/env bash
set -eo pipefail

if [[ "$DEBUG_CI" == "true" ]]; then
  set -x
fi

BASEDIR=$(dirname "$0")
BASEDIR=$(cd "$BASEDIR" && pwd -P)
test -f "${BASEDIR}"/loadenv.sh && . "${BASEDIR}"/loadenv.sh 
. "${BASEDIR}"/../common/choco.sh

if [[ "${ENABLE_COVERAGE}" == "on" ]]; then
    echo "Coverage not supported for Windows"
    exit 1
fi

# Install Miniconda for all Windows builds
# This provides:
#   1. BLAS/LAPACK dependencies (openblas, liblapack) for C++ library compilation
#   2. Python environment for R bindings (via reticulate package)
#   3. pkg-config and other build tools
# Note: Miniconda is installed with /RegisterPython=0 flag (see install_conda.bat)
#       to prevent it from interfering with GitHub Actions setup-python for Python jobs
if [ ! -f "$HOME/Miniconda3/condabin/conda.bat" ]; then
  # --insecure option provides a workaround to:
  #   error setting certificate verify locations:  CAfile: /usr/ssl/certs/ca-bundle.crt CApath: none
  echo "Installing Miniconda (provides BLAS/LAPACK + Python environment)..."
  curl --insecure -s -o "${HOME}"/Downloads/Miniconda3-latest-Windows-x86_64.exe https://repo.anaconda.com/miniconda/Miniconda3-latest-Windows-x86_64.exe
  pushd "${HOME}"/Downloads
  "${BASEDIR}"/install_conda.bat
  popd
fi
# Skip conda self-update: the bundled Miniconda version works and updating
# can trigger PermissionError on Windows runners when DLLs are locked.

# https://anaconda.org/search?q=blas
# Install BLAS/LAPACK from conda-forge (easier than building from source on Windows)
# Clean conda trash and lock files before install to avoid PermissionError with locked DLLs.
find "$HOME/Miniconda3" -name "*.conda_trash" -delete 2>/dev/null || true
$HOME/Miniconda3/Scripts/conda.exe clean --all -y 2>/dev/null || true
# openblas/libopenblas pinned to 0.3.33: 0.3.34 (clang-cl, DYNAMIC_ARCH,
# NO_AVX512 build, i.e. conda-forge's) overflows the stack in
# dgemm_kernel_ZEN/HASWELL on AMD Zen 4/5 hosts exposing AVX-512 -- e.g. the
# AMD EPYC 9V74 GitHub windows-latest runners, where it segfaulted ~1 VM in 4
# since 2026-07-18. Since this DLL also ships in the Python wheel and the R
# release, the pin protects users too. Upstream: OpenMathLib/OpenBLAS#6013,
# #6021. Lift once a fixed release reaches conda-forge.
$HOME/Miniconda3/Scripts/conda.exe install -y --quiet -n base -c conda-forge "openblas=0.3.33" "libopenblas=0.3.33" liblapack pkg-config # hdf5

# https://chocolatey.org/docs/commands-install
# required to compile fortran part
choco_install mingw
choco_install make --version 4.3

if [[ "$ENABLE_PYTHON_BINDING" == "on" ]]; then
  # Check if python is available (it could be a python wrapper given by Windows)
  if ( ! python -V | grep "Python 3." &>/dev/null ); then
    echo "#########################################################"
    echo "Missing Python interpreter"
    echo "Go to https://www.python.org/downloads and install it"
    echo 'or `choco install -y --no-progress python3 --version 3.9`'
    echo "Don't forget to add python executable in PATH"
    echo "#########################################################"
    exit 1
  fi

  # Verify which Python is being used (should be from GitHub Actions setup-python, not conda)
  echo "=== Python Configuration ==="
  echo "Python executable: $(which python)"
  python -V
  echo "Python path: $(python -c 'import sys; print(sys.executable)')"
  echo "==========================="
  # ** Install python tools **
  
  ## Using Chocolatey (by default only includes Python2)
  # should be installed using choco in CI workflow
  
  # ** Install PIP if not yet available **   
  if ( ! python -m pip --version 2>/dev/null ); then
    ## Using miniconda3
    # https://anaconda.org/search?q=pip
    #$HOME/Miniconda3/condabin/conda.bat install -y -n base -c conda-forge pip openssl
    # error like: https://stackoverflow.com/questions/45954528/pip-is-configured-with-locations-that-require-tls-ssl-however-the-ssl-module-in

    ## Using Chocolatey
    #choco install --no-progress -y pip
    #python3 -m pip install --progress-bar off pip --upgrade

    ## By 'hand'
    curl -s https://bootstrap.pypa.io/get-pip.py -o get-pip.py # curl already available with Chocolatey
    python3 get-pip.py
  fi
  
  # ** Install required Python libs ** 
  python -m pip install --progress-bar off pip --upgrade
  python -m pip install --progress-bar off -r bindings/Python/pylibkriging/requirements.txt --upgrade
  python -m pip install --progress-bar off -r bindings/Python/pylibkriging/dev-requirements.txt --upgrade
  if [[ "$INSTALL_PYTHON_OPTIONAL" == "on" ]]; then
    # scikit-learn, pandas: the pylibkriging.sklearn tests are skipped without them
    python -m pip install --progress-bar off --prefer-binary -r bindings/Python/pylibkriging/optional-test-requirements.txt
    python -c "import sklearn, pandas; print('scikit-learn', sklearn.__version__, '/ pandas', pandas.__version__)"
  fi
fi
