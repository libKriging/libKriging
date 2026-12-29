# pylibkriging — Python binding for libKriging

## Prerequisites

- Python ≥ 3.10 with pip (3.10 to 3.14 are tested)
- C++ compiler with C++17 support
- CMake ≥ 3.13
- Linear algebra library (BLAS/LAPACK, OpenBLAS, or MKL)

## Quick install from PyPI

```shell
pip3 install pylibkriging
```

Wheels are published for the usual platforms. Elsewhere, `pip` builds the
source distribution (sdist), which needs CMake (installed by `pip`), a C++17
compiler and a BLAS / LAPACK library (e.g. `sudo apt install liblapack-dev`
on Debian / Ubuntu); the build takes a few minutes.

## Build from source

### Clone

```shell
git clone --recurse-submodules https://github.com/libKriging/libKriging.git
cd libKriging
```

### Linux / macOS

```shell
ENABLE_PYTHON_BINDING=on tools/linux-macos/install.sh
ENABLE_PYTHON_BINDING=on tools/linux-macos/build.sh
ENABLE_PYTHON_BINDING=on tools/linux-macos/test.sh
```

Or build directly with CMake:

```shell
cmake -B build -DCMAKE_BUILD_TYPE=Release -DENABLE_PYTHON_BINDING=on .
cmake --build build --target install
```

### Windows

```shell
ENABLE_PYTHON_BINDING=on tools/windows/install.sh
ENABLE_PYTHON_BINDING=on tools/windows/build.sh
```

### Using `pip install` from source

This will download, compile, and install pylibkriging in one step:

```shell
pip3 install .
```

Or directly from GitHub:

```shell
pip3 install "git+https://github.com/libKriging/libKriging.git"
```

## Test

```shell
cd build
ctest --output-on-failure
```

Or with pytest:

```shell
cd bindings/Python/pylibkriging
python3 -m pytest tests/
```

## Usage

```python
import numpy as np
import pylibkriging as lk

X = [0.0, 0.25, 0.5, 0.75, 1.0]
f = lambda x: (1 - 1 / 2 * (np.sin(12 * x) / (1 + x) + 2 * np.cos(7 * x) * x ** 5 + 0.7))
y = [f(xi) for xi in X]

k = lk.Kriging(y, X, "gauss")
print(k.summary())

x = np.arange(0, 1, 1 / 99)
p = k.predict(x, True, False)
```

Full demo: [tests/pylibkriging_demo.py](pylibkriging/tests/pylibkriging_demo.py)

## scikit-learn compatible estimators

`pylibkriging.sklearn` exposes `KrigingRegressor`, `WarpKrigingRegressor`,
`MLPKrigingRegressor`, `NestedKrigingRegressor` and
`MultiOutputKrigingRegressor` (multi-output, `y` of shape `(n, q)`), implementing the
scikit-learn estimator API (`fit`/`predict`, `get_params`/`set_params`,
`clone`), so they drop into `Pipeline` and `GridSearchCV`. They need scikit-learn, an optional dependency:
`pip3 install pylibkriging[sklearn]`.

```python
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from pylibkriging.sklearn import KrigingRegressor

pipe = Pipeline([
    ("scale", StandardScaler()),
    ("krige", KrigingRegressor(kernel="matern5_2")),
]).fit(X_train, y_train)

pred, stdev = pipe.predict(X_test, return_std=True)
```

With several outputs (one column of `Y_train` per output, e.g. a curve per run):

```python
from pylibkriging.sklearn import MultiOutputKrigingRegressor

reg = MultiOutputKrigingRegressor(kernel="matern5_2", output_model="pca").fit(X_train, Y_train)
pred, stdev = reg.predict(X_test, return_std=True)  # both (m, q)
sims = reg.sample_y(X_test, n_samples=100)          # (m, q, 100)
# reg.model_ is the pylibkriging.MultiOutputKriging (joint covariance, update, save)
```

## CI

Tested in GitHub Actions (`main.yml`):

| Job name                    | OS           | Python |
|:----------------------------|:-------------|:-------|
| Linux Debug                 | Ubuntu 22.04 | 3.11   |
| Linux Debug without OpenMP  | Ubuntu 22.04 | 3.13   |
| Python (3.10) Linux         | Ubuntu 22.04 | 3.10   |
| Python (3.14) Linux         | Ubuntu 22.04 | 3.14   |
| macOS Debug                 | macOS latest | 3.12   |
| Python (3.10) Windows Debug | Windows      | 3.10   |
| Python (3.14) Windows Debug | Windows      | 3.14   |
