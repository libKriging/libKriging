<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/libKriging/.github/main/logo/libkriging-dark.svg">
  <img alt="libKriging" src="https://raw.githubusercontent.com/libKriging/.github/main/logo/libkriging.svg" height="120">
</picture>

[![Build and tests](https://github.com/libKriging/libKriging/actions/workflows/main.yml/badge.svg)](https://github.com/libKriging/libKriging/actions/workflows/main.yml)
[![Code Analysis](https://github.com/libKriging/libKriging/actions/workflows/analysis.yml/badge.svg)](https://github.com/libKriging/libKriging/actions/workflows/analysis.yml)
[![Coverage Status](https://coveralls.io/repos/github/libKriging/libKriging/badge.svg?branch=master)](https://coveralls.io/github/libKriging/libKriging?branch=master)
[![License](https://img.shields.io/badge/license-Apache%202-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI version](https://img.shields.io/pypi/v/pylibkriging.svg)](https://pypi.org/project/pylibkriging/)
[![CRAN version](https://www.r-pkg.org/badges/version/rlibkriging)](https://cran.r-project.org/package=rlibkriging)


'libKriging' is a C++ library that provides most standard Kriging / Gaussian process features (fit, prediction, simulation, update) and many warping of input (affine, boxcox, kumaraswamy, neural_mono, knots, mlp, mlp_joint, categorical, ordinal).
It also supports large designs (n up to ~10^5-10^6) through the `NestedKriging` divide-and-conquer class (PoE/gPoE/BCM/rBCM and the optimal nested-kriging aggregation) and the Vecchia (`method="vecchia(m)"`, with local prediction) and Nystrom low-rank (`method="nystrom(k)"`) approximations of the log-likelihood fit (neither ever builds the exact O(n^3) factorization; the exact / Vecchia / Nystrom method is explicit at every step: `fit` / `predict` / `simulate` / `logLikelihood` take `method="exact"` (default), `"vecchia"` or `"nystrom"`, see [bindings/README.md](bindings/README.md)), or by fitting on a k-means reduced design (`subsetOfData`).
It targets to provide a fast, robust and easy to use implementation of Kriging / Gaussian process regression for industrial applications of Machine Learning, Design of Experiments, Bayesian Optimization, etc.


'libKriging' relies on Armadillo linear algebra library (Apache 2 license) by Conrad Sanderson, and 'lbfgsb_cpp' which is a C++ port around by Pascal Have of 'lbfgsb' library (BSD-3 license) by Ciyou Zhu, Richard Byrd, Jorge Nocedal and Jose Luis Morales used for hyperparameters optimization.


Many bindings are available to use 'libKriging' from Python, R, Octave, Matlab and Julia. See [Installation from pre-built packages](#installation-from-pre-built-packages) for more details.

**Upgrading from 1.x?** Version 2.0 changes defaults (e.g. `optim="BFGS4"` for `Kriging` and `MLPKriging`), fitted results and some APIs (thread settings in `Parallel`, `method=` instead of the `LLVecchia` / `LLNystrom` objectives, ...): see the migration guide [docs/Migration-2.0.md](docs/Migration-2.0.md) and the *Breaking changes* of [CHANGELOG.md](CHANGELOG.md).


## Features

- **Models**: `Kriging` (`noise_model`: `none`, `nugget`, `heterogeneous`), `WarpKriging` (input warping), `MLPKriging` (MLP feature mapping), and `NestedKriging` for large designs.
- **Covariance kernels**: `gauss`, `exp`, `matern3_2`, `matern5_2`.
- **Fit objectives**: log-likelihood (`LL`), leave-one-out (`LOO`), log-marginal-posterior (`LMP`), computed exactly (`method="exact"`, default) or, for `LL`, with the scalable approximations `method="vecchia(m)"` (Vecchia) and `method="nystrom(k)"` (Nystrom low-rank).
- **Input warpings** (`WarpKriging`, one per input column): affine, boxcox, kumaraswamy, neural_mono, knots, mlp, categorical, ordinal; `mlp_joint` (a joint feature map over all inputs) through `MLPKriging`.
- **Large designs**: `NestedKriging`, the `vecchia(m)` and `nystrom(k)` fit methods, and `subsetOfData` (k-means pre-fit row selection); see [docs/math/Scalability.md](docs/math/Scalability.md).
- **Matrix-free fit and prediction**: `method="cg"` (conjugate gradient, stochastic log-determinant), on the CPU or on a GPU (CUDA, HIP/ROCm; SYCL and Metal) when libKriging is compiled with one — see [CPU or GPU](#cpu-or-gpu).
- **Operations**: fit, predict, simulate, update, save/load, and cross-language model exchange.
- **Bindings**: Python, R, Octave, Matlab, Julia — see [bindings/README.md](bindings/README.md) for the full method reference.
- **Python**: scikit-learn compatible estimators (`pylibkriging.sklearn`) for all four Kriging classes, usable in `Pipeline`/`GridSearchCV`.


Table of contents

- [Features](#features)
- [Installation from pre-built packages](#installation-from-pre-built-packages)
  - [pylibkriging for Python](#pylibkriging-for-python)
  - [rlibkriging  for R](#rlibkriging--for-r)
  - [mlibkriging for Octave and MATLAB](#mlibkriging-for-octave-and-matlab)
  - [JLibKriging for Julia](#jlibkriging-for-julia)
  - [Expected demo results](#expected-demo-results)
  - [Tested installation](#tested-installation)
  - [CPU or GPU](#cpu-or-gpu)
- [Compilation](#compilation)
  - [Requirements (more details)](#requirements-more-details)
  - [Get the code](#get-the-code)
  - [Helper scripts for CI](#helper-scripts-for-ci)
  - [Compilation and tests *manually*](#compilation-and-tests-manually)
    - [Preamble](#preamble)
    - [Compilation for Linux and macOS](#compilation-for-linux-and-macos)
    - [Compilation for Windows 64bits with Visual Studio](#compilation-for-windows-64bits-with-visual-studio)
    - [Compilation for Linux/Mac/Windows using R toolchain](#compilation-for-linuxmacwindows-using-r-toolchain)
  - [Deployment](#deployment)
    - [For Linux and macOS](#for-linux-and-macos)
    - [For Windows 64bits with Visual Studio](#for-windows-64bits-with-visual-studio)
  - [Assisted compilation and installation](#assisted-compilation-and-installation)
    - [Using `pip install` from GitHub](#using-pip-install-from-github)
- [Documentation](#documentation)
- [License](#license)
- [How to cite](#how-to-cite)

If you want to contribute read [Contribution guide](CONTRIBUTING.md).

# Installation from pre-built packages

For the most common target {Python, R, Octave, Matlab, Julia} x {Linux, macOS, Windows} x { x86-64, ARM }, you can
use [released binaries](https://github.com/libKriging/libKriging/releases), or R CRAN or Python PyPI.

## [pylibkriging](https://pypi.org/project/pylibkriging/) for Python

```shell
pip3 install pylibkriging
```

or for the wheels attached to a release (pick the one matching your OS and Python version on https://github.com/libKriging/libKriging/releases)

```shell
pip3 install https://github.com/libKriging/libKriging/releases/download/v2.0.0/pylibkriging-2.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```

**Usage example [here](bindings/Python/pylibkriging/tests/pylibkriging_demo.py)**

<details>
<summary>👆The sample code below should give you a taste. Please refer to the reference file linked above for a CI certified example.</summary>

```python
import numpy as np

X = [0.0, 0.25, 0.5, 0.75, 1.0]
f = lambda x: (1 - 1 / 2 * (np.sin(12 * x) / (1 + x) + 2 * np.cos(7 * x) * x ** 5 + 0.7))
y = [f(xi) for xi in X]

import pylibkriging as lk

k_py = lk.Kriging(y, X, "gauss")
print(k_py.summary())
# you can also check logLikelihood using:
# def ll(t): return k_py.logLikelihoodFun(t,False,False)[0]
# t = np.arange(0,1,1/99); pyplot.figure(1); pyplot.plot(t, [ll(ti) for ti in t]); pyplot.show()

x = np.arange(0, 1, 1 / 99)
p = k_py.predict(x, True, False)
p = {"mean": p[0], "stdev": p[1], "cov": p[2]}  # This should be done by predict

import matplotlib.pyplot as pyplot

pyplot.figure(1)
pyplot.plot(x, [f(xi) for xi in x])
pyplot.scatter(X, [f(xi) for xi in X])

pyplot.plot(x, p['mean'], color='blue')
pyplot.fill(np.concatenate((x, np.flip(x))),
            np.concatenate((p['mean'] - 2 * p['stdev'], np.flip(p['mean'] + 2 * p['stdev']))), color='blue',
            alpha=0.2)
pyplot.show()

s = k_py.simulate(10, 123, x)

pyplot.figure(2)
pyplot.plot(x, [f(xi) for xi in x])
pyplot.scatter(X, [f(xi) for xi in X])
for i in range(10):
    pyplot.plot(x, s[:, i], color='blue', alpha=0.2)
pyplot.show()
```

</details>

<details>
  <summary>Note for older versions (&lt; 0.5)</summary>
NB: On Windows, it should require [extra DLL](https://github.com/libKriging/libKriging/releases/download/v0.4.2/extra_dlls_for_python_on_windows.zip) not (yet) embedded in the python package.
To load them into Python's search PATH, use:
```python
import os
os.environ['PATH'] = 'c:\\Users\\User\\Path\\to\\dlls' + os.pathsep + os.environ['PATH']
import pylibkriging as lk
```
</details>

## [rlibkriging](https://github.com/libKriging/rlibkriging/)  for R

From R:
```r
install.packages('rlibkriging')
```

Or using the archive attached to a [libKriging release](https://github.com/libKriging/libKriging/releases)

```R
# in R (pick the archive matching your OS on the releases page)
install.packages("https://github.com/libKriging/libKriging/releases/download/v2.0.0/rlibkriging_2.0.0_Linux-x86_64.tgz", repos=NULL)
```

The Linux binary archives up to v1.2.2 need OpenBLAS at runtime: if `library(rlibkriging)` fails
with `libopenblas.so.0: cannot open shared object file`, install it
(`sudo apt install libopenblas0` on Debian/Ubuntu, `sudo dnf install openblas` on Fedora/RHEL).
Later archives bundle it.

**Usage example [here](bindings/R/rlibkriging/tests/testthat/test-rlibkriging-demo.R)**

<details>
<summary>👆The sample code below should give you a taste. Please refer to the reference file linked above for a CI certified example.</summary>

```R
X <- as.matrix(c(0.0, 0.25, 0.5, 0.75, 1.0))
f <- function(x) 1 - 1 / 2 * (sin(12 * x) / (1 + x) + 2 * cos(7 * x) * x^5 + 0.7)
y <- f(X)

library(rlibkriging)
k_R <- Kriging(y, X, "gauss")
print(k_R)
# you can also check logLikelihood using:
# ll = function(t) logLikelihoodFun(k_R,t)$logLikelihood; plot(ll)
x <- as.matrix(seq(0, 1, , 100))
p <- predict(k_R, x, TRUE, FALSE)

plot(f)
points(X, y)
lines(x, p$mean, col = 'blue')
polygon(c(x, rev(x)), c(p$mean - 2 * p$stdev, rev(p$mean + 2 * p$stdev)), border = NA, col = rgb(0, 0, 1, 0.2))

s <- simulate(k_R,nsim = 10, seed = 123, x=x)

plot(f)
points(X,y)
matplot(x,s,col=rgb(0,0,1,0.2),type='l',lty=1,add=T)
```

</details>

## mlibkriging for Octave and MATLAB

The `mLibKriging_*.tgz` archives of the [libKriging releases](https://github.com/libKriging/libKriging/releases)
are built for Octave: their MEX file does not load in MATLAB. For MATLAB, use the
`mLibKriging_<version>_Linux-x86_64_MATLAB-<release>.tgz` archive (Linux only, built with the MATLAB release named
in the file, for that release and later ones), published from the release following v1.2.2 on; no release up to
v1.2.2 has one. On Windows and macOS, or with an older MATLAB, build from source with
`-DENABLE_MATLAB_BINDING=ON` (exclusive with `ENABLE_OCTAVE_BINDING=ON`, see
[docs/dev/AllCMakeOptions.md](docs/dev/AllCMakeOptions.md)).

From 2.0.0 on, the Linux archive works with Octave 6 to 11 (glibc ≥ 2.35: Ubuntu ≥ 22.04,
Debian ≥ 12), and the macOS archive (Apple Silicon) with Octave 9 to 11, on macOS 11 and later. The Windows archive only works with
the major version of Octave it was built with (Octave 9).

Download and uncompress the archive from [libKriging releases](https://github.com/libKriging/libKriging/releases)

```shell
# example (see the releases page for the latest version and your platform)
VERSION=2.0.0
curl -LO https://github.com/libKriging/libKriging/releases/download/v${VERSION}/mLibKriging_${VERSION}_Linux-x86_64.tgz
```

Then

```shell
octave --path /path/to/mLibKriging/installation
```

or inside Octave or Matlab

```matlab
addpath("path/to/mLibKriging")
```

**Usage example [here](bindings/Octave/mlibkriging/tests/mLibKriging_demo.m)**

<details>
<summary>👆The sample code below should give you a taste. Please refer to the reference file linked above for a CI certified example.</summary>

```matlab
X = [0.0;0.25;0.5;0.75;1.0];
f = @(x) 1-1/2.*(sin(12*x)./(1+x)+2*cos(7.*x).*x.^5+0.7)
y = f(X);
k_m = Kriging(y, X, "gauss");
disp(k_m.summary());
% you can also check logLikelihood using:
% function llt = ll (tt) global k_m; llt=k_m.logLikelihoodFun(tt); endfunction; t=0:(1/99):1; plot(t,arrayfun(@ll,t))
x = reshape(0:(1/99):1,100,1);
[p_mean, p_stdev] = k_m.predict(x, true, false);

h = figure(1)
hold on;
plot(x,f(x));
scatter(X,f(X));
plot(x,p_mean,'b')
poly = fill([x; flip(x)], [(p_mean-2*p_stdev); flip(p_mean+2*p_stdev)],'b');
set( poly, 'facealpha', 0.2);
hold off;

s = k_m.simulate(int32(10), int32(123), x, false);   % (nsim, seed, X, will_update)

h = figure(2)
hold on;
plot(x,f(x));
scatter(X,f(X));
for i=1:10
   plot(x,s(:,i),'b');
end
hold off;
```

</details>

## JLibKriging for Julia

The installable Julia package is [JLibKriging.jl](https://github.com/libKriging/JLibKriging.jl). Like
`rlibkriging` for R, it builds libKriging from source at install time (a few minutes). It needs a C++17
compiler (on Windows: MinGW-w64, with `gcc` and `mingw32-make` in the `PATH`); CMake and BLAS/LAPACK are provided.
It is installed from its URL (it is not in Julia's General registry):

```julia
import Pkg
Pkg.add(url="https://github.com/libKriging/JLibKriging.jl", rev="v2.0.0")
```

Without `rev`, the package follows libKriging `master`. See the
[README of JLibKriging.jl](https://github.com/libKriging/JLibKriging.jl#installation) to update it or to declare it in
the `Project.toml` of a project.

```julia
using JLibKriging

X = reshape([0.0, 0.25, 0.5, 0.75, 1.0], :, 1)
f(x) = 1 - 1/2 * (sin(12*x) / (1+x) + 2*cos(7*x) * x^5 + 0.7)
y = f.(X[:, 1])

k = Kriging(y, X, "gauss")
println(JLibKriging.summary(k))

x = reshape(collect(0:0.01:1), :, 1)
p = predict(k, x; return_stdev=true, return_cov=false)
println("Predicted mean: ", p.mean[1:5])
println("Predicted stdev: ", p.stdev[1:5])

s = simulate(k, 10, 123, x)
println("Simulation size: ", size(s))
```

The Julia binding itself lives in this repository (`bindings/Julia/jlibkriging`, module `jlibkriging`);
JLibKriging.jl packages it. To work on the binding, build libKriging with `-DENABLE_JULIA_BINDING=ON` and
`Pkg.develop` it, see [bindings/Julia/README.md](bindings/Julia/README.md).

**Usage example [here](bindings/Julia/jlibkriging/tests/jlibkriging_demo.jl)**

## Expected demo results

Using the previous linked examples (in Python, R, Octave, Matlab or Julia), you should obtain the following results

`predict` plot                               |  `simulate` plot
:-------------------------------------------:|:---------------------------------------------:
![](docs/images/pylibkriging_demo_plot1.png) | ![](docs/images/pylibkriging_demo_plot2.png)

## Tested installation

Continuous integration (`main.yml`, libKriging 2.0) builds and tests each binding on the following platforms:

<!-- ✔ ⌛️ ✘ -->

|        | Linux (Ubuntu 22.04)                        | macOS (latest runner)                       | Windows (latest runner)                     |
|:-------|:--------------------------------------------|:--------------------------------------------|:--------------------------------------------|
| Python | <span style="color:green">✔</span> 3.10, 3.11, 3.13, 3.14 | <span style="color:green">✔</span> 3.12 | <span style="color:green">✔</span> 3.10, 3.14 |
| R      | <span style="color:green">✔</span> latest release | <span style="color:green">✔</span> latest release | <span style="color:green">✔</span> latest release |
| Octave | <span style="color:green">✔</span> distribution package (6.x) | <span style="color:green">✔</span> Homebrew (latest) | <span style="color:green">✔</span> 9.2 |
| Matlab | <span style="color:green">✔</span> R2024b | <span style="color:orange"><b>?</b></span> no CI | <span style="color:orange"><b>?</b></span> no CI |
| Julia  | <span style="color:green">✔</span> 1.x (latest stable) | <span style="color:green">✔</span> 1.x (latest stable) | <span style="color:green">✔</span> 1.x (latest stable) |

* <span style="color:orange"><b>?</b></span> : requires manual verification. The Matlab job runs on Linux only, through the
  `matlab-actions` GitHub actions (licensed for public repositories, no token); Matlab ≥ R2021 on macOS / Windows
  is supported by the code but not checked on each change.

* Pre-built Python wheels: Linux x86-64, macOS (Apple Silicon; macOS ≥ 11) and Windows
  (x86-64) for Python 3.10 to 3.14
  (releases up to v1.2.2: Python 3.9 to 3.12, plus 3.7 on Windows). Pre-built Octave packages: Linux x86-64, macOS ARM and Windows
  (MinGW-64); pre-built Matlab package: Linux x86-64 (built with R2024b), since 2.0.0. See [the releases page](https://github.com/libKriging/libKriging/releases).

* Julia ≥ 1.10 is required.

## CPU or GPU

The default build and the binary packages (PyPI wheels, CRAN, release archives) are **CPU only**. GPU support is a
separate "`-gpu`" variant, compiled on your machine with every GPU backend found there (CUDA; HIP/ROCm; SYCL and
Metal), a plain CPU build when there is none:

| Binding | CPU (default packages) | GPU (compiled on your machine) |
|:--|:--|:--|
| Python | `pip install pylibkriging` | `pip install pylibkriging-gpu` |
| R | `install.packages('rlibkriging')` | `tools/install-gpu.sh r` |
| Octave / MATLAB | release archive `mLibKriging_<version>_<platform>` | `tools/install-gpu.sh octave` (or `matlab`) |
| Julia | [JLibKriging.jl](https://github.com/libKriging/JLibKriging.jl) | `tools/install-gpu.sh julia` |
| C++ | release archive | `tools/install-gpu.sh` (then `find_package(libKriging CONFIG)`) |

`tools/install-gpu.sh` runs from the `libKriging-gpu_<version>_src.tar.gz` asset of each
[release](https://github.com/libKriging/libKriging/releases) (the sources with their submodules) or from a clone with
submodules (`--help` for options). Both GPU routes need a C++17 compiler, CMake, BLAS/LAPACK and the GPU toolkit (e.g.
the CUDA toolkit with `nvcc`); the two Python variants install the same `pylibkriging` module: install one or the
other. A CUDA build has no load-time dependency on the CUDA toolkit and runs the CPU path without a GPU.

Only the CG method (`method="cg(rank)"`) uses the GPU. The `Gpu` settings report and switch it at run time
in every binding (`Gpu.active_backend()`, `Gpu.set_enabled(false)`; R `gpu_active_backend()`). Build options: `-DENABLE_GPU_CG=AUTO` (detect every backend) or
`-DENABLE_<CUDA|HIP|SYCL|METAL>_CG=ON`, see [GPU backends](docs/dev/AllCMakeOptions.md#gpu-backends).

# Compilation

## Requirements ([more details](docs/dev/envs/Requirements.md))

* CMake ≥ 3.13

* C++ Compiler with C++17 support

* Linear algebra packages providing Blas and Lapack functions.

  You can use standard Blas and Lapack, OpenBlas or MKL.

* Python ≥ 3.10 (optional)

* Octave ≥ 6.0 (optional)

* Matlab ≥ R2021 (optional)

* R ≥ 4.0 (optional)

* Julia ≥ 1.10 (optional)

## Get the code

Just clone it with its submodules:

```
git clone --recurse-submodules https://github.com/libKriging/libKriging.git
```

## Helper scripts for CI

Note: calling these scripts "by hand" should produce the same results as following "Compilation and unit tests"
instructions (and it should be also easier).
They use the preset of options also used in CI workflow.

To configure it, you can define following environment variables ([more details](docs/dev/AllCMakeOptions.md)):

| Variable name          | Default value | Useful values                      | Comment                                         |
|:-----------------------|:--------------|:-----------------------------------|:------------------------------------------------|
|`MODE`                  | `Debug`       | `Debug`, `Release`                 |                                                 |
|`ENABLE_OCTAVE_BINDING` | `AUTO`        | `ON`, `OFF`, `AUTO` (if available) | Exclusive with Matlab binding build             |
|`ENABLE_MATLAB_BINDING` | `AUTO`        | `ON`, `OFF`, `AUTO` (if available) | Exclusive with Octave binding build             |
|`ENABLE_PYTHON_BINDING` | `AUTO`        | `ON`, `OFF`, `AUTO` (if available) |                                                 |
|`ENABLE_JULIA_BINDING`  | `OFF`         | `ON`, `OFF`                        | Requires Julia ≥ 1.10                           |

Then choose your `BUILD_NAME` using the following rule (stops a rule matches)

| `BUILD_NAME`     | when you want to build         | available bindings             |
|:-----------------|:-------------------------------|:-------------------------------|
| `r-windows`      | a R binding for windows        | C++, rlibkriging               | 
| `r-linux-macos`  | a R binding for Linux or macOS | C++, rlibkriging               |  
| `octave-windows` | an Octave for windows          | C++, mlibkriging               | 
| `windows`        | for windows                    | C++, mlibkriging, pylibkriging |
| `linux-macos`    | for Linux or macOS             | C++, mlibkriging, pylibkriging |

Then:

* Go into `libKriging` root directory
    ```shell
    cd libKriging
    ```
* Prepare your environment (Once, for your first compilation)
    ```shell
    tools/${BUILD_NAME}/install.sh
    ```
* Build
  ```shell
  tools/${BUILD_NAME}/build.sh
  ```
  NB: It will create a `build` directory.

* Test
  ```shell
  tools/${BUILD_NAME}/test.sh
  ```

## Compilation and tests *manually*

### Preamble

We assume that:

* [libKriging](https://github.com/libKriging/libKriging.git) code is available locally in directory *`${LIBKRIGING}`*
  (could be a relative path like `..`)
* you have built a fresh new directory *`${BUILD}`*
  (should be an absolute path)
* following commands are executed in *`${BUILD}`* directory

PS: *`${NAME}`* syntax represents a word or an absolute path of your choice

Select your compilation *`${MODE}`* between:

* `Release` : produce an optimized code
* `Debug` (default) : produce a debug code
* `Coverage` : for code coverage analysis (not yet tested with Windows)

Following commands are made for Unix shell. To use them with Windows use [git-bash](https://gitforwindows.org)
or [Mingw](http://www.mingw.org) environments.

### Compilation for Linux and macOS

<details>
<summary>👆 expand the details</summary>

* Configure
    ```shell
    cmake -DCMAKE_BUILD_TYPE=${MODE} ${LIBKRIGING}
    ```
* Build
    ```shell
    cmake --build .
    ```
* Run tests
    ```shell
    ctest
    ```
* Build documentation (requires doxygen)
    ```shell
    cmake --build . --target doc
    ```
* if you have selected `MODE=Coverage` mode, you can generate code coverage analysis over all tests using
    ```shell
    cmake --build . --target coverage --config Coverage
    ```
  or
    ```shell
    cmake --build . --target coverage-report --config Coverage
    ```
  to produce a html report located in `${BUILD}/coverage/index.html`

</details>

### Compilation for Windows 64bits with Visual Studio

<details>
<summary>👆 expand the details</summary>

* Configure
    ```shell
    cmake -DCMAKE_GENERATOR_PLATFORM=x64 -DEXTRA_SYSTEM_LIBRARY_PATH=${EXTRA_SYSTEM_LIBRARY_PATH} ${LIBKRIGING}
    ```
  where `EXTRA_SYSTEM_LIBRARY_PATH` is an extra path where libraries (e.g. OpenBLAS) can be found.
* Build
    ```shell
    cmake --build . --target ALL_BUILD --config ${MODE}
    ```
* Run tests
    ```shell
    export PATH=${BUILD}/src/lib/${MODE}:$PATH
    ctest -C ${MODE}
    ```

</details>

### Compilation for Linux/Mac/Windows using R toolchain

<details>
<summary>👆 expand the details</summary>

With this method, you need [R](https://cran.r-project.org) (
and [R-tools](https://cran.r-project.org/bin/windows/Rtools/) if you are on Windows).

We assume you have previous requirements and also `make` command available in your `PATH`.

* Configure
    ```shell
    CC=$(R CMD config CC) CXX=$(R CMD config CXX) cmake -G "Unix Makefiles" -DCMAKE_BUILD_TYPE=${MODE} ${LIBKRIGING}
    ```
* Build
    ```shell
    cmake --build .
    ```
* Run tests
    ```shell
    ctest
    ```

</details>

## Deployment

To deploy libKriging as an installed library, you have to add `-DCMAKE_INSTALL_PREFIX:PATH=${INSTALL_PREFIX}` option to
first `cmake` configuration command.

If `CMAKE_INSTALL_PREFIX` variable is not set with CMake, default installation directory is `${BUILD}/installed`.

### For Linux and macOS

<details>
<summary>👆 expand the details</summary>

```shell
cmake -DCMAKE_BUILD_TYPE=${MODE} -DCMAKE_INSTALL_PREFIX:PATH=${INSTALL_PREFIX} ${LIBKRIGING}
```

and then

```shell
cmake --build . --target install
```

aka with classical makefiles

```shell
make install
```

</details>

### For Windows 64bits with Visual Studio

<details>
<summary>👆 expand the details</summary>

```shell
cmake -DCMAKE_GENERATOR_PLATFORM=x64 -DEXTRA_SYSTEM_LIBRARY_PATH=${EXTRA_SYSTEM_LIBRARY_PATH} -DCMAKE_INSTALL_PREFIX:PATH=${INSTALL_PREFIX} ${LIBKRIGING} 
```

and then

```shell
cmake --build . --target install --config ${MODE}
```

</details>

## Assisted compilation and installation

### Using `pip install` from GitHub

You don't need to download libKriging. `pip install` will do everything. To do that, you need
the [Compilation requirements](#requirements-more-details).

```shell
python3 -m pip install "git+https://github.com/libKriging/libKriging.git"
```

will download, compile and install pylibkriging from *master* branch.

<details>
<summary>Example of build process output (~2mn)</summary>

```
Collecting git+https://github.com/libKriging/libKriging.git
  Cloning https://github.com/libKriging/libKriging.git to /private/var/folders/g0/56fnffpn6tjd5kplh140ysrh0000gn/T/pip-req-build-2xhzyw9g
  Running command git clone --filter=blob:none -q https://github.com/libKriging/libKriging.git /private/var/folders/g0/56fnffpn6tjd5kplh140ysrh0000gn/T/pip-req-build-2xhzyw9g
  Resolved https://github.com/libKriging/libKriging.git to commit 1a86dd69cf1f60b6dcd2b5e5b876cafc97d616e9
  Running command git submodule update --init --recursive -q
  Preparing metadata (setup.py) ... done
Building wheels for collected packages: pylibkriging
  Building wheel for pylibkriging (setup.py) ... done
  Created wheel for pylibkriging: filename=pylibkriging-0.4.8-cp39-cp39-macosx_12_0_x86_64.whl size=712572 sha256=7963a78f16628c5a7d877b368fdd73452e5acf01784cd6931d48dcdc08e62a5b
  Stored in directory: /private/var/folders/g0/56fnffpn6tjd5kplh140ysrh0000gn/T/pip-ephem-wheel-cache-o7kxij3t/wheels/52/71/b0/e534f2249e9180c596a5b785cf0bfa5471fcfd38d2987318f8
Successfully built pylibkriging
Installing collected packages: pylibkriging
Successfully installed pylibkriging-0.4.8
```

</details>

To get a particular version (any branch or tag, e.g. `v1.2.1`), you can use:

```shell
python3 -m pip install "git+https://github.com/libKriging/libKriging.git@tag"
```


## Documentation

* Per-language API and worked notebooks: [bindings/README.md](bindings/README.md).
* Mathematical background (models, objectives, large-design methods, update/simulate, each input warping): [docs/math](docs/math).
* Comparisons with other Kriging / Gaussian process packages (scikit-learn, GPy, GPflow, GPyTorch, SMT, OpenTURNS, DiceKriging, RobustGaSP, GaussianProcesses.jl, STK): [docs/comparisons](docs/comparisons).
* Process-wide settings (optimizer, threads, Cholesky jitter), set by their setters: [docs/Settings.md](docs/Settings.md).
* Migrating from 1.x to 2.0 (every change of default, result or API, with code before / after): [docs/Migration-2.0.md](docs/Migration-2.0.md).
* Developer documentation: [docs/dev](docs/dev).
* The C++ API reference (Doxygen) can be generated locally with `cmake --build . --target doc`.

## License

libKriging is distributed under the [Apache License 2.0](LICENSE). See the [NOTICE](NOTICE) file for third-party attributions.

## How to cite

If you use libKriging in academic work, please cite it. Citation metadata is provided in [CITATION.cff](CITATION.cff) — GitHub's "Cite this repository" button generates APA/BibTeX entries from it. See [docs/dev/References.md](docs/dev/References.md) for the underlying methodological references.
