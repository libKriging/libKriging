#library(rlibkriging, lib.loc="bindings/R/Rlibs")
#library(testthat)

# logLikelihoodFun / logMargPostFun of a noise model take theta alone (d values:
# the fitted alpha / sigma2 is used, as in C++ and the other bindings) or theta
# followed by the noise parameter (d + 1 values). Up to 2.0.0-rc5 a vector of d
# values was recycled into d + 1 columns (theta_1 taken as alpha / sigma2).

f <- function(X) apply(X, 1, function(x) prod(sin(2 * pi * x)))
n <- 30
set.seed(123)
X <- cbind(runif(n), runif(n))
d <- ncol(X)
y <- f(X) + rnorm(n, 0, 0.05)

context("theta alone in the objective functions of noise models")

test_that("heterogeneous noise: logLikelihoodFun(theta) == logLikelihoodFun(c(theta, sigma2))", {
  k <- Kriging(y, X, "matern5_2", noise = rep(0.05^2, n))
  th <- as.numeric(k$theta())
  full <- logLikelihoodFun(k, c(th, k$sigma2()))$logLikelihood[1]
  expect_silent(alone <- logLikelihoodFun(k, th)$logLikelihood[1])
  expect_equal(alone, full)
  expect_equal(alone, k$logLikelihood())
  # several points as a vector of theta values, d per point (column-major, as before)
  th2 <- th * 1.5
  two <- logLikelihoodFun(k, c(th[1], th2[1], th[2], th2[2]))$logLikelihood
  expect_equal(dim(two), c(2, 1))
  expect_equal(two[1], alone)
  expect_equal(two[2], logLikelihoodFun(k, th2)$logLikelihood[1])
  g <- logLikelihoodFun(k, th, return_grad = TRUE)$logLikelihoodGrad
  expect_equal(dim(g), c(1, d))
  expect_error(logLikelihoodFun(k, c(th, 1, 2, 3)), "values per point")
})

test_that("nugget: logLikelihoodFun / logMargPostFun of theta alone use the fitted alpha", {
  k <- Kriging(y, X, "matern5_2", noise = "nugget")
  th <- as.numeric(k$theta())
  alpha <- k$sigma2() / (k$sigma2() + k$nugget())
  expect_silent(alone <- logLikelihoodFun(k, th)$logLikelihood[1])
  expect_equal(alone, logLikelihoodFun(k, c(th, alpha))$logLikelihood[1])
  expect_equal(alone, k$logLikelihood())
  lmp <- logMargPostFun(k, th, return_grad = TRUE)
  expect_equal(lmp$logMargPost[1], logMargPostFun(k, c(th, alpha))$logMargPost[1])
  expect_equal(ncol(lmp$logMargPostGrad), d + 1)
})

test_that("noise-free: vectors and matrices unchanged", {
  k <- Kriging(y, X, "matern5_2")
  th <- as.numeric(k$theta())
  expect_equal(logLikelihoodFun(k, th)$logLikelihood[1], k$logLikelihood())
  expect_equal(dim(logLikelihoodFun(k, rbind(th, th * 2))$logLikelihood), c(2, 1))
  # a scalar is one point of d equal ranges, as before
  expect_equal(logLikelihoodFun(k, 0.3)$logLikelihood[1], logLikelihoodFun(k, c(0.3, 0.3))$logLikelihood[1])
})

test_that("noise model: a scalar theta is one point of d equal ranges", {
  k <- Kriging(y, X, "matern5_2", noise = "nugget")
  expect_equal(logLikelihoodFun(k, 0.3)$logLikelihood[1], logLikelihoodFun(k, c(0.3, 0.3))$logLikelihood[1])
})
