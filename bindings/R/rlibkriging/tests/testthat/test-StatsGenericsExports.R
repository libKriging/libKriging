library(testthat)

# 'predict', 'simulate' and 'update' are exported (re-exported from 'stats'):
# other packages call 'rlibkriging::predict(k, ...)', e.g. DiceView (#544).

test_that("predict, simulate and update are exported", {
  exported <- getNamespaceExports("rlibkriging")
  for (f in c("predict", "simulate", "update"))
    expect_true(f %in% exported, info = f)
})

test_that("rlibkriging::predict / simulate / update dispatch to the model methods", {
  f <- function(x) 1 - 1 / 2 * (sin(12 * x) / (1 + x) + 2 * cos(7 * x) * x^5 + 0.7)
  X <- as.matrix(c(0.0, 0.25, 0.5, 0.75, 1.0))
  y <- f(X)
  k <- rlibkriging::Kriging(y, X, "gauss")
  x <- as.matrix(seq(0, 1, , 11))

  p <- rlibkriging::predict(k, x, return_stdev = TRUE)
  expect_equal(p$mean, predict(k, x, return_stdev = TRUE)$mean)
  expect_equal(length(p$stdev), nrow(x))

  s <- rlibkriging::simulate(k, nsim = 3, seed = 123, x = x)
  expect_equal(dim(s), c(nrow(x), 3))

  rlibkriging::update(k, y_u = f(as.matrix(0.6)), X_u = as.matrix(0.6))
  expect_equal(nrow(k$X()), 6)
})
