#library(rlibkriging, lib.loc="bindings/R/Rlibs")
#library(testthat)

# class_saved() and the load.<Class>() functions are documented as callable
# (bindings/README.md, "Cross-language Load"): they must be exported, not only
# reachable with ::: or through load()'s dispatch.

context("exported load functions")

test_that("class_saved and load.<Class> are exported", {
  exports <- getNamespaceExports("rlibkriging")
  for (f in c("class_saved", "load", "load.Kriging", "load.WarpKriging", "load.MLPKriging", "load.NestedKriging"))
    expect_true(f %in% exports, info = f)
})

test_that("class_saved names the class of each saved model", {
  set.seed(1)
  X <- matrix(runif(40), ncol = 2)
  y <- sin(3 * X[, 1]) + X[, 2]
  models <- list(
    Kriging = Kriging(y, X, "gauss"),
    WarpKriging = WarpKriging(y, X, warping = c("none", "none"), kernel = "gauss"),
    MLPKriging = MLPKriging(y, X, hidden_dims = 2),
    NestedKriging = NestedKriging(y, X, "gauss", nb_groups = 2)
  )
  for (cl in names(models)) {
    f <- tempfile(fileext = ".json")
    save(models[[cl]], f)
    expect_equal(class_saved(f), cl)
    loader <- get(paste0("load.", cl), envir = asNamespace("rlibkriging"))
    expect_true(inherits(loader(f), cl))
    expect_true(inherits(load(f), cl))
    unlink(f)
  }
})
