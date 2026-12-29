# Gap to rgasp (README.md, "Gap to rgasp"): the R ~ I plateau of the multistart in high dimension.
# With the product Matern kernel, BFGS4's log-uniform random starts in
# [0.02, 10] x maxdX put at least one short range in most of d >= 30 dimensions:
# all correlations ~ 0, R ~ I, the LL is constant (independent of theta and
# alpha), its gradient zero, and every start stops where it began. The
# noise-free seed fit (first start) has the same problem.
# Compares, at the default settings (bound 10, 20 iterations), the benchmark's
# fit with the same fit given 3 isotropic starts (theta = 1, 3, 10 in every
# dimension; the 4th start stays random). n = 500, replication 1.
# Usage: Rscript diagnostics/plateau.R [fn1,fn2,...]
suppressMessages({ library(duqling); library(rlibkriging) })
data(sim_study_testfuncs); P <- sim_study_testfuncs
args <- commandArgs(trailingOnly = TRUE)
fns <- if (length(args)) strsplit(args[1], ",")[[1]] else
  c("moon31", "Gfunction40", "onehundred", "welch20", "linear21")
for (fn in fns) for (nsr in c(0, 0.1)) {
  p <- quack(fn, verbose = FALSE)$input_dim
  s <- duqling:::get_case_seed(42, 500, "LHS", nsr, fn, 1)
  d <- duqling:::generate_sim_data(s, fn, p, 500, nsr, "LHS", 1000, list(), TRUE)
  fv <- function(k) mean((predict(k, d$X_test)$mean - d$y_test)^2) / d$total_var
  fit <- function(...) Kriging(d$y_train, d$X_train, "matern5_2", regmodel = "constant",
                               normalize = TRUE, noise = "nugget", ...)
  k0 <- fit()
  # plateau check: LL at the fit, and at 2 random thetas / another alpha
  th <- as.numeric(k0$theta())
  flat <- c(logLikelihoodFun(k0, c(th, 0.5))$logLikelihood,
            logLikelihoodFun(k0, c(rev(th), 0.9))$logLikelihood)
  k1 <- fit(parameters = list(theta = matrix(rep(c(1, 3, 10), each = p), ncol = p, byrow = TRUE)))
  rg <- median(P$FVU[P$method == "rgasp" & P$id == fn & P$n_train == 500 & P$NSR == nsr & P$replication == 1])
  cat(sprintf("%-11s d=%3d NSR=%.1f  default: LL=%9.2f FVU=%.3e plateau=%s | iso starts: LL=%9.2f FVU=%.3e | rgasp FVU=%.3e\n",
              fn, p, nsr, logLikelihood(k0), fv(k0),
              all(abs(flat - logLikelihood(k0)) < 1e-6), logLikelihood(k1), fv(k1), rg))
}
