# Gap to rgasp (README.md, "Gap to rgasp"): effect of the theta upper bound
# (optim_set_theta_upper_factor, default 10) and of the BFGS iteration cap
# (optim_set_max_iteration, default 20) on the libKriging nugget fit, n = 500,
# NSR = 0, replication 1. Needs the rgasp fits cached by rgasp_optimum.R.
# Usage: Rscript diagnostics/bound_maxit.R fn [UB list] [maxit list]
suppressMessages({ library(duqling); library(rlibkriging); library(RobustGaSP) })
args <- commandArgs(trailingOnly = TRUE)
fn <- args[1]
ubs <- if (length(args) >= 2) as.numeric(strsplit(args[2], ",")[[1]]) else c(10, 1000, 10000)
its <- if (length(args) >= 3) as.numeric(strsplit(args[3], ",")[[1]]) else c(20, 100)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
p <- quack(fn, verbose = FALSE)$input_dim
s <- duqling:::get_case_seed(42, 500, "LHS", 0, fn, 1)
d <- duqling:::generate_sim_data(s, fn, p, 500, 0, "LHS", 1000, list(), TRUE)
rg <- readRDS(file.path(here, "cache", sprintf("rgasp__%s__n500__nsr0__r1.rds", fn)))
th_rg <- 1 / rg@beta_hat
fvu <- function(k) mean((predict(k, d$X_test)$mean - d$y_test)^2) / d$total_var
run <- function(lab, ub, it, ...) {
  optim_set_theta_upper_factor(ub); optim_set_max_iteration(it)
  t <- system.time(k <- Kriging(d$y_train, d$X_train, "matern5_2", regmodel = "constant",
                                normalize = TRUE, noise = "nugget", ...))[3]
  cat(sprintf("%-11s %-22s UB=%6g maxit=%4d LL=%10.2f LMP=%10.2f FVU=%.3e alpha=%.4f n_at_UB=%3d t=%6.1fs\n",
              fn, lab, ub, it, logLikelihood(k), logMargPost(k), fvu(k),
              k$sigma2() / (k$sigma2() + k$nugget()), sum(k$theta() > 0.99 * ub), t))
}
cat(sprintf("%-11s rgasp: FVU=%.3e (paper's fit, time %.0fs)\n", fn,
            mean((predict(rg, d$X_test)$mean - d$y_test)^2) / d$total_var, attr(rg, "time")))
for (ub in ubs) for (it in its) run("BFGS4", ub, it)
# refit from rgasp's optimum, nugget share started near 0 (alpha ~ 1)
ub <- max(10, 2 * max(th_rg))
for (it in its) run("BFGS from rgasp", ub, it, optim = "BFGS",
                    parameters = list(theta = matrix(th_rg, 1), sigma2 = rg@sigma2_hat,
                                      nugget = max(rg@nugget, 1e-6) * rg@sigma2_hat))
