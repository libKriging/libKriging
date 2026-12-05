# Gap to rgasp (README.md, "Gap to rgasp"): NSR = 0 accuracy gap to rgasp in high dimension.
# For each function (n = 500, NSR = 0, replication 1, the benchmark's data set):
#   - rgasp fit as in the paper (nugget.est = TRUE), cached in diagnostics/cache/
#   - libKriging fit as in the benchmark (emulator.R; LK_THETA_UPPER_FACTOR default 10)
#   - libKriging log-likelihood (LL) and log-marginal-posterior (LMP) at both optima,
#     rgasp's optimum mapped to libKriging's parametrization:
#     theta = 1 / beta_hat (same Matern 5/2 form), alpha = sigma2 / (sigma2 + nugget) = 1 / (1 + eta)
#   - FVU of libKriging with rgasp's hyperparameters plugged in (optim = "none")
#   - libKriging refit started from rgasp's theta, with a theta bound wide enough to hold it
# Usage: Rscript diagnostics/rgasp_optimum.R [fn1,fn2,...]
suppressMessages({ library(duqling); library(rlibkriging); library(RobustGaSP) })
args <- commandArgs(trailingOnly = TRUE)
fns <- if (length(args)) strsplit(args[1], ",")[[1]] else c("friedman20", "oo15", "onehundred")
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
cache <- file.path(here, "cache"); dir.create(cache, showWarnings = FALSE)

fvu <- function(m, d) mean((m - d$y_test)^2) / d$total_var
lk_fit <- function(d, ...) Kriging(d$y_train, d$X_train, "matern5_2", regmodel = "constant",
                                    normalize = TRUE, noise = "nugget", ...)
crit <- function(k, theta, alpha) c(
  LL  = logLikelihoodFun(k, c(theta, alpha))$logLikelihood[1],
  LMP = tryCatch(logMargPostFun(k, c(theta, alpha))$logMargPost[1], error = function(e) NA))

for (fn in fns) {
  p <- quack(fn, verbose = FALSE)$input_dim
  s <- duqling:::get_case_seed(42, 500, "LHS", 0, fn, 1)
  d <- duqling:::generate_sim_data(s, fn, p, 500, 0, "LHS", 1000, list(), TRUE)

  cf <- file.path(cache, sprintf("rgasp__%s__n500__nsr0__r1.rds", fn))
  if (file.exists(cf)) rg <- readRDS(cf) else {
    t <- system.time(rg <- rgasp(d$X_train, d$y_train, nugget.est = TRUE))[3]
    attr(rg, "time") <- t; saveRDS(rg, cf)
  }
  th_rg <- 1 / rg@beta_hat; eta <- rg@nugget; al_rg <- 1 / (1 + eta)
  fvu_rg <- fvu(predict(rg, d$X_test)$mean, d)

  optim_set_theta_upper_factor(10)
  k <- lk_fit(d)
  th_lk <- k$theta(); al_lk <- k$sigma2() / (k$sigma2() + k$nugget())
  fvu_lk <- fvu(predict(k, d$X_test)$mean, d)

  # rgasp's hyperparameters plugged into libKriging (sigma2 and nugget in y's scale)
  kp <- lk_fit(d, optim = "none",
               parameters = list(theta = matrix(th_rg, 1), sigma2 = rg@sigma2_hat,
                                 nugget = eta * rg@sigma2_hat))
  fvu_plug <- fvu(predict(kp, d$X_test)$mean, d)

  # refit from rgasp's theta, bound wide enough to contain it
  optim_set_theta_upper_factor(max(10, 2 * max(th_rg) / max(dist(range(0, 1)))))
  kr <- lk_fit(d, optim = "BFGS", parameters = list(theta = matrix(th_rg, 1)))
  th_r <- kr$theta(); al_r <- kr$sigma2() / (kr$sigma2() + kr$nugget())
  fvu_r <- fvu(predict(kr, d$X_test)$mean, d)
  optim_set_theta_upper_factor(10)

  cat(sprintf("\n=== %s (d = %d), n = 500, NSR = 0, rep 1 ===\n", fn, p))
  cat(sprintf("rgasp time %.0fs\n", attr(rg, "time")))
  tab <- rbind(
    "libKriging optimum (bound 10)" = c(crit(k, th_lk, al_lk), alpha = al_lk, max_theta = max(th_lk),
                                        n_theta_ge_9 = sum(th_lk >= 9), FVU = fvu_lk),
    "rgasp optimum"                 = c(crit(k, th_rg, al_rg), alpha = al_rg, max_theta = max(th_rg),
                                        n_theta_ge_9 = sum(th_rg >= 9), FVU = fvu_rg),
    "libKriging, rgasp params"      = c(NA, NA, al_rg, max(th_rg), sum(th_rg >= 9), fvu_plug),
    "libKriging refit from rgasp"   = c(crit(k, th_r, al_r), alpha = al_r, max_theta = max(th_r),
                                        n_theta_ge_9 = sum(th_r >= 9), FVU = fvu_r))
  print(signif(tab, 5))
  cat("theta libKriging:", signif(th_lk, 3), "\ntheta rgasp     :", signif(th_rg, 3),
      "\ntheta refit     :", signif(th_r, 3), "\n")
}
