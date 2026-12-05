# Time rgasp (RobustGaSP, the paper's fit_rgasp/pred_rgasp) against rlibkriging
# on the same machine and the same duqling data sets (paper seeds).
# Usage: Rscript timing_rgasp.R <outdir>
# One .rds per (config, function, n, NSR, replication); resumes if interrupted.
# libKriging threads: "lk4" = default budget, "lk1" = LK_NUM_THREADS_PERCENT
# set to one core through parallel_set_num_threads_percent().
suppressMessages({ library(duqling); library(rlibkriging); library(RobustGaSP) })
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "emulator.R"))
outdir <- commandArgs(trailingOnly = TRUE)[1]; if (is.na(outdir)) outdir <- "timing"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# paper's rgasp emulator (duqling R/sim_meta_get_emulator_functions.R), print() removed
fit_rgasp <- function(X, y) {
  if (sd(y) == 0) y <- y + rnorm(length(y), 0, 1e-7)
  RobustGaSP::rgasp(X, y, nugget.est = TRUE)
}
pred_rgasp <- function(obj, Xt) {
  out <- RobustGaSP::predict.rgasp(obj, Xt)
  mu <- out$mean; s <- out$sd
  preds <- matrix(NA_real_, 1000, length(mu))
  for (i in seq_along(mu)) preds[, i] <- rnorm(1000, mu[i], s[i])
  preds
}
ncores <- parallel_get_num_threads()
configs <- list(
  rgasp = list(fit = fit_rgasp, pred = pred_rgasp, pct = 0),
  lk4   = list(fit = fit_lk_factory(), pred = pred_lk, pct = 0),
  lk1   = list(fit = fit_lk_factory(), pred = pred_lk, pct = 1 / ncores))

cases <- rbind(
  expand.grid(fn = c("forrester1", "banana", "ishigami", "park4", "friedman", "circuit",
                     "piston", "borehole", "wingweight", "oo15", "friedman20", "onehundred"),
              n = 500, nsr = c(0, 0.1), rr = 1, stringsAsFactors = FALSE),
  expand.grid(fn = c("ishigami", "borehole", "wingweight", "friedman20"),
              n = 1000, nsr = 0, rr = 1, stringsAsFactors = FALSE))

crps_draws <- function(draws, y) {   # same estimator family as duqling: E|X-y| - E|X-X'|/2
  mean(vapply(seq_along(y), function(i) {
    x <- draws[, i]; m <- length(x); xs <- sort(x)
    mean(abs(x - y[i])) - sum((2 * seq_len(m) - m - 1) * xs) / m^2
  }, 0))
}

for (k in seq_len(nrow(cases))) {
  cs <- cases[k, ]
  p <- quack(cs$fn, verbose = FALSE)$input_dim
  seed_t <- duqling:::get_case_seed(42, cs$n, "LHS", cs$nsr, cs$fn, cs$rr)
  dat <- duqling:::generate_sim_data(seed_t, cs$fn, p, cs$n, cs$nsr, "LHS", 1000,
                                     list(), need_obs_test = TRUE)
  for (cf in names(configs)) {
    f <- file.path(outdir, sprintf("%s__%s__n%d__nsr%s__r%d.rds", cf, cs$fn, cs$n, cs$nsr, cs$rr))
    if (file.exists(f)) next
    c0 <- configs[[cf]]
    parallel_set_num_threads_percent(c0$pct)
    set.seed(seed_t)
    tf <- system.time(obj <- try(c0$fit(dat$X_train, dat$y_train), silent = TRUE))
    if (inherits(obj, "try-error")) { draws <- NULL; tp <- tf * NA } else
      tp <- system.time(draws <- try(c0$pred(obj, dat$X_test), silent = TRUE))
    ok <- !is.null(draws) && !inherits(draws, "try-error")
    mu <- if (ok) colMeans(draws) else NA
    row <- data.frame(config = cf, fname = cs$fn, input_dim = p, n_train = cs$n, NSR = cs$nsr,
                      replication = cs$rr, threads = parallel_get_num_threads(),
                      fit_elapsed = tf[["elapsed"]], fit_cpu = tf[["user.self"]] + tf[["sys.self"]],
                      pred_elapsed = tp[["elapsed"]], pred_cpu = tp[["user.self"]] + tp[["sys.self"]],
                      FVU = if (ok) mean((mu - dat$y_test)^2) / dat$total_var else NA,
                      CRPS = if (ok) crps_draws(draws, dat$y_test_obs) else NA, ok = ok)
    saveRDS(row, f)
    cat(sprintf("%-5s %-11s d=%3d n=%4d NSR=%-3s fit %7.1fs (cpu %7.1fs) pred %5.1fs FVU=%.3g\n",
                cf, cs$fn, p, cs$n, cs$nsr, row$fit_elapsed, row$fit_cpu, row$pred_elapsed, row$FVU))
  }
}
