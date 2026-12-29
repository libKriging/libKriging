# libKriging emulator for duqling::run_sim_study (Rumsey et al. 2025 protocol).
# Same conventions as the paper's `gp`/`rgasp` emulators: the nugget is always
# estimated (the emulator is not told the noise level), and the predictive
# distribution is that of a noisy observation (process + nugget variance), as
# rlibkriging predict() returns it with noise = "nugget". 1000 Gaussian draws.

fit_lk_factory <- function(kernel = "matern5_2", optim = "BFGS4", objective = "LL") {
  force(kernel); force(optim); force(objective)
  function(X, y) {
    X <- as.matrix(X); y <- as.numeric(y)
    if (sd(y) == 0) y <- y + rnorm(length(y), 0, 1e-7)   # same guard as the paper's gp / hetgp
    rlibkriging::Kriging(y, X, kernel = kernel, regmodel = "constant",
                         normalize = TRUE, optim = optim, objective = objective,
                         noise = "nugget")
  }
}
pred_lk <- function(obj, Xt) {
  p <- predict(obj, as.matrix(Xt), return_stdev = TRUE)
  mu <- as.numeric(p$mean); s <- as.numeric(p$stdev)
  s[!is.finite(s)] <- 0
  M <- 1000L
  matrix(rnorm(M * length(mu), rep(mu, each = M), rep(s, each = M)), nrow = M)
}
