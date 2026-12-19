# Values of rlibkriging on a fixed problem, for compare_values.py: the
# scenario of values_python.py (keep them together), same output format.
# Usage: Rscript values_r.R <output file>
suppressPackageStartupMessages(library(rlibkriging))

i <- 0:11
X <- cbind((0.13 + 0.37 * i) %% 1, (0.29 + 0.61 * i) %% 1)
y <- sin(3 * X[, 1]) + X[, 2]^2
Xn <- rbind(c(0.05, 0.95), c(0.5, 0.5), c(0.77, 0.21))
theta <- matrix(c(0.3, 0.4), nrow = 1)
fixed <- list(theta = theta, is_theta_estim = FALSE)
fixed_nugget <- c(fixed, list(sigma2 = 1, is_sigma2_estim = FALSE, nugget = 0.01, is_nugget_estim = FALSE))
noise <- rep(0.01, 12)
with_noise <- rep(0.02, 3)

out <- character(0)
put <- function(key, value) {
  out <<- c(out, paste0(key, "\t", paste(sprintf("%.17g", as.numeric(value)), collapse = ",")))
}
kriging <- function(...) Kriging(y, X, "gauss", "constant", FALSE, "none", "LL", ...)
pred <- function(k, method = "exact") predict(k, Xn, TRUE, FALSE, FALSE, method = method)

k0 <- kriging(parameters = fixed)
put("k0.sigma2", k0$sigma2())
put("k0.beta", k0$beta())
p <- pred(k0)
put("k0.predict.mean", p$mean)
put("k0.predict.stdev", p$stdev)
put("k0.logLikelihoodFun", k0$logLikelihoodFun(as.numeric(theta), FALSE)$logLikelihood)
put("k0.simulate", simulate(k0, nsim = 2, seed = 123, x = Xn))
put("k0.simulate.vecchia", simulate(k0, nsim = 2, seed = 123, x = Xn, method = "vecchia(4)"))

kn <- kriging(parameters = fixed_nugget, noise = "nugget")
p <- pred(kn)
put("kn.predict.mean", p$mean)
put("kn.predict.stdev", p$stdev)
put("kn.logLikelihoodFun.theta", kn$logLikelihoodFun(as.numeric(theta), FALSE)$logLikelihood)
put("kn.simulate", simulate(kn, nsim = 2, seed = 123, x = Xn))
put("kn.simulate.latent", simulate(kn, nsim = 2, seed = 123, x = Xn, with_noise = FALSE))
put("kn.simulate.vecchia", simulate(kn, nsim = 2, seed = 123, x = Xn, method = "vecchia(4)"))

kh <- kriging(parameters = c(fixed, list(sigma2 = 1, is_sigma2_estim = FALSE)), noise = noise)
p <- pred(kh)
put("kh.predict.mean", p$mean)
put("kh.predict.stdev", p$stdev)
put("kh.simulate", simulate(kh, nsim = 2, seed = 123, x = Xn))
put("kh.simulate.noise", simulate(kh, nsim = 2, seed = 123, x = Xn, with_noise = with_noise))

kv <- kriging(parameters = fixed, method = "vecchia(4)")
p <- pred(kv, "vecchia")
put("kv.predict.mean", p$mean)
put("kv.predict.stdev", p$stdev)
put("kv.simulate", simulate(kv, nsim = 2, seed = 123, x = Xn, method = "vecchia"))
kny <- kriging(parameters = fixed_nugget, noise = "nugget", method = "nystrom(6)")
p <- pred(kny, "nystrom")
put("kny.predict.mean", p$mean)
put("kny.predict.stdev", p$stdev)
put("kny.simulate", simulate(kny, nsim = 2, seed = 123, x = Xn, method = "nystrom"))
put("kny.simulate.latent", simulate(kny, nsim = 2, seed = 123, x = Xn, with_noise = FALSE, method = "nystrom"))

warping <- c("kumaraswamy", "boxcox")
warp <- function(...) WarpKriging(y, X, warping, "gauss", "constant", FALSE, "none", "LL", ...)
wk <- warp(parameters = list(theta = as.numeric(theta)))
p <- pred(wk)
put("wk.predict.mean", p$mean)
put("wk.predict.stdev", p$stdev)
put("wk.simulate", simulate(wk, nsim = 2, seed = 123, x = Xn))
put("wk.simulate.noise", simulate(wk, nsim = 2, seed = 123, x = Xn, with_noise = with_noise))
wkh <- warp(parameters = list(theta = as.numeric(theta)), noise = noise)
p <- pred(wkh)
put("wkh.predict.mean", p$mean)
put("wkh.predict.stdev", p$stdev)
put("wk.empty_noise.predict.mean", predict(warp(parameters = list(theta = as.numeric(theta)), noise = NULL), Xn, FALSE, FALSE, FALSE)$mean)

mk <- MLPKriging(y, X, 3, 2, "tanh", "gauss", "constant", FALSE, "none", "LL")
p <- predict(mk, Xn, TRUE, FALSE, FALSE)
put("mk.predict.mean", p$mean)
put("mk.predict.stdev", p$stdev)
put("mk.simulate", simulate(mk, nsim = 2, seed = 123, x = Xn))
put("mk.simulate.noise", simulate(mk, nsim = 2, seed = 123, x = Xn, with_noise = with_noise))

# MLPKriging with explicit theta and network weights (17 weights for d=2, hidden [3], d_out 2)
w <- ((1:17 * 7) %% 11 - 5) / 10
mke <- MLPKriging(y, X, 3, 2, "tanh", "gauss", "constant", FALSE, "none", "LL",
                  parameters = list(theta = c(0.3, 0.4), warp_params = w))
put("mke.theta", theta(mke))
put("mke.warp_params", warp_params(mke))
p <- predict(mke, Xn, TRUE, FALSE, FALSE)
put("mke.predict.mean", p$mean)
put("mke.predict.stdev", p$stdev)
put("mke.simulate", simulate(mke, nsim = 2, seed = 123, x = Xn))
fit(mke, y, X, "constant", FALSE, "none", "LL", parameters = list(theta = c(0.5, 0.6), warp_params = -w))
put("mke.fit.theta", theta(mke))
put("mke.fit.predict.mean", predict(mke, Xn, FALSE, FALSE, FALSE)$mean)

put("k0.empty_noise.predict.mean", predict(kriging(parameters = fixed, noise = NULL), Xn, FALSE, FALSE, FALSE)$mean)

writeLines(out, commandArgs(trailingOnly = TRUE)[1])
