# Checks that run_sim_study() regenerates the paper's data sets: the deterministic
# "baseline" method, re-run on 3 functions x 2 NSR x 2 replications, must give
# the RMSE / CRPS stored in duqling::sim_study_testfuncs.
suppressMessages(library(duqling))
data("sim_study_testfuncs")
d <- sim_study_testfuncs
ids <- sort(unique(d$id)); cat("functions with stored results:", length(ids), "\n")
pf <- get_paper_funcs(); cat("missing from the stored results:", setdiff(pf, ids), "\n"); cat("missing from get_paper_funcs():", setdiff(ids, pf), "\n")
fit_b <- function(X, y) stop("Use fallback model"); pred_b <- function(o, Xt) stop("x")
fn <- c("borehole","ishigami","banana")
r <- run_sim_study(fit_b, pred_b, fnames=fn, n_train=500, NSR=c(0,0.1), replications=1:2, method_names="baseline", verbose=FALSE)
ref <- d[d$method=="baseline" & d$id %in% fn & d$n_train==500 & d$replication %in% 1:2, c("id","NSR","replication","RMSE","CRPS")]
m <- merge(r[,c("fname","NSR","replication","RMSE","CRPS")], ref, by.x=c("fname","NSR","replication"), by.y=c("id","NSR","replication"), suffixes=c(".new",".ref"))
print(m)
