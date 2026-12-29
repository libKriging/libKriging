# Run the Rumsey et al. (2025) duqling benchmark protocol with rlibkriging.
# Usage: Rscript run.R <outdir> [n_train=500,1000] [method_name=libkriging] [kernel=matern5_2] [objective=LL]
# One .rds file per (function, n_train), so an interrupted run can resume.
suppressMessages({ library(duqling); library(rlibkriging) })
args <- commandArgs(trailingOnly = TRUE)
here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "emulator.R"))
outdir  <- if (length(args) >= 1) args[1] else "results"
n_train <- if (length(args) >= 2) as.numeric(strsplit(args[2], ",")[[1]]) else c(500, 1000)
mname   <- if (length(args) >= 3) args[3] else "libkriging"
kernel  <- if (length(args) >= 4) args[4] else "matern5_2"
objective <- if (length(args) >= 5) args[5] else "LL"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

# Optional: DUQ_FNAMES="f1,f2" restricts the functions; DUQ_SHARD="i/k" keeps every k-th one
# (i in 1..k), so that k processes can share a run without writing the same file.
fnames <- get_paper_funcs()
if (nzchar(Sys.getenv("DUQ_FNAMES"))) fnames <- intersect(fnames, strsplit(Sys.getenv("DUQ_FNAMES"), ",")[[1]])
if (nzchar(Sys.getenv("DUQ_SHARD"))) {
  sh <- as.integer(strsplit(Sys.getenv("DUQ_SHARD"), "/")[[1]])
  fnames <- fnames[seq_along(fnames) %% sh[2] == sh[1] %% sh[2]]
}
# Optional: DUQ_THREADS_PERCENT=p sets libKriging's thread budget per process (fraction of the
# cores, parallel_set_num_threads_percent; libKriging reads no LK_* variable since 2.0, #523).
if (nzchar(Sys.getenv("DUQ_THREADS_PERCENT")))
  parallel_set_num_threads_percent(as.numeric(Sys.getenv("DUQ_THREADS_PERCENT")))

for (n in n_train) for (fn in fnames) {
  f <- file.path(outdir, sprintf("%s__%s__n%d.rds", mname, fn, n))
  if (file.exists(f)) next
  t0 <- Sys.time()
  res <- run_sim_study(fit_lk_factory(kernel = kernel, objective = objective), pred_lk,
                       fnames = fn, n_train = n, NSR = c(0, 0.1),
                       design_type = "LHS", replications = 10,
                       method_names = mname, mc_cores = 1, verbose = FALSE)
  saveRDS(res, f)
  cat(sprintf("%s n=%d %s  %.0fs  fails=%d  medFVU=%.3g\n", fn, n, mname,
              as.numeric(difftime(Sys.time(), t0, units = "secs")),
              sum(res$failure_type != "none"), median(res$FVU)))
}
