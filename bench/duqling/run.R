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

for (n in n_train) for (fn in get_paper_funcs()) {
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
