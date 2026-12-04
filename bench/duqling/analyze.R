# Join the rlibkriging results with the 32 emulators of Rumsey et al. (2025)
# (duqling::sim_study_testfuncs) and summarise them as in the paper.
# Usage: Rscript analyze.R <resultsdir> <outdir>
suppressMessages({ library(duqling); library(ggplot2) })
args   <- commandArgs(trailingOnly = TRUE)
resdir <- if (length(args) >= 1) args[1] else "results"
outdir <- if (length(args) >= 2) args[2] else "report"
dir.create(outdir, showWarnings = FALSE, recursive = TRUE)

files <- list.files(resdir, pattern = "\\.rds$", full.names = TRUE)
new   <- do.call(rbind, lapply(files, readRDS))
data("sim_study_testfuncs")
ref <- sim_study_testfuncs
ref <- ref[ref$n_train %in% unique(new$n_train), ]

# keep only the scenarios computed for the new method(s), so that every method
# is ranked on the same scenarios
key <- function(id, n, nsr, r) paste(id, n, nsr, r, sep = "*")
ref <- ref[key(ref$id, ref$n_train, ref$NSR, ref$replication) %in%
           key(new$fname, new$n_train, new$NSR, new$replication), ]

duq <- suppressWarnings(join_sim_study(process_sim_study(ref, scale_CRPS = TRUE),
                                       process_sim_study(new, scale_CRPS = TRUE)))
df  <- duq$df
saveRDS(duq, file.path(outdir, "joined.rds"))

# per-scenario derived quantities
by_scen <- split(seq_len(nrow(df)), df$sim_scenario)
df$CRPS_rank <- df$RMSE_rank <- df$time_rank <- df$CRPS_rel <- NA_real_
for (ix in by_scen) {
  df$CRPS_rank[ix] <- rank(df$CRPS[ix], ties.method = "min", na.last = "keep")
  df$RMSE_rank[ix] <- rank(df$RMSE[ix], ties.method = "min", na.last = "keep")
  df$time_rank[ix] <- rank(df$time[ix], ties.method = "min", na.last = "keep")
  df$CRPS_rel[ix]  <- df$CRPS[ix] / min(df$CRPS[ix], na.rm = TRUE)
}

summ <- function(d) {
  m <- split(d, d$method)
  out <- do.call(rbind, lapply(names(m), function(k) {
    x <- m[[k]]
    data.frame(method = k,
               n_scen = nrow(x),
               mean_rank_CRPS = mean(x$CRPS_rank, na.rm = TRUE),
               mean_rank_RMSE = mean(x$RMSE_rank, na.rm = TRUE),
               wins_CRPS = sum(x$CRPS_rank == 1, na.rm = TRUE),
               top3_CRPS = mean(x$CRPS_rank <= 3, na.rm = TRUE),
               median_CRPS_rel = median(x$CRPS_rel, na.rm = TRUE),
               median_log10_FVU = median(log10(pmax(x$FVU, 1e-16)), na.rm = TRUE),
               median_COVER95 = median(x$COVER0.95, na.rm = TRUE),
               median_time_s = median(x$time, na.rm = TRUE),
               failures = sum(x$failure_type != "none", na.rm = TRUE))
  }))
  out[order(out$mean_rank_CRPS), ]
}

md <- c("# rlibkriging vs. Rumsey et al. (2025) emulators", "",
        "Scenarios: duqling::get_paper_funcs() (60 functions), LHS design, 10 replications, n_test = 1000.",
        "CRPS scaled by the function's sigma (process_sim_study(scale_CRPS = TRUE)).",
        "Times: libKriging measured on this machine, the other methods on the authors' hardware (not comparable).", "")
for (n in sort(unique(df$n_train))) for (nsr in sort(unique(df$NSR))) {
  s <- summ(df[df$n_train == n & df$NSR == nsr, ])
  write.table(s, file.path(outdir, sprintf("summary-n%d-NSR%s.tsv", n, nsr)), sep = "\t", row.names = FALSE, quote = FALSE)
  md <- c(md, sprintf("## n_train = %d, NSR = %s", n, nsr), "",
          paste("|", paste(names(s), collapse = " | "), "|"),
          paste("|", paste(rep("---", ncol(s)), collapse = " | "), "|"),
          apply(s, 1, function(r) paste("|", paste(ifelse(is.na(suppressWarnings(as.numeric(r))), r,
                    formatC(as.numeric(r), digits = 3, format = "g")), collapse = " | "), "|")), "")

  sub <- filter_sim_study(duq, n_train = n, NSR = nsr)
  p <- try(suppressWarnings(rankplot_sim_study(sub, "CRPS", title = sprintf("CRPS rank (n=%d, NSR=%s)", n, nsr))), silent = TRUE)
  if (!inherits(p, "try-error")) ggsave(file.path(outdir, sprintf("rankplot-CRPS-n%d-NSR%s.png", n, nsr)), p, height = 5, width = 8, dpi = 120)
  p <- try(suppressWarnings(heatmap_sim_study(sub, metric = "CRPS_med", title = FALSE)), silent = TRUE)
  if (!inherits(p, "try-error")) ggsave(file.path(outdir, sprintf("heatmap-CRPSmed-n%d-NSR%s.png", n, nsr)), p, height = 8.5, width = 8, dpi = 120)
}

# per-function comparison of libkriging with the GP-type emulators of the paper
gps <- c(unique(new$method), "gp", "rgasp", "hetgp", "svecgp", "deepgp", "bass")
agg <- aggregate(CRPS ~ method + id + n_train + NSR, df[df$method %in% gps, ], median)
w <- reshape(agg, idvar = c("id", "n_train", "NSR"), timevar = "method", direction = "wide")
names(w) <- sub("^CRPS\\.", "", names(w))
write.table(w[order(w$n_train, w$NSR, w$id), ], file.path(outdir, "per-function-median-CRPS.tsv"),
            sep = "\t", row.names = FALSE, quote = FALSE)
writeLines(md, file.path(outdir, "summary.md"))
cat(md, sep = "\n")
