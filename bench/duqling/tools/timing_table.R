# Markdown table of timing_rgasp.R output: Rscript tools/timing_table.R <timingdir> [<olddir>]
# <olddir>: an earlier timing run whose lk4 fit time and FVU are shown alongside.
args <- commandArgs(TRUE)
rd <- function(d) do.call(rbind, lapply(list.files(d, "\\.rds$", full.names = TRUE), readRDS))
x <- rd(args[1]); old <- if (length(args) > 1) rd(args[2]) else NULL
key <- function(d) paste(d$fname, d$n_train, d$NSR)
w <- function(cf, col, d = x) { y <- d[d$config == cf, ]; setNames(y[[col]], key(y)) }
k <- unique(key(x[x$config == "rgasp", ])); r <- x[x$config == "rgasp", ][match(k, key(x[x$config == "rgasp", ])), ]
r <- r[order(r$n_train, r$NSR, r$input_dim), ]; k <- key(r)
tab <- data.frame(fname = r$fname, d = r$input_dim, n = r$n_train, NSR = r$NSR,
                  rgasp = r$fit_elapsed, lk4 = w("lk4", "fit_elapsed")[k], lk1 = w("lk1", "fit_elapsed")[k],
                  FVU_rgasp = r$FVU, FVU_lk = w("lk4", "FVU")[k])
if (!is.null(old)) { tab$lk4_old <- w("lk4", "fit_elapsed", old)[k]; tab$FVU_old <- w("lk4", "FVU", old)[k] }
f1 <- function(v) sprintf("%.1f", v); fe <- function(v) sprintf("%.2e", v)
hdr <- c("function", "d", "n", "NSR", "rgasp (s)", "lk4 (s)", "lk1 (s)", "rgasp/lk4", "rgasp/lk1", "FVU rgasp", "FVU libKriging")
if (!is.null(old)) hdr <- c(hdr, "lk4 2.0.0-rc2 (s)", "FVU 2.0.0-rc2")
cat("|", paste(hdr, collapse = " | "), "|\n|", paste(rep("---", length(hdr)), collapse = "|"), "|\n", sep = "")
for (i in seq_len(nrow(tab))) with(tab[i, ], {
  v <- c(fname, d, n, NSR, f1(rgasp), f1(lk4), f1(lk1), f1(rgasp / lk4), f1(rgasp / lk1), fe(FVU_rgasp), fe(FVU_lk))
  if (!is.null(old)) v <- c(v, f1(lk4_old), fe(FVU_old))
  cat("| ", paste(v, collapse = " | "), " |\n", sep = "")
})
g <- function(v) exp(mean(log(v)))
for (n in sort(unique(tab$n))) { t <- tab[tab$n == n, ]
  cat(sprintf("\nn = %d: geometric mean of rgasp/lk4 = %.1f (range %.1f to %.1f), of rgasp/lk1 = %.1f (range %.1f to %.1f).\n",
              n, g(t$rgasp / t$lk4), min(t$rgasp / t$lk4), max(t$rgasp / t$lk4), g(t$rgasp / t$lk1), min(t$rgasp / t$lk1), max(t$rgasp / t$lk1)))
}
