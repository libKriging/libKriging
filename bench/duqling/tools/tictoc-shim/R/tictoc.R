.st <- new.env(); .st$stack <- numeric(0)
tic <- function(msg = NULL, quiet = TRUE, ...) { .st$stack <- c(.st$stack, unname(proc.time()["elapsed"])); invisible(NULL) }
toc <- function(log = FALSE, quiet = FALSE, ...) {
  n <- length(.st$stack); t1 <- unname(proc.time()["elapsed"]); t0 <- .st$stack[n]; .st$stack <- .st$stack[-n]
  if (!quiet) cat(sprintf("%.3f sec elapsed\n", t1 - t0)); invisible(list(tic = t0, toc = t1, msg = NULL)) }
