# The direct overlapping group lasso at the same accuracy: sparsenal at its
# default settings, and vennLasso at tolerances from 1e-5 (its default) down to
# 1e-10 until its objective is within 1e-6 of the smallest one, in relative
# terms, at every lambda. The data are the first set of `structured.R --overlap-n`.
#   Rscript analysis/benchmark/overlap_matched.R <gaussian|binomial|cox> <n>
#   Rscript analysis/benchmark/overlap_matched.R --merge
# One process, one thread, no other heavy job; the logistic model with n = 1e5
# takes more than an hour. Blocks go to output/overlap_matched/, the merged
# table to vignettes/articles/results/benchmark/overlap_matched.rds.
a <- commandArgs(trailingOnly = TRUE)
src <- readLines("analysis/benchmark/structured.R")         # the data, the lambda values, the objective and the timer
src[grep("^args <- commandArgs", src)] <- "args <- character(0)"
eval(parse(text = src[seq_len(grep("^run_set <- function", src) - 1)]))
runs <- 3; cap <- 5400
dir <- file.path("analysis", "benchmark", "output", "overlap_matched"); dir.create(dir, FALSE, TRUE)
if ("--merge" %in% a) {
  tab <- do.call(rbind, lapply(list.files(dir, "[.]rds$", full.names = TRUE), readRDS))
  tab <- tab[order(match(tab$family, c("gaussian", "binomial", "cox")), tab$n, tab$solver, -tab$tol), ]; rownames(tab) <- NULL
  write_results(list(table = tab, lambdas = K, cap = cap), "benchmark", "overlap_matched")
  print(tab, digits = 3)
} else {
  family <- match.arg(a[1], c("gaussian", "binomial", "cox")); n <- as.numeric(a[2])
  set.seed(make_seed("overlap_n", family, n, 1L)); d <- windows(n, 200, "direct", family); lam <- lambda_grid(d)
  venn <- function(tol) {
    ic <- family == "binomial"; cox <- family == "cox"
    arg <- list(d$x, if (cox) d$y[, 1] else d$y, group = d$groups, family = if (cox) "coxph" else family, lambda = lam / nrow(d$x),
                intercept = ic, standardize = FALSE, abs.tol = tol, rel.tol = tol, irls.tol = tol,
                maxit = if (tol < 1e-5) 100000L else 500L, irls.maxit = if (tol < 1e-5) 1000L else 100L)
    if (cox) arg$delta <- d$y[, 2]
    b <- as.matrix(do.call(vennLasso::oglasso, arg)$beta)
    list(beta = b[(nrow(b) - ncol(d$x) + 1):nrow(b), , drop = FALSE], a0 = if (ic) b[1, ] else rep(0, length(lam)))
  }
  invisible(solvers$sparsenal$fit(d, lam[1:2]))
  s <- timed(function() solvers$sparsenal$fit(d, lam)); own <- objective(d, lam, s$value)
  out <- data.frame(family = family, n = n, solver = "sparsenal", tol = NA, seconds = s$seconds, excess = 0)
  for (tol in 10^-(5:10)) {
    v <- timed(function() suppressWarnings(venn(tol))); bad <- inherits(v$value, "failed")
    o <- if (bad) NA else objective(d, lam, v$value); best <- pmin(own, o, na.rm = TRUE)
    out <- rbind(out, data.frame(family = family, n = n, solver = "vennLasso", tol = tol, seconds = v$seconds,
                                 excess = if (bad) NA else max((o - best) / abs(best))))
    out$excess[1] <- max(out$excess[1], (own - best) / abs(best))
    saveRDS(out, file.path(dir, sprintf("%s_%d.rds", family, as.integer(n))))      # each finished step
    print(out[nrow(out), ], digits = 3, row.names = FALSE)
    if (bad || out$excess[nrow(out)] <= 1e-6) break
  }
}
