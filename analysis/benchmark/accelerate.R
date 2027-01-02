# The effect of Apple's Accelerate library on the times of sparsenal, and the
# fused lasso against fusednet on Linux, where neither package has that library.
#
#   Rscript analysis/benchmark/accelerate.R <point> ...            on a Mac with an Apple processor
#   Rscript analysis/benchmark/accelerate.R --linux=<BLAS> <point> ...
#   Rscript analysis/benchmark/accelerate.R --merge
#
# <point> is a point of scaling_grid.R, such as lasso_gaussian_n10000_p1000. On
# a Mac, the 50-value path of the point is computed at the default tolerance
# with the library off and on, by turns, five times each (medians). A fit
# shorter than 0.25 seconds is repeated until that time has passed, and the
# time per fit is recorded. On Linux, sparsenal at its default and fusednet over
# its settings are timed three times each on the fused lasso points; the label
# names the BLAS that R uses, which fusednet calls and sparsenal does not. The
# point with 300,000 observations is left out on Linux (memory).
#
# Run from the package root, one process, no other heavy job. Blocks go to
# analysis/benchmark/output/accelerate/, the merged tables to
# vignettes/articles/results/benchmark/accelerate.rds.
source(file.path("analysis", "_common.R"))
args <- commandArgs(trailingOnly = TRUE)
blas <- sub("^--linux=", "", grep("^--linux=", args, value = TRUE))
points <- grep("^--", args, value = TRUE, invert = TRUE)
out_dir <- file.path("analysis", "benchmark", "output", "accelerate")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Seconds per fit of f(), and its last value.
time_fit <- function(f) {
  gc(FALSE); start <- proc.time()[["elapsed"]]; k <- 0L
  repeat {
    value <- f(); k <- k + 1L; s <- proc.time()[["elapsed"]] - start
    if (s > 0.25 || k >= 50L) return(list(seconds = s / k, value = value))
  }
}

if ("--merge" %in% args) {
  f <- list.files(out_dir, "[.]rds$", full.names = TRUE); lx <- startsWith(basename(f), "linux_")
  mac <- do.call(rbind, lapply(f[!lx], readRDS)); mac$gain <- mac$off / mac$on
  linux <- do.call(rbind, lapply(f[lx], readRDS))
  print(mac, digits = 3, row.names = FALSE); print(linux, digits = 3, row.names = FALSE)
  write_results(list(mac = mac[order(mac$key, mac$n, mac$p), ], linux = linux), "benchmark", "accelerate",
                seed_info = list(rule = 'make_seed("benchmark", <point name>)'))
  quit("no")
}

if (length(blas)) {
  source(file.path("analysis", "benchmark", "helpers.R"))
  suppressPackageStartupMessages({ library(sparsenal); library(Matrix) })
  for (nm in points) {
    signal <- startsWith(nm, "fused_signal"); np <- as.numeric(regmatches(nm, gregexpr("[0-9]+", nm))[[1]])
    spec <- list(penalty = if (signal) "fused" else "fusedreg", family = "gaussian", k = 20, rho = 0.5, snr = 3,
                 structure = if (signal) "signal" else "fused_regression", n = np[1], p = np[2])
    d <- make_design(spec, make_seed("benchmark", nm)); D <- fusion_matrix_1d(spec$p); x <- if (signal) NULL else d$x
    pr <- make_problem(d, if (signal) "gaussian" else "fusedreg"); pr$D <- D
    pr$Atb_scale <- if (signal) max(abs(d$y)) else max(abs(crossprod(d$x, d$y)))
    ratio <- if (signal) 1e-3 else 0.01
    own <- function(...) sparsenal(x = x, y = d$y, penalty = "genlasso", D = D, ...)
    lmax <- own(nlambda = 50, lambda.min.ratio = ratio)$lambda[1]
    lam <- exp(seq(log(lmax), log(ratio * lmax), length.out = 50))
    other <- function(thresh) if (signal) sapply(lam, function(l) fusednet::flsa(d$y, 0, l)) else
      as.matrix(fusednet::fusednet(x, d$y, lambda1 = numeric(50), lambda2 = lam / nrow(x), intercept = FALSE,
                                   early.stop = FALSE, thresh = thresh, maxit = if (thresh == 1e-7) 1e5 else 1e7)$beta)
    score <- function(cf) score_path(pr, cf, lapply(lam, function(l) list(name = spec$penalty, lambda = l)))
    ref <- score(coefs_sparsenal(own(lambda = lam, tol = 1e-10)))[, "objective"]
    row <- function(solver, thresh, fit, coefs) {
      s <- NULL
      for (i in 1:3) { r <- time_fit(fit); s <- c(s, r$seconds); if (sum(s) > 120) break }
      sc <- score(coefs(r$value))
      data.frame(point = nm, n = np[1], p = np[2], blas = blas, solver = solver, thresh = thresh, seconds = median(s),
                 gap = max((sc[, "objective"] - ref) / abs(ref)), kkt = max(sc[, "kkt"]))
    }
    out <- row("sparsenal", 1e-6, function() own(lambda = lam), coefs_sparsenal)
    for (thresh in if (signal) 1e-7 else 10^-(7:11)) {
      r <- row("fusednet", thresh, function() other(thresh), function(b) list(a0 = numeric(50), beta = b)); out <- rbind(out, r)
      if (max(r$gap, r$kkt) <= 1e-6 || r$seconds > 60) break
    }
    print(out, digits = 3, row.names = FALSE); saveRDS(out, file.path(out_dir, sprintf("linux_%s_%s.rds", nm, blas)))
  }
  quit("no")
}

commandArgs <- function(...) character(0)            # run.R reads its own arguments
options(sparsenal.benchmark.source_only = TRUE)
source(file.path("analysis", "benchmark", "run.R")); source(file.path("analysis", "benchmark", "scaling_grid.R"))
grid <- scaling_grid(FALSE); use_library <- sparsenal:::apple_products_cpp
for (nm in points) {
  g <- grid[[nm]]; spec <- g$spec; if (is.null(spec)) stop("unknown point: ", nm)
  d <- make_design(spec, make_seed("benchmark", nm))
  pr <- make_problem(d, if (spec$penalty == "fusedreg") "fusedreg" else spec$family)
  if (spec$penalty %in% c("fused", "fusedreg")) pr$D <- fusion_matrix_1d(spec$p)
  lam <- grid_for(spec, d, pr)
  tol <- if (spec$penalty == "huber_lasso") eval(formals(sparsenal::fit_robust)$solver_tol) else
    eval(formals(sparsenal::sparsenal)$tol)
  timed <- function(on) {
    use_library(on); if (!identical(as.logical(use_library(NA)), on)) stop("Apple's library is not available")
    time_fit(function() sparsenal_fit(spec, d, pr, lam, tol))
  }
  use_library(FALSE)
  invisible(sparsenal_fit(spec, d, pr, lam, tol))
  use_library(TRUE)
  invisible(sparsenal_fit(spec, d, pr, lam, tol))
  s <- NULL
  err <- numeric()
  for (i in seq_len(5L)) {
    if ((i + match(nm, names(grid))) %% 2L == 0L) {
      off <- timed(FALSE)
      on <- timed(TRUE)
    } else {
      on <- timed(TRUE)
      off <- timed(FALSE)
    }
    a <- off$value
    b <- on$value
    stopifnot(length(a$certified) == length(lam), length(b$certified) == length(lam),
              all(a$certified), all(b$certified))
    err[i] <- max(abs(a$objective - b$objective) / abs(a$objective))
    s <- rbind(s, c(off$seconds, on$seconds))
    if (sum(s) > 120) break
  }
  out <- data.frame(point = nm, key = g$key, axis = g$axis, n = spec$n, p = spec$p,
                    off = median(s[, 1]), on = median(s[, 2]), reps = nrow(s),
                    certified = 1, objective_difference = max(err), tol = tol)
  print(out, digits = 3); saveRDS(out, file.path(out_dir, paste0(nm, ".rds"))); rm(d, pr, a, b, off, on); gc()
}
