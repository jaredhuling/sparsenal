# multithreaded CV arm.
#   Rscript par_arm.R --cell=<cv cell id> [--reps=5]
# For a CV cell already run by census.R, rebuild its data, folds and master grid,
# run cv.sparsenal(threads = "auto") once at the matched tol (untimed) to read the
# thread count k it actually used, then time cv.glmnet(parallel = TRUE) at the
# matched (all-folds) glmnet thresh on a doParallel PSOCK cluster of k workers
# (makePSOCKcluster: no forking). The cluster is created and glmnet loaded on it
# before timing; only the cv.glmnet call is timed; the cluster is stopped after.
# k = 1: no parallel run; the multithreaded comparison is the serial one.
#   Rscript analysis/benchmark/census/par_arm.R --cell=<cv cell id> (from the package root)
# Output: analysis/benchmark/output/census/par/<id>.rds
source(file.path("analysis", "benchmark", "census", "core.R"))
source(file.path(CENSUS, "cells.R"))
# Times are without Apple's Accelerate library, which only Macs have; accelerate.R measures the gain from it.
Sys.setenv(SPARSENAL_ACCELERATE = "0")
suppressPackageStartupMessages({ library(sparsenal); library(Matrix); library(glmnet) })
args <- commandArgs(TRUE)
argval <- function(k, default = NULL) { v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), args, value = TRUE)); if (length(v)) v else default }
id <- argval("cell"); reps <- as.integer(argval("reps", 5L))
logf <- function(...) { cat(...); flush(stdout()) }
res <- readRDS(file.path(WORK, "cells", paste0(id, ".rds")))
cells <- census_cells(); row <- cells[cells$id == id, ]; stopifnot(nrow(row) == 1L, row$mode == "cv")
ctx <- cell_context(row, FALSE); n <- length(ctx$y)
set.seed(make_seed("t22census", "folds", id)); foldid <- sample(rep(seq_len(10L), length.out = n))
stopifnot(identical(as.integer(foldid), as.integer(res$cv$foldid)))
master <- res$cv$full_grid_ladders$lambda
s_sn <- res$cv$sparsenal_matched$setting; s_gl <- res$cv$comp_matched$glmnet$setting
load_avg <- function() tryCatch(as.numeric(strsplit(trimws(gsub("[{}]", "", system("sysctl -n vm.loadavg", intern = TRUE))), " +")[[1]][1]), error = function(e) NA_real_)
other_r_excl <- function(excl) {
  ps <- system("ps -axo pid=,pcpu=,comm=", intern = TRUE); ps <- ps[grepl("/R$|exec/R$|Rscript$", ps)]
  if (!length(ps)) return(0L)
  v <- strsplit(trimws(ps), "\\s+"); pid <- as.integer(vapply(v, `[`, "", 1)); cpu <- as.numeric(vapply(v, `[`, "", 2))
  sum(cpu[!pid %in% c(Sys.getpid(), excl)] > 50)
}
out <- list(id = id, date = format(Sys.time()), commit = census_commit(), R = R.version.string,
            blas = extSoftVersion()[["BLAS"]], glmnet = as.character(packageVersion("glmnet")),
            doParallel = as.character(packageVersion("doParallel")), sparsenal_setting = s_sn, glmnet_setting = s_gl)
if (is.null(s_sn)) { logf("no sparsenal matched setting; nothing to do\n"); out$note <- "no sparsenal matched setting"
  dir.create(file.path(WORK, "par"), showWarnings = FALSE); saveRDS(out, file.path(WORK, "par", paste0(id, ".rds"))); quit(save = "no") }
# k from the matched auto run
a <- c(list(x = ctx$x, y = ctx$y), sn_args(ctx), list(parallel = FALSE, threads = "auto", foldid = foldid, tol = s_sn$tol))
set.seed(make_seed("t22census", "thin", id))
cva <- suppressWarnings(do.call(sparsenal:::cv.sparsenal, a))
ts <- cva$workflow_spec$threads; k <- as.integer(ts[["threads"]])
out$k <- k; out$sparsenal_auto_thread_stats <- ts
logf(sprintf("== %s: cv.sparsenal auto at %s used %d threads (rounds %s, threaded calls %s, serial folds %s)\n", id, s_sn$label, k,
             if ("rounds" %in% names(ts)) ts[["rounds"]] else NA, if ("threaded_calls" %in% names(ts)) ts[["threaded_calls"]] else NA,
             if ("serial_folds" %in% names(ts)) ts[["serial_folds"]] else NA))
rm(cva); gc(FALSE)
if (is.null(s_gl)) { out$note <- "glmnet has no matched setting (all-folds rule)"; logf(out$note, "\n")
} else if (k <= 1L) { out$note <- "auto used 1 thread: the multithreaded comparison is the serial one"; logf(out$note, "\n")
} else {
  ol0 <- other_r_excl(integer()); la0 <- load_avg()
  cl <- parallel::makePSOCKcluster(k)
  wp <- unlist(parallel::clusterEvalQ(cl, Sys.getpid()))
  invisible(parallel::clusterEvalQ(cl, suppressPackageStartupMessages(library(glmnet))))
  doParallel::registerDoParallel(cl)
  pg <- system(sprintf("ps -o pid=,pgid= -p %s", paste(c(Sys.getpid(), wp), collapse = ",")), intern = TRUE)
  out$process_groups <- pg
  logf("   cluster up: workers ", paste(wp, collapse = " "), "; pid/pgid: ", paste(trimws(pg), collapse = " | "), "\n")
  run <- function() glmnet::cv.glmnet(ctx$x, ctx$y, family = .fam_string(ctx) %||% ctx$fam, foldid = foldid,
                                      thresh = s_gl$thresh %||% 1e-7, maxit = s_gl$maxit %||% 1e5, lambda = master, parallel = TRUE)
  # untimed warm-up on a small subset (first-call costs on the workers)
  invisible(suppressWarnings(glmnet::cv.glmnet(ctx$x[1:min(n, 200), , drop = FALSE], ctx$y[1:min(n, 200)],
    family = .fam_string(ctx) %||% ctx$fam, nfolds = 3, parallel = TRUE)))
  times <- numeric(); ol <- ol0; la <- la0; first <- NULL
  for (r in seq_len(reps)) {
    t <- elapsed(run); times <- c(times, t$seconds); if (is.null(first)) first <- t$value
    ol <- max(ol, other_r_excl(wp)); la <- max(la, load_avg())
    logf(sprintf("   cv.glmnet parallel (%d workers, %s) run %d: %.3f s\n", k, s_gl$label, r, t$seconds))
    if (r == 1L && t$seconds > 150) reps <- min(reps, 3L)
    if (r >= reps) break
  }
  parallel::stopCluster(cl); doParallel::stopImplicitCluster()
  ser <- res$cv$comp_matched$glmnet
  out$parallel <- list(seconds = stats::median(times), times = times, runs = length(times), other_r = ol, load_avg = la,
                       workers = k, worker_pids = wp)
  # agreement with the census's sparsenal matched curve (package cvm), as a sanity check
  a2 <- res$cv$sparsenal_matched$curve
  if (!is.null(a2)) { m <- min(length(a2$cvm), length(first$cvm)); ok <- which(a2$eligible[seq_len(m)])
    out$parallel$cvm_rel_vs_sparsenal_package <- if (length(ok)) max(abs(first$cvm[ok] - a2$cvm[ok]) / abs(a2$cvm[ok])) else NA
    out$parallel$same_lambda_min_package <- isTRUE(all.equal(first$lambda.min, a2$lambda.min)) }
  logf(sprintf("   cv.glmnet parallel median %.3f s (serial census arm %.3f s; sparsenal auto %.3f s, ratio %.2f)\n",
               out$parallel$seconds, ser$seconds %||% NA, res$cv$sparsenal_matched$seconds, out$parallel$seconds / res$cv$sparsenal_matched$seconds))
}
dir.create(file.path(WORK, "par"), showWarnings = FALSE)
saveRDS(out, file.path(WORK, "par", paste0(id, ".rds")))
logf("   saved\n")
