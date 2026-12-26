# Summarize the broad census lasso path cells (census.R --guards, blocks in
# analysis/benchmark/output/census-broad/cells/) into
# vignettes/articles/results/benchmark/census_path.rds for the README and the
# benchmark article.
#
#   Rscript analysis/benchmark/census/summarize_path.R     (run from the package root)
#
#   Rscript analysis/benchmark/census/summarize_path.R --sparsenal=<cells folder> --defaults=<census folder>
#
# replaces only sparsenal's rows, after a change of its solvers, by runs of
# census.R without the other packages (T22_COMPS=none), and the lasso cells of
# defaults.rds by new runs of defaults.R --part=census (both packages). The
# other packages' rows of census_path.rds stay as they are.
#
# One row per cell and package, with three measures, as in
# summarize_scaling.R:
#   matched    the first ladder setting whose largest relative objective excess
#              and largest normalized KKT residual over the path are both at
#              most 1e-6 (median of 5 timing runs);
#   objective  the fastest setting whose relative objective excess alone is at
#              most 1e-6 (one timing run, except at the matched setting);
#   default    the package's default setting (median of 5 timing runs), with
#              its largest KKT residual and objective excess over the lambdas
#              it returned, and the number returned.
# A package that did not reach a measure gets seconds NA and reached FALSE.
# Cells still being run are absent. EXCLUDE lists package and cell pairs whose
# blocks are known to be invalid; they are dropped here and recorded in the
# results file.
source(file.path("analysis", "_common.R"))
arg <- function(k) sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), commandArgs(trailingOnly = TRUE), value = TRUE))
only_sn <- length(arg("sparsenal")) == 1L
cdir <- if (only_sn) arg("sparsenal") else file.path("analysis", "benchmark", "output", "census-broad", "cells")
# adelie's ladder in these cells was ended by the stall rule before the
# 2026-11-18 harness fix (its default and its same-tolerance "no early exit"
# setting were compared); the cells are rerun with --force.
EXCLUDE <- data.frame(cell = c("lasso__gaussian__easy____path", "lasso__gaussian__corr____path",
                               "lasso__gaussian__tall____path", "lasso__binomial__easy____path"),
                      solver = "adelie", reason = "ladder ended by the pre-fix stall rule; pending rerun",
                      stringsAsFactors = FALSE)
TARGET <- 1e-6

`%||%` <- function(a, b) if (is.null(a)) b else a
rows <- list()
for (f in sort(list.files(cdir, pattern = "^lasso__.*__path\\.rds$", full.names = TRUE))) {
  r <- readRDS(f); id <- r$row$id; sv <- r$path$solvers; nl <- length(r$path$lambda)
  for (p in names(sv)) {
    if (any(EXCLUDE$cell == id & EXCLUDE$solver == p)) next
    z <- sv[[p]]; lad <- Filter(function(l) is.null(l$error) && is.finite(l$seconds %||% NA), z$ladder)
    gap <- unname(vapply(lad, function(l) l$max_gap, 0)); kkt <- unname(vapply(lad, function(l) l$max_kkt, 0))
    qm <- which(gap <= TARGET & kkt <= TARGET)[1]
    qo <- which(gap <= TARGET); qo <- if (length(qo)) qo[which.min(vapply(lad[qo], function(l) l$seconds, 0))] else NA_integer_
    dk <- z$default$score
    rows[[length(rows) + 1L]] <- data.frame(
      cell = id, family = r$row$famkey, design = r$row$design, n = r$n, p = r$p, solver = p, nlambda = nl,
      matched_reached = !is.na(qm), matched_seconds = if (is.na(qm)) NA_real_ else lad[[qm]]$seconds,
      matched_setting = if (is.na(qm)) NA_character_ else lad[[qm]]$setting$label,
      objective_reached = !is.na(qo), objective_seconds = if (is.na(qo)) NA_real_ else lad[[qo]]$seconds,
      objective_setting = if (is.na(qo)) NA_character_ else lad[[qo]]$setting$label,
      objective_kkt = if (is.na(qo)) NA_real_ else kkt[qo], objective_runs = if (is.na(qo)) NA_integer_ else lad[[qo]]$runs,
      default_seconds = z$default$seconds %||% NA_real_,
      default_kkt = if (is.null(dk)) NA_real_ else max(dk$kkt[is.finite(dk$kkt)]),
      default_gap = if (is.null(dk)) NA_real_ else max(dk$gap[is.finite(dk$gap)]),
      default_returned = if (is.null(dk)) NA_integer_ else sum(is.finite(dk$kkt)),
      tightest_setting = if (length(lad)) lad[[length(lad)]]$setting$label else NA_character_,
      tightest_seconds = if (length(lad)) lad[[length(lad)]]$seconds else NA_real_,
      tightest_gap = if (length(lad)) gap[length(lad)] else NA_real_,
      tightest_kkt = if (length(lad)) kkt[length(lad)] else NA_real_,
      floor = !is.null(z$floor), other_r = max(z$default$other_r %||% 0, vapply(lad, function(l) l$other_r %||% 0, 0)),
      date = r$meta$date, commit = r$meta$commit, row.names = NULL, stringsAsFactors = FALSE)
  }
}
tab <- do.call(rbind, rows)
if (only_sn) {
  old <- read_results("benchmark", "census_path")$table; at <- which(old$solver == "sparsenal")
  tab <- tab[match(old$cell[at], tab$cell), ]
  stopifnot(!anyNA(tab$cell), all(tab$solver == "sparsenal"), identical(tab$n, old$n[at]), identical(tab$p, old$p[at]))
  old[at, names(tab)] <- tab; tab <- old
}
sn <- tab[tab$solver == "sparsenal", ]
stopifnot(all(sn$matched_reached), all(sn$default_returned == sn$nlambda), all(sn$default_kkt <= TARGET))
options(width = 220)
print(tab[, c("family", "design", "solver", "matched_seconds", "objective_seconds", "objective_kkt", "default_seconds",
              "default_kkt", "default_gap", "default_returned", "matched_setting")], row.names = FALSE, digits = 3)
write_results(list(table = tab, excluded = EXCLUDE, target = TARGET), "benchmark", "census_path",
              seed_info = list(census = 'make_seed("t22census", design, size, family, grouped)'))

if (length(arg("defaults")) == 1L) {
  d <- read_results("benchmark", "defaults")
  for (id in unique(d$census$id)) {
    b <- readRDS(file.path(arg("defaults"), paste0(id, ".rds")))
    for (s in c("sparsenal", "glmnet")) {
      i <- which(d$census$id == id & d$census$solver == s); z <- b[[s]]
      stopifnot(length(i) == 1L, nrow(z) == 1L, is.finite(z$seconds), z$n_missing == 0, b$n == d$census$n[i], b$p == d$census$p[i])
      k <- intersect(names(z), names(d$census)); d$census[i, k] <- z[k]
    }
  }
  d$meta$census_date <- format(Sys.Date())
  print(d$census[, c("id", "solver", "nlambda", "max_kkt", "seconds")], row.names = FALSE, digits = 3)
  write_results(d, "benchmark", "defaults", seed_info = attr(d, "seed_info"))
}
