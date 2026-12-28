# Refresh sparsenal's times in the scaling results after a change of its solvers,
# without repeating the long same-accuracy runs of the other packages.
#
#   Rscript analysis/benchmark/refresh_scaling.R --blocks=<folder>
#
# <folder> holds scaling/<point>__sparsenal.rds (the ladder of scaling.R) and
# defaults/scaling/<point>.rds and <point>__<solver>.rds (defaults.R, with and
# without --broad), all from one machine and session. Replaced in
# vignettes/articles/results/benchmark/scaling.rds:
#   sparsenal, every measure and target;
#   every package at its default settings, timed again in the same session.
# Kept: the other packages' times to a given accuracy. The package versions of
# those runs must equal the installed ones; the script stops otherwise.
#
# MCP has several stationary points, and two solvers (or two versions of one) can
# stop at different ones. Its accuracy is therefore the KKT residual alone, for
# every package, in the measure "matched" and in the table; the measure
# "objective" still compares the objective with that of the reference path.
source(file.path("analysis", "_common.R"))
dir <- sub("^--blocks=", "", grep("^--blocks=", commandArgs(trailingOnly = TRUE), value = TRUE))
stopifnot(length(dir) == 1L, dir.exists(dir))
old <- read_results("benchmark", "scaling"); ms <- old$measures; tab <- old$table
v <- old$versions[setdiff(names(old$versions), "sparsenal")]
now <- vapply(names(v), function(p) as.character(utils::packageVersion(p)), "")
if (!identical(unname(now), unname(v))) stop("package versions changed: ", paste(names(v)[now != v], collapse = ", "))

pick <- function(l, ok) {   # fastest row satisfying ok, as in summarize_scaling.R
  hit <- which(ok & !is.na(l$seconds)); at <- if (length(hit)) hit[which.min(l$seconds[hit])] else nrow(l)
  list(at = at, reached = length(hit) > 0)
}
within_tol <- function(x, tol) is.finite(x) & x <= tol
default_fit <- function(point, solver) {
  f <- file.path(dir, "defaults", "scaling", paste0(point, "__", solver, ".rds"))
  z <- if (file.exists(f)) readRDS(f) else readRDS(file.path(dir, "defaults", "scaling", paste0(point, ".rds")))[[solver]]
  if (!is.data.frame(z) || nrow(z) != 1L || !is.finite(z$seconds)) stop("no default fit of ", solver, " at ", point)
  z
}
accuracy <- function(point, gap, kkt) if (startsWith(point, "mcp_")) kkt else pmax(gap, kkt)
for (point in unique(ms$point)) {
  l <- readRDS(file.path(dir, "scaling", paste0(point, "__sparsenal.rds")))$ladder
  l$accuracy <- accuracy(point, l$max_gap, l$max_kkt)
  d <- default_fit(point, "sparsenal")
  # The default setting is one of the settings tried, so it also counts toward
  # the same-accuracy times (the ladder stops at its first qualifying setting).
  l <- rbind(l[, c("setting", "max_gap", "max_kkt", "n_missing", "n_higher_stationary", "seconds", "runs", "accuracy")],
             transform(d, accuracy = accuracy(point, max_gap, max_kkt))[, c("setting", "max_gap", "max_kkt", "n_missing", "n_higher_stationary", "seconds", "runs", "accuracy")])
  ok <- list(matched = within_tol(l$accuracy, 1e-6), objective = within_tol(l$max_gap, 1e-6), stationary = within_tol(l$max_kkt, 1e-6))
  for (m in names(ok)) {
    i <- which(ms$point == point & ms$solver == "sparsenal" & ms$measure == m); k <- pick(l, ok[[m]]); stopifnot(length(i) == 1L)
    ms[i, c("reached", "seconds", "setting", "gap", "kkt", "missing", "n_higher_stationary")] <-
      list(k$reached, l$seconds[k$at], l$setting[k$at], l$max_gap[k$at], l$max_kkt[k$at], l$n_missing[k$at], l$n_higher_stationary[k$at])
  }
  for (target in unique(tab$target)) {
    i <- which(tab$point == point & tab$solver == "sparsenal" & tab$target == target); k <- pick(l, within_tol(l$accuracy, target)); stopifnot(length(i) == 1L)
    tab[i, c("reached", "seconds", "runs", "setting", "accuracy", "n_higher_stationary")] <-
      list(k$reached, l$seconds[k$at], l$runs[k$at], l$setting[k$at], l$accuracy[k$at], l$n_higher_stationary[k$at])
  }
  for (solver in unique(ms$solver[ms$point == point])) {
    d <- default_fit(point, solver)
    i <- which(ms$point == point & ms$solver == solver & ms$measure == "default"); stopifnot(length(i) == 1L)
    ms[i, c("reached", "seconds", "setting", "gap", "kkt", "missing", "source")] <-
      list(TRUE, d$seconds, d$setting, d$max_gap, d$max_kkt, d$n_missing, "defaults.R")
    i <- which(tab$point == point & tab$solver == solver)
    tab[i, c("default_setting", "default_seconds", "default_accuracy", "default_gap", "default_kkt", "default_missing", "default_source")] <-
      list(d$setting, d$seconds, accuracy(point, d$max_gap, d$max_kkt), d$max_gap, d$max_kkt, d$n_missing, "defaults.R")
    if (solver == "sparsenal") next
    # As for sparsenal, the default setting counts toward the same-accuracy times.
    a <- accuracy(point, d$max_gap, d$max_kkt)
    ok <- list(matched = within_tol(a, 1e-6), objective = within_tol(d$max_gap, 1e-6), stationary = within_tol(d$max_kkt, 1e-6))
    for (m in names(ok)[unlist(ok)]) {
      i <- which(ms$point == point & ms$solver == solver & ms$measure == m); stopifnot(length(i) == 1L)
      if (!ms$reached[i] || d$seconds < ms$seconds[i])
        ms[i, c("reached", "seconds", "setting", "gap", "kkt", "missing", "n_higher_stationary", "source")] <-
          list(TRUE, d$seconds, d$setting, d$max_gap, d$max_kkt, d$n_missing, d$n_higher_stationary, "defaults.R")
    }
    for (target in unique(tab$target)) if (within_tol(a, target)) {
      i <- which(tab$point == point & tab$solver == solver & tab$target == target); stopifnot(length(i) == 1L)
      if (!tab$reached[i] || d$seconds < tab$seconds[i])
        tab[i, c("reached", "seconds", "runs", "setting", "accuracy", "n_higher_stationary")] <-
          list(TRUE, d$seconds, d$runs, d$setting, a, d$n_higher_stationary)
    }
  }
}
# The other packages' times for MCP, by the KKT residual alone. The 1e-4 target
# uses the stored runs of scaling.R where the objective had kept it unreached.
for (i in which(ms$key == "mcp_gaussian" & ms$solver != "sparsenal" & ms$measure == "matched")) {
  j <- which(ms$point == ms$point[i] & ms$solver == ms$solver[i] & ms$measure == "stationary"); stopifnot(length(j) == 1L)
  ms[i, setdiff(names(ms), "measure")] <- ms[j, setdiff(names(ms), "measure")]
  at <- which(tab$point == ms$point[i] & tab$solver == ms$solver[i])
  k <- at[tab$target[at] == 1e-6]
  tab[k, c("reached", "seconds", "setting", "accuracy", "n_higher_stationary")] <-
    list(ms$reached[i], ms$seconds[i], ms$setting[i], ms$kkt[i], ms$n_higher_stationary[i])
  k <- at[tab$target[at] == 1e-4 & !tab$reached[at]]
  if (length(k)) {
    l <- readRDS(file.path("analysis", "benchmark", "output", "scaling", paste0(ms$point[i], "__", ms$solver[i], ".rds")))$ladder
    h <- pick(l, within_tol(l$max_kkt, 1e-4))
    if (h$reached) tab[k, c("reached", "seconds", "runs", "setting", "accuracy", "n_higher_stationary")] <-
      list(TRUE, l$seconds[h$at], l$runs[h$at], l$setting[h$at], l$max_kkt[h$at], l$n_higher_stationary[h$at])
  }
}
new <- old; new$measures <- ms; new$table <- tab
new$other_run_date <- if (is.null(old$other_run_date)) old$run_date else old$other_run_date
new$run_date <- format(max(file.mtime(list.files(file.path(dir, "scaling"), "__sparsenal[.]rds$", full.names = TRUE))), "%Y-%m-%d")
new$sparsenal_lib <- NULL
w <- function(x) x[x$solver == "sparsenal" & x$measure %in% c("matched", "default"), c("point", "measure", "seconds")]
cmp <- merge(w(old$measures), w(ms), by = c("point", "measure"), suffixes = c("_old", "_new"))
cmp$ratio <- cmp$seconds_old / cmp$seconds_new
print(cmp[order(cmp$measure, cmp$point), ], digits = 3, row.names = FALSE)
write_results(new, "benchmark", "scaling", seed_info = list(rule = 'make_seed("benchmark", <point name>)'))
