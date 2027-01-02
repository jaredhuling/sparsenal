# Put new fused lasso times of sparsenal and fusednet into the scaling results,
# without repeating the long runs of genlasso.
#
#   Rscript analysis/benchmark/refresh_fused.R --blocks=<folder> --defaults=<folder>
#
# <folder> holds <point>__sparsenal.rds and <point>__fusednet.rds of scaling.R for the points
# of fused_signal and fused_regression, timed in one session. In
# vignettes/articles/results/benchmark/scaling.rds the rows of both packages at
# these points are replaced. The default sparsenal time and scores come
# from the same call recorded by defaults.R in the supplied folder.
source(file.path("analysis", "_common.R"))
arg <- function(k) sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), commandArgs(trailingOnly = TRUE), value = TRUE))
dir <- arg("blocks"); acc <- arg("defaults"); stopifnot(length(dir) == 1L, dir.exists(dir), length(acc) == 1L, dir.exists(acc))
old <- read_results("benchmark", "scaling"); ms <- old$measures; tab <- old$table
points <- unique(ms$point[ms$key %in% c("fused_signal", "fused_regression")])
pick <- function(l, ok) { hit <- which(ok & !is.na(l$seconds)); list(at = if (length(hit)) hit[1L] else nrow(l), reached = length(hit) > 0) }
new_ms <- new_tab <- list()
for (point in points) for (solver in c("sparsenal", "fusednet")) {
  l <- readRDS(file.path(dir, paste0(point, "__", solver, ".rds")))$ladder; l <- l[order(l$order), ]
  stopifnot(all(l$other_r == 0)); l$accuracy <- pmax(l$max_gap, l$max_kkt)
  d <- l[1, ]
  if (solver == "sparsenal") {
    d <- readRDS(file.path(acc, paste0(point, ".rds")))$sparsenal
    stopifnot(nrow(d) == 1L, d$solver == "sparsenal", d$other_r == 0, d$runs >= 3L)
    d$accuracy <- pmax(d$max_gap, d$max_kkt)
  }
  complete <- l$n_missing %in% 0L & is.finite(l$max_gap) & is.finite(l$max_kkt)
  l$accuracy[!complete] <- Inf
  d_ok <- d$n_missing %in% 0L && is.finite(d$accuracy) && is.finite(d$seconds)
  one <- function(measure, ok, src = "ladder") { k <- pick(l, complete & ok)
    data.frame(point = point, ms[match(point, ms$point), c("key", "n", "p")], solver = solver, measure = measure, reached = k$reached, seconds = l$seconds[k$at],
      setting = l$setting[k$at], gap = l$max_gap[k$at], kkt = l$max_kkt[k$at], missing = l$n_missing[k$at], n_higher_stationary = l$n_higher_stationary[k$at], source = src) }
  def <- one("default", TRUE, if (solver == "sparsenal") "defaults.R" else "ladder"); def[c("reached", "seconds", "setting", "gap", "kkt", "missing", "n_higher_stationary")] <-
    list(d_ok, d$seconds, d$setting, d$max_gap, d$max_kkt, d$n_missing, NA_integer_)
  new_ms[[length(new_ms) + 1L]] <- rbind(one("matched", l$accuracy <= 1e-6), one("objective", l$max_gap <= 1e-6), one("stationary", l$max_kkt <= 1e-6), def)[names(ms)]
  for (target in unique(tab$target)) {
    k <- pick(l, l$accuracy <= target); z <- tab[tab$point == point & tab$solver == "sparsenal" & tab$target == target, ]; stopifnot(nrow(z) == 1L)
    z[c("solver", "reached", "seconds", "runs", "setting", "accuracy", "default_setting", "default_seconds", "default_accuracy", "default_gap", "default_kkt",
        "default_missing", "default_source", "n_higher_stationary", "other_r")] <-
      list(solver, k$reached, l$seconds[k$at], l$runs[k$at], l$setting[k$at], l$accuracy[k$at], d$setting, d$seconds, d$accuracy, d$max_gap, d$max_kkt,
           d$n_missing, def$source, l$n_higher_stationary[k$at], 0L)
    new_tab[[length(new_tab) + 1L]] <- z
  }
}
gone <- function(x) x$point %in% points & x$solver %in% c("sparsenal", "fusednet")
new <- old
# A refresh combines measurements from two builds.
new$baseline_revision <- old$revision
new$revision <- new$termination <- NULL
new$measures <- rbind(ms[!gone(ms), ], do.call(rbind, new_ms)); new$table <- rbind(tab[!gone(tab), ], do.call(rbind, new_tab))
new$measures <- new$measures[with(new$measures, order(key, n, p, factor(measure, c("matched", "objective", "stationary", "default")), solver)), ]
new$table <- new$table[with(new$table, order(target, key, n, p, solver)), ]; rownames(new$measures) <- rownames(new$table) <- NULL
new$versions[["fusednet"]] <- as.character(utils::packageVersion("fusednet"))
new$fused_run_date <- format(max(file.mtime(list.files(dir, "[.]rds$", full.names = TRUE))), "%Y-%m-%d")
z <- new$measures[new$measures$point %in% points & new$measures$measure %in% c("matched", "default"), c("point", "measure", "solver", "reached", "seconds")]
print(reshape(z[c("point", "measure", "solver", "seconds")], idvar = c("point", "measure"), timevar = "solver", direction = "wide"), digits = 3, row.names = FALSE)
write_results(new, "benchmark", "scaling", seed_info = list(rule = 'make_seed("benchmark", <point name>)'))
