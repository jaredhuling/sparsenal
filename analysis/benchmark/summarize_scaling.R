# Summarize the scaling benchmark (scaling.R) into the results file read by
# the package README: vignettes/articles/results/benchmark/scaling.rds.
#
#   Rscript analysis/benchmark/summarize_scaling.R [--quick]
#
# Two tables, both computed from the ladders of the scaling blocks.
#
# table: one row per problem size, solver and accuracy target. Two targets are
# reported, 1e-6 and 1e-4. A convex fit must meet the target for both the
# largest relative objective excess and the largest KKT residual. For MCP
# compare stationarity at each target and report objective excess separately.
# Select the first eligible setting in the prespecified order. When no
# setting meets the target, the row gives the time and accuracy
# of the last setting run, flagged reached = FALSE. The default-setting time
# and accuracy of each solver are kept beside it (see default below).
#
# measures: one row per problem size, solver and measure, in long form:
#   matched     objective gap and KKT residual both at most 1e-6 at every
#               lambda, KKT alone for MCP (the 1e-6 row of table).
#   objective   relative objective gap at most 1e-6 at every lambda, KKT
#               residual ignored;
#   stationary  KKT residual at most 1e-6 at every lambda, objective ignored
#               (reported for every solver; meaningful for the nonconvex MCP,
#               where solvers can stop at different stationary points);
#   default     the package's default setting. For the comparators this is the
#               first rung of the ladder (marked "(default)"). For sparsenal it
#               is the rung at the default tol of the fitting function used
#               (sparsenal() tol, fit_robust() solver_tol, read from the
#               installed package); because a ladder stops at its first
#               qualifying setting, that rung is missing when a looser tol
#               already met 1e-6, and the default fit of defaults.R
#               (output/defaults/scaling/<point>.rds) is used instead when it
#               exists (default_source records which), otherwise NA.
# For each measure the time is that of the first setting meeting it, reached
# = FALSE when none did (then the row gives the last setting run). A path that
# ended early (lambdas missing) has infinite gap and residual and meets no
# measure.
# --quick writes to analysis/benchmark/output/scaling-quick/scaling.rds instead.
source(file.path("analysis", "_common.R"))
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
odir <- file.path("analysis", "benchmark", "output", if (quick) "scaling-quick" else "scaling")
ddir <- file.path("analysis", "benchmark", "output", if (quick) "defaults-quick" else "defaults", "scaling")
m <- readRDS(file.path(odir, "merged.rds"))
fmt_tol <- function(x) format(x, scientific = TRUE)   # labels as the ladders write them, e.g. "tol = 1e-06"
sn_default_tol <- c(default = eval(formals(sparsenal::sparsenal)$tol),
                    huber = eval(formals(sparsenal::fit_robust)$solver_tol))
rd <- function(f) if (file.exists(f)) tryCatch(readRDS(f), error = function(e) NULL) else NULL

# Use the first eligible setting. The final attempt is retained if none qualify.
pick <- function(l, ok) {
  hit <- which(ok & !is.na(l$seconds))
  at <- if (length(hit)) hit[1L] else nrow(l)
  list(at = at, reached = length(hit) > 0)
}
# The default-setting row of one solver: list(row = <one-row ladder>, source = <text>), or NULL.
default_row <- function(nm, g, sv, l) {
  if (sv != "sparsenal") return(list(row = l[1, ], source = "ladder, first rung"))
  tol <- sn_default_tol[[if (g$key == "huber_lasso") "huber" else "default"]]
  i <- which(sub(" [(]default[)]$", "", l$setting) == paste("tol =", fmt_tol(tol)))
  if (length(i)) return(list(row = l[i[1], ], source = "ladder, default tol"))
  b <- rd(file.path(ddir, paste0(nm, ".rds")))
  if (!is.null(b$sparsenal) && is.data.frame(b$sparsenal)) return(list(row = b$sparsenal[1, ], source = "defaults.R"))
  NULL
}

rows <- list(); meas <- list()
for (nm in names(m$results)) {
  g <- m$grid[[nm]]; r <- m$results[[nm]]
  for (sv in setdiff(names(r), "reference")) {
    l <- r[[sv]]$ladder; l <- l[order(l$order), ]
    accuracy <- if (g$key == "mcp_gaussian") function(gap, kkt) kkt else pmax
    l$accuracy <- accuracy(l$max_gap, l$max_kkt)
    complete <- l$n_missing %in% 0L & is.finite(l$max_kkt) & is.finite(l$max_gap)
    ok_num <- function(x) complete & is.finite(x)
    dr <- default_row(nm, g, sv, l)
    dflt <- if (is.null(dr)) list(setting = NA_character_, seconds = NA_real_, gap = NA_real_, kkt = NA_real_,
                                  missing = NA_integer_, source = "not measured") else
      list(setting = dr$row$setting, seconds = dr$row$seconds, gap = dr$row$max_gap, kkt = dr$row$max_kkt,
           missing = dr$row$n_missing, source = dr$source)
    base <- data.frame(point = nm, key = g$key, n = g$spec$n, p = g$spec$p, solver = sv, stringsAsFactors = FALSE)
    for (target in c(1e-6, 1e-4)) {
      k <- pick(l, ok_num(l$accuracy) & l$accuracy <= target)
      rows[[length(rows) + 1]] <- cbind(base, data.frame(
        target = target, reached = k$reached, seconds = l$seconds[k$at], runs = l$runs[k$at],
        setting = l$setting[k$at], accuracy = l$accuracy[k$at],
        default_setting = dflt$setting, default_seconds = dflt$seconds,
        default_accuracy = accuracy(dflt$gap, dflt$kkt), default_gap = dflt$gap, default_kkt = dflt$kkt,
        default_missing = dflt$missing, default_source = dflt$source,
        n_higher_stationary = l$n_higher_stationary[k$at], other_r = max(l$other_r),
        reference_certified = sum(r$reference$certified), reference_points = length(r$reference$certified),
        stringsAsFactors = FALSE))
    }
    crit <- list(matched = ok_num(l$accuracy) & l$accuracy <= 1e-6,
                 objective = ok_num(l$max_gap) & l$max_gap <= 1e-6,
                 stationary = ok_num(l$max_kkt) & l$max_kkt <= 1e-6)
    for (ms in names(crit)) {
      k <- pick(l, crit[[ms]])
      meas[[length(meas) + 1]] <- cbind(base, data.frame(
        measure = ms, reached = k$reached, seconds = l$seconds[k$at], setting = l$setting[k$at],
        gap = l$max_gap[k$at], kkt = l$max_kkt[k$at], missing = l$n_missing[k$at],
        n_higher_stationary = l$n_higher_stationary[k$at], source = "ladder", stringsAsFactors = FALSE))
    }
    meas[[length(meas) + 1]] <- cbind(base, data.frame(
      measure = "default", reached = is.finite(dflt$seconds) && dflt$missing %in% 0L &&
        is.finite(dflt$gap) && is.finite(dflt$kkt), seconds = dflt$seconds, setting = dflt$setting,
      gap = dflt$gap, kkt = dflt$kkt, missing = dflt$missing, n_higher_stationary = NA_integer_,
      source = dflt$source, stringsAsFactors = FALSE))
  }
}
tab <- do.call(rbind, rows)
tab <- tab[order(tab$target, tab$key, tab$n, tab$p, tab$solver), ]
ms <- do.call(rbind, meas)
ms$measure <- factor(ms$measure, c("matched", "objective", "stationary", "default"))
ms <- ms[order(ms$key, ms$n, ms$p, ms$measure, ms$solver), ]
ms$measure <- as.character(ms$measure)
rownames(tab) <- rownames(ms) <- NULL
options(width = 200)
print(tab[tab$target == 1e-6, c("key", "n", "p", "solver", "reached", "seconds", "setting", "accuracy",
                                 "default_seconds", "default_accuracy", "default_source", "reference_certified")],
      row.names = FALSE)
w <- reshape(ms[, c("key", "n", "p", "solver", "measure", "seconds")], idvar = c("key", "n", "p", "solver"),
             timevar = "measure", direction = "wide")
names(w) <- sub("^seconds[.]", "", names(w))
print(w, row.names = FALSE)
cat("sparsenal default source:", paste(names(table(ms$source[ms$measure == "default" & ms$solver == "sparsenal"])),
                                       table(ms$source[ms$measure == "default" & ms$solver == "sparsenal"]), collapse = "; "), "\n")
out <- list(table = tab, measures = ms, reps = m$reps, ladder_cap = m$ladder_cap, criterion = "first qualifying setting",
            run_date = m$date, nlambda = if (quick) 10L else 50L, versions = m$versions)
# Keep the original certificate counts. For a signal, also supply a
# direct bound on the relative error in the reference objective.
ref_checks <- lapply(names(m$results), function(nm) {
  z <- m$results[[nm]]$reference
  signal <- identical(m$grid[[nm]]$key, "fused_signal")
  if (!signal || is.null(z$signal_bound)) {
    if (!all(z$certified)) stop("Inspect the reference solutions for ", nm)
    return(NULL)
  }
  stopifnot(length(z$signal_bound) == length(z$lambda),
            all(is.finite(z$signal_bound)), all(z$signal_bound >= 0),
            max(z$signal_bound) <= 1e-10, max(z$my_kkt) <= 1e-6)
  data.frame(point = nm, index = seq_along(z$lambda), lambda = z$lambda,
             certified = z$certified, kkt = z$my_kkt, relative_bound = z$signal_bound)
})
out$signal_reference <- do.call(rbind, ref_checks)
# The additional fit with early termination disabled has its own timing.
aux <- lapply(names(m$results), function(nm) {
  x <- m$results[[nm]]$adelie$complete_group_control
  if (is.null(x)) return(NULL)
  n <- length(m$results[[nm]]$reference$lambda)
  data.frame(point = nm, solver = "adelie", setting = x$setting, requested = n,
             returned = n - x$n_missing, max_gap = x$max_gap, max_kkt = x$max_kkt,
             seconds = x$seconds, runs = x$runs)
})
out$complete_group_control <- do.call(rbind, aux)
if (quick) saveRDS(out, file.path(odir, "scaling.rds")) else
  write_results(out, "benchmark", "scaling", seed_info = list(rule = 'make_seed("benchmark", <point name>)'))
