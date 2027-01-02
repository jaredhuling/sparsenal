# Accuracy and time at each package's default setting (README speed table and
# the top panels of the scaling figures; benchmark article, section "Accuracy
# at the default settings").
#
#   Rscript analysis/benchmark/defaults.R [--quick] [--part=scaling,census] [--only=<name>,...] [--reps=3] [--max-n=100000]
#
# Run from the package root, one process, under the memory guard, on a quiet
# machine (the times are wall times). No forking; every fit is serial.
#
# Part "scaling". Every point of the scaling benchmark (scaling_grid.R): the
#   same designs, seeds, 50-point lambda grids and reference fits as
#   scaling.R (reference: sparsenal at tol = 1e-10; Huber lasso: fit_robust()
#   at solver_tol = 1e-9). Each package is run once more at its default
#   setting: sparsenal at the default of its fitting function (sparsenal()
#   tol, fit_robust() solver_tol, read from the installed package), and each
#   comparator at the first entry of its ladder in run.R (glmnet thresh 1e-7,
#   grpreg and ncvreg eps 1e-4, hqreg eps 1e-7, genlasso's exact path). The
#   fit is scored by helpers.R, the residual used for the time panels, and
#   timed reps times (median). A cached reference block from scaling.R is
#   reused when its lambda grid matches; otherwise it is recomputed.
#   Every package of the point's comparator set (spec$comparators,
#   census/comp.R BENCH_COMPARATORS) is run at its registry default, each in
#   its own block <point>__<package>.rds, so the blocks of the original pair
#   stay valid. Where a default path ends early (adelie's early exit, the
#   saturation rule of ncvreg and biglasso), the row also gives the number of
#   lambdas returned and the largest residual over them (max_kkt_returned).
#
# Part "census". The lasso cells of the Gaussian, binomial and Poisson
#   families (census/cells.R). The census already records each package at
#   its default on the common grid (census.R path mode; import_census.R).
#   This part adds the out-of-the-box fit: sparsenal(x, y, family) and
#   glmnet(x, y, family) with every argument at its default, including each
#   package's own lambda sequence. Also every other package of the
#   cell's comparator set with an out-of-the-box call in the registry (COMP$<pkg>$oob:
#   adelie, biglasso, ncvreg with penalty = "lasso"), one block <id>__<package>.rds each;
#   biglasso's big.matrix copy of x is built before the timed call. Each fit is scored by census/score.R
#   against a sparsenal reference at tol = 1e-10 on that package's own
#   lambdas. glmnet may stop its sequence early (its dev.ratio rule); the
#   score covers the lambdas it returns, and the number returned is recorded.
#
# Blocks: analysis/benchmark/output/defaults/<part>/<name>.rds (quick:
# output/defaults-quick/), so a killed run resumes. The full run writes
# vignettes/articles/results/benchmark/defaults.rds through write_results();
# --quick writes output/defaults-quick/defaults.rds only.
#
# --broad adds the packages of the comparator set beyond
# the original pair (blocks <name>__<package>.rds in the same folders) and
# writes the results to defaults_broad.rds (quick: defaults-quick/
# defaults_broad.rds), never to defaults.rds, which has the two original packages. Without
# --broad only those two are run. In --broad, a package that fails gets a
# "fit failed: <message>" row and the other packages' rows are kept; each
# own-grid row records the number of lambdas requested (nlambda_requested)
# beside the number returned, and a path that ended early counts the rest as
# missing ("path ended early: k of N lambdas returned").
#
# --max-n applies only to the scaling designs. The separate census uses
# each package's own sequence of penalty values.
args <- commandArgs(trailingOnly = TRUE)
argval <- function(k, default = NULL) {
  v <- sub(paste0("^--", k, "="), "", grep(paste0("^--", k, "="), args, value = TRUE))
  if (length(v)) v else default
}
parts <- strsplit(argval("part", "scaling,census"), ",")[[1]]
broad <- "--broad" %in% args
only <- argval("only"); only <- if (is.null(only)) NULL else strsplit(only, ",")[[1]]

# run.R (functions, designs, ladders) and helpers.R; run.R reads --quick itself.
options(sparsenal.benchmark.source_only = TRUE)
source(file.path("analysis", "benchmark", "run.R"))
source(file.path("analysis", "benchmark", "scaling_grid.R"))
reps <- as.integer(argval("reps", if (quick) 1L else 3L))
droot <- file.path("analysis", "benchmark", "output", if (quick) "defaults-quick" else "defaults")
sn_tol <- eval(formals(sparsenal::sparsenal)$tol)
sn_robust_tol <- eval(formals(sparsenal::fit_robust)$solver_tol)

## ------------------------------------------------------- part: scaling
scaling_reference <- function(nm, spec, d, pr) {
  cached <- file.path("analysis", "benchmark", "output", if (quick) "scaling-quick" else "scaling",
                      paste0(nm, "__reference.rds"))
  lam <- grid_for(spec, d, pr)
  if (file.exists(cached)) {
    ref <- readRDS(cached)
    if (length(ref$lambda) == length(lam) && max(abs(ref$lambda / lam - 1)) < 1e-12) return(ref)
    logf("  cached reference has a different grid; recomputing\n")
  }
  ref_tol <- if (spec$penalty == "huber_lasso") 1e-9 else 1e-10
  t <- elapsed(function() sparsenal_fit(spec, d, pr, lam, ref_tol))
  f <- t$value
  list(lambda = lam, objective = as.numeric(f$objective), certified = as.logical(f$certified),
       seconds = t$seconds)
}

run_scaling_point <- function(nm, g) {
  spec <- g$spec
  bfile <- file.path(droot, "scaling", paste0(nm, ".rds"))
  if (file.exists(bfile)) { logf("  ", nm, ": cached\n"); z <- readRDS(bfile); return(if (broad) extra_scaling_points(nm, g, z) else z) }
  logf(sprintf("\n== %s: %s %s, n = %d, p = %d\n", nm, spec$penalty, spec$family, spec$n, spec$p))
  d <- make_design(spec, make_seed("benchmark", nm))
  pr <- make_problem(d, if (spec$penalty == "fusedreg") "fusedreg" else spec$family)
  if (spec$penalty %in% c("fused", "fusedreg")) {
    pr$D <- fusion_matrix_1d(spec$p)
    pr$Atb_scale <- if (spec$penalty == "fused") max(abs(d$y)) else max(abs(crossprod(d$x, d$y)))
  }
  ref <- scaling_reference(nm, spec, d, pr)
  lam <- ref$lambda; pens <- pen_list(spec, lam)
  default_sn <- if (spec$penalty == "huber_lasso")
    list(label = sprintf("solver_tol = %g (default)", sn_robust_tol), tol = sn_robust_tol) else
    list(label = sprintf("tol = %g (default)", sn_tol), tol = sn_tol)
  out <- list(point = nm, key = g$key, axis = g$axis, n = spec$n, p = spec$p, reference = ref[c("lambda", "certified", "seconds")])
  out$sparsenal <- run_ladder("sparsenal", list(default_sn), function(s) sparsenal_fit(spec, d, pr, lam, s$tol),
                              function(f) score_path(pr, coefs_sparsenal(f), pens), ref$objective, reps,
                              cap = Inf, log = logf)$ladder
  cmp <- spec$comparator
  out[[cmp]] <- run_ladder(cmp, ladders[[cmp]][1], function(s) comparator_fit(spec, d, pr, lam, s),
                           function(f) score_path(pr, comparator_coefs(spec, f, length(lam)), pens),
                           ref$objective, reps, cap = Inf, log = logf)$ladder
  dir.create(dirname(bfile), recursive = TRUE, showWarnings = FALSE)
  saveRDS(out, bfile)
  if (broad) extra_scaling_points(nm, g, out) else out
}

# Largest residual over the lambdas a path returned, and how many it returned.
returned_stats <- function(res) {
  k <- res$paths[[1]]$kkt
  ok <- is.finite(k)
  data.frame(n_returned = sum(ok), max_kkt_returned = if (any(ok)) max(k[ok]) else NA_real_)
}

# The other packages of the point's comparator set, one block each.
extra_scaling_points <- function(nm, g, out) {
  spec <- g$spec
  extra <- setdiff(comparators_of(spec), spec$comparator)
  if (!length(extra)) return(out)
  todo <- extra[!file.exists(file.path(droot, "scaling", paste0(nm, "__", extra, ".rds")))]
  for (cmp in setdiff(extra, todo))
    out[[cmp]] <- readRDS(file.path(droot, "scaling", paste0(nm, "__", cmp, ".rds")))
  if (length(todo)) {
    d <- make_design(spec, make_seed("benchmark", nm))
    pr <- make_problem(d, spec$family)
    ref <- scaling_reference(nm, spec, d, pr)
    lam <- ref$lambda; pens <- pen_list(spec, lam)
    ctx <- bench_ctx(spec, d, todo)
    bench_warmup(ctx, todo)
    for (cmp in todo) {
      s1 <- ladder_for(cmp, spec)[1]
      r <- tryCatch(run_ladder(cmp, s1, function(s) comparator_fit(spec, d, pr, lam, s, cmp, ctx),
                               function(f) score_path(pr, comparator_coefs(spec, f, length(lam), cmp, ctx), pens),
                               ref$objective, reps, cap = Inf, log = logf),
                    error = function(e) list(ladder = data.frame(solver = cmp, setting = s1[[1]]$label, order = 1L,
                      max_gap = Inf, max_kkt = Inf, min_gap = NA, n_lower = NA, n_higher_stationary = NA, n_missing = NA,
                      seconds = NA, runs = 0L, qualifies = FALSE, other_r = other_r_load(), error = conditionMessage(e),
                      stringsAsFactors = FALSE), paths = list()))
      blk <- cbind(r$ladder, if (length(r$paths)) returned_stats(r) else data.frame(n_returned = 0L, max_kkt_returned = NA_real_),
                   nlambda_requested = length(lam))
      saveRDS(blk, file.path(droot, "scaling", paste0(nm, "__", cmp, ".rds")))
      out[[cmp]] <- blk
    }
  }
  out
}

## -------------------------------------------------------- part: census
# The census harness (census/core.R) defines the designs (cell_context), the
# sparsenal wrapper (sn_fit), the competitor registry (COMP) and the scoring
# (make_scoring, score_cf, summarize_t22). It is sourced only for this part.
census_cells_release <- function() {
  sh <- list(gaussian = c("easy", "corr", "wide", "tall", "large", "sparse"),
             binomial = c("easy", "corr", "wide", "tall", "large", "sepa", "sparse"),
             poisson = c("easy", "corr", "wide", "tall", "sparse"))
  unlist(lapply(names(sh), function(f) sprintf("lasso__%s__%s____path", f, sh[[f]])))
}

run_census_cell <- function(id) {
  bfile <- file.path(droot, "census", paste0(id, ".rds"))
  if (file.exists(bfile)) { logf("  ", id, ": cached\n"); return(readRDS(bfile)) }
  row <- census_cells(); row <- row[row$id == id, ]
  stopifnot(nrow(row) == 1L)
  ctx <- cell_context(row, quick)
  logf(sprintf("\n== %s: n = %d, p = %d\n", id, length(ctx$y), ncol(ctx$x)))
  fam <- ctx$famkey
  fits <- list(
    sparsenal = function() suppressWarnings(sparsenal::sparsenal(ctx$x, ctx$y, family = fam)),
    glmnet = function() glmnet::glmnet(ctx$x, ctx$y, family = fam))
  coefs <- list(sparsenal = sn_cf, glmnet = function(f) list(a0 = as.numeric(f$a0), beta = as.matrix(f$beta)))
  out <- list(id = id, family = fam, design = row$design, n = length(ctx$y), p = ncol(ctx$x))
  out <- census_oob(id, row, ctx, out, fits, coefs, "base")
  dir.create(dirname(bfile), recursive = TRUE, showWarnings = FALSE)
  if (!broad) out[c("sparsenal", "glmnet")] <- lapply(out[c("sparsenal", "glmnet")], function(r) r[setdiff(names(r), "nlambda_requested")])
  saveRDS(out[c("id", "family", "design", "n", "p", names(fits))], bfile)
  out
}

# The other packages of the cell's comparator set (bench_comps, limited
# by comp_for to the packages that fit the cell), out of the box, one block each.
census_extra <- function(id, out) {
  force(out)                                      # the base block (sparsenal, glmnet) first
  row <- census_cells(); row <- row[row$id == id, ]
  cps <- intersect(setdiff(bench_comps(row$penalty, row$famkey), "glmnet"), strsplit(row$comps, ";")[[1]])
  cps <- cps[vapply(cps, function(cp) !is.null(COMP[[cp]]$oob), TRUE)]
  todo <- cps[!file.exists(file.path(droot, "census", paste0(id, "__", cps, ".rds")))]
  for (cp in setdiff(cps, todo)) out[[cp]] <- readRDS(file.path(droot, "census", paste0(id, "__", cp, ".rds")))
  if (!length(todo)) return(out)
  ctx <- cell_context(row, quick)                 # builds ctx$bigx (setup, not timed) when biglasso applies
  ctx$threads <- 1L
  bench_warmup(ctx, todo)
  fits <- lapply(stats::setNames(todo, todo), function(cp) function() COMP[[cp]]$oob(ctx))
  coefs <- lapply(stats::setNames(todo, todo), function(cp) function(f) COMP[[cp]]$cf(f, ctx))
  z <- census_oob(id, row, ctx, list(), fits, coefs, "extra")
  for (cp in todo) { saveRDS(z[[cp]], file.path(droot, "census", paste0(id, "__", cp, ".rds"))); out[[cp]] <- z[[cp]] }
  out
}

# Own lambda sequence of a fitted object (adelie stores it in state$lmdas).
.oob_lambda <- function(f) as.numeric(if (!is.null(f$lambda)) f$lambda else f$state$lmdas)
.oob_label <- function(sv) switch(sv, sparsenal = sprintf("tol = %g (default)", sn_tol),
  glmnet = "thresh = 1e-07 (default)", adelie = "all defaults (tol = 1e-07, early exit on)",
  biglasso = "all defaults (eps = 1e-07)", ncvreg = "penalty = \"lasso\", other defaults (eps = 1e-04)", "defaults")

# Number of lambdas each package's own sequence requests by default.
.oob_requested <- function(sv) switch(sv, sparsenal = as.integer(eval(formals(sparsenal::sparsenal)$nlambda)),
  glmnet = 100L, adelie = 100L, biglasso = 100L, ncvreg = 100L, NA_integer_)

census_oob <- function(id, row, ctx, out, fits, coefs, what) {
  for (sv in names(fits)) {
    z <- tryCatch(census_oob_one(sv, ctx, fits[[sv]], coefs[[sv]]), error = function(e) e)
    if (inherits(z, "error")) {
      logf(sprintf("  %-10s fit failed: %s\n", sv, conditionMessage(z)))
      z <- data.frame(solver = sv, setting = .oob_label(sv), nlambda = NA_integer_, lambda_ratio = NA_real_,
                      max_gap = Inf, max_kkt = Inf, n_lower = NA, n_missing = NA, crit = "gap+kkt",
                      reference_certified = NA, seconds = NA_real_, runs = 0L, other_r = other_r_load(),
                      nlambda_requested = .oob_requested(sv), error = conditionMessage(z), stringsAsFactors = FALSE)
    }
    out[[sv]] <- z
  }
  out
}
census_oob_one <- function(sv, ctx, fitf, coeff) {
  {
    first <- elapsed(fitf); f <- first$value
    lam <- .oob_lambda(f)
    ref <- sn_fit(ctx, lam, 1e-10)               # reference at this package's own lambdas
    sc <- make_scoring(ctx, lam, ref)
    Fref <- score_cf(sc, sn_cf(ref))[, "objective"]
    s <- summarize_t22(score_cf(sc, coeff(f)), Fref, sc$crit)
    times <- c(first$seconds, vapply(seq_len(reps - 1L), function(i) elapsed(fitf)$seconds, 0))
    req <- .oob_requested(sv)
    logf(sprintf("  %-10s %3d of %s lambdas  gap %9.2e  kkt %9.2e  %8.3f s\n", sv, length(lam), req, s$max_gap, s$max_kkt,
                 stats::median(times)))
    data.frame(solver = sv, setting = .oob_label(sv),
               nlambda = length(lam), lambda_ratio = min(lam) / max(lam),
               max_gap = s$max_gap, max_kkt = s$max_kkt, n_lower = s$n_lower,
               n_missing = s$n_missing + if (!broad || is.na(req)) 0L else max(0L, req - length(lam)), crit = sc$crit,
               reference_certified = sum(ref$certified), seconds = stats::median(times),
               runs = length(times), other_r = other_r_load(), nlambda_requested = req,
               error = NA_character_, stringsAsFactors = FALSE)
  }
}

## ------------------------------------------------------------- run
# rbind of data frames whose columns differ (the blocks of the other packages add
# n_returned and max_kkt_returned); a missing column is NA.
bind_rows_fill <- function(rows) {
  if (!length(rows)) return(NULL)
  cols <- unique(unlist(lapply(rows, names)))
  do.call(rbind, lapply(rows, function(r) { for (k in setdiff(cols, names(r))) r[[k]] <- NA; r[cols] }))
}
res <- list(scaling = NULL, census = NULL)
if ("scaling" %in% parts) {
  grid <- scaling_grid(quick)
  if (!is.null(argval("max-n"))) {
    limit <- as.numeric(argval("max-n"))
    stopifnot(length(limit) == 1L, is.finite(limit), limit > 0)
    grid <- Filter(function(g) g$spec$n <= limit, grid)
    stopifnot(length(grid) > 0L)
  }
  if (!is.null(only)) grid <- grid[intersect(names(grid), only)]
  rows <- list()
  for (nm in names(grid)) {
    z <- run_scaling_point(nm, grid[[nm]])
    for (sv in setdiff(names(z), c("point", "key", "axis", "n", "p", "reference", "setup_seconds")))
      rows[[length(rows) + 1L]] <- cbind(data.frame(point = z$point, key = z$key, axis = z$axis, n = z$n, p = z$p,
        reference_certified = sum(z$reference$certified), reference_points = length(z$reference$certified),
        stringsAsFactors = FALSE), z[[sv]])
    gc()
  }
  res$scaling <- bind_rows_fill(rows)
}
if ("census" %in% parts) {
  source(file.path("analysis", "benchmark", "census", "core.R"))
  source(file.path(CENSUS, "cells.R"))
  ids <- census_cells_release()
  if (!is.null(only)) ids <- intersect(ids, only)
  rows <- list()
  for (id in ids) {
    # the base block (sparsenal, glmnet) and the added packages are caught
    # separately, so that a failure in one keeps the other's rows
    z <- tryCatch(run_census_cell(id), error = function(e) { logf("  ", id, " ERROR ", conditionMessage(e), "\n"); NULL })
    if (broad) {
      if (is.null(z)) { rw <- census_cells(); rw <- rw[rw$id == id, ]
        z <- list(id = id, family = rw$famkey, design = rw$design, n = NA_integer_, p = NA_integer_) }
      z <- tryCatch(census_extra(id, z), error = function(e) { logf("  ", id, " added packages ERROR ", conditionMessage(e), "\n"); z })
    }
    if (is.null(z)) next
    for (sv in setdiff(names(z), c("id", "family", "design", "n", "p")))
      rows[[length(rows) + 1L]] <- cbind(data.frame(id = z$id, family = z$family, design = z$design, n = z$n, p = z$p,
                                                    stringsAsFactors = FALSE), z[[sv]])
    gc()
  }
  res$census <- bind_rows_fill(rows)
}
# Every row states why a measure is missing: a failed fit, a path with fewer
# scored lambdas than the grid, or a penalty without a KKT residual (crit "gap",
# objective excess only). A missing value without a reason stops the run.
explain <- function(d) {
  if (is.null(d)) return(d)
  err <- if (is.null(d$error)) rep(NA_character_, nrow(d)) else d$error
  crit <- if (is.null(d$crit)) rep("gap+kkt", nrow(d)) else d$crit
  req <- if (is.null(d$nlambda_requested)) rep(NA_integer_, nrow(d)) else d$nlambda_requested
  got <- if (is.null(d$nlambda)) rep(NA_integer_, nrow(d)) else d$nlambda
  d$note <- ifelse(!is.na(err), ifelse(startsWith(err, "skipped:"), err, paste("fit failed:", err)),
            ifelse(!is.na(req) & !is.na(got) & got < req,
                   sprintf("path ended early: %d of %d lambdas returned", as.integer(got), as.integer(req)),
            ifelse(!is.na(d$n_missing) & d$n_missing > 0,
                   sprintf("incomplete path: %d lambdas without a scored solution", as.integer(d$n_missing)),
            ifelse(crit == "gap", "KKT residual not defined for this penalty; objective excess only", NA_character_))))
  bad <- (!is.finite(d$max_gap) | (!is.finite(d$max_kkt) & crit != "gap")) & is.na(d$note)
  if (any(bad)) stop("missing accuracy without a reason in rows ", paste(which(bad), collapse = ", "))
  d
}
# --broad: the cached base rows of the census part (written by the run without
# --broad) get the number of lambdas requested too, and an early end counts as
# missing.
if (broad && !is.null(res$census)) {
  na <- is.na(res$census$nlambda_requested)
  res$census$nlambda_requested[na] <- vapply(res$census$solver[na], .oob_requested, 0L)
  short <- !is.na(res$census$nlambda) & res$census$nlambda < res$census$nlambda_requested
  res$census$n_missing[short & na] <- res$census$n_missing[short & na] + (res$census$nlambda_requested - res$census$nlambda)[short & na]
}
res$scaling <- explain(res$scaling); res$census <- explain(res$census)
res$meta <- list(date = format(Sys.time()), R = R.version.string, blas = basename(extSoftVersion()[["BLAS"]]),
                 cpu = tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_),
                 versions = vapply(unique(c("sparsenal", "glmnet", "grpreg", "ncvreg", "genlasso", "hqreg", unlist(BENCH_COMPARATORS))),
                                   function(p) as.character(utils::packageVersion(p)), ""),
                 reps = reps, sparsenal_tol = sn_tol, fit_robust_solver_tol = sn_robust_tol, quick = quick)
if (!is.null(res$scaling)) print(res$scaling[, c("point", "solver", "setting", "max_gap", "max_kkt", "seconds", "other_r", "note")], row.names = FALSE)
if (!is.null(res$census)) print(res$census[, c("id", "solver", "nlambda", "max_gap", "max_kkt", "seconds", "other_r", "note")], row.names = FALSE)
for (k in c("scaling", "census")) if (!is.null(res[[k]])) {
  sn <- res[[k]][res[[k]]$solver == "sparsenal", ]
  cat(sprintf("%s: %d sparsenal rows, %d with a missing KKT residual, %d of them without a stated reason\n", k, nrow(sn),
              sum(is.na(sn$max_kkt)), sum(is.na(sn$max_kkt) & is.na(sn$note))))
}
res$meta$broad <- broad
if (quick) {
  dir.create(droot, recursive = TRUE, showWarnings = FALSE)
  saveRDS(res, file.path(droot, if (broad) "defaults_broad.rds" else "defaults.rds"))
} else if (all(c("scaling", "census") %in% parts) && is.null(only)) {
  write_results(res, "benchmark", if (broad) "defaults_broad" else "defaults",
                seed_info = list(scaling = 'make_seed("benchmark", <point name>)',
                                 census = 'make_seed("t22census", design, size, family, grouped)'))
} else logf("partial run (--part or --only): blocks cached, results file not written\n")
