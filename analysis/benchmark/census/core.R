# Lasso census: cell contexts, sparsenal wrappers, lambda
# grids, stage timers (functions only). Sourced by census.R, par_arm.R and
# ../defaults.R. Run from the package root.
#
# SRC is the package root (data files, analysis/_common.R and
# analysis/benchmark/helpers.R); CENSUS holds this harness; WORK holds the
# output blocks (gitignored): analysis/benchmark/output/census/.

SRC <- normalizePath(Sys.getenv("SPARSENAL_ROOT", "."), mustWork = TRUE)
CENSUS <- file.path(SRC, "analysis", "benchmark", "census")
WORK <- Sys.getenv("CENSUS_OUT", file.path(SRC, "analysis", "benchmark", "output", "census"))
# Commit of the package source being benchmarked (recorded in every result file).
census_commit <- function() {
  v <- Sys.getenv("SPARSENAL_COMMIT", "")
  if (nzchar(v)) return(v)
  v <- tryCatch(system2("git", c("-C", shQuote(SRC), "rev-parse", "HEAD"), stdout = TRUE, stderr = FALSE),
                error = function(e) character())
  if (length(v) == 1L && nzchar(v)) v else NA_character_
}
source(file.path(SRC, "analysis", "_common.R"))            # make_seed
source(file.path(SRC, "analysis", "benchmark", "helpers.R")) # score_fused, score_huber, elapsed, other_r_load
source(file.path(CENSUS, "designs.R"))
source(file.path(CENSUS, "score.R"))
source(file.path(CENSUS, "comp.R"))

# sparsenal penalty arguments for a census penalty key.
sn_args <- function(ctx) {
  pk <- ctx$penalty
  a <- switch(pk,
    lasso = list(penalty = "lasso"),
    # The census scores the penalty with gamma as given, for every family.
    mcp = list(penalty = "mcp", gamma = ctx$gamma %||% 3, gamma_scale = "none"),
    ssl = list(penalty = "ssl", lambda1 = ctx$lambda1, theta = ctx$theta),
    twin.a = list(penalty = "twin.a", tau = 0.15), twin.b = list(penalty = "twin.b", tau = 0.15),
    sgl0 = list(penalty = "sgl", groups = ctx$group, alpha = 0),
    sgl5 = list(penalty = "sgl", groups = ctx$group, alpha = 0.5),
    groupmcp = list(penalty = "groupmcp", groups = ctx$group, gamma = ctx$gamma %||% 3,
                    gamma_scale = "none"),
    grouptwin.b = list(penalty = "grouptwin.b", groups = ctx$group, tau = 0.15),
    genlasso = list(penalty = "genlasso", D = ctx$D, gamma = ctx$gratio %||% 0),
    genmcp = list(penalty = "genmcp", D = ctx$D, gamma = ctx$gamma %||% 3),
    gentwin.b = list(penalty = "gentwin.b", D = ctx$D, tau = ctx$tau),
    groupfused = list(penalty = "groupfused", D = ctx$D, d.groups = ctx$d.groups),
    groupfusedmcp = list(penalty = "groupfusedmcp", D = ctx$D, d.groups = ctx$d.groups, gamma = ctx$gamma %||% 3),
    groupfusedtwin.b = list(penalty = "groupfusedtwin.b", D = ctx$D, d.groups = ctx$d.groups, tau = ctx$tau),
    stop("no sparsenal mapping for ", pk))
  a$family <- ctx$fam
  a[!vapply(a, is.null, TRUE)]
}

sn_fit <- function(ctx, lam, tol, extra = list()) {
  if (startsWith(ctx$penalty, "huber_")) return(sn_robust(ctx, lam, tol))
  a <- sn_args(ctx)
  a <- c(list(x = ctx$x, y = ctx$y), a, if (ctx$penalty == "ssl") list(lambda0 = lam) else list(lambda = lam),
         list(tol = tol), extra)
  suppressWarnings(do.call(sparsenal:::sparsenal, a))
}

# Huber fits through fit_robust (explicit delta, decreasing lambda vector; tol is solver_tol).
sn_robust <- function(ctx, lam, tol) {
  pen <- sub("^huber_", "", ctx$penalty)
  f <- suppressWarnings(fit_robust(ctx$x, ctx$y, standardize = FALSE, penalty = pen, lambda = lam, delta = ctx$delta,
    solver_tol = tol, groups = ctx$group, D = ctx$D, d.groups = ctx$d.groups, gamma = ctx$gamma %||% 3,
    tau = if (grepl("twin", pen)) ctx$tau else NULL))
  list(a0 = as.numeric(f$intercept), beta = unname(as.matrix(f$beta)), objective = as.numeric(f$objective),
       kkt = vapply(f$audit, function(a) if (is.null(a$kkt)) NA_real_ else a$kkt, 0),
       certified = f$status == "validated_numerically", robust = f)
}

sn_cf <- function(f) list(a0 = as.numeric(f$a0), beta = as.matrix(f$beta))

# Common lambda grid: nlambda points, geometric from sparsenal's own
# lambda_max (first value of its default path) to ratio * lambda_max.
grid_t22 <- function(ctx, nlambda, ratio) {
  if (ctx$penalty == "ssl") return(seq(ctx$lambda1, max(ctx$lambda1 + 1, length(ctx$y)), length.out = nlambda))
  if (startsWith(ctx$penalty, "huber_")) {
    a0 <- huber_location(ctx$y, ctx$delta)
    lmax <- max(abs(drop(crossprod(ctx$x, pmax(-ctx$delta, pmin(ctx$delta, ctx$y - a0))))))
  } else {
    a <- c(list(x = ctx$x, y = ctx$y), sn_args(ctx), list(nlambda = 3, lambda.min.ratio = 0.5))
    lmax <- suppressWarnings(do.call(sparsenal:::sparsenal, a))$lambda[1]
  }
  exp(seq(log(lmax), log(ratio * lmax), length.out = nlambda))
}

# Scoring context for a cell at grid lam: template fit (the reference) and the
# KKT function where a residual is defined.
make_scoring <- function(ctx, lam, ref) {
  sc <- list(template = ref, x = ctx$x, y = ctx$y, lambda = lam, crit = "gap")
  pk <- ctx$penalty
  if (pk %in% c("lasso", "mcp", "ssl", "sgl0", "sgl5", "groupmcp") && !is.null(ctx$x)) {
    pr <- make_std(ctx$x, ctx$y)
    w <- if (!is.null(ctx$group)) sqrt(as.numeric(table(factor(ctx$group, levels = unique(ctx$group))))) else NULL
    gaussian_id <- ctx$fam$family == "gaussian" && ctx$fam$link == "identity"
    if (pk == "ssl" && !gaussian_id) return(sc)
    sc$crit <- "gap+kkt"
    sc$kkt_fun <- function(a0, beta, j) kkt_point(pr, a0, beta, list(name = switch(pk, sgl0 = "sgl", sgl5 = "sgl", pk),
      lambda = lam[j], gamma = ctx$gamma %||% 3, alpha = if (pk == "sgl5") 0.5 else 0, group = ctx$group, w = w,
      lambda1 = ctx$lambda1, theta = ctx$theta, family = ctx$fam))
  }
  if (pk == "genlasso" && ctx$kind %in% c("chain", "fusedreg") && (ctx$gratio %||% 0) == 0 &&
      ctx$fam$family == "gaussian") {
    pr <- if (is.null(ctx$x)) list(y = ctx$y, D = ctx$D, Atb_scale = max(abs(ctx$y))) else
      list(x = ctx$x, y = ctx$y, D = ctx$D, Atb_scale = max(abs(crossprod(ctx$x, ctx$y))))
    sc$crit <- "gap+kkt"
    sc$kkt_fun <- function(a0, beta, j) if (is.null(ctx$x)) score_fused(pr, beta, lam[j])[["kkt"]] else {
      r <- drop(pr$x %*% beta) - pr$y
      score_fused(pr, beta, lam[j], grad = drop(crossprod(pr$x, r)), loss = 0.5 * sum(r^2))[["kkt"]] }
  }
  if (pk == "huber_lasso") {
    pr <- list(x = ctx$x, y = ctx$y, delta = ctx$delta, cs = c(1, sqrt(colMeans(ctx$x^2))))
    sc$crit <- "gap+kkt"
    sc$obj_fun <- function(cf) vapply(seq_along(lam), function(j) score_huber(pr, cf$a0[j], cf$beta[, j], lam[j])[["objective"]], 0)
    sc$kkt_fun <- function(a0, beta, j) score_huber(pr, a0, beta, lam[j])[["kkt"]]
  }
  sc
}

# A path that ends early (fewer columns than lambdas: an early-exit or
# saturation rule) is scored on the points it returned; the missing points are
# NA, so the summary still counts the path as not reaching the target, and the
# returned points keep their residuals (worst KKT at a default).
score_cf <- function(sc, cf) {
  L <- length(sc$lambda)
  m <- if (is.null(cf$beta)) 0L else min(ncol(cf$beta), L)
  if (m == 0L) return(cbind(objective = rep(NA, L), kkt = rep(NA, L)))
  if (m < L) cf <- list(a0 = c(cf$a0[seq_len(m)], rep(0, L - m)),
                        beta = cbind(as.matrix(cf$beta)[, seq_len(m), drop = FALSE], matrix(0, nrow(cf$beta), L - m)))
  obj <- if (!is.null(sc$obj_fun)) sc$obj_fun(cf) else obj_eval(sc$template, sc$x, sc$y, cf$beta, cf$a0)
  kkt <- rep(NA_real_, L)
  if (!is.null(sc$kkt_fun)) for (j in seq_len(m)) kkt[j] <- sc$kkt_fun(cf$a0[j], cf$beta[, j], j)
  obj[-seq_len(m)] <- NA
  cbind(objective = obj, kkt = kkt)
}

## ------------------------------------------------------------- stage timers
# Wall-clock split of sparsenal fits by tracing the namespace's native entry
# points and its R-level certificate/refinement functions (trace() timers;
# one instrumented run, separate from the timed runs). Attribution is by the
# outermost traced call: time inside a certificate that calls an engine entry
# counts as certificate. Categories:
#   engine        first call of each *_path_cpp / *_bcd_path_cpp / *_lla_path_cpp / solve_one entry
#   second_pass   later calls of an engine entry already called in the same fit (18n second pass,
#                 restarts) and every certificate call after the second pass began
#   certificate   certify / polish / gap / refine / dual / head / zero routines
#   setup         other native calls (standardization, lambda_max, probes)
#   r_overhead    fit wall time minus all traced time
.ST <- new.env()
.stage_reset <- function() { .ST$log <- list(); .ST$depth <- 0L; .ST$fitdepth <- 0L; .ST$calls <- character(); .ST$phase2 <- FALSE }
.stage_cat <- function(fn) {
  if (grepl("lambda_max|standardize|probe|_check$", fn)) return("setup")
  if (grepl("certif|polish|gap|refine|dual|_head|zero|\\.ncg_certify|\\.refined_path_stop", fn)) return("certificate")
  if (grepl("(_path_cpp|_solve_one_cpp|_stage_cpp|_solve_cpp)$", fn)) return("engine")
  "setup"
}
.stage_enter <- function(fn) {
  if (fn == "sparsenal") {
    .ST$fitdepth <- .ST$fitdepth + 1L
    if (.ST$fitdepth == 1L) { .ST$calls <- character(); .ST$phase2 <- FALSE
      .ST$log[[length(.ST$log) + 1L]] <- list(fn = "sparsenal", cat = "fit", t0 = proc.time()[["elapsed"]], t1 = NA) }
    return(invisible())
  }
  .ST$depth <- .ST$depth + 1L
  if (.ST$depth == 1L) {
    cat <- .stage_cat(fn)
    if (cat == "engine") { if (fn %in% .ST$calls) .ST$phase2 <- TRUE; .ST$calls <- c(.ST$calls, fn) }
    if (.ST$phase2 && cat %in% c("engine", "certificate")) cat <- paste0("second_pass_", cat)
    .ST$log[[length(.ST$log) + 1L]] <- list(fn = fn, cat = cat, t0 = proc.time()[["elapsed"]], t1 = NA)
  }
}
.stage_exit <- function(fn) {
  if (fn == "sparsenal") {
    if (.ST$fitdepth == 1L) for (i in rev(seq_along(.ST$log))) if (.ST$log[[i]]$fn == "sparsenal" && is.na(.ST$log[[i]]$t1)) {
      .ST$log[[i]]$t1 <- proc.time()[["elapsed"]]; break }
    .ST$fitdepth <- .ST$fitdepth - 1L
    return(invisible())
  }
  if (.ST$depth == 1L) .ST$log[[length(.ST$log)]]$t1 <- proc.time()[["elapsed"]]
  .ST$depth <- .ST$depth - 1L
}
stage_instrument <- function() {
  ns <- asNamespace("sparsenal")
  fns <- ls(ns, all.names = TRUE)
  fns <- fns[vapply(fns, function(f) is.function(get(f, ns)), TRUE)]
  native <- grep("_cpp$", fns, value = TRUE)
  rcert <- grep("^\\.(coef_|genlasso_gap|genlasso_polish$|genlasso_glm_gap|groupfused_gap|groupfused_head|groupfused_zero|ncg_certify|refined_path_stop|lasso_relative_gap|genlasso_head_)", fns, value = TRUE)
  traced <- unique(c("sparsenal", native, rcert))
  for (f in traced) suppressMessages(trace(f, where = ns, print = FALSE,
    tracer = bquote(.stage_enter(.(f))), exit = bquote(.stage_exit(.(f)))))
  invisible(traced)
}
stage_summary <- function(total = NULL) {
  L <- .ST$log
  if (!length(L)) return(NULL)
  d <- data.frame(fn = vapply(L, `[[`, "", "fn"), cat = vapply(L, `[[`, "", "cat"),
                  sec = vapply(L, function(z) z$t1 - z$t0, 0), stringsAsFactors = FALSE)
  fits <- d$sec[d$cat == "fit"]
  inner <- d[d$cat != "fit", ]
  by <- tapply(inner$sec, inner$cat, sum)
  out <- c(fits_n = length(fits), fit_wall = sum(fits), by)
  out["r_overhead"] <- sum(fits) - sum(by)
  if (!is.null(total)) out["outside_fits"] <- total - sum(fits)
  list(summary = out, calls = d)
}
