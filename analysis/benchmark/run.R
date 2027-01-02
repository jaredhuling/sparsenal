# Matched-accuracy speed benchmark: sparsenal against glmnet, grpreg, ncvreg,
# SSLASSO and genlasso on simulated designs, one per penalty family (hqreg,
# for the Huber lasso, is used by scaling.R only). A design spec may also name
# a comparator set (spec$comparators, from BENCH_COMPARATORS in
# census/comp.R); the packages beyond spec$comparator are fit through the
# registry COMP of comp.R with their registry ladders (scaling.R and
# defaults.R use this for the lasso and group lasso points).
#
#   Rscript analysis/benchmark/run.R [--quick] [--only=<design>,...]
#
# Run from the package root, one process, under the memory guard (see
# analysis/README.md and analysis/benchmark/README.md). No other heavy job
# should run during the full run, because the article reports wall times.
# --quick shrinks every design, uses three ladder points and one timing run,
# and writes to analysis/benchmark/output/quick/ (not read by the article).
# The full run caches one block per design and solver in
# analysis/benchmark/output/full/, so a killed run resumes where it stopped.
#
# Matched-accuracy rule (task brief):
#  1. the reference objective at each lambda comes from sparsenal at tol = 1e-10
#     (Huber lasso: fit_robust() solver_tol = 1e-9, see the reference block);
#  2. each solver, sparsenal included, runs over a ladder of tightening tolerances;
#  3. the reported time is the first ladder point whose largest relative
#     objective gap over the path is at most 1e-6 and whose largest KKT residual,
#     by sparsenal's definition (helpers.R), is at most 1e-6;
#  4. if no point qualifies, the solver is "not reached", with its best gap.
# Each ladder ends at its first qualifying point. (The sparsenal and glmnet
# ladders of the binomial lasso ran to the end before this rule was added; the
# extra points only add to the figure.)
#
# Memory: the largest design is the Gaussian lasso with n = 10000, p = 2000;
# x, the standardized copy and the scaled copy are 160 MB each, and sparsenal
# and glmnet each hold one or two more (peak about 1.5 GB). The cap passed to
# the memory guard is 6000 MB.
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "benchmark", "helpers.R"))
# The comparator registry (fit, coefficient map, ladder and default of each
# package) and the benchmark comparator set BENCH_COMPARATORS.
source(file.path("analysis", "benchmark", "census", "comp.R"))
# Times are without Apple's Accelerate library, which only Macs have; accelerate.R measures the gain from it.
Sys.setenv(SPARSENAL_ACCELERATE = "0")
suppressPackageStartupMessages({
  library(sparsenal)
  library(Matrix)
  library(glmnet)
  library(grpreg)
  library(ncvreg)
  library(SSLASSO)
  library(genlasso)
  library(hqreg)
})
args <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
only <- sub("^--only=", "", grep("^--only=", args, value = TRUE))
only <- if (length(only)) strsplit(only, ",")[[1]] else NULL
reps <- if (quick) 1L else 5L
ladder_retime <- "every"   # run_ladder() protocol; scaling.R --retime=qualifying sets the census protocol
only_solvers <- NULL       # packages to time, NULL for all; scaling.R --solvers
ladder_guards <- FALSE     # stall rule and predicted-cap skip (helpers.R); scaling.R --guards
ladder_cap <- 300   # seconds; a first run above this without qualifying ends a ladder (scaling.R lowers it)
odir <- file.path("analysis", "benchmark", "output", if (quick) "quick" else "full")
dir.create(odir, recursive = TRUE, showWarnings = FALSE)
logf <- function(...) { cat(...); flush(stdout()) }

## ------------------------------------------------------------ the designs
# shape: tall (n > p), wide (p > n), large (n p >= 2e7), signal (x = NULL, n = p). nlambda points on a
# geometric grid from lambda_max down to ratio * lambda_max.
designs <- list(
  lasso_gaussian = list(penalty = "lasso", family = "gaussian", shape = "large",
    n = 10000, p = 2000, k = 40, rho = 0.5, snr = 3, structure = "factor",
    nlambda = 50, ratio = 1e-3, comparator = "glmnet"),
  lasso_binomial = list(penalty = "lasso", family = "binomial", shape = "wide",
    n = 500, p = 10000, k = 20, rho = 0.5, eta_sd = 2, structure = "factor",
    nlambda = 50, ratio = 0.02, comparator = "glmnet"),
  group_gaussian = list(penalty = "group", family = "gaussian", shape = "tall",
    n = 10000, p = 1000, k = 50, group_size = 5, rho = 0.5, snr = 3,
    structure = "orthonormal_groups", nlambda = 50, ratio = 1e-3, comparator = "grpreg"),
  mcp_gaussian = list(penalty = "mcp", family = "gaussian", shape = "wide",
    n = 500, p = 5000, k = 20, rho = 0.5, snr = 3, structure = "factor", gamma = 3,
    nlambda = 50, ratio = 0.05, comparator = "ncvreg"),
  mcp_binomial = list(penalty = "mcp", family = "binomial", shape = "tall",
    n = 5000, p = 500, k = 20, rho = 0.5, eta_sd = 2, structure = "factor", gamma = 3,
    nlambda = 50, ratio = 0.01, comparator = "ncvreg"),
  ssl_gaussian = list(penalty = "ssl", family = "gaussian", shape = "wide",
    n = 500, p = 2000, k = 20, rho = 0.5, snr = 3, structure = "standardized",
    lambda1 = 1, theta = 0.5, nlambda = 50, comparator = "SSLASSO"),
  twin_gaussian = list(penalty = "twin.b", family = "gaussian", shape = "tall",
    n = 5000, p = 500, k = 20, rho = 0.5, snr = 3, structure = "factor", tau = 0.15,
    nlambda = 50, ratio = 0.01, comparator = NA),
  fused_signal = list(penalty = "fused", family = "gaussian", shape = "signal",
    n = 10000, p = 10000, k = 20, structure = "signal", nlambda = 50, ratio = 1e-3,
    comparator = "genlasso")
)
if (quick) {
  shrink <- list(lasso_gaussian = c(1000, 200), lasso_binomial = c(200, 1000),
                 group_gaussian = c(1000, 100), mcp_gaussian = c(200, 1000),
                 mcp_binomial = c(1000, 100), ssl_gaussian = c(200, 400),
                 twin_gaussian = c(1000, 100), fused_signal = c(1000, 1000))
  for (nm in names(designs)) {
    designs[[nm]]$n <- shrink[[nm]][1]; designs[[nm]]$p <- shrink[[nm]][2]
    designs[[nm]]$nlambda <- 10
  }
}
if (!is.null(only)) designs <- designs[only]

## ------------------------------------------------------------ the ladders
tols <- c(1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
ladders <- list(
  sparsenal = lapply(tols, function(t) list(label = sprintf("tol = %g", t), tol = t)),
  glmnet = c(list(list(label = "thresh = 1e-07 (default)", thresh = 1e-7, maxit = 1e5)),
             lapply(8:14, function(e) list(label = sprintf("thresh = 1e-%02d", e),
                                           thresh = 10^-e, maxit = 1e7))),
  grpreg = c(list(list(label = "eps = 1e-04 (default)", eps = 1e-4, max.iter = 1e4)),
             lapply(5:10, function(e) list(label = sprintf("eps = 1e-%02d", e),
                                           eps = 10^-e, max.iter = 1e6))),
  ncvreg = c(list(list(label = "eps = 1e-04 (default)", eps = 1e-4, max.iter = 1e4)),
             lapply(5:10, function(e) list(label = sprintf("eps = 1e-%02d", e),
                                           eps = 10^-e, max.iter = 1e6))),
  SSLASSO = c(list(list(label = "eps = 1e-03 (default)", eps = 1e-3, max.iter = 500)),
              lapply(4:9, function(e) list(label = sprintf("eps = 1e-%02d", e),
                                           eps = 10^-e, max.iter = 1e5))),
  genlasso = list(list(label = "exact path (default)")),
  hqreg = c(list(list(label = "eps = 1e-07 (default)", eps = 1e-7, max.iter = 1e4)),
            lapply(8:14, function(e) list(label = sprintf("eps = 1e-%02d", e),
                                          eps = 10^-e, max.iter = 1e6)))
)
if (quick) ladders <- lapply(ladders, function(l) l[unique(c(1, ceiling(length(l) / 2), length(l)))])
# Ladder of a solver: run.R's own ladders above for sparsenal and the design's
# own comparator (spec$comparator), else the registry's (comp.R), shrunk the
# same way under --quick. Only the sparsenal sequence starts at settings
# looser than the package default. (ncvreg has
# both: run.R's MCP ladder, and the registry ladder used when it is an added
# lasso comparator.)
ladder_for <- function(sv, spec = NULL) {
  if (sv == "sparsenal" || (!is.null(spec) && identical(sv, spec$comparator)) || is.null(COMP[[sv]]$ladder))
    return(ladders[[sv]])
  l <- COMP[[sv]]$ladder
  if (is.null(l)) stop("no ladder for ", sv)
  if (quick) l[unique(c(1, ceiling(length(l) / 2), length(l)))] else l
}

## ------------------------------------------------------------- one design
grid_for <- function(spec, d, pr) {
  if (spec$penalty == "ssl") return(seq(spec$lambda1, spec$n, length.out = spec$nlambda))
  if (spec$penalty == "huber_lasso") {
    # Raw-sum Huber lasso: beta = 0 is optimal iff |x_j' psi_delta(y - a0)| <=
    # lambda for all j, with a0 the Huber location estimate of y.
    a0 <- huber_location(d$y, d$delta)
    lmax <- max(abs(drop(crossprod(d$x, pmax(-d$delta, pmin(d$delta, d$y - a0))))))
    return(exp(seq(log(lmax), log(spec$ratio * lmax), length.out = spec$nlambda)))
  }
  if (spec$penalty %in% c("twin.b", "fused", "fusedreg")) {
    f <- if (spec$penalty == "fused")
      sparsenal(x = NULL, y = d$y, penalty = "genlasso", D = pr$D, nlambda = spec$nlambda,
                lambda.min.ratio = spec$ratio)
    else if (spec$penalty == "fusedreg")
      sparsenal(d$x, d$y, penalty = "genlasso", D = pr$D, nlambda = spec$nlambda,
                lambda.min.ratio = spec$ratio)
    else suppressWarnings(sparsenal(d$x, d$y, penalty = spec$penalty, tau = spec$tau,
                                    nlambda = spec$nlambda, lambda.min.ratio = spec$ratio))
    lmax <- f$lambda[1]
  } else if (spec$family == "gaussian") {
    s <- abs(drop(crossprod(pr$A, pr$bb)))
    lmax <- if (spec$penalty == "group")
      max(sqrt(as.numeric(rowsum(s^2, pr$group))) / sqrt(spec$group_size)) else max(s)
  } else {
    lmax <- max(abs(drop(crossprod(pr$Xs, d$y - mean(d$y))))) / spec$n
  }
  exp(seq(log(lmax), log(spec$ratio * lmax), length.out = spec$nlambda))
}

pen_list <- function(spec, lam) lapply(lam, function(l) switch(spec$penalty,
  lasso = list(name = "lasso", lambda = l),
  group = list(name = "group", lambda = l),
  mcp = list(name = "mcp", lambda = l, gamma = spec$gamma),
  ssl = list(name = "ssl", lambda = l, lambda1 = spec$lambda1, theta = spec$theta),
  fused = list(name = "fused", lambda = l),
  fusedreg = list(name = "fusedreg", lambda = l),
  twin.b = list(name = "twin", lambda = l),
  huber_lasso = list(name = "huber_lasso", lambda = l)))

sparsenal_fit <- function(spec, d, pr, lam, tol) suppressWarnings(switch(spec$penalty,
  lasso = sparsenal(d$x, d$y, family = spec$family, lambda = lam, tol = tol),
  group = sparsenal(d$x, d$y, penalty = "group", groups = d$group, lambda = lam, tol = tol),
  mcp = sparsenal(d$x, d$y, family = spec$family, penalty = "mcp", gamma = spec$gamma,
                  gamma_scale = "none", lambda = lam, tol = tol),
  ssl = sparsenal(d$x, d$y, penalty = "ssl", lambda0 = lam, lambda1 = spec$lambda1,
                  theta = spec$theta, tol = tol),
  twin.b = sparsenal(d$x, d$y, penalty = "twin.b", tau = spec$tau, lambda = lam, tol = tol),
  fused = sparsenal(x = NULL, y = d$y, penalty = "genlasso", D = pr$D, lambda = lam, tol = tol),
  fusedreg = sparsenal(d$x, d$y, penalty = "genlasso", D = pr$D, lambda = lam, tol = tol),
  huber_lasso = huber_path(d, lam, tol)))

# The Huber lasso path is one fit_robust() call with the decreasing lambda
# vector, each point warm-started from the previous one; tol is fit_robust()'s
# solver_tol, and every point must still pass the original-Huber audit
# (default audit_tol = 1e-6) on its own.
huber_path <- function(d, lam, tol) {
  f <- fit_robust(d$x, d$y, penalty = "lasso", lambda = lam, delta = d$delta, solver_tol = tol, standardize = FALSE)
  list(a0 = as.numeric(f$intercept), beta = unname(as.matrix(f$beta)),
       objective = as.numeric(f$objective),
       kkt = vapply(f$audit, function(a) if (is.null(a$kkt)) NA_real_ else a$kkt, 0),
       certified = f$status == "validated_numerically",
       algorithm = vapply(f$fits, function(g) paste(g$solver_algorithms, collapse = "+"), ""))
}

# Comparators of a design: spec$comparators (the benchmark set, comp.R) when
# present, else the single spec$comparator. The design's own comparator is fit
# by comparator_fit() below; every other package through the registry COMP
# with the context of bench_ctx().
comparators_of <- function(spec) { cm <- spec$comparators %||% spec$comparator; cm[!is.na(cm)] }

# Registry context of a design, built once per design before any timed fit.
# biglasso takes a big.matrix copy of x; building it is setup and is not timed
# (its time is recorded as bigx_seconds). threads = 1: every fit is serial.
bench_ctx <- function(spec, d, solvers) {
  ctx <- list(x = d$x, y = d$y, famkey = spec$family, penalty = spec$penalty, group = d$group,
              gamma = spec$gamma, threads = 1L,
              fam = switch(spec$family, gaussian = stats::gaussian(), binomial = stats::binomial(),
                           poisson = stats::poisson(), NULL))
  if ("biglasso" %in% solvers) {
    t0 <- proc.time()[["elapsed"]]
    ctx$bigx <- bigmemory::as.big.matrix(d$x)
    ctx$bigx_seconds <- proc.time()[["elapsed"]] - t0
  }
  ctx
}

# One untimed fit of each registry package on a corner of the data (at most
# 60 rows and 10 columns, 3 lambdas), once per process, so that first-call
# costs (loading the namespace, C++ module setup) stay out of the first timed run.
.warmed <- new.env()
bench_warmup <- function(ctx, solvers) {
  todo <- setdiff(intersect(solvers, names(COMP)), ls(.warmed))
  if (!length(todo) || is.null(ctx$x)) return(invisible())
  nn <- min(nrow(ctx$x), 60L); pp <- min(ncol(ctx$x), 10L)
  sub <- ctx; sub$x <- ctx$x[seq_len(nn), seq_len(pp), drop = FALSE]; sub$y <- ctx$y[seq_len(nn)]
  if (!is.null(ctx$group)) sub$group <- ctx$group[seq_len(pp)]
  if (!is.null(ctx$bigx)) sub$bigx <- bigmemory::as.big.matrix(as.matrix(sub$x))
  for (sv in todo) { try(COMP[[sv]]$fit(sub, c(0.3, 0.2, 0.1), COMP[[sv]]$ladder[[1]]), silent = TRUE); assign(sv, TRUE, .warmed) }
  invisible()
}

comparator_fit <- function(spec, d, pr, lam, s, sv = spec$comparator, ctx = NULL) {
  if (!identical(sv, spec$comparator)) return(COMP[[sv]]$fit(ctx, lam, s))
  switch(spec$comparator,
    glmnet = glmnet(d$x, d$y, family = spec$family, lambda = lam, control = list(thresh = s$thresh, maxit = s$maxit)),
    grpreg = grpreg(d$x, d$y, group = d$group, penalty = "grLasso", lambda = lam,
                    eps = s$eps, max.iter = s$max.iter),
    ncvreg = ncvreg(d$x, d$y, family = spec$family, penalty = "MCP", gamma = spec$gamma,
                    lambda = lam, eps = s$eps, max.iter = s$max.iter),
    SSLASSO = SSLASSO(d$x, d$y, penalty = "separable", variance = "fixed", lambda1 = spec$lambda1,
                      lambda0 = lam, theta = spec$theta, eps = s$eps, max.iter = s$max.iter),
    genlasso = {
      g <- if (spec$penalty == "fusedreg") fusedlasso1d(d$y, X = d$x, minlam = min(lam) * (1 - 1e-8)) else
        fusedlasso1d(d$y, minlam = min(lam) * (1 - 1e-8))
      list(beta = stats::coef(g, lambda = lam)$beta, steps = length(g$lambda))
    },
    # hqreg minimizes (1/n) sum h_gamma(r) + lambda_h ||beta||_1 with h_gamma =
    # rho_gamma / gamma, so lambda_h = lambda / (n delta) at gamma = delta.
    hqreg = hqreg(d$x, d$y, method = "huber", gamma = d$delta, lambda = lam / (nrow(d$x) * d$delta),
                  eps = s$eps, max.iter = s$max.iter))
}

comparator_coefs <- function(spec, f, nl, sv = spec$comparator, ctx = NULL) {
  if (!identical(sv, spec$comparator)) return(COMP[[sv]]$cf(f, ctx))
  switch(spec$comparator,
    glmnet = coefs_glmnet(f), grpreg = coefs_ncv(f), ncvreg = coefs_ncv(f),
    SSLASSO = coefs_sslasso(f), genlasso = list(a0 = rep(0, nl), beta = f$beta),
    hqreg = coefs_hqreg(f))
}

run_design <- function(name, spec) {
  logf(sprintf("\n== %s: %s %s, n = %d, p = %d (%s)\n", name, spec$penalty, spec$family,
               spec$n, spec$p, spec$shape))
  seed <- make_seed("benchmark", name)
  d <- make_design(spec, seed)
  pr <- make_problem(d, if (spec$penalty == "fusedreg") "fusedreg" else spec$family)
  if (spec$penalty == "fused") {
    pr$D <- fusion_matrix_1d(spec$p)
    pr$Atb_scale <- max(abs(d$y))
  } else if (spec$penalty == "fusedreg") {
    pr$D <- fusion_matrix_1d(spec$p)
    pr$Atb_scale <- max(abs(crossprod(d$x, d$y)))
  }
  # reference
  rfile <- file.path(odir, paste0(name, "__reference.rds"))
  if (file.exists(rfile)) {
    ref <- readRDS(rfile)
  } else {
    lam <- grid_for(spec, d, pr)
    # fit_robust() ends each point with an exact-support solve, so
    # solver_tol = 1e-9 already gives residuals near 1e-13, while 1e-10 made
    # the 1000 x 1000 Huber path take 959 s with a worst residual of 2.9e-7.
    ref_tol <- if (spec$penalty == "huber_lasso") 1e-9 else 1e-10
    t <- elapsed(function() sparsenal_fit(spec, d, pr, lam, ref_tol))
    f <- t$value
    cf <- coefs_sparsenal(f)
    sc <- if (spec$penalty == "twin.b") cbind(objective = f$objective, kkt = f$kkt) else
      score_path(pr, cf, pen_list(spec, lam))
    ref <- list(lambda = lam, objective = as.numeric(f$objective), my_objective = sc[, "objective"],
                kkt = as.numeric(f$kkt), my_kkt = sc[, "kkt"], certified = as.logical(f$certified),
                df = if (spec$penalty %in% c("fused", "fusedreg")) colSums(abs(as.matrix(pr$D %*% cf$beta)) > 1e-8) + 1 else
                  colSums(cf$beta != 0), seconds = t$seconds, seed = seed, coefs = cf)
    if (spec$penalty == "fused") {
      ref$signal_bound <- signal_reference_bound(d$y, cf$beta, lam)
    }
    saveRDS(ref, rfile)
  }
  logf(sprintf("  reference: %d of %d points certified, max KKT %.1e (recomputed %.1e), objective check %.1e, df %d to %d, %.1f s\n",
               sum(ref$certified), length(ref$lambda), max(ref$kkt), max(ref$my_kkt),
               max(abs(ref$my_objective - ref$objective) / abs(ref$objective)),
               min(ref$df), max(ref$df), ref$seconds))
  lam <- ref$lambda
  pens <- pen_list(spec, lam)
  Fref <- ref$objective
  solvers <- c("sparsenal", comparators_of(spec))
  if (!is.null(only_solvers)) solvers <- intersect(solvers, only_solvers)
  ctx <- if (any(!solvers %in% c("sparsenal", spec$comparator))) bench_ctx(spec, d, solvers) else NULL
  if (!is.null(ctx)) bench_warmup(ctx, setdiff(solvers, c("sparsenal", spec$comparator)))
  out <- list(reference = ref)
  for (sv in solvers) {
    bfile <- file.path(odir, paste0(name, "__", sv, ".rds"))
    if (file.exists(bfile)) { out[[sv]] <- readRDS(bfile); logf("  ", sv, ": cached\n"); next }
    score_coefs <- function(cf) score_path(pr, cf, pens)
    if (sv == "sparsenal") {
      # TWIN has no external solver and no residual here; its residual is the
      # fit's own kkt field and its objective the fit's objective field.
      score_fun <- if (spec$penalty == "twin.b")
        function(f) cbind(objective = as.numeric(f$objective), kkt = as.numeric(f$kkt)) else
        function(f) score_coefs(coefs_sparsenal(f))
      res <- run_ladder(sv, ladders$sparsenal, function(s) sparsenal_fit(spec, d, pr, lam, s$tol),
                        score_fun, Fref, reps, cap = ladder_cap, stop_after_qualify = TRUE, log = logf,
                        retime = ladder_retime, guards = ladder_guards, stationary_only = spec$penalty == "mcp")
    } else {
      lad <- ladder_for(sv, spec)
      nonmatched <- spec$penalty == "mcp" && spec$family == "binomial"
      # ncvreg's binomial MCP minimizes a different objective (MCP with
      # concavity gamma / v_j); it is run at its default and its tightest
      # setting only and is not timed at matched accuracy.
      if (nonmatched) lad <- lad[c(1, length(lad))]
      res <- run_ladder(sv, lad, function(s) comparator_fit(spec, d, pr, lam, s, sv, ctx),
                        function(f) score_coefs(comparator_coefs(spec, f, length(lam), sv, ctx)),
                        Fref, reps, cap = ladder_cap, stop_after_qualify = TRUE, log = logf,
                        retime = ladder_retime, guards = ladder_guards, stationary_only = spec$penalty == "mcp")
      if (nonmatched) {
        fp <- function(cf) max(vapply(seq_along(lam), function(j)
          ncv_fixed_point_residual(pr, cf$a0[j], cf$beta[, j], lam[j], spec$gamma), 0))
        res$task <- do.call(rbind, lapply(lad, function(s) {
          cf <- comparator_coefs(spec, comparator_fit(spec, d, pr, lam, s), length(lam))
          data.frame(solver = sv, setting = s$label, ncvreg_fixed_point = fp(cf),
                     mean_selected = mean(colSums(cf$beta != 0)))
        }))
        res$task <- rbind(res$task, data.frame(solver = "sparsenal", setting = "tol = 1e-10 (reference)",
          ncvreg_fixed_point = fp(ref$coefs), mean_selected = mean(ref$df)))
        print(res$task)
      }
    }
    if (ladder_retime == "targets" && sv == "adelie" && spec$penalty == "group" &&
        spec$family == "gaussian") {
      ctrl <- COMP$adelie$ladder[2L]
      stopifnot(identical(ctrl[[1L]]$tol, 1e-7))
      res$complete_group_control <- run_ladder(sv, ctrl,
        function(s) comparator_fit(spec, d, pr, lam, s, sv, ctx),
        function(f) score_coefs(comparator_coefs(spec, f, length(lam), sv, ctx)),
        Fref, reps, cap = Inf, log = logf)$ladder
    }
    res$other_r_at_start <- other_r_load()
    res$retime <- ladder_retime; res$guards <- ladder_guards
    if (sv == "biglasso") res$setup_seconds <- c(big.matrix = ctx$bigx_seconds)
    saveRDS(res, bfile)
    out[[sv]] <- res
  }
  out
}

## ------------------------------------------------------------------ run all
# scaling.R sources this file for its functions and ladders only.
if (!isTRUE(getOption("sparsenal.benchmark.source_only"))) {
  results <- list()
  for (nm in names(designs)) {
    results[[nm]] <- run_design(nm, designs[[nm]])
    gc()
  }
  saveRDS(list(designs = designs, results = results), file.path(odir, "merged.rds"))
  logf("\nall designs done\n")
}
