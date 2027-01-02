# Selection check (README, section "Speed and accuracy"): refit ten lasso
# scaling points on the 50-point lambda grid of each cached reference
# (sparsenal at tol = 1e-10, output/scaling/<point>__reference.rds) and compare
# the selected set of each fit with the reference's at every lambda. Fits:
# glmnet at its default threshold and at the first settings meeting the
# objective and joint criteria on the complete path. The joint refit is
# limited to settings with a recorded path time of at most 30 seconds.
# sparsenal is run at tol = 1e-4 and 1e-6. We check the reference solutions
# against the data from the original seeds before comparing supports.
# One block per point in output/selection/res_<point>.rds (skipped when
# present); summarize_study.R writes output/selection/summary.csv.
#   Rscript analysis/benchmark/selection/study.R     (run from the package root)
out_dir <- file.path("analysis", "benchmark", "output", "selection")
dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)
od <- file.path("analysis", "benchmark", "output", "scaling")
options(sparsenal.benchmark.source_only = TRUE)
suppressMessages(source(file.path("analysis", "benchmark", "run.R")))   # helpers, designs, sparsenal_fit, comparator_fit, ladders
source(file.path("analysis", "benchmark", "scaling_grid.R"))
grid <- scaling_grid(FALSE)
sizes <- c("n1000_p1000", "n3000_p1000", "n1000_p3000", "n10000_p1000", "n1000_p10000")
points <- c(paste0("lasso_gaussian_", sizes), paste0("lasso_binomial_", sizes))
THR <- c(0, 1e-10, 1e-8, 1e-6, 1e-4)        # nonzero = |b| > thr * max|b_ref| (thr = 0: b != 0)
MAIN <- 2                                    # 1e-10, the specified rule

lad_info <- function(nm, solver) {
  f <- file.path(od, paste0(nm, "__", solver, ".rds")); if (!file.exists(f)) stop("Missing scaling block for ", nm, " and ", solver)
  readRDS(f)$ladder
}
grad_fun <- function(pr, a0, beta, family) {   # standardized-scale gradient g_j at (a0, beta); returns list(b, g)
  b <- beta * pr$scale
  if (family == "gaussian") {
    r <- drop(pr$A %*% b) - pr$bb; g <- drop(crossprod(pr$A, r))
  } else {
    eta <- a0 + drop(pr$Xs %*% b) + sum(pr$center * beta)
    g <- drop(crossprod(pr$Xs, stats::plogis(eta) - pr$y)) / pr$n
  }
  list(b = b, g = g)
}
compare <- function(pr, ref, cf, lam, family) {
  L <- length(lam); p <- pr$p
  gref <- lapply(seq_len(L), function(l) grad_fun(pr, ref$coefs$a0[l], ref$coefs$beta[, l], family))
  m <- min(L, ncol(cf$beta))
  stopifnot(m == L)
  # Fitted values in response units. The standardized coefficients are
  # used for support and score comparisons only.
  predict_path <- function(coef) {
    eta <- pr$Xs %*% (coef$beta * pr$scale)
    eta <- sweep(eta, 2, coef$a0 + drop(crossprod(pr$center, coef$beta)), "+")
    if (family == "gaussian") eta else stats::plogis(eta)
  }
  ref_mean <- predict_path(ref$coefs)
  mean_diff <- predict_path(cf) - ref_mean
  null_rmse <- sqrt(mean((pr$y - mean(pr$y))^2))
  stopifnot(null_rmse > 0, all(is.finite(mean_diff)))
  res <- vector("list", L)
  for (l in seq_len(m)) {
    gf <- grad_fun(pr, cf$a0[l], cf$beta[, l], family)
    br <- gref[[l]]$b; bf <- gf$b; mx <- max(abs(br))
    per <- lapply(seq_along(THR), function(k) {
      th <- THR[k] * mx
      sr <- abs(br) > th; sf <- abs(bf) > th
      fe <- which(sr & !sf); fi <- which(!sr & sf)
      med <- if (any(sr)) stats::median(abs(br[sr])) else NA_real_
      list(nfe = length(fe), nfi = length(fi),
           fe_maxref = if (length(fe)) max(abs(br[fe])) else 0,
           fi_maxfit = if (length(fi)) max(abs(bf[fi])) else 0,
           med = med,
           fe_score_fit = if (length(fe)) abs(gf$g[fe]) / lam[l] else numeric(),      # fit's own |g_j|/lambda for omitted relative to the reference
           fe_score_ref = if (length(fe)) abs(gref[[l]]$g[fe]) / lam[l] else numeric(), # reference |g_j|/lambda (= 1 for active)
           fi_score_ref = if (length(fi)) abs(gref[[l]]$g[fi]) / lam[l] else numeric(),
           fe_rank_ref = if (length(fe)) abs(br[fe]) / mx else numeric())
    })
    res[[l]] <- list(per = per, mxref = mx, coefdiff = max(abs(bf - br)), nref = sum(abs(br) > THR[MAIN] * mx), nfit = sum(abs(bf) > THR[MAIN] * mx))
  }
  list(res = res, m = m, rmse_rel = sqrt(colMeans(mean_diff^2)) / null_rmse,
       mean_max = apply(abs(mean_diff), 2, max))
}

fits_for <- function(nm, spec) {
  gl <- lad_info(nm, "glmnet")
  seq <- ladder_for("glmnet", spec)
  stopifnot(nrow(gl) > 0, nrow(gl) <= length(seq),
            all(gl$setting == vapply(seq[seq_len(nrow(gl))], `[[`, "", "label")))
  objective <- which(is.finite(gl$max_gap) & gl$max_gap <= 1e-6)
  joint <- intersect(objective, which(is.finite(gl$max_kkt) & gl$max_kkt <= 1e-6))
  eligible <- function(index, cap = Inf) {
    if (!length(index)) return(list(skipped = "no qualifying setting"))
    i <- index[1L]
    if (gl$seconds[i] > cap)
      return(list(skipped = sprintf("path time %.1f s > %g s", gl$seconds[i], cap)))
    list(solver = "glmnet", s = seq[[i]])
  }
  fits <- list("glmnet default" = eligible(1L), "glmnet gap<=1e-6" = eligible(objective),
               "glmnet gap&KKT<=1e-6" = eligible(joint, 30))
  for (tl in c(1e-4, 1e-6))
    fits[[sprintf("sparsenal tol=%g", tl)]] <- list(solver = "sparsenal", tol = tl)
  fits
}

for (nm in points) {
  rf <- file.path(out_dir, paste0("res_", nm, ".rds"))
  if (file.exists(rf)) {
    stopifnot(identical(readRDS(rf)$protocol, "common-grid-v2"))
    next
  }
  if (!file.exists(file.path(od, paste0(nm, "__reference.rds")))) stop("Missing reference for ", nm)
  cat("\n==", nm, format(Sys.time()), "\n"); flush(stdout())
  spec <- grid[[nm]]$spec; family <- spec$family
  ref <- readRDS(file.path(od, paste0(nm, "__reference.rds")))
  seed <- make_seed("benchmark", nm); stopifnot(identical(as.integer(seed), as.integer(ref$seed)))
  d <- make_design(spec, seed); pr <- make_problem(d, family); lam <- ref$lambda
  # check the rebuilt problem reproduces the cached reference objectives
  sc0 <- score_path(pr, ref$coefs, pen_list(spec, lam))
  cat(sprintf("  reference check: max rel obj diff %.1e, max KKT %.1e, certified %d/%d\n",
              max(abs(sc0[, "objective"] - ref$objective) / abs(ref$objective)), max(sc0[, "kkt"]), sum(ref$certified), length(lam)))
  stopifnot(length(lam) == 50L, all(ref$certified),
            max(abs(sc0[, "objective"] / ref$objective - 1)) < 1e-8,
            max(sc0[, "kkt"]) < 1e-6, identical(spec$comparator, "glmnet"))
  F <- fits_for(nm, spec)
  results <- list(); seen <- list()
  for (lab in names(F)) {
    f <- F[[lab]]
    if (!is.null(f$skipped)) { results[[lab]] <- list(skipped = f$skipped); cat("  ", lab, "SKIPPED:", f$skipped, "\n"); next }
    key <- if (f$solver == "glmnet") f$s$label else paste0("sn", f$tol)
    if (!is.null(seen[[key]])) { results[[lab]] <- seen[[key]]; results[[lab]]$label <- f$s$label; cat("  ", lab, "same fit as earlier\n"); next }
    t0 <- proc.time()[["elapsed"]]
    fit <- if (f$solver == "glmnet") comparator_fit(spec, d, pr, lam, f$s) else sparsenal_fit(spec, d, pr, lam, f$tol)
    cf <- if (f$solver == "glmnet") coefs_glmnet(fit) else coefs_sparsenal(fit)
    sec <- proc.time()[["elapsed"]] - t0
    if (ncol(cf$beta) != length(lam)) {
      results[[lab]] <- list(skipped = sprintf("returned %d of %d", ncol(cf$beta), length(lam)))
      next
    }
    stopifnot(length(fit$lambda) == length(lam), max(abs(fit$lambda / lam - 1)) < 1e-7)
    sc <- score_path(pr, cf, pen_list(spec, lam))
    sm <- summarize_path(sc, ref$objective)
    stopifnot(sm$n_missing == 0)
    if (lab == "glmnet gap<=1e-6") stopifnot(sm$max_gap <= 1e-6)
    if (lab == "glmnet gap&KKT<=1e-6") stopifnot(sm$max_gap <= 1e-6, sm$max_kkt <= 1e-6)
    cmp <- compare(pr, ref, cf, lam, family)
    results[[lab]] <- list(label = if (f$solver == "glmnet") f$s$label else sprintf("tol = %g", f$tol), seconds = sec, max_gap = sm$max_gap, max_kkt = sm$max_kkt, cmp = cmp)
    seen[[key]] <- results[[lab]]
    cat(sprintf("  %-22s %-26s %6.1f s  gap %.1e  kkt %.1e  nlam %d\n", lab, results[[lab]]$label, sec, sm$max_gap, sm$max_kkt, cmp$m)); flush(stdout())
    rm(fit, cf); gc(FALSE)
  }
  saveRDS(list(protocol = "common-grid-v2", name = nm, spec = spec, results = results, lam = lam, ref_df = ref$df), rf)
  rm(d, pr, ref, F); gc(FALSE)
}
cat("\nALL DONE", format(Sys.time()), "\n")
