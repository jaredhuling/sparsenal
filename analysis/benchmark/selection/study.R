# Selection check (README, section "Speed and accuracy"): refit ten lasso
# scaling points on the 50-point lambda grid of each cached reference
# (sparsenal at tol = 1e-10, output/scaling/<point>__reference.rds) and compare
# the selected set of each fit with the reference's at every lambda. Fits:
# glmnet at its default thresh, at the first ladder thresh whose relative
# objective gap is at most 1e-6 and at the first meeting both the gap and the
# KKT residual at 1e-6 (only when its ladder time is at most 30 s), and
# sparsenal at tol = 1e-4 and 1e-6. Where a point has no glmnet ladder block,
# the gap-matched thresh is found by scanning 1e-7 to 1e-12. The designs are
# rebuilt from the reference's seed (make_seed("benchmark", <point>)), and the
# rebuilt problem is checked against the cached reference objectives.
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
  f <- file.path(od, paste0(nm, "__", solver, ".rds")); if (!file.exists(f)) return(NULL); readRDS(f)$ladder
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
           fe_score_fit = if (length(fe)) abs(gf$g[fe]) / lam[l] else numeric(),      # fit's own |g_j|/lambda for wrongly excluded
           fe_score_ref = if (length(fe)) abs(gref[[l]]$g[fe]) / lam[l] else numeric(), # reference |g_j|/lambda (= 1 for active)
           fi_score_ref = if (length(fi)) abs(gref[[l]]$g[fi]) / lam[l] else numeric(),
           fe_rank_ref = if (length(fe)) abs(br[fe]) / mx else numeric())
    })
    res[[l]] <- list(per = per, mxref = mx, coefdiff = max(abs(bf - br)), nref = sum(abs(br) > THR[MAIN] * mx), nfit = sum(abs(bf) > THR[MAIN] * mx))
  }
  list(res = res, m = m)
}

fits_for <- function(nm, spec, d, pr, lam) {
  gl <- lad_info(nm, "glmnet"); sp <- lad_info(nm, "sparsenal")
  F <- list()
  F[["glmnet default"]] <- list(solver = "glmnet", s = ladders$glmnet[[1]], sec = if (!is.null(gl)) gl$seconds[1] else NA)
  if (!is.null(gl)) {
    ig <- which(gl$max_gap <= 1e-6)[1]
    if (!is.na(ig)) F[["glmnet gap<=1e-6"]] <- list(solver = "glmnet", s = ladders$glmnet[[ig]], sec = gl$seconds[ig])
    iq <- which(gl$qualifies)[1]
    if (!is.na(iq)) {
      if (gl$seconds[iq] <= 30) F[["glmnet gap&KKT<=1e-6"]] <- list(solver = "glmnet", s = ladders$glmnet[[iq]], sec = gl$seconds[iq])
      else F[["glmnet gap&KKT<=1e-6"]] <- list(skipped = sprintf("ladder time %.0f s > 30 s", gl$seconds[iq]), s = ladders$glmnet[[iq]])
    } else F[["glmnet gap&KKT<=1e-6"]] <- list(skipped = "no qualifying ladder setting")
  } else { F[["glmnet gap<=1e-6"]] <- list(solver = "glmnet", scan = TRUE, s = ladders$glmnet[[2]]); F[["glmnet gap&KKT<=1e-6"]] <- list(skipped = "no glmnet ladder block (not timed)") }
  for (tl in c(1e-4, 1e-6)) F[[sprintf("sparsenal tol=%g", tl)]] <- list(solver = "sparsenal", tol = tl)
  F
}

for (nm in points) {
  rf <- file.path(out_dir, paste0("res_", nm, ".rds"))
  if (file.exists(rf)) next
  if (!file.exists(file.path(od, paste0(nm, "__reference.rds")))) { cat("skip (no reference):", nm, "\n"); next }
  cat("\n==", nm, format(Sys.time()), "\n"); flush(stdout())
  spec <- grid[[nm]]$spec; family <- spec$family
  ref <- readRDS(file.path(od, paste0(nm, "__reference.rds")))
  seed <- make_seed("benchmark", nm); stopifnot(identical(as.integer(seed), as.integer(ref$seed)))
  d <- make_design(spec, seed); pr <- make_problem(d, family); lam <- ref$lambda
  # check the rebuilt problem reproduces the cached reference objectives
  sc0 <- score_path(pr, ref$coefs, pen_list(spec, lam))
  cat(sprintf("  reference check: max rel obj diff %.1e, max KKT %.1e, certified %d/%d\n",
              max(abs(sc0[, "objective"] - ref$objective) / abs(ref$objective)), max(sc0[, "kkt"]), sum(ref$certified), length(lam)))
  F <- fits_for(nm, spec, d, pr, lam)
  results <- list(); seen <- list()
  for (lab in names(F)) {
    f <- F[[lab]]
    if (!is.null(f$skipped)) { results[[lab]] <- list(skipped = f$skipped); cat("  ", lab, "SKIPPED:", f$skipped, "\n"); next }
    if (isTRUE(f$scan)) for (e in 7:12) { f$s <- ladders$glmnet[[e - 6]]   # thresh 1e-7 to 1e-12
      fit <- suppressWarnings(comparator_fit(spec, d, pr, lam, f$s)); sm0 <- summarize_path(score_path(pr, coefs_glmnet(fit), pen_list(spec, lam)), ref$objective)
      cat("   scan", f$s$label, sm0$max_gap, "\n"); if (sm0$max_gap <= 1e-6) break }
    key <- if (f$solver == "glmnet") f$s$label else paste0("sn", f$tol)
    if (!is.null(seen[[key]])) { results[[lab]] <- seen[[key]]; results[[lab]]$label <- f$s$label; cat("  ", lab, "same fit as earlier\n"); next }
    t0 <- proc.time()[["elapsed"]]
    fit <- if (f$solver == "glmnet") suppressWarnings(comparator_fit(spec, d, pr, lam, f$s)) else sparsenal_fit(spec, d, pr, lam, f$tol)
    cf <- if (f$solver == "glmnet") coefs_glmnet(fit) else coefs_sparsenal(fit)
    sec <- proc.time()[["elapsed"]] - t0
    sc <- score_path(pr, cf, pen_list(spec, lam))
    sm <- summarize_path(sc, ref$objective)
    cmp <- compare(pr, ref, cf, lam, family)
    results[[lab]] <- list(label = if (f$solver == "glmnet") f$s$label else sprintf("tol = %g", f$tol), seconds = sec, max_gap = sm$max_gap, max_kkt = sm$max_kkt, cmp = cmp)
    seen[[key]] <- results[[lab]]
    cat(sprintf("  %-22s %-26s %6.1f s  gap %.1e  kkt %.1e  nlam %d\n", lab, results[[lab]]$label, sec, sm$max_gap, sm$max_kkt, cmp$m)); flush(stdout())
    rm(fit, cf); gc(FALSE)
  }
  saveRDS(list(name = nm, spec = spec, results = results, lam = lam, ref_df = ref$df), rf)
  rm(d, pr, ref, F); gc(FALSE)
}
cat("\nALL DONE", format(Sys.time()), "\n")
