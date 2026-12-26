# Coal-mining disasters study: Poisson fused lasso and trend filtering against
# the changepoint package.
#
#   Rscript analysis/coal/run.R [--quick]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal and changepoint. --quick uses 3 splits
# and 1 timing run and writes to analysis/coal/output/ (not read by the article).
# Prerequisite: analysis/coal/prepare.R (writes the yearly counts).
# Memory: p = 110, far below 1 GB.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages({
  library(sparsenal)
  library(changepoint)
})
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
n_split <- if (quick) 3L else 50L
n_time <- if (quick) 1L else 10L
train_frac <- 0.8

d <- utils::read.csv(file.path("vignettes", "articles", "data", "coal", "coal_annual.csv"))
y <- d$disasters; years <- d$year; p <- length(y)
stopifnot(identical(years, 1852:1961), sum(y) == 186L)
Ds <- list(fused = fusion_matrix_1d(p), trend = trendfilter_matrix(p, k = 2L))
stopifnot(nrow(Ds$fused) == p - 1L, nrow(Ds$trend) == p - 2L)

elapsed <- function(expr) { t0 <- proc.time()[["elapsed"]]; force(expr); proc.time()[["elapsed"]] - t0 }
median_time <- function(f, reps) stats::median(vapply(seq_len(reps), function(r) elapsed(f()), 0))
# Poisson deviance of counts yy against means m, summed over years.
pois_dev <- function(yy, m) 2 * sum(ifelse(yy > 0, yy * log(yy / m), 0) - (yy - m))
# Fitted rates exp(a0 + beta) at every lambda of a sparsenal path (p x nlambda).
path_rates <- function(fit) exp(sweep(as.matrix(fit$beta), 2L, fit$a0, "+"))
tune <- function(yy, D, offset = NULL) {
  suppressWarnings(cv.sparsenal(NULL, yy, family = "poisson", penalty = "genlasso", D = D,
                                offset = offset))
}
cpt_rate <- function(yy, scale = 1) {
  fit <- cpt.meanvar(yy, test.stat = "Poisson")          # package defaults: PELT, MBIC, minseglen 2
  ends <- c(cpts(fit), length(yy))
  seg_len <- diff(c(0, ends))
  list(rate = rep(param.est(fit)$lambda, seg_len) / scale, cpts = cpts(fit))
}
jump_years <- function(u, order = 1L, eps = 1e-4) {
  # year at which a change in level (order 1) or in slope (order 2) of the log rate starts
  years[which(abs(diff(u, differences = order)) > eps) + order]
}

## Full data: tuned fits, certification, change points.
full <- list()
for (m in names(Ds)) {
  set.seed(make_seed("coal", m, "full"))
  cv <- tune(y, Ds[[m]])
  fit <- cv$sparsenal.fit
  dg <- sparsenal_diagnostics(fit)
  fold_cert <- cv$fold_diagnostics$certified
  R <- path_rates(fit)
  jm <- cv$index[["min"]]
  full[[m]] <- list(lambda = fit$lambda, cvm = cv$cvm, cvsd = cv$cvsd, index = cv$index,
                    lambda.min = cv$lambda.min, rate_min = R[, jm], rate_1se = R[, cv$index[["1se"]]],
                    eligible = sum(cv$eligible), nlambda = length(fit$lambda),
                    certified = sum(dg$certified), fold_certified = sum(fold_cert),
                    fold_points = length(fold_cert), max_residual = max(dg$residual),
                    tolerance = dg$tolerance[1], residual_type = dg$residual_type[1],
                    jumps = jump_years(log(R[, jm]), 1L), kinks = jump_years(log(R[, jm]), 2L))
  cat(sprintf("%s: lambda.min %.3f (index %d of %d), certified %d/%d, folds %d/%d, jumps %d, kinks %d\n",
              m, cv$lambda.min, jm, length(fit$lambda), sum(dg$certified), nrow(dg), sum(fold_cert),
              length(fold_cert), length(full[[m]]$jumps), length(full[[m]]$kinks)))
}
cp_full <- cpt_rate(y)
cp_full$years <- years[cp_full$cpts + 1L]             # first year of the new segment
cat("changepoint: change at", cp_full$years, "\n")

## Held-out deviance over event splits (task measure fixed before scoring).
split_rows <- list(); path_rows <- list()
for (r in seq_len(n_split)) {
  set.seed(make_seed("coal", "split", r))
  ytr <- stats::rbinom(p, y, train_frac)
  yte <- y - ytr
  rates <- list(); sel <- list()
  for (m in names(Ds)) {
    set.seed(make_seed("coal", m, "split", r))
    cv <- tune(ytr, Ds[[m]], offset = rep(log(train_frac), p))
    R <- path_rates(cv$sparsenal.fit)          # full-scale rates (offset log 0.8)
    dev_path <- apply(R, 2L, function(rt) pois_dev(yte, (1 - train_frac) * rt))
    jm <- cv$index[["min"]]
    rates[[m]] <- R[, jm]
    jb <- which.min(dev_path)
    path_rows[[length(path_rows) + 1L]] <- data.frame(
      split = r, method = m, index_min = jm, index_best = jb, nlambda = ncol(R),
      log_lambda_ratio = log(cv$lambda.min / cv$lambda[jb]),
      dev_min = dev_path[jm], dev_best = dev_path[jb],
      eligible = sum(cv$eligible), all_certified = all(cv$sparsenal.fit$certified) &&
        all(cv$fold_diagnostics$certified))
  }
  cp <- cpt_rate(ytr, scale = train_frac)
  rates$changepoint <- cp$rate
  rates$constant <- rep(mean(ytr) / train_frac, p)
  split_rows[[r]] <- data.frame(split = r, method = names(rates), test_events = sum(yte),
                                deviance = vapply(rates, function(rt) pois_dev(yte, (1 - train_frac) * rt), 0),
                                zero_rate = vapply(rates, function(rt) any(rt == 0), NA),
                                first_change = c(NA, NA, years[cp$cpts[1] + 1L], NA),
                                n_changes = c(length(jump_years(log(rates$fused), 1L)),
                                              length(jump_years(log(rates$trend), 2L)),
                                              length(cp$cpts), 0L))
  if (r %% 10L == 0L) cat("split", r, "\n")
}
splits <- do.call(rbind, split_rows); rownames(splits) <- NULL
tuning <- do.call(rbind, path_rows)

## Timing (wall time; changepoint at its defaults is not at matched accuracy).
timing <- data.frame(
  task = c("fused: cv.sparsenal (path + thinning)", "trend: cv.sparsenal (path + thinning)",
           "fused: one path", "trend: one path", "changepoint: cpt.meanvar defaults"),
  seconds = c(
    median_time(function() { set.seed(make_seed("coal", "fused", "full")); tune(y, Ds$fused) }, n_time),
    median_time(function() { set.seed(make_seed("coal", "trend", "full")); tune(y, Ds$trend) }, n_time),
    median_time(function() suppressWarnings(sparsenal(NULL, y, family = "poisson", penalty = "genlasso",
                                                      D = Ds$fused)), n_time),
    median_time(function() suppressWarnings(sparsenal(NULL, y, family = "poisson", penalty = "genlasso",
                                                      D = Ds$trend)), n_time),
    # one call takes about a millisecond: time 100 calls and divide
    median_time(function() for (i in 1:100) cpt.meanvar(y, test.stat = "Poisson"), n_time) / 100),
  runs = n_time)
print(timing)

cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_)
meta <- list(p = p, events = sum(y), years = range(years), n_split = n_split, train_frac = train_frac,
             change_eps = 1e-4, cpu = cpu, R = R.version.string,
             versions = c(sparsenal = as.character(utils::packageVersion("sparsenal")),
                          changepoint = as.character(utils::packageVersion("changepoint"))),
             cpt_defaults = formals(changepoint::cpt.meanvar)[c("penalty", "method", "minseglen")],
             quick = quick)
seeds <- list(full = sapply(names(Ds), function(m) make_seed("coal", m, "full")),
              split = sapply(seq_len(n_split), function(r) make_seed("coal", "split", r)))
summary <- list(full = full, changepoint = cp_full, splits = splits, tuning = tuning,
                timing = timing, meta = meta)
if (quick) {
  odir <- file.path("analysis", "coal", "output")
  dir.create(odir, showWarnings = FALSE, recursive = TRUE)
  saveRDS(summary, file.path(odir, "quick_summary.rds"))
} else {
  write_results(summary, "coal", "summary", seed_info = seeds)
}
cat("done\n")
