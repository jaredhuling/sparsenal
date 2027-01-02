# Reversing the predictor order in the 40 simulated lasso samples.
# Run from the package root after decisions.R. Keep one thread.
options(sparsenal.benchmark.source_only = TRUE)
source("analysis/benchmark/selection/decisions.R")

.order_results <- function(task, baseline) {
  s <- task$spec
  d <- make_design(s, task$seed)
  x <- d$x
  y <- d$y
  lambda <- baseline$lambda[baseline$method == "reference"]
  stopifnot(length(lambda) == s$nlambda, all(baseline$seed == task$seed))
  set.seed(task$fold1)
  fold <- sample(rep(1:5, each = nrow(x) / 5))
  scale <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  beta <- d$beta
  sig <- sd(drop(x %*% beta))
  if (s$family == "binomial") beta <- beta * s$eta_sd / sig
  risk <- .decision_population(beta, s$rho,
                                if (s$family == "gaussian") sig / sqrt(s$snr))
  columns <- rev(seq_len(ncol(x)))
  xr <- x[, columns, drop = FALSE]
  estimate <- function(m, j) risk(m$a[j], m$B[, j])
  refit_loss <- function(active) {
    # Keep the same column order in the unpenalized fits. Only the selected
    # variables can differ. For each sample a given set has one refitted risk.
    z <- cbind(1, x[, active, drop = FALSE])
    g <- if (s$family == "gaussian") {
      lm.fit(z, y)
    } else {
      glm.fit(z, y, family = binomial(),
              control = glm.control(maxit = 100, epsilon = 1e-11))
    }
    stopifnot(g$rank == ncol(z), all(is.finite(g$coefficients)),
              !identical(g$converged, FALSE), !isTRUE(g$boundary),
              max(abs(crossprod(z, g$fitted.values - y))) / nrow(z) < 1e-7)
    b <- numeric(ncol(x))
    b[active] <- g$coefficients[-1L]
    risk(unname(g$coefficients[1L]), b)
  }
  rows <- list()
  for (method in c("reference", "sparsenal", "glmnet", "tighter")) {
    initial <- .decision_fit(x, y, s$family, lambda, method)
    reversed <- .decision_fit(xr, y, s$family, lambda, method)
    reversed$B <- reversed$B[columns, , drop = FALSE]
    if (method == "reference")
      cutoff <- 1e-10 * apply(abs(initial$B * scale), 2, max)
    sel <- function(m, j) abs(m$B[, j] * scale) > cutoff[j]
    a <- .decision_cv(x, y, s$family, lambda, method, fold)
    b <- .decision_cv(xr, y, s$family, lambda, method, fold)
    original <- baseline[baseline$method == method, ]
    stopifnot(max(abs(original$cv - a$mu)) < 1e-9)
    msgs <- c(initial$warnings, reversed$warnings, a$warnings, b$warnings)
    for (rule in c("min", "oneSE")) for (mode in c("fixed", "retuned")) {
      j <- a$choice[[rule]]
      k <- if (mode == "fixed") j else b$choice[[rule]]
      first <- sel(initial, j)
      next_fit <- sel(reversed, k)
      moved <- xor(first, next_fit)
      loss1 <- refit_loss(first)
      loss2 <- if (any(moved)) refit_loss(next_fit) else loss1
      stopifnot(original$selected[j] == sum(first),
                abs(original$risk[j] - estimate(initial, j)) < 1e-9)
      rows[[length(rows) + 1L]] <- data.frame(
        id = task$id, family = s$family, method, rule, mode,
        initial = j, index = k, first = sum(first), selected = sum(next_fit),
        changed = sum(moved), changed_truth = sum(moved & beta != 0),
        refit_first = loss1, refit_second = loss2, refit_pct = 100 * (loss2 / loss1 - 1),
        near_tie_pct = 100 * (a$mu[k] / a$mu[j] - 1),
        risk_pct = 100 * (estimate(reversed, k) / estimate(initial, j) - 1),
        warning = paste(unique(msgs[nzchar(msgs)]), collapse = " | "))
    }
  }
  do.call(rbind, rows)
}

.order_study <- function(quick = FALSE) {
  path <- read_results("benchmark", "decisions")$path
  tasks <- Filter(function(t) t$cohort == "replication", .decision_tasks())
  if (quick) tasks <- tasks[c(1L, 21L)]
  z <- do.call(rbind, lapply(tasks, function(t) {
    cat(t$id, "\n")
    .order_results(t, path[path$id == t$id, ])
  }))
  stopifnot(nrow(z) == 16 * length(tasks), !anyDuplicated(z[c("id", "method", "rule", "mode")]))
  u <- subset(z, rule == "min")
  ans <- aggregate(cbind(sets = changed > 0, changed, changed_truth,
                         penalty = initial != index) ~ family + method + mode, data = u, sum)
  print(ans, row.names = FALSE)
  print(aggregate(abs(risk_pct) ~ family + method + mode, data = u, max), row.names = FALSE)
  print(aggregate(abs(refit_pct) ~ family + method + mode, data = u, max), row.names = FALSE)
  if (any(nzchar(z$warning))) warning("Inspect the warning column before interpreting the results.")
  z
}
if (sys.nframe() == 0L) {
  quick <- "--quick" %in% commandArgs(TRUE)
  z <- .order_study(quick)
  out <- file.path("analysis", "benchmark", "output", "selection")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  write.csv(z, file.path(out, if (quick) "order-pilot.csv" else "order.csv"), row.names = FALSE)
}
