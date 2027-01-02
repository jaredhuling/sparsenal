# glmnet at two thresholds, evaluated at the same penalty values.
# Run after decisions.R. Timings of these extra calls do not enter the study.
options(sparsenal.benchmark.source_only = TRUE)
source("analysis/benchmark/selection/decisions.R")

.threshold_value <- function(task, baseline, thresholds) {
  s <- task$spec
  l <- baseline$lambda[baseline$method == "reference"]
  v <- thresholds[thresholds$key == paste0("lasso_", s$family) & thresholds$n == s$n &
                    thresholds$p == s$p & thresholds$solver == "glmnet" &
                    thresholds$measure == "matched", ]
  stopifnot(length(l) == s$nlambda, all(baseline$seed == task$seed),
            nrow(v) == 1L, v$reached, v$missing == 0)
  thr <- as.numeric(sub("thresh = ", "", v$setting, fixed = TRUE))
  stopifnot(is.finite(thr), thr > 0)
  thr
}

# Refit training folds using the threshold selected on the full data.
# The numerical criteria are evaluated separately in each training sample.
.threshold_fit <- function(x, y, family, lam, threshold) {
  z <- glmnet::glmnet(x, y, family = family, lambda = lam,
                      control = list(thresh = threshold, maxit = 1e7))
  stopifnot(z$jerr == 0L, length(z$lambda) == length(lam),
            max(abs(z$lambda / lam - 1)) < 1e-8)
  list(a = as.numeric(z$a0), B = as.matrix(z$beta))
}

.threshold_folds <- function(task, baseline, thresholds, fit = .threshold_fit) {
  s <- task$spec
  d <- make_design(s, task$seed)
  set.seed(task$fold1)
  fold <- sample(rep(seq_len(5), each = nrow(d$x) / 5))
  path <- baseline[baseline$method == "glmnet", ]
  lam <- path$lambda
  gauss <- s$family == "gaussian"
  thr <- .threshold_value(task, baseline, thresholds)
  raw <- lapply(seq_len(5), function(k) {
    test <- fold == k
    x <- d$x[!test, , drop = FALSE]
    y <- d$y[!test]
    sx <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
    ref <- .decision_fit(x, y, s$family, lam, "reference")
    usual <- .decision_fit(x, y, s$family, lam, "glmnet")
    if (nzchar(ref$warnings) || nzchar(usual$warnings))
      warning(paste(ref$warnings, usual$warnings))
    strict <- fit(x, y, s$family, lam, thr)
    score <- function(m) .decision_score(x, y, sx, m, lam, gauss)
    r <- score(ref)
    stopifnot(max(r$bound) <= 1e-6)
    evaluate <- function(m) {
      eta <- .decision_logits(d$x[test, , drop = FALSE], m)
      sc <- score(m)
      data.frame(loss = colMeans(.decision_loss(d$y[test], eta, gauss)),
                 excess = sc$objective / r$objective - 1, kkt = sc$kkt)
    }
    data.frame(id = task$id, family = s$family, threshold = thr, fold = k,
               index = seq_along(lam), lambda = lam,
               default = evaluate(usual), strict = evaluate(strict))
  })
  summarize <- function(loss) {
    mu <- rowMeans(loss)
    se <- apply(loss, 1, sd) / sqrt(ncol(loss))
    j <- which.min(mu)
    list(mu = mu, se = se, min = j, oneSE = min(which(mu <= mu[j] + se[j])))
  }
  curves <- function(key) summarize(vapply(raw, function(a) a[[key]], numeric(length(lam))))
  a <- curves("default.loss")
  b <- curves("strict.loss")
  stopifnot(max(abs(a$mu - path$cv)) < 1e-8, max(abs(a$se - path$se)) < 1e-8)
  message(task$id, "   minimum ", a$min, " to ", b$min,
          "   one SE ", a$oneSE, " to ", b$oneSE)
  data.frame(do.call(rbind, raw), default_min = a$min, strict_min = b$min,
             default_oneSE = a$oneSE, strict_oneSE = b$oneSE,
             cv_change_pct = rep(100 * (b$mu / a$mu - 1), 5))
}

.threshold_case <- function(task, baseline, thresholds) {
  s <- task$spec
  d <- make_design(s, task$seed)
  gauss <- s$family == "gaussian"
  sx <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  b <- d$beta
  sig <- sd(drop(d$x %*% b))
  if (!gauss) b <- b * s$eta_sd / sig
  risk <- .decision_population(b, s$rho, if (gauss) sig / sqrt(s$snr))
  ref <- baseline[baseline$method == "reference", ]
  original <- baseline[baseline$method == "glmnet", ]
  l <- ref$lambda
  thr <- .threshold_value(task, baseline, thresholds)
  m0 <- .decision_fit(d$x, d$y, s$family, l, "reference")
  usual <- .decision_fit(d$x, d$y, s$family, l, "glmnet")
  if (nzchar(m0$warnings) || nzchar(usual$warnings))
    warning(paste(m0$warnings, usual$warnings))
  strict <- .threshold_fit(d$x, d$y, s$family, l, thr)
  sc <- .decision_score(d$x, d$y, sx, strict, l, gauss)
  cutoff <- 1e-10 * apply(abs(m0$B * sx), 2, max)
  chosen <- function(fit) sweep(abs(fit$B * sx), 2, cutoff, ">")
  losses <- function(fit) vapply(seq_along(l), function(j)
    risk(fit$a[j], fit$B[, j]), numeric(1))
  old <- losses(usual)
  new <- losses(strict)
  x <- chosen(usual)
  y <- chosen(strict)
  j <- which.min(original$cv)
  stopifnot(max(abs(old - original$risk)) < 1e-9, all(colSums(x) == original$selected))
  gap <- sc$objective / ref$objective - 1
  if (max(gap, sc$kkt) > 1e-6)
    warning("The saved glmnet threshold did not meet both criteria on this system.")
  data.frame(id = task$id, family = s$family, n = s$n, p = s$p, threshold = thr,
             index = seq_along(l), min = j, lambda = l, count0 = colSums(x),
             count1 = colSums(y), changes = colSums(x != y),
             active = colSums((x != y) & (b != 0)),
             to_ref = colSums(y != chosen(m0)), strict_gap = gap, strict_kkt = sc$kkt,
             default_risk = old, strict_risk = new, rel_pct = 100 * (new / old - 1),
             row.names = NULL)
}

.threshold_study <- function(quick = FALSE, folds = FALSE) {
  v <- read_results("benchmark", "scaling")$measures
  path <- read_results("benchmark", "decisions")$path
  tasks <- Filter(function(t) t$cohort == "benchmark", .decision_tasks())
  if (quick) tasks <- tasks[c(1, 6)]
  run <- if (folds) .threshold_folds else .threshold_case
  out <- do.call(rbind, lapply(tasks, function(t) {
    cat(t$id, "\n")
    run(t, path[path$id == t$id, ], v)
  }))
  if (folds) {
    stopifnot(nrow(out) == length(tasks) * 250L,
              !anyDuplicated(out[c("id", "fold", "index")]))
    for (m in c("default", "strict")) {
      hit <- pmax(out[[paste0(m, ".excess")]], out[[paste0(m, ".kkt")]]) <= 1e-6
      cat(m, sum(hit), "of", length(hit), "training fits met both criteria.\n")
    }
    return(out)
  }
  stopifnot(nrow(out) == length(tasks) * 50L, !anyDuplicated(out[c("id", "index")]))
  print(out[out$index == out$min, c("id", "index", "changes", "active", "rel_pct")],
        row.names = FALSE)
  out
}

if (sys.nframe() == 0L) {
  quick <- "--quick" %in% commandArgs(TRUE)
  folds <- "--folds" %in% commandArgs(TRUE)
  z <- .threshold_study(quick, folds)
  out <- file.path("analysis", "benchmark", "output", "selection")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  file <- paste0("threshold", if (folds) "-folds", if (quick) "-pilot", ".csv")
  write.csv(z, file.path(out, file), row.names = FALSE)
}
