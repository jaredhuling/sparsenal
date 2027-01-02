# The effect of numerical accuracy on lasso selection and prediction.
# This experiment uses sparsenal and glmnet 5.2 and runs serially.
# See the study description at the end of this file.
source("analysis/_common.R")
source("analysis/benchmark/helpers.R")
source("analysis/benchmark/census/comp.R")
source("analysis/benchmark/scaling_grid.R")
Sys.setenv(SPARSENAL_ACCELERATE = "0")

# Comparisons of penalty choice, variable selection and prediction.
# Source analysis/_common.R and analysis/benchmark/{helpers,census/comp,scaling_grid}.R first.
# No timing in this study. Fits and folds run serially. See the benchmark README.
.decision_tasks <- function(pilot = FALSE) {
  dims <- c("n1000_p1000", "n3000_p1000", "n1000_p3000", "n10000_p1000", "n1000_p10000")
  ids <- list()
  for (family in c("gaussian", "binomial")) {
    prefix <- paste0("lasso_", family, "_")
    for (i in seq_len(if (pilot) 1L else 25L)) {
      original <- i <= 5L
      point <- paste0(prefix, dims[if (original) i else 1L])
      id <- if (pilot) paste0("pilot_", family) else if (original) point else
        sprintf("rep_%s_%02d", family, i - 5L)
      s <- scaling_grid()[[point]]$spec
      if (pilot) {
        s$n <- 180L
        s$p <- if (family == "gaussian") 120L else 220L
        s$k <- 10L
        s$ratio <- if (s$n >= s$p) .01 else .05
        s$nlambda <- 15L
      }
      ids[[id]] <- list(id = id, point = point, spec = s,
        cohort = if (pilot) "pilot" else if (original) "benchmark" else "replication",
        seed = if (original && !pilot) make_seed("benchmark", point) else
          make_seed("lasso_decisions", id, "train"),
        fold1 = make_seed("lasso_decisions", id, "folds1"),
        fold2 = make_seed("lasso_decisions", id, "folds2"),
        test = make_seed("lasso_decisions", id, "test"))
    }
  }
  seeds <- unlist(lapply(ids, function(x) x[c("seed", "fold1", "fold2", "test")]))
  stopifnot(!anyDuplicated(seeds))
  ids
}

.decision_fit <- function(x, y, family, lam, method) {
  warnings <- character()
  obj <- withCallingHandlers(
    switch(method,
      reference = sparsenal::sparsenal(x, y, family = family, lambda = lam, tol = 1e-10),
      sparsenal = sparsenal::sparsenal(x, y, family = family, lambda = lam),
      glmnet = glmnet::glmnet(x, y, family = family, lambda = lam),
      tighter = glmnet::glmnet(x, y, family = family, lambda = lam,
                   control = list(thresh = 1e-9, maxit = 1e7)),
      stop("Unknown fit")
    ), warning = function(w) {
      warnings <<- unique(c(warnings, conditionMessage(w)))
      invokeRestart("muffleWarning")
    })
  B <- as.matrix(obj$beta)
  a <- as.numeric(obj$a0)
  stopifnot(length(a) == length(lam), length(obj$lambda) == length(lam),
    nrow(B) == ncol(x), ncol(B) == length(lam), all(is.finite(B)), all(is.finite(a)),
    max(abs(obj$lambda / lam - 1)) < 1e-8)
  if (method %in% c("sparsenal", "reference"))
    stopifnot(length(obj$certified) == length(lam), all(obj$certified))
  list(B = B, a = a, warnings = paste(warnings, collapse = " | "),
       reported = if (method %in% c("sparsenal", "reference")) as.numeric(obj$objective))
}
.decision_logits <- function(x, cf, j = seq_along(cf$a))
  sweep(x %*% cf$B[, j, drop = FALSE], 2, cf$a[j], "+")
.decision_log1p <- function(z) pmax(z, 0) + log1p(exp(-abs(z)))
.decision_loss <- function(y, eta, gauss)
  if (gauss) (y - eta)^2 else .decision_log1p(eta) - y * eta

# A feasible dual value supplies a second check on the reference objective.
# Balance the intercept equation first. Contract the scores until the
# slope scores are inside the constraint set. This calculation uses the
# fitted coefficients in the original units and no solver diagnostics.
.decision_dual <- function(x, y, scale, eta, lam, gauss, objective) {
  n <- length(y)
  if (gauss) {
    d <- y - eta
    d <- sweep(d, 2L, colMeans(d))
  } else {
    balance <- function(z) {
      f <- function(a) mean(plogis(z + a)) - mean(y)
      a <- stats::uniroot(f, c(-max(z) - 50, -min(z) + 50),
                          tol = .Machine$double.eps^0.9)$root
      plogis(z + a) - y
    }
    d <- vapply(seq_len(ncol(eta)), function(i) balance(eta[,i]), numeric(n))
  }
  ab <- (crossprod(x, d) / n - tcrossprod(colMeans(x), colMeans(d))) / scale
  f <- pmax(1, apply(abs(ab), 2, max) / lam) * (1 + 1e-12)
  u <- sweep(d, 2L, f, "/")
  stopifnot(max(abs(colMeans(u))) < 1e-11, all(apply(abs(ab), 2, max) / f <= lam))
  if (gauss) {
    dual <- colMeans(y * u - u^2 / 2)
  } else {
    q <- y + u
    stopifnot(min(q) >= 0, max(q) <= 1)
    h <- function(v) v * log(pmax(v, .Machine$double.xmin))
    dual <- -colMeans(h(q) + h(1 - q))
  }
  bound <- (objective - dual) / objective
  stopifnot(all(is.finite(bound)), min(bound) > -1e-9)
  bound
}

# Calculate the loss and first order conditions directly in the original data.
# For Gaussian regression the intercept is checked separately.
.decision_score <- function(x, y, scale, cf, lam, gauss) {
  eta <- .decision_logits(x, cf)
  n <- nrow(x)
  r <- if (gauss) eta - y else plogis(eta) - y
  intercept <- colMeans(r)
  G <- (crossprod(x, r) / n - tcrossprod(colMeans(x), intercept)) / scale
  B <- cf$B * scale
  z <- B - G
  diff <- B - sign(z) * pmax(sweep(abs(z), 2, lam, "-"), 0)
  norm2 <- function(a) sqrt(colSums(a^2))
  kkt <- if (gauss) norm2(diff) / (1 + norm2(B) + sqrt(colMeans(r^2))) else
    pmax(norm2(diff), abs(intercept)) / (1 + norm2(B) + norm2(G))
  loss <- colMeans(.decision_loss(y, eta, gauss)) / (if (gauss) 2 else 1)
  objective <- loss + lam * colSums(abs(B))
  if (gauss) stopifnot(max(abs(intercept)) < 1e-7)
  if (length(cf$reported)) {
    stopifnot(length(cf$reported) == length(lam), max(abs(objective / cf$reported - 1)) < 1e-8)
  }
  stopifnot(all(is.finite(kkt)), all(is.finite(objective)), all(objective > 0))
  bound <- .decision_dual(x, y, scale, eta, lam, gauss, objective)
  list(objective = objective, kkt = kkt, intercept = abs(intercept), bound = bound,
       mu = if (gauss) eta else plogis(eta))
}

# Compute the population risk under the common factor model.
# For the logistic model integrate a one dimensional expectation. Check the
# integration by recomputing the conditional cross entropy with a second formula.
.decision_population <- function(true_b, rho, sigma) {
  dot <- function(x, y) (1 - rho) * sum(x * y) + rho * sum(x) * sum(y)
  s2 <- dot(true_b, true_b)
  int <- function(f) integrate(function(z) f(z) * dnorm(z), -Inf, Inf,
                rel.tol = 1e-11, abs.tol = 1e-12, subdivisions = 500L)$value
  logistic <- is.null(sigma)
  if (logistic) {
    deriv <- int(function(z) plogis(sqrt(s2) * z) * plogis(-sqrt(s2) * z))
    check <- int(function(z) z * plogis(sqrt(s2) * z)) / sqrt(s2)
    stopifnot(abs(check - deriv) < 1e-10)
  }
  function(a, b) {
    if (!logistic)
      return(sigma^2 + a^2 + dot(b - true_b, b - true_b))
    sd <- sqrt(dot(b, b))
    cross <- dot(b, true_b)
    m <- int(function(z) .decision_log1p(a + sd * z)) - a / 2 - cross * deriv
    check <- int(function(z) {
      t <- abs(a + sd * z)
      t / 2 + log1p(exp(-t))
    }) -
      cross * int(function(z) z * (plogis(sqrt(s2) * z) - .5)) / sqrt(s2)
    stopifnot(abs(check - m) < 1e-9, m > 0)
    m
  }
}
.decision_cv <- function(x, y, family, lam, method, fold) {
  K <- 5L
  stopifnot(all(tabulate(fold, K) == nrow(x) / K))
  losses <- matrix(NA_real_, K, length(lam))
  warnings <- character()
  for (k in seq_len(K)) {
    test <- fold == k
    cf <- .decision_fit(x[!test, , drop = FALSE], y[!test], family, lam, method)
    eta <- .decision_logits(x[test, , drop = FALSE], cf)
    losses[k, ] <- colMeans(.decision_loss(y[test], eta, family == "gaussian"))
    if (nzchar(cf$warnings)) warnings <- c(warnings, paste(k, cf$warnings))
  }
  mu <- colMeans(losses)
  se <- apply(losses, 2, stats::sd) / sqrt(K)
  best <- which.min(mu)
  small <- min(which(mu <= mu[best] + se[best]))
  stopifnot(all(is.finite(losses)), best >= small)
  list(loss = losses, mu = mu, se = se, choice = c(min = best, oneSE = small),
       warnings = paste(warnings, collapse = " | "))
}

.decision_run <- function(task, grid = NULL) {
  s <- task$spec
  N <- s$n
  L <- s$nlambda
  gauss <- s$family == "gaussian"
  d <- make_design(s, task$seed)
  x <- d$x
  y <- d$y
  scale <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  lmax <- max(abs(crossprod(x, y - mean(y)) / (N * scale)))
  lam <- exp(seq(log(lmax), log(s$ratio * lmax), length.out = L))
  if (!is.null(grid)) {
    stopifnot(length(grid) == L, max(abs(grid / lam - 1)) < 1e-12)
    lam <- grid
  }
  true_b <- d$beta
  sde <- sd(drop(x %*% true_b))
  if (!gauss) true_b <- true_b * s$eta_sd / sde
  sigma <- if (gauss) sde / sqrt(s$snr) else NULL
  population <- .decision_population(true_b, s$rho, sigma)
  truth <- true_b != 0
  stopifnot(sum(truth) == s$k, all(diff(lam) < 0), min(lam) > 0)
  partition <- function(seed) {
    set.seed(seed)
    sample(rep(1:5, each = N / 5))
  }
  fold1 <- partition(task$fold1)
  fold2 <- partition(task$fold2)
  stopifnot(!identical(fold1, fold2))
  settings <- c("reference", "glmnet", "tighter", "sparsenal")
  named <- function(x, f) setNames(lapply(x, f), x)
  models <- named(settings, function(k) .decision_fit(x, y, s$family, lam, k))
  ref <- models$reference
  score <- lapply(models, function(f) .decision_score(x, y, scale, f, lam, gauss))
  stopifnot(max(score$reference$kkt) < 1e-6, max(score$reference$bound) < 1e-6)
  # Apply weak duality to the same problem at each penalty value.
  lower <- Reduce(pmax, lapply(score, function(z) z$objective * (1 - z$bound)))
  rms_limit <- function(primal) {
    gap <- primal - lower
    stopifnot(all(gap >= -1e-9 * abs(primal)))
    sqrt((if (gauss) 2 else .5) * pmax(0, gap))
  }
  rms_train <- sqrt(mean((y - mean(y))^2))
  cv <- named(settings, function(k) .decision_cv(x, y, s$family, lam, k, fold1))
  cv$folds <- .decision_cv(x, y, s$family, lam, "reference", fold2)
  # Every choice has been fixed before drawing a test observation.
  ntest <- 4000L
  set.seed(task$test)
  # Generate every column, including the ones excluded by all fits.
  # Keep only columns needed for prediction and the true signal.
  needed <- which(Reduce("|", c(list(truth), lapply(models, function(m)
    rowSums(abs(m$B)) > 0))))
  common <- sqrt(s$rho) * rnorm(ntest)
  xt <- matrix(0, ntest, length(needed))
  for (i in seq(1L, s$p, by = 250L)) {
    cols <- i:min(i + 249L, s$p)
    zz <- matrix(rnorm(ntest * length(cols)), ntest)
    ix <- which(needed %in% cols)
    if (length(ix)) xt[, ix] <- sqrt(1 - s$rho) * zz[, match(needed[ix], cols), drop = FALSE] + common
  }
  truth_eta <- drop(xt %*% true_b[needed])
  yt <- if (gauss) truth_eta + rnorm(ntest, sd = sigma) else
    rbinom(ntest, 1L, plogis(truth_eta))
  predictions <- lapply(models, function(m) {
    f <- m
    f$B <- m$B[needed, , drop = FALSE]
    eta <- .decision_logits(xt, f)
    list(eta = eta, mu = if (gauss) eta else plogis(eta),
         loss = .decision_loss(yt, eta, gauss))
  })
  rms0 <- sqrt(mean((yt - mean(y))^2))
  # Retain the second moments for an independent check of the calculation.
  mom <- function(u, v) (1 - s$rho) * sum(u * v) + s$rho * sum(u) * sum(v)
  # Use the scale of the reference at the same lambda for the threshold.
  threshold <- apply(abs(ref$B * scale), 2, max)
  support <- function(m, thr = 1e-10)
    sweep(abs(m$B * scale), 2, threshold * thr, ">")
  active <- lapply(models, support)
  check <- function(k) {
    z <- score[[k]]
    g <- z$objective / score$reference$objective - 1
    stopifnot(min(g) > -1e-7)
    pr <- predictions[[k]]
    training <- sqrt(colMeans((z$mu - score$reference$mu)^2))
    limit <- rms_limit(z$objective) + rms_limit(score$reference$objective)
    stopifnot(all(training <= limit + 1e-7))
    data.frame(method = k, index = seq_len(L), lambda = lam,
      objective = z$objective, kkt = z$kkt, gap = g,
      bound = z$bound, lower = lower, gap_bound = z$objective - lower,
      training = training, training_rel = training / rms_train,
      rms_bound = rms_limit(z$objective), limit = limit, limit_rel = limit / rms_train,
      intercept = z$intercept, cv = cv[[k]]$mu, se = cv[[k]]$se,
      selected = colSums(active[[k]]), added = colSums(active[[k]] & !active$reference),
      omitted = colSums(!active[[k]] & active$reference),
      a = models[[k]]$a,
      variance = apply(models[[k]]$B, 2, function(b) mom(b, b)),
      true_variance = mom(true_b, true_b),
      covariance = apply(models[[k]]$B, 2, function(b) mom(b, true_b)),
      prediction = sqrt(colMeans((pr$mu - predictions$reference$mu)^2)),
      prediction_rel = sqrt(colMeans((pr$mu - predictions$reference$mu)^2)) / rms0,
      test = colMeans(pr$loss),
      risk = vapply(seq_len(L), function(j) population(models[[k]]$a[j], models[[k]]$B[, j]), 0))
  }
  bypath <- lapply(settings, check)
  names(bypath) <- settings
  detail <- do.call(rbind, bypath)
  estimate <- function(k, rule, tuning) {
    method <- if (k == "folds") "reference" else k
    a <- cv$reference$choice[[rule]]
    j <- if (tuning == "fixed") a else cv[[k]]$choice[[rule]]
    src <- bypath[[method]][j, ]
    vs <- bypath$reference[a, ]
    pr <- predictions[[method]]
    same <- active[[method]][, j]
    target <- active$reference[, a]
    change <- xor(same, target)
    eta0 <- predictions$reference$mu[, a]
    mu <- pr$mu[, j]
    se0 <- cv$reference$se[a]
    db <- abs(models[[method]]$B[, j] - ref$B[, a]) * scale
    beta_scale <- max(threshold[a], .Machine$double.eps)
    nr <- if (gauss) NA_real_ else mean((mu >= .5) != (eta0 >= .5))
    risk <- src$risk - vs$risk
    sj <- function(t) abs(models[[method]]$B[, j] * scale) > threshold[j] * t
    sa <- function(t) abs(ref$B[, a] * scale) > threshold[a] * t
    width <- se0
    stopifnot(width > 0)
    data.frame(method = k, rule = rule, tuning = tuning, best = cv[[k]]$choice[["min"]],
      index = j, lambda = lam[j], ref_index = a, ref_lambda = lam[a],
      kkt = src$kkt, gap = src$gap, bound = src$bound,
      training_at_lambda = src$training_rel, limit_at_lambda = src$limit_rel,
      passes = max(src$gap, src$kkt) <= 1e-6,
      cv_loss = cv[[k]]$mu[j], ref_cv_loss = cv$reference$mu[a], se_ref = width,
      cv_at_choice = cv$reference$mu[j], cv_cost_se = (cv$reference$mu[j] - vs$cv) / width,
      cv_change_se = (cv[[k]]$mu[a] - vs$cv) / width,
      selected = sum(same), ref_selected = sum(target), added = sum(same & !target),
      omitted = sum(!same & target), different = sum(change),
      changed1e6 = sum(xor(sj(1e-6), sa(1e-6))), changed1e4 = sum(xor(sj(1e-4), sa(1e-4))),
      changed1pct = sum(xor(sj(.01), sa(.01))),
      changed_truth = sum(change & truth), changed_null = sum(change & !truth),
      changed_large = sum(change & (db > .01 * beta_scale)),
      selected_truth = sum(same & truth), ref_truth = sum(target & truth),
      selected_null = sum(same & !truth), ref_null = sum(target & !truth),
      max_change = max(db), max_change_rel = max(db) / beta_scale,
      max_switched_rel = max(c(0, db[change])) / beta_scale,
      test = src$test, ref_test = vs$test, test_diff = src$test - vs$test,
      test_diff_se = sd(pr$loss[, j] - predictions$reference$loss[, a]) / sqrt(ntest),
      risk = src$risk, ref_risk = vs$risk, risk_diff = risk,
      risk_rel = risk / vs$risk, signal_risk = population(0, true_b),
      pred_rms = sqrt(mean((mu - eta0)^2)), pred_rms_rel = sqrt(mean((mu - eta0)^2)) / rms0,
      pred_max = max(abs(mu - eta0)), flip = nr)
  }
  rows <- list()
  for (rule in c("min", "oneSE")) for (tuning in c("fixed", "own")) {
    keys <- if (tuning == "fixed") settings else c(settings, "folds")
    for (k in keys) rows[[length(rows) + 1L]] <- estimate(k, rule, tuning)
  }
  decisions <- do.call(rbind, rows)
  met <- decisions$method == "reference"
  stopifnot(nrow(decisions) == 18L, all(decisions$different[met] == 0),
    all(decisions$risk_diff[met] == 0), all(decisions$pred_rms[met] == 0),
    all(decisions$selected - decisions$ref_selected == decisions$added - decisions$omitted),
    all(decisions$changed_truth + decisions$changed_null == decisions$different))
  info <- data.frame(id = task$id, cohort = task$cohort, family = s$family, n = N, p = s$p,
    seed = task$seed, test_seed = task$test, fold1 = task$fold1, fold2 = task$fold2,
    ntest = ntest, correlation = s$rho, sd_train = sde, noise = if (gauss) sigma else NA,
    scale0 = rms0, train_scale = rms_train)
  add_columns <- function(a) {
    z <- cbind(info[rep(1L, nrow(a)), , drop = FALSE], a)
    rownames(z) <- NULL
    z
  }
  warning <- c(vapply(models, function(m) m$warnings, ""), vapply(cv, function(m) m$warnings, ""))
  list(protocol = "lasso-decisions-v1", task = task,
    versions = vapply(c("sparsenal", "glmnet"), function(pkg) as.character(packageVersion(pkg)), ""),
    choices = add_columns(decisions), path = add_columns(detail), cv = cv,
    warnings = warning[nzchar(warning)], fold1 = fold1, fold2 = fold2)
}

# Run from the package root with one numerical thread. For the original
# ten cases use each 50 point sequence stored by the main study.
.decision_study <- function(dest, selection, pilot = FALSE, ids = NULL,
                            before = function() NULL, grid_reader = NULL) {
  tasks <- .decision_tasks(pilot)
  if (is.null(ids)) ids <- names(tasks)
  stopifnot(length(ids) > 0L, !anyDuplicated(ids), all(ids %in% names(tasks)))
  if (is.null(grid_reader))
    grid_reader <- function(t) {
      f <- file.path(selection, paste0("res_", t$point, ".rds"))
      r <- readRDS(f)
      stopifnot(identical(r$protocol, "common-grid-v2"), r$name == t$point,
                length(r$lam) == 50L)
      r$lam
    }
  dir.create(dest, showWarnings = FALSE, recursive = TRUE)
  errors <- character()
  for (id in ids) {
    task <- tasks[[id]]
    out <- file.path(dest, paste0(id, ".rds"))
    before()
    if (file.exists(out)) {
      u <- readRDS(out)
      stopifnot(identical(task, u$task), identical(u$protocol, "lasso-decisions-v1"))
      next
    }
    cat("Starting", id, format(Sys.time()), "\n")
    flush(stdout())
    ans <- tryCatch({
      lam <- if (task$cohort == "benchmark") grid_reader(task)
      .decision_run(task, lam)
    }, error = function(e) e)
    if (inherits(ans, "error")) {
      cat("Failed", id, conditionMessage(ans), "\n")
      errors[id] <- conditionMessage(ans)
      if (length(errors) >= 3L) break
      next
    }
    stopifnot(identical(task, ans$task), nrow(ans$path) == 4 * task$spec$nlambda)
    tmp <- tempfile(tmpdir = dest, pattern = "staging")
    saveRDS(ans, tmp)
    stopifnot(identical(readRDS(tmp), ans), !file.exists(out), file.rename(tmp, out))
    cat("Saved", id, nrow(ans$path), "path rows,", nrow(ans$choices), "comparisons,",
        length(ans$warnings), "warnings\n")
    if (length(ans$warnings)) print(ans$warnings)
    ans <- NULL
    gc(FALSE)
  }
  if (length(errors)) {
    print(errors)
    stop("Incomplete decision study")
  }
}
.decision_collect <- function(dest, pilot = FALSE) {
  tasks <- .decision_tasks(pilot)
  z <- lapply(names(tasks), function(id) {
    m <- readRDS(file.path(dest, paste0(id, ".rds")))
    stopifnot(identical(m$protocol, "lasso-decisions-v1"), identical(m$task, tasks[[id]]),
      identical(m$versions, vapply(c("sparsenal", "glmnet"),
        function(pkg) as.character(packageVersion(pkg)), "")),
      all(m$path$id == id), all(m$choices$id == id))
    for (method in names(m$cv)) {
      u <- m$cv[[method]]
      mm <- colMeans(u$loss)
      se <- sqrt(colSums(sweep(u$loss, 2, mm)^2) / (5 * 4))
      imin <- which(mm == min(mm))[1]
      j <- which(mm <= mm[imin] + se[imin])[1]
      stopifnot(nrow(u$loss) == 5L, ncol(u$loss) == m$task$spec$nlambda,
        max(abs(u$se - se)) < 1e-9, identical(as.integer(u$choice), c(imin, j)))
      d <- subset(m$choices, tuning == "own")
      d <- d[d$method == method, ]
      stopifnot(d$index[d$rule == "min"] == imin, d$index[d$rule == "oneSE"] == j)
    }
    m
  })
  names(z) <- names(tasks)
  join <- function(name) {
    m <- do.call(rbind, lapply(z, `[[`, name))
    rownames(m) <- NULL
    m
  }
  path <- join("path")
  choices <- join("choices")
  stopifnot(nrow(path) == length(tasks) * 4L * if (pilot) 15L else 50L,
    nrow(choices) == length(tasks) * 18L, !anyDuplicated(path[c("id","method","index")]),
    !anyDuplicated(choices[c("id","method","rule","tuning")]),
    all(choices$risk >= choices$signal_risk - 1e-10),
    all(choices$passes[choices$method == "reference"]),
    all(choices$different == choices$added + choices$omitted))
  list(protocol = "lasso-decisions-v1", choices = choices, path = path,
       warnings = lapply(z, `[[`, "warnings"), versions = z[[1]]$versions)
}

# The numerical comparison is at a fixed penalty. The statistical comparison
# also permits the penalty to change following cross validation.
# Run from the package root with Rscript analysis/benchmark/selection/decisions.R
# after study.R. For a small check use --quick. The results of that check
# remain separate from those in the article.
.decision_main <- function() {
  loc <- file.path("analysis", "benchmark", "output", "selection")
  pilot <- "--quick" %in% commandArgs(TRUE)
  dest <- file.path(loc, if (pilot) "cv-pilot" else "cv-study")
  .decision_study(dest, loc, pilot)
  z <- .decision_collect(dest, pilot)
  print(with(subset(z$choices, rule == "min" & tuning == "own"),
             table(cohort, family, method, index == ref_index)))
  if (!pilot) {
    write_results(z, "benchmark", "decisions",
      seed_info = list(rule = "make_seed for data, fold assignments and test data. See .decision_tasks."))
  }
  invisible(z)
}

if (!isTRUE(getOption("sparsenal.benchmark.source_only"))) .decision_main()
