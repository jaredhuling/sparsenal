test_that("compensated products retain intercepts, small differences and missing values", {
  x <- cbind(c(2^54, 2^55), c(1, -2), c(-2^54, -2^55))
  b <- cbind(c(1, 1, 1), c(0, 1, 0), c(0, 0, 0))
  a <- c(0.25, 2, 3)
  expected <- cbind(x[, 2] + a[1], x[, 2] + a[2], rep(a[3], 2))
  expect_equal(.compensated_product(x, b, a), unname(expected), tolerance = 1e-12)
  expect_equal(unname(.free_predict(methods::as(x, "CsparseMatrix"), b, a)),
               unname(expected), tolerance = 1e-12)
  expect_equal(dim(.compensated_product(x, b[, FALSE], numeric())), c(2L, 0L))
  expect_equal(dim(.compensated_product(x[FALSE, ], b, a)), c(0L, 3L))
  x[1, 1] <- NA_real_
  expect_true(all(is.na(.compensated_product(x, b, a)[1, ])))
})

test_that("path and individual checks agree for nearly dependent free predictors", {
  set.seed(20261231L + 7310L)
  n <- 196L
  p <- 48L
  X <- matrix(rnorm(n * p), n)
  eta <- 0.45 * X[, 2] + 0.5 * X[, 7]
  X[, 2] <- X[, 1] + 1e-5 * X[, 2]
  w <- rep(c(0, 1, 1, 2), length.out = n)
  off <- rnorm(n, sd = 0.12)
  groups <- c(1L, 1L, sample(rep(2:24, each = 2L)))
  gw <- c(0, rep(1, 23L))
  pf <- c(0, 0, rep(1, p - 2L))
  for (family in c("gaussian", "binomial", "poisson")) {
    y <- switch(family, gaussian = eta + off + rnorm(n),
                binomial = rbinom(n, 1, plogis(eta + off)), poisson = rpois(n, exp(eta + off)))
    for (grouped in c(FALSE, TRUE)) {
      args <- if (grouped) list(penalty = "group", groups = groups, group.weights = gw) else
        list(penalty = "lasso", penalty.factor = pf)
      f <- suppressWarnings(do.call(sparsenal, c(list(x = X, y = y, family = family,
        lambda = seq(0.55, 0.18, length.out = 16), weights = w, offset = off), args)))
      s <- f$fit_spec
      expect_true(isTRUE(s$free_recovery))
      m <- .free_design(X, s$penalty, NULL, 0, NULL, args$penalty.factor,
                        args$groups, args$group.weights, 0, TRUE, w, family)
      pred <- .free_predict(X, f$beta, f$a0)
      checks <- function(index) {
        one <- f
        one$beta <- f$beta[, index, drop = FALSE]
        one$lambda <- f$lambda[index]
        .free_check(m, one, X, y, pred[, index, drop = FALSE],
                    list(objective = f$objective[index]))
      }
      all_points <- checks(seq_along(f$lambda))
      each <- lapply(seq_along(f$lambda), checks)
      # Different feasible dual points can give different bounds.
      # Compare all primal quantities, and check both dual bounds.
      for (field in c("kkt", "gap"))
        expect_lt(max(all_points[[field]], vapply(each, `[[`, numeric(1), field)), 1e-5)
      mu <- s$family$linkinv(as.numeric(pred + off))
      dev <- matrix(s$family$dev.resids(rep(y, ncol(pred)), mu,
        rep(w / sum(w), ncol(pred))), n)
      expect_equal(f$loss, colSums(dev) / 2, tolerance = 1e-10, ignore_attr = TRUE)
      expected <- vapply(seq_along(f$lambda), function(j) {
        v <- f$beta[, j] * s$scale
        f$lambda[j] * if (grouped) sum(gw * .group_norms(v, f$groups, length(gw))) else
          sum(f$penalty.factor * abs(v))
      }, numeric(1))
      expect_equal(f$penalty_value, expected, tolerance = 1e-11, ignore_attr = TRUE)
    }
  }
})

test_that("solver records preserve the data frame contract for named columns", {
  args <- list(attempt = 1L, objective = 3, audit = TRUE, label = "audit")
  expect_identical(do.call(.robust_attempt, args), do.call(data.frame, args))
  args$objective <- c(point = 3)
  expect_identical(do.call(.robust_attempt, args), do.call(data.frame, args))
  set.seed(20261231L + 7311L)
  f <- sparsenal(matrix(rnorm(360), 60L), rnorm(60L), lambda = c(.5, .25))
  trace <- data.frame(point = 1:2, algorithms = rep("route", 2L), extra = c(1, 2))
  make <- function(f, d) .fit_diagnostic_table(f, f$fit_spec, list(diagnostics = d))
  tab <- make(f, trace)
  expect_identical(tab$extra, trace$extra)
  names(f$lambda) <- c("first", "second")
  expect_identical(rownames(make(f, trace)), names(f$lambda))
})


test_that("one inaccurate point in a long path fails the original score check", {
  set.seed(20261231L + 7316L)
  n <- 216L
  p <- 52L
  X <- matrix(rnorm(n * p), n)
  y <- X[, 2] + X[, 7] + rnorm(n)
  X[, 2] <- X[, 1] + 1e-6 * X[, 2]
  pf <- c(0, 0, rep(1, p - 2L))
  w <- rep(1, n)
  f <- sparsenal(X, y, penalty.factor = pf, lambda = seq(.6, .25, length.out = 12))
  m <- .free_design(X, "lasso", NULL, 0, NULL, pf, NULL, NULL, 0, TRUE, w, "gaussian")
  # Disturb one coefficient at only the sixth penalty. Recompute
  # the predictions and the objective at these coefficients.
  f$beta[7, 6] <- f$beta[7, 6] + .1
  eta <- .free_predict(X, f$beta, f$a0)
  pen <- colSums(f$penalty.factor * abs(as.matrix(f$beta) * f$fit_spec$scale))
  obj <- colMeans((eta - y)^2) / 2 + f$lambda * pen
  check <- .free_check(m, f, X, y, eta, list(objective = obj))
  # A free slope is of order 1e6, so the relative stationarity
  # residual can be small even for this deliberate error. Check
  # the score in its original units and require refusal by the gap.
  v <- as.numeric(f$beta[, 6]) * f$fit_spec$scale
  score <- sum((X[, 7] - mean(X[, 7])) * (eta[, 6] - y)) / n / f$fit_spec$scale[7]
  score <- abs(score + f$lambda[6] * f$penalty.factor[7] * sign(v[7]))
  expect_gt(score, .05)
  expect_gte(check$stationarity[6] * (1 + max(abs(v))), score - 1e-7)
  expect_gt(check$gap[6], 1e-4)
  expect_lt(max(check$kkt[-6]), 1e-5)
  expect_lt(max(check$gap[-6]), 1e-5)
})

test_that("three weighted responses retain their own scales along the path", {
  set.seed(20261231L + 7317L)
  n <- 160L
  p <- 9L
  X <- matrix(rnorm(n * p), n)
  u <- X[, 2] + .5 * X[, 4]
  Y <- sweep(matrix(rnorm(n * 3), n) + u, 2, c(1, .5, 5), "*")
  X[, 2] <- X[, 1] + 1e-6 * X[, 2]
  w <- rep(c(1, 0, 2, 1), length.out = n)
  w <- w / sum(w)
  scale <- function(z) {
    v <- sweep(z, 2, colSums(w * z))
    sqrt(colSums(w * v^2))
  }
  sx <- scale(X)
  sy <- scale(Y)
  f <- sparsenal(X, Y, family = "mgaussian", weights = w,
    standardize = TRUE, standardize.response = TRUE,
    penalty.factor = c(0, 0, rep(1, p - 2L)), lambda = seq(.2, .05, length.out = 11))
  expect_true(isTRUE(f$free_recovery))
  expect_true(all(f$certified))
  eta <- predict(f, X)
  ref <- vapply(seq_along(f$lambda), function(j) {
    b <- do.call(cbind, lapply(f$beta, function(u) u[, j]))
    v <- sweep(b * sx, 2, sy, "/")
    r <- sweep(Y - eta[, , j], 2, sy, "/")
    sum(w * r^2) / 2 + f$lambda[j] * sum(f$penalty.factor * sqrt(rowSums(v^2)))
  }, numeric(1))
  expect_equal(f$objective, ref, tolerance = 1e-9, ignore_attr = TRUE)
})
