# The active-set Newton path solver for logistic and Poisson lasso fits
# (inst/include/glm_active_newton.h) against the earlier engine
# (SSNAL_GLM_ACTIVE_NEWTON = "0") and the optimality conditions.
an_data <- function(n, p, family, scale = 1) {
  X <- matrix(rnorm(n * p), n) + rnorm(n)
  b <- c(1, -1, .5, rep(0, p - 3)) * scale
  eta <- as.numeric(scale(X, scale = FALSE) %*% b)
  y <- if (family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(pmin(.4 * eta + .5, 5)))
  list(X = X, y = as.numeric(y))
}
an_old <- function(code) withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"), code)
# Largest violation of the optimality conditions on the standardized scale.
an_violation <- function(f, X, y, w = rep(1, nrow(X)), off = 0, pf = rep(1, ncol(X))) {
  w <- w / mean(w); n <- nrow(X)
  s <- sqrt(colSums(w * sweep(X, 2, colSums(w * X) / n)^2) / n)
  B <- as.matrix(f$beta)
  max(vapply(seq_along(f$lambda), function(j) {
    eta <- f$a0[j] + as.numeric(X %*% B[, j]) + off
    mu <- if (identical(f$family, "binomial")) plogis(eta) else exp(eta)
    r <- w * (mu - y) / n
    g <- (as.numeric(crossprod(X, r)) - sum(r) * colSums(w * X) / n) / s
    l <- f$lambda[j] * pf
    on <- B[, j] != 0
    max(abs(sum(r)), abs(g + l * sign(B[, j]))[on], (abs(g) - l)[!on])
  }, 0))
}

test_that("logistic and Poisson lasso paths meet the optimality conditions", {
  skip_if_not_installed("withr")
  set.seed(20261222)
  for (family in c("binomial", "poisson")) for (shape in list(c(300L, 20L), c(80L, 200L))) {
    d <- an_data(shape[1], shape[2], family)
    fit <- function() sparsenal(d$X, d$y, family = family, nlambda = 20, lambda.min.ratio = .05,
                                control = list(fdev = 0, devmax = 2))
    f <- fit()
    g <- an_old(fit())
    label <- paste(family, shape[1], shape[2])
    expect_true(all(f$certified), info = label)
    expect_true(all(f$diagnostics$solver_route == "active-set-newton"), info = label)
    expect_false(any(grepl("active-set-newton", g$diagnostics$solver_route)), info = label)
    expect_lt(an_violation(f, d$X, d$y), 5e-6)
    expect_equal(f$diagnostics$objective, g$diagnostics$objective, tolerance = 1e-8, info = label)
    expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-4, info = label)
  }
})

test_that("observation weights, offsets and penalty factors are used", {
  skip_if_not_installed("withr")
  set.seed(20261223)
  for (family in c("binomial", "poisson")) {
    d <- an_data(200L, 30L, family)
    w <- rexp(200) + .05
    off <- rnorm(200, 0, .3)
    pf <- c(0, runif(29, .5, 2))
    fit <- function(...) do.call(sparsenal, exported_args(list(d$X, d$y, family = family, weights = w, offset = off, nlambda = 15,
                                   lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2), ...)))
    f <- fit()
    expect_true(all(f$certified))
    expect_true(all(f$diagnostics$solver_route == "active-set-newton"))
    expect_lt(an_violation(f, d$X, d$y, w, off), 5e-6)
    f <- fit(penalty.factor = pf)
    g <- an_old(fit(penalty.factor = pf))
    expect_true(all(f$certified))
    expect_true(all(grepl("active-set-newton", f$diagnostics$solver_route)))
    expect_true(all(as.matrix(f$beta)[1, ] != 0))
    expect_equal(f$diagnostics$objective, g$diagnostics$objective, tolerance = 1e-8)
    expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-4)
  }
})

test_that("paths near saturation and duplicate columns stay certified", {
  skip_if_not_installed("withr")
  set.seed(20261224)
  for (family in c("binomial", "poisson")) {
    d <- an_data(60L, 150L, family)
    d$X[, 2] <- d$X[, 1]
    fit <- function() sparsenal(d$X, d$y, family = family, nlambda = 25, lambda.min.ratio = .005,
                                control = list(fdev = 0, devmax = .97))
    f <- fit()
    g <- an_old(fit())
    m <- min(length(f$lambda), length(g$lambda))
    expect_gte(sum(f$certified[seq_len(m)]), sum(g$certified[seq_len(m)]))
    expect_false(anyNA(f$kkt))
    expect_equal(f$diagnostics$objective[seq_len(m)], g$diagnostics$objective[seq_len(m)], tolerance = 1e-6)
  }
})

test_that("the path agrees with a tightly converged glmnet path", {
  skip_if_not_installed("glmnet")
  set.seed(20261225)
  d <- an_data(150L, 60L, "binomial")
  f <- sparsenal(d$X, d$y, family = "binomial", nlambda = 15, lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2))
  g <- glmnet::glmnet(d$X, d$y, family = "binomial", lambda = f$lambda, thresh = 1e-14, maxit = 1e7)
  expect_equal(as.matrix(f$beta), as.matrix(g$beta), tolerance = 1e-5, ignore_attr = TRUE)
  expect_equal(as.numeric(f$a0), as.numeric(g$a0), tolerance = 1e-5)
})

test_that("the certificate's intercept refit allows for rounding in a long sum", {
  # The loss is a sum of n terms, with relative rounding error near sqrt(n) eps.
  # A fixed 1e-14 rejected refit steps at large n, and accurate points were
  # reported with an infinite duality gap (13 of these 40).
  set.seed(20261226)
  n <- 100000L
  X <- scale(matrix(rnorm(n * 2L), n)) * sqrt(n / (n - 1))
  y <- as.numeric(rbinom(n, 1, plogis(X[, 1] - .5 * X[, 2])))
  f <- sparsenal(X, y, family = "binomial", lambda = c(.1, .05), standardize = FALSE, control = list(fdev = 0))
  k <- 40L
  r <- sparsenal:::glm_lasso_certify_cpp(X, y, rep(1, n), rep(0, n), 3L, 0, 0, rep(.05, k),
    matrix(as.numeric(f$beta[, 2]), 2, k), f$a0[2] + 10^seq(-11, -7, length.out = k),
    rep(1e-9, k), rep(1, k), 1e-6, NULL, FALSE)
  expect_true(all(is.finite(r$gap)))
  expect_lt(max(r$gap), 1e-6)
})

test_that("a path continued from a stored point agrees with the uninterrupted path", {
  set.seed(20261227)
  d <- an_data(120L, 200L, "binomial")
  X <- scale(d$X) * sqrt(120 / 119)
  lam <- .2 * .85^(0:19)
  path <- function(lambda, a0, ...) glm_sieve_path_cpp(X, d$y, rep(1, 120), rep(0, 120), code = 3L,
    theta = 0, var_power = 0, lambda = lambda, sigma_init = 1, solver_code = 0L, tol = 1e-8,
    max_irls = 100L, max_outer = 200L, max_inner = 50L, sigma_scale = 1.5, sigma_max = 1e6,
    glm_method = 2L, a0_init = a0, fdev = 0, devmax = 2, ...)
  full <- path(lam, qlogis(mean(d$y)))
  head <- path(lam[1:8], qlogis(mean(d$y)))
  tail <- path(lam[-(1:8)], head$a0[8], x_init = head$beta[, 8], lambda_prev = lam[8], nsolved = 8L,
               seen = rowSums(head$beta != 0) > 0)
  expect_true(all(full$converged) && all(head$converged) && all(tail$converged))
  expect_equal(cbind(head$beta, tail$beta), full$beta, tolerance = 1e-5)
})

test_that("points beyond the iteration limit are not reported as converged", {
  set.seed(20261228)
  d <- an_data(100L, 30L, "binomial")
  X <- scale(d$X)
  p <- glm_solve_path_cpp(X, d$y, rep(1, 100), rep(0, 100), code = 3L, theta = 0, var_power = 0,
    lambda = .01, sigma_init = 1, solver_code = 0L, tol = 1e-12, max_irls = 1L, max_outer = 1L,
    max_inner = 1L, sigma_scale = 1.5, sigma_max = 1e6, glm_method = 2L)
  expect_false(p$converged[1])
  expect_true(is.finite(p$kkt[1]))
})

test_that("sparse designs meet the optimality conditions and agree with dense ones", {
  skip_if_not_installed("withr")
  set.seed(20261229)
  for (family in c("binomial", "poisson")) for (shape in list(c(400L, 60L), c(150L, 300L))) {
    X <- as.matrix(Matrix::rsparsematrix(shape[1], shape[2], .08))
    X[, 4] <- X[, 4] + 2                       # a full column
    eta <- as.numeric(X[, 1:3] %*% c(2, -2, 1.5))
    y <- as.numeric(if (family == "binomial") rbinom(shape[1], 1, plogis(eta)) else rpois(shape[1], exp(.5 * eta)))
    Xs <- methods::as(X, "CsparseMatrix")
    pf <- c(0, runif(shape[2] - 1, .5, 2))
    for (extra in list(list(), list(penalty.factor = pf))) {
      fit <- function(x) do.call(sparsenal, exported_args(c(list(x, y, family = family, nlambda = 15, lambda_min_ratio = .05,
                                                   fdev = 0, devmax = 2), extra)))
      f <- fit(Xs)
      expect_true(all(f$certified))
      expect_true(all(f$diagnostics$solver_route == "active-set-newton"))
      if (!length(extra)) expect_lt(an_violation(f, X, y), 5e-6)
      expect_equal(f$diagnostics$objective, fit(X)$diagnostics$objective, tolerance = 1e-8)
      expect_equal(f$diagnostics$objective, an_old(fit(Xs))$diagnostics$objective, tolerance = 1e-8)
    }
  }
})

# Stationarity of an MCP path: the derivative of the penalty is
# sign(b) max(l - |b| / gamma, 0) on nonzero standardized coefficients.
an_mcp_violation <- function(f, X, y) {
  n <- nrow(X); s <- sqrt(colMeans(scale(X, scale = FALSE)^2)); g <- f$gamma_effective
  B <- as.matrix(f$beta)
  vapply(seq_along(f$lambda), function(j) {
    eta <- f$a0[j] + as.numeric(X %*% B[, j])
    r <- ((if (identical(f$family, "binomial")) plogis(eta) else exp(eta)) - y) / n
    grad <- (as.numeric(crossprod(X, r)) - sum(r) * colMeans(X)) / s
    b <- B[, j] * s; l <- f$lambda[j]; on <- b != 0
    max(abs(sum(r)), abs(grad + sign(b) * pmax(l - abs(b) / g, 0))[on], (abs(grad) - l)[!on])
  }, 0)
}

test_that("MCP paths are stationary and certified, for dense and sparse designs", {
  skip_if_not_installed("withr")
  set.seed(20261230)
  for (family in c("binomial", "poisson")) for (scaling in c("curvature", "none")) {
    d <- an_data(300L, 60L, family)
    fit <- function(x = d$X) sparsenal(x, d$y, family = family, penalty = "mcp", gamma_scale = scaling,
                                       nlambda = 12, lambda.min.ratio = .1)
    f <- fit(); g <- an_old(fit())
    label <- paste(family, scaling)
    expect_true(all(f$certified), info = label)
    expect_true(all(f$diagnostics$solver_route == "active-set-newton"), info = label)
    expect_lt(max(an_mcp_violation(f, d$X, d$y)), 5e-6)
    # From the same start (the null model) the new solution is no worse. Later
    # points start from different solutions and can differ in either direction.
    expect_lte(f$diagnostics$objective[1], g$diagnostics$objective[1] * (1 + 1e-6))
    h <- fit(methods::as(d$X, "CsparseMatrix"))
    expect_true(all(h$certified), info = label)
    expect_lt(max(an_mcp_violation(h, d$X, d$y)), 5e-6)
    # Rounding can select another local solution at single points.
    expect_equal(h$diagnostics$objective, f$diagnostics$objective, tolerance = 1e-3, info = label)
  }
})

test_that("a zero MCP coefficient leaves zero when its other minimizer is lower", {
  # gamma times the curvature is below 1, so with one predictor the profile
  # objective has local minimizers at zero and past the knot.
  set.seed(20261231)
  n <- 400
  x <- rnorm(n); X <- cbind(x, rnorm(n)); y <- rbinom(n, 1, plogis(.9 * x))
  f <- sparsenal(X, y, family = "binomial", penalty = "mcp", gamma = 1.5, gamma_scale = "none", nlambda = 25,
                 lambda.min.ratio = .1)
  s <- sqrt(colMeans(scale(X, scale = FALSE)^2))
  pen <- function(b, l) ifelse(abs(b) <= 1.5 * l, l * abs(b) - b^2 / 3, .75 * l^2)
  for (j in seq_along(f$lambda)) {
    b <- as.matrix(f$beta)[, j]
    value <- function(v, a) mean(log1p(exp(a + X %*% v)) - y * (a + X %*% v)) + sum(pen(v * s, f$lambda[j]))
    here <- value(b, f$a0[j])
    for (k in 1:2) for (v in seq(-1.5, 1.5, .25)) {
      z <- b; z[k] <- v
      expect_gte(optimize(function(a) value(z, a), c(-3, 3))$objective, here - 2e-3)
    }
  }
})

test_that("jumps to a separated fit are undone", {
  set.seed(20270101)
  X <- matrix(rnorm(100 * 200), 100); y <- rbinom(100, 1, plogis(X[, 1] - X[, 2]))
  f <- suppressWarnings(sparsenal(X, y, family = "binomial", penalty = "mcp", gamma = 1.5, gamma_scale = "none",
                                  nlambda = 30))
  k <- length(f$lambda)
  expect_gte(k, 5)
  expect_true(all(f$certified[-k]))
  expect_false(anyNA(f$kkt))
})

test_that("sparse designs with no selected predictor are solved", {
  # The intercept-only system has no columns; the sparse solve read past an
  # empty vector here.
  set.seed(20270102)
  X <- Matrix::rsparsematrix(300, 40, .1)
  for (family in c("binomial", "poisson")) for (penalty in c("lasso", "mcp")) {
    y <- if (family == "binomial") rbinom(300, 1, .3) else rpois(300, 2)
    off <- rnorm(300, 0, .5)
    f <- sparsenal(X, y, family = family, penalty = penalty, lambda = c(5, 4, 3), offset = off)
    expect_true(all(f$certified))
    expect_true(all(f$beta == 0))
    m <- glm(y ~ 1, family = family, offset = off)
    expect_equal(as.numeric(f$a0), rep(unname(coef(m)), 3), tolerance = 1e-6)
  }
})

test_that("wide sparse paths with many selected predictors are solved", {
  # The diagonal preconditioner with the row-wise copy of the active columns,
  # with rows and columns that have no entries.
  skip_if_not_installed("withr")
  set.seed(20270103)
  X <- Matrix::rsparsematrix(150, 1200, .03)
  X[c(3, 90), ] <- 0; X[, c(5, 700)] <- 0
  eta <- as.numeric(X[, 1:4] %*% c(2, -2, 2, -2))
  w <- rexp(150) + .1; w[7] <- 0
  for (family in c("binomial", "poisson")) {
    y <- if (family == "binomial") rbinom(150, 1, plogis(eta)) else rpois(150, exp(.5 * eta))
    fit <- function() sparsenal(X, y, family = family, weights = w, nlambda = 30, lambda.min.ratio = .02)
    f <- fit()
    expect_true(all(f$certified))
    expect_true(all(f$diagnostics$solver_route == "active-set-newton"))
    expect_gt(max(f$df), 60)
    expect_equal(f$diagnostics$objective, an_old(fit())$diagnostics$objective, tolerance = 1e-7)
  }
})

test_that("saturated Poisson MCP paths stay on the active-set solver", {
  set.seed(20270104)
  n <- 250; p <- 250
  X <- matrix(rnorm(n * p), n)
  for (j in 2:p) X[, j] <- .5 * X[, j - 1] + sqrt(.75) * X[, j]
  y <- rpois(n, exp(pmin(as.numeric(X[, seq(5, p, length.out = 10)] %*% rep(c(.4, -.4), 5)), 3)))
  f <- suppressWarnings(sparsenal(X, y, family = "poisson", penalty = "mcp", gamma = 6, gamma_scale = "none",
                                  nlambda = 30))
  expect_true(all(f$diagnostics$solver_route == "active-set-newton"))
  expect_gt(max(f$df), 50)
  expect_true(all(f$kkt <= f$tol))
})

test_that("the path stop counts predictors as before", {
  # Reference: the rules written out point by point.
  stop_at <- function(B, dfmax, pmax) {
    seen <- rep(FALSE, nrow(B))
    for (j in seq_len(ncol(B))) {
      seen <- seen | B[, j] != 0
      if (j < 2) next
      if (dfmax >= 0 && sum(B[, j] != 0) > dfmax) return(j)
      if (pmax >= 0 && sum(seen) > pmax) return(j)
    }
    NULL
  }
  set.seed(20270105)
  for (k in 1:200) {
    p <- sample(1:12, 1); L <- sample(1:12, 1)
    B <- matrix(rnorm(p * L) * (runif(p * L) < .4), p)
    a <- c(sample(c(-1, 0, 3), 1), sample(c(-1, 0, 4, 8), 1))
    expect_equal(sparsenal:::.path_stop_nfit(B, numeric(L), a[1], a[2], 0, 2, 0, mnlam = 2L), stop_at(B, a[1], a[2]))
  }
})
