# The ridge part of the lasso (elastic net) and of the MCP. The checks compute
# the objective, the optimality conditions and the duality gap from their
# definitions, independently of the package, and compare with glmnet.

seed_ridge <- function(k) 52000L + 31L * as.integer(k)

ridge_data <- function(k, family, n = 90, p = 25, sparse = FALSE, full = FALSE) {
  set.seed(seed_ridge(k))
  x <- matrix(rnorm(n * p), n, p)
  if (sparse) x[runif(n * p) < 0.7] <- 0
  x[, 2] <- x[, 1] + 0.3 * x[, 2]
  eta <- 0.6 * drop(x[, 1:4] %*% c(1, 0.5, -1, 0.7))
  y <- switch(family, gaussian = 12 * eta + 9 * rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta)),
              gamma = rgamma(n, 2, 2 / exp(eta)))
  list(x = if (sparse) Matrix::Matrix(x, sparse = TRUE) else x, y = y, w = if (full) sample(1:3, n, TRUE) else rep(1, n),
       o = if (full) 0.3 * rnorm(n) else rep(0, n), pf = if (full) c(0, runif(p - 1, 0.5, 2)) else rep(1, p))
}
ridge_family <- function(family) if (family == "gamma") Gamma("log") else family

# Objective, stationarity residual and duality gap at the returned coefficients.
ridge_check <- function(d, family, fit, j, ridge, gamma = 1e100, standardize = TRUE) {
  x <- as.matrix(d$x); y <- d$y; n <- nrow(x); w <- d$w * n / sum(d$w); lambda <- fit$lambda[j]
  m <- colSums(w * x) / n; s <- if (standardize) sqrt(colSums(w * sweep(x, 2, m)^2) / n) else rep(1, ncol(x))
  X <- sweep(sweep(x, 2, m), 2, s, "/"); b <- fit$beta[, j]; eta <- drop(x %*% b) + fit$a0[j] + d$o; b <- b * s
  cf <- d$pf * sum(is.finite(d$pf)) / sum(d$pf[is.finite(d$pf)])
  r <- y - d$o; u <- if (family == "gaussian") sqrt(sum(w * (r - sum(w * r) / n)^2) / n) else 1
  mu <- switch(family, gaussian = eta, binomial = plogis(eta), exp(eta))
  v <- w * switch(family, gamma = 1 - y / mu, mu - y) / n
  dev <- switch(family, gaussian = (y - mu)^2, binomial = 2 * (log1p(exp(eta)) - y * eta),
                poisson = 2 * (ifelse(y > 0, y * log(y / mu), 0) - y + mu), gamma = 2 * ((y - mu) / mu - log(y / mu)))
  l1 <- lambda * (1 - ridge) * cf; l2 <- lambda * ridge * cf / u; t <- abs(b); g <- drop(crossprod(X, v))
  slope <- pmax(0, l1 - t / gamma)
  first <- ifelse(t <= gamma * l1, l1 * t - t^2 / (2 * gamma), gamma * l1^2 / 2)
  objective <- sum(w * dev) / (2 * n) + sum(first + l2 * t^2 / 2)
  kkt <- max(abs(sum(v)), ifelse(b != 0, abs(g + l2 * b + slope * sign(b)), pmax(0, abs(g) - l1)))
  on <- cf > 0
  gap <- sum((slope * t + l2 * t^2 / 2 + b * g + pmax(0, abs(g) - slope)^2 / (2 * l2))[on])
  list(objective = objective, kkt = kkt, gap = gap / objective)
}

test_that("the lasso with ridge satisfies the optimality conditions and agrees with glmnet", {
  skip_if_not_installed("glmnet")
  k <- 0
  for (family in c("gaussian", "binomial", "poisson", "gamma")) for (full in c(FALSE, TRUE)) for (ridge in c(0.05, 0.6)) {
    k <- k + 1; d <- ridge_data(k, family, full = full, sparse = k %% 2 == 0)
    fit <- sparsenal(d$x, d$y, family = ridge_family(family), ridge = ridge, weights = d$w, offset = d$o,
                     penalty.factor = d$pf, nlambda = 15, lambda.min.ratio = 0.02, tol = 1e-8)
    expect_true(all(fit$certified))
    ck <- lapply(seq_along(fit$lambda), function(j) ridge_check(d, family, fit, j, ridge))
    expect_equal(fit$objective, vapply(ck, `[[`, 0, "objective"), tolerance = 1e-10)
    expect_lt(max(vapply(ck, `[[`, 0, "kkt") / fit$lambda), 1e-6)
    # For family objects glmnet can warn that it did not converge.
    gl <- suppressWarnings(glmnet::glmnet(d$x, d$y, family = ridge_family(family), alpha = 1 - ridge, weights = d$w, offset = d$o,
                                          penalty.factor = d$pf, lambda = fit$lambda, thresh = 1e-14, maxit = 1e6))
    m <- seq_len(ncol(gl$beta))
    if (family != "gamma") {
      expect_equal(unname(as.matrix(gl$beta)), unname(fit$beta[, m]), tolerance = 1e-5)
      expect_equal(unname(gl$a0), unname(fit$a0[m]), tolerance = 1e-5)
    }
    # glmnet stops earlier for family objects, so its objective is only an upper bound there.
    other <- vapply(m, function(j) ridge_check(d, family, list(lambda = fit$lambda, beta = as.matrix(gl$beta), a0 = gl$a0), j, ridge)$objective, 0)
    expect_true(all(fit$objective[m] <= other * (1 + 1e-12)))
    expect_equal(fit$objective[m], other, tolerance = if (family == "gamma") 1e-3 else 1e-8)
  }
})

test_that("the first lambda is the smallest one at which all penalized coefficients are zero", {
  for (family in c("gaussian", "poisson")) {
    d <- ridge_data(20, family)
    for (penalty in c("lasso", "mcp")) {
      top <- sparsenal(d$x, d$y, family = family, penalty = penalty, nlambda = 5)$lambda[1]
      fit <- sparsenal(d$x, d$y, family = family, penalty = penalty, ridge = 0.4, nlambda = 5)
      expect_equal(fit$lambda[1], top / 0.6, tolerance = 1e-12)
      expect_equal(fit$df[1], 0)
      expect_gt(sparsenal(d$x, d$y, family = family, penalty = penalty, ridge = 0.4, lambda = 0.99 * fit$lambda[1])$df, 0)
    }
  }
})

test_that("the fit does not depend on the units of the response and ridge = 0 is the lasso", {
  d <- ridge_data(21, "gaussian", full = TRUE)
  for (penalty in c("lasso", "mcp")) {
    f <- function(k, ...) sparsenal(d$x, k * d$y, penalty = penalty, weights = d$w, offset = k * d$o, nlambda = 12, tol = 1e-9, ...)
    a <- f(1, ridge = 0.3); b <- f(1000, ridge = 0.3)
    expect_equal(b$lambda, 1000 * a$lambda, tolerance = 1e-10)
    expect_equal(b$beta, 1000 * a$beta, tolerance = 1e-6)
    zero <- f(1, ridge = 0); without <- f(1)
    expect_identical(zero$beta, without$beta)
    expect_identical(zero$objective, without$objective)
    near <- f(1, ridge = 1e-9, lambda = without$lambda)
    expect_equal(near$objective, without$objective, tolerance = 1e-6)
  }
})

test_that("the duality gap bounds the excess of the objective", {
  for (family in c("gaussian", "binomial")) {
    d <- ridge_data(22, family, p = 120)
    lam <- sparsenal(d$x, d$y, family = family, ridge = 0.2, nlambda = 10, lambda.min.ratio = 0.05)$lambda
    exact <- sparsenal(d$x, d$y, family = family, ridge = 0.2, lambda = lam, tol = 1e-11)
    rough <- sparsenal(d$x, d$y, family = family, ridge = 0.2, lambda = lam, tol = 1e-2)
    expect_true(all(rough$gap <= 1e-2))
    expect_true(all((rough$objective - exact$objective) / rough$objective <= rough$gap + 1e-12))
    # The bound at theta = 1 computed from its definition is at least the one reported.
    hand <- vapply(seq_along(lam), function(j) ridge_check(d, family, rough, j, 0.2)$gap, 0)
    expect_true(all(rough$gap <= hand * (1 + 1e-6) + 1e-12))
  }
})

test_that("the MCP with ridge is stationary and its reported objective is the documented one", {
  k <- 30
  for (family in c("gaussian", "binomial", "poisson", "gamma")) for (full in c(FALSE, TRUE)) {
    k <- k + 1; d <- ridge_data(k, family, full = full, sparse = k %% 3 == 0)
    fit <- sparsenal(d$x, d$y, family = ridge_family(family), penalty = "mcp", ridge = 0.3, weights = d$w, offset = d$o,
                     penalty.factor = d$pf, nlambda = 12, lambda.min.ratio = 0.05, tol = 1e-8)
    expect_true(all(fit$certified))
    expect_null(fit$gap)
    ck <- lapply(seq_along(fit$lambda), function(j) ridge_check(d, family, fit, j, 0.3, fit$gamma_effective %||% fit$gamma))
    expect_equal(fit$objective, vapply(ck, `[[`, 0, "objective"), tolerance = 1e-10)
    expect_lt(max(vapply(ck, `[[`, 0, "kkt") / fit$lambda), 1e-6)
  }
})

test_that("with a large ridge part the MCP problem is convex and all starts give one solution", {
  d <- ridge_data(40, "gaussian", p = 150)
  lam <- sparsenal(d$x, d$y, penalty = "mcp", ridge = 0.8, nlambda = 8, lambda.min.ratio = 0.3)$lambda
  # Curvature of the ridge part at the smallest lambda against the concavity 1 / gamma
  u <- sqrt(mean((d$y - mean(d$y))^2))
  expect_gt(min(lam) * 0.8 / u, 1 / 5)
  a <- sparsenal(d$x, d$y, penalty = "mcp", gamma = 5, ridge = 0.8, lambda = lam, tol = 1e-9)
  set.seed(seed_ridge(41))
  b <- sparsenal(d$x, d$y, penalty = "mcp", gamma = 5, ridge = 0.8, lambda = min(lam), tol = 1e-9,
                 control = sparsenal.control(warm_beta = matrix(rnorm(150, sd = 5), 150, 1)))
  expect_equal(unname(a$beta[, 8]), unname(b$beta[, 1]), tolerance = 1e-6)
})

test_that("standardize = FALSE, excluded predictors, dfmax and pmax are respected", {
  d <- ridge_data(42, "gaussian")
  fit <- sparsenal(d$x, d$y, ridge = 0.3, standardize = FALSE, nlambda = 10, tol = 1e-9)
  ck <- vapply(seq_along(fit$lambda), function(j) ridge_check(d, "gaussian", fit, j, 0.3, standardize = FALSE)$kkt, 0)
  expect_lt(max(ck / fit$lambda), 1e-6)
  for (family in c("gaussian", "binomial")) {
    d <- ridge_data(43, family); pf <- rep(1, 25); pf[1:2] <- Inf
    out <- sparsenal(d$x, d$y, family = family, ridge = 0.3, penalty.factor = pf, nlambda = 10)
    without <- sparsenal(d$x[, -(1:2)], d$y, family = family, ridge = 0.3, lambda = out$lambda)
    expect_true(all(out$beta[1:2, ] == 0))
    expect_equal(out$beta[-(1:2), ], without$beta, tolerance = 1e-5)
    for (penalty in c("lasso", "mcp")) {
      full <- sparsenal(d$x, d$y, family = family, penalty = penalty, ridge = 0.3)
      short <- sparsenal(d$x, d$y, family = family, penalty = penalty, ridge = 0.3, dfmax = 5)
      expect_equal(length(short$lambda), which(full$df > 5)[1])
      expect_equal(short$beta, full$beta[, seq_along(short$lambda)], tolerance = 1e-5)
    }
  }
})

test_that("cross-validation refits the folds with the ridge part", {
  for (family in c("gaussian", "binomial")) for (penalty in c("lasso", "mcp")) {
    d <- ridge_data(50, family, n = 120); fold <- rep(1:4, length.out = 120)
    cv <- cv.sparsenal(d$x, d$y, family = family, penalty = penalty, ridge = 0.3, foldid = fold, nlambda = 12,
                       lambda.min.ratio = 0.05, control = sparsenal.control(fold.stop = FALSE))
    loss <- sapply(1:4, function(k) {
      out <- fold == k
      f <- sparsenal(d$x[!out, ], d$y[!out], family = family, penalty = penalty, ridge = 0.3, lambda = cv$lambda)
      eta <- predict(f, d$x[out, ])
      if (family == "gaussian") colMeans((d$y[out] - eta)^2) else colMeans(2 * (log1p(exp(eta)) - d$y[out] * eta))
    })
    # Where the full fit is zero, cvm of a nonconvex penalty is the error of the zero model.
    keep <- if (penalty == "mcp") cv$sparsenal.fit$df > 0 else TRUE
    expect_equal(cv$cvm[keep], unname(rowMeans(loss))[keep], tolerance = 1e-4)
    expect_equal(cv$sparsenal.fit$fit_spec$ridge, 0.3)
  }
})

test_that("models without a ridge part report which ones have it", {
  d <- ridge_data(60, "gaussian"); x <- d$x; y <- d$y; g <- rep(1:5, 5); one <- "ridge.*available for penalty = 'lasso' and 'mcp'"
  expect_error(sparsenal(x, y, ridge = 1), "ridge regression")
  expect_error(sparsenal(x, y, ridge = -0.1), "in \\[0, 1\\)")
  expect_error(sparsenal(x, y, ridge = NA), "in \\[0, 1\\)")
  expect_error(sparsenal(x, y, ridge = 0.5, groups = g), one)
  expect_error(sparsenal(x, y, ridge = 0.5, penalty = "twin"), one)
  expect_error(sparsenal(x, y, ridge = 0.5, penalty = "genlasso", D = fusion_matrix_1d(25)), one)
  expect_error(sparsenal(x, y, ridge = 0.5, terms = list(lasso(1:25))), "cannot be combined with `terms`")
  expect_error(sparsenal(x, y + 100, ridge = 0.5, family = Gamma("inverse")), "ridge is available")
  expect_error(sparsenal(x, cbind(rexp(90), 1), ridge = 0.5, family = "cox", ties = "breslow"), "ridge")
  expect_error(sparsenal(x, cbind(y, y), ridge = 0.5, family = "mgaussian"), "ridge")
  expect_error(sparsenal(x, rpois(90, 3), ridge = 0.5, family = "negbin"), "ridge")
  expect_error(cv.sparsenal(x, y, ridge = 0.5, method = "alo"), "not available with ridge")
  expect_error(sparsenal(x, y, alpha = 0.5), "ridge")
  expect_no_error(sparsenal(x, y, ridge = 0, groups = g, nlambda = 3))
})

test_that("inference after an elastic net uses sample splitting", {
  d <- ridge_data(61, "gaussian", n = 200, p = 10)
  fit <- sparsenal(d$x, d$y, ridge = 0.3, lambda = c(2, 1))
  expect_error(infer(fit, d$x, d$y, method = "polyhedral", s = 1), "ridge")
  expect_error(lasso_infer(d$x, d$y, lambda = 1, ridge = 0.3), "ridge")
  set.seed(seed_ridge(62))
  s <- infer(fit, d$x, d$y, method = "split", s = 1, sigma = 9)
  expect_true(all(s$selected %in% 1:10))
})

test_that("sparsenal_capabilities() reports where ridge is available", {
  cap <- sparsenal_capabilities(penalty = c("lasso", "mcp", "twin.b", "sgl"), engine = "cpp", design = "dense")
  expect_type(cap$ridge, "logical")
  expect_false(anyNA(cap$ridge))
  expect_false(any(cap$ridge & !cap$fit))
  expect_setequal(paste(cap$family, cap$link, cap$penalty)[cap$ridge],
    paste(rep(c("gaussian identity", "binomial logit", "poisson log", "Gamma log"), 2),
          rep(c("lasso", "mcp"), each = 4)))
  # each listed combination accepts ridge
  set.seed(6151)
  x <- matrix(rnorm(80 * 5), 80); eta <- 0.5 * x[, 1]
  y <- list(gaussian = eta + rnorm(80), binomial = rbinom(80, 1, plogis(eta)), poisson = rpois(80, exp(eta)),
            Gamma = rgamma(80, 4, 4 / exp(eta)))
  fam <- list(gaussian = gaussian(), binomial = binomial(), poisson = poisson(), Gamma = Gamma("log"))
  for (f in names(y)) for (pen in c("lasso", "mcp"))
    expect_true(all(sparsenal(x, y[[f]], family = fam[[f]], penalty = pen, ridge = 0.3, nlambda = 5)$certified))
  expect_error(sparsenal(x, y$gaussian, penalty = "twin.b", ridge = 0.3), "available for penalty = .lasso. and .mcp.")
})
