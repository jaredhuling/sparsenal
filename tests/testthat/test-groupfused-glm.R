test_that("grouped GLM certificates check the original score and joint norms", {
  set.seed(472)
  X <- matrix(rnorm(72*128), 72)
  D <- Matrix::bdiag(fusion_matrix_1d(64), fusion_matrix_1d(64))
  id <- rep(1:63, 2)
  w <- runif(63, .5, 1.5)
  wt <- runif(72, .5, 1.5)
  off <- rnorm(72, sd = .2)
  for (fam in c("binomial", "poisson")) {
    y <- if (fam == "binomial") rbinom(72, 1, .4) else rpois(72, 1.3)
    fit <- function(...) sparsenal:::.groupfused_glm(X, y, D, id, fam, w = w,
      weights = wt, offset = off, ...)
    f <- fit(nlambda = 4L, ratio = .15)
    expect_true(all(f$certified))
    expect_lt(max(abs(D %*% f$beta[, 1])), 1e-7)
    expect_gt(max(abs(D %*% f$beta[, 4])), 1e-5)
    for (j in 1:4) {
      eta <- as.numeric(X %*% f$beta[, j]) + f$a0[j] + off
      err <- wt * ((if (fam == "binomial") plogis(eta) else exp(eta)) - y)
      z <- f$dual[, j]
      u <- as.numeric(D %*% f$beta[, j])
      norm <- function(v) sqrt(v[1:63]^2 + v[64:126]^2)
      expect_lt(abs(sum(err)), 1e-6)
      expect_lt(max(abs(crossprod(X, err) + Matrix::crossprod(D, z))), 1e-5)
      expect_lt(max(norm(z) - w * f$lambda[j]), 1e-6)
      expect_lt(abs(sum(z*u) - f$lambda[j] * sum(w * norm(u))), 1e-5)
    }
    expect_false(fit(lambda = f$lambda[4], max_irls = 1L)$certified)
  }
})

test_that("weighted grouped canonical GLMs agree with a conic solver", {
  skip_if_not_installed("CVXR")
  skip_on_cran()
  set.seed(464)
  n <- 90L
  p <- 12L
  X <- matrix(rnorm(n*p), n)
  d <- graph_diff_matrix(cbind(1:6, c(2:6, 1)), 6)
  D <- Matrix::bdiag(d, d)
  id <- rep(1:6, 2)
  w <- runif(6, .7, 1.5)
  off <- rnorm(n, sd = .2)
  wt <- runif(n, .5, 2)
  for (fam in c("binomial", "poisson")) {
    y <- if (fam == "binomial") rbinom(n, 1, .45) else rpois(n, 1.2)
    f <- sparsenal:::.groupfused_glm(X, y, D, id, fam, lambda = c(7, 2),
      weights = wt, offset = off, w = w)
    expect_true(all(f$certified))
    b <- CVXR::Variable(p)
    a <- CVXR::Variable(1)
    eta <- X %*% b + a + off
    loss <- if (fam == "binomial") sum(wt * (CVXR::logistic(eta) - y * eta)) else
      sum(wt * (exp(eta) - y * eta))
    pen <- 0
    for (g in 1:6)
      pen <- pen + w[g] * CVXR::p_norm(as.matrix(D[id == g, ]) %*% b, 2)
    for (j in 1:2) {
      obj <- CVXR::Minimize(loss + f$lambda[j] * pen)
      ref <- CVXR::psolve(CVXR::Problem(obj), solver = "CLARABEL",
        tol_gap_abs = 1e-9, tol_gap_rel = 1e-9, tol_feas = 1e-9)
      expect_lt(abs(f$objective[j] - ref) / (1 + abs(ref)), 1e-7)
    }
  }
})

test_that("grouped GLMs reuse partitions and flows without changing the objective", {
  skip_if_not_installed("withr")
  set.seed(7512)
  X <- matrix(rnorm(72 * 128), 72)
  d <- graph_diff_matrix(cbind(1:64, c(2:64, 1)), 64)
  D <- Matrix::bdiag(d, d)
  w <- runif(72, .4, 2)
  off <- rnorm(72, sd = .1)
  id <- rep(1:64, 2)
  for (family in list(binomial(), poisson())) {
    y <- if (family$family == "binomial") rbinom(72, 1, .4) else rpois(72, 1.5)
    fit <- function() sparsenal(X, y, D = D, d.groups = id, family = family,
      penalty = "groupfused", weights = w, offset = off, nlambda = 6,
      lambda.min.ratio = .05, control = list(fdev = 0, devmax = 2))
    f <- withr::with_envvar(c(SSNAL_NO_GF_REUSE = NA_character_, SSNAL_NO_GF_GLM_NEWTON = "1"), fit())
    ref <- withr::with_envvar(c(SSNAL_NO_GF_REUSE = "1", SSNAL_NO_GF_GLM_NEWTON = "1"), fit())
    expect_true(all(f$certified & ref$certified))
    expect_equal(f$lambda, ref$lambda)
    expect_equal(f$objective, ref$objective, tolerance = 1e-6)
    expect_gt(sum(f$diagnostics$groupfused_reused), 0)
    expect_equal(sum(ref$diagnostics$groupfused_reused), 0)
    mu <- predict(f, newx = X, type = "response", newoffset = off)
    eta <- sweep(as.matrix(X %*% f$beta), 2, f$a0, "+") + off
    expect_equal(as.numeric(mu), family$linkinv(as.numeric(eta)), tolerance = 1e-8)
    u <- as.matrix(D %*% f$beta)
    loss <- vapply(seq_len(ncol(mu)), function(j)
      sum(family$dev.resids(y, mu[, j], w))/2, 0)
    pen <- f$lambda * sqrt(2) * colSums(sqrt(rowsum(u^2, id)))
    expect_equal(as.numeric(f$objective), as.numeric(loss + pen), tolerance = 1e-8)
    cv <- cv.sparsenal(X, y, family = family, penalty = "groupfused",
      D = D, d.groups = id, weights = w, offset = off,
      lambda = f$lambda, foldid = rep(1:3, 24), parallel = FALSE)
    expect_true(all(is.finite(cv$cvm)))
    expect_true(cv$lambda.min %in% f$lambda)
  }
})

test_that("singleton GLM contrasts agree with generalized lasso and respect limits", {
  set.seed(192)
  x <- matrix(rnorm(100*12), 100)
  d <- fusion_matrix_1d(12)
  id <- seq_len(11)
  y <- rbinom(100, 1, .45)
  gf <- function(y, ...) sparsenal(x, y, D = d, d.groups = id, family = "binomial",
    penalty = "groupfused", group.weights = rep(1, 11), ...)
  f <- gf(y, lambda = c(12, 5, 1))
  g <- sparsenal(x, y, family = "binomial", penalty = "genlasso", gamma = 0,
    D = d, lambda = f$lambda)
  expect_true(all(f$certified & g$certified))
  expect_equal(f$objective, g$objective, tolerance = 1e-6)
  expect_equal(f$a0, g$a0, tolerance = 1e-5)
  expect_warning(short <- gf(y, lambda = 1, control = list(max_irls = 1L)), "did not reach")
  expect_false(short$certified)
  expect_equal(short$diagnostics$glm_outer, 1)
  f0 <- gf(y, weights = c(0, rep(1, 99)), lambda = f$lambda)
  g0 <- sparsenal(x[-1, ], y[-1], D = d, penalty = "genlasso", gamma = 0,
                  family = "binomial", lambda = f$lambda)
  expect_true(all(f0$certified & g0$certified))
  expect_equal(f0$objective, g0$objective, tolerance = 1e-6)
  expect_error(gf(y, weights = c(-1, rep(1, 99))), "nonnegative")
  expect_error(suppressWarnings(gf(as.numeric(rowSums(x) > 0))), "separate|no stable fit")
  expect_error(sparsenal(x, y, D = d, d.groups = id, penalty = "groupfused",
    family = binomial("probit")), "binomial logit")
  f1 <- sparsenal(x, y, D = d, d.groups = id, penalty = "groupfused", lambda = f$lambda,
                  family = "binomial", group.weights = c(0, rep(1, 10)))
  g1 <- sparsenal(x, y, D = d[-1, ], penalty = "genlasso", gamma = 0,
                  family = "binomial", lambda = f$lambda)
  expect_true(all(f1$certified & g1$certified))
  expect_equal(f1$objective, g1$objective, tolerance = 1e-6)
  expect_error(sparsenal(x, y, D = d, d.groups = id, penalty = "groupfused",
    family = "binomial", group.weights = numeric(11)), "at least one positive group")
})
