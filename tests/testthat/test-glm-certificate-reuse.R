# The GLM lasso certificate shares evaluations between its steps
# (inst/include/glm_lasso_certificate.h, GlmLassoPointEval): one product A x
# serves the loss, the intercept refit, the residual test and the duality gap
# at a point, the support Newton step starts from the gap's evaluation, the
# gap it forms at its accepted point is not formed again, and its columns A_J
# go into a buffer kept along the path. Each shared value is the same
# arithmetic as the evaluation it replaces, so the returned path, the
# residuals and the polished points must be identical to those with
# the reuse off (SSNAL_GLM_CERT_FAST=0). Seeds 41xxxxx: task 41.

t41_design <- function(n, p, family, seed) {
  set.seed(seed)
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * z[, j]
  eta <- drop(x[, 1:10] %*% rep(c(0.5, -0.4, 0.3), length.out = 10))
  y <- switch(family, binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.6 * pmin(eta, 3))))
  list(x = x, y = y)
}

t41_same <- function(on, off) {
  expect_identical(on$lambda, off$lambda)
  expect_identical(as.matrix(on$beta), as.matrix(off$beta))
  expect_identical(on$a0, off$a0)
  expect_identical(on$kkt, off$kkt)
  # With reuse the gradients of a block of points come from one matrix product,
  # so the gaps agree to rounding rather than bit for bit.
  expect_lt(max(abs(on$gap - off$gap)), 1e-8)
  expect_identical(on$polished, off$polished)
}

t41_fit <- function(fast, ...) {
  withr::with_envvar(c(SSNAL_GLM_CERT_FAST = if (fast) "" else "0"),
    suppressWarnings(sparsenal(...)))
}

test_that("shared certificate evaluations leave binomial and Poisson paths unchanged", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  for (fam in c("binomial", "poisson")) {
    d <- t41_design(400, 150, fam, seed = 4100101)
    on <- t41_fit(TRUE, d$x, d$y, family = fam)
    off <- t41_fit(FALSE, d$x, d$y, family = fam)
    expect_gt(sum(on$polished), 0)   # the refinements ran
    t41_same(on, off)
    expect_true(all(on$gap[on$converged] <= on$tol))
  }
})

test_that("shared evaluations match with unpenalized coordinates, offset and weights", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d <- t41_design(300, 80, "binomial", seed = 4100201)
  set.seed(4100202)
  off_v <- 0.3 * rnorm(300); w <- runif(300, 0.5, 2)
  pf <- c(0, 0, rep(1, 78))   # a refit over the intercept and two coordinates
  on <- t41_fit(TRUE, d$x, d$y, family = "binomial", offset = off_v, weights = w,
                penalty.factor = pf)
  off <- t41_fit(FALSE, d$x, d$y, family = "binomial", offset = off_v, weights = w,
                 penalty.factor = pf)
  t41_same(on, off)
  # Every coordinate penalized: the trial intercepts of the refit inside the
  # gap are evaluated from the stored product A x, with nonuniform data.
  on <- t41_fit(TRUE, d$x, d$y, family = "binomial", offset = off_v, weights = w)
  off <- t41_fit(FALSE, d$x, d$y, family = "binomial", offset = off_v, weights = w)
  expect_gt(sum(on$polished), 0)
  t41_same(on, off)
  # A direct certificate call whose points start from a loose engine solve,
  # with every residual reported as passing, so each point is refined.
  n <- nrow(d$x)
  ctr <- colMeans(d$x); scl <- apply(d$x, 2, sd)
  A <- sweep(sweep(d$x, 2, ctr), 2, scl, "/")
  fit <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", nlambda = 20, tol = 1e-3))
  lam <- fit$lambda
  B <- as.matrix(fit$beta) * scl
  a0 <- fit$a0 + drop(crossprod(ctr, as.matrix(fit$beta)))
  dev <- rep(1, length(lam))
  cert <- function(fast) withr::with_envvar(c(SSNAL_GLM_CERT_FAST = if (fast) "" else "0"),
    sparsenal:::glm_lasso_certify_cpp(A, as.numeric(d$y), w, off_v,
      3L, 1, 0, lambda = lam, beta = B, a0 = a0, kkt = rep(0, length(lam)), dev = dev,
      tol = 1e-6, pf = pf))
  r_on <- cert(TRUE); r_off <- cert(FALSE)
  expect_gt(sum(r_on$polished), 0)
  for (f in c("beta", "a0", "kkt", "dev", "gap", "polished")) expect_identical(r_on[[f]], r_off[[f]])
})

test_that("shared evaluations leave the sparse-x path and the CV result unchanged", {
  skip_on_cran()
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(4100301)
  n <- 400; p <- 300
  x <- Matrix::rsparsematrix(n, p, density = 0.05, rand.x = function(k) rep(1, k))
  y <- rbinom(n, 1, plogis(as.numeric(x[, 1:8] %*% rep(c(1, -1), 4))))
  on <- t41_fit(TRUE, x, y, family = "binomial")
  off <- t41_fit(FALSE, x, y, family = "binomial")
  t41_same(on, off)
  d <- t41_design(300, 100, "poisson", seed = 4100302)
  set.seed(4100303)
  foldid <- sample(rep(1:5, length.out = 300))
  cv <- function(fast) withr::with_envvar(c(SSNAL_GLM_CERT_FAST = if (fast) "" else "0"),
    suppressWarnings(cv.sparsenal(d$x, d$y, family = "poisson", foldid = foldid, threads = 2)))
  c_on <- cv(TRUE); c_off <- cv(FALSE)
  for (f in c("lambda", "cvm", "cvsd", "eligible", "lambda.min", "lambda.1se"))
    expect_identical(c_on[[f]], c_off[[f]])
})

test_that("shared evaluations match when the polish and the re-solve run", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  # Each point starts from the loose solution of the next lambda, so the
  # support and signs differ from the solution's and the support Newton step
  # cannot finish: on the binomial logit points the proximal Newton polish
  # runs, and on the probit points also the re-solve.
  d <- t41_design(300, 120, "binomial", seed = 4100401)
  set.seed(4100402)
  off_v <- 0.3 * rnorm(300); w <- runif(300, 0.5, 2)
  ctr <- colMeans(d$x); scl <- apply(d$x, 2, sd)
  A <- sweep(sweep(d$x, 2, ctr), 2, scl, "/")
  fit <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", nlambda = 25, tol = 1e-3))
  L <- length(fit$lambda); shift <- c(2:L, L)
  B <- (as.matrix(fit$beta) * scl)[, shift, drop = FALSE]
  a0 <- (fit$a0 + drop(crossprod(ctr, as.matrix(fit$beta))))[shift]
  cert <- function(fast, code, offv) withr::with_envvar(c(SSNAL_GLM_CERT_FAST = if (fast) "" else "0"),
    sparsenal:::glm_lasso_certify_cpp(A, as.numeric(d$y), w, offv, code, 1, 0,
      lambda = fit$lambda, beta = B, a0 = a0, kkt = rep(0, L), dev = rep(1, L), tol = 1e-6))
  for (cs in list(list(code = 3L, off = off_v), list(code = 4L, off = rep(0, 300)))) {
    r_on <- cert(TRUE, cs$code, cs$off); r_off <- cert(FALSE, cs$code, cs$off)
    expect_gt(sum(r_on$polished), 0)
    for (f in c("beta", "a0", "kkt", "dev", "gap", "polished")) expect_identical(r_on[[f]], r_off[[f]])
  }
})
