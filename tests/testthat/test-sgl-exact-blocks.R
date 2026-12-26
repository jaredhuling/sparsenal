# GLM (sparse) group lasso: blocks revisited in a working regression are
# minimized exactly (sgl_exact_block.h). SSNAL_SGL_EXACT=0 keeps the majorized
# steps, which have the same solutions.

sgl_score_violation <- function(fit, x, y, w, off, g, alpha) {
  linkinv <- fit$fit_spec$family$linkinv
  cen <- fit$fit_spec$center
  scl <- fit$fit_spec$scale
  b <- as.matrix(fit$beta) * scl
  wt <- sqrt(tabulate(g))
  worst <- 0
  for (j in seq_along(fit$lambda)) {
    r <- w * (linkinv(fit$a0[j] + as.numeric(x %*% fit$beta[, j]) + off) - y) / length(y)
    s <- -(as.numeric(Matrix::crossprod(x, r)) - cen * sum(r)) / scl
    u <- s + b[, j]
    v <- sign(u) * pmax(abs(u) - alpha * fit$lambda[j], 0)
    nv <- sqrt(as.numeric(rowsum(v^2, g)))
    v <- v * pmax(0, 1 - (1 - alpha) * fit$lambda[j] * wt / pmax(nv, 1e-300))[g]
    worst <- max(worst, abs(sum(r)), abs(b[, j] - v))
  }
  worst
}

test_that("exact blocks reach the majorized solutions of the original likelihood", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")
  set.seed(20261222)
  n <- 150
  p <- 60
  g <- rep(seq_len(12), each = 5)
  z <- matrix(rnorm(n * p), n)
  for (j in 2:p) z[, j] <- .6 * z[, j - 1] + .8 * z[, j]
  s <- z * (abs(z) > .9)
  w <- runif(n, .5, 1.5)
  w <- w / mean(w)
  off <- runif(n, -.2, .2)
  for (x in list(z, Matrix::Matrix(s, sparse = TRUE))) for (fam in list(binomial(), poisson())) {
    eta <- as.numeric(x[, 1:5] %*% c(.8, -.6, .5, 0, .4)) + off
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(.6 * eta))
    for (alpha in c(0, .5)) {
      fit <- function(flag) withr::with_envvar(c(SSNAL_SGL_EXACT = flag),
        sparsenal(x, y, family = fam, penalty = "sgl", groups = g, alpha = alpha,
                  weights = w, offset = off, nlambda = 15, lambda.min.ratio = .05))
      old <- fit("0")
      new <- fit(NA)
      expect_true(all(old$certified) && all(new$certified))
      expect_equal(new$objective, old$objective, tolerance = 1e-8)
      expect_lt(sgl_score_violation(new, x, y, w, off, g, alpha), 2e-6)
      expect_lt(sum(new$diagnostics$cd_sweeps), sum(old$diagnostics$cd_sweeps))
    }
  }
})

test_that("large Poisson groups certify where the energy bound stalled", {
  set.seed(9208)
  n <- 400
  p <- 300
  x <- matrix(rnorm(n * p), n)
  for (j in 2:p) x[, j] <- .6 * x[, j - 1] + .8 * x[, j]
  g <- rep(1:10, each = 30)
  b <- numeric(p)
  for (q in sample(10, 6)) b[g == q] <- rnorm(30) * .6
  eta <- as.numeric(x %*% b)
  y <- rpois(n, exp(.75 * eta / sd(eta)))
  f <- sparsenal(x, y, family = "poisson", penalty = "group", groups = g,
                 nlambda = 50, lambda.min.ratio = .1)
  expect_length(f$lambda, 50)
  expect_true(all(f$certified))
})

test_that("exact blocks allow dependent, constant and shared columns", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")
  set.seed(71)
  n <- 160
  f1 <- factor(sample(letters[1:4], n, TRUE))
  x <- cbind(model.matrix(~ f1 - 1), matrix(rnorm(n * 8), n))
  x <- cbind(x, x[, 5], 1)                       # duplicate, constant
  g <- c(rep(1, 4), rep(2, 4), rep(3, 6))
  y <- rbinom(n, 1, plogis(x[, 1] - x[, 5] + .5 * x[, 9]))
  for (alpha in c(0, .4)) {
    fit <- function(flag) withr::with_envvar(c(SSNAL_SGL_EXACT = flag),
      sparsenal(x, y, family = "binomial", penalty = "sgl", groups = g, alpha = alpha, nlambda = 12))
    old <- fit("0")
    new <- fit(NA)
    expect_true(all(new$certified[old$certified]))
    ok <- old$certified
    expect_equal(new$objective[ok], old$objective[ok], tolerance = 1e-7)
  }
  # Latent overlap: columns 5 to 8 belong to two groups.
  x <- matrix(rnorm(n * 12), n)
  y <- rpois(n, exp(.4 * x[, 1] - .4 * x[, 6]))
  gl <- list(1:8, 5:12)
  fit <- function(flag) withr::with_envvar(c(SSNAL_SGL_EXACT = flag),
    sparsenal(x, y, family = "poisson", penalty = "group", groups = gl, nlambda = 12))
  old <- fit("0")
  new <- fit(NA)
  expect_true(all(new$certified))
  expect_equal(new$objective, old$objective, tolerance = 1e-7)
})
