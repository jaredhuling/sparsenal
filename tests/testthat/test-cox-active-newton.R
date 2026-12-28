# Lasso paths for the Cox model by the active-set Newton solver
# (inst/include/cox_active_newton.h), against the linear-predictor driver
# (SPARSENAL_NO_COX_ACTIVE_NEWTON=1) and against the optimality conditions
# computed here from the definition of the partial likelihood.

cox_an_sim <- function(n, p, rho = 0.3, size = 0.5) {
  x <- sqrt(1 - rho) * matrix(rnorm(n * p), n) + sqrt(rho) * rnorm(n)
  b <- numeric(p); b[round(seq(1, p, length.out = 6))] <- size * c(1, -1)
  t0 <- rexp(n, exp(drop(x %*% b))); cens <- rexp(n, 0.3)
  list(x = x, y = cbind(time = pmin(t0, cens), status = as.numeric(t0 <= cens)))
}
cox_an_driver <- function(...) withr::with_envvar(c(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1"), sparsenal(...))

# Gradient of the negative log partial likelihood (Breslow or Efron ties) in eta.
cox_an_gradient <- function(eta, y, w, strata, efron) {
  g <- numeric(length(eta))
  for (s in unique(strata)) for (u in unique(y[strata == s & y[, 2] == 1 & w > 0, 1])) {
    risk <- which(strata == s & y[, 1] >= u); dead <- which(strata == s & y[, 1] == u & y[, 2] == 1 & w > 0)
    a <- w * exp(eta - max(eta[risk])); W <- sum(w[dead])
    g[dead] <- g[dead] - w[dead]
    m <- if (efron) length(dead) else 1L
    for (r in seq_len(m) - 1) {
      f <- r / m; ar <- a[risk] * ifelse(risk %in% dead, 1 - f, 1)
      g[risk] <- g[risk] + W / m * ar / sum(ar)
    }
  }
  g
}

test_that("the Cox lasso meets the optimality conditions computed from the definition", {
  set.seed(20261228L)
  d <- cox_an_sim(120, 40); n <- 120
  d$y[, 1] <- ceiling(4 * d$y[, 1]) / 4
  w <- rexp(n); w[1:8] <- 0; w <- w * n / sum(w); strata <- rep(1:3, length.out = n); off <- rnorm(n)
  for (ties in c("breslow", "efron")) {
    f <- sparsenal(d$x, d$y, family = "cox", ties = ties, weights = w, strata = strata, offset = off,
                   standardize = FALSE, nlambda = 20)
    expect_true(all(f$certified))
    expect_gt(sum(f$diagnostics$newton_steps), 0)
    for (l in seq_along(f$lambda)) {
      b <- f$beta[, l]
      g <- drop(crossprod(d$x, cox_an_gradient(off + drop(d$x %*% b), d$y, w, strata, ties == "efron"))) / n
      expect_lt(max(abs(g)) / f$lambda[l], 1 + 1e-5)
      expect_lt(max(0, abs(g + f$lambda[l] * sign(b))[b != 0]) / f$lambda[l], 1e-5)
    }
  }
})

test_that("the Cox lasso agrees with the linear-predictor driver", {
  set.seed(20261229L)
  same <- function(x, y, ...) {
    a <- sparsenal(x, y, family = "cox", ...); b <- cox_an_driver(x, y, family = "cox", ...)
    expect_equal(a$lambda, b$lambda)
    expect_true(all(a$certified)); expect_true(all(b$certified))
    expect_lt(max(abs(a$objective - b$objective) / b$objective), 1e-9)
  }
  d <- cox_an_sim(200, 30); same(d$x, d$y)
  same(d$x, d$y, penalty.factor = c(0, 0, rep(1, 20), rep(2.5, 8)))
  d <- cox_an_sim(80, 300); same(d$x, d$y, nlambda = 40)
  d <- cox_an_sim(100, 150, rho = 0.95); same(d$x, d$y, nlambda = 40)
})

test_that("the Cox lasso accepts duplicated and linearly dependent columns", {
  set.seed(20261230L)
  d <- cox_an_sim(150, 40)
  x <- cbind(d$x, d$x[, 1:20], d$x[, 1] + d$x[, 2], d$x[, 3] + 1e-7 * rnorm(150))
  a <- sparsenal(x, d$y, family = "cox"); b <- sparsenal(d$x, d$y, family = "cox", lambda = a$lambda)
  expect_true(all(a$certified))
  # a duplicated column does not change the minimum
  expect_true(all(a$objective <= b$objective * (1 + 1e-6)))
  expect_lt(max(abs(a$beta)), 10)
})

test_that("cross-validation of the Cox lasso does not depend on the solver", {
  set.seed(20261231L)
  d <- cox_an_sim(150, 60); fold <- sample(rep(1:5, 30))
  a <- cv.sparsenal(d$x, d$y, family = "cox", foldid = fold)
  b <- withr::with_envvar(c(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1"),
                          cv.sparsenal(d$x, d$y, family = "cox", foldid = fold))
  expect_equal(a$cvm, b$cvm, tolerance = 1e-6)
  expect_equal(a$lambda.min, b$lambda.min)
})
