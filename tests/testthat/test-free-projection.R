test_that("a repeated active column admits a feasible score at the optimum", {
  x <- rep(c(-1, 1), 6)
  c0 <- rep(c(-1, -1, 1, 1), 3)
  w <- rep(c(1, 2, 3), each = 4) / 24
  H <- cbind(x, x, c0, 1)
  lambda <- 0.2
  y <- (1 + lambda) * x + c0
  evaluate <- function(b) {
    v <- matrix(c(b / 2, b / 2, 1), ncol = 1)
    eta <- H[, 1:3] %*% v
    U <- w * (eta - y)
    .free_project_scores(H, U, w, 1:2, rep(1, 3), 0:2, 1:3,
      matrix(c(lambda, lambda, 0)), v, crossprod(H[, 1:3], U), eta, eta,
      y, numeric(length(y)), sum(w * (eta - y)^2) / 2 + b * lambda,
      "gaussian", TRUE)
  }
  optimum <- evaluate(1)
  expect_lt(optimum$gap, 1e-12)
  expect_lt(optimum$kkt, 1e-12)
  moved <- evaluate(1.1)
  expect_gt(moved$gap, 1e-3)
  expect_gt(moved$kkt, 1e-3)
})

test_that("an overlapping group can share an inactive multiplier", {
  # z1 + z2 = 1 with individual radii 0.1 and 1. The unconstrained
  # minimum norm solution puts too much of the score on the first term.
  z <- .free_overlap_trial(matrix(1, 2, 1), -1, c(0.1, 0.5),
                            c(FALSE, FALSE), 1:2, c(0.1, 1), abs)
  expect_equal(sum(z), 1, tolerance = 1e-10)
  expect_lte(max(abs(z) - c(0.1, 1)), 1e-9)
})

test_that("an unpenalized difference survives the constrained link screen", {
  # Each combination of the three predictors occurs equally often.
  # The two values of h have Poisson means 1 and 3 and binomial
  # probabilities 1/4 and 3/4. The other slopes are zero.
  d <- expand.grid(a = c(-1, 1), h = c(-1, 1), z = c(-1, 1), i = 1:16)
  X <- cbind(d$a, d$a + 0.0003 * d$h, d$z)
  for (fam in list(poisson("identity"), poisson("sqrt"), binomial("log"))) {
    binary <- fam$family == "binomial"
    mu <- (2 + d$h) / if (binary) 4 else 1
    y <- if (binary) as.numeric(d$i <= 16 * mu) else mu + (-1)^d$i
    fit <- sparsenal(X, y, penalty.factor = c(0, 0, 1), family = fam,
                     lambda = c(0.2, 0.05))
    expect_true(isTRUE(fit$fit_spec$free_recovery))
    expect_true(all(fit$certified))
    expect_lt(max(abs(predict(fit, X, type = "response") - mu)), 2e-5)
  }
})

test_that("both SSL specifications keep the free direction", {
  set.seed(sum(utf8ToInt("free slopes under both SSL specifications")))
  x <- matrix(rnorm(120 * 6), 120)
  y <- x[, 2] + 0.5 * x[, 3] + rnorm(120)
  x[, 2] <- x[, 1] + 0.01 * x[, 2]
  h <- (x[, 2] - x[, 1]) / 0.01
  for (theta in list(0.05, NULL)) {
    f <- sparsenal(x, y, penalty = "ssl", lambda0 = c(28, 14, 6),
                   theta = theta, penalty.factor = c(0, 0, rep(1, 4)))
    expect_true(isTRUE(f$fit_spec$free_recovery))
    expect_true(all(f$certified))
    r <- y - predict(f, x)
    expect_lt(max(abs(colMeans(h * r))), 1e-5)
  }
})
