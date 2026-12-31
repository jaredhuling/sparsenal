test_that("the free polynomial basis requires a complete unit difference operator", {
  for (k in 2:3) for (p in c(5L, 13L, 42L, 128L)) {
    D <- .as_dgC_matrix(diff(diag(p), differences = k))
    m <- .free_trend_basis(D, 150, NULL, TRUE)
    expect_equal(m$N[m$A, , drop = FALSE], diag(k))
    expect_true(all(D %*% m$N == 0))
    expect_null(.free_trend_basis(D[-1, , drop = FALSE], 150, NULL, TRUE))
    D[1, 2] <- D[1, 2] + 1e-12
    expect_null(.free_trend_basis(D, 150, NULL, TRUE))
  }
})

test_that("a weak linear or quadratic direction is retained at the returned coefficients", {
  set.seed(sum(utf8ToInt("a small polynomial effect")))
  p <- 8L
  n <- 160L
  for (k in 2:3) {
    x <- matrix(sample(-5:5, n * p, replace = TRUE), n)
    t <- -3:4
    h <- if (k == 2L) t else t * (t - 1) / 2
    j <- which(h == 1)[1]
    u <- x[, j]
    # Dyadic inputs make X h exactly 2^(-26) u on the stored data.
    x[, j] <- 2^(-26) * u - x[, -j] %*% h[-j]
    D <- diff(diag(p), differences = k)
    y <- 0.15 * u + 0.05 * x[, 1] + rnorm(n)
    f <- sparsenal(x, y, penalty = "genlasso", D = D, lambda = c(30, 4))
    expect_true(all(f$certified))
    expect_true(isTRUE(f$fit_spec$free_recovery))
    eta <- as.matrix(predict(f, x, type = "link"))
    # Exact best decrease in the least squares loss over the known ray.
    improvement <- as.numeric(crossprod(u, y - eta))^2 / (2 * sum(u^2))
    expect_lt(max(improvement / f$objective), 1e-8)
    audit <- genlasso_dual_gap(f, x, y)
    expect_equal(audit$primal, unname(f$objective), tolerance = 1e-10)
    expect_lt(max(audit$relative_gap), 1e-5)
  }
})

test_that("grouped trend objectives use the actual returned slopes, offsets and weights", {
  set.seed(sum(utf8ToInt("a small second difference in regression")))
  n <- 140L
  x <- matrix(rnorm(n * 8L), n)
  u <- x[, 5]
  h <- -3:4
  x[, 5] <- 1e-7 * u - x[, -5] %*% h[-5]
  D <- diff(diag(8), differences = 2L)
  w <- rep(1:2, length.out = n)
  off <- seq(-0.2, 0.2, length.out = n)
  y <- rpois(n, exp(0.45 * u + off))
  f <- sparsenal(x, y, family = "poisson", penalty = "groupfused", D = D,
                 d.groups = rep(1:3, each = 2L), weights = w, offset = off, lambda = c(25, 3))
  expect_true(all(f$certified))
  mu <- exp(as.matrix(predict(f, x, type = "link", newoffset = off)))
  ll <- colSums(w * (mu - y + y * log(pmax(1, y) / mu)))
  v <- diff(as.matrix(f$beta), differences = 2L)
  mag <- sqrt(v[c(1, 3, 5), ]^2 + v[c(2, 4, 6), ]^2)
  expect_equal(unname(f$objective), unname(ll + f$lambda * sqrt(2) * colSums(mag)),
               tolerance = 1e-9)
})
