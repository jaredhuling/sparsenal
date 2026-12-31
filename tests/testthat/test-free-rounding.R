test_that("a joint adjustment works when a free coordinate update rounds away", {
  # The correction on a column of size one is smaller than the spacing
  # near 2^32. A correlated weak direction can still change the score.
  x <- c(-1, 1, -1, 1)
  h <- (x + c(1, 1, -1, -1)) * 2^(-32)
  X <- cbind(x, x + h)
  b <- rbind(c(-2^32, -2^32), c(2^32, 2^32))
  r <- cbind(2^(-24) * x, -2^(-24) * x)
  target <- 2^(-26)
  pair <- sparsenal:::.mg_pair(X, 1:2, X, rep(1, 4), 1)
  corrected <- sparsenal:::.mg_balance(pair, 1:2, matrix(0, 2, 2), b, c(0, 0), X,
    c(1, 1), c(1, 1), c(0, 0), r, target)
  expect_false(is.null(corrected))
  shift <- tcrossprod(x, colSums(corrected - b)) + tcrossprod(h, corrected[2, ] - b[2, ])
  before <- crossprod(X, r) / 4
  after <- crossprod(X, r - shift) / 4
  expect_gt(max(sqrt(rowSums(before^2))), target)
  expect_lt(max(sqrt(rowSums(after^2))), target)
  expect_null(sparsenal:::.mg_balance(pair, 1:2, matrix(0, 2, 2), b, c(0, 0), X,
    c(1, 1), c(1, 1), c(0, 0), r, 1))
})

test_that("multivariate estimates agree with their predictions and objective in raw units", {
  set.seed(20261231L + 7304L)
  n <- 144L
  X <- matrix(rnorm(n * 8), n)
  y <- X[, 2] / 3 + X[, 5] / 4 + rnorm(n)
  Y <- cbind(y, y + X[, 2] / 2 + rnorm(n))
  w <- rep(0:3, length.out = n)
  X[, 2] <- -X[, 1] + 1e-10 * X[, 2]
  Xs <- methods::as(X, "CsparseMatrix")
  Z <- X
  Z[, 2] <- (X[, 2] + X[, 1]) / 1e-10
  fit <- function(X) suppressWarnings(sparsenal(X, Y, family = "mgaussian",
    weights = w, penalty.factor = c(0, 0, rep(1, 6)), standardize = FALSE,
    lambda = c(0.15, 0.04)))
  f <- fit(Xs)
  ref <- fit(Z)
  expect_true(isTRUE(f$free_recovery))
  expect_true(all(ref$certified))
  expect_lt(max(abs(f$objective - ref$objective)), 1e-7)
  P <- predict(f, Xs)
  for (j in seq_along(f$lambda)) {
    b <- do.call(cbind, lapply(f$beta, function(u) u[, j]))
    raw <- X[, -(1:2)] %*% b[-(1:2), , drop = FALSE] +
      tcrossprod(X[, 1], b[1, ] - b[2, ]) + tcrossprod(X[, 1] + X[, 2], b[2, ])
    eta <- sweep(raw, 2, f$a0[, j], "+")
    value <- sum(w * (Y - eta)^2) / (2 * sum(w)) +
      f$lambda[j] * sum(f$penalty.factor * sqrt(rowSums(b^2)))
    expect_lt(max(abs(P[, , j] - eta)), 1e-10)
    expect_lt(abs(f$objective[j] - value), 1e-10)
    expect_equal(f$certified[j], f$kkt[j] <= f$tol && f$gap[j] <= f$tol)
  }
})

test_that("a Huber adjustment preserves inactive groups and is independently audited", {
  x <- c(-1, 1, -1, 1)
  h <- (x + c(1, 1, -1, -1)) * 2^(-32)
  X <- cbind(x, x + h, c(1, -1, -1, 1))
  b <- c(-2^32, 2^32, 0)
  spec <- list(D = Matrix::Diagonal(3), id = c(1L, 1L, 2L), group.weights = c(0, 1))
  m <- list(A = 1:2, L = 3L, N = Matrix::Diagonal(3)[, 1:2], limited = FALSE)
  r <- x * 2^(-24)
  step <- sparsenal:::.robust_round_step(m, X, b, 0, r, rep(1, 4), 1.35, spec,
    c(sqrt(2) * 2^32, 0), b, c(0, 1), c(0, 0), numeric(3), TRUE, 1e-8)
  expect_false(is.null(step))
  expect_lt(abs(step$beta[3]), 1e-12)
  move <- drop(step$beta) - b
  residual <- r - x * sum(move[1:2]) - h * move[2] - step$a0
  expect_lt(max(abs(crossprod(X, residual))), 1e-8)
  m$limited <- TRUE
  expect_null(sparsenal:::.robust_round_step(m, X, b, 0, r, rep(1, 4), 1.35, spec,
    c(sqrt(2) * 2^32, 0), b, c(0, 1), c(0, 0), numeric(3), TRUE, 1e-8))
})

test_that("Huber scores and predictions refer to the returned coefficients", {
  set.seed(20261231L + 7305L)
  n <- 128L
  X <- matrix(rnorm(n * 8), n)
  y <- X[, 2] / 3 + X[, 7] / 4 + rnorm(n)
  y[1:6] <- y[1:6] + c(-9, 9, 8, 6, 4, -8)
  X[, 2] <- X[, 1] + 2e-10 * X[, 2]
  w <- rep(0:3, length.out = n)
  for (pen in c("group", "groupmcp")) {
    f <- suppressWarnings(fit_robust(X, y, weights = w, penalty = pen,
      groups = rep(1:4, each = 2), group.weights = c(0, 1, 1, 1),
      standardize = FALSE, lambda = 5, delta = 1.35))
    b <- as.numeric(f$beta)
    eta <- f$intercept + X[, 1] * (b[1] + b[2]) + (X[, 2] - X[, 1]) * b[2] +
      drop(X[, -(1:2)] %*% b[-(1:2)])
    expect_lt(max(abs(eta - f$fitted)), 1e-9)
    expect_lt(max(abs(y - eta - f$residual)), 1e-9)
    expect_equal(isTRUE(f$audit$valid), identical(f$status, "validated_numerically"))
    if (isTRUE(f$audit$valid)) {
      expect_lt(max(abs(eta - predict(f, X))), 1e-9)
      expect_lte(f$audit$kkt, 1e-6)
      expect_lte(f$audit$relative_dual_gap, 1e-6)
      score <- w * pmax(-1.35, pmin(1.35, y - eta))
      expect_lt(max(abs(score - f$audit$score)), 1e-8)
    }
  }
})
