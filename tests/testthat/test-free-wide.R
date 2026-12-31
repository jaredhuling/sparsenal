test_that("a small unpenalized difference is retained before the normal equations lose precision", {
  set.seed(20261231L + 7301L)
  n <- 128L
  X <- matrix(rnorm(n * 8), n)
  h <- 5e-5
  X[, 2] <- X[, 1] + h * X[, 2]
  Z <- X
  Z[, 2] <- (X[, 2] - X[, 1]) / h
  y <- 0.6 * Z[, 2] - 0.3 * Z[, 8] + rnorm(n)
  for (pen in c("lasso", "group")) {
    args <- list(y = y, lambda = c(0.15, 0.05), standardize = FALSE, penalty = pen, tol = 1e-9)
    if (pen == "lasso") args$penalty.factor <- c(0, 0, rep(1, 6)) else {
      args$groups <- rep(1:4, each = 2)
      args$group.weights <- c(0, 1, 1, 1)
    }
    f <- do.call(sparsenal, c(list(x = X), args))
    ref <- do.call(sparsenal, c(list(x = Z), args))
    expect_true(isTRUE(f$fit_spec$free_recovery))
    expect_true(all(f$certified))
    expect_lt(max(abs(predict(f, X) - predict(ref, Z))), 1e-6)
    expect_lt(max(abs(f$objective - ref$objective)), 1e-8)
  }
})

test_that("a wide GLM dual correction respects the mean domain and the affine equations", {
  # The score of the first observation cannot move far toward the
  # lower boundary. The remaining observations can absorb the change.
  H <- cbind(1, c(-1, 0, 1), c(2, 1, 0), c(0, 1, 1))
  J <- cbind(matrix(0, 2, 2), diag(2))
  w <- c(1, 2, 3)
  for (binary in c(FALSE, TRUE)) {
    y <- c(0, 1, 0)
    mu <- c(1e-9, 0.5, 0.4)
    u <- w * (mu - y)
    rhs <- c(-0.12, 0.01, -0.15, 0.17)
    change <- sparsenal:::.free_dual_change(H, J, rhs, u, y, w, mu, binary)
    expect_false(is.null(change))
    dual <- y + (u + change$delta) / w
    expect_true(all(dual >= 0))
    if (binary) expect_true(all(dual <= 1))
    residual <- crossprod(H, change$delta) + crossprod(J, change$dz) - rhs
    expect_lt(max(abs(residual)), 1e-12)
    singular <- J[c(1, 1), ]
    expect_null(sparsenal:::.free_dual_change(H, singular, rhs, u, y, w, mu, binary))
    impossible <- c(-100, 0, 0, 0)
    expect_null(sparsenal:::.free_dual_change(H, J, impossible, u, y, w, mu, binary))
  }
})

test_that("full row rank distinguishes interpolation from an unattained infimum", {
  set.seed(20261231L + 7302L)
  n <- 12L
  X <- matrix(rnorm(n * 32L), n)
  colnames(X) <- paste0("x", seq_len(ncol(X)))
  D <- Matrix::bdiag(replicate(16, fusion_matrix_1d(2), simplify = FALSE))
  w <- sample(1:3, n, TRUE)
  off <- rnorm(n)
  y <- X[, 3] + rnorm(n)
  N <- kronecker(diag(16), matrix(1 / sqrt(2), 2, 1))
  B <- X %*% N
  ref <- drop(N %*% crossprod(B, solve(tcrossprod(B), y - off)))
  for (pen in c("genlasso", "groupfused", "genmcp", "groupfusedmcp")) {
    args <- list(x = X, penalty = pen, D = D, lambda = c(7, 2), weights = w, offset = off)
    if (startsWith(pen, "group")) args$d.groups <- rep(1:8, each = 2)
    f <- suppressWarnings(do.call(sparsenal, c(args, list(y = y))))
    expect_true(isTRUE(f$fit_spec$interpolated), info = pen)
    expect_lt(max(abs(as.matrix(f$beta) - ref)), 1e-8)
    expect_lt(max(abs(D %*% f$beta)), 1e-12)
    expect_equal(rownames(f$beta), colnames(X))
    pred <- predict(f, X, newoffset = off)
    expect_lt(max(abs(pred - y)), 1e-10)
    expect_lt(max(f$objective), 1e-18)
    gap <- if (endsWith(pen, "mcp")) f$local_gap else f$gap
    expect_equal(as.numeric(gap), as.numeric(f$objective > 0))
    expect_false(any(f$certified & f$objective > 0))
    expect_true(all(grepl("null-space interpolation", f$diagnostics$solver_route, fixed = TRUE)))
    for (family in c("binomial", "poisson")) {
      obs <- if (family == "binomial") rep(0:1, 6) else rep(0:3, 3)
      message <- if (family == "binomial") "No finite logistic" else "No finite Poisson"
      expect_error(do.call(sparsenal, c(args, list(y = obs, family = family))), message)
    }
  }
})

test_that("the row rank test respects zero weights, singular designs and additional penalties", {
  set.seed(20261231L + 7303L)
  n <- 14L
  X <- matrix(rnorm(n * 24L), n)
  Xs <- methods::as(X, "CsparseMatrix")
  D <- Matrix::bdiag(replicate(12, fusion_matrix_1d(2), simplify = FALSE))
  w <- c(rep(1, 12), 0, 0)
  map <- function(X, gamma = 0) sparsenal:::.free_design(X, "genlasso", D, gamma, NULL,
    NULL, NULL, NULL, 0, FALSE, w, "gaussian", full_rows = TRUE)
  h <- map(Xs)
  expect_true(isTRUE(h$full))
  expect_lt(max(abs(X[1:12, ] %*% h$b - diag(12))), 1e-8)
  expect_null(map(Xs, gamma = 0.1))
  X[2, ] <- X[1, ]
  expect_false(isTRUE(map(X)$full))
  y <- c(rep(1:3, 4), 0, 0)
  expect_silent(sparsenal:::.free_check_existence(h, y, 7L))
  expect_error(sparsenal(Xs, y, family = "binomial", D = D, penalty = "genlasso",
                         weights = w, lambda = 2), "binomial y")
  expect_error(sparsenal(as.matrix(Xs), rep(0:1, 7), family = "binomial", D = D,
                         d.groups = rep(1:6, each = 2), penalty = "groupfused",
                         weights = w, lambda = 2), "No finite logistic fit exists")
})

test_that("a nearly saturated Poisson fit has nonnegative deviance", {
  y <- c(0, 1, 2, 3, 4, 5)
  w <- c(1, 2, 3, 4, 5, 6)
  mu <- y + c(0.25, -1e-12, 1e-12, 1e-8, -1e-8, 2)
  z <- stats::poisson()$dev.resids(y, mu, w)
  stable <- sparsenal:::.poisson_near_mean(z, y, mu, w)
  expect_true(all(stable > 0))
  i <- 2:5
  leading <- w[i] * (mu[i] - y[i])^2 / y[i]
  expect_lt(max(abs(stable[i] / leading - 1)), 1e-8)
  expect_equal(stable[c(1, 6)], z[c(1, 6)])
})
