# A small score can accompany a large decrease along an unpenalized
# direction. These tests measure the decrease in predictor coordinates.
test_that("products retain the small term in a sum with cancellation", {
  X <- matrix(c(1e16, 1, -1e16), 1)
  expect_equal(as.numeric(sparsenal:::.compensated_product(X, matrix(1, 3), 0)), 1)
  expect_equal(as.numeric(sparsenal:::.compensated_product(X[, 1:2, drop = FALSE], matrix(1, 2), -1e16)), 1)
  expect_error(sparsenal:::.compensated_product(X, matrix(1, 2), 0), "dimensions")
})

test_that("the free block is fitted in Gaussian, logistic and Poisson regression", {
  set.seed(20261230L + 1602L)
  X <- matrix(rnorm(144 * 8), 144)
  X[, 2] <- X[, 1] + 1e-9 * X[, 2]
  h <- (X[, 2] - X[, 1]) / 1e-9
  w <- rep(c(1, 2, 3), 48)
  off <- runif(nrow(X), -0.1, 0.1)
  pf <- c(0, 0, rep(1, 6))
  mu <- 0.5 * h + 0.3 * X[, 5] + off
  for (fam in c("gaussian", "binomial", "poisson")) {
    y <- switch(fam, gaussian = mu + rnorm(nrow(X)),
                binomial = rbinom(nrow(X), 1, plogis(mu)),
                poisson = rpois(nrow(X), exp(mu)))
    for (pen in c("lasso", "group", "mcp", "twin.b", "ssl")) {
      args <- list(x = X, y = y, family = fam, penalty = pen, weights = w, offset = off)
      if (pen == "group") {
        args$groups <- rep(1:4, each = 2)
        args$group.weights <- c(0, 1, 1, 1)
      } else args$penalty.factor <- pf
      if (pen == "ssl") {
        args$lambda0 <- c(4, 15)
        args$theta <- 0.35
      } else args$lambda <- c(0.25, 0.1)
      if (pen == "lasso") args$x <- methods::as(X, "CsparseMatrix")
      fit <- do.call(sparsenal, args)
      expect_true(all(fit$certified), info = paste(fam, pen))
      expect_true(isTRUE(fit$fit_spec$free_recovery))
      E <- predict(fit, args$x, type = "link", newoffset = off)
      B <- as.matrix(fit$beta)
      # Subtraction is exact for this pair of nearby columns. Evaluate
      # the predictor in this basis without the compensation routine.
      ref <- X[, -2] %*% rbind(B[1, ] + B[2, ], B[-(1:2), , drop = FALSE]) +
        tcrossprod(X[, 2] - X[, 1], B[2, ])
      ref <- sweep(ref, 2, fit$a0, "+") + off
      expect_lt(max(abs(E - ref)), 2e-10)
      for (j in seq_len(ncol(E))) {
        loss <- function(step) {
          z <- E[, j] + step * h
          sum(w * switch(fam, gaussian = (y - z)^2 / 2,
                         binomial = log1p(exp(z)) - y * z,
                         poisson = exp(z) - y * z)) / sum(w)
        }
        expect_lt(loss(0) - optimize(loss, c(-1, 1), tol = 1e-10)$objective, 1e-7)
      }
    }
  }
})

test_that("an analysis penalty preserves the differences on recovery", {
  set.seed(20261230L + 1603L)
  X <- matrix(rnorm(160 * 8), 160)
  X[, 3] <- X[, 1] + X[, 2] - X[, 4] + 1e-8 * X[, 3]
  h <- c(-1, -1, 1, 1, rep(0, 4))
  D <- Matrix::bdiag(replicate(4, fusion_matrix_1d(2), simplify = FALSE))
  dx <- as.numeric(sparsenal:::.compensated_product(X, matrix(h), 0)) / 1e-8
  y <- 0.6 * dx + X[, 7] / 3 + rnorm(nrow(X))
  for (pen in c("genlasso", "genmcp", "groupfused", "groupfusedmcp")) {
    args <- list(x = X, y = y, penalty = pen, D = D, lambda = c(30, 6))
    if (startsWith(pen, "group")) args$d.groups <- c(1, 1, 2, 2)
    fit <- do.call(sparsenal, args)
    expect_true(all(fit$certified), info = pen)
    r <- y - predict(fit, X, type = "link")
    gain <- as.numeric(crossprod(dx, r))^2 / (2 * sum(dx^2))
    expect_lt(max(gain / fit$objective), 1e-7)
    if (pen == "genlasso") {
      val <- colSums(r^2) / 2 + fit$lambda * Matrix::colSums(abs(D %*% fit$beta))
      expect_equal(as.numeric(val), as.numeric(fit$objective), tolerance = 1e-9)
    }
  }
})

test_that("rounded sums and copies cannot pass on a large feasible decrease", {
  set.seed(20261102L + 1800L + 100L + 1L)
  n <- 100; p <- 60
  X <- matrix(rnorm(n * p), n, p)
  X[, 6] <- X[, 1] + X[, 2] - X[, 3]
  y <- drop(X[, c(1:3, 10:14)] %*% rnorm(8)) + rnorm(n)
  pf <- c(rep(0, 6), rep(1, p - 6))
  check <- function(x, direction) {
    f <- suppressWarnings(sparsenal(x, y, penalty = "lasso", penalty.factor = pf,
                                    standardize = FALSE, nlambda = 8, tol = 1e-6))
    expect_lt(max(abs(f$beta)), 100)
    d <- as.numeric(sparsenal:::.compensated_product(x, matrix(direction), 0))
    if (sum(d^2) > 0) {
      r <- y - predict(f, x, type = "link")
      gain <- as.numeric(crossprod(d, r))^2 / (2 * n * sum(d^2))
      expect_true(all(!f$certified | gain <= 1e-6 * f$objective))
    }
  }
  check(X, c(-1, -1, 1, 0, 0, 1, numeric(p - 6)))
  X[, 6] <- 3 * X[, 1] / 3
  check(X, c(-1, 0, 0, 0, 0, 1, numeric(p - 6)))
})
