test_that("duplicate free columns preserve a finite Gaussian duality gap", {
  set.seed(20261231L + 7315L)
  n <- 260L
  x <- matrix(rnorm(n * 16), n)
  x[abs(x) < .4] <- 0
  y <- .8 * x[, 1] + .5 * x[, 6] + rnorm(n)
  groups <- rep(1:8, each = 2L)
  gw <- c(0, rep(1, 7))
  pf <- gw[groups]
  for (direction in c(-1, 1)) {
    x[, 2] <- direction * x[, 1]
    for (design in list(x, methods::as(x, "CsparseMatrix"))) {
      for (penalty in c("lasso", "group")) {
        fit <- function(keep) {
          args <- if (penalty == "lasso") list(penalty.factor = pf[keep]) else
            list(groups = groups[keep], group.weights = gw)
          # The lasso normalizes factors by the number of columns.
          # Use the same physical penalty after omitting a duplicate.
          lambda <- if (penalty == "lasso") .25 * sum(pf[keep]) / length(keep) else .25
          do.call(sparsenal, c(list(x = design[, keep], y = y, penalty = penalty,
                                     lambda = lambda), args))
        }
        both <- fit(seq_len(ncol(x)))
        reduced <- fit(c(1L, 3:ncol(x)))
        label <- paste(penalty, class(design)[1L], "sign", direction)
        expect_true(all(is.finite(c(as.matrix(both$beta), both$a0, both$objective, both$kkt))),
                    info = label)
        expect_true(all(both$certified), info = label)
        expect_true(is.finite(both$gap), info = label)
        expect_lt(both$gap, 1e-5)
        expect_equal(both$objective, reduced$objective, tolerance = 1e-7)
        expect_lt(max(abs(predict(both, design) -
                          predict(reduced, design[, -2]))), 1e-4)
      }
    }
  }
})

test_that("refinement checks every original score with duplicate free columns", {
  # An orthogonal design with one repeated column. The exact fit has
  # free contribution 1 and two active groups, both of norm 1.
  A <- diag(6L)[, c(1, 1, 2:5)]
  args <- .coef_args("sgl", 6L, rep(0:2, each = 2L), c(0, 1, 1))
  s <- list(center = numeric(6), scale = rep(1, 6))
  tol <- 1e-7
  b <- c(1, 1.1, 0, 1.1, 0, .1)
  x <- matrix(c(.4, .6, 1 + tol / 2, 0, 1 - tol / 2, 0))
  check <- function(polish) .coef_certify_gaussian(
    A, s, b, .1, x, tol / 2, args, tol, polish = polish)
  expect_gt(check(FALSE)$gap, tol)
  f <- check(TRUE)
  expect_lt(f$gap, tol)
  expect_lt(max(abs(drop(A %*% f$beta) - c(1, 1, 0, 1, 0, 0))), tol)
  score <- drop(crossprod(A, A %*% f$beta - b))
  expect_lt(max(abs(score + c(0, 0, .1, 0, .1, 0))), tol)
})

test_that("unpenalized blocks solve least squares on the estimable directions", {
  # The columns u and v are orthogonal with unit norm. The third
  # column is dependent. Only the coefficient of z is penalized.
  A <- diag(4L)
  u <- A[, 1]; v <- A[, 2]; z <- A[, 3]
  b <- .75 * u - .25 * v + .75 * z + .125 * A[, 4]
  lambda <- c(.9, .25)
  block <- function(M) sgl_bcd_path_cpp(M, b, lambda,
    c(rep(0L, ncol(M) - 1L), 1L), c(0, 1), 1e-8, 200L, 100L)
  X <- cbind(u, v, 2 * u - v, z)
  fit <- block(X)
  # The minimum norm solution is orthogonal to the null vector (2, -1, -1).
  expect_true(all(is.finite(fit$beta)) && all(fit$kkt <= 1e-8))
  expect_lt(max(abs(drop(crossprod(c(2, -1, -1, 0), fit$beta)))), 1e-7)
  target <- .75 * u - .25 * v + tcrossprod(z, pmax(.75 - lambda, 0))
  expect_lt(max(abs(X %*% fit$beta - target)), 1e-7)

  # A small difference can carry a real signal. The response still
  # depends on v even when its column is nearly a copy of u.
  X <- cbind(u, u + 2^-15 * v, z)
  fit <- block(X)
  expect_true(all(is.finite(fit$beta)) && all(fit$kkt <= 1e-8))
  expect_lt(max(abs(X %*% fit$beta - target)), 1e-6)
})

test_that("weighted affine copies preserve a free group and its predictions", {
  set.seed(7150L + 1L)
  n <- 136L
  A <- matrix(rnorm(n * 12L), n)
  A[, 1:2] <- round(64 * A[, 1:2]) / 64
  w <- sample(c(0.5, 1, 2, 3), n, replace = TRUE)
  off <- runif(n, -0.5, 0.5)
  y <- 0.8 * A[, 1] - 0.35 * A[, 2] + 0.37 * A[, 4] - 0.39 * A[, 11] + off + rnorm(n)
  fit <- function(x, scale) sparsenal(x, y, penalty = "group", weights = w,
    offset = off, standardize = scale, lambda = c(.9, .28, .12, .026),
    groups = c(rep(1L, ncol(x) - 10L), rep(2:6, each = 2L)),
    group.weights = c(0, rep(1, 5)))
  X <- cbind(A[, 1], 2 * A[, 1] + 3, A[, -1])
  for (scale in c(FALSE, TRUE)) {
    ref <- fit(A, scale)
    for (M in list(X, methods::as(X[, c(2, 1, 3:ncol(X))], "CsparseMatrix"))) {
      a <- fit(M, scale)
      expect_true(all(a$certified))
      expect_equal(a$objective, ref$objective, tolerance = 1e-7)
      expect_lt(max(abs(predict(a, M, newoffset = off) -
                          predict(ref, A, newoffset = off))), 1e-4)
    }
  }
})

test_that("a proportional pair cannot hide another free direction", {
  set.seed(4734L + 1L)
  n <- 112L
  A <- matrix(rnorm(n * 12L), n)
  u <- A[, 1]
  v <- round(A[, 2] * 64) / 64
  w <- sample(c(0, .5, 1, 2, 3), n, replace = TRUE)
  # The copies of u and v are exact. The affine combination b
  # can differ from 2u + 3 in the stored doubles even at zero noise.
  for (noise in c(2^-24, 0)) {
    b <- 2 * u + 3 + noise * A[, 3]
    d <- as.numeric(.compensated_product(cbind(u, b), matrix(c(-2, 1)), -3))
    if (noise == 0 && !any(d != 0)) next
    expect_gt(sum(d^2), 0)
    y <- .8 * u - .35 * v + d / sqrt(mean(d^2)) + rnorm(n)
    X <- cbind(3 * v, b, v, -u, u, A[, -(1:2)])
    f <- suppressWarnings(sparsenal(X, y, penalty = "group", weights = w,
      groups = c(rep(1L, 5L), rep(2:6, each = 2L)), group.weights = c(0, rep(1, 5)),
      lambda = c(.38, .086)))
    expect_true(all(is.finite(f$objective)))
    if (noise > 0) expect_true(all(f$certified))
    # The reduction in weighted least squares along this contrast
    # cannot exceed a valid bound on the objective error.
    r <- y - predict(f, X)
    gain <- as.numeric(crossprod(d, w * r))^2 / (2 * sum(w) * sum(w * d^2))
    expect_true(all(!f$certified | gain <= f$tol * f$objective))
  }
})
