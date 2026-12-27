# Wide regime (p > n) for the generalized / sparse-fused lasso. Before the
# y-form engine these HANG (dense nf x nf Newton block). genlasso ridges the
# wide problem (prints a warning), so the trustworthy signal here is the KKT
# residual of OUR unridged problem; tall cases are matched against genlasso.

test_that("cpp genlasso wide gamma=0 converges (KKT) and matches R reference", {
  skip_on_cran()
  skip_if_not_installed("genlasso")
  set.seed(7); n <- 60; p <- 160
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                   control = list(engine = "cpp"), nlambda = 5)
  # every lambda solved to optimality on our problem
  expect_true(all(fit$kkt < 1e-6))
  # cpp wide engine agrees with the validated dense R reference at one lambda
  j <- 3L
  rref <- sparsenal:::.ssnal_genlasso_ref(X, y, as.matrix(D),
                                          lam1 = 0, lam2 = fit$lambda[j])
  expect_lt(max(abs(rref$beta - fit$beta[, j])), 1e-4)
})

test_that("cpp genlasso wide gamma=1 converges (KKT)", {
  skip_if_not_installed("genlasso")
  set.seed(11); n <- 60; p <- 160
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 1,
                   control = list(engine = "cpp"), nlambda = 5)
  expect_true(all(fit$kkt < 1e-6))
})

test_that("cpp genlasso scales to larger wide p without hanging", {
  skip_if_not_installed("genlasso")
  set.seed(7); n <- 120; p <- 400
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  t <- system.time(
    fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                     control = list(engine = "cpp"), nlambda = 3)
  )[["elapsed"]]
  expect_true(all(fit$kkt < 1e-6))
  expect_lt(t, 30)                       # was >30s / hung before the y-form
})

test_that("y-form and z-form agree on a square-ish boundary case", {
  skip_if_not_installed("genlasso")
  # n slightly < p exercises the y-form; compare to the dense R reference,
  # which is solver-agnostic ground truth for our problem.
  set.seed(5); n <- 40; p <- 44
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- as.matrix(sparsenal::fusion_matrix_1d(p))
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0.5,
                   control = list(engine = "cpp"), nlambda = 4)
  j <- 2L
  rref <- sparsenal:::.ssnal_genlasso_ref(X, y, D,
                                          lam1 = 0.5 * fit$lambda[j],
                                          lam2 = fit$lambda[j])
  expect_lt(max(abs(rref$beta - fit$beta[, j])), 1e-5)
  expect_lt(fit$kkt[j], 1e-6)
})

test_that("cpp genlasso wide handles a general non-banded sparse D", {
  skip_on_cran()
  skip_if_not_installed("genlasso")
  # D is NOT a fused/trend band: each row links two random coordinates with
  # +1/-1. Guards the general-sparse-D design decision (Schur Hzz must not
  # assume bandedness). On general D the dense R reference under-converges, so
  # the trustworthy gate is our own unridged KKT plus objective domination:
  # our solution must be at least as optimal as the reference.
  set.seed(101); n <- 70; p <- 180; m <- 120
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  ii <- integer(0); jj <- integer(0); xx <- numeric(0)
  for (r in seq_len(m)) {
    cols <- sample.int(p, 2)
    ii <- c(ii, r, r); jj <- c(jj, cols[1], cols[2]); xx <- c(xx, 1, -1)
  }
  D <- Matrix::sparseMatrix(i = ii, j = jj, x = xx, dims = c(m, p))
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0.3,
                   control = list(engine = "cpp"), nlambda = 4)
  expect_true(all(fit$kkt < 1e-6))
  j <- 2L
  lam2 <- fit$lambda[j]; lam1 <- 0.3 * lam2
  obj <- function(beta)
    0.5 * sum((X %*% beta - y)^2) + lam1 * sum(abs(beta)) +
    lam2 * sum(abs(as.numeric(D %*% beta)))
  rref <- sparsenal:::.ssnal_genlasso_ref(X, y, as.matrix(D),
                                          lam1 = lam1, lam2 = lam2)
  # our converged solution is no worse than the (possibly under-converged) ref
  expect_lte(obj(fit$beta[, j]), obj(rref$beta) + 1e-6 * abs(obj(rref$beta)))
})

test_that("cpp genlasso large-n wide converges (KKT) and dominates the reference", {
  skip_if_not_installed("genlasso")
  skip_on_cran() # scale regression; smaller wide/reference gates run above
  # Large-n wide: guards the A A^T precompute + n x n factor at scale.
  set.seed(202); n <- 500; p <- 1500
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  t <- system.time(
    fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                     control = list(engine = "cpp"), nlambda = 3)
  )[["elapsed"]]
  expect_true(all(fit$kkt < 1e-6))
  expect_lt(t, 120)                       # regression ceiling, not a flaky timer
})

test_that("cpp genlasso near-square wide converges (KKT)", {
  skip_if_not_installed("genlasso")
  skip_on_cran() # scale regression
  # Near-square wide (n slightly < p): worst case for the y-form (n x n ~ problem).
  set.seed(203); n <- 700; p <- 800
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  t <- system.time(
    fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                     control = list(engine = "cpp"), nlambda = 3)
  )[["elapsed"]]
  expect_true(all(fit$kkt < 1e-6))
  expect_lt(t, 120)
})

test_that("cpp genlasso large tall keeps z-form parity vs the reference", {
  skip_if_not_installed("genlasso")
  skip_on_cran() # scale regression
  # Large tall (n >> p): confirms dispatch still routes n>=p to the z-form and
  # the z-form is unaffected. Tall reference converges, so beta-parity is valid.
  set.seed(204); n <- 3000; p <- 250
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                   control = list(engine = "cpp"), nlambda = 3)
  expect_true(all(fit$kkt < 1e-6))
  j <- 2L
  rref <- sparsenal:::.ssnal_genlasso_ref(X, y, as.matrix(D),
                                          lam1 = 0, lam2 = fit$lambda[j])
  expect_lt(max(abs(rref$beta - fit$beta[, j])), 1e-5)
})

test_that("cpp genlasso large-n warm-started path stays optimal", {
  skip_if_not_installed("genlasso")
  skip_on_cran() # scale/path regression
  # Path at large n: warm starts + the A A^T hoist should compound. Gate on KKT
  # across the whole path (per-lambda speed is tracked in the benchmark).
  set.seed(205); n <- 400; p <- 1200
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% rep(c(1.5, 0, -1), length.out = p) + 0.1 * rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  t <- system.time(
    fit <- sparsenal(X, y, penalty = "genlasso", D = D, gamma = 0,
                     control = list(engine = "cpp"), nlambda = 10)
  )[["elapsed"]]
  expect_true(all(fit$kkt < 1e-6))
  expect_lt(t, 120)
})
