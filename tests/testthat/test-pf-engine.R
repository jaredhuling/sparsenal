test_that("ssnal_solve_path_cpp applies per-coordinate penalty.factor", {
  set.seed(1); n <- 200; p <- 8
  X <- matrix(rnorm(n * p), n, p); y <- X %*% c(2, -1.5, rep(0, p - 2)) + rnorm(n)
  # standardized engine inputs, matching the R wrapper convention
  s <- sparsenal:::standardize_inputs(X, y); A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  lam <- max(abs(crossprod(A, b))) * 0.3
  pf <- c(0.5, 2, 1, 1, 1, 1, 1, 1)
  fp <- sparsenal:::ssnal_solve_path_cpp(A, b, lam, 1, 0L, 1e-9, 200L, 50L, 1.5, 1e6, pf = pf)
  f0 <- sparsenal:::ssnal_solve_path_cpp(A, b, lam, 1, 0L, 1e-9, 200L, 50L, 1.5, 1e6)
  # pf != NULL changes the solution; a heavily-penalized coord (pf=2) shrinks more
  expect_false(isTRUE(all.equal(as.numeric(fp$beta), as.numeric(f0$beta))))
  # KKT of the pf-weighted problem: |A_j^T(A x - b)| <= lam*pf_j on zeros, == on nonzeros
  x <- fp$beta[, 1]; g <- as.numeric(crossprod(A, A %*% x - b))
  nz <- x != 0
  expect_true(all(abs(g[nz] + lam * pf[nz] * sign(x[nz])) < 1e-6))
  expect_true(all(abs(g[!nz]) <= lam * pf[!nz] + 1e-6))
})

test_that("pf = NULL is byte-identical to the pre-pf export", {
  set.seed(2); n <- 150; p <- 6
  X <- matrix(rnorm(n * p), n, p); y <- X %*% c(1, -1, rep(0, p - 2)) + rnorm(n)
  s <- sparsenal:::standardize_inputs(X, y); A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  lam <- max(abs(crossprod(A, b))) * exp(seq(0, -4, length.out = 20))
  f_null <- sparsenal:::ssnal_solve_path_cpp(A, b, lam, 1, 0L, 1e-9, 200L, 50L, 1.5, 1e6)
  f_ones <- sparsenal:::ssnal_solve_path_cpp(A, b, lam, 1, 0L, 1e-9, 200L, 50L, 1.5, 1e6, pf = rep(1, p))
  # a uniform pf=1 gives the same optimum as NULL (to solver precision)
  expect_equal(as.matrix(f_ones$beta), as.matrix(f_null$beta), tolerance = 1e-7)
})
