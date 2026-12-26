test_that("AS genlasso == full-solve (exact), chain + general D", {
  set.seed(4); n <- 120; p <- 200
  Dchain <- methods::as(Matrix::bandSparse(p-1, p, k=c(0,1),
      diag=list(rep(-1,p-1), rep(1,p-1))), "dgCMatrix")
  beta0 <- as.numeric(rep(c(0,1,-2,0.5,3), each = p/5))
  x <- matrix(rnorm(n*p), n); y <- as.numeric(x %*% beta0 + 0.05*rnorm(n))
  # Algorithm-exactness check (AS == full): pin BOTH fits to a tight tol so the
  # comparison certifies the AS algorithm reproduces the full solve, not the
  # looser default-tol behavior (default is 1e-6).
  full <- sparsenal(x, y, penalty="genlasso", D=Dchain, nlambda=30, control = list(sieve=FALSE), tol=1e-8)
  as_  <- sparsenal(x, y, penalty="genlasso", D=Dchain, nlambda=30, control = list(sieve=TRUE),  tol=1e-8)
  expect_lt(max(abs(as_$beta - full$beta)), 1e-5)
  expect_true(all(as_$kkt < 1e-4))
  # With 80 rows the unpenalized space interpolates y (see next test).
  # Use more rows here so the comparison exercises a changing path.
  set.seed(5); Dg <- methods::as(Matrix::rsparsematrix(110, p, density=0.05), "dgCMatrix")
  fg <- sparsenal(x, y, penalty="genlasso", D=Dg, nlambda=15, control = list(sieve=FALSE), tol=1e-8)
  ag <- sparsenal(x, y, penalty="genlasso", D=Dg, nlambda=15, control = list(sieve=TRUE),  tol=1e-8)
  expect_lt(max(abs(ag$beta - fg$beta)), 1e-5)
  expect_true(all(ag$kkt < 1e-4))
  expect_gt(max(abs(ag$beta[, 1] - ag$beta[, ncol(ag$beta)])), 1e-3)
})

test_that("a square unpenalized design can interpolate without a relative certificate", {
  set.seed(4); n <- 120; p <- 200
  x <- matrix(rnorm(n*p), n)
  y <- drop(x %*% rep(c(0,1,-2,0.5,3), each = p/5) + 0.05*rnorm(n))
  set.seed(5)
  D <- Matrix::rsparsematrix(80, p, density = 0.05)
  ref <- solve(rbind(x, as.matrix(D)), c(y, numeric(nrow(D))))
  for (s in c(FALSE, TRUE)) {
    expect_warning(f <- sparsenal(x, y, penalty = "genlasso", D = D,
      nlambda = 15, control = list(sieve = s), tol = 1e-8), "unpenalized directions interpolate")
    expect_true(all(grepl("null-space interpolation", f$diagnostics$solver_route)))
    expect_lt(max(abs(as.matrix(f$beta) - ref)), 1e-8)
    expect_lt(max(abs(x %*% f$beta - y)), 1e-9)
    expect_lt(max(abs(D %*% f$beta)), 1e-9)
    expect_true(all(f$kkt <= 1e-8))
    expect_true(all(f$gap == 1))
    expect_false(any(f$certified))
  }
})

test_that("interpolation requires full rank and a nonincreasing objective", {
  D <- matrix(c(0, 0, 1), 1)
  x <- cbind(diag(2), c(0, 0))
  y <- c(1, 2)
  candidate <- function(x, gamma = 0, b = matrix(0, 3, 1)) {
    st <- sparsenal:::.genlasso_gap_setup(x, y, D, gamma)
    sparsenal:::.gl_interpolant(st, 1, b, 1e-8)
  }
  expect_null(candidate(x, 1))
  expect_null(candidate(x[c(1,1), ]))
  # A numerically full rank design can still have an inaccurate basis.
  st <- sparsenal:::.genlasso_gap_setup(x, y, D, 0)
  st$Nmat <- as.matrix(st$Nmat) * (1 + 1e-10)
  expect_null(sparsenal:::.gl_interpolant(st, 1, matrix(c(y, 0), 3), 1e-8))
  expect_equal(candidate(x)$gap, 0)
  expect_equal(drop(candidate(x)$beta), c(y,0))
})
