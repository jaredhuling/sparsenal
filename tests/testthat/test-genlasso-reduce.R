test_that("reduced operator reconstructs full genlasso optimum when I contains true jumps", {
  set.seed(2); n <- 60; p <- 40
  D <- methods::as(Matrix::bandSparse(p - 1, p, k = c(0, 1),
        diag = list(rep(-1, p-1), rep(1, p-1))), "dgCMatrix")
  beta0 <- rep(c(0, 2, -1, 3), each = p/4)
  x <- matrix(rnorm(n * p), n); y <- as.numeric(x %*% beta0 + 0.01 * rnorm(n))
  # Path truncation is disabled here on purpose: this test indexes a FIXED
  # lambda position (j = 15) to pick an interior point of the path, and asks
  # whether the reduced operator reconstructs the optimum there. Where the path
  # stops is irrelevant to that question, so the rules are switched off rather
  # than the index made to chase a data-dependent path length.
  full <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 20,
                    dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
  j <- 15L; lam <- full$lambda[j]
  Dbeta <- as.numeric(D %*% full$beta[, j])
  I <- sort(which(abs(Dbeta) > 1e-6) - 1L)            # 0-based active rows (superset of jumps)
  red <- sparsenal:::.genlasso_reduce_check(x, D, I)
  expect_equal(as.numeric(Matrix::norm(D[setdiff(seq_len(p-1), I+1L), , drop=FALSE] %*% red$N, "I")),
               0, tolerance = 1e-8)              # N annihilates inactive rows
  fit_red <- sparsenal(red$AN, y, penalty = "genlasso", D = as.matrix(red$DIN), lambda = lam)
  beta_rec <- as.numeric(red$N %*% fit_red$beta[, 1])
  expect_lt(max(abs(beta_rec - full$beta[, j])), 1e-3)
})
test_that("genlasso_reduce edge cases: empty I and full I", {
  set.seed(7); n <- 20; p <- 8
  D <- methods::as(Matrix::bandSparse(p-1, p, k=c(0,1), diag=list(rep(-1,p-1), rep(1,p-1))), "dgCMatrix")
  x <- matrix(rnorm(n*p), n)
  r0 <- sparsenal:::.genlasso_reduce_check(x, D, integer(0))   # empty I -> Dic=D -> N is the 1-col constant
  expect_equal(ncol(r0$N), 1L)
  rall <- sparsenal:::.genlasso_reduce_check(x, D, 0:(p-2))    # all rows active -> N full rank p
  expect_equal(ncol(rall$N), p)
})
