test_that(".ssnal_genlasso_ref matches genlasso on 1D fusion (n>p)", {
  skip_if_not_installed("genlasso")
  set.seed(1); n <- 40; p <- 12
  X <- matrix(rnorm(n*p), n, p)
  b0 <- c(rep(2,4), rep(0,4), rep(-1,4))
  y <- as.numeric(X %*% b0 + 0.1*rnorm(n))
  D <- sparsenal:::fusion_matrix_1d(p)
  gl <- as.numeric(genlasso::coef.genlasso(genlasso::genlasso(y, X, as.matrix(D)),
                                           lambda = 0.5)$beta)
  ss <- sparsenal:::.ssnal_genlasso_ref(X, y, as.matrix(D), lam1 = 0, lam2 = 0.5)
  expect_lt(max(abs(gl - ss$beta)), 1e-6)
  expect_lt(ss$kkt, 1e-8)
})

test_that(".ssnal_genlasso_ref matches fusedlasso1d on sparse fused", {
  skip_if_not_installed("genlasso")
  set.seed(1); n <- 40; p <- 12
  X <- matrix(rnorm(n*p), n, p)
  y <- as.numeric(X %*% c(rep(2,4),rep(0,4),rep(-1,4)) + 0.1*rnorm(n))
  D <- as.matrix(sparsenal:::fusion_matrix_1d(p))
  fl <- as.numeric(genlasso::coef.genlasso(
          genlasso::fusedlasso1d(y, X = X, gamma = 1), lambda = 0.5)$beta)
  ss <- sparsenal:::.ssnal_genlasso_ref(X, y, D, lam1 = 0.5, lam2 = 0.5)
  expect_lt(max(abs(fl - ss$beta)), 1e-6)
})

test_that(".ssnal_genlasso_ref handles wide n<p (A^TA singular)", {
  skip_if_not_installed("genlasso")
  set.seed(4); n <- 25; p <- 40
  X <- matrix(rnorm(n*p), n, p)
  y <- as.numeric(X %*% c(rep(1.5,8),rep(0,24),rep(-1,8)) + 0.1*rnorm(n))
  D <- as.matrix(sparsenal:::fusion_matrix_1d(p))
  ss <- sparsenal:::.ssnal_genlasso_ref(X, y, D, lam1 = 0, lam2 = 0.2)
  expect_lt(ss$kkt, 1e-7)          # we solve the TRUE (unridged) problem
})
