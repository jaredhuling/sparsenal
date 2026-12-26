test_that("cpp genlasso engine matches the R reference exactly", {
  set.seed(1); n <- 40; p <- 12
  A <- matrix(rnorm(n*p), n, p); A <- scale(A) / sqrt(n)
  b <- as.numeric(scale(rnorm(n), scale = FALSE)) / sqrt(n)
  D <- as.matrix(sparsenal:::fusion_matrix_1d(p))
  ref <- sparsenal:::.ssnal_genlasso_ref(A, b, D, lam1 = 0, lam2 = 0.1)
  cpp <- sparsenal:::ssnal_genlasso_path_cpp(
           A, b, methods::as(Matrix::Matrix(D, sparse = TRUE), "dgCMatrix"),
           lambda = 0.1, gamma = 0, sigma0 = 1, tol = 1e-10,
           max_outer = 200L, max_inner = 100L)
  expect_lt(max(abs(ref$beta - cpp$beta[, 1])), 1e-7)
})

test_that("cpp genlasso matches genlasso oracle (trend filter)", {
  skip_if_not_installed("genlasso")
  set.seed(3); n <- 60; p <- 20
  A <- matrix(rnorm(n*p), n, p); b <- as.numeric(A %*% rnorm(p) + 0.2*rnorm(n))
  D <- as.matrix(sparsenal:::trendfilter_matrix(p, 2))
  gl <- as.numeric(genlasso::coef.genlasso(genlasso::genlasso(b, A, D),
                                           lambda = 0.3)$beta)
  cpp <- sparsenal:::ssnal_genlasso_path_cpp(
           A, b, methods::as(Matrix::Matrix(D, sparse=TRUE), "dgCMatrix"),
           lambda = 0.3, gamma = 0, sigma0 = 1, tol = 1e-10,
           max_outer = 200L, max_inner = 100L)
  expect_lt(max(abs(gl - cpp$beta[, 1])), 1e-5)
})

test_that("cpp genlasso matches genlasso oracle in wide n<p regime", {
  skip_if_not_installed("genlasso")
  for (cfg in list(c(n=30, p=50), c(n=25, p=60))) {
    set.seed(cfg[["p"]]); n <- cfg[["n"]]; p <- cfg[["p"]]
    A <- matrix(rnorm(n*p), n, p)
    b <- as.numeric(A %*% c(rep(1,5), rep(0,p-10), rep(-1,5)) + 0.1*rnorm(n))
    D <- as.matrix(sparsenal:::fusion_matrix_1d(p))
    lam <- 0.2
    gl <- as.numeric(genlasso::coef.genlasso(genlasso::genlasso(b, A, D),
                                             lambda = lam)$beta)
    cpp <- sparsenal:::ssnal_genlasso_path_cpp(
             A, b, methods::as(Matrix::Matrix(D, sparse=TRUE), "dgCMatrix"),
             lambda = lam, gamma = 0, sigma0 = 1, tol = 1e-10,
             max_outer = 200L, max_inner = 100L)
    # genlasso adds a tiny ridge in the wide regime; compare via KKT, looser beta
    expect_lt(cpp$kkt[1], 1e-6)
    expect_lt(max(abs(gl - cpp$beta[,1])), 1e-3)
  }
})

test_that("sparsenal engine='cpp' matches engine='r' for genlasso", {
  set.seed(11); n <- 50; p <- 15
  X <- matrix(rnorm(n*p), n, p)
  y <- as.numeric(X %*% c(rep(1,5),rep(0,5),rep(-1,5)) + 0.1*rnorm(n))
  D <- sparsenal::fusion_matrix_1d(p)
  # Engine-agreement check (r == cpp): pin BOTH to a tight tol so the test
  # certifies the two engines agree on the SAME solution, independent of the
  # looser default tol (1e-6).
  fr <- sparsenal(X, y, penalty="genlasso", D=D, gamma=0, control = list(engine="r"), nlambda=15, tol=1e-8)
  fc <- sparsenal(X, y, penalty="genlasso", D=D, gamma=0, control = list(engine="cpp"), nlambda=15, tol=1e-8)
  expect_lt(max(abs(fr$beta - fc$beta)), 1e-6)
})
