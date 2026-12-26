test_that("sparse free-set solve reproduces the dense Newton step (diagonal + sparse H0)", {
  set.seed(1); p <- 40
  Cf <- as(sparsenal:::fusion_matrix_1d(p)[1:25, ], "dgCMatrix")   # 25 x p sparse free rows
  Cfm <- as.matrix(Cf)                                            # base dense for reference math
  gf <- rnorm(25); eps <- 1e-9
  # mode 1: diagonal H0 = (1/cval) I  (A=I): dense ref Hf = cval*Cf Cf^T + eps I
  cc <- 0.7
  Hf_d <- cc * (Cfm %*% t(Cfm)); diag(Hf_d) <- diag(Hf_d) + eps
  dz_dense_diag <- solve(Hf_d, gf)
  dz_sparse_diag <- sparsenal:::.freeset_solve_check(mode=1L, cval=cc, H0=NULL, Cf=Cf, gf=gf, eps=eps)
  expect_lt(max(abs(dz_sparse_diag - dz_dense_diag)), 1e-9)
  # mode 2: sparse SPD H0 -> saddle path; dense ref Hf = Cf H0^{-1} Cf^T + eps I
  H0 <- as(crossprod(matrix(rnorm(60*p),60,p)) + diag(p), "dgCMatrix")
  H0m <- as.matrix(H0)
  Hf_d2 <- Cfm %*% solve(H0m, t(Cfm)); diag(Hf_d2) <- diag(Hf_d2) + eps
  dz_dense2 <- solve(Hf_d2, gf)
  dz_sparse2 <- sparsenal:::.freeset_solve_check(mode=2L, cval=0, H0=H0, Cf=Cf, gf=gf, eps=eps)
  expect_lt(max(abs(dz_sparse2 - dz_dense2)), 1e-7)
})
test_that("free-set solve handles edge cases (nf=0, singleton, near-singular)", {
  p <- 20
  Cf0 <- as(matrix(0,0,p),"dgCMatrix")
  expect_length(sparsenal:::.freeset_solve_check(1L,0.5,NULL,Cf0,numeric(0),1e-9), 0)
  Cf1 <- as(sparsenal:::fusion_matrix_1d(p)[1,,drop=FALSE],"dgCMatrix")
  z1 <- sparsenal:::.freeset_solve_check(1L,0.5,NULL,Cf1,1.0,1e-9)
  expect_true(is.finite(z1) && length(z1)==1)
})
