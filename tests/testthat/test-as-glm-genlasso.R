test_that("GLM-genlasso AS == existing path (exact), chain + general D, logit + poisson", {
  set.seed(12)
  Dchain_p <- function(p) methods::as(Matrix::bandSparse(p-1,p,k=c(0,1),
      diag=list(rep(-1,p-1),rep(1,p-1))), "dgCMatrix")
  for (fam in list(binomial(), poisson())) {
    n <- 200; p <- 150; D <- Dchain_p(p)
    b0 <- as.numeric(rep(c(0,0.6,-0.4,0.8,0), each=p/5))
    x_ <- matrix(rnorm(n*p), n); eta <- as.numeric(x_ %*% b0)*0.3
    y <- if (fam$family=="binomial") rbinom(n,1,plogis(eta)) else rpois(n, exp(pmin(eta,5)))
    full <- sparsenal(x_, y, penalty="genlasso", D=D, family=fam, gamma=0, nlambda=30, control = list(sieve=FALSE))
    as_  <- sparsenal(x_, y, penalty="genlasso", D=D, family=fam, gamma=0, nlambda=30, control = list(sieve=TRUE))
    expect_lt(max(abs(as_$beta - full$beta)), 1e-4)
    expect_lt(max(abs(as_$a0  - full$a0)),  1e-4)
    expect_true(all(as_$kkt < 1e-3))
    expect_true(all(full$certified)); expect_true(all(as_$certified))
  }
  # 120 rows: with 60, the intercept and null(Dg) (90 dimensions) separate the
  # 200 labels, the deviance falls to 1e-13 along them and no minimizer
  # exists, so no point can be certified (test-genlasso-gap.R checks that the
  # duality gap reports this).
  set.seed(13); n<-200; p<-150; x_<-matrix(rnorm(n*p),n)
  Dg <- methods::as(Matrix::rsparsematrix(120,p,density=0.06),"dgCMatrix")
  y <- rbinom(n,1,plogis(as.numeric(x_ %*% rnorm(p))*0.2))
  fg <- sparsenal(x_, y, penalty="genlasso", D=Dg, family=binomial(), gamma=0, nlambda=12, control = list(sieve=FALSE, fdev=0, devmax=2))
  ag <- sparsenal(x_, y, penalty="genlasso", D=Dg, family=binomial(), gamma=0, nlambda=12, control = list(sieve=TRUE, fdev=0, devmax=2))
  expect_lt(max(abs(ag$beta - fg$beta)), 1e-4)
  expect_lt(max(abs(ag$a0 - fg$a0)), 1e-4)
  expect_true(all(fg$certified)); expect_true(all(ag$certified))
})
