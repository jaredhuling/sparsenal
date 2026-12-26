# warm_beta semantics: when supplied it OVERRIDES the per-lambda starting primal
# so a later CV layer can warm-start each fold from the full-data fit. AS
# certifies each lambda on the FULL KKT system, so warm and cold both land on a
# valid solution; they agree to the AS/engine convergence tolerance (here pinned
# to tol = 1e-8 so the warm-vs-cold gap is below the 1e-6 assertion; the default
# tol is 1e-6, at which the two in-tolerance KKT points can differ by ~1e-6),
# NOT byte-for-byte (a different working-set growth order from the warm primal
# stops the inner SSNAL/IRLS solve at a slightly different in-tolerance KKT
# point). The load-bearing inertness guarantee (warm_beta = NULL byte-identical
# to before) is checked separately below and is exact.
test_that("warm_beta reproduces cold path to solver tolerance (lasso + genlasso, gaussian)", {
  set.seed(21); n<-150; p<-400
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-10)]<-0; y<-as.numeric(x%*%b+0.1*rnorm(n))
  cold <- sparsenal(x,y,penalty="lasso",nlambda=40,control = list(sieve=TRUE), tol=1e-8)
  warm <- sparsenal(x,y,penalty="lasso",nlambda=40,control = list(sieve=TRUE, warm_beta = cold$beta), tol=1e-8)
  expect_equal(dim(warm$beta), dim(cold$beta))
  expect_lt(max(abs(cold$beta - warm$beta)), 1e-6)
  D <- methods::as(Matrix::bandSparse(p-1,p,k=c(0,1),diag=list(rep(-1,p-1),rep(1,p-1))),"dgCMatrix")
  cg <- sparsenal(x,y,penalty="genlasso",D=D,nlambda=40,control = list(sieve=TRUE), tol=1e-8)
  wg <- sparsenal(x,y,penalty="genlasso",D=D,nlambda=40,control = list(sieve=TRUE, warm_beta=cg$beta), tol=1e-8)
  expect_lt(max(abs(cg$beta - wg$beta)), 1e-6)
})
test_that("warm_beta = NULL is byte-identical (inert): all branches unchanged", {
  set.seed(22); n<-200; p<-300
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-8)]<-0
  y<-rbinom(n,1,plogis(as.numeric(x%*%b)*0.3))
  a  <- sparsenal(x,y,penalty="lasso",family=binomial(),nlambda=30,control = list(sieve=TRUE))
  an <- sparsenal(x,y,penalty="lasso",family=binomial(),nlambda=30,control = list(sieve=TRUE, warm_beta=NULL))
  expect_identical(a$beta, an$beta)
  # warm-started GLM path agrees to solver tolerance with the cold path. Pin
  # glm_method = "irls" here: the byte-tight (~1e-6) warm-vs-cold reproduction
  # is a property of the exact inner solve. The default "direct" is inexact by
  # design, so its warm/cold paths land on two in-tolerance KKT points that
  # differ by ~2e-4 in the wide regime (both valid). Direct warm/cold agreement
  # is exercised via the GLM CV warm-start tests.
  ai <- sparsenal(x,y,penalty="lasso",family=binomial(),nlambda=30,control = list(sieve=TRUE, glm_method="irls"))
  b2 <- sparsenal(x,y,penalty="lasso",family=binomial(),nlambda=30,control = list(sieve=TRUE, warm_beta=ai$beta, glm_method="irls"))
  expect_lt(max(abs(ai$beta-b2$beta)), 1e-5)
  # gaussian lasso NULL byte-inert
  yg <- as.numeric(x%*%b+0.1*rnorm(n))
  g  <- sparsenal(x,yg,penalty="lasso",nlambda=30,control = list(sieve=TRUE))
  gn <- sparsenal(x,yg,penalty="lasso",nlambda=30,control = list(sieve=TRUE, warm_beta=NULL))
  expect_identical(g$beta, gn$beta)
})
