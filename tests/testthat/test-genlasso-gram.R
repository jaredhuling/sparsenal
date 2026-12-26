test_that('guarded generalized-lasso Grams retain the original primal/dual problem', {
  set.seed(261012830)
  A <- matrix(rnorm(9*25),9,25); b <- rnorm(9); D <- fusion_matrix_1d(25)
  for(gamma in c(0,.25)) {
    direct <- genlasso_solve_one_probe_cpp(A,b,D,.7,gamma,1e-8,400L,100L,FALSE)
    guarded <- genlasso_solve_one_probe_cpp(A,b,D,.7,gamma,1e-8,400L,100L,TRUE)
    expect_lt(direct$kkt,1e-8);expect_lt(guarded$kkt,1e-8)
    expect_equal(as.numeric(guarded$beta),as.numeric(direct$beta),tolerance=1e-6)
    beta <- as.numeric(guarded$beta);dual <- as.numeric(guarded$dual)
    z1 <- dual[seq_len(ncol(A))];z2 <- dual[ncol(A)+seq_len(nrow(D))]
    grad <- as.numeric(crossprod(A,A%*%beta-b));db <- as.numeric(D%*%beta)
    soft <- function(v,t)sign(v)*pmax(abs(v)-t,0)
    independent <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2))))/
      (1+max(abs(beta))+max(abs(crossprod(A,b)))),
      max(abs(beta-soft(beta+z1,.7*gamma)))/(1+max(abs(beta))),
      max(abs(db-soft(db+z2,.7)))/(1+max(abs(db))),
      max(0,abs(z1)-.7*gamma)/(1+.7*gamma),max(0,abs(z2)-.7)/(1+.7))
    expect_lt(abs(guarded$kkt-independent),1e-12)
    if(gamma==0)expect_equal(sum(guarded$diagnostics$genlasso_gram_complement),0)
  }
})

test_that('subtraction cancellation rebuilds the original active Gram', {
  u <- c(1,-1,0,0)
  A <- cbind(matrix(rep(u,11),4,11),rep(1e12,4))
  D <- Matrix::sparseMatrix(i=integer(),j=integer(),x=numeric(),dims=c(0L,12L))
  direct <- genlasso_solve_one_probe_cpp(A,u,D,.5,1,1e-7,200L,100L,FALSE)
  guarded <- genlasso_solve_one_probe_cpp(A,u,D,.5,1,1e-7,200L,100L,TRUE)
  expect_gt(guarded$diagnostics$genlasso_gram_guard_fallback,0)
  expect_equal(guarded$beta,direct$beta,tolerance=1e-12)
  expect_equal(guarded$kkt,direct$kkt,tolerance=1e-12)
  expect_lt(guarded$kkt,1e-7)
})

test_that('weighted GLM refreshes use current generalized-lasso geometry', {
  set.seed(261012831);n <- 60;p <- 140
  X <- matrix(rnorm(n*p),n,p);eta <- .2+.3*X[,1]-.2*X[,2]
  offset <- .1*sin(seq_len(n));weights <- seq(.5,1.5,length.out=n)
  D <- trendfilter_matrix(p,2)
  for(family in c('gaussian','binomial','poisson')) {
    y <- switch(family,gaussian=eta+rnorm(n),binomial=rbinom(n,1,plogis(eta+offset)),
      poisson=rpois(n,exp(eta+offset)))
    args <- list(x=X,y=y,family=family,penalty='genlasso',D=D,gamma=.25,
      lambda=c(12,4,1),tol=1e-7,sieve=FALSE,fdev=0,devmax=1)
    if(family!='gaussian')args <- c(args,list(weights=weights,offset=offset))
    f <- do.call(sparsenal,exported_args(args))
    expect_true(all(f$certified));expect_lte(max(f$kkt),1e-7)
    expect_gt(sum(f$diagnostics$genlasso_gram_complement),0)
    expect_true(all(is.finite(predict(f,X,type='response',
      newoffset=if(family=='gaussian')NULL else offset))))
  }
})
