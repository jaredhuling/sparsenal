test_that("Poisson held-out deviance independently evaluates every path column", {
  y <- c(0,1,4,0,2)
  mu <- cbind(c(.4,1,3,.1,2),c(2,.2,6,1,.5),c(.1,3,1,.8,4))
  for (w in list(rep(1,5),c(0,.5,2,1,3))) {
    expected <- vapply(seq_len(ncol(mu)),function(j)
      sum(poisson()$dev.resids(y,mu[,j],w))/sum(w),numeric(1))
    actual <- cv_measure(y,mu,poisson(),"deviance",weights=w)
    expect_equal(actual,expected,tolerance=1e-12)
    expect_gt(diff(range(actual)),.1)
  }
})

test_that("Poisson CV curve matches independent out-of-fold predictions", {
  set.seed(907104)
  n <- 50;p <- 6;X <- matrix(rnorm(n*p),n,p)
  y <- rpois(n,exp(.3+.4*X[,1]-.3*X[,3]));fold <- sample(rep(1:3,length.out=n))
  lambda <- c(.3,.15,.05,.01)
  f <- cv.sparsenal(X,y,family=poisson(),lambda=lambda,foldid=fold,
    parallel=FALSE,tol=1e-8)
  predictions <- matrix(NA_real_,n,length(lambda))
  for (k in 1:3) {
    train <- fold!=k;test <- !train
    ff <- sparsenal(X[train,,drop=FALSE],y[train],family=poisson(),
      lambda=lambda,tol=1e-8,control = list(fdev=0, devmax=2),dfmax=-1)
    predictions[test,] <- predict(ff,X[test,,drop=FALSE],type="response")
  }
  expected <- vapply(seq_along(lambda),function(j)
    mean(poisson()$dev.resids(y,predictions[,j],rep(1,n))),numeric(1))
  expect_equal(f$cvm,expected,tolerance=1e-10)
  expect_equal(f$lambda.min,lambda[which.min(expected)])
})
