test_that("cv.sparsenal exact ~ naive K-fold reference (same foldid), lasso gaussian", {
  set.seed(31); n<-200; p<-120
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-8)]<-0; y<-as.numeric(x%*%b+0.5*rnorm(n))
  fid <- sample(rep(1:5,length.out=n))
  cv <- cv.sparsenal(x,y,penalty="lasso",foldid=fid,type.measure="mse")
  lam <- cv$lambda; errs <- matrix(NA,length(lam),5)
  for (k in 1:5) {
    tr <- fid!=k; fit <- sparsenal(x[tr,],y[tr],penalty="lasso",lambda=lam)
    pr <- predict(fit, x[!tr,,drop=FALSE]); errs[,k] <- colMeans((y[!tr]-pr)^2)
  }
  ref <- rowMeans(errs)
  # warm-started folds match cold reference to solver-tolerance scale (NOT byte-identical)
  expect_lt(max(abs(cv$cvm - ref)) / max(ref), 1e-3)
  expect_true(cv$lambda.min %in% lam && cv$lambda.1se %in% lam)
  expect_true(cv$lambda.1se >= cv$lambda.min)
})
test_that("cv.sparsenal binomial deviance + class run and select", {
  set.seed(32); n<-200; p<-60
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-6)]<-0
  y<-rbinom(n,1,plogis(as.numeric(x%*%b)*0.5))
  cv <- cv.sparsenal(x,y,penalty="lasso",family=binomial(),nfolds=5,type.measure="deviance")
  expect_s3_class(cv,"cv.sparsenal"); expect_length(cv$cvm, length(cv$lambda))
  cvc <- cv.sparsenal(x,y,penalty="lasso",family=binomial(),nfolds=5,type.measure="class")
  expect_true(all(cvc$cvm >= 0 & cvc$cvm <= 1))
})
test_that("parallel CV == serial CV (identical results), same foldid", {
  set.seed(1); n<-200; p<-60; x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-8)]<-0
  y<-as.numeric(x%*%b+0.5*rnorm(n)); fid<-sample(rep(1:5,length.out=n))
  cs <- cv.sparsenal(x,y,penalty="lasso",foldid=fid,parallel=FALSE)
  cp <- cv.sparsenal(x,y,penalty="lasso",foldid=fid,parallel=TRUE)
  expect_equal(cs$cvm, cp$cvm, tolerance=1e-10)
  expect_equal(cs$cvsd, cp$cvsd, tolerance=1e-10)
  expect_identical(cs$lambda.min, cp$lambda.min)
  expect_identical(cs$lambda.1se, cp$lambda.1se)
})
test_that("cv.sparsenal genlasso gaussian runs + selects", {
  set.seed(33); n<-120; p<-80
  D<-methods::as(Matrix::bandSparse(p-1,p,k=c(0,1),diag=list(rep(-1,p-1),rep(1,p-1))),"dgCMatrix")
  x<-matrix(rnorm(n*p),n); y<-as.numeric(x%*%rep(c(0,1,-1,2),each=p/4)+0.3*rnorm(n))
  cv <- cv.sparsenal(x,y,penalty="genlasso",D=D,nfolds=5,type.measure="mse")
  expect_true(is.finite(cv$lambda.min))
})
