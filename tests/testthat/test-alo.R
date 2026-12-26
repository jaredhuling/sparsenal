test_that("method='alo' returns a valid cv object and ~ exact K-fold (gaussian, moderate)", {
  set.seed(61); n<-300; p<-60
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-10)]<-0; y<-as.numeric(x%*%b+rnorm(n))
  ex <- cv.sparsenal(x,y,penalty="lasso",nfolds=5,type.measure="mse",method="exact")
  al <- cv.sparsenal(x,y,penalty="lasso",type.measure="mse",method="alo")
  expect_s3_class(al,"cv.sparsenal"); expect_length(al$cvm, length(al$lambda))
  # ALO tracks exact CV over the mid-path (where leverage is well-behaved)
  mid <- which(al$cvm <= quantile(al$cvm,0.6))
  expect_lt(median(abs(al$cvm[mid]-ex$cvm[mid])/ex$cvm[mid]), 0.2)
})
test_that("method='alo' binomial runs", {
  set.seed(62); n<-300; p<-40
  x<-matrix(rnorm(n*p),n); y<-rbinom(n,1,plogis(as.numeric(x%*%rnorm(p))*0.4))
  al <- cv.sparsenal(x,y,penalty="lasso",family=binomial(),type.measure="deviance",method="alo")
  expect_true(is.finite(al$lambda.min))
})
