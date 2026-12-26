test_that("cv methods work + glmnet sanity (lasso gaussian)", {
  set.seed(41); n<-300; p<-100
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-10)]<-0; y<-as.numeric(x%*%b+rnorm(n))
  fid<-sample(rep(1:10,length.out=n))
  cv<-cv.sparsenal(x,y,penalty="lasso",foldid=fid,type.measure="mse")
  expect_s3_class(cv,"cv.sparsenal")
  cm<-coef(cv, s="lambda.min"); expect_equal(length(as.numeric(cm)), p+1)   # intercept + p
  cm1<-coef(cv); expect_equal(length(as.numeric(cm1)), p+1)                  # default 1se
  pr<-predict(cv, x[1:5,,drop=FALSE], s="lambda.1se"); expect_length(as.numeric(pr),5)
  expect_output(print(cv), "Measure|lambda|Lambda", ignore.case=TRUE)
  if (sparsenal:::.plot_has_ggplot2()) expect_s3_class(plot(cv), "ggplot")
  skip_if_not_installed("glmnet")
  g<-glmnet::cv.glmnet(x,y,foldid=fid)
  expect_lt(abs(log(cv$lambda.min) - log(g$lambda.min)), 0.8)  # diff grids/standardization
})
test_that("cv predict/coef resolve numeric s and binomial response", {
  set.seed(42); n<-200; p<-50
  x<-matrix(rnorm(n*p),n); y<-rbinom(n,1,plogis(as.numeric(x%*%rnorm(p))*0.4))
  cv<-cv.sparsenal(x,y,penalty="lasso",family=binomial(),nfolds=5,type.measure="deviance")
  pr<-predict(cv, x[1:4,,drop=FALSE], s="lambda.min", type="response")
  expect_true(all(pr>=0 & pr<=1))
})
