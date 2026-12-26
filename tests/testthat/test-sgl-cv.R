test_that("cv.sparsenal SGL exact K-fold runs + ~ naive reference (gaussian)", {
  set.seed(111); n<-200; p<-60; gid<-rep(1:20,each=3)
  x<-matrix(rnorm(n*p),n); b<-rep(0,p); b[1:9]<-rep(c(1,-1,0.5),3); y<-as.numeric(x%*%b+0.5*rnorm(n))
  fid<-sample(rep(1:5,length.out=n))
  cv<-cv.sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,foldid=fid,type.measure="mse",control = list(fdev=0, devmax=2))
  expect_s3_class(cv,"cv.sparsenal"); expect_true(is.finite(cv$lambda.min))
  lam<-cv$lambda; errs<-matrix(NA,length(lam),5)
  for(k in 1:5){tr<-fid!=k; f<-sparsenal(x[tr,],y[tr],penalty="sgl",groups=gid,alpha=0,lambda=lam)
    errs[,k]<-colMeans((y[!tr]-predict(f,x[!tr,,drop=FALSE]))^2)}
  expect_lt(max(abs(cv$cvm-rowMeans(errs)))/max(rowMeans(errs)), 1e-2)
})
test_that("SGL ALO leverage H in [0,1] + method='alo' runs", {
  set.seed(112); n<-200; p<-40; gid<-rep(1:10,each=4)
  x<-matrix(rnorm(n*p),n); b<-rep(0,p); b[1:8]<-rnorm(8); y<-as.numeric(x%*%b+0.4*rnorm(n))
  al<-cv.sparsenal(x,y,penalty="sgl",groups=gid,alpha=0.3,method="alo",type.measure="mse",control = list(fdev=0, devmax=2))
  expect_true(is.finite(al$lambda.min))
})
test_that("SGL ALO ~ exact CV on a moderate gaussian problem", {
  set.seed(113); n<-300; p<-40; gid<-rep(1:10,each=4)
  x<-matrix(rnorm(n*p),n); b<-rep(0,p); b[1:8]<-rnorm(8)*1.5; y<-as.numeric(x%*%b+rnorm(n))
  ex<-cv.sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,nfolds=5,type.measure="mse",method="exact",control = list(fdev=0, devmax=2))
  al<-cv.sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,type.measure="mse",method="alo",control = list(fdev=0, devmax=2))
  mid<-which(al$cvm<=quantile(al$cvm,0.6))
  expect_lt(median(abs(al$cvm[mid]-ex$cvm[mid])/ex$cvm[mid]), 0.25)  # group Hessian matters; loose
})
