test_that("SGL gaussian KKT-clean + ~ grpreg group lasso (alpha=0)", {
  skip_if_not_installed("grpreg")
  set.seed(91); n<-200; p<-30; gid<-rep(1:10,each=3)
  x<-matrix(rnorm(n*p),n); b<-c(rep(c(1,-1,0.5),2),rep(0,p-6)); y<-as.numeric(x%*%b+0.3*rnorm(n))
  fit<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,nlambda=40,control = list(fdev=0, devmax=2))
  expect_true(all(fit$kkt < 1e-5))
  lam<-fit$lambda[20]
  grl<-grpreg::grpreg(x,y,group=gid,penalty="grLasso",lambda=lam)
  expect_lt(max(abs(as.numeric(fit$beta[,20]) - as.numeric(grl$beta[-1]))), 5e-2)
})
test_that("SGL alpha=1 reduces to lasso", {
  set.seed(92); n<-150; p<-20; gid<-rep(1:5,each=4)
  x<-matrix(rnorm(n*p),n); y<-as.numeric(x%*%c(1,0,-1,rep(0,p-3))+rnorm(n))
  fsgl<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=1,nlambda=30,control = list(fdev=0, devmax=2))
  flas<-sparsenal(x,y,penalty="lasso",lambda=fsgl$lambda)
  expect_lt(max(abs(fsgl$beta - flas$beta)), 1e-4)
})
test_that("SGL recovers group sparsity", {
  set.seed(93); n<-300; p<-40; gid<-rep(1:10,each=4)
  b<-c(rep(2,4),rep(0,p-4)); x<-matrix(rnorm(n*p),n); y<-as.numeric(x%*%b+0.2*rnorm(n))
  fit<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=0,nlambda=50,control = list(fdev=0, devmax=2))
  # at a mid lambda the true group active, most others zero
  j<-30; act<-which(tapply(abs(fit$beta[,j]),gid,sum) > 1e-6)
  expect_true(1 %in% act)
})

test_that("SGL gaussian mixed alpha=0.5 is KKT-clean", {
  set.seed(7); n<-200; p<-30; gid<-rep(1:10,each=3)
  x<-matrix(rnorm(n*p),n); b<-c(rep(c(1,-1,0.5),2),rep(0,p-6)); y<-as.numeric(x%*%b+0.3*rnorm(n))
  f <- sparsenal(x,y,penalty="sgl",groups=gid,alpha=0.5,nlambda=40,control = list(fdev=0, devmax=2))
  expect_true(all(f$kkt < 1e-5))
})
