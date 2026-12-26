test_that("GLM-SGL binomial + poisson run and are KKT-clean", {
  set.seed(94); n<-250; p<-30; gid<-rep(1:10,each=3)
  x<-matrix(rnorm(n*p),n); b<-c(rep(c(0.8,-0.8,0.4),2),rep(0,p-6))
  for (fam in list(binomial(), poisson())) {
    eta <- as.numeric(x%*%b)*0.4
    y <- if (fam$family=="binomial") rbinom(n,1,plogis(eta)) else rpois(n, exp(pmin(eta,4)))
    for (a in c(0, 0.5)) {
      # the whole sequence (the deviance rules can end the path earlier)
      fit <- sparsenal(x,y,penalty="sgl",groups=gid,alpha=a,family=fam,nlambda=30,control = list(fdev=0, devmax=2))
      expect_true(all(is.finite(fit$kkt)))
      expect_true(all(fit$kkt < 1e-3))          # GLM relative KKT
      expect_equal(ncol(fit$beta), 30L)
    }
  }
})
test_that("GLM-SGL alpha=1 ~ GLM lasso (binomial)", {
  set.seed(95); n<-300; p<-20; gid<-rep(1:5,each=4)
  x<-matrix(rnorm(n*p),n); y<-rbinom(n,1,plogis(as.numeric(x%*%c(1,0,-1,rep(0,p-3)))*0.4))
  fsgl<-sparsenal(x,y,penalty="sgl",groups=gid,alpha=1,family=binomial(),nlambda=25,control = list(fdev=0, devmax=2))
  flas<-sparsenal(x,y,penalty="lasso",family=binomial(),lambda=fsgl$lambda)
  expect_lt(max(abs(fsgl$beta - flas$beta)), 5e-3)
})
