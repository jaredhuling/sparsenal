a02_fixture <- function(family, sparse=FALSE) {
  set.seed(12102941)
  x <- matrix(rnorm(180*12),180,12)
  if(sparse) {x[abs(x)<1.1]<-0;x<-methods::as(x,'dgCMatrix')}
  w<-sample(c(0,1,2,3),180,TRUE);off<-runif(180,-.3,.3)
  eta<-.2+as.numeric(x[,1:3]%*%c(.25,-.15,.2))+off
  y<-if(family$family=='binomial')rbinom(180,1,family$linkinv(eta))else rpois(180,family$linkinv(eta))
  list(x=x,y=y,w=w,off=off,family=family)
}
a02_raw_deviance <- function(f,d) {
  weights<-d$w*length(d$y)/sum(d$w);keep<-weights>0
  vapply(seq_along(f$lambda),function(j) {
    eta<-as.numeric(d$x%*%f$beta[,j])+f$a0[j]+d$off
    sum(d$family$dev.resids(d$y[keep],d$family$linkinv(eta)[keep],weights[keep]))
  },numeric(1))
}
test_that('GLM deviance reuse agrees with independent raw weighted evaluation', {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  for(family in list(binomial(),poisson())) for(sparse in c(FALSE,TRUE))
    for(sieve in c(FALSE,TRUE)) for(method in c('cd','direct','irls')) {
      d<-a02_fixture(family,sparse)
      f<-sparsenal(d$x,d$y,family=family,weights=d$w,offset=d$off,
        lambda=c(.15,.08,.04),tol=1e-7,control = list(sieve=sieve, glm_method=method))
      dev<-a02_raw_deviance(f,d)
      expect_true(all(f$certified))
      expect_equal(f$deviance,dev,tolerance=1e-10)
      expect_equal(f$loss,dev/(2*length(d$y)),tolerance=1e-10)
      expect_equal(f$objective,f$loss+f$lambda*colSums(abs(f$beta*f$fit_spec$scale)),tolerance=1e-10)
    }
})
test_that('native GLM metrics require family and finite path contracts', {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  d<-a02_fixture(binomial());f<-sparsenal(d$x,d$y,family=d$family,
    weights=d$w,offset=d$off,lambda=c(.15,.08,.04),tol=1e-7)
  native<-list(metric_contract='glm-deviance',metric_family_code=3L,dev=f$deviance)
  evaluate<-function(spec=f$fit_spec,native0=native)
    sparsenal:::.fit_objectives(f,spec,list(x=d$x,y=d$y),native=native0)
  reference<-a02_raw_deviance(f,d)
  for(bad in list(list(metric_contract='unreported',metric_family_code=3L,dev=rep(999,3)),
      list(metric_contract='glm-deviance',metric_family_code=7L,dev=rep(999,3)),
      list(metric_contract='glm-deviance',metric_family_code=3L,dev=c(Inf,1,1)),
      list(metric_contract='glm-deviance',metric_family_code=3L,dev=c(-1,1,1)),
      list(metric_contract='glm-deviance',metric_family_code=3L,dev=c(1,1))))
    expect_equal(evaluate(native0=bad)$deviance,reference,tolerance=1e-10)
  spec<-f$fit_spec
  spec$family$dev.resids<-function(y,mu,wt)2*stats::binomial()$dev.resids(y,mu,wt)
  expect_equal(evaluate(spec)$deviance,2*reference,tolerance=1e-10)
  spec<-f$fit_spec
  env<-new.env(parent=environment(spec$family$dev.resids))
  env$.Call<-function(...)2*base::.Call(...)
  environment(spec$family$dev.resids)<-env
  expect_equal(evaluate(spec)$deviance,2*reference,tolerance=1e-10)
})
test_that('a held-out outcome change cannot alter its training-fold state', {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  for(family in list(binomial(),poisson())) {
    d<-a02_fixture(family,TRUE);fold<-rep(1:3,length.out=length(d$y))
    args<-list(x=d$x,y=d$y,family=family,weights=d$w,offset=d$off,
      lambda=c(.15,.08,.04),foldid=fold,tol=1e-7)
    original<-do.call(cv.sparsenal,args)
    args$y[fold==1]<-if(family$family=='binomial')1-args$y[fold==1]else args$y[fold==1]+2
    changed<-do.call(cv.sparsenal,args)
    expect_identical(original$fold_diagnostics$paths[[1]],changed$fold_diagnostics$paths[[1]])
    expect_identical(original$fold_diagnostics$specifications[[1]]$resolved,
      changed$fold_diagnostics$specifications[[1]]$resolved)
  }
})
