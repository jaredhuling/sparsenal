gaussian_cd_fixture <- function() {
  set.seed(26101171)
  X <- as(Matrix::rsparsematrix(600,100,density=.025),"dgCMatrix")
  y <- 1.2+as.numeric(X%*%c(2,-1.5,.8,rep(0,97)))+rnorm(nrow(X),sd=.35)
  list(x=X,y=y)
}
gaussian_cd_raw_check <- function(f,X,y) {
  u <- f$beta*f$fit_spec$scale
  r <- sweep(as.matrix(X%*%f$beta),2,f$a0,"+")-y
  g <- (as.matrix(Matrix::crossprod(X,r))-outer(f$fit_spec$center,colSums(r)))/
    (nrow(X)*f$fit_spec$scale)
  pf <- f$penalty.factor
  if(is.null(pf))pf<-rep(1,ncol(X))
  v <- u-g
  prox <- sign(v)*pmax(abs(v)-outer(pf,f$lambda),0)
  norm <- function(z)sqrt(colSums(z^2))
  residual <- norm(u-prox)/(1+norm(u)+norm(r)/sqrt(nrow(X)))
  expect_true(all(residual<=f$tol))
  expect_lt(max(abs(f$kkt-residual)),1e-10)
  expect_equal(f$deviance,colSums(r^2),tolerance=1e-10)
  finite <- is.finite(pf)
  objective <- colMeans(r^2)/2+f$lambda*colSums(abs(u[finite,,drop=FALSE])*pf[finite])
  expect_equal(f$objective,objective,tolerance=1e-10)
}
gaussian_cd_with_test_env <- function(code) {
  old<-Sys.getenv(c("SSNAL_GLM_AA","SSNAL_GLM_CD_COV"),unset=NA_character_)
  on.exit({
    for(key in names(old)) {
      if(is.na(old[[key]]))Sys.unsetenv(key)
      else do.call(Sys.setenv,as.list(old[key]))
    }
  })
  Sys.setenv(SSNAL_GLM_AA="0",SSNAL_GLM_CD_COV="0")
  force(code)
}

test_that("automatic sparse Gaussian CD preserves original metrics and opt-outs", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  d<-gaussian_cd_fixture()
  for(std in c(TRUE,FALSE)) {
    f<-sparsenal(d$x,d$y,lambda=c(.08,.03,.008),standardize=std,tol=1e-7)
    expect_true(all(f$certified))
    expect_true(!is.null(f$solver_trial))
    expect_lte(f$solver_trial$sweeps,ncol(d$x)+3L*f$solver_trial$points_attempted)
    if(isTRUE(f$solver_trial$accepted))
      expect_true(all(grepl("coordinate-descent",f$solver_route)))
    gaussian_cd_raw_check(f,d$x,d$y)
    for(extra in list(list(sieve=FALSE),list(solver="direct"),list(solver="cg"),
                      list(control=list(max_outer=200L)),list(sigma_max=1e6))) {
      ref<-do.call(sparsenal,exported_args(c(list(x=d$x,y=d$y,lambda=f$lambda,standardize=std,tol=1e-7),extra)))
      expect_false(any(grepl("coordinate-descent",ref$solver_route)))
      expect_equal(f$objective,ref$objective,tolerance=1e-7)
    }
  }
  dense_csc<-as(Matrix::Matrix(as.matrix(d$x)+.2,sparse=TRUE),"dgCMatrix")
  f<-sparsenal(dense_csc,d$y,lambda=.03,tol=1e-7)
  expect_false(any(grepl("coordinate-descent",f$solver_route)))
})

test_that("CD factors and generated heads preserve unpenalized and excluded coordinates", {
  d<-gaussian_cd_fixture();pf<-rep(1,ncol(d$x));pf[1:2]<-0;pf[3]<-Inf
  for(std in c(TRUE,FALSE)) {
    f<-sparsenal(d$x,d$y,penalty.factor=pf,standardize=std,
      nlambda=10,lambda.min.ratio=.03,tol=1e-7,control = list(fdev=0, devmax=2),dfmax=-1)
    expect_true(all(f$certified));expect_true(all(f$beta[3,]==0))
    gaussian_cd_raw_check(f,d$x,d$y)
  }
})

test_that("failed CD attempts return the unchanged SSNAL fallback and retain work", {
  d<-gaussian_cd_fixture()
  s<-sparsenal:::.sparse_standardize_inputs(d$x,d$y,TRUE,rep(1,nrow(d$x)))
  a<-list(X=d$x,b=(d$y-mean(d$y))/sqrt(nrow(d$x)),lambda=c(.03,.01),
    sigma_init=1,solver_code=0L,tol=1e-7,center=s$center,scale=s$scale,
    fdev=0,devmax=2,dfmax=-1,pmax=-1)
  ref<-do.call(sparsenal:::sparse_ssnal_solve_path_cpp,a)
  f<-do.call(sparsenal:::sparse_ssnal_solve_path_cpp,c(a,list(allow_cd=TRUE,cd_max_sweeps=1L)))
  expect_false(f$cd_accepted);expect_true(f$cd_attempted)
  expect_equal(f$beta,ref$beta,tolerance=0)
  expect_equal(f$kkt,ref$kkt,tolerance=0)
  expect_gt(sum(f$diagnostics$cd_sweeps),0)
  expect_equal(sum(f$attempted_diagnostics$cd_path_rejected),1)
  expect_equal(f$deviance,ref$deviance,tolerance=0)
})

test_that("whole-path CD trial bounds early work and preserves long easy paths", gaussian_cd_with_test_env({
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(26101217)
  n<-300L;p<-20L;rows<-sample.int(n,60L);z<-rnorm(60)
  X<-Matrix::sparseMatrix(i=rep(rows,2),j=rep(1:2,each=60L),
    x=c(z,z+.001*rnorm(60)),dims=c(n,p))
  # Equal positive coefficients in population-standardized coordinates prevent
  # the correlated pair from collapsing to an easy one-coordinate solution.
  raw<-as.matrix(X[,1:2]);scale<-sqrt(colMeans(sweep(raw,2,colMeans(raw))^2))
  y<-as.numeric(raw[,1]/scale[1]+raw[,2]/scale[2])
  s<-sparsenal:::.sparse_standardize_inputs(X,y,TRUE,rep(1,n))
  a<-list(X=as(X,"dgCMatrix"),b=(y-mean(y))/sqrt(n),lambda=rep(.01,30L),
    sigma_init=1,solver_code=0L,tol=1e-7,center=s$center,scale=s$scale,
    fdev=0,devmax=2,dfmax=-1,pmax=-1)
  ref<-do.call(sparsenal:::sparse_ssnal_solve_path_cpp,a)
  f<-do.call(sparsenal:::sparse_ssnal_solve_path_cpp,c(a,list(allow_cd=TRUE)))
  expect_true(f$cd_attempted);expect_false(f$cd_accepted)
  expect_lte(f$cd_path_sweeps,p+3L*f$cd_path_points_attempted)
  expect_equal(sum(f$attempted_diagnostics$cd_sweeps),f$cd_path_sweeps)
  expect_equal(f$beta,ref$beta,tolerance=0)
  expect_equal(f$kkt,ref$kkt,tolerance=0)

  d<-gaussian_cd_fixture()
  g<-sparsenal(d$x,d$y,lambda=rep(.03,80L),tol=1e-7,
    control = list(fdev=0, devmax=2),dfmax=-1,pmax=-1)
  expect_true(all(g$certified))
  expect_true(all(grepl("coordinate-descent",g$solver_route)))
  expect_equal(ncol(g$beta),80L)
  gaussian_cd_raw_check(g,d$x,d$y)
  Sys.setenv(SSNAL_GLM_CD_COV="1")
  h<-sparsenal(d$x,d$y,lambda=.03,tol=1e-7)
  expect_false(any(grepl("coordinate-descent",h$solver_route)))
  expect_equal(h$objective,g$objective[1],tolerance=1e-7)
}))

test_that("raw objective evaluation does not reuse RSS for modified deviance", {
  d<-gaussian_cd_fixture();family<-gaussian()
  family$dev.resids<-function(y,mu,wt)2*wt*(y-mu)^2
  f<-sparsenal(d$x,d$y,lambda=c(.04,.01),tol=1e-7)
  spec<-f$fit_spec;spec$family<-family
  metrics<-sparsenal:::.fit_objectives(f,spec,list(x=d$x,y=d$y),
    native=list(metric_contract="gaussian-rss",deviance=f$deviance))
  r<-sweep(as.matrix(d$x%*%f$beta),2,f$a0,"+")-d$y
  expect_equal(metrics$deviance,2*colSums(r^2),tolerance=1e-10)
  expect_equal(metrics$loss,colMeans(r^2),tolerance=1e-10)
})
