test_that("all fitting routes expose model settings and numerical eligibility", {
  set.seed(1906)
  x <- matrix(rnorm(60*6),60,6); y <- x[,1]+rnorm(60)
  for (penalty in c("lasso","sgl","genlasso","genmcp","groupfused","mcp","ssl","twin.b")) {
    args <- list(x=x,y=y,penalty=penalty,nlambda=3)
    if (penalty=="sgl") args$groups <- rep(1:3,each=2)
    if (penalty %in% c("genlasso","genmcp","groupfused")) args$D <- fusion_matrix_1d(6)
    if (penalty=="groupfused") args$d.groups <- 1:5
    fit <- suppressWarnings(do.call(sparsenal,args))
    expect_length(fit$converged,length(fit$lambda))
    expect_equal(fit$certified,fit$converged & fit$certificate_valid)
    expect_identical(fit$fit_spec$family$link,"identity")
    expect_identical(fit$residual_type, if (penalty %in%
      c("genmcp","mcp","ssl","twin.b")) "stationarity" else "optimality")
    expect_equal(fit$fit_spec$scale,if (fit$standardize)
      sqrt(colMeans(sweep(x,2,colMeans(x))^2)) else rep(1,6))
  }
})

test_that("convex penalties do not imply global optimality for nonconvex losses", {
  set.seed(1916)
  x <- matrix(rnorm(60*3),60,3)
  y <- exp(.2*x[,1]+rnorm(60,sd=.1))
  for (fam in list(gaussian(link="log"),Gamma(link="identity"))) {
    fit <- suppressWarnings(sparsenal(x,y,family=fam,lambda=.1))
    expect_identical(fit$residual_type,"stationarity")
  }
})

test_that("CV refuses original-objective budget exhaustion", {
  set.seed(901)
  n <- 70; p <- 10; x <- matrix(rnorm(n*p),n,p)
  y <- drop(x %*% c(0,0,1.5,1.5,1.5,-1,-1,.5,.5,0)+rnorm(n,sd=.4))
  expect_error(suppressWarnings(cv.sparsenal(x,y,penalty="genmcp",
    D=fusion_matrix_1d(p),gamma=3,lambda=c(80,45,25),control = list(max_lla=1),
    nfolds=3,parallel=FALSE)),"No lambda is certified")
})

test_that("CV retains fold diagnostics and ranks only eligible path values", {
  full <- list(df=c(0,1,2),certified=c(TRUE,FALSE,TRUE))
  cv <- .cv_build(c(3,2,1),c(2,.01,1),c(.1,.01,.1),full,"mse","exact",NULL)
  expect_equal(cv$lambda.min,1)
  expect_true(is.na(cv$cvm[2]))
  expect_identical(cv$eligible,c(TRUE,FALSE,TRUE))
  set.seed(1956)
  x <- matrix(rnorm(45*5),45,5); y <- x[,1]+rnorm(45)
  cv <- cv.sparsenal(x,y,lambda=.3,nfolds=3,parallel=FALSE)
  expect_equal(dim(cv$fold_diagnostics$kkt),c(1L,3L))
  expect_true(all(cv$fold_diagnostics$certified))
})

test_that("cyclic group fusion uses its full KKT certificate in CV", {
  set.seed(1966)
  x <- matrix(rnorm(50*3),50,3); y <- x[,1]+rnorm(50)
  D <- rbind(c(1,-1,0),c(0,1,-1),c(-1,0,1))
  fit <- suppressWarnings(sparsenal(x,y,penalty="groupfused",D=D,
                                    d.groups=1:3,lambda=2))
  expect_true(all(fit$certificate_valid))
  expect_true(all(fit$certified))
  expect_lt(max(fit$kkt_complementarity),fit$tol)
  cv <- cv.sparsenal(x,y,penalty="groupfused",D=D,
    d.groups=1:3,lambda=2,nfolds=3,parallel=FALSE)
  expect_true(all(cv$eligible))
  expect_true(all(cv$fold_diagnostics$certified))
})

test_that("inference exposes nuisance assumptions even for empty selections", {
  set.seed(1976)
  x <- matrix(rnorm(50*5),50,5); y <- rnorm(50)
  known <- split_infer(x,y,sigma=1,active=integer(),seed=1)
  plugin <- split_infer(x,y,active=integer(),seed=1,nfolds=3,nlambda=5,parallel=FALSE)
  expect_identical(known$validity,"conditional Gaussian")
  expect_identical(plugin$validity,"approximate plug-in")
  expect_match(plugin$split_independence,"not guaranteed")
  fixed <- lasso_infer(x,y,lambda=100,sigma=1)
  expect_identical(fixed$validity,"conditional Gaussian")
})

test_that("inflating working Gaussian noise does not restore selector independence", {
  # Analytic conditional Gaussian counterexample, without Monte Carlo noise.
  # U=Y+W and V=Y-W, Y~N(0,1), W~N(0,4): Corr(U,V)=-3/5.
  # Selecting only U>8 induces a negative inference mean even though the null
  # target is zero and the interval uses the inflated working standard error.
  limit <- qnorm(.975)*sqrt(8)
  variance <- 5-9/5
  joint <- integrate(function(u) {
    mean <- -3*u/5
    (pnorm((limit-mean)/sqrt(variance))-pnorm((-limit-mean)/sqrt(variance)))*
      dnorm(u,sd=sqrt(5))
  },8,Inf)$value
  conditional <- joint/pnorm(8,sd=sqrt(5),lower.tail=FALSE)
  expect_lt(conditional,.8)
})
