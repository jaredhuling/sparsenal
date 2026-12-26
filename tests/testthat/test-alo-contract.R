test_that("ALO uses observed loss derivatives for each supported link", {
  cases <- list(
    list(f=gaussian("log"),eta=c(.2,.4),y=c(1.8,1)),
    list(f=gaussian("inverse"),eta=c(.7,1.1),y=c(1.8,1)),
    list(f=binomial("probit"),eta=c(-.7,.4),y=c(0,1)),
    list(f=binomial("cloglog"),eta=c(-.7,.4),y=c(1,0)),
    list(f=binomial("log"),eta=c(-1.2,-.7),y=c(0,1)),
    list(f=poisson("log"),eta=c(.2,.4),y=c(1,3)),
    list(f=poisson("identity"),eta=c(1.2,2),y=c(1,3)),
    list(f=poisson("sqrt"),eta=c(1.2,2),y=c(1,3)),
    list(f=Gamma("log"),eta=c(.2,.4),y=c(1.8,1)),
    list(f=Gamma("inverse"),eta=c(.7,1.1),y=c(1.8,1)),
    list(f=Gamma("identity"),eta=c(1.2,2),y=c(1.8,1)))
  for (cs in cases) {
    w <- c(.4,2)
    loss <- function(eta) cs$f$dev.resids(cs$y,cs$f$linkinv(eta),w)/2
    h <- 1e-4
    num_score <- (loss(cs$eta+h)-loss(cs$eta-h))/(2*h)
    num_curvature <- (loss(cs$eta+h)-2*loss(cs$eta)+loss(cs$eta-h))/h^2
    geometry <- .alo_loss_geometry(matrix(cs$eta,ncol=1),cs$y,cs$f,w)
    expect_equal(as.numeric(geometry$score),num_score,tolerance=2e-5)
    expect_equal(as.numeric(geometry$curvature),num_curvature,tolerance=2e-5)
  }
})

test_that("ALO preserves offsets, prior weights, and weighted scoring", {
  set.seed(2106)
  n <- 60; x <- matrix(rnorm(n*3),n,3)
  off <- seq(-.6,.6,length.out=n)
  w <- rep(c(.5,1,3),length.out=n)
  y <- rpois(n,exp(.4+off))
  fit <- sparsenal(x,y,family=poisson(),lambda=100,offset=off,weights=w,tol=1e-9)
  expect_equal(as.numeric(fit$beta),rep(0,3))
  mu <- exp(fit$a0+off)
  mass <- sum(w*mu)
  expected_mu <- exp(fit$a0+off+w*(mu-y)/(mass-w*mu))
  curve <- alo_curve(fit,x,y,type.measure="mse")
  expect_true(curve$reliable)
  expect_equal(as.numeric(curve$H),w*mu/mass,tolerance=1e-10)
  expect_equal(as.numeric(curve$mu_loo),expected_mu,tolerance=1e-10)
  expect_equal(curve$cvm,sum(w*(y-expected_mu)^2)/sum(w),tolerance=1e-10)
  # The normalized training weights cancel from H and the Newton step.
  doubled <- sparsenal(x,y,family=poisson(),lambda=100,offset=off,weights=2*w,tol=1e-9)
  expect_equal(alo_curve(doubled,x,y)$mu_loo,curve$mu_loo,tolerance=1e-10)
})

test_that("Gaussian generalized-lasso ALO respects the absence of an intercept", {
  set.seed(2206)
  x <- matrix(rnorm(50*4),50,4); y <- 3+x[,1]+rnorm(50)
  # D=I and a very large penalty fixes the whole model at zero.
  fit <- sparsenal(x,y,penalty="genlasso",D=diag(4),lambda=1000,tol=1e-9)
  curve <- alo_curve(fit,x,y)
  expect_equal(as.numeric(curve$H),rep(0,50))
  expect_equal(curve$cvm,mean(y^2),tolerance=1e-10)
})

test_that("SGL ALO matches an independently transformed objective Hessian", {
  set.seed(1009)
  n <- 50; p <- 4; x <- matrix(rnorm(n*p),n,p)
  y <- drop(1+x %*% c(1,1,-1,-1)+rnorm(n,sd=.3))
  lam <- .4; groups <- rep(1:2,each=2)
  fit <- sparsenal(x,y,penalty="sgl",groups=groups,alpha=0,lambda=lam,tol=1e-9)
  scales <- sqrt(colMeans(sweep(x,2,colMeans(x))^2))
  beta <- drop(fit$beta)*scales
  P <- matrix(0,p+1,p+1)
  for (g in 1:2) {
    jj <- which(groups==g); b <- beta[jj]; norm <- sqrt(sum(b^2))
    S <- diag(scales[jj])
    P[jj+1,jj+1] <- n*lam*fit$group.weights[g]*S %*%
      (diag(length(jj))/norm-tcrossprod(b)/norm^3) %*% S
  }
  Z <- cbind(1,x)
  H <- rowSums((Z %*% solve(crossprod(Z)+P))*Z)
  curve <- alo_curve(fit,x,y)
  expect_equal(as.numeric(curve$H),H,tolerance=1e-9)
  xr <- sweep(x,2,c(10,.1,5,.2),"*")
  rescaled <- sparsenal(xr,y,penalty="sgl",groups=groups,alpha=0,lambda=lam,tol=1e-9)
  expect_equal(alo_curve(rescaled,xr,y)$cvm,curve$cvm,tolerance=1e-8)
})

test_that("sparse-group tangent spaces fix zero coefficients inside active groups", {
  set.seed(2306)
  n <- 80; x <- matrix(rnorm(n*4),n,4); y <- 2*x[,1]+rnorm(n,sd=.2)
  fit <- sparsenal(x,y,penalty="sgl",groups=rep(1,4),alpha=.9,lambda=.3,tol=1e-9)
  S <- which(abs(fit$beta[,1])>1e-8)
  expect_identical(S,1L)
  # On a one-coordinate tangent, both L1 and the restricted group norm are
  # linear; penalty curvature vanishes and H is a two-column projection.
  Z <- cbind(1,x[,S])
  H <- rowSums((Z %*% solve(crossprod(Z)))*Z)
  expect_equal(as.numeric(alo_curve(fit,x,y)$H),H,tolerance=1e-8)
})

test_that("singular ALO curvature produces an explicit failed approximation", {
  x <- cbind(as.numeric(1:5),as.numeric(1:5)); beta <- matrix(c(1,1),ncol=1)
  info <- .alo_leverage_cpp(x,rep(0,5),beta,0,rep(1,5),0L,NULL,0,TRUE,1e-8)
  expect_true(all(is.na(info$H)))
})
