.ssl_first_order_map <- function(beta,grad,l0,l1,theta,scale) {
  ps <- plogis(qlogis(theta)+log(l1/l0)+(l0-l1)*abs(beta))
  weight <- scale*(l1+(1-ps)*(l0-l1))
  v <- beta-grad
  beta-sign(v)*pmax(abs(v)-weight,0)
}

test_that("SSL certifies a unique global optimum rejected by the old unit prox", {
  n <- 200; l0 <- 40; l1 <- 1; theta <- .5; L <- 3
  beta <- log(l0/l1)/(l0-l1)
  grad <- -(l0+l1)/(2*n)
  target <- beta-grad/L
  # P'' >= -rho and L>rho: the whole scalar objective is strongly convex.
  rho <- (l0-l1)^2/(4*n)
  expect_gt(L,rho)
  probe <- .ssl_stationarity_check(beta,grad,l0,l1,theta,1/n)
  expect_lt(abs(probe$map),1e-14)
  expect_gt(abs(probe$unit_global_map),.09)
  expect_equal(probe$sigma_cap*rho,.5,tolerance=1e-15)
  X <- matrix(rep(c(-sqrt(L),sqrt(L)),n/2),n,1)
  y <- as.numeric(X)*target
  fit <- sparsenal(X,y,penalty="ssl",lambda0=l0,lambda1=l1,theta=theta,
    standardize=FALSE,tol=1e-9)
  expect_true(fit$certified)
  expect_equal(as.numeric(fit$beta),beta,tolerance=2e-8)
  expect_lt(fit$kkt,1e-9)
  objective <- function(b) {
    a <- log1p(-theta)+log(l0/2)-l0*abs(b)
    c <- log(theta)+log(l1/2)-l1*abs(b); m <- pmax(a,c)
    .5*L*(b-target)^2-(m+log(exp(a-m)+exp(c-m)))/n
  }
  oracle <- optimize(objective,c(-1,1),tol=1e-12)
  expect_equal(as.numeric(fit$beta),oracle$minimum,tolerance=2e-8)
  gram <- .ssl_gram_check(matrix(L),L*target,L*target^2,l0,l1,theta,1/n,
    sigma=100,sigma_max=100)
  expect_true(gram$converged)
  expect_equal(as.numeric(gram$beta),beta,tolerance=2e-8)
  expect_lte(gram$sigma*rho,.5+1e-15)
})

test_that("SSL first-order map matches independent subgradient conditions", {
  set.seed(907501)
  beta <- c(0,0,.01,-.01,.1,-.1,2,-2)
  for (l0 in c(1,8,40,100)) for (theta in c(.01,.5,.99)) for (scale in c(.005,1)) {
    grad <- rnorm(length(beta))
    z <- .ssl_stationarity_check(beta,grad,l0,1,theta,scale,sigma_max=100)
    expect_equal(as.numeric(z$map),.ssl_first_order_map(beta,grad,l0,1,theta,scale),
      tolerance=1e-14)
    ps <- plogis(qlogis(theta)-log(l0)+(l0-1)*abs(beta))
    w <- scale*(1+(1-ps)*(l0-1))
    stationary_grad <- -sign(beta)*w
    stationary_grad[1:2] <- c(-1,1)*w[1:2]*.9
    s <- .ssl_stationarity_check(beta,stationary_grad,l0,1,theta,scale)
    expect_lt(max(abs(s$map)),1e-13)
    rho <- scale*(l0-1)^2/4
    expect_lte(z$sigma_cap*rho,.5+1e-15)
    if (l0==1) expect_equal(z$sigma_cap,100,tolerance=0)
  }
})

test_that("SSL fits meet original coefficient and intercept first-order conditions", {
  set.seed(907502); n <- 133; p <- 20
  X <- matrix(rnorm(n*p),n,p); eta <- .4*X[,1]-.3*X[,2]
  for (family in list(gaussian(),binomial(),poisson(),Gamma("log"))) {
    y <- switch(family$family,gaussian=eta+rnorm(n),
      binomial=rbinom(n,1,plogis(eta)),poisson=rpois(n,exp(eta)),
      Gamma=rgamma(n,shape=3,scale=exp(eta)/3))
    fit <- sparsenal(X,y,family=family,penalty="ssl",lambda0=c(1,8,40),
      lambda1=1,theta=.4,tol=1e-7,standardize=FALSE)
    expect_true(all(fit$certified))
    centered <- scale(X,center=TRUE,scale=FALSE)
    for (j in seq_along(fit$lambda)) {
      b <- as.numeric(fit$beta[,j]); e <- as.numeric(fit$a0[j]+X%*%b)
      mu <- family$linkinv(e)
      score <- (mu-y)*family$mu.eta(e)/family$variance(mu)
      grad <- as.numeric(crossprod(centered,score))/n
      map <- .ssl_first_order_map(b,grad,fit$lambda[j],1,.4,1/n)
      den <- 1+sqrt(sum(b^2))+if (family$family=="gaussian")
        sqrt(sum((mu-y)^2)/n) else sqrt(sum(grad^2))
      independent <- max(sqrt(sum(map^2)),abs(mean(score)))/den
      expect_lt(independent,2e-7)
    }
    cap <- fit$fit_spec$solver_controls$ssl_prox_sigma_max
    # Both paths raise the inner sigma to the curvature limit, below sigma_max.
    base_cap <- fit$fit_spec$solver_controls$sigma_max
    expect_equal(base_cap,1e6)
    expect_equal(cap,pmin(base_cap,ifelse(fit$lambda==1,Inf,2*n/(fit$lambda-1)^2)))
    expect_match(fit$fit_spec$solver_controls$ssl_stationarity_map,
      "first-order",fixed=TRUE)
  }
})

test_that("SSL budget exhaustion remains visible with the corrected residual", {
  set.seed(907503); X <- matrix(rnorm(1200),60,20)
  y <- 3*X[,1]-2*X[,2]+rnorm(60)
  f <- suppressWarnings(sparsenal(X,y,penalty="ssl",lambda0=40,
    theta=.5,tol=1e-12,control=list(max_outer=1,max_inner=1)))
  expect_false(f$certified)
  expect_gt(f$kkt,1e-12)
})
