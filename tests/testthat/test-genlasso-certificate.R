.gen_independent_kkt <- function(A,b,D,beta,z,lambda,gamma) {
  p <- ncol(A); m <- nrow(D); z1 <- z[seq_len(p)]; z2 <- z[p+seq_len(m)]
  grad <- as.numeric(crossprod(A,A%*%beta-b)); u <- as.numeric(D%*%beta)
  soft <- function(v,t) sign(v)*pmax(0,abs(v)-t)
  # Complementarity gap in objective units, relative to 1 + loss + penalty.
  z1c <- pmin(pmax(z1,-gamma*lambda),gamma*lambda); z2c <- pmin(pmax(z2,-lambda),lambda)
  pen <- gamma*lambda*sum(abs(beta))+lambda*sum(abs(u))
  gap <- max(0,pen-sum(z1c*beta)-sum(z2c*u))/(1+pen+.5*sum((A%*%beta-b)^2))
  max(gap,max(abs(grad+z1+as.numeric(crossprod(D,z2))))/
        (1+max(abs(beta))+max(abs(crossprod(A,b)))),
      max(abs(beta-soft(beta+z1,gamma*lambda)))/(1+max(abs(beta))),
      max(abs(u-soft(u+z2,lambda)))/(1+max(abs(u))),
      max(0,abs(z1)-gamma*lambda)/(1+gamma*lambda),
      max(0,abs(z2)-lambda)/(1+lambda))
}

test_that("generalized-lasso returned dual and KKT refer to the same iterate", {
  set.seed(62021)
  for (shape in list(c(7,12),c(25,8))) {
    A <- matrix(rnorm(prod(shape)),shape[1],shape[2]); b <- rnorm(shape[1])
    D <- fusion_matrix_1d(shape[2]); lambda <- .2; gamma <- .4
    for (budget in c(1L,250L)) {
      result <- genlasso_solve_one_probe_cpp(A,b,D,lambda,gamma,1e-8,budget,100L)
      expected <- .gen_independent_kkt(A,b,D,as.numeric(result$beta),
        as.numeric(result$dual),lambda,gamma)
      expect_lt(abs(result$kkt-expected),1e-12)
      if(budget==250L) expect_lt(result$kkt,1e-8)
      else expect_gt(result$kkt,1e-8)
    }
  }
})

test_that("redundant and cyclic generalized-lasso operators match convex objectives", {
  skip_if_not_installed("CVXR")
  set.seed(62022)
  p <- 5; D <- .as_dgC_matrix(rbind(as.matrix(fusion_matrix_1d(p)),
    c(1,0,0,0,-1),c(-1,1,0,0,0),rep(0,p)))
  for (n in c(3,15)) {
    A <- matrix(rnorm(n*p),n,p); b <- rnorm(n)
    for (gamma in c(0,.3)) for (lambda in c(4,.1)) {
      result <- genlasso_solve_one_probe_cpp(A,b,D,lambda,gamma,1e-8,500L,200L)
      # The engine stops on stationarity; its reported certificate also holds
      # the complementarity gap, which the fitted path closes by polishing.
      expect_lt(result$kkt,1e-6)
      fit <- sparsenal(A,b,penalty="genlasso",D=D,gamma=gamma,lambda=lambda,
                       tol=1e-8,control = list(sieve=FALSE))
      bv <- CVXR::Variable(p)
      objective <- CVXR::Minimize(.5*CVXR::sum_squares(A%*%bv-b)+
        lambda*CVXR::p_norm(as.matrix(D)%*%bv,1)+gamma*lambda*CVXR::p_norm(bv,1))
      problem <- CVXR::Problem(objective)
      oracle <- CVXR::psolve(problem,solver="CLARABEL",tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
      value <- .5*sum((A%*%result$beta-b)^2)+lambda*sum(abs(D%*%result$beta))+
        gamma*lambda*sum(abs(result$beta))
      expect_lt(abs(value-oracle),1e-6)
      expect_true(fit$certified)
      expect_lt(abs(fit$objective-oracle)/(1+abs(oracle)),1e-7)
    }
  }
})

test_that("sieved Gaussian generalized-lasso paths meet the full requested tolerance", {
  set.seed(62023)
  p <- 30; x <- diag(p); y <- rep(c(1,-1,2),each=10)+rnorm(p)
  fit <- sparsenal(x,y,penalty="genlasso",D=fusion_matrix_1d(p),
    nlambda=25,control = list(sieve=TRUE, fdev=0, devmax=2),tol=1e-7)
  expect_true(all(fit$certified))
  expect_lt(max(fit$kkt),1e-7)
})

test_that("Gamma-log SGL and generalized lasso certify the original objective", {
  set.seed(62024)
  n <- 80; p <- 8; x <- matrix(rnorm(n*p),n,p)
  y <- rgamma(n,shape=2,scale=exp(.3+.25*x[,1]-.2*x[,5])/2)
  off <- .08*cos(seq_len(n)); w <- seq(.5,2,length.out=n)
  args <- list(x=x,y=y,family=Gamma("log"),weights=w,offset=off,tol=1e-7)
  sgl <- do.call(sparsenal,exported_args(c(args,list(penalty="sgl",groups=rep(1:4,each=2),
    alpha=.25,lambda=c(.2,.04),sieve=FALSE))))
  gen <- do.call(sparsenal,exported_args(c(args,list(penalty="genlasso",D=fusion_matrix_1d(p),
    gamma=.2,lambda=c(3,.3),sieve=FALSE))))
  expect_true(all(sgl$certified)); expect_true(all(gen$certified))
  expect_lt(max(sgl$kkt),1e-7); expect_lt(max(gen$kkt),1e-7)
})

test_that("full-rank inactive operators permit intercept-only reduced fits", {
  set.seed(62025)
  n <- 25; p <- 4; x <- matrix(rnorm(n*p),n,p); D <- Matrix::Diagonal(p)
  for (family in list(gaussian(),binomial(),poisson(),Gamma("log"))) {
    y <- switch(family$family,gaussian=rnorm(n),binomial=rbinom(n,1,.6),
      poisson=rpois(n,2),Gamma=rgamma(n,shape=2))
    fit <- sparsenal(x,y,family=family,penalty="genlasso",D=D,
      lambda=100,control = list(sieve=TRUE),tol=1e-7)
    expect_true(all(fit$certified))
    expect_lt(max(abs(fit$beta)),1e-7)
  }
})

test_that("convex GLM generalized-lasso certificates and objectives agree independently", {
  skip_if_not_installed("CVXR")
  set.seed(62026)
  n <- 30; p <- 5; x <- matrix(rnorm(n*p),n,p)
  D <- .as_dgC_matrix(rbind(as.matrix(fusion_matrix_1d(p)),
          c(1,0,0,0,-1),c(-1,1,0,0,0),rep(0,p)))
  off <- .1*cos(seq_len(n)); w <- seq(.5,1.5,length.out=n)
  w[1] <- 0; w <- w/mean(w)
  eta <- .2+.3*x[,1]-.2*x[,4]+off
  lambda <- 1.2; gamma <- .25
  for (family in list(binomial(),poisson(),Gamma("log"))) {
    y <- switch(family$family,binomial=rbinom(n,1,plogis(eta)),
      poisson=rpois(n,exp(eta)),Gamma=rgamma(n,shape=2,scale=exp(eta)/2))
    spec <- glm_family_spec(family)
    r <- glm_genlasso_path_cpp(x,y,w,off,spec$code,spec$theta,spec$var_power,
        D,lambda,gamma,1,1e-7,250L,250L,100L,return_dual=TRUE)
    b <- as.numeric(r$beta); a <- as.numeric(r$a0); z <- as.numeric(r$dual)
    e <- a+as.numeric(x%*%b)+off; mu <- family$linkinv(e)
    score <- w*(mu-y)*family$mu.eta(e)/family$variance(mu)
    grad <- as.numeric(crossprod(x,score)); u <- as.numeric(D%*%b)
    soft <- function(v,t) sign(v)*pmax(0,abs(v)-t)
    z1 <- z[seq_len(p)]; z2 <- z[p+seq_len(nrow(D))]
    expected <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2)))),
      abs(sum(score)),max(abs(b-soft(b+z1,gamma*lambda))),
      max(abs(u-soft(u+z2,lambda))))/
      (1+max(abs(b))+max(abs(grad))+lambda*(1+gamma))
    z1c <- pmin(pmax(z1,-gamma*lambda),gamma*lambda); z2c <- pmin(pmax(z2,-lambda),lambda)
    pen <- gamma*lambda*sum(abs(b))+lambda*sum(abs(u))
    gap <- max(0,pen-sum(z1c*b)-sum(z2c*u))/(1+pen+.5*sum(family$dev.resids(y,mu,w)))
    expected <- max(expected,max(0,abs(z1)-gamma*lambda)/(1+gamma*lambda),
      max(0,abs(z2)-lambda)/(1+lambda),gap)
    expect_lt(abs(r$kkt-expected),1e-12)
    expect_lt(r$kkt,1e-7)

    bv <- CVXR::Variable(p); av <- CVXR::Variable(1)
    ev <- x%*%bv+av+off
    loss <- switch(family$family,
      binomial=sum(w*(CVXR::logistic(ev)-y*ev)),
      poisson=sum(w*(exp(ev)-y*ev)),Gamma=sum(w*(ev+y*exp(-ev))))
    problem <- CVXR::Problem(CVXR::Minimize(loss+
      lambda*CVXR::p_norm(as.matrix(D)%*%bv,1)+gamma*lambda*CVXR::p_norm(bv,1)))
    oracle <- CVXR::psolve(problem,solver="CLARABEL",tol_gap_abs=1e-9,
        tol_gap_rel=1e-9,tol_feas=1e-9)
    value <- switch(family$family,
      binomial=sum(w*(log1p(exp(e))-y*e)),
      poisson=sum(w*(exp(e)-y*e)),Gamma=sum(w*(e+y*exp(-e))))+
      lambda*sum(abs(u))+gamma*lambda*sum(abs(b))
    expect_lt(abs(value-oracle)/(1+abs(oracle)),1e-6)
  }
})
