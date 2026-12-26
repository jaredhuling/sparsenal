test_that("bounded-likelihood lasso fits exact boundary-active solutions", {
  x <- matrix(c(-1,0,1),3,1); lambda <- .01
  cases <- list(
    list(family=binomial("log"),y=c(0,1,1),
         beta=.5*log(1+2/(1+3*lambda)),direction=-1),
    list(family=poisson("identity"),y=c(0,0,5),
         beta=5/(3*(1+lambda)),direction=1),
    list(family=poisson("sqrt"),y=c(0,0,5),
         beta=(sqrt((.3*lambda)^2+4)-.3*lambda)/2,direction=1)
  )
  for (cs in cases) for (sieve in c(FALSE,TRUE)) {
    fit <- sparsenal(x,cs$y,family=cs$family,lambda=lambda,
      standardize=FALSE,control = list(sieve=sieve),tol=1e-8)
    expect_true(all(fit$certified))
    expect_equal(fit$solver_route,"domain-admm")
    expect_equal(as.numeric(fit$beta),cs$beta,tolerance=1e-6)
    expect_equal(fit$a0,cs$direction*cs$beta,tolerance=1e-6)
    eta <- as.numeric(fit$a0+x%*%fit$beta)
    expect_true(all(cs$direction*eta>0))
    alo <- alo_curve(fit,x,cs$y)
    expect_false(alo$reliable)
    expect_match(alo$reason,"likelihood-domain boundary")
  }
})

test_that("weighted offset domain fits agree with independent convex objectives", {
  skip_if_not_installed("CVXR")
  set.seed(62011)
  n <- 28; p <- 4; x <- matrix(rnorm(n*p),n,p)
  w <- seq(.5,2,length.out=n); w[c(1,4)] <- 0; w <- w*n/sum(w)
  off <- .08*sin(seq_len(n)); lambda <- c(.12,.025)
  for (family in list(binomial("log"),poisson("identity"),poisson("sqrt"))) {
    y <- if(family$family=="binomial") rbinom(n,1,pmin(.9,exp(-1+.25*x[,1]+off)))
      else rpois(n,1.6+.2*x[,1]+off)
    full <- sparsenal(x,y,family=family,lambda=lambda,weights=w,offset=off,
      standardize=FALSE,control = list(sieve=FALSE),tol=1e-7)
    as <- sparsenal(x,y,family=family,lambda=lambda,weights=w,offset=off,
      standardize=FALSE,control = list(sieve=TRUE),tol=1e-7)
    expect_true(all(full$certified)); expect_true(all(as$certified))
    expect_lt(max(abs((x%*%full$beta+rep(full$a0,each=n))-
      (x%*%as$beta+rep(as$a0,each=n)))),1e-5)
    for (j in seq_along(lambda)) {
      b <- CVXR::Variable(p); a0 <- CVXR::Variable(); eta <- a0+x%*%b+off
      if (family$family=="binomial") {
        s <- which(y>0 & w>0); f <- which(y<1 & w>0)
        loss <- -sum(w[s]*eta[s])-sum(w[f]*log(1-exp(eta[f])))
        constraints <- list(eta<=0)
      } else {
        pos <- which(y>0 & w>0)
        # Weighted square atoms in CVXR 1.8.2 can canonicalize incorrectly;
        # an explicit row-scaled sum_squares gives the intended quadratic.
        loss <- if(family$link=="identity") sum(w*eta)-sum((w[pos]*y[pos])*log(eta[pos]))
          else CVXR::sum_squares(diag(sqrt(w))%*%eta)-
            sum((2*w[pos]*y[pos])*log(eta[pos]))
        constraints <- list(eta>=0)
      }
      problem <- CVXR::Problem(CVXR::Minimize(loss/n+lambda[j]*CVXR::p_norm(b,1)),constraints)
      CVXR::psolve(problem,solver="CLARABEL",tol_gap_abs=1e-9,tol_gap_rel=1e-9,tol_feas=1e-9)
      expect_equal(CVXR::status(problem),"optimal")
      obj <- function(b,a0) {
        e <- a0+as.numeric(x%*%b)+off
        if (family$family=="binomial") {
          s <- which(y>0 & w>0); f <- which(y<1 & w>0)
          ell <- -sum(w[s]*e[s])-sum(w[f]*log(-expm1(e[f])))
        } else {
          pos <- which(y>0 & w>0)
          ell <- if(family$link=="identity") sum(w*e)-sum(w[pos]*y[pos]*log(e[pos]))
            else sum(w*e^2)-sum(2*w[pos]*y[pos]*log(e[pos]))
        }
        ell/n+lambda[j]*sum(abs(b))
      }
      expect_lt(abs(obj(full$beta[,j],full$a0[j])-
        obj(as.numeric(CVXR::value(b)),as.numeric(CVXR::value(a0)))),1e-6)
    }
  }
})

test_that("bounded-likelihood iteration exhaustion stays uncertified", {
  x <- matrix(c(-1,0,1),3,1); y <- c(0,1,1)
  path <- glm_solve_path_cpp(x,y,rep(1,3),rep(0,3),code=6L,theta=1,
    var_power=0,lambda=.01,sigma_init=1,solver_code=1L,tol=1e-12,
    max_irls=1L,max_outer=1L,max_inner=1L,sigma_scale=1.5,sigma_max=1e6,
    glm_method=1L,a0_init=log(mean(y)),return_loss_dual=TRUE)
  expect_false(path$converged[1])
  expect_true(is.finite(path$kkt[1]))
  expect_gt(path$kkt[1],1e-12)
  expect_equal(path$npasses,1L)
  expect_equal(dim(path$loss_dual),c(3L,1L))
})

test_that("domain fits preserve standardization, weight scale, and penalty factors", {
  set.seed(62012)
  n <- 35; x <- matrix(rnorm(n*3),n,3); x[,2] <- 3*x[,2]
  y <- rpois(n,2+.2*x[,1]); w <- seq(.5,2,length.out=n)
  args <- list(x=x,y=y,family=poisson("identity"),lambda=c(.1,.02),
    weights=w,offset=.1*cos(seq_len(n)),penalty.factor=c(0,1,2),tol=1e-7)
  fit <- do.call(sparsenal,args)
  args$weights <- 13*w; scaled <- do.call(sparsenal,args)
  expect_true(all(fit$certified)); expect_true(all(scaled$certified))
  expect_equal(fit$beta,scaled$beta,tolerance=1e-7)
  spec <- fit$fit_spec; xs <- sweep(sweep(x,2,spec$center),2,spec$scale,"/")
  args$x <- xs; args$weights <- w; args$standardize <- FALSE
  manual <- do.call(sparsenal,args)
  expect_lt(max(abs((x%*%fit$beta+rep(fit$a0,each=n))-
    (xs%*%manual$beta+rep(manual$a0,each=n)))),1e-6)
})
