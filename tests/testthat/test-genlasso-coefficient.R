.coefficient_csc <- function(x) {
  as(as(Matrix::Matrix(x, sparse=TRUE), 'generalMatrix'), 'CsparseMatrix')
}

test_that('coefficient and operator directions retain the regularized free-row equations', {
  set.seed(12120391)
  p <- 20L
  A <- matrix(rnorm(32*p),32,p)
  chain <- as.matrix(fusion_matrix_1d(p))
  operators <- list(chain=chain,cycle=rbind(chain,c(1,rep(0,p-2),-1)),
    star=cbind(-1,diag(p-1)),redundant=rbind(chain,chain,rep(0,p)),
    trend=diff(diag(p),differences=2),mixed=rbind(diag(p),chain),
    weak=chain*1e-5,empty=matrix(0,0,p))
  for(sigma in c(.01,1,100)) for(C in operators) {
    H0 <- crossprod(A)+diag(1/sigma,p);x <- rnorm(p)
    gf <- as.numeric(C%*%x)
    Hf <- if(nrow(C))C%*%solve(H0,t(C))else matrix(0,0,0)
    epsilon <- 1e-9*max(1,diag(Hf))
    Hf <- Hf+diag(epsilon,nrow(C))
    truth <- if(nrow(C))as.numeric(solve(Hf,gf))else numeric(0)
    for(op in c(FALSE,TRUE)) {
      z <- genlasso_coefficient_probe_cpp(H0,.coefficient_csc(C),x,operator_only=op)
      expect_lte(abs(z$epsilon-epsilon),1e-15)
      actual <- sqrt(sum((gf-as.numeric(Hf%*%z$dz))^2))/(1+sqrt(sum(gf^2)))
      expect_lte(abs(z$residual-actual),1e-12)
      if(z$accepted) {
        expect_lte(actual,5.1e-12)
        if(nrow(C))expect_lt(max(abs(z$dz-truth))/max(1,max(abs(truth))),5e-6)
        else expect_length(z$dz,0)
      } else expect_gt(z$residual,5e-12)
    }
  }
})

test_that('large free-row paths certify all original Gaussian and GLM penalty rows', {
  # These all-pairs rows are graph rows, which the vertex-Laplacian step
  # (genlasso_graph_newton.h) would take first; switch it off to exercise the
  # coefficient and operator routes.
  old_env <- Sys.getenv("SSNAL_GRAPH_NEWTON", unset = NA)
  Sys.setenv(SSNAL_GRAPH_NEWTON = "0")
  on.exit(if (is.na(old_env)) Sys.unsetenv("SSNAL_GRAPH_NEWTON") else Sys.setenv(SSNAL_GRAPH_NEWTON = old_env))
  set.seed(12120392)
  n <- 80L;p <- 24L
  X <- matrix(rnorm(n*p),n,p)
  D <- graph_diff_matrix(t(combn(p,2)),p)
  D <- .coefficient_csc(D[rep(seq_len(nrow(D)),4),,drop=FALSE])
  weights <- runif(n,.5,1.5);weights[1] <- 0;offset <- .1*sin(seq_len(n))
  eta <- .2+.25*X[,1]-.15*X[,3]+offset
  soft <- function(v,t)sign(v)*pmax(0,abs(v)-t)
  for(family in list(gaussian(),binomial(),poisson())) for(gamma in c(0,.4)) {
    # Complementarity gap in objective units, relative to 1 + loss + penalty.
    gap <- function(b,Db,z1,z2,loss) {
      z1c <- pmin(pmax(z1,-gamma*lambda),gamma*lambda); z2c <- pmin(pmax(z2,-lambda),lambda)
      pen <- gamma*lambda*sum(abs(b))+lambda*sum(abs(Db))
      max(0,pen-sum(z1c*b)-sum(z2c*Db))/(1+pen+loss)
    }
    y <- switch(family$family,gaussian=rnorm(n),binomial=rbinom(n,1,plogis(eta)),
      poisson=rpois(n,exp(eta)))
    lambda <- 2
    if(family$family=='gaussian') {
      r <- genlasso_solve_one_probe_cpp(X,y,D,lambda,gamma,1e-7,200L,100L)
      b <- as.numeric(r$beta);z <- as.numeric(r$dual)
      grad <- as.numeric(crossprod(X,X%*%b-y));Db <- as.numeric(D%*%b)
      z1 <- z[seq_len(p)];z2 <- tail(z,nrow(D))
      expected <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2))))/
        (1+max(abs(b))+max(abs(crossprod(X,y)))),
        max(abs(b-soft(b+z1,gamma*lambda)))/(1+max(abs(b))),
        max(abs(Db-soft(Db+z2,lambda)))/(1+max(abs(Db))),
        max(0,abs(z1)-gamma*lambda)/(1+gamma*lambda),
        max(0,abs(z2)-lambda)/(1+lambda),
        gap(b,Db,z1,z2,.5*sum((X%*%b-y)^2)))
    } else {
      spec <- glm_family_spec(family)
      r <- glm_genlasso_path_cpp(X,y,weights,offset,spec$code,spec$theta,spec$var_power,
        D,lambda,gamma,1,1e-7,200L,200L,100L,return_dual=TRUE)
      b <- as.numeric(r$beta);z <- as.numeric(r$dual)
      mu <- family$linkinv(r$a0[1]+as.numeric(X%*%b)+offset)
      score <- weights*(mu-y);grad <- as.numeric(crossprod(X,score));Db <- as.numeric(D%*%b)
      z1 <- z[seq_len(p)];z2 <- tail(z,nrow(D))
      expected <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2)))),abs(sum(score)),
        max(abs(b-soft(b+z1,gamma*lambda))),max(abs(Db-soft(Db+z2,lambda))))/
        (1+max(abs(b))+max(abs(grad))+lambda*(1+gamma))
      expected <- max(expected,max(0,abs(z1)-gamma*lambda)/(1+gamma*lambda),
        max(0,abs(z2)-lambda)/(1+lambda),
        gap(b,Db,z1,z2,.5*sum(family$dev.resids(y,mu,weights))))
    }
    expect_lte(abs(as.numeric(r$kkt)-expected),1e-12)
    expect_lt(expected,1e-7)
    expect_gt(sum(r$diagnostics$genlasso_coefficient_attempted),0)
    expect_equal(r$diagnostics$genlasso_coefficient_attempted,
      r$diagnostics$genlasso_coefficient_accepted+r$diagnostics$genlasso_coefficient_rejected)
    expect_equal(r$diagnostics$genlasso_operator_attempted,
      r$diagnostics$genlasso_operator_accepted+r$diagnostics$genlasso_operator_exhausted)
    expect_lte(max(abs(z1)),gamma*lambda+1e-10)
    expect_lte(max(abs(z2)),lambda+1e-10)
  }
})

test_that('iteration exhaustion on large operators is visible in the original certificate', {
  set.seed(12120393);n <- 80L;p <- 24L
  X <- matrix(rnorm(n*p),n,p);y <- rnorm(n)
  D <- graph_diff_matrix(t(combn(p,2)),p)
  D <- .coefficient_csc(D[rep(seq_len(nrow(D)),4),,drop=FALSE])
  r <- genlasso_solve_one_probe_cpp(X,y,D,.02,.4,1e-9,1L,1L)
  z <- as.numeric(r$dual);b <- as.numeric(r$beta)
  grad <- as.numeric(crossprod(X,X%*%b-y));Db <- as.numeric(D%*%b)
  soft <- function(v,t)sign(v)*pmax(0,abs(v)-t)
  z1 <- z[seq_len(p)];z2 <- tail(z,nrow(D))
  expected <- max(max(abs(grad+z1+as.numeric(crossprod(D,z2))))/
    (1+max(abs(b))+max(abs(crossprod(X,y)))),
    max(abs(b-soft(b+z1,.008)))/(1+max(abs(b))),
    max(abs(Db-soft(Db+z2,.02)))/(1+max(abs(Db))),
    max(0,abs(z1)-.008)/1.008,max(0,abs(z2)-.02)/1.02)
  expect_lte(abs(r$kkt-expected),1e-12)
  expect_gt(r$kkt,1e-9)
})
