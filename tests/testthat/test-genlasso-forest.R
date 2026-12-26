.component_sparse <- function(D)as(as(Matrix::Matrix(D,sparse=TRUE),'generalMatrix'),'CsparseMatrix')

test_that('component preconditioning solves both original regularized Newton blocks', {
  set.seed(261012110);p <- 28L;n <- 12L
  for(components in c(1L,3L,6L))for(sigma in c(.01,1,100)) {
    nf <- p-components
    edges <- cbind(2:p,vapply(2:p,function(j)sample.int(j-1L,1L),integer(1)))
    D <- matrix(0,nf,p)
    for(i in seq_len(nf))D[i,edges[i,]] <- runif(1,.5,2.5)*sample(c(-1,1),1)*c(1,-1)
    A <- matrix(rnorm(n*p)/sqrt(p),n,p);gy <- rnorm(n);gz <- rnorm(nf)
    z <- genlasso_component_probe_cpp(A,.component_sparse(D),gy,gz,sigma)
    G <- tcrossprod(D);epsilon <- 1e-9*max(1,sigma*diag(G))
    H <- rbind(cbind(diag(n)+sigma*tcrossprod(A),sigma*A%*%t(D)),
               cbind(sigma*D%*%t(A),sigma*G+diag(epsilon,nf)))
    truth <- solve(H,c(gy,gz));direction <- c(z$dy,z$dz)
    expect_true(z$recognized);expect_true(z$accepted)
    expect_equal(z$epsilon,epsilon,tolerance=1e-15)
    expect_lt(max(abs(direction-truth))/max(1,max(abs(truth))),1e-8)
    residual <- H%*%direction-c(gy,gz)
    expect_lte(sqrt(sum(residual[seq_len(n)]^2))/(1+sqrt(sum(gy^2))),5e-9)
    expect_lte(sqrt(sum(residual[n+seq_len(nf)]^2))/(1+sqrt(sum(gz^2))),5e-9)
    expect_equal(z$diagnostics$genlasso_component_attempted,1)
    expect_equal(z$diagnostics$genlasso_component_accepted,1)
  }
})

test_that('weak edges retain numerical regularization and reject inaccurate directions', {
  set.seed(261012111);p <- 28L;n <- 12L
  A <- matrix(rnorm(n*p)/sqrt(p),n,p);D <- diff(diag(p))*1e-5
  gy <- rnorm(n);gz <- rnorm(p-1L);sigma <- 1
  z <- genlasso_component_probe_cpp(A,.component_sparse(D),gy,gz,sigma)
  G <- tcrossprod(D);epsilon <- 1e-9*max(1,diag(G))
  H <- rbind(cbind(diag(n)+tcrossprod(A),A%*%t(D)),
             cbind(D%*%t(A),G+diag(epsilon,p-1L)))
  H0 <- H;H0[n+seq_len(p-1L),n+seq_len(p-1L)] <- G
  truth <- solve(H,c(gy,gz));unregularized <- solve(H0,c(gy,gz))
  direction <- c(z$dy,z$dz)
  expect_true(z$recognized)
  expect_false(z$accepted)
  expect_equal(z$diagnostics$genlasso_component_guard_failed,1)
  expect_identical(z$dy,z$baseline_dy);expect_identical(z$dz,z$baseline_dz)
  expect_lt(max(abs(direction-truth))/max(1,max(abs(truth))),1e-8)
  expect_gt(max(abs(direction-unregularized))/max(1,max(abs(unregularized))),1e-3)
})

test_that('unsupported graph operators and expensive component factors retain the original solver', {
  set.seed(261012112);p <- 28L;n <- 12L
  A <- matrix(rnorm(n*p)/sqrt(p),n,p);gy <- rnorm(n)
  operators <- list(cost=diff(diag(p))[seq_len(5L),,drop=FALSE],
    cycle=rbind(diff(diag(p)),c(1,rep(0,p-2L),-1)),
    trend=diff(diag(p),differences=2),same_sign=abs(diff(diag(p))),
    duplicate=rbind(diff(diag(p)),diff(diag(p))[1,,drop=FALSE]),
    identity=diag(p),empty=matrix(0,0,p))
  for(D in operators) {
    z <- genlasso_component_probe_cpp(A,.component_sparse(D),gy,rnorm(nrow(D)),1)
    expect_false(z$accepted)
    expect_identical(z$dy,z$baseline_dy);expect_identical(z$dz,z$baseline_dz)
  }
  z <- genlasso_component_probe_cpp(A*1e9,.component_sparse(diff(diag(p))),gy,rnorm(p-1L),100)
  expect_false(z$accepted)
  expect_gt(z$diagnostics$genlasso_component_cg_exhausted+z$diagnostics$genlasso_component_guard_failed,0)
  expect_identical(z$dy,z$baseline_dy);expect_identical(z$dz,z$baseline_dz)
})

test_that('weighted graph GLMs refresh geometry and report original objectives', {
  # Graph rows in a wide design now take the z-form (ssnal_engine_genlasso.h);
  # switch it off to exercise the y-form route this test is about.
  old_env <- Sys.getenv("SSNAL_WIDE_ZFORM", unset = NA)
  Sys.setenv(SSNAL_WIDE_ZFORM = "0")
  on.exit(if (is.na(old_env)) Sys.unsetenv("SSNAL_WIDE_ZFORM") else Sys.setenv(SSNAL_WIDE_ZFORM = old_env))
  set.seed(261012113);n <- 70L;p <- 160L
  X <- matrix(rnorm(n*p),n,p);D <- fusion_matrix_1d(p)
  offset <- .15*sin(seq_len(n));weights <- seq(.5,1.5,length.out=n)
  eta <- .2+.3*X[,1]-.2*X[,2]+offset
  for(family in c('binomial','poisson')) {
    y <- switch(family,binomial=rbinom(n,1,plogis(eta)),poisson=rpois(n,exp(eta)))
    f <- sparsenal(X,y,family=family,penalty='genlasso',D=D,gamma=0,
      weights=weights,offset=offset,lambda=c(12,4,1),tol=1e-7,
      control = list(sieve=FALSE, fdev=0, devmax=1))
    expect_true(all(f$certified));expect_lte(max(f$kkt),1e-7)
    expect_gt(sum(f$diagnostics$genlasso_component_accepted),0)
    expect_equal(f$diagnostics$genlasso_component_attempted,
      f$diagnostics$genlasso_component_accepted+f$diagnostics$genlasso_component_factor_failed+
      f$diagnostics$genlasso_component_cg_exhausted+f$diagnostics$genlasso_component_guard_failed)
    mu <- predict(f,X,type='response',newoffset=offset)
    expect_true(all(is.finite(mu)))
    fam <- switch(family,binomial=binomial(),poisson=poisson())
    for(j in seq_along(f$lambda)) {
      objective <- sum(fam$dev.resids(y,mu[,j],weights))/2+
        f$lambda[j]*sum(abs(as.numeric(D%*%f$beta[,j])))
      expect_equal(f$objective[j],objective,tolerance=1e-10)
    }
  }
})
