.theta_objective_oracle <- function(th,b,l0,l1) {
  a <- log(th)+log(l1/2)-l1*abs(b)
  c <- log1p(-th)+log(l0/2)-l0*abs(b)
  m <- pmax(a,c)
  -sum(m+log(exp(a-m)+exp(c-m)))-log(th)-log1p(-th)
}

test_that("conditional SSL theta globally optimizes the unchanged joint target", {
  set.seed(907002)
  for (p in c(1,8,100)) for (equal in c(FALSE,TRUE)) {
    b <- c(rep(0,p%/%2),rnorm(p-p%/%2,sd=2)); l0 <- if (equal) 1 else 20
    oracle <- optimize(.theta_objective_oracle,c(1e-10,1-1e-10),
      b=b,l0=l0,l1=1,tol=1e-12)
    for (initial in c(.001,.5,.999)) {
      r <- .ssl_theta_check(b,l0,1,initial)
      expect_lt(r$residual,2e-12)
      expect_equal(r$theta,oracle$minimum,tolerance=2e-7)
      expect_equal(r$objective,oracle$objective,tolerance=1e-10)
      expect_lte(r$objective,.theta_objective_oracle(initial,b,l0,1)+1e-10)
      expect_lte(r$diagnostics$theta_inner_iterations,128)
      if (equal) expect_equal(r$theta,.5,tolerance=0)
    }
  }
  r <- .ssl_theta_check(c(1000,1200),5,1,.1)
  expect_equal(r$theta,.75,tolerance=1e-12)
  expect_lt(r$residual,1e-12)
})

test_that("native proximal merit derivatives match the actual Newton residual", {
  set.seed(907003)
  A <- matrix(rnorm(12),3,4); b <- rnorm(3); x <- rnorm(4); y <- rnorm(3)
  for (penalty in 0:5) {
    f <- function(yy) .proximal_merit_check(A,b,x,yy,penalty,.2,.05)
    fd <- vapply(1:3,function(i) {
      d <- rep(0,3); d[i] <- 1e-5
      (f(y+d)$value-f(y-d)$value)/2e-5
    },numeric(1))
    expect_equal(fd,as.numeric(f(y)$gradient),tolerance=2e-7)
    if (penalty==0) expect_equal(f(y)$value,f(y)$legacy_value,tolerance=1e-12)
  }
  # The original reproducible MCP mismatch (-.26 vs -.20) is repaired.
  f <- function(y) .proximal_merit_check(matrix(1),0,.4,y,1L,.2,.5)
  derivative <- (f(.1+1e-5)$value-f(.1-1e-5)$value)/2e-5
  legacy <- (f(.1+1e-5)$legacy_value-f(.1-1e-5)$legacy_value)/2e-5
  expect_equal(legacy,-.26,tolerance=1e-9)
  expect_equal(derivative,-.20,tolerance=1e-9)
  expect_equal(derivative,as.numeric(f(.1)$gradient),tolerance=1e-9)
})

test_that("proximal-envelope values stay continuous across nonconvex switches", {
  # SSL's scalar prox has a jump here. The conjugate envelope has equal values
  # at the two global scalar minimizers, unlike the former norm-only merit.
  l0 <- 5; l1 <- 1; th <- .9; sigma <- 1
  jump <- uniroot(function(v) {
    u <- optimize(function(z) .5*(z-v)^2+sigma*
      .theta_objective_oracle(th,z,l0,l1),c(.3,3),tol=1e-12)
    u$objective-(.5*v^2+sigma*.theta_objective_oracle(th,0,l0,l1))
  },c(1.5,2.5),tol=1e-10)$root
  f <- function(v) .proximal_merit_check(matrix(1),0,0,-v/sigma,2L,
    0,sigma,lambda0=l0,lambda1=l1,theta=th)
  left <- f(jump-1e-7); right <- f(jump+1e-7)
  expect_gt(abs(left$prox-right$prox),.2)
  expect_lt(abs(left$value-right$value),1e-6)
  expect_gt(abs(left$legacy_value-right$legacy_value),.1)
})

test_that("sparse genlasso uses actual dimensions and agrees with independent convex objectives", {
  skip_on_cran()
  skip_if_not_installed("CVXR")
  skip_if_not_installed("withr")
  # The sparse fits use the engine behind the active-set solver and the exact graph solver, the dense ones the default.
  engine <- function(code) withr::with_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1", SSNAL_GRAPH_EXACT = "0"), code)
  set.seed(907004)
  p <- 8
  D <- .as_dgC_matrix(rbind(as.matrix(fusion_matrix_1d(p)),c(1,rep(0,p-2),-1)))
  for (n in c(p,3*p)) for (gamma in c(0,.3)) {
    X <- Matrix::sparseMatrix(i=seq_len(n),j=rep(seq_len(p),length.out=n),
      x=runif(n,.5,1.5),dims=c(n,p))
    y <- rnorm(n); lam <- c(.7,.2)
    f <- engine(sparsenal(X,y,penalty="genlasso",D=D,gamma=gamma,lambda=lam,
      tol=1e-8,control = list(sieve=FALSE, fdev=0, devmax=2)))
    dense <- sparsenal(as.matrix(X),y,penalty="genlasso",D=D,gamma=gamma,
      lambda=lam,tol=1e-8,control = list(sieve=FALSE, fdev=0, devmax=2))
    expect_match(f$diagnostics$solver_route,"sparse-z")
    expect_equal(f$diagnostics$dense_fallback,c(0,0))
    expect_true(all(f$certified))
    expect_equal(f$objective,dense$objective,tolerance=1e-7)
    expect_equal(as.matrix(f$beta),as.matrix(dense$beta),tolerance=2e-6)
    oracles <- numeric(2)
    for (j in 1:2) {
      bv <- CVXR::Variable(p)
      problem <- CVXR::Problem(CVXR::Minimize(.5*CVXR::sum_squares(as.matrix(X)%*%bv-y)+
        lam[j]*(CVXR::p_norm(as.matrix(D)%*%bv,1)+gamma*CVXR::p_norm(bv,1))))
      oracle <- CVXR::psolve(problem,solver="CLARABEL",tol_gap_abs=1e-9,
        tol_gap_rel=1e-9,tol_feas=1e-9)
      expect_lt(abs(f$objective[j]-oracle)/(1+abs(oracle)),1e-7)
      oracles[j] <- oracle
    }
    # A truncated solve is either reported uncertified or, for gamma = 0, repaired
    # by the active-set polish into the certified optimum.
    short <- engine(suppressWarnings(sparsenal(X,y,penalty="genlasso",D=D,gamma=gamma,
      lambda=.2,tol=1e-10,control=list(max_outer=1,max_inner=1))))
    if (short$certified) {
      expect_true(short$polished)
      expect_lt(abs(short$objective-oracles[2])/(1+abs(oracles[2])),1e-7)
    } else expect_false(short$certified)
  }
})

test_that("wide and filled sparse genlasso explicitly take the dense fallback", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1"))
  set.seed(907005)
  for (n in c(4,20)) {
    p <- 8; X <- if (n==4) Matrix::sparseMatrix(i=1:4,j=1:4,x=rep(1,4),dims=c(n,p))
      else .as_dgC_matrix(matrix(rnorm(n*p),n,p))
    y <- rnorm(n); D <- fusion_matrix_1d(p)
    a <- list(y=y,penalty="genlasso",D=D,gamma=.2,lambda=.4,sieve=FALSE)
    f <- do.call(sparsenal,exported_args(c(list(x=X),a)))
    d <- do.call(sparsenal,exported_args(c(list(x=as.matrix(X)),a)))
    expect_equal(f$diagnostics$dense_fallback,1)
    # sparse and dense inputs take different arithmetic before the fallback,
    # so the two fits agree to rounding rather than bit for bit
    expect_equal(f$beta,d$beta,tolerance=1e-9)
    expect_lt(max(abs(f$kkt-d$kkt)),1e-10)
  }
})
