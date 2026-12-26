.gf_independent_certificate <- function(A,b,D,gid,w,lambda,beta,z) {
  grad <- as.numeric(crossprod(A,A %*% beta-b))
  stationarity <- max(abs(grad+as.numeric(crossprod(D,z)))) /
    (1+max(abs(beta))+max(abs(crossprod(A,b))))
  u <- as.numeric(D %*% beta)
  normal <- feasible <- numeric(length(w))
  for (g in seq_along(w)) {
    ii <- which(gid==g-1L)
    v <- u[ii]+z[ii]; norm <- sqrt(sum(v^2)); rad <- lambda*w[g]
    prox <- if (norm>rad) (1-rad/norm)*v else rep(0,length(ii))
    normal[g] <- sqrt(sum((u[ii]-prox)^2))/(1+sqrt(sum(u[ii]^2)))
    feasible[g] <- max(0,sqrt(sum(z[ii]^2))-rad)/(1+rad)
  }
  c(stationarity=stationarity,complementarity=max(normal),feasibility=max(feasible))
}

test_that("group fusion rejects stationarity without penalty complementarity", {
  A <- diag(1,3); b <- c(2,-1,.5)
  D <- .as_dgC_matrix(rbind(c(1,-1,0),c(0,1,-1),c(-1,0,1)))
  cert <- groupfused_certificate_cpp(A,b,D,0:2,rep(1,3),1,b,rep(0,3))
  expect_equal(cert$stationarity,0)
  expect_gt(cert$complementarity,.1)
  expect_gt(cert$kkt,.1)
  infeasible <- groupfused_certificate_cpp(A,b,D,0:2,rep(1,3),1,b,c(2,0,0))
  expect_gt(infeasible$feasibility,0)
})

test_that("arbitrary-rank group fusion certificates match independent KKT and CVXR", {
  skip_if_not_installed("CVXR")
  set.seed(21071)
  p <- 5L
  chain <- as.matrix(fusion_matrix_1d(p))
  D <- .as_dgC_matrix(rbind(chain,c(-1,0,0,0,1),chain[1,],rep(0,p)))
  gid <- c(0L,0L,1L,1L,2L,3L,3L)
  w <- sqrt(tabulate(gid+1L)); lambda <- c(20,3,.2)
  cases <- list(diag(1,p),matrix(rnorm(9*p),9,p),matrix(rnorm(3*p),3,p))
  for (A in cases) {
    b <- as.numeric(A %*% c(2,2,-1,.5,.5)+rnorm(nrow(A),sd=.1))
    path <- ssnal_groupfused_path_cpp(A,b,D,gid,w,lambda,1,1e-8,
                                     500L,500L,return_dual=TRUE)
    for (j in seq_along(lambda)) {
      cert <- .gf_independent_certificate(A,b,D,gid,w,lambda[j],
                                         path$beta[,j],path$dual[,j])
      reported <- c(path$kkt_stationarity[j],path$kkt_complementarity[j],path$kkt_feasibility[j])
      expect_lt(max(abs(unname(cert)-reported)),1e-12)
      expect_lt(abs(path$kkt[j]-max(cert)),1e-12)
      expect_lt(path$kkt[j],1e-8)
      bv <- CVXR::Variable(p)
      penalty <- 0
      for (g in seq_along(w)) {
        ii <- which(gid==g-1L)
        penalty <- penalty+w[g]*CVXR::p_norm((as.matrix(D)%*%bv)[ii],2)
      }
      problem <- CVXR::Problem(CVXR::Minimize(
        .5*CVXR::sum_squares(A%*%bv-b)+lambda[j]*penalty))
      CVXR::psolve(problem)
      objective <- function(beta) {
        Db <- as.numeric(D%*%beta)
        .5*sum((A%*%beta-b)^2)+lambda[j]*sum(vapply(seq_along(w),
          function(g) w[g]*sqrt(sum(Db[gid==g-1L]^2)),numeric(1)))
      }
      expect_equal(objective(path$beta[,j]),objective(as.numeric(CVXR::value(bv))),
                   tolerance=1e-6)
    }
  }
})

test_that("group fusion validates large row counts without a rank cutoff", {
  set.seed(21072)
  x <- matrix(rnorm(30*3),30,3); y <- x[,1]+rnorm(30)
  D <- Matrix::sparseMatrix(i=integer(),j=integer(),dims=c(3001L,3L))
  fit <- sparsenal(x,y,penalty="groupfused",D=D,d.groups=seq_len(nrow(D)),lambda=1)
  expect_true(all(fit$certificate_valid))
  expect_true(all(fit$certified))
  expect_equal(as.numeric(fit$beta),as.numeric(qr.solve(x,y)),tolerance=1e-7)
})

test_that("zero group weights impose a zero-radius dual ball", {
  set.seed(21073)
  x <- matrix(rnorm(30*4),30,4); y <- rnorm(30)
  D <- fusion_matrix_1d(4)
  fit <- sparsenal(x,y,penalty="groupfused",D=D,d.groups=1:3,
                   group.weights=rep(0,3),lambda=1,tol=1e-8)
  expect_true(all(fit$certified))
  expect_equal(as.numeric(fit$beta),as.numeric(qr.solve(x,y)),tolerance=1e-7)
  expect_equal(fit$kkt_complementarity,0,tolerance=1e-12)
})
