# Independent scalar objective oracle. A dense scan finds every candidate
# basin; bounded optimization refines each basin before comparing with zero.
.ssl_scalar_oracle <- function(a,l0,l1,theta,sigma) {
  pen <- function(z) {
    u <- log1p(-theta)+log(l0/2)-l0*abs(z)
    v <- log(theta)+log(l1/2)-l1*abs(z)
    m <- pmax(u,v)
    -m-log(exp(u-m)+exp(v-m))
  }
  obj <- function(z) .5*(z-abs(a))^2+sigma*pen(z)
  grid <- seq(0,abs(a),length.out=4001)
  values <- obj(grid)
  idx <- which(values[2:4000]<=values[1:3999] & values[2:4000]<=values[3:4001])+1L
  candidates <- c(0,abs(a),vapply(idx,function(k)
    optimize(obj,grid[c(k-1L,k+1L)],tol=1e-12)$minimum,numeric(1)))
  candidates[which.min(obj(candidates))]*sign(a)
}

test_that("SSL prox globally minimizes the stated objective across curvature regimes", {
  cases <- expand.grid(l0=c(2,7,20,100),theta=c(.1,.5,.9),sigma=c(.01,.1,1))
  for (k in seq_len(nrow(cases))) {
    cfg <- cases[k,]
    args <- c(.03,.2,.8,1.8,3,5,-3)
    got <- sparsenal:::.ssl_prox_check(args,lambda0=cfg$l0,lambda1=1,
                                     theta=cfg$theta,sigma=cfg$sigma)
    ref <- vapply(args,.ssl_scalar_oracle,numeric(1),l0=cfg$l0,l1=1,
                  theta=cfg$theta,sigma=cfg$sigma)
    expect_equal(got$prox,ref,tolerance=2e-7)
  }
  # Confirmed audit failure: the threshold upper bound incorrectly selected zero.
  audit <- data.frame(l0=5,theta=.9,sigma=1,a=1.93984083872009)
  expect_equal(sparsenal:::.ssl_prox_check(audit$a,lambda0=audit$l0,lambda1=1,
               theta=audit$theta,sigma=audit$sigma)$prox,
               .ssl_scalar_oracle(audit$a,audit$l0,1,audit$theta,audit$sigma),tolerance=2e-7)
})

test_that("SSL prox Jacobian matches a finite difference", {
  # Use a regime with several active coords and a non-trivial (>1) slope so the
  # FD comparison actually exercises the implicit-differentiation formula, not
  # just the inactive (jac = 0) branch.
  l0 <- 7; l1 <- 1; theta <- 0.5
  arg <- c(0.05, 0.4, 1, 2, 3.4, 4, 6, -3.4, -5)
  for (sigma in c(.1,1,2)) {
    got <- sparsenal:::.ssl_prox_check(arg, lambda0 = l0, lambda1 = l1,
                                       theta = theta, sigma = sigma)
    num <- vapply(arg, function(a) {
      h <- 1e-6
      p1 <- sparsenal:::.ssl_prox_check(a + h, lambda0 = l0, lambda1 = l1,
                                        theta = theta, sigma = sigma)$prox
      p0 <- sparsenal:::.ssl_prox_check(a - h, lambda0 = l0, lambda1 = l1,
                                        theta = theta, sigma = sigma)$prox
      (p1 - p0) / (2 * h)
    }, numeric(1))
    expect_equal(got$jac, num, tolerance = 1e-4)
  }
})

test_that("SSL chooses the true objective switch instead of a threshold upper bound", {
  l0 <- 7; l1 <- 1; theta <- .5; sigma <- 1
  pen <- function(z) -log((1-theta)*l0/2*exp(-l0*z)+theta*l1/2*exp(-l1*z))
  gap <- function(a) optimize(function(z) .5*(z-a)^2+sigma*pen(z),
                              c(.5,4),tol=1e-12)$objective-(.5*a^2+sigma*pen(0))
  boundary <- uniroot(gap,c(2,4),tol=1e-11)$root
  got <- sparsenal:::.ssl_prox_check(c(boundary-1e-5,boundary+1e-5),
                                   lambda0=l0,lambda1=l1,theta=theta,sigma=sigma)
  expect_equal(got$prox[1],0)
  expect_gt(got$prox[2],.5)
  # Equal mixture rates reduce to the ordinary lasso, including the Jacobian.
  equal <- sparsenal:::.ssl_prox_check(c(-2,.1,3),lambda0=1,lambda1=1,theta=.2,sigma=.5)
  expect_equal(equal$prox,c(-1.5,0,2.5))
  expect_equal(equal$jac,c(1,0,1))
})

# ---------------------------------------------------------------------------
# SSL Gaussian PATH gates (T6): the SSLPenalty is now wired into the Gaussian
# SSNAL path via ssnal_ssl_path_cpp (lambda0 ladder + theta outer loop). Both
# gates are NON-CONVEX: certified by OBJECTIVE (a common ssl_obj scoring BOTH
# solvers' fitted betas, so the log-mixture constant cancels) + sparsenal's own
# relative-KKT < 1e-6, never by coefficient agreement. ssl_obj matches SSLASSO's
# loss scaling: (1/n)[1/2 RSS + pen_SSL(beta_std)] on the centered design
# (verified: SSLASSO's beta is a local min of ssl_obj, objA = n*ssl_obj exactly).

test_that("SSL Gaussian (FIXED theta) reaches an objective no worse than SSLASSO::separable (standardized objective, general design)", {
  skip_if_not_installed("SSLASSO")
  skip_on_cran() # external nonconvex oracle; native prox/path gates remain
  set.seed(3); n <- 150; p <- 80
  Z <- matrix(rnorm(n*p), n, p); common <- rnorm(n)
  X <- (Z + 0.6*common) %*% diag(runif(p, 0.3, 2))
  b <- c(2, -1.6, 1.3, rep(0, p-3))
  y <- as.numeric(X %*% b + rnorm(n, sd=0.5))
  sdj <- sqrt(colSums(scale(X, center=TRUE, scale=FALSE)^2)/n)
  l1 <- 1; l0 <- 20; th <- 0.3
  ssl_obj <- function(b0, beta) {              # common objective, both solvers
    r <- y - b0 - X %*% beta
    bs <- abs(as.numeric(beta)) * sdj
    psi <- function(z,l) (l/2)*exp(-l*z)
    pen <- -sum(log((1-th)*psi(bs,l0) + th*psi(bs,l1)))
    as.numeric(0.5/n * sum(r^2) + pen/n)        # match SSLASSO's loss scaling
  }
  ref <- SSLASSO::SSLASSO(X, y, penalty="separable", variance="fixed",
                          lambda1=l1, lambda0=l0, theta=th)
  fit <- sparsenal(X, y, penalty="ssl", lambda1=l1, lambda0=l0, theta=th, tol=1e-7)
  o_ref <- ssl_obj(ref$intercept[length(ref$lambda0)], ref$beta[, ncol(ref$beta)])
  o_ss  <- ssl_obj(fit$a0, as.numeric(fit$beta))
  expect_lte(o_ss, o_ref + 1e-3)
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
})

test_that("SSL adaptive theta-loop converges and recovers sparsity", {
  set.seed(4); n <- 100; p <- 50
  X <- matrix(rnorm(n*p), n, p); b <- c(rep(2,5), rep(0, p-5))
  y <- as.numeric(X %*% b + rnorm(n, sd=0.5))
  fit <- sparsenal(X, y, penalty="ssl", lambda1=1,
                   lambda0=c(1, 15, 30, 50), tol=1e-7)
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
  th <- attr(fit, "theta"); if (!is.null(th)) expect_true(all(th > 0 & th < 1))
  # at the largest lambda0 the support should be ~sparse (a handful), not everything
  nz_final <- sum(as.numeric(fit$beta[, ncol(fit$beta)]) != 0)
  expect_lt(nz_final, p/2)
})
test_that("adaptive SSL inclusion probabilities remain stable for large coefficients", {
  A <- diag(1,2)
  b <- c(1000,1200)
  args <- list(A=A,b=b,lambda0=5,lambda1=1,theta_init=.1,theta_fixed=0,
               pen_scale=1,sigma_init=1,solver_code=0L,tol=1e-8,
               max_theta_iter=1L)
  fit <- do.call(ssnal_ssl_path_cpp,args)
  # Both Laplace densities underflow here; log posterior odds still imply
  # inclusion probability one. The implemented pseudocount update is 3/4.
  expect_equal(as.numeric(fit$theta),.75,tolerance=1e-12)
  expect_equal(as.numeric(fit$beta),b-1,tolerance=1e-7)
  expect_lt(max(fit$kkt),1e-8)
  args$max_theta_iter <- 0L
  zero_budget <- do.call(ssnal_ssl_path_cpp,args)
  expect_equal(zero_budget$beta,fit$beta,tolerance=0)
  expect_equal(zero_budget$theta,fit$theta,tolerance=0)
})

test_that("the SSL rung lambda0 = lambda1 converges at the lasso rate", {
  # At lambda0 = lambda1 the SSL penalty equals lambda1 |beta| plus a constant,
  # so the rung is a convex lasso and its proximal step needs no curvature cap.
  # A fixed cap of 1 on sigma made this rung take about 1,000 SSNAL iterations.
  set.seed(20261108)
  n <- 100; p <- 400; z <- rnorm(n)
  x <- scale(sqrt(0.5) * z + sqrt(0.5) * matrix(rnorm(n * p), n, p))
  beta <- numeric(p); beta[1:5] <- c(1, -1, 0.8, -0.6, 0.5)
  y <- drop(x %*% beta) + rnorm(n)
  fit <- sparsenal(x, y, penalty = "ssl", lambda1 = 1, theta = 0.5, lambda0 = c(1, 10, 50), tol = 1e-6)
  expect_true(all(fit$kkt <= 1e-6))
  expect_true(all(fit$certified))
  expect_lt(fit$npasses[1], 100)
})

test_that("the convex SSL rung continues SSNAL when its duality gap fails", {
  # At lambda0 = lambda1 and a loose tolerance, SSNAL can stop on the
  # stationarity residual with a relative duality gap far above tol (here
  # about 1e-2 at tol = 1e-4). The engine then runs one more SSNAL round at a
  # tenfold tighter residual, which leaves the certificate a short polish.
  # The seed was chosen to reproduce the failing gap.
  set.seed(20261209)
  n <- 200; p <- 1000; z <- rnorm(n)
  X <- scale(sqrt(0.5) * z + sqrt(0.5) * matrix(rnorm(n * p), n, p))
  beta <- numeric(p); beta[1:10] <- runif(10, 0.5, 1) * sample(c(-1, 1), 10, TRUE)
  y <- drop(X %*% beta) + rnorm(n)
  eng <- ssnal_ssl_path_cpp(A = X / sqrt(n), b = (y - mean(y)) / sqrt(n), lambda0 = 1, lambda1 = 1,
                            theta_init = 0.5, theta_fixed = 0.5, pen_scale = 1 / n, sigma_init = 1,
                            solver_code = 0L, tol = 1e-4)
  expect_lte(eng$kkt[1], 1e-5)
  fit <- sparsenal(X, y, penalty = "ssl", lambda1 = 1, theta = 0.5, lambda0 = c(1, 20), tol = 1e-4)
  expect_true(all(fit$certified))
  expect_true(all(fit$local_gap <= 1e-4))
})
