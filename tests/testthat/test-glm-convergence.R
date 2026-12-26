test_that("GLM lasso exposes KKT and convergence for full and sieve paths", {
  set.seed(1101)
  n <- 200
  p <- 25
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(x[, 1] - 0.7 * x[, 2]))
  lambda <- exp(seq(log(0.2), log(0.02), length.out = 8))

  fit_as <- sparsenal(x, y, family = "binomial", lambda = lambda,
                      control = list(sieve = TRUE), tol = 1e-7)
  fit_full <- sparsenal(x, y, family = "binomial", lambda = lambda,
                        control = list(sieve = FALSE), tol = 1e-7)

  for (fit in list(fit_as, fit_full)) {
    expect_length(fit$kkt, length(fit$lambda))
    expect_length(fit$converged, length(fit$lambda))
    expect_type(fit$converged, "logical")
    expect_true(all(is.finite(fit$kkt)))
    expect_true(all(fit$converged))
    expect_lt(max(fit$kkt), 1e-7)
  }
  expect_equal(fit_as$beta, fit_full$beta, tolerance = 1e-10)
})

test_that("GLM native path reports forced iteration exhaustion honestly", {
  set.seed(1102)
  n <- 120
  p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(x[, 1] - x[, 2]))
  xs <- sparsenal:::standardize_inputs(x, y)$Xs
  spec <- sparsenal:::glm_family_spec(binomial())

  path <- sparsenal:::glm_solve_path_cpp(
    xs, y, rep(1, n), rep(0, n),
    code = spec$code, theta = spec$theta, var_power = spec$var_power,
    lambda = 0.01, sigma_init = 1, solver_code = 0L, tol = 1e-12,
    max_irls = 1L, max_outer = 1L, max_inner = 1L,
    sigma_scale = 1.5, sigma_max = 1e6, glm_method = 1L
  )

  expect_false(path$converged[1])
  expect_true(is.finite(path$kkt[1]))
  expect_gt(path$kkt[1], 1e-12)
})

test_that("GLM residuals describe the returned iterate after budget exhaustion", {
  set.seed(1102)
  n <- 120; p <- 20
  x <- matrix(rnorm(n*p),n,p)
  y <- rbinom(n,1,plogis(x[,1]-x[,2]))
  xs <- standardize_inputs(x,y)$Xs
  spec <- glm_family_spec(binomial())
  for (method in 0:2) {
    path <- glm_solve_path_cpp(xs,y,rep(1,n),rep(0,n),
      code=spec$code,theta=spec$theta,var_power=spec$var_power,
      lambda=.01,sigma_init=1,solver_code=0L,tol=1e-12,
      max_irls=1L,max_outer=1L,max_inner=1L,sigma_scale=1.5,
      sigma_max=1e6,glm_method=method)
    beta <- as.numeric(path$beta)
    mu <- plogis(path$a0+as.numeric(xs%*%beta))
    score <- mu-y
    g <- as.numeric(crossprod(xs,score))/n
    z <- beta-g
    prox <- sign(z)*pmax(0,abs(z)-.01)
    expected <- max(sqrt(sum((beta-prox)^2)),abs(mean(score))) /
      (1+sqrt(sum(beta^2))+sqrt(sum(g^2)))
    expect_equal(path$kkt[1],expected,tolerance=1e-12)
    expect_false(path$converged[1])
  }
})

test_that("GLM diagnostics are trimmed with early-stopped paths", {
  set.seed(1103)
  n <- 180
  p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(1.5 * x[, 1] - x[, 2]))

  fit <- sparsenal(x, y, family = "binomial", nlambda = 30,
                   control = list(fdev = 1, devmax = 2))
  expect_lt(length(fit$lambda), 30)
  expect_length(fit$kkt, length(fit$lambda))
  expect_length(fit$converged, length(fit$lambda))
})

test_that("zero coefficient residual cannot certify an unsettled GLM intercept", {
  n <- 40
  x <- matrix(0,n,2)
  y <- rep(3,n)
  off <- seq(-.5,.5,length.out=n)
  spec <- glm_family_spec(poisson())
  for (solve in list(glm_solve_path_cpp,glm_sieve_path_cpp)) {
    path <- solve(x,y,rep(1,n),off,
      code=spec$code,theta=spec$theta,var_power=spec$var_power,
      lambda=.1,sigma_init=1,solver_code=0L,tol=1e-10,
      max_irls=1L,max_outer=1L,max_inner=1L,sigma_scale=1.5,
      sigma_max=1e6,glm_method=1L)
    score <- exp(path$a0+off)-y
    expect_equal(as.numeric(path$beta),rep(0,2),tolerance=0)
    expect_equal(path$kkt[1],abs(mean(score)),tolerance=1e-12)
    expect_gt(path$kkt[1],1e-5)
    expect_false(path$converged[1])
  }
})
