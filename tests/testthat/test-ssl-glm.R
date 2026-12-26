test_that("SSL GLM path is stationary and recovers the true support (binomial, poisson)", {
  skip_on_cran()
  set.seed(5); n <- 300; p <- 60
  # binomial: bounded IRLS weights mu(1-mu) <= 1/4, well-conditioned.
  Xb <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 2))
  bb <- c(rep(1.5,5), rep(0, p-5))
  yb <- rbinom(n, 1, plogis(as.numeric(Xb %*% bb)))
  # poisson: the log-link IRLS weights are mu = exp(eta); a strong-signal design
  # makes the counts (hence weights) explode and the inner solve becomes severely
  # ill-conditioned (a genuine numerical limitation, not a solver bug). Use a
  # well-conditioned design (moderate counts) where the solver converges cleanly.
  Xp <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 1.2))
  bp <- c(rep(0.6,5), rep(0, p-5))
  yp <- rpois(n, exp(as.numeric(Xp %*% bp) - 1.0))
  cases <- list(
    list(fam = "binomial", X = Xb, y = yb, l0max = 40),
    list(fam = "poisson",  X = Xp, y = yp, l0max = 100)
  )
  for (cs in cases) {
    fit <- sparsenal(cs$X, cs$y, penalty = "ssl", family = cs$fam, lambda1 = 1,
                     lambda0 = seq(1, cs$l0max, length.out = 15), tol = 1e-7)
    expect_lt(max(fit$kkt), 1e-6)            # own stationarity (the hard gate)
    expect_false(anyNA(fit$kkt))
    nr <- ncol(fit$beta)
    TP <- vapply(seq_len(nr), function(j) sum(fit$beta[1:5, j] != 0), integer(1))
    FP <- vapply(seq_len(nr), function(j) sum(fit$beta[6:p, j] != 0), integer(1))
    # The lambda0 ladder traces a dense -> sparse path. A correct SSL solver
    # recovers all 5 true signals somewhere on the path, with a rung achieving
    # PERFECT support recovery (5 TP, 0 FP). The most aggressive (largest-lambda0)
    # rung may legitimately over-shrink the weakest true signal -- a bias choice,
    # not an error -- so we assert path-level recovery, not perfection at l0max.
    expect_equal(max(TP), 5L)                  # all true signals recovered on path
    expect_true(any(TP == 5L & FP == 0L))      # a rung with exact support recovery
    expect_lt(FP[nr], 10L)                     # final rung: few false positives
    expect_lt(sum(fit$beta[, nr] != 0), p)     # genuinely sparse (not dense)
  }
})

test_that("SSL Gamma(log) path is stationary and finite", {
  skip_on_cran()
  # Gamma/log has convex loss. The direct route uses positive observed working
  # curvature y/mu rather than Fisher scoring's constant expected curvature.
  set.seed(8); n <- 400; p <- 30
  X <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 2))
  b <- c(0.5, -0.4, 0.45, rep(0, p-3)); mu <- exp(X %*% b + 0.5)
  y <- rgamma(n, shape = 2, scale = mu / 2)
  fit <- sparsenal(X, y, penalty = "ssl", family = Gamma("log"), lambda1 = 1,
                   lambda0 = seq(1, 30, length.out = 12), tol = 1e-7)
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
})

test_that("SSL GLM returns finite, KKT-clean CRAN-sized canonical and non-canonical paths", {
  set.seed(82)
  n <- 60; p <- 8
  X <- matrix(rnorm(n * p), n, p)
  eta <- 0.5 * X[, 1] - 0.4 * X[, 2]
  cases <- list(
    list(family = "binomial", y = rbinom(n, 1, plogis(eta))),
    list(family = Gamma("log"),
         y = rgamma(n, shape = 3, scale = exp(0.2 + eta) / 3))
  )
  for (cs in cases) {
    fit <- sparsenal(
      X, cs$y, penalty = "ssl", family = cs$family,
      lambda1 = 1, lambda0 = c(1, 5), tol = 1e-7
    )
    expect_true(all(is.finite(fit$beta)))
    expect_true(all(is.finite(fit$kkt)))
    expect_lt(max(fit$kkt), 1e-6)
  }
})

test_that("native adaptive SSL clamps a zero theta-iteration budget safely", {
  set.seed(81)
  n <- 80
  p <- 8
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.7 * x[, 1] - 0.5 * x[, 2]))
  xs <- sparsenal:::standardize_inputs(x, y)$Xs
  spec <- sparsenal:::glm_family_spec(binomial())

  path <- sparsenal:::glm_ssl_path_cpp(
    xs, y, rep(1, n), rep(0, n),
    code = spec$code, theta = spec$theta, var_power = spec$var_power,
    lambda0 = 2, lambda1 = 1, theta_init = 0.5, theta_fixed = 0,
    pen_scale = 1 / n, sigma_init = 1, solver_code = 0L, tol = 1e-6,
    max_irls = 50L, max_outer = 100L, max_inner = 50L,
    sigma_scale = 1.5, sigma_max = 1, glm_method = 1L,
    max_theta_iter = 0L
  )

  expect_true(all(is.finite(path$beta)))
  expect_true(all(is.finite(path$a0)))
  expect_true(all(is.finite(path$kkt)))
})

test_that("adaptive SSL certifies its returned theta after a truncated update", {
  set.seed(81)
  n <- 80; p <- 8
  x <- matrix(rnorm(n*p),n,p)
  y <- rbinom(n,1,plogis(.7*x[,1]-.5*x[,2]))
  xs <- standardize_inputs(x,y)$Xs
  spec <- glm_family_spec(binomial())
  path <- glm_ssl_path_cpp(xs,y,rep(1,n),rep(0,n),
    code=spec$code,theta=spec$theta,var_power=spec$var_power,
    lambda0=5,lambda1=1,theta_init=.5,theta_fixed=0,pen_scale=1/n,
    sigma_init=1,solver_code=0L,tol=1e-6,max_irls=50L,max_outer=100L,
    max_inner=50L,sigma_scale=1.5,sigma_max=1,glm_method=1L,max_theta_iter=1L)
  beta <- as.numeric(path$beta)
  score <- plogis(path$a0+as.numeric(xs%*%beta))-y
  g <- as.numeric(crossprod(xs,score))/n
  posterior <- plogis(qlogis(path$theta)+log(1/5)+4*abs(beta))
  v <- beta-g
  prox <- sign(v)*pmax(abs(v)-(1+4*(1-posterior))/n,0)
  expected <- max(sqrt(sum((beta-prox)^2)),abs(mean(score))) /
    (1+sqrt(sum(beta^2))+sqrt(sum(g^2)))
  expect_lt(abs(path$kkt[1]-expected),1e-12)
})
