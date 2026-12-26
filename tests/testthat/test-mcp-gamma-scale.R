# GLM MCP and group MCP: gamma relative to the curvature of the loss at the
# intercept-only fit (gamma_scale = "curvature"), or as given ("none").

mcp_scale_data <- function(fam, n = 200, p = 30) {
  set.seed(5120)
  x <- matrix(rnorm(n * p), n)
  eta <- as.numeric(x[, 1:3] %*% c(1, -1, .7))
  y <- if (fam == "binomial") rbinom(n, 1, plogis(eta - 1)) else rpois(n, exp(.5 * eta + 1))
  list(x = x, y = y, w = runif(n, .5, 1.5), off = runif(n, -.3, .3), g = rep(1:10, each = 3))
}

test_that("the scaled gamma equals gamma divided by the null working weight", {
  for (fam in c("binomial", "poisson")) for (pen in c("mcp", "groupmcp")) {
    d <- mcp_scale_data(fam)
    m <- mean(d$y)
    c0 <- if (fam == "binomial") m * (1 - m) else m
    f <- function(...) sparsenal(d$x, d$y, family = fam, penalty = pen, nlambda = 15,
      lambda.min.ratio = .1, groups = if (pen == "groupmcp") d$g, ...)
    a <- f(gamma = 3)
    b <- f(gamma = a$gamma_effective, gamma_scale = "none")
    expect_equal(a$gamma_effective, 3 / c0, tolerance = 1e-8)
    expect_identical(a$gamma, 3)
    expect_identical(f()$gamma_effective, a$gamma_effective)   # default gamma
    expect_equal(as.matrix(a$beta), as.matrix(b$beta))
    expect_equal(a$objective, b$objective)
    expect_true(all(a$certified))
    # Objective recomputed from its definition.
    k <- length(a$lambda)
    lam <- a$lambda[k]
    s <- as.matrix(a$beta)[, k] * a$fit_spec$scale
    eta <- a$a0[k] + as.numeric(d$x %*% a$beta[, k])
    fo <- if (fam == "binomial") binomial() else poisson()
    u <- if (pen == "mcp") abs(s) else sqrt(as.numeric(rowsum(s^2, d$g)))
    mu <- if (pen == "mcp") lam else lam * sqrt(3)
    ga <- 3 / c0
    P <- sum(ifelse(u <= ga * mu, mu * u - u^2 / (2 * ga), ga * mu^2 / 2))
    expect_equal(a$objective[k], sum(fo$dev.resids(d$y, fo$linkinv(eta), 1)) / (2 * length(d$y)) + P,
                 tolerance = 1e-8)
  }
})

test_that("weights and offsets enter the null working weight", {
  d <- mcp_scale_data("binomial")
  a <- sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", weights = d$w, offset = d$off,
                 nlambda = 8, lambda.min.ratio = .2)
  g <- suppressWarnings(glm(d$y ~ 1, family = binomial(), weights = d$w / mean(d$w), offset = d$off,
                             control = list(epsilon = 1e-13)))
  expect_equal(a$gamma_effective, 3 / mean(g$weights), tolerance = 1e-6)
})

test_that("Gaussian fits are unaffected and folds use their own curvature", {
  d <- mcp_scale_data("binomial")
  yg <- d$x[, 1] + rnorm(200)
  a <- sparsenal(d$x, yg, penalty = "mcp", nlambda = 10)
  b <- sparsenal(d$x, yg, penalty = "mcp", nlambda = 10, gamma_scale = "none")
  expect_identical(a$beta, b$beta)
  expect_null(a$gamma_effective)

  fo <- rep(1:4, length.out = 200)
  cv <- cv.sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", foldid = fo,
                     nlambda = 10, lambda.min.ratio = .2)
  l <- cv$lambda
  dev <- sapply(1:4, function(k) {
    f <- sparsenal(d$x[fo != k, ], d$y[fo != k], family = "binomial", penalty = "mcp", lambda = l)
    eta <- sweep(as.matrix(d$x[fo == k, ] %*% f$beta), 2, f$a0, "+")
    colMeans(2 * (log1p(exp(eta)) - d$y[fo == k] * eta))
  })
  expect_equal(cv$cvm[-1], rowMeans(dev)[-1], tolerance = 1e-5)   # the first fit is zero (test-cv-jump.R)
})

test_that("wide logistic MCP cross-validation no longer fails at the default", {
  set.seed(31011 + 1000)
  n <- 200
  p <- 1000
  x <- matrix(rnorm(n * p), n)
  for (j in 2:p) x[, j] <- .5 * x[, j - 1] + sqrt(.75) * x[, j]
  b <- numeric(p)
  b[round(seq(1, p, len = 10))] <- c(.6, -.6)
  eta <- as.numeric(x %*% b)
  rnorm(n)
  y <- rbinom(n, 1, plogis(eta))
  rpois(n, exp(pmin(eta / 2, 3)))
  fo <- sample(rep(1:5, length.out = n))
  textbook <- function() suppressWarnings(cv.sparsenal(x, y, family = "binomial", penalty = "mcp",
                                                       foldid = fo, gamma_scale = "none"))
  # The coordinate descent engine certifies no lambda in every fold here.
  expect_error(withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"), textbook()), "No lambda is certified")
  expect_true(is.finite(textbook()$lambda.min))
  cv <- suppressWarnings(cv.sparsenal(x, y, family = "binomial", penalty = "mcp", foldid = fo))
  expect_true(is.finite(cv$lambda.min))
})
