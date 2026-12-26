# MCP and TWIN on a dense design by coordinate descent on a working set
# (inst/include/coordinate_block_path.h) and, for the GLMs, with bounds on the
# scores and curvatures of the other predictors (glm_active_newton.h).

coordinate_data <- function(n, p, seed, noise = 1) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  eta <- as.numeric(x[, 1:5] %*% c(1.5, -1.2, 1, -1, 0.8))
  list(x = x, eta = eta, y = eta + noise * rnorm(n))
}

# The value of the penalized least squares criterion, from the original data.
coordinate_objective <- function(d, fit, pen) {
  s <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  vapply(seq_along(fit$lambda), function(k) {
    b <- as.numeric(fit$beta[, k])
    mean((d$y - fit$a0[k] - d$x %*% b)^2) / 2 + sum(pen(abs(b * s), fit$lambda[k]))
  }, 0)
}
mcp_value <- function(t, l, gamma = 3) ifelse(t <= gamma * l, l * t - t^2 / (2 * gamma), gamma * l^2 / 2)

test_that("Gaussian MCP and TWIN points are certified on tall and wide designs", {
  for (dims in list(c(200, 40), c(100, 100), c(80, 400))) for (pen in c("mcp", "twin.a", "twin.b")) {
    d <- coordinate_data(dims[1], dims[2], 20270501 + dims[2])
    fit <- sparsenal(d$x, d$y, penalty = pen, nlambda = 25, lambda.min.ratio = 0.05)
    expect_true(all(fit$certified), info = paste(pen, dims[2]))
    w <- rexp(dims[1])
    fit <- sparsenal(d$x, d$y, penalty = pen, weights = w, nlambda = 25, lambda.min.ratio = 0.05)
    expect_true(all(fit$certified), info = paste(pen, dims[2], "weights"))
  }
})

test_that("the reported objective is the criterion of the original problem", {
  d <- coordinate_data(100, 300, 20270511)
  fit <- sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 25, lambda.min.ratio = 0.05)
  expect_equal(as.numeric(fit$objective), coordinate_objective(d, fit, mcp_value), tolerance = 1e-8)
})

test_that("the earlier engine gives the same well separated solutions", {
  d <- coordinate_data(300, 50, 20270521, noise = 0.3)
  for (pen in c("mcp", "twin.b")) {
    new <- sparsenal(d$x, d$y, penalty = pen, nlambda = 20, lambda.min.ratio = 0.2, tol = 1e-9)
    old <- withr::with_envvar(c(SSNAL_COORDINATE_DESIGN = "0"),
      sparsenal(d$x, d$y, penalty = pen, nlambda = 20, lambda.min.ratio = 0.2, tol = 1e-9))
    expect_equal(new$lambda, old$lambda, tolerance = 1e-12)
    k <- length(new$lambda)
    expect_equal(as.numeric(new$beta[, k]), as.numeric(old$beta[, k]), tolerance = 1e-6)
  }
})

test_that("the first point of an MCP path is exactly zero", {
  for (seed in c(20261530, 20270561:20270570)) {
    set.seed(seed)
    x <- matrix(rnorm(100 * 20), 100); y <- rnorm(100)
    expect_true(all(sparsenal(x, y, penalty = "mcp", nlambda = 3)$beta[, 1] == 0))
  }
})

test_that("penalty factors of zero leave predictors unpenalized", {
  d <- coordinate_data(100, 300, 20270531)
  pf <- rep(1, 300); pf[7:8] <- 0
  for (pen in c("mcp", "twin.b")) {
    fit <- sparsenal(d$x, d$y, penalty = pen, penalty.factor = pf, nlambda = 20, lambda.min.ratio = 0.1)
    expect_true(all(fit$certified))
    r <- d$y - predict(fit, d$x)
    expect_lt(max(abs(crossprod(d$x[, 7:8], r))) / 100, 1e-5)
  }
})

test_that("TWIN points are certified without standardization", {
  d <- coordinate_data(100, 200, 20270541)
  x <- sweep(d$x, 2, exp(rnorm(200, 0, 0.6)), "*")
  for (pen in c("twin.a", "twin.b")) {
    fit <- sparsenal(x, d$y, penalty = pen, standardize = FALSE, nlambda = 20, lambda.min.ratio = 0.1)
    expect_true(all(fit$certified))
  }
})

test_that("bounds do not change GLM solutions with the Fisher weights", {
  skip_on_cran()
  d <- coordinate_data(200, 400, 20270551)
  y <- list(binomial = rbinom(200, 1, plogis(d$eta)), poisson = rpois(200, exp(0.4 * d$eta)),
            Gamma = rgamma(200, 3, 3 / exp(0.4 * d$eta)))
  family <- list(binomial = binomial(), poisson = poisson(), Gamma = Gamma("log"))
  for (f in names(y)) for (pen in c("mcp", "twin.b")) {
    run <- function() sparsenal(d$x, y[[f]], family = family[[f]], penalty = pen, nlambda = 12, lambda.min.ratio = 0.3)
    new <- run()
    old <- withr::with_envvar(c(SSNAL_GLM_SCORE_BOUNDS = "0"), run())
    k <- seq_len(min(length(new$lambda), length(old$lambda)))
    expect_equal(sum(new$certified), sum(old$certified), info = paste(f, pen))
    # A different stationary point is possible in principle, not a worse one here.
    expect_lt(max(new$objective[k] / old$objective[k]), 1 + 1e-6)
  }
})
