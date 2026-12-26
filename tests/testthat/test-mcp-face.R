# Newton steps for the Gaussian MCP with one factor updated along the path (mcp_face.h).

deep_data <- function(n, p, seed, rho = 0.4) {
  set.seed(seed)
  x <- sqrt(1 - rho) * matrix(rnorm(n * p), n) + sqrt(rho) * rnorm(n)
  b <- numeric(p); b[sample(p, 10)] <- runif(10, 0.3, 1) * sample(c(-1, 1), 10, TRUE)
  list(x = x, y = drop(x %*% b) + rnorm(n))
}

# Largest violation of stationarity on the scale used by the fit.
stationarity <- function(fit, x, y, gamma, pf = rep(1, ncol(x))) {
  n <- length(y); xs <- scale(x, scale = apply(x, 2, function(v) sqrt(mean((v - mean(v))^2)))); yc <- y - mean(y)
  s <- attr(xs, "scaled:scale")
  max(vapply(seq_along(fit$lambda), function(k) {
    b <- as.numeric(fit$beta[, k]) * s; g <- drop(crossprod(xs, yc - xs %*% b)) / n; l <- fit$lambda[k] * pf
    d <- ifelse(b == 0, pmax(abs(g) - l, 0), g - sign(b) * pmax(l - abs(b) / gamma, 0))
    max(abs(d))
  }, 0))
}

test_that("deep MCP paths are certified and stationary for p <= n and p > n", {
  for (size in list(c(150, 150), c(300, 150), c(120, 200))) {
    d <- deep_data(size[1], size[2], 20261225 + sum(size))
    fit <- sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 40, lambda.min.ratio = 0.01, gamma_scale = "none")
    expect_true(all(fit$certified))
    expect_gt(sum(fit$beta[, length(fit$lambda)] != 0), 50)
    expect_lt(stationarity(fit, d$x, d$y, 3), 1e-4)
  }
})

test_that("both Newton versions give the same coefficients on the sparse part of a path", {
  d <- deep_data(200, 150, 20261226)
  fit <- function() sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 20, lambda.min.ratio = 0.2)
  a <- fit()
  b <- withr::with_envvar(c(SSNAL_MCP_FACE = "0"), fit())
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5)
})

test_that("deep MCP paths allow duplicated and unpenalized predictors and a small gamma", {
  d <- deep_data(160, 120, 20261227, rho = 0.8)
  x <- cbind(d$x, d$x[, 1:5]); pf <- rep(1, ncol(x)); pf[c(7, 30)] <- 0; pf[9] <- 2
  for (g in c(1.2, 3)) {
    fit <- sparsenal(x, d$y, penalty = "mcp", gamma = g, nlambda = 30, lambda.min.ratio = 0.02, penalty.factor = pf, gamma_scale = "none")
    expect_true(all(fit$certified))
    expect_true(all(fit$beta[c(7, 30), length(fit$lambda)] != 0))
  }
})

test_that("sparse designs use the same Newton steps", {
  set.seed(20261228)
  x <- as.matrix(Matrix::rsparsematrix(300, 120, 0.1)); y <- drop(x[, 1:5] %*% rep(1, 5)) + rnorm(300)
  fit <- sparsenal(Matrix::Matrix(x, sparse = TRUE), y, penalty = "mcp", nlambda = 30, lambda.min.ratio = 0.01)
  expect_true(all(fit$certified))
})
