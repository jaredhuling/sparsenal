test_that("MCP prox matches the closed-form firm-threshold and its Jacobian", {
  gamma <- 3; lambda <- 0.7; sigma <- 1.3; t <- sigma * lambda
  arg <- c(0.1, 0.6, 0.9, 1.5, 3.0, -0.8, -2.5)
  fp <- function(a) {
    aa <- abs(a)
    if (aa <= t) 0
    else if (aa <= gamma * lambda) sign(a) * (aa - t) / (1 - sigma / gamma)
    else a
  }
  ref <- vapply(arg, fp, numeric(1))
  got <- sparsenal:::.mcp_prox_check(arg, t = t, sigma = sigma, gamma = gamma, lambda = lambda)
  expect_equal(got$prox, ref, tolerance = 1e-12)
  num <- vapply(arg, function(a) (fp(a + 1e-6) - fp(a - 1e-6)) / 2e-6, numeric(1))
  expect_equal(got$jac, num, tolerance = 1e-4)
})
test_that("MCP -> lasso as gamma -> Inf", {
  arg <- seq(-3, 3, by = 0.25); t <- 0.5
  big <- sparsenal:::.mcp_prox_check(arg, t = t, sigma = 1, gamma = 1e8, lambda = 0.5)$prox
  soft <- sign(arg) * pmax(abs(arg) - t, 0)
  expect_equal(big, soft, tolerance = 1e-6)
})

test_that("MCP Gaussian path reaches an objective no worse than ncvreg (matched standardized objective, general design)", {
  skip_if_not_installed("ncvreg")
  set.seed(123); n <- 200; p <- 60
  # General design: correlated columns + non-unit variances (gate-at-scale).
  Z <- matrix(rnorm(n * p), n, p)
  common <- rnorm(n)                              # shared factor -> column correlation
  X <- (Z + 0.7 * common) %*% diag(runif(p, 0.2, 5))
  b <- c(2, -1.8, 1.5, rep(0, p - 3))
  y <- as.numeric(X %*% b + rnorm(n, sd = 0.5))
  gamma <- 3
  nc <- ncvreg::ncvreg(X, y, penalty = "MCP", gamma = gamma, family = "gaussian")
  lam <- nc$lambda[20]
  # population (1/n) column SDs = the ncvreg/sparsenal standardization convention
  sdj <- sqrt(colSums(scale(X, center = TRUE, scale = FALSE)^2) / n)
  # matched objective: MCP applied to STANDARDIZED coefficients beta_j*sd_j
  obj <- function(b0, beta) {
    r <- y - b0 - X %*% beta
    bs <- abs(as.numeric(beta)) * sdj
    pen <- sum(vapply(bs, function(z)
      if (z <= gamma * lam) lam * z - z^2 / (2 * gamma) else gamma * lam^2 / 2,
      numeric(1)))
    as.numeric(0.5 / n * sum(r^2) + pen)
  }
  fit <- sparsenal(X, y, penalty = "mcp", gamma = gamma, lambda = lam,
                   standardize = TRUE, tol = 1e-8)
  o_nc <- obj(nc$beta[1, 20], nc$beta[-1, 20])
  o_ss <- obj(fit$a0, as.numeric(fit$beta))
  expect_lte(o_ss, o_nc + 1e-6)        # sparsenal no worse than ncvreg (lower = pass)
  expect_lt(max(fit$kkt), 1e-6)         # sparsenal's own stationarity
  expect_false(anyNA(fit$kkt))
})

test_that("MCP cached-Gram Newton RHS preserves the Gaussian path", {
  old <- Sys.getenv("SSNAL_GRAM_AJTRHS", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_GRAM_AJTRHS")
    else Sys.setenv(SSNAL_GRAM_AJTRHS = old)
  }, add = TRUE)

  set.seed(7312)
  n <- 120; p <- 60
  common <- rnorm(n)
  x <- matrix(rnorm(n * p), n, p) + 0.55 * common
  y <- 0.7 * x[, 1] - 0.5 * x[, 2] + rnorm(n)

  Sys.setenv(SSNAL_GRAM_AJTRHS = "0")
  dense <- sparsenal(
    x, y, penalty = "mcp", gamma = 3, nlambda = 10, tol = 1e-7,
    control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
  )
  Sys.unsetenv("SSNAL_GRAM_AJTRHS")
  cached <- sparsenal(
    x, y, penalty = "mcp", gamma = 3, lambda = dense$lambda, tol = 1e-7,
    control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
  )

  expect_equal(cached$beta, dense$beta, tolerance = 2e-6)
  expect_equal(cached$npasses, dense$npasses)
  expect_lt(max(cached$kkt), 1e-6)
  expect_false(anyNA(cached$kkt))
})
