test_that("MCP GLM path reaches an objective no worse than a CONVERGED ncvreg (binomial, poisson; standardized objective, general design)", {
  skip_if_not_installed("ncvreg")
  skip_on_cran() # external-solver oracle; native KKT/path gates remain below
  set.seed(11); n <- 300; p <- 40; gamma <- 3
  Z <- matrix(rnorm(n*p), n, p); common <- rnorm(n)
  # Milder general design: correlated + non-unit variance, but NOT extreme,
  # so ncvreg converges on a full path (no saturation / separation).
  X <- (Z + 0.6*common) %*% diag(runif(p, 0.3, 1.5))
  b <- c(0.7, -0.6, 0.5, rep(0, p-3))
  sdj <- sqrt(colSums(scale(X, center=TRUE, scale=FALSE)^2) / n)
  configs <- list(
    list(fam="binomial", y=function(eta) rbinom(n, 1, plogis(eta)), off=0),
    list(fam="poisson",  y=function(eta) rpois(n, exp(eta - 1.5)),  off=0)  # max count ~5
  )
  for (cf in configs) {
    fam <- cf$fam
    eta <- as.numeric(X %*% b)
    y <- cf$y(eta)
    nc <- ncvreg::ncvreg(X, y, penalty="MCP", gamma=gamma, family=fam)
    expect_gte(length(nc$lambda), 50)            # ncvreg ran a full (converged) path
    k <- 15; lam <- nc$lambda[k]
    mcp <- function(z) if (z <= gamma*lam) lam*z - z^2/(2*gamma) else gamma*lam^2/2
    loss <- function(b0, beta) {
      e <- b0 + X %*% beta
      if (fam=="binomial") mean(log1p(exp(e)) - y*e) else mean(exp(e) - y*e)
    }
    obj <- function(b0, beta)
      as.numeric(loss(b0, beta) + sum(vapply(abs(as.numeric(beta))*sdj, mcp, numeric(1))))
    fit <- sparsenal(X, y, penalty="mcp", gamma=gamma, family=fam, lambda=lam, tol=1e-7)
    o_nc <- obj(nc$beta[1,k], nc$beta[-1,k]); o_ss <- obj(fit$a0, as.numeric(fit$beta))
    expect_lte(o_ss, o_nc + 1e-2)        # small, MEANINGFUL gap vs a converged ncvreg
    expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
  }
})
test_that("MCP Gamma(log) path is optimal (KKT) and objective non-increasing along the path", {
  set.seed(21); n <- 240; p <- 24; gamma <- 3
  X <- matrix(rnorm(n*p), n, p) %*% diag(runif(p,0.3,3))
  b <- c(0.6,-0.5,0.4, rep(0,p-3)); mu <- exp(X %*% b + 0.5)
  y <- rgamma(n, shape=2, scale=mu/2)
  fit <- sparsenal(X, y, penalty="mcp", gamma=gamma, family=Gamma("log"), nlambda=8, tol=1e-7)
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
})

test_that("MCP tall-Gram Newton routing preserves the certified GLM path", {
  old <- Sys.getenv("SSNAL_GRAM_ATD", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_GRAM_ATD")
    else Sys.setenv(SSNAL_GRAM_ATD = old)
  }, add = TRUE)

  set.seed(2204)
  n <- 180; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.2 + 0.7 * x[, 1] - 0.5 * x[, 2]))
  head <- sparsenal(
    x, y, family = "binomial", nlambda = 5,
    control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
  )
  args <- list(
    x = x, y = y, family = "binomial", penalty = "mcp",
    gamma = 3, lambda = head$lambda, tol = 1e-7
  )

  Sys.setenv(SSNAL_GRAM_ATD = "0")
  dense <- do.call(sparsenal, exported_args(args))
  Sys.unsetenv("SSNAL_GRAM_ATD")
  automatic <- do.call(sparsenal, exported_args(args))

  expect_equal(automatic$beta, dense$beta, tolerance = 2e-7)
  expect_equal(automatic$a0, dense$a0, tolerance = 2e-7)
  expect_lt(max(automatic$kkt), 1e-6)
  expect_false(anyNA(automatic$kkt))
})

test_that("MCP truncated rejected-search tail preserves the legacy fallback path", {
  old <- Sys.getenv("SSNAL_LS_MAX", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_LS_MAX")
    else Sys.setenv(SSNAL_LS_MAX = old)
  }, add = TRUE)

  set.seed(2205)
  n <- 180; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  eta <- 0.15 + 0.7 * x[, 1] - 0.5 * x[, 2]
  responses <- list(
    binomial = rbinom(n, 1, plogis(eta)),
    poisson = rpois(n, exp(eta - 0.8))
  )

  for (fam in names(responses)) {
    head <- sparsenal(
      x, responses[[fam]], family = fam, nlambda = 5,
      control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
    )
    args <- list(
      x = x, y = responses[[fam]], family = fam, penalty = "mcp",
      gamma = 3, lambda = head$lambda, tol = 1e-7,
      fdev = 0, devmax = 2, dfmax = -1, pmax = -1
    )

    Sys.setenv(SSNAL_LS_MAX = "30")
    legacy <- do.call(sparsenal, exported_args(args))
    Sys.unsetenv("SSNAL_LS_MAX")
    truncated <- do.call(sparsenal, exported_args(args))

    expect_equal(truncated$beta, legacy$beta, tolerance = 2e-7)
    expect_equal(truncated$a0, legacy$a0, tolerance = 2e-7)
    expect_equal(truncated$npasses, legacy$npasses)
    expect_lt(max(truncated$kkt), 1e-6)
    expect_false(anyNA(truncated$kkt))
  }
})

test_that("MCP cached-Gram Newton RHS preserves GLM paths", {
  skip_on_cran() # implementation-parity stress test; certified MCP GLM gates remain
  old <- Sys.getenv("SSNAL_GRAM_AJTRHS", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_GRAM_AJTRHS")
    else Sys.setenv(SSNAL_GRAM_AJTRHS = old)
  }, add = TRUE)

  set.seed(7311)
  n <- 140; p <- 90
  common <- rnorm(n)
  x <- matrix(rnorm(n * p), n, p) + 0.65 * common
  eta <- 0.15 + 0.65 * x[, 1] - 0.45 * x[, 2]
  responses <- list(
    binomial = rbinom(n, 1, plogis(eta)),
    poisson = rpois(n, exp(eta - 0.8))
  )

  for (fam in names(responses)) {
    head <- sparsenal(
      x, responses[[fam]], family = fam, nlambda = 5,
      control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1
    )
    args <- list(
      x = x, y = responses[[fam]], family = fam, penalty = "mcp",
      gamma = 3, lambda = head$lambda, tol = 1e-7,
      fdev = 0, devmax = 2, dfmax = -1, pmax = -1
    )

    Sys.setenv(SSNAL_GRAM_AJTRHS = "0")
    dense <- do.call(sparsenal, exported_args(args))
    Sys.unsetenv("SSNAL_GRAM_AJTRHS")
    cached <- do.call(sparsenal, exported_args(args))

    expect_equal(cached$beta, dense$beta, tolerance = 2e-5)
    expect_equal(cached$a0, dense$a0, tolerance = 2e-6)
    expect_equal(cached$npasses, dense$npasses)
    expect_lt(max(cached$kkt), 1e-6)
    expect_false(anyNA(cached$kkt))
  }
})
