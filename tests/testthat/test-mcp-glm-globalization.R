# Regression checks for the canonical GLM-MCP globalization repair.

mcp_manual_objective <- function(fit, X, y, family, weights, offset, gamma,
                                 penalty.factor = NULL) {
  fam <- if (family == "binomial") stats::binomial() else stats::poisson()
  n <- length(y)
  wn <- weights * n / sum(weights)
  scale <- fit$fit_spec$scale
  pf <- if (is.null(penalty.factor)) rep(1, ncol(X)) else penalty.factor
  pf <- pf * length(pf) / sum(pf)
  vapply(seq_len(ncol(fit$beta)), function(k) {
    eta <- fit$a0[k] + as.numeric(X %*% fit$beta[, k]) + offset
    mu <- fam$linkinv(eta)
    loss <- sum(wn * fam$dev.resids(y, mu, rep(1, n))) / (2 * n)
    bstd <- fit$beta[, k] * scale
    li <- fit$lambda[k] * pf
    absb <- abs(bstd)
    pen <- sum(ifelse(absb <= gamma * li,
      li * absb - absb^2 / (2 * gamma), gamma * li^2 / 2))
    loss + pen
  }, numeric(1))
}

mcp_manual_glm_kkt <- function(fit, X, y, family, weights, offset, gamma,
                               penalty.factor = NULL) {
  fam <- if (family == "binomial") stats::binomial() else stats::poisson()
  n <- length(y)
  wn <- weights * n / sum(weights)
  center <- fit$fit_spec$center
  scale <- fit$fit_spec$scale
  pf <- if (is.null(penalty.factor)) rep(1, ncol(X)) else penalty.factor
  pf <- pf * length(pf) / sum(pf)
  vapply(seq_len(ncol(fit$beta)), function(k) {
    eta <- fit$a0[k] + as.numeric(X %*% fit$beta[, k]) + offset
    mu <- fam$linkinv(eta)
    score <- wn * (mu - y) / n
    grad <- (as.numeric(crossprod(X, score)) - center * sum(score)) / scale
    b <- fit$beta[, k] * scale
    lam <- fit$lambda[k] * pf
    db <- ifelse(b == 0, sign(grad) * pmax(abs(grad) - lam, 0),
      ifelse(abs(b) < gamma * lam,
        grad + sign(b) * (lam - abs(b) / gamma), grad))
    max(sqrt(sum(db^2)), abs(sum(score))) /
      (1 + sqrt(sum(b^2)) + sqrt(sum(grad^2)))
  }, numeric(1))
}

mcp_make_small_glm <- function(family, sparse = FALSE, seed = 20261031L,
                               penalty.factor = NULL) {
  set.seed(seed)
  n <- 220L
  p <- 20L
  z <- matrix(rnorm(n * 8L), n, 8L)
  x <- cbind(z[, 1:8, drop = FALSE],
    z[, 1:8, drop = FALSE] + matrix(rnorm(n * 8L, sd = .18), n, 8L),
    matrix(rnorm(n * 4L), n, 4L))
  x[abs(x) < .65] <- 0
  offset <- rnorm(n, sd = .12)
  beta <- c(.9, -.75, .65, -.55, .45, -.35, rep(0, p - 6L))
  eta <- .18 + offset + as.numeric(x %*% beta)
  y <- if (family == "binomial") rbinom(n, 1L, plogis(eta)) else
    rpois(n, exp(eta - .4))
  weights <- runif(n, .35, 1.8)
  weights[seq(17L, n, by = 41L)] <- 0
  if (sparse) x <- methods::as(Matrix::Matrix(x, sparse = TRUE), "dgCMatrix")
  list(x = x, y = y, weights = weights, offset = offset,
       penalty.factor = penalty.factor)
}

test_that("canonical GLM-MCP fits preserve the stated objective and KKT contract", {
  old_aa <- Sys.getenv("SSNAL_GLM_AA", unset = NA_character_)
  old_cov <- Sys.getenv("SSNAL_GLM_CD_COV", unset = NA_character_)
  on.exit({
    if (is.na(old_aa)) Sys.unsetenv("SSNAL_GLM_AA") else Sys.setenv(SSNAL_GLM_AA = old_aa)
    if (is.na(old_cov)) Sys.unsetenv("SSNAL_GLM_CD_COV") else Sys.setenv(SSNAL_GLM_CD_COV = old_cov)
  }, add = TRUE)
  Sys.setenv(SSNAL_GLM_AA = "1", SSNAL_GLM_CD_COV = "0")

  cases <- list(
    binomial_dense = mcp_make_small_glm("binomial", FALSE, 20261031L),
    binomial_sparse_pf0 = mcp_make_small_glm("binomial", TRUE, 20261032L,
      c(0, rep(20 / 19, 19))),
    poisson_dense_pf = mcp_make_small_glm("poisson", FALSE, 20261033L,
      c(seq(.4, 1.6, length.out = 20))),
    poisson_sparse = mcp_make_small_glm("poisson", TRUE, 20261034L)
  )

  for (nm in names(cases)) {
    z <- cases[[nm]]
    fit <- sparsenal(z$x, z$y, family = if (startsWith(nm, "binomial")) "binomial" else "poisson",
      penalty = "mcp", gamma_scale = "none", gamma = 2.5, penalty.factor = z$penalty.factor,
      lambda = c(.11, .075, .05, .032), standardize = TRUE,
      weights = z$weights, offset = z$offset, tol = 1e-6,
      control = list(glm_method = "cd", fdev = 0, devmax = 2), dfmax = -1, pmax = -1)

    expect_true(all(fit$certified), info = nm)
    expect_true(all(is.finite(fit$objective)), info = nm)
    expect_equal(fit$objective,
      mcp_manual_objective(fit, z$x, z$y,
        if (startsWith(nm, "binomial")) "binomial" else "poisson",
        z$weights, z$offset, 2.5, z$penalty.factor),
      tolerance = 1e-10, info = paste(nm, "independent objective"))
    independent_kkt <- mcp_manual_glm_kkt(fit, z$x, z$y,
      if (startsWith(nm, "binomial")) "binomial" else "poisson",
      z$weights, z$offset, 2.5, z$penalty.factor)
    expect_true(all(is.finite(independent_kkt)), info = nm)
    expect_true(max(independent_kkt) <= 1.01e-6, info = paste(nm, "independent KKT"))
    # The independent subgradient residual and the native proximal residual
    # share stationary zeros, but their numerical values need not coincide.
    expect_true(max(fit$kkt) <= 1e-6, info = paste(nm, "reported certificate"))
  }
})

test_that("the frozen fallback witness actually exercises MCP LLA globalization", {
  skip_on_cran()

  # Reproduce the frozen independent sparse binomial fixture (medium, seed
  # 826411) because it contains two old-route failures and the candidate used
  # the LLA direction on several outer steps. The public fit route is used.
  n <- 5000L; p <- 1000L; density <- .01
  set.seed(826411L + 1000L + 10000L)
  x <- Matrix::rsparsematrix(n, p, density,
    rand.x = function(m) runif(m, -1, 1))
  support <- unique(as.integer(round(seq(1, p, length.out = 30L))))
  beta <- numeric(p)
  beta[support] <- rep(c(1.25, -1.25), length.out = length(support))
  y <- rbinom(n, 1L, plogis(.2 + as.numeric(x %*% beta)))
  s <- sparsenal:::.sparse_standardize_inputs(x, y, TRUE, rep(1, n))
  spec <- sparsenal:::glm_family_spec("binomial")
  a0 <- sparsenal:::.glm_null_intercept(y, spec, rep(1, n), numeric(n))
  mu0 <- plogis(a0)
  r0 <- y - mu0
  grad0 <- (as.numeric(crossprod(x, r0)) - s$center * sum(r0)) / (s$scale * n)
  lambda_max <- max(abs(grad0))
  lambda <- exp(seq(log(1.05 * lambda_max), log(.01 * lambda_max), length.out = 30L))

  run <- function() sparsenal(x, y, family = "binomial", penalty = "mcp", gamma_scale = "none", gamma = 3,
    lambda = lambda, standardize = TRUE, tol = 1e-7,
    control = list(glm_method = "cd", fdev = 0, devmax = 2), dfmax = -1, pmax = -1)
  expect_true(all(run()$certified))
  # The LLA direction belongs to the coordinate-descent engine.
  fit <- withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"), run())

  expect_true(all(fit$certified))
  diag <- sparsenal_diagnostics(fit)
  expect_true("lla_stages" %in% names(diag))
  expect_gt(sum(diag$lla_stages), 0)
  expect_equal(fit$objective,
    mcp_manual_objective(fit, x, y, "binomial", rep(1, n), numeric(n), 3),
    tolerance = 1e-10)
  expect_lt(max(mcp_manual_glm_kkt(fit, x, y, "binomial",
    rep(1, n), numeric(n), 3)), 1.01e-7)
})


test_that("MCP downhill steps retain sufficient precision for Poisson certification", {
  # A tighter objective-rounding gate stopped this path near 1.4e-7 even
  # though the requested 1e-7 certificate is attainable. Generate the exact
  # fresh-data fixture that exposed the regression, including the unused
  # binomial draw needed to preserve the RNG sequence.
  set.seed(826521L + 2000L + 10000L)
  n <- 20000L; p <- 2000L
  x <- Matrix::rsparsematrix(n, p, .005,
    rand.x = function(m) runif(m, -1, 1))
  support <- unique(as.integer(round(seq(1, p, length.out = 30))))
  beta <- numeric(p)
  beta[support] <- rep(c(1.25, -1.25), length.out = length(support))
  eta <- .2 + as.numeric(x %*% beta)
  invisible(rbinom(n, 1, plogis(eta)))
  y <- rpois(n, exp(eta))
  center <- as.numeric(crossprod(x, rep(1, n))) / n
  scale <- sqrt(as.numeric(crossprod(x * x, rep(1, n))) / n - center^2)
  null_mu <- exp(log(mean(y)))
  gradient <- as.numeric(crossprod(x, y - null_mu)) / n
  lambda_max <- max(abs(gradient / scale))
  lambda <- exp(seq(log(1.05 * lambda_max), log(.01 * lambda_max), length.out = 30))
  fit <- sparsenal(x, y, family = "poisson", penalty = "mcp", gamma_scale = "none", gamma = 3,
    lambda = lambda, tol = 1e-7, control = list(fdev = 0, devmax = 2), dfmax = -1, pmax = -1)
  expect_true(all(fit$certified))
  expect_equal(fit$objective,
    mcp_manual_objective(fit, x, y, "poisson", rep(1, n), numeric(n), 3),
    tolerance = 1e-10)
  expect_lt(max(mcp_manual_glm_kkt(fit, x, y, "poisson", rep(1, n), numeric(n), 3)),
    1.01e-7)
})
