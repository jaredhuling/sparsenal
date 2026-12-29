mcp_scalar <- function(t, l, g) { a <- abs(t); ifelse(a <= g * l, l * a - a^2 / (2 * g), g * l^2 / 2) }

test_that("exact MCP coordinate minimizer matches a brute-force global search", {
  set.seed(20261014)
  h <- function(b, g, d, l, gam) 0.5 * d * b^2 - g * b + mcp_scalar(b, l, gam)
  for (k in 1:400) {
    gam <- runif(1, 1.05, 6); l <- runif(1, 0.05, 2)
    d <- if (k %% 2) runif(1, 0.01, 1 / gam) else runif(1, 1 / gam, 3)  # both d*gamma <= 1 and > 1
    g <- rnorm(1, sd = 3 * l)
    b <- sparsenal:::mcp_coordinate_min_cpp(g, d, l, gam)
    grid <- seq(-abs(g) / d - gam * l - 1, abs(g) / d + gam * l + 1, length.out = 20001)
    best <- min(h(grid, g, d, l, gam))
    expect_lte(h(b, g, d, l, gam), best + 1e-9 * (1 + abs(best)))
  }
  # firm threshold when d * gamma > 1 (Breheny and Huang 2011, eq. 3.6)
  for (g in c(-5, -1.3, -0.4, 0, 0.4, 1.3, 5)) {
    d <- 1; l <- 0.5; gam <- 3
    firm <- if (abs(g) <= l) 0 else if (abs(g) <= d * gam * l) sign(g) * (abs(g) - l) / (d - 1 / gam) else g / d
    expect_equal(sparsenal:::mcp_coordinate_min_cpp(g, d, l, gam), firm, tolerance = 1e-12)
  }
})

mcp_std_check <- function(fit, x, y, family, gamma) {
  m <- colMeans(x); s <- sqrt(colMeans(sweep(x, 2, m)^2)); n <- nrow(x)
  xs <- sweep(sweep(x, 2, m), 2, s, "/")
  vapply(seq_along(fit$lambda), function(j) {
    eta <- drop(fit$a0[j] + x %*% fit$beta[, j])
    mu <- switch(family, gaussian = eta, binomial = plogis(eta), poisson = exp(eta))
    gs <- -drop(crossprod(xs, y - mu)) / n; b <- fit$beta[, j] * s; l <- fit$lambda[j]
    v <- b - gs; u <- abs(v)
    firm <- sign(v) * ifelse(u <= l, 0, ifelse(u <= gamma * l, (u - l) / (1 - 1 / gamma), u))
    sqrt(sum((b - firm)^2) + (sum(y - mu) / n)^2)
  }, numeric(1))
}

with_env <- function(vars, code) {
  old <- Sys.getenv(names(vars), unset = NA_character_, names = TRUE)
  on.exit(for (k in names(old)) if (is.na(old[[k]])) Sys.unsetenv(k) else do.call(Sys.setenv, as.list(old[k])), add = TRUE)
  do.call(Sys.setenv, as.list(vars)); force(code)
}

test_that("Gaussian MCP uses certified coordinate descent on tall, wide and sparse designs", {
  set.seed(9301)
  for (shape in list(c(300, 60), c(80, 400))) {
    n <- shape[1]; p <- shape[2]
    x <- matrix(rnorm(n * p), n, p); y <- drop(x[, 1:4] %*% c(2, -1.5, 1, -0.8)) + rnorm(n)
    fit <- sparsenal(x, y, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 30, tol = 1e-7, control = list(fdev = 0, devmax = 2))
    expect_true(all(fit$certified))
    expect_true(any(grepl("coordinate-descent", sparsenal_diagnostics(fit)$solver_route)))
    expect_lt(max(mcp_std_check(fit, x, y, "gaussian", 3)), 1e-5)
    ref <- with_env(c(SSNAL_MCP_CD = "0"),
      sparsenal(x, y, penalty = "mcp", gamma_scale = "none", gamma = 3, lambda = fit$lambda, tol = 1e-7))
    expect_true(all(ref$certified))
    expect_false(any(grepl("coordinate-descent", sparsenal_diagnostics(ref)$solver_route)))
  }
  xs <- Matrix::rsparsematrix(200, 120, 0.1); y <- drop(as.matrix(xs[, 1:3]) %*% c(3, -2, 2)) + rnorm(200)
  fs <- sparsenal(xs, y, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 20, tol = 1e-7)
  expect_true(all(fs$certified))
  expect_lt(max(mcp_std_check(fs, as.matrix(xs), y, "gaussian", 3)), 1e-5)
})

test_that("canonical GLM MCP defaults to the active-set solver, then coordinate descent; glm_method selects SSNAL", {
  set.seed(9302)
  n <- 250; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  for (fam in c("binomial", "poisson")) {
    eta <- drop(x[, 1:3] %*% c(1, -0.8, 0.6))
    y <- if (fam == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(0.5 * eta))
    for (engine in c("active-set-newton", "coordinate-descent")) {
      fit <- with_env(c(SSNAL_GLM_ACTIVE_NEWTON = if (engine == "active-set-newton") "1" else "0"),
        sparsenal(x, y, family = fam, penalty = "mcp", gamma_scale = "none", gamma = 3, nlambda = 25, tol = 1e-7))
      expect_true(all(fit$certified))
      expect_true(any(grepl(engine, sparsenal_diagnostics(fit)$solver_route)))
      expect_lt(max(mcp_std_check(fit, x, y, fam, 3)), 1e-4)
    }
    ref <- sparsenal(x, y, family = fam, penalty = "mcp", gamma_scale = "none", gamma = 3, lambda = fit$lambda,
                     tol = 1e-7, control = list(glm_method = "direct"))
    expect_true(all(ref$certified))
    expect_false(any(grepl("coordinate-descent", sparsenal_diagnostics(ref)$solver_route)))
  }
  expect_warning(sparsenal(x, rbinom(n, 1, 0.5), family = "binomial", penalty = "mcp", gamma_scale = "none",
                           nlambda = 5, control = list(glm_method = "irls")), "does not support glm_method = 'irls'")
})

# Direct subgradient (Clarke) stationarity on the standardized scale, valid for
# every gamma > 0: b = 0 needs |g| <= lambda; 0 < |b| < gamma lambda needs
# g + sign(b) (lambda - |b| / gamma) = 0; |b| >= gamma lambda needs g = 0.
mcp_subgradient_check <- function(fit, x, y, family, gamma) {
  m <- colMeans(x); s <- sqrt(colMeans(sweep(x, 2, m)^2)); n <- nrow(x)
  xs <- sweep(sweep(x, 2, m), 2, s, "/")
  vapply(seq_along(fit$lambda), function(j) {
    a0 <- if (is.null(fit$a0)) 0 else fit$a0[j]
    eta <- drop(a0 + x %*% fit$beta[, j])
    mu <- switch(family, gaussian = eta, binomial = plogis(eta), poisson = exp(eta))
    g <- -drop(crossprod(xs, y - mu)) / n; b <- fit$beta[, j] * s; l <- fit$lambda[j]
    r <- ifelse(b == 0, pmax(abs(g) - l, 0),
         ifelse(abs(b) < gamma * l, g + sign(b) * (l - abs(b) / gamma), g))
    max(abs(r), abs(sum(y - mu) / n))
  }, numeric(1))
}

test_that("MCP accepts gamma <= 1 on coordinate descent with an honest certificate", {
  set.seed(9310)
  n <- 250; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  yg <- drop(x[, 1:3] %*% c(1, -0.8, 0.6)) + rnorm(n)
  for (gam in c(0.4, 0.7, 1)) {
    fit <- sparsenal(x, yg, penalty = "mcp", gamma_scale = "none", gamma = gam, nlambda = 20, tol = 1e-7)
    expect_true(all(fit$certified))
    expect_lt(max(mcp_subgradient_check(fit, x, yg, "gaussian", gam)), 1e-5)
  }
  eta <- drop(x[, 1:3] %*% c(1, -0.8, 0.6))
  yb <- rbinom(n, 1, plogis(eta)); yp <- rpois(n, exp(0.5 + 0.5 * eta))
  fb <- sparsenal(x, yb, family = "binomial", penalty = "mcp", gamma_scale = "none", gamma = 0.8, nlambda = 15, tol = 1e-7)
  expect_true(all(fb$certified))
  expect_lt(max(mcp_subgradient_check(fb, x, yb, "binomial", 0.8)), 1e-4)
  fp <- sparsenal(x, yp, family = "poisson", penalty = "mcp", gamma_scale = "none", gamma = 0.6, nlambda = 15, tol = 1e-7)
  expect_true(all(fp$certified))
  expect_lt(max(mcp_subgradient_check(fp, x, yp, "poisson", 0.6)), 1e-4)
  # The certificate is not vacuous at gamma <= 1: a perturbed point fails it.
  bad <- fp; bad$beta[, 10] <- bad$beta[, 10] + 0.05
  expect_gt(max(mcp_subgradient_check(bad, x, yp, "poisson", 0.6)), 1e-3)
  # Routes that need gamma > 1.
  expect_error(sparsenal(x, yb, family = "binomial", penalty = "mcp", gamma_scale = "none", gamma = 0.8,
                         nlambda = 5, control = list(glm_method = "direct")), "coordinate-descent route")
  expect_error(sparsenal(x, yb, family = binomial(link = "probit"), penalty = "mcp", gamma_scale = "none",
                         gamma = 0.8, nlambda = 5), "coordinate-descent route")
  expect_error(sparsenal(x, yg, penalty = "mcp", gamma_scale = "none", gamma = 0), "gamma > 0")
})
