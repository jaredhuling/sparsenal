# Wide group and coordinate paths reuse what they have already
# formed (the Newton step's cross products of the active groups, one gradient
# per point, the gradient at a converged coordinate descent point, the
# engine's own certificate evaluation, and products over the support of the
# coefficients). Each switch restores the previous computation; the fits
# must agree to within the solver tolerance and stay certified.

t66_design <- function(n, p, seed, gs = 5, k = 10) {
  set.seed(seed)
  f <- rnorm(n)
  x <- sqrt(0.5) * f + sqrt(0.5) * matrix(rnorm(n * p), n, p)
  grp <- rep(seq_len(p / gs), each = gs)
  b <- numeric(p)
  idx <- which(grp %in% sample(unique(grp), k / gs))
  b[idx] <- sample(c(-1, 1), length(idx), TRUE) * runif(length(idx), 0.5, 1)
  eta <- drop(x %*% b)
  list(x = x, y = eta + rnorm(n, sd = sqrt(var(eta) / 3)), grp = grp)
}

t66_with_env <- function(vars, expr) {
  old <- Sys.getenv(names(vars), unset = NA, names = TRUE)
  do.call(Sys.setenv, as.list(vars))
  on.exit({
    for (v in names(vars)) if (is.na(old[[v]])) Sys.unsetenv(v) else do.call(Sys.setenv, setNames(list(old[[v]]), v))
  })
  force(expr)
}

t66_off <- c(SSNAL_GROUP_NEWTON_CACHE = "0", SSNAL_GROUP_GRAD_REUSE = "0",
             SSNAL_CD_GRAD_REUSE = "0", SSNAL_ENGINE_GAP = "0", SSNAL_SUPPORT_TIMES = "0")

t66_compare <- function(f_on, f_off, tol = 1e-6) {
  d1 <- f_on$diagnostics; d0 <- f_off$diagnostics
  expect_equal(nrow(d1), nrow(d0))
  # certified wherever the previous computation certified (the sparse design
  # below leaves its last, nearly saturated point uncertified either way)
  expect_true(all(d1$certified[d0$certified]))
  expect_gte(sum(d1$certified), sum(d0$certified))
  expect_true(all(d1$residual <= tol))
  rel <- (d1$objective - d0$objective) / abs(d0$objective)
  expect_lt(max(abs(rel)), 10 * tol)
}

test_that("wide group lasso: Newton cache, gradient reuse and engine gaps agree with the off switches", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")   # the switches of block coordinate descent
  d <- t66_design(80, 600, 660101)
  f_on <- sparsenal(d$x, d$y, penalty = "group", groups = d$grp, nlambda = 30)
  f_off <- t66_with_env(t66_off, sparsenal(d$x, d$y, penalty = "group", groups = d$grp, nlambda = 30))
  t66_compare(f_on, f_off)
  # the Newton steps read their Hessians from the cache
  expect_gt(sum(f_on$diagnostics$group_newton_cache_hit), 0)
  expect_equal(sum(f_off$diagnostics$group_newton_cache_hit), 0)
  expect_true(all(f_on$gap <= 1e-6))
})

test_that("wide group MCP and group TWIN agree with the off switches", {
  withr::local_envvar(SSNAL_GROUP_MCP_NEWTON = "0")   # the switches of block coordinate descent
  d <- t66_design(80, 500, 660102)
  for (pen in c("groupmcp", "grouptwin.b")) {
    f_on <- suppressWarnings(sparsenal(d$x, d$y, penalty = pen, groups = d$grp, nlambda = 25))
    f_off <- t66_with_env(t66_off, suppressWarnings(
      sparsenal(d$x, d$y, penalty = pen, groups = d$grp, nlambda = 25)))
    expect_equal(nrow(f_on$diagnostics), nrow(f_off$diagnostics))
    expect_gte(sum(f_on$diagnostics$certified), sum(f_off$diagnostics$certified))
    expect_true(all(f_on$diagnostics$residual[f_on$diagnostics$certified] <= 1e-6))
    # nonconvex: objectives, not coefficients
    rel <- (f_on$diagnostics$objective - f_off$diagnostics$objective) / abs(f_off$diagnostics$objective)
    expect_lt(max(abs(rel)), 1e-5)
  }
})

test_that("wide MCP and TWIN: the converged coordinate descent gradient gives the same residuals", {
  withr::local_envvar(SSNAL_COORDINATE_DESIGN = "0")   # the switches of the engine with all predictors
  d <- t66_design(80, 800, 660103)
  for (pen in c("mcp", "twin.b")) {
    f_on <- suppressWarnings(sparsenal(d$x, d$y, penalty = pen, nlambda = 30))
    f_off <- t66_with_env(t66_off, suppressWarnings(sparsenal(d$x, d$y, penalty = pen, nlambda = 30)))
    expect_equal(nrow(f_on$diagnostics), nrow(f_off$diagnostics))
    expect_gte(sum(f_on$diagnostics$certified), sum(f_off$diagnostics$certified))
    rel <- (f_on$diagnostics$objective - f_off$diagnostics$objective) / abs(f_off$diagnostics$objective)
    expect_lt(max(abs(rel)), 1e-5)
    # the reported residual is the stationarity residual of the returned point
    expect_true(all(f_on$diagnostics$residual <= 1e-6 | !f_on$diagnostics$certified))
  }
  # MCP: the engine's local gaps are the certificate's (recomputed with the switch off)
  f_on <- sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 30)
  f_off <- t66_with_env(c(SSNAL_ENGINE_GAP = "0"), sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 30))
  expect_identical(f_on$diagnostics$certified, f_off$diagnostics$certified)
  expect_lt(max(abs(f_on$local_gap - f_off$local_gap)), 1e-10)
  # the coordinate-descent exit with the returned gradient was taken
  expect_gt(sum(f_on$diagnostics$cd_gradient_reused), 0)
  f_noreuse <- t66_with_env(c(SSNAL_CD_GRAD_REUSE = "0"),
                            sparsenal(d$x, d$y, penalty = "mcp", gamma = 3, nlambda = 30))
  expect_equal(sum(f_noreuse$diagnostics$cd_gradient_reused), 0)
})

test_that("support_times: the stationarity residual on the support equals the full product", {
  d <- t66_design(60, 400, 660104)
  f_on <- sparsenal(d$x, d$y, penalty = "sgl", alpha = 0.5, groups = d$grp, nlambda = 20)
  f_off <- t66_with_env(c(SSNAL_SUPPORT_TIMES = "0"),
                        sparsenal(d$x, d$y, penalty = "sgl", alpha = 0.5, groups = d$grp, nlambda = 20))
  expect_equal(f_on$diagnostics$objective, f_off$diagnostics$objective, tolerance = 1e-10)
  expect_equal(f_on$gap, f_off$gap, tolerance = 1e-6)
})

test_that("sparse wide lasso coordinate path keeps its certificate with the returned gradient", {
  set.seed(660105)
  x <- Matrix::rsparsematrix(150, 1500, density = 0.05)
  b <- c(rep(1, 8), numeric(1492))
  y <- as.numeric(x %*% b) + rnorm(150)
  f_on <- sparsenal(x, y, nlambda = 30)
  f_off <- t66_with_env(c(SSNAL_CD_GRAD_REUSE = "0"), sparsenal(x, y, nlambda = 30))
  t66_compare(f_on, f_off)
})

test_that("each group switch alone, observation weights and unequal groups", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")   # the switches of block coordinate descent
  d <- t66_design(80, 600, 660106)
  set.seed(660107)
  grp <- rep(seq_len(150), times = sample(c(2, 4, 6), 150, TRUE))[seq_len(600)]
  w <- runif(80, 0.5, 2)
  fit <- function() sparsenal(d$x, d$y, penalty = "group", groups = grp, weights = w, nlambda = 30)
  f_on <- fit()
  expect_gt(sum(f_on$diagnostics$group_newton_cache_hit), 0)
  for (v in c("SSNAL_GROUP_NEWTON_CACHE", "SSNAL_GROUP_GRAD_REUSE", "SSNAL_ENGINE_GAP", "SSNAL_SUPPORT_TIMES")) {
    f_off <- t66_with_env(setNames("0", v), fit())
    t66_compare(f_on, f_off)
    expect_identical(f_on$diagnostics$certified, f_off$diagnostics$certified)
  }
})

test_that("Newton cache overflow and rebuild give the same path", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")   # the switches of block coordinate descent
  d <- t66_design(80, 600, 660108)
  fit <- function() sparsenal(d$x, d$y, penalty = "group", groups = d$grp, nlambda = 30)
  f_on <- fit()
  # a budget below one group's block: every step assembles without the cache
  f_tiny <- t66_with_env(c(SSNAL_GROUP_NEWTON_CACHE_MAX = "50"), fit())
  expect_equal(sum(f_tiny$diagnostics$group_newton_cache_hit), 0)
  t66_compare(f_on, f_tiny)
  # a budget of 20 columns, bypassed once the active groups alone exceed it
  f_small <- t66_with_env(c(SSNAL_GROUP_NEWTON_CACHE_MAX = as.character(80 * 20 + 20^2)), fit())
  t66_compare(f_on, f_small)
  expect_identical(f_on$diagnostics$certified, f_small$diagnostics$certified)
  # Strongly correlated blocks, on which the active groups change often: with a
  # budget of 80 columns the cache is rebuilt from the active groups. The
  # number of rebuilds depends on rounding, so it is summed over data sets.
  rebuilt <- 0
  for (s in 1:4) {
    set.seed(20261228 + s)
    f <- matrix(rnorm(80 * 10), 80)
    x <- sqrt(0.95) * f[, rep(rep(1:10, each = 4), length.out = 600)] + sqrt(0.05) * matrix(rnorm(80 * 600), 80)
    b <- numeric(600); b[sample(600, 40)] <- rnorm(40)
    y <- drop(x %*% b) + rnorm(80)
    fit <- function() sparsenal(x, y, penalty = "group", groups = rep(1:150, each = 4), nlambda = 30)
    on <- fit()
    small <- t66_with_env(c(SSNAL_GROUP_NEWTON_CACHE_MAX = as.character(80 * 80 + 80^2)), fit())
    rebuilt <- rebuilt + sum(small$diagnostics$group_newton_cache_rebuilt)
    expect_true(all(on$certified) && all(small$certified))
    expect_equal(small$objective, on$objective, tolerance = 1e-6)
  }
  expect_gt(rebuilt, 0)
})

test_that("latent (overlapping) groups agree with the off switches", {
  withr::local_envvar(SSNAL_GLM_GROUP_NEWTON = "0")   # the switches of block coordinate descent
  d <- t66_design(80, 400, 660109)
  gl <- lapply(seq(1, 396, by = 4), function(s) s:min(s + 5, 400))
  f_on <- sparsenal(d$x, d$y, penalty = "group", groups = gl, nlambda = 25)
  f_off <- t66_with_env(t66_off, sparsenal(d$x, d$y, penalty = "group", groups = gl, nlambda = 25))
  t66_compare(f_on, f_off)
  expect_identical(f_on$diagnostics$certified, f_off$diagnostics$certified)
})

test_that("binomial group MCP: the shared screening gradient keeps the admission order", {
  # Regression test: screening a whole admission pass on one
  # gradient changed the order of admissions of this nonconvex path, which
  # then reached other stationary points and stopped at 12 points instead of
  # 14. The design is a design with (n = 300, p = 1500).
  set.seed(392572028)   # make_seed("t66gate", "bgm")
  n <- 300; p <- 1500
  f <- rnorm(n); x <- sqrt(0.5) * f + sqrt(0.5) * matrix(rnorm(n * p), n, p)
  grp <- rep(seq_len(p / 5), each = 5)
  b <- numeric(p); idx <- which(grp %in% sample(unique(grp), 4))
  b[idx] <- sample(c(-1, 1), length(idx), TRUE) * runif(length(idx), 0.5, 1)
  eta <- as.numeric(x %*% b)
  y <- rbinom(n, 1, plogis(2 * eta / sd(eta)))
  fit <- function() suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "groupmcp", gamma = 3,
                                               groups = grp, nlambda = 40))
  f_on <- fit()
  f_off <- t66_with_env(c(SSNAL_GROUP_GRAD_REUSE = "0"), fit())
  expect_equal(nrow(f_on$diagnostics), nrow(f_off$diagnostics))
  expect_identical(f_on$diagnostics$certified, f_off$diagnostics$certified)
  rel <- (f_on$diagnostics$objective - f_off$diagnostics$objective) / abs(f_off$diagnostics$objective)
  expect_lt(max(abs(rel)), 1e-10)
})
