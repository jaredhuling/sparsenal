test_that("binomial MCP points on a separating ray are not certified and are reported as unbounded descent", {
  # On separated classes the MCP path reaches points whose
  # coefficients past the knot separate the classes. The penalty is constant
  # there, so scaling those coefficients up (with an intercept shift) lowers
  # the deviance toward zero: the objective has no minimizer along that ray.
  # The relative stationarity residual still passes at such points, because
  # the scores decay exponentially in the margins.
  set.seed(5705701)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(1, 10))))
  lam_max <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp", nlambda = 2))$lambda[1]
  lam <- lam_max * 10^seq(0, -3, length.out = 30)
  # Under the default policy ("B") the GLM fit is silent and print() reports
  # the count; under "always" a warning names the cause.
  fit <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp", gamma = 3, lambda = lam))
  expect_output(print(fit), "not local minimizers")
  withr::with_options(list(sparsenal.mcp_descent_warning = "always"),
    expect_warning(sparsenal(x, y, family = "binomial", penalty = "mcp", gamma = 3, lambda = lam),
                   "separate the two classes"))
  ud <- fit$diagnostics$stopping_reason == "unbounded_descent"
  expect_gt(sum(ud), 0)
  expect_false(any(fit$certified[ud]))
  expect_true(any(fit$kkt[ud] <= fit$tol))      # the residual alone would have passed
  expect_true(all(fit$certified[!ud]))
  # Along the ray the objective never rises, and it falls while the deviance is
  # above rounding level (the largest margins put it below).
  sc <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  for (j in which(ud)) {
    b <- fit$beta[, j]
    U <- which(b != 0 & abs(b * sc) >= 3 * lam[j])
    v <- drop(x[, U, drop = FALSE] %*% b[U])
    expect_gt(min(v[y == 1]), max(v[y == 0]))
    d0 <- -(min(v[y == 1]) + max(v[y == 0])) / 2
    obj <- function(t) {
      f <- fit; bb <- b; bb[U] <- (1 + t) * b[U]
      f$beta <- matrix(bb, ncol = 1); f$a0 <- fit$a0[j] + t * d0; f$lambda <- lam[j]
      sparsenal:::.fit_objectives(f, fit$fit_spec, list(x = x, y = y))$objective
    }
    o <- vapply(c(0, 0.5, 2), obj, numeric(1))
    expect_equal(o[1], fit$diagnostics$objective[j], tolerance = 1e-10)
    expect_true(all(diff(o) <= 0))
    if (min(v[y == 1]) - max(v[y == 0]) < 35) expect_lt(o[3], o[1])
  }
})

test_that("the separating-ray test leaves non-binomial and non-separated MCP fits alone", {
  set.seed(5705702)
  n <- 150; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(0.5 * x[, 1] - 0.5 * x[, 2]))
  fit <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp"))
  expect_false(any(fit$diagnostics$stopping_reason == "unbounded_descent"))
  yp <- rpois(n, exp(0.3 + 0.4 * x[, 1]))
  fitp <- suppressWarnings(sparsenal(x, yp, family = "poisson", penalty = "mcp"))
  expect_false(any(fitp$diagnostics$stopping_reason == "unbounded_descent"))
})

test_that("the MCP restricted Newton attempt falls within the coordinate descent sweep budget", {
  # As for the lasso (test-glm-cd-newton-budget.R), a budget of 7
  # sweeps lies below the smallest attempt interval (8 sweeps), so the
  # uncapped MCP interval exceeds the budget at every active-set size.
  set.seed(5705703)
  n <- 300; p <- 60
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.9 * x[, j - 1] + sqrt(1 - 0.81) * z[, j]
  y <- rpois(n, exp(0.3 + 0.5 * x[, 1] - 0.4 * x[, 5]))
  fit <- function(rule) withr::with_envvar(
    c(SSNAL_GLM_ACTIVE_NEWTON = "0", SSNAL_GLM_CD_MAXSWEEP = "7", SSNAL_GLM_MCP_NEWTON_BUDGET = rule),
    suppressWarnings(sparsenal(x, y, family = "poisson", penalty = "mcp")))
  uncapped <- fit("0")
  expect_equal(sum(uncapped$diagnostics$mcp_newton_attempted), 0)
  expect_gt(sum(uncapped$diagnostics$cd_sweep_cap), 0)
  capped <- fit(NA)
  expect_gt(sum(capped$diagnostics$mcp_newton_attempted), 0)
  expect_lt(sum(capped$diagnostics$cd_sweep_cap), sum(uncapped$diagnostics$cd_sweep_cap))
  expect_true(all(capped$certified))
  # With the default budget the interval never exceeds it here, and the
  # switch has no effect.
  d0 <- withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0", SSNAL_GLM_MCP_NEWTON_BUDGET = "0"),
    suppressWarnings(sparsenal(x, y, family = "poisson", penalty = "mcp")))
  d1 <- withr::with_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"),
    suppressWarnings(sparsenal(x, y, family = "poisson", penalty = "mcp")))
  expect_identical(as.matrix(d0$beta), as.matrix(d1$beta))
})

sep_design <- function() {
  set.seed(5705701)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x[, 1:10] %*% rep(1, 10))))
  lam_max <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "mcp", nlambda = 2))$lambda[1]
  list(x = x, y = y, lam = lam_max * 10^seq(0, -3, length.out = 30))
}
n_flagged <- function(fit) sum(fit$diagnostics$stopping_reason == "unbounded_descent")

test_that("the separating-ray test covers the logit, probit and cloglog links, not the log link", {
  skip_on_cran()
  d <- sep_design()
  fit <- function(link) suppressWarnings(sparsenal(d$x, d$y, family = binomial(link = link),
                                                   penalty = "mcp", lambda = d$lam))
  expect_gt(n_flagged(fit("probit")), 0)
  # With the log link the ray leaves the domain (mu = exp(eta) <= 1) at a
  # finite step, so the test does not apply.
  expect_equal(n_flagged(fit("log")), 0)
})

test_that("the separating-ray test handles unpenalized coordinates and zero weights", {
  d <- sep_design(); n <- nrow(d$x)
  base <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", lambda = d$lam))
  # penalty.factor = 0: the coordinate carries no penalty and moves with the ray
  pf <- rep(1, ncol(d$x)); pf[1] <- 0
  f0 <- suppressWarnings(sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", lambda = d$lam,
                                   penalty.factor = pf))
  ud <- f0$diagnostics$stopping_reason == "unbounded_descent"
  expect_gt(sum(ud), 0)
  expect_false(any(f0$certified[ud]))
  sc <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  for (j in which(ud)) {
    b <- f0$beta[, j]
    U <- which(b != 0 & (pf == 0 | abs(b * sc) >= 3 * d$lam[j] * pf))
    v <- drop(d$x[, U, drop = FALSE] %*% b[U])
    expect_gt(min(v[d$y == 1]), max(v[d$y == 0]))
  }
  # Zero-weight rows whose labels contradict the separation do not enter.
  xw <- rbind(d$x, d$x[1:5, ]); yw <- c(d$y, 1 - d$y[1:5]); w <- c(rep(1, n), rep(0, 5))
  fw <- suppressWarnings(sparsenal(xw, yw, family = "binomial", penalty = "mcp", lambda = d$lam,
                                   weights = w))
  expect_gt(n_flagged(fw), 0)
  expect_identical(fw$diagnostics$stopping_reason, base$diagnostics$stopping_reason)
})

test_that("the separating-ray warning policy switch selects the warning behavior", {
  d <- sep_design()
  count <- function(expr) {
    k <- 0L
    withCallingHandlers(expr,
      sparsenal_unbounded_descent = function(w) { k <<- k + 1L; invokeRestart("muffleWarning") },
      warning = function(w) invokeRestart("muffleWarning"))
    k
  }
  path <- function() sparsenal(d$x, d$y, family = "binomial", penalty = "mcp")
  grid <- function() sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", lambda = d$lam)
  cv <- function() { set.seed(5705704)
    cv.sparsenal(d$x, d$y, family = "binomial", penalty = "mcp", nfolds = 3, parallel = FALSE, threads = 1) }
  # On the default path devmax ends the path at the first (flagged) separating point.
  dp <- suppressWarnings(path())
  expect_identical(which(dp$diagnostics$stopping_reason == "unbounded_descent"), length(dp$lambda))
  withr::with_options(list(sparsenal.mcp_descent_warning = "always"), {
    expect_equal(count(path()), 1L); expect_equal(count(grid()), 1L); expect_gt(count(cv()), 1L)
  })
  withr::with_options(list(sparsenal.mcp_descent_warning = "A"), {
    expect_equal(count(path()), 0L); expect_equal(count(grid()), 1L); expect_equal(count(cv()), 0L)
  })
  withr::with_options(list(sparsenal.mcp_descent_warning = "B"), {
    expect_equal(count(path()), 0L); expect_equal(count(grid()), 0L); expect_equal(count(cv()), 0L)
    g <- suppressWarnings(grid())
    expect_gt(n_flagged(g), 0)
    expect_output(print(g), "not local minimizers")
  })
  # The default policy is "B".
  expect_equal(count(grid()), 0L)
  expect_equal(count(cv()), 0L)
  # The label is set under every policy.
  for (pol in c("always", "A", "B"))
    withr::with_options(list(sparsenal.mcp_descent_warning = pol),
      expect_gt(n_flagged(suppressWarnings(grid())), 0))
})
