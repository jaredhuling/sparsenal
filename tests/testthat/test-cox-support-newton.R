# Newton steps on the support in the Cox paths (inst/include/eta_support_newton.h)

csn_data <- function(n, p, seed, weights = FALSE, offset = FALSE, strata = 1L, ties = FALSE, cens = 0.4) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * x[, j]
  g <- rep(seq_len(ceiling(p / 5)), each = 5)[seq_len(p)]
  b <- numeric(p); b[g == 1] <- c(0.5, -0.4, 0.3, 0, 0.3); b[g == max(g)] <- 0.4
  off <- if (offset) rnorm(n, 0, 0.3) else rep(0, n)
  tt <- rexp(n, exp(drop(x %*% b) + off)); cc <- rexp(n, cens)
  time <- pmin(tt, cc); if (ties) time <- ceiling(4 * time) / 4
  list(x = x, y = survival::Surv(time, as.numeric(tt <= cc)), g = g, off = off,
       w = if (weights) runif(n, 0.5, 2) else rep(1, n),
       s = if (strata > 1L) sample(strata, n, TRUE) else rep(1L, n))
}
csn_fit <- function(d, penalty, ..., newton = TRUE) {
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = if (newton) NA else "1",
                      SPARSENAL_NO_COX_ACTIVE_NEWTON = "1", SPARSENAL_NO_COX_GROUP_NEWTON = "1")   # the driver alone
  a <- list(x = d$x, y = d$y, family = "cox", ties = "breslow", penalty = penalty, weights = d$w, offset = d$off, strata = d$s, ...)
  if (penalty %in% c("group", "sgl", "groupmcp")) a$groups <- d$g
  do.call(sparsenal, exported_args(a))
}
# objective computed in R from the Breslow partial likelihood of survival
csn_loglik <- function(d, b) {
  eta <- drop(d$x %*% b) + d$off
  survival::coxph(d$y ~ offset(eta) + strata(d$s), weights = d$w, ties = "breslow")$loglik[1]
}

test_that("convex Cox paths reach the same objectives with and without the Newton steps", {
  skip_on_cran()
  skip_if_not_installed("survival")
  for (case in list(list(300, 40, 20262901L, TRUE), list(120, 200, 20262902L, FALSE))) {
    d <- csn_data(case[[1]], case[[2]], case[[3]], weights = case[[4]], offset = case[[4]],
                  strata = if (case[[4]]) 2L else 1L, ties = case[[4]])
    for (pen in c("lasso", "group", "sgl")) {
      a <- if (pen == "sgl") list(alpha = 0.5) else list()
      f <- do.call(csn_fit, c(list(d, pen, nlambda = 20, fdev = 0), a))
      h <- do.call(csn_fit, c(list(d, pen, lambda = f$lambda, newton = FALSE), a))
      expect_true(all(f$certified))
      expect_gt(sum(f$diagnostics$newton_steps), 0L)
      expect_identical(sum(h$diagnostics$newton_steps), 0L)
      expect_lt(max(f$objective - h$objective), 1e-8)
      expect_lt(max(abs(f$objective - h$objective)), 1e-5)
    }
  }
})

test_that("the solution of a nonconvex Cox path is stationary for the partial likelihood of survival", {
  skip_if_not_installed("survival")
  d <- csn_data(200, 15, 20262903L, weights = TRUE, offset = TRUE, strata = 2L, ties = TRUE)
  W <- sum(d$w)
  for (pen in c("mcp", "groupmcp")) {
    f <- csn_fit(d, pen, nlambda = 12, standardize = FALSE)
    expect_true(all(f$certified))
    l <- 8L; b <- f$beta[, l]; lam <- f$lambda[l]
    grad <- vapply(seq_along(b), function(j) {
      e <- replace(numeric(15), j, 1e-4)
      -(csn_loglik(d, b + e) - csn_loglik(d, b - e)) / 2e-4 / W
    }, 0)
    id <- if (pen == "mcp") seq_len(15) else d$g
    for (g in unique(id)) {
      k <- which(id == g); mu <- lam * sqrt(length(k)); r <- sqrt(sum(b[k]^2))
      if (r == 0) expect_lte(sqrt(sum(grad[k]^2)), mu * (1 + 1e-4))
      else expect_lt(max(abs(grad[k] + max(0, mu - r / 3) * b[k] / r)), 1e-5)
    }
  }
})

test_that("a support larger than the number of rows is solved (group lasso, n 100, p 400)", {
  skip_if_not_installed("survival")
  d <- csn_data(100, 400, 20262904L)
  f <- csn_fit(d, "group", nlambda = 30)
  expect_true(all(f$certified))
  expect_gt(max(f$df), 100L)
  expect_lte(max(f$npasses), 10L)
})

test_that("unpenalized, duplicate and constant columns are kept valid by the Newton steps", {
  skip_if_not_installed("survival")
  d <- csn_data(150, 30, 20262905L)
  d$x[, 7] <- d$x[, 6]; d$x[, 12] <- 1
  gw <- sqrt(tabulate(d$g)); gw[1] <- 0
  for (pen in c("group", "groupmcp")) {
    f <- csn_fit(d, pen, nlambda = 15, group.weights = gw)
    expect_true(all(f$certified))
    expect_true(all(f$beta[1:5, ] != 0))
    expect_true(all(f$beta[12, ] == 0))
  }
  f <- csn_fit(d, "twin.b", nlambda = 15, penalty.factor = c(0, rep(1, 29)))
  expect_true(all(is.finite(f$kkt)) && all(f$certified))
  expect_true(all(f$beta[1, ] != 0))
})

test_that("Cox paths that stalled before the Newton steps are certified", {
  skip_if_not_installed("survival")
  # n 150, p 300, tau 0.5: 46 points, the last at 499 outer steps, without them
  d <- csn_data(150, 300, 20262906L, weights = TRUE, strata = 2L)
  f <- suppressWarnings(csn_fit(d, "twin.b", tau = 0.5))
  h <- suppressWarnings(csn_fit(d, "twin.b", tau = 0.5, newton = FALSE))
  expect_gte(sum(f$certified), sum(h$certified))
  expect_lt(sum(f$npasses), sum(h$npasses))
  # a saturated last point of a default group MCP path is explained
  d <- csn_data(100, 600, 20262907L)
  w <- testthat::capture_warnings(f <- csn_fit(d, "groupmcp"))
  L <- length(f$lambda)
  expect_true(all(f$certified[-L]))
  if (!f$certified[L]) expect_match(w, "signs of saturation")
})
