test_that("Cox diagnostics identify the operator after conversion to term coordinates", {
  set.seed(1612)
  n <- 120
  x <- matrix(rnorm(4 * n), n)
  d <- data.frame(time = rexp(n, exp(x[, 1] / 3)), status = rbinom(n, 1, .7), g = ordered(rep(1:4, 30)))
  y <- cbind(d$time, d$status)
  route <- "cox Newton (penalty on D beta)"
  for (pen in c("lasso", "mcp")) {
    fits <- list(
      sparsenal(survival::Surv(time, status) ~ fuse(g), d, family = "cox", penalty = pen, nlambda = 5),
      sparsenal(x, y, family = "cox", terms = lasso(1:4), penalty = pen, nlambda = 5),
      sparsenal(x, y, family = "cox", penalty = if (pen == "lasso") "group" else "groupmcp",
                groups = list(1:3, 3:4), overlap = "direct", nlambda = 5))
    for (f in fits) {
      a <- sparsenal_diagnostics(f)
      expect_identical(unique(a$solver_route), route)
      expect_identical(unique(a$residual_type), if (pen == "lasso") "optimality" else "stationarity")
      expect_equal(if (pen == "lasso") a$relative_gap else a$relative_local_gap, f$gap %||% f$local_gap)
      expect_identical(a$certified, f$certified)
    }
  }
  plain <- sparsenal(x, y, family = "cox", penalty = "group", groups = c(1, 1, 2, 2), nlambda = 5)
  expect_match(unique(sparsenal_diagnostics(plain)$solver_route), "block coordinate descent")
})

test_that("a structured Cox certificate preserves the directed and finite-point checks", {
  res <- list(kkt = rep(0, 7), objective = rep(1, 7), gap = rep(0, 7),
              beta = matrix(0, 1, 7), unbounded = rep(FALSE, 7))
  expect_true(all(.cox_structured_checks(res, 1e-6)$certified))
  res$certified <- c(TRUE, FALSE, TRUE, TRUE, TRUE, TRUE, NA)
  res$unbounded[3] <- TRUE
  res$gap[4] <- Inf
  res$beta[5] <- NaN
  res$objective[6] <- Inf
  checks <- .cox_structured_checks(res, 1e-6)
  expect_identical(checks$certified, c(TRUE, rep(FALSE, 6)))
  expect_identical(checks$converged, c(TRUE, TRUE, FALSE, TRUE, FALSE, FALSE, TRUE))
})

test_that("Gaussian formula offsets remain in the resolved specification", {
  set.seed(1612)
  n <- 300
  d <- data.frame(g = rep(1:15, 20), x = rnorm(n), off = rnorm(n), w = runif(n, .2, 2))
  d$y <- d$x + d$off + rnorm(n)
  for (mode in c(NA_character_, "0")) {
    z <- withr::with_envvar(c(SSNAL_TERMS_SLOPES = mode),
      sparsenal(y ~ fuse(x, by = g) + offset(off), d, weights = w, lambda = c(.2, .1)))
    expect_equal(z$fit_spec$resolved$offset, d$off)
    expect_equal(z$fit_spec$resolved$observation_weights, d$w / mean(d$w))
    expect_equal(sparsenal_diagnostics(z)$loss, unname(colSums(d$w * (d$y - predict(z, d))^2) / (2 * sum(d$w))))
  }
})

test_that("invalid gaps and nonfinite objectives cannot pass the common result builder", {
  set.seed(1612)
  x <- matrix(rnorm(100), 25, 4)
  y <- rnorm(25)
  f <- sparsenal(x, y, standardize = FALSE, lambda = 2)
  result <- function(gap, y0 = y) {
    a <- f
    a$gap <- gap
    a$converged <- TRUE
    a$kkt <- 0
    .new_sparsenal_result(a, f$fit_spec, data = list(x = x, y = y0))
  }
  expect_true(result(0)$certified)
  for (g in c(NA_real_, NaN, Inf, -Inf)) expect_false(result(g)$certified)
  a <- result(0, rep(1e180, 25))
  expect_false(a$certified)
  expect_false(a$coefficient_converged)
  expect_false(a$joint_converged)
  expect_identical(a$stopping_reason, "non_finite_result")
})
