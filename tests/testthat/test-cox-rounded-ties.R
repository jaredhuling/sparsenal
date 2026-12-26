# Times such as 0.3 and 0.1 + 0.2 differ by rounding error only and are ties.

test_that("event times that differ by rounding error are treated as ties", {
  set.seed(20261229)
  n <- 200
  x <- matrix(rnorm(2 * n), n)
  k <- pmax(1, ceiling(10 * rexp(n, exp(0.8 * x[, 1]))))
  status <- rbinom(n, 1, 0.8)
  time <- k / 10
  rounded <- ifelse(seq_len(n) %% 2 == 1, (k * 0.1 / 3) * 3, time)
  expect_gt(length(unique(rounded)), length(unique(time)))
  fit <- function(t) sparsenal(x, survival::Surv(t, status), family = "cox", ties = "breslow", lambda = c(0.05, 1e-7), standardize = FALSE)
  a <- fit(time); b <- fit(rounded)
  expect_equal(as.matrix(b$beta), as.matrix(a$beta), tolerance = 1e-6)
  reference <- survival::coxph(survival::Surv(rounded, status) ~ x, ties = "breslow")
  expect_equal(as.numeric(as.matrix(b$beta)[, 2]), unname(coef(reference)), tolerance = 1e-5)
  # A two-column response is treated in the same way.
  m <- sparsenal(x, cbind(time = rounded, status = status), family = "cox", ties = "breslow", lambda = c(0.05, 1e-7), standardize = FALSE)
  expect_equal(as.matrix(m$beta), as.matrix(a$beta), tolerance = 1e-6)
})
