# A loose solver_tol must not send Huber fits to the active-set repair, which
# took ten times as long as the default setting on 3000 x 1000 paths.
test_that("a loose solver_tol gives the fits of the default without a repair", {
  set.seed(885301); n <- 1000; p <- 300
  x <- matrix(rnorm(n * p), n); y <- drop(x[, 1:10] %*% rep(1, 10)) + rt(n, 2)
  g <- max(abs(crossprod(scale(x), pmax(pmin(y - median(y), 1.345), -1.345))))
  lam <- g * exp(seq(log(0.5), log(0.02), length.out = 12))
  fit <- function(tol) fit_robust(x, y, penalty = "lasso", lambda = lam, delta = 1.345, solver_tol = tol)
  a <- fit(1e-4); b <- fit(1e-8)
  expect_true(all(a$status == "validated_numerically"))
  expect_true(all(vapply(a$fits, function(f) identical(f$solver_algorithms, "huber_reduced_ssnal"), NA)))
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-6)
  expect_equal(a$objective, b$objective, tolerance = 1e-10)
})
