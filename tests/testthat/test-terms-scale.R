test_that("formula predictions retain a small effect beside a large unpenalized term", {
  d <- data.frame(big = rep(c(-1, 1), 32), small = rep(c(-1, -1, 1, 1), 16))
  d$y <- 2^28 * d$big + 0.5 * d$small
  fit <- suppressMessages(sparsenal(y ~ big + lasso(small), data = d,
                                    other = "unpenalized", lambda = 0.49, tol = 1e-6))
  expect_true(all(fit$certified))
  loss <- mean((d$y - predict(fit, d))^2) / 2
  expect_lt(abs(fit$loss - loss), 1e-7)
  # Orthogonality gives the minimum at 0.5 - 0.49 for the smaller coefficient.
  objective <- loss + 0.49 * abs(fit$beta["small", 1])
  minimum <- 0.49^2 / 2 + 0.49 * (0.5 - 0.49)
  expect_lte(objective - minimum, fit$tol * objective + 1e-7)
})
