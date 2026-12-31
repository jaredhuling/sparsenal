test_that("Huber paths, summaries and diagnostics report the fitted MCP objective", {
  set.seed(20261230L + 1601L)
  x <- matrix(rnorm(144 * 8), 144)
  y <- x[, 3] - 0.25 * x[, 6] + rnorm(nrow(x))
  y[1:5] <- y[1:5] + 10
  w <- rep(c(1, 0, 1, 2), 36)
  D <- fusion_matrix_1d(ncol(x))
  delta <- 1.35
  fit <- fit_robust(x, y, penalty = "genmcp", D = D, gamma = 3,
                    lambda = c(8, 2), delta = delta, weights = w)
  center <- colSums(w * x) / sum(w)
  mass <- mean(colSums(w * sweep(x, 2, center)^2))
  value <- vapply(fit$fits, function(one) {
    r <- abs(y - one$intercept - as.numeric(x %*% one$beta))
    v <- abs(as.numeric(D %*% one$beta))
    a <- one$lambda
    sum(w * ifelse(r <= delta, r^2 / 2, delta * (r - delta / 2))) +
      sum(ifelse(mass * v <= 3 * a, a * v - mass * v^2 / 6, 1.5 * a^2 / mass))
  }, numeric(1))
  expect_true(all(is.finite(value)))
  expect_equal(unname(fit$objective), unname(value), tolerance = 1e-8)
  expect_equal(unname(sparsenal:::.robust_diagnostics(fit)$objective),
               unname(value), tolerance = 1e-8)
  expect_equal(summary(fit$fits[[1]])$objective, unname(value[1]), tolerance = 1e-8)
})
