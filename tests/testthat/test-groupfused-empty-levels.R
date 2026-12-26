# Maps in which some regions have no observations: the loss is flat in their
# coefficients, and the solution lies at points where differences reach zero.

.sparse_map <- function(m, n) {
  k <- m^2 - 1; f <- sample(k + 1, n, TRUE); a <- matrix(seq_len(k + 1), m)
  E <- rbind(cbind(c(a[-m, ]), c(a[-1, ])), cbind(c(a[, -m]), c(a[, -1])))
  x <- outer(f, 1 + seq_len(k), "==") * 1
  y <- (f %% m > m / 2) + rnorm(n)
  list(x = sweep(x, 2, colMeans(x)), y = y - mean(y), D = graph_diff_matrix(E, k + 1)[, -1], empty = k + 1 - length(unique(f)))
}

test_that("the active-set solver finishes maps with empty regions and unequal weights", {
  set.seed(81401)
  d <- .sparse_map(12, 180)
  expect_gt(d$empty, 20)
  for (w in list(rep(1, nrow(d$D)), 1 + 1e-3 * runif(nrow(d$D)), runif(nrow(d$D), 0.5, 1))) {
    fit <- function(...) sparsenal(d$x, d$y, penalty = "groupfused", D = d$D, d.groups = seq_len(nrow(d$D)), group.weights = w, ...)
    f <- fit(nlambda = 20, lambda.min.ratio = 0.02)
    expect_true(all(f$certified))
    expect_true(all(f$solver_route == "groupfused-face"))
    ref <- withr::with_envvar(c(SSNAL_NO_GF_FACE = "1"), fit(lambda = f$lambda[c(5, 12)]))
    expect_equal(f$objective[c(5, 12)], ref$objective, tolerance = 1e-6)
  }
})

test_that("points with all coefficients equal to the reference are solved directly", {
  set.seed(81402)
  for (i in 1:6) {
    d <- .sparse_map(9, 120 + i)
    f <- sparsenal(d$x, d$y, penalty = "groupfused", D = d$D, d.groups = seq_len(nrow(d$D)), lambda = c(1e3, 100, 50))
    expect_true(all(f$beta == 0))
    expect_true(all(f$solver_route == "groupfused-face"))
  }
})
