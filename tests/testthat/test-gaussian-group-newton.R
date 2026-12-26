# Newton steps of the Gaussian group lasso and group MCP paths
# (gaussian_group_bcd.h, group_reduced_solve.h).

group_newton_data <- function(n, p, size, seed) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n)
  for (j in 2:p) X[, j] <- 0.5 * X[, j - 1] + sqrt(0.75) * X[, j]
  g <- rep(seq_len(p / size), each = size)
  b <- numeric(p)
  for (k in round(seq(1, p / size, length.out = 4))) b[g == k] <- rnorm(size)
  list(X = X, y = as.numeric(X %*% b) + rnorm(n), g = g)
}

group_objective <- function(f, d, gamma = NULL) {
  s <- apply(d$X, 2, function(v) sqrt(mean((v - mean(v))^2)))
  no <- sqrt(rowsum((as.matrix(f$beta) * s)^2, d$g))
  mu <- outer(sqrt(as.numeric(table(d$g))), f$lambda)
  pen <- if (is.null(gamma)) mu * no else
    ifelse(no <= gamma * mu, mu * no - no^2 / (2 * gamma), gamma * mu^2 / 2)
  colSums((d$y - predict(f, d$X))^2) / (2 * nrow(d$X)) + colSums(pen)
}

test_that("group lasso paths with more active coefficients than rows are unchanged", {
  d <- group_newton_data(60, 400, 10, 5101)
  f <- sparsenal(d$X, d$y, penalty = "group", groups = d$g)
  withr::local_envvar(SPARSENAL_NO_GROUP_NEWTON = "1")
  h <- sparsenal(d$X, d$y, penalty = "group", groups = d$g)
  expect_gt(max(f$df), 1.5 * nrow(d$X))
  expect_equal(f$lambda, h$lambda)
  expect_true(all(f$kkt <= 1e-6))
  expect_lt(max(abs(group_objective(f, d) - group_objective(h, d))), 1e-7 * mean(d$y^2))
})

test_that("groups with interleaved columns or unordered labels give the same path", {
  d <- group_newton_data(80, 120, 6, 5102)
  o <- order(rep_len(seq_len(20), 120))
  f <- sparsenal(d$X, d$y, penalty = "group", groups = d$g)
  h <- sparsenal(d$X[, o], d$y, penalty = "group", groups = d$g[o])
  b <- as.matrix(f$beta)
  expect_equal(h$lambda, f$lambda)
  expect_equal(unname(as.matrix(h$beta)), unname(b[o, ]), tolerance = 1e-4)
  expect_true(all(h$kkt <= 1e-6))
  expect_equal(sum(h$polished), 0)
  k <- sparsenal(d$X, d$y, penalty = "group", groups = paste0("g", d$g))
  expect_equal(unname(as.matrix(k$beta)), unname(b), tolerance = 1e-4)
  # tall data, where the certificate reads the Gram matrix of the engine
  e <- group_newton_data(200, 60, 6, 5103)
  o <- order(rep_len(seq_len(10), 60))
  f <- sparsenal(e$X, e$y, penalty = "group", groups = e$g)
  h <- sparsenal(e$X[, o], e$y, penalty = "group", groups = e$g[o])
  expect_equal(unname(as.matrix(h$beta)), unname(as.matrix(f$beta)[o, ]), tolerance = 1e-4)
  expect_true(all(h$kkt <= 1e-6))
})

test_that("group MCP paths near saturation are certified in far fewer sweeps", {
  withr::local_envvar(SSNAL_GROUP_MCP_NEWTON = "0")   # block coordinate descent for all points
  d <- group_newton_data(200, 200, 10, 5104)
  f <- sparsenal(d$X, d$y, penalty = "groupmcp", groups = d$g)
  withr::local_envvar(SPARSENAL_NO_GROUP_NEWTON = "1")
  h <- sparsenal(d$X, d$y, penalty = "groupmcp", groups = d$g)
  expect_true(all(f$kkt <= 1e-6))
  expect_true(all(f$local_gap <= 1e-6))
  expect_lt(4 * sum(f$npasses), sum(h$npasses))
  k <- min(length(f$lambda), length(h$lambda))
  of <- group_objective(f, d, f$gamma)[seq_len(k)]
  oh <- group_objective(h, d, h$gamma)[seq_len(k)]
  expect_lt(mean(of - oh), 1e-3 * mean(d$y^2))
})

test_that("a rank-deficient design gives finite certified group fits", {
  d <- group_newton_data(50, 60, 5, 5105)
  d$X[, 6:10] <- d$X[, 1:5]
  for (P in c("group", "groupmcp")) {
    f <- sparsenal(d$X, d$y, penalty = P, groups = d$g)
    expect_true(all(is.finite(as.matrix(f$beta))))
    expect_true(all(f$kkt <= 1e-6))
  }
})
