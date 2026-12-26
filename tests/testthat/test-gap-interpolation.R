# With more predictors than observations, an MCP fit can interpolate the response
# with each nonzero group beyond the range of the penalty. The convex majorant is
# then the loss alone on these groups, and its own value bounds the gap.
test_that("group MCP fits that interpolate the response are certified", {
  grid <- expand.grid(row = 1:12, column = 1:12)
  half <- c(lapply(1:11, function(i) which(grid$row <= i)), lapply(2:12, function(i) which(grid$row >= i)),
            lapply(1:11, function(i) which(grid$column <= i)), lapply(2:12, function(i) which(grid$column >= i)))
  set.seed(1337861545)
  x <- matrix(rnorm(150 * 144), 150)
  y <- drop(x %*% (grid$row %in% 4:8 & grid$column %in% 3:9)) + rnorm(150)
  fold <- sample(rep_len(1:5, 150))
  direct <- group(half, overlap = "direct")
  lambda <- sparsenal(x, y, terms = direct, penalty = "mcp")$lambda
  fit <- sparsenal(x[fold != 5, ], y[fold != 5], terms = direct, penalty = "mcp", lambda = lambda)
  rss <- colSums((y[fold != 5] - rep(fit$a0, each = 120) - x[fold != 5, ] %*% as.matrix(fit$beta))^2)
  expect_true(all(rss < 1e-12))
  expect_true(all(fit$certified))
  expect_true(all(fit$local_gap < 1e-10))
})
