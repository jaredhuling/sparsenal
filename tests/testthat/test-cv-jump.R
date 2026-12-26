# An MCP path can jump from zero to a large model. At the first lambda the fit
# to all the data is zero while the folds may already have jumped.
grid_problem <- function(seed, cox = FALSE) {
  g <- expand.grid(r = 1:8, c = 1:8)
  sides <- c(lapply(1:7, function(i) which(g$r <= i)), lapply(2:8, function(i) which(g$r >= i)),
             lapply(1:7, function(i) which(g$c <= i)), lapply(2:8, function(i) which(g$c >= i)))
  b <- as.numeric(g$r %in% 3:6 & g$c %in% 2:6)
  set.seed(seed)
  x <- matrix(rnorm(120 * 64), 120)
  eta <- drop(x %*% b)
  list(x = x, sides = sides, b = b, foldid = sample(rep_len(1:5, 120)), y = eta + rnorm(120))
}

test_that("the error where the full fit is zero is that of the zero model", {
  skip_on_cran()
  hit <- 0
  for (seed in 20261510 + 1:6) {
    d <- grid_problem(seed)
    cv <- suppressMessages(cv.sparsenal(d$x, d$y, foldid = d$foldid, penalty = "mcp",
      terms = group(d$sides, weights = rep(1, 28), overlap = "direct")))
    zero <- which(colSums(as.matrix(cv$sparsenal.fit$beta) != 0) == 0)
    at_zero <- mean(vapply(1:5, function(k) mean((d$y[d$foldid == k] - mean(d$y[d$foldid != k]))^2), 0))
    expect_equal(cv$cvm[zero], rep(at_zero, length(zero)), tolerance = 1e-8)
    fold1 <- suppressMessages(sparsenal(d$x[d$foldid != 1, ], d$y[d$foldid != 1], lambda = cv$lambda[1], penalty = "mcp",
      terms = group(d$sides, weights = rep(1, 28), overlap = "direct")))
    hit <- hit + any(fold1$beta != 0)
    for (s in c("lambda.min", "lambda.1se")) expect_gt(sum(coef(cv, s = s)[-1] != 0), 0)
  }
  expect_gt(hit, 0)       # folds with a jump before the full fit occur in these data sets
})

test_that("the zero model is selected for noise", {
  set.seed(20261530)
  x <- matrix(rnorm(100 * 20), 100); y <- rnorm(100)
  cv <- cv.sparsenal(x, y, penalty = "mcp", foldid = rep_len(1:5, 100))
  expect_equal(cv$index[["1se"]], 1)
  expect_equal(sum(coef(cv, s = "lambda.1se")[-1] != 0), 0)
})

test_that("cross-validation of Cox models follows the same rule", {
  d <- grid_problem(20261531)
  set.seed(20261532)
  time <- rexp(120, exp(drop(d$x %*% d$b) / 3)); y <- cbind(time = time, status = 1)
  cv <- suppressWarnings(suppressMessages(cv.sparsenal(d$x, y, family = "cox", ties = "breslow", foldid = d$foldid, penalty = "mcp",
    terms = group(d$sides, weights = rep(1, 28), overlap = "direct"))))
  eta0 <- vapply(1:5, function(k) {
    dev <- function(i) -2 * sum(vapply(which(seq_len(120) %in% i), function(j) -log(sum(time[i] >= time[j])), 0))
    (dev(1:120) - dev(which(d$foldid != k))) / sum(d$foldid == k)
  }, 0)
  expect_equal(cv$cvm[1], mean(eta0), tolerance = 1e-8)
})
