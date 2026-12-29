# The fit with a constant coefficient at lambda_max, for data sets that are
# large enough for the rounding error of the partial likelihood to exceed the
# decrease of the last Newton steps.
chain_data <- function(seed, n, p) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  for (j in 2:p) x[, j] <- 0.9 * x[, j - 1] + sqrt(0.19) * x[, j]
  event <- rexp(n, exp(-drop(x %*% rep(c(0, 1), each = p / 2)) / sqrt(p)))
  censor <- rexp(n, 0.4)
  D <- Matrix::bandSparse(p - 1, p, k = 0:1, diagonals = list(rep(-1, p - 1), rep(1, p - 1)))
  list(x = x, y = survival::Surv(pmin(event, censor), event <= censor), D = D)
}

test_that("the starting fit of a fused Cox model agrees with coxph on large data", {
  skip_if_not_installed("survival")
  for (seed in 7301:7312) {
    d <- chain_data(seed, 3000, 24)
    fit <- sparsenal(d$x, d$y, family = "cox", penalty = "genlasso", D = d$D, nlambda = 3, lambda.min.ratio = 0.5)
    total <- rowSums(d$x)
    expect_equal(fit$beta[1, 1], unname(coef(survival::coxph(d$y ~ total))), tolerance = 1e-4)
    expect_true(all(fit$converged))
  }
})

test_that("a constant coefficient without a finite maximum is still an error", {
  skip_if_not_installed("survival")
  set.seed(7313)
  x <- matrix(rnorm(200 * 6), 200)
  D <- Matrix::bandSparse(5, 6, k = 0:1, diagonals = list(rep(-1, 5), rep(1, 5)))
  y <- survival::Surv(rank(-rowSums(x)), rep(1, 200))
  expect_error(sparsenal(x, y, family = "cox", penalty = "genlasso", D = D), "no maximum")
})
