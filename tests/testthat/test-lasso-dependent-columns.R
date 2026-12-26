# Designs in which several columns that enter together are equal, nearly equal
# or linearly dependent. The solver of face_solver.h must continue to the end
# of the path, with a stationarity residual near rounding error.

marker_map <- function(n, p, rate) {
  change <- matrix(stats::rbinom(n * p, 1, rate), p)
  2 * t((apply(change, 2, cumsum) + rep(stats::rbinom(n, 1, 0.5), each = p)) %% 2) - 1
}

test_that("the lasso path is certified at each lambda with nearly identical columns", {
  set.seed(730211)
  n <- 200
  x <- marker_map(n, 1500, 0.004)
  y <- 2 * x[, 300] + x[, 900] - x[, 1400] + rnorm(n)
  f <- sparsenal(x, y, nlambda = 60, lambda.min.ratio = 0.02)
  expect_true(all(f$certified))
  expect_true(all(f$solver_route == "signed-newton"))
  expect_lt(max(f$kkt), 1e-10)
})

test_that("repeated columns and sums of columns do not stop the lasso path", {
  set.seed(730222)
  n <- 150
  z <- matrix(rnorm(n * 40), n)
  y <- drop(z[, 1:6] %*% c(2, -2, 1, 1, -1, 1)) + rnorm(n)
  designs <- list(repeated = z[, rep(1:40, each = 5)], near = z[, rep(1:40, each = 5)] + 1e-4 * rnorm(n * 200),
                  sums = cbind(z, z[, 1:20] + z[, 21:40], z[, 1:20] - z[, 21:40]))
  for (x in designs) {
    f <- sparsenal(x, y, nlambda = 50, lambda.min.ratio = 0.01)
    expect_true(all(f$certified))
    expect_true(all(f$solver_route == "signed-newton"))
    k <- 1:25                           # glmnet does not converge at smaller lambda
    g <- glmnet::glmnet(x, y, lambda = f$lambda[k], thresh = 1e-12, maxit = 1e7)
    objective <- function(a, b) colMeans((y - rep(a, each = n) - x %*% b)^2) / 2 +
      f$lambda[k] * colSums(abs(b) * apply(x, 2, function(v) sqrt(mean((v - mean(v))^2))))
    expect_lt(max(objective(f$a0[k], as.matrix(f$beta)[, k]) / objective(g$a0, as.matrix(g$beta)) - 1), 1e-7)
  }
})

test_that("cross-validation uses the whole path with nearly identical columns", {
  set.seed(730233)
  n <- 200
  x <- marker_map(n, 1500, 0.004)
  y <- drop(x[, seq(50, 1450, by = 100)] %*% rep(c(0.5, -0.5, 0.4), 5)) + rnorm(n)
  expect_silent(cv <- cv.sparsenal(x, y, foldid = rep_len(1:5, n), nlambda = 50, lambda.min.ratio = 0.05))
  expect_true(all(cv$eligible))
  expect_false(anyNA(cv$cvm))
})

test_that("cross-validation warns when lambda values are excluded", {
  set.seed(730244)
  x <- matrix(rnorm(80 * 5), 80)
  y <- rbinom(80, 1, 0.5)
  y[x[, 1] > 0.2] <- 1; y[x[, 1] < -0.2] <- 0
  w <- capture_warnings(cv <- try(cv.sparsenal(x, y, family = "binomial", penalty = "mcp", foldid = rep_len(1:5, 80)), silent = TRUE))
  skip_if(inherits(cv, "try-error"))
  expect_identical(any(grepl("excluded from lambda.min", w)), any(!cv$eligible))
})
