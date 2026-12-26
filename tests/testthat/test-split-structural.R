# Structural fission refit for Gaussian genlasso / genmcp: V is regressed on
# the null space of the fused rows selected from U, not on a coefficient support.

test_that("denoising structural refit equals region means of V on the fused regions of U", {
  set.seed(20261016L)
  mu <- rep(c(0, 2, 0), each = 20)
  y <- mu + rnorm(60)
  D <- fusion_matrix_1d(60)
  fit <- split_infer(NULL, y, penalty = "genlasso", D = D, lambda = 5, sigma = 1, seed = 11)
  # Recreate the split exactly as split_infer does (gaussian, noise_ratio = 1).
  set.seed(11); w <- rnorm(60, sd = 1); U <- y + w; V <- y - w
  sel <- sparsenal(NULL, U, penalty = "genlasso", D = D, lambda = 5)
  db <- abs(as.numeric(D %*% as.numeric(as.matrix(sel$beta)[, 1])))
  expect_identical(fit$structure$fused_rows, which(db <= 1e-6))
  reg <- fit$structure$region
  expect_length(reg, 60)
  expect_true(all(reg >= 1))
  # Regions are the components of the chain cut at the boundary rows.
  expect_identical(as.integer(cumsum(c(1, db > 1e-6))), as.integer(reg))
  expect_equal(unname(fit$theta), as.numeric(tapply(V, reg, mean)), tolerance = 1e-10)
  expect_equal(fit$table$std.error, sqrt(2) / sqrt(tabulate(reg)), tolerance = 1e-10)
  expect_equal(fit$structure$region_size, tabulate(reg))
  # A region difference has variance sigma_V^2 (1/|C_a| + 1/|C_b|).
  k <- length(fit$theta)
  if (k >= 2) {
    L <- numeric(k); L[1] <- -1; L[2] <- 1
    ct <- split_contrast(fit, L)
    expect_equal(ct$estimate, unname(fit$theta[2] - fit$theta[1]), tolerance = 1e-12)
    expect_equal(ct$std.error, sqrt(2 * (1 / tabulate(reg)[1] + 1 / tabulate(reg)[2])), tolerance = 1e-10)
  }
})

test_that("regression structural refit uses X N(U) without an intercept", {
  set.seed(20261018L)
  n <- 120; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  b0 <- rep(c(0, 1), each = 10)
  y <- drop(x %*% b0) + rnorm(n)
  D <- fusion_matrix_1d(p)
  fit <- split_infer(x, y, penalty = "genlasso", D = D, sigma = 1, nfolds = 5, seed = 3)
  N <- as.matrix(fit$structure$basis)
  set.seed(3); w <- rnorm(n); V <- y - w
  A <- x %*% N
  expect_equal(unname(fit$theta), as.numeric(solve(crossprod(A), crossprod(A, V))), tolerance = 1e-8)
  expect_equal(unname(fit$vcov), 2 * solve(crossprod(A)), tolerance = 1e-8, ignore_attr = TRUE)
  expect_null(fit$active)
  expect_true(all(fit$boundary %in% seq_len(nrow(D))))
})

test_that("structural refit rejects unsupported inputs", {
  set.seed(20261019L)
  y <- rnorm(30); D <- fusion_matrix_1d(30)
  expect_error(split_infer(NULL, y, penalty = "genlasso", D = D, sigma = 1), "lambda")
  expect_error(split_infer(NULL, y, penalty = "genlasso", D = D, lambda = 2), "sigma")
  expect_error(split_infer(NULL, y, penalty = "lasso", sigma = 1))
  expect_error(split_contrast(list(), 1), "structural")
})
