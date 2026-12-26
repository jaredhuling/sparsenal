# Row weights of D (d.weights): row i of the penalty carries lambda c_i.
set.seed(20261020)
.dw_p <- 40; .dw_D <- sparsenal:::fusion_matrix_1d(.dw_p)
.dw_y <- rep(c(0, 2, -1, 1), each = 10) + rnorm(.dw_p, sd = 0.5)
.dw_c <- runif(nrow(.dw_D), 0.3, 3)

test_that("generalized lasso d.weights equal the operator diag(c) D", {
  f <- sparsenal(NULL, .dw_y, penalty = "genlasso", D = .dw_D, d.weights = .dw_c, nlambda = 15)
  g <- sparsenal(NULL, .dw_y, penalty = "genlasso", D = Matrix::Diagonal(x = .dw_c) %*% .dw_D, nlambda = 15)
  expect_equal(f$lambda, g$lambda, tolerance = 1e-10)
  expect_equal(unname(as.matrix(f$beta)), unname(as.matrix(g$beta)), tolerance = 1e-8)
  expect_true(all(f$certified))
  # A zero weight leaves its row unpenalized, the same as dropping the row.
  c0 <- .dw_c; c0[c(5, 22)] <- 0
  f0 <- sparsenal(NULL, .dw_y, penalty = "genlasso", D = .dw_D, d.weights = c0, nlambda = 12)
  g0 <- sparsenal(NULL, .dw_y, penalty = "genlasso", D = .dw_D[-c(5, 22), ], d.weights = c0[-c(5, 22)],
                  lambda = f0$lambda)
  expect_equal(unname(as.matrix(f0$beta)), unname(as.matrix(g0$beta)), tolerance = 1e-8)
  # With a design and gamma > 0, and through cv.sparsenal.
  n <- 80; x <- matrix(rnorm(n * .dw_p), n, .dw_p); yx <- drop(x %*% rep(c(0, 1, -1, 0), each = 10)) + rnorm(n)
  fx <- sparsenal(x, yx, penalty = "genlasso", D = .dw_D, d.weights = .dw_c, gamma = 0.5, nlambda = 10)
  gx <- sparsenal(x, yx, penalty = "genlasso", D = Matrix::Diagonal(x = .dw_c) %*% .dw_D, gamma = 0.5,
                  lambda = fx$lambda)
  expect_equal(unname(as.matrix(fx$beta)), unname(as.matrix(gx$beta)), tolerance = 1e-7)
  cv <- cv.sparsenal(x, yx, penalty = "genlasso", D = .dw_D, d.weights = .dw_c, nfolds = 3, nlambda = 8)
  expect_true(is.finite(cv$lambda.min))
  expect_error(sparsenal(NULL, .dw_y, penalty = "genlasso", D = .dw_D, d.weights = .dw_c[-1]), "nrow")
  expect_error(sparsenal(x, yx, penalty = "lasso", d.weights = .dw_c), "genlasso")
})

test_that("generalized MCP d.weights: constant weights rescale lambda", {
  f1 <- sparsenal(NULL, .dw_y, penalty = "genmcp", D = .dw_D, nlambda = 10)
  f2 <- sparsenal(NULL, .dw_y, penalty = "genmcp", D = .dw_D, d.weights = rep(2, nrow(.dw_D)),
                  lambda = f1$lambda / 2)
  expect_true(all(f1$certified)); expect_true(all(f2$certified))
  expect_equal(f2$objective, f1$objective, tolerance = 1e-7)
  expect_equal(unname(as.matrix(f2$beta)), unname(as.matrix(f1$beta)), tolerance = 1e-5)
})

test_that("generalized MCP d.weights match group fused MCP with singleton groups", {
  old <- Sys.getenv("SSNAL_GENMCP_JUMP", unset = NA); Sys.setenv(SSNAL_GENMCP_JUMP = "0")
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_GENMCP_JUMP") else Sys.setenv(SSNAL_GENMCP_JUMP = old))
  fg <- sparsenal(NULL, .dw_y, penalty = "genmcp", D = .dw_D, d.weights = .dw_c, nlambda = 12)
  ff <- sparsenal(NULL, .dw_y, penalty = "groupfusedmcp", D = .dw_D, d.groups = seq_len(nrow(.dw_D)),
                  group.weights = .dw_c, lambda = fg$lambda)
  expect_true(all(fg$certified)); expect_true(all(ff$certified))
  # Both report sum_i MCP(|(D beta)_i|; lambda c_i, gamma) + 1/2 RSS (n_X = 1 for x = NULL).
  expect_lt(max(abs(fg$objective - ff$objective) / abs(ff$objective)), 1e-6)
  # The reported objective is the weighted one.
  t <- abs(as.numeric(.dw_D %*% fg$beta[, 6])); mu <- fg$lambda[6] * .dw_c
  obj <- 0.5 * sum((.dw_y - fg$beta[, 6])^2) +
    sum(ifelse(t <= 3 * mu, mu * t - t^2 / 6, 3 * mu^2 / 2))
  expect_equal(fg$objective[6], obj, tolerance = 1e-10)
})

test_that("generalized MCP d.weights for a design and a GLM family are certified", {
  n <- 120; x <- matrix(rnorm(n * .dw_p), n, .dw_p)
  eta <- drop(x %*% rep(c(0, 0.8, -0.8, 0), each = 10))
  yb <- rbinom(n, 1, plogis(eta))
  # A short path (to 0.2 lambda_max) stays clear of separation.
  f <- sparsenal(x, yb, family = "binomial", penalty = "genmcp", D = .dw_D, d.weights = .dw_c,
                 nlambda = 8, lambda.min.ratio = 0.2)
  expect_true(all(f$certified))
  f1 <- sparsenal(x, yb, family = "binomial", penalty = "genmcp", D = .dw_D, nlambda = 8,
                  lambda.min.ratio = 0.2)
  f2 <- sparsenal(x, yb, family = "binomial", penalty = "genmcp", D = .dw_D,
                  d.weights = rep(3, nrow(.dw_D)), lambda = f1$lambda / 3)
  expect_true(all(f1$certified)); expect_true(all(f2$certified))
  expect_equal(f2$objective, f1$objective, tolerance = 1e-6)
  yg <- eta + rnorm(n)
  fx <- sparsenal(x, yg, penalty = "genmcp", D = .dw_D, d.weights = .dw_c, nlambda = 8)
  expect_true(all(fx$certified))
})
