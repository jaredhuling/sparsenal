test_that("ssnal_solve_one reaches a small KKT residual", {
  set.seed(31)
  n <- 80; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  beta0 <- c(rep(1, 3), rep(0, p - 3))
  y <- X %*% beta0 + rnorm(n)
  s <- standardize_inputs(X, y)
  A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  lambda <- 0.1 * lambda_max(A, b)
  pen <- lasso_penalty()
  fit <- ssnal_solve_one(A, b, lambda, pen, solver = "direct")
  expect_lt(pen$kkt_residual(fit$x, A, b, lambda), 1e-6)
})

test_that("ssnal_solve_one with A = I returns soft(b, lambda)", {
  set.seed(32)
  n <- 10; A <- diag(n); b <- rnorm(n); lambda <- 0.25
  pen <- lasso_penalty()
  # Exactness of the prox identity: pin a tight tol (engine default is now 1e-6,
  # which would only reproduce soft(b, lambda) to ~1e-6 KKT).
  fit <- ssnal_solve_one(A, b, lambda, pen, solver = "direct", tol = 1e-8)
  expect_equal(fit$x, pen$prox(b, lambda), tolerance = 1e-6)
})

test_that("lambda >= lambda_max gives the zero solution", {
  set.seed(33)
  n <- 40; p <- 6
  X <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  s <- standardize_inputs(X, y); A <- s$Xs / sqrt(n); b <- s$yc / sqrt(n)
  pen <- lasso_penalty()
  fit <- ssnal_solve_one(A, b, lambda_max(A, b) * 1.0001, pen, solver = "auto")
  expect_equal(fit$x, numeric(p), tolerance = 1e-7)
})
