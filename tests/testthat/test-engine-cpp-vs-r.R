test_that("cpp and R engines agree along the path", {
  set.seed(71)
  n <- 100; p <- 25
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% c(rep(1.5, 5), rep(0, p - 5)) + rnorm(n))
  fr <- sparsenal(X, y, control = list(engine = "R"),   nlambda = 40, tol = 1e-9)
  fc <- sparsenal(X, y, control = list(engine = "cpp"), nlambda = 40, tol = 1e-9)
  expect_equal(fc$beta, fr$beta, tolerance = 1e-5)
  expect_equal(fc$a0,   fr$a0,   tolerance = 1e-5)
})

test_that("cpp engine matches glmnet predictions", {
  skip_if_not_installed("glmnet")
  set.seed(72)
  n <- 150; p <- 40
  X <- matrix(rnorm(n * p), n, p)
  y <- as.numeric(X %*% c(rep(2, 6), rep(0, p - 6)) + rnorm(n))
  g <- glmnet::glmnet(X, y, alpha = 1, standardize = TRUE, thresh = 1e-14)
  fc <- sparsenal(X, y, control = list(engine = "cpp"), lambda = g$lambda, tol = 1e-9)
  for (j in seq_along(g$lambda)) {
    pg <- as.numeric(predict(g, X, s = g$lambda[j]))
    pf <- as.numeric(predict(fc, X, s = g$lambda[j]))
    expect_lt(max(abs(pg - pf)) / (1 + max(abs(pg))), 5e-3)
  }
})

test_that("all three solvers give the same solution (cpp)", {
  set.seed(73)
  n <- 80; p <- 20
  X <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  base <- sparsenal(X, y, control = list(engine = "cpp", solver = "direct"), nlambda = 20, tol = 1e-9)
  for (sv in c("cg", "auto")) {
    f <- sparsenal(X, y, control = list(engine = "cpp", solver = sv), nlambda = 20, tol = 1e-9)
    expect_equal(f$beta, base$beta, tolerance = 1e-5)
  }
})
