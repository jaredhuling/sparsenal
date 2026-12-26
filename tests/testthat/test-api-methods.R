test_that("coef returns (intercept + p) x nlambda with row names", {
  set.seed(51)
  X <- matrix(rnorm(50 * 4), 50, 4); y <- rnorm(50)
  # The dimension assertion needs the complete requested grid rather than the
  # documented, potentially truncated default path.
  fit <- sparsenal(
    X, y, control = list(engine = "R", fdev = 0, devmax = 2), nlambda = 10
  )
  cf <- coef(fit)
  expect_equal(dim(cf), c(5, 10))
  expect_equal(rownames(cf)[1], "(Intercept)")
})

test_that("predict at a specific lambda equals manual a0 + X beta", {
  set.seed(52)
  X <- matrix(rnorm(50 * 4), 50, 4); y <- rnorm(50)
  fit <- sparsenal(X, y, control = list(engine = "R"), nlambda = 10)
  j <- 6
  p1 <- as.numeric(predict(fit, X, s = fit$lambda[j]))
  p2 <- as.numeric(fit$a0[j] + X %*% fit$beta[, j])
  expect_equal(p1, p2, tolerance = 1e-10)
})

test_that("print returns the object invisibly and plot does not error", {
  set.seed(53)
  X <- matrix(rnorm(40 * 3), 40, 3); y <- rnorm(40)
  fit <- sparsenal(X, y, control = list(engine = "R"), nlambda = 8)
  expect_invisible(print(fit))
  skip_if_not_installed("ggplot2", "3.5.0")
  p <- plot(fit)
  built <- ggplot2::ggplot_build(p)
  expect_silent(ggplot2::ggplotGrob(p))
  active <- rowSums(as.matrix(fit$beta) != 0) > 0
  expect_equal(nrow(built$data[[3L]]), sum(active) * length(fit$lambda))
  expect_equal(sort(built$data[[3L]]$y), sort(as.vector(as.matrix(fit$beta)[active, ])))
})

test_that("coefficients carry the column names of x", {
  set.seed(20261108)
  x <- matrix(rnorm(60 * 4), 60, 4, dimnames = list(NULL, c("a", "b", "c", "d")))
  y <- drop(x %*% c(1, -1, 0, 0)) + rnorm(60)
  fit <- sparsenal(x, y, nlambda = 5)
  expect_identical(rownames(fit$beta), colnames(x))
  expect_identical(rownames(coef(fit)), c("(Intercept)", colnames(x)))
  cvfit <- cv.sparsenal(x, y, nlambda = 5, nfolds = 3)
  expect_identical(rownames(coef(cvfit, s = "lambda.min")), c("(Intercept)", colnames(x)))
  # without column names the rows keep their positional labels
  fit0 <- sparsenal(unname(x), y, nlambda = 5)
  expect_null(rownames(fit0$beta))
  expect_identical(rownames(coef(fit0)), c("(Intercept)", paste0("V", 1:4)))
})
