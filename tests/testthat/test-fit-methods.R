gd <- function(seed = 1, n = 120, p = 10) {
  set.seed(seed); x <- matrix(rnorm(n * p), n, p)
  list(x = x, y = as.numeric(x %*% c(2, -1.5, 1, rep(0, p - 3))) + rnorm(n))
}

test_that("deviance() returns the per-lambda deviance vector", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "lasso")
  expect_identical(deviance(fit), fit$deviance)
  expect_length(deviance(fit), length(fit$lambda))
})

test_that("deviance() stores the original-scale loss for analysis penalties", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "genlasso", D = fusion_matrix_1d(10))
  expect_silent(dv <- deviance(fit))
  expect_equal(dv,colSums((d$y-d$x%*%fit$beta)^2),tolerance=1e-10)
  expect_length(dv,length(fit$lambda))
})

test_that("older fits without stored deviance retain the NA warning", {
  fit <- structure(list(penalty="sgl",lambda=c(.2,.1)),class="sparsenal")
  expect_warning(dv <- deviance(fit),"not available")
  expect_true(all(is.na(dv)))
  expect_length(dv,2L)
})

test_that("print shows family, penalty, and training deviance explained", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "lasso")
  out <- paste(capture.output(print(fit)), collapse = "\n")
  expect_match(out, "lasso")
  expect_match(out, "Training deviance explained (%)", fixed = TRUE)
})

test_that("summary runs and returns invisibly", {
  d <- gd(); fit <- sparsenal(d$x, d$y, penalty = "lasso")
  expect_output(s <- summary(fit))
  expect_identical(s, fit)
})
