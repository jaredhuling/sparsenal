test_that("binomial deviance preserves extreme probability information", {
  y <- c(1, 1, 1, 0, 0, 0)
  mu <- matrix(c(1e-4, 1e-8, 1e-12,
                 1 - 1e-4, 1 - 1e-8, 1 - 1e-12), ncol = 1)

  got <- sparsenal:::.binomial_deviance(y, mu)
  expected <- -2 * c(log(mu[1:3, 1]), log1p(-mu[4:6, 1]))

  expect_equal(as.numeric(got), expected, tolerance = 1e-12)
  expect_true(all(diff(got[1:3, 1]) > 0))
  expect_true(all(diff(got[4:6, 1]) > 0))
  expect_gt(got[3, 1], -2 * log(1e-5))
})

test_that("binomial deviance remains finite at numeric probability boundaries", {
  y <- c(1, 0, 1, 0)
  mu <- cbind(c(0, 1, .Machine$double.xmin / 2, 1),
              c(1, 0, 1e-300, 1 - .Machine$double.eps))

  got <- sparsenal:::.binomial_deviance(y, mu)

  expect_true(all(is.finite(got)))
  expect_equal(got[1, 1], -2 * log(.Machine$double.xmin))
  expect_equal(got[2, 1], -2 * log(.Machine$double.eps))
  expect_equal(got[3, 2], -2 * log(1e-300))
})

test_that("CV and ALO use the same stable binomial per-observation loss", {
  y <- c(0, 1, 0, 1)
  mu <- cbind(c(1 - 1e-12, 1e-12, 0.7, 0.8),
              c(1, 0, 0.2, 0.9))
  loss <- sparsenal:::.alo_per_obs_loss(
    y, mu, "binomial", "deviance"
  )

  expect_equal(loss, sparsenal:::.binomial_deviance(y, mu))
  expect_equal(
    sparsenal:::cv_measure(y, mu, "binomial", "deviance"),
    colMeans(loss)
  )
})
