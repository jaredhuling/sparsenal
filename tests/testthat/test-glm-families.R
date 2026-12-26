test_that("native binomial/logit matches base-R family functions", {
  set.seed(1)
  eta <- seq(-6, 6, length.out = 50)
  fam <- binomial()
  pr <- sparsenal:::glm_family_probe_cpp(3L, 1.0, 0.0, eta,
                                         y = rep(0, length(eta)),
                                         wt = rep(1, length(eta)))
  expect_equal(pr$mu, fam$linkinv(eta), tolerance = 1e-10)
  expect_equal(pr$mu_eta, fam$mu.eta(eta), tolerance = 1e-10)
  expect_equal(pr$variance, fam$variance(fam$linkinv(eta)), tolerance = 1e-10)
})

test_that("native binomial deviance matches base-R", {
  set.seed(2)
  n <- 40
  eta <- rnorm(n)
  mu <- binomial()$linkinv(eta)
  y <- rbinom(n, 1, mu)
  wt <- rep(1, n)
  pr <- sparsenal:::glm_family_probe_cpp(3L, 1.0, 0.0, eta, y, wt)
  expect_equal(pr$dev, sum(binomial()$dev.resids(y, mu, wt)), tolerance = 1e-8)
})

test_that("native poisson/log matches base-R", {
  eta <- seq(-2, 3, length.out = 30)
  fam <- poisson()
  mu <- fam$linkinv(eta)
  y <- round(mu)
  pr <- sparsenal:::glm_family_probe_cpp(7L, 1.0, 0.0, eta, y, rep(1, length(eta)))
  expect_equal(pr$mu, mu, tolerance = 1e-10)
  expect_equal(pr$variance, fam$variance(mu), tolerance = 1e-10)
  expect_equal(pr$dev, sum(fam$dev.resids(y, mu, rep(1, length(eta)))), tolerance = 1e-8)
})
