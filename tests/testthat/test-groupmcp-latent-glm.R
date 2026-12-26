test_that("latent group MCP for GLMs is certified when all groups are selected", {
  g <- lapply(seq(1, 25, by = 3), function(s) s:(s + 5))
  set.seed(20261225)
  x <- matrix(rnorm(400 * 30), 400); eta <- drop(x[, 1:6] %*% rep(0.4, 6))
  for (fam in c("binomial", "poisson")) {
    y <- if (fam == "binomial") rbinom(400, 1, plogis(eta)) else rpois(400, exp(eta))
    f <- sparsenal(x, y, family = fam, penalty = "groupmcp", groups = g, nlambda = 15)
    expect_equal(sum(f$beta[, 15] != 0), 30)
    expect_true(all(f$certified))
  }
})
