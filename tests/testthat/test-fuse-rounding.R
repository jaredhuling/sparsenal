# Slopes shared among groups, where at some lambda the last decrease of the
# objective is below its rounding error (groupfused_face.h).
shared_slopes <- function(seed, groups = 30, n = 900, q) {
  set.seed(seed)
  g <- factor(sample(sprintf("g%02d", seq_len(groups)), n, TRUE, prob = rexp(groups) + 0.2))
  z <- matrix(rnorm(n * q), n) + 0.8 * rnorm(n)
  colnames(z) <- paste0("z", seq_len(q))
  b <- matrix(rnorm(groups * q) * (runif(groups * q) < 0.2), groups) + 1
  d <- data.frame(g, z)
  d$y <- rowSums(z * b[as.integer(g), ]) + rnorm(groups, 0, 3)[as.integer(g)] + 2 * rnorm(n)
  terms <- paste0("fuse(z", seq_len(q), ", by = g)", collapse = " + ")
  list(data = d, formula = stats::as.formula(paste("y ~ lasso(g, multiplier = 0) +", terms)))
}

test_that("the active-set solver continues where the decrease is below rounding error", {
  skip_on_cran()
  for (d in list(shared_slopes(20260016, q = 6), shared_slopes(20260061, q = 6),
                 shared_slopes(20260249, groups = 20, n = 400, q = 6))) {
    f <- suppressMessages(sparsenal(d$formula, data = d$data, nlambda = 40, lambda.min.ratio = 0.001))
    expect_true(all(f$certified))
    expect_true(all(f$solver_route == "groupfused-face"))
    expect_lt(max(f$kkt), 1e-8)
    expect_true(all(diff(f$objective) < 0))
  }
})
