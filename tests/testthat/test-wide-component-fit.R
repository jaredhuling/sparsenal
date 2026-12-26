test_that("wide graph fits certify both the component fit and the full fallback", {
  skip_if_not_installed("withr")
  set.seed(9224)
  n <- 60L
  p <- 120L
  X <- matrix(rnorm(n*p), n)
  D <- fusion_matrix_1d(p)
  off <- runif(n, -.1, .1)
  w <- sample(0:3, n, TRUE)
  eta <- off + .3*as.numeric(scale(rowSums(X[, 31:60])))
  y <- list(gaussian = rnorm(n) + eta, binomial = rbinom(n, 1, plogis(eta)),
            poisson = rpois(n, exp(eta)))
  for (fam in names(y)) {
    fit <- function(disable) withr::with_envvar(
      c(SSNAL_NO_GAUSSIAN_FACE = disable, SSNAL_NO_DENSE_FACE = disable,
        SSNAL_GRAPH_NEWTON = NA_character_, SSNAL_WIDE_ZFORM = NA_character_),
      sparsenal(X, y[[fam]], family = fam, penalty = "genlasso", D = D,
        weights = if (fam != "gaussian") w, offset = if (fam != "gaussian") off,
        lambda = sqrt(n)*c(40, 5, 1), tol = 1e-6, control = list(sieve = FALSE)))
    a <- fit(NA_character_)
    b <- fit("1")
    expect_true(any(grepl("genlasso-predictor", a$diagnostics$solver_route)))
    expect_true(all(a$certified & b$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    expect_lt(max(abs(X %*% (a$beta-b$beta))), 1e-4)
  }
})
