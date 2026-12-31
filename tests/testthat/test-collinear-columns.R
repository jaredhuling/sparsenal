# Linearly dependent columns whose penalty is flat (MCP past its knot, columns
# without a penalty) give singular Newton systems. The solution is not unique,
# but the fitted values are, and the coefficients returned must stay moderate.

collinear_design <- function(kind, seed, n = 120L, k = 10L) {
  set.seed(seed)
  z <- matrix(rnorm(n * k), n, k)
  # Keep the sums and copies exact. The rounded analogues have their own
  # tests for the objective in the small unpenalized direction.
  if (kind == "sums") z <- round(z * 2^16) / 2^16
  x <- switch(kind,
    duplicated = cbind(z, z, z %*% diag(runif(k, 0.5, 2))),
    sums = cbind(z, z + z[, c(2:k, 1)], z - 2 * z[, c(3:k, 1:2)]),
    indicators = do.call(cbind, lapply(seq_len(k), function(j) unname(outer(sample(1:4, n, TRUE), 1:4, "==")) * 1)))
  p <- ncol(x)
  b <- numeric(p); b[1:6] <- c(1, -1, 0.8, 1.2, -1, 0.6)
  free <- rep(1, p); free[c(1:4, p %/% 3 + 1:4)] <- 0
  list(x = x, eta = drop(x %*% b), free = free, groups = rep(seq_len(ceiling(p / 4)), each = 4)[seq_len(p)])
}
collinear_response <- function(d, family, seed) {
  set.seed(seed)
  n <- nrow(d$x)
  switch(family, binomial = as.numeric(runif(n) < plogis(d$eta)), poisson = rpois(n, exp(pmin(d$eta / 2, 3))))
}
expect_regular <- function(fit, bound = 10) {
  expect_true(all(fit$certified), info = fit$penalty)
  expect_lt(max(abs(as.matrix(fit$beta))), bound)
}

test_that("GLM paths with linearly dependent columns are certified with moderate coefficients", {
  for (family in c("binomial", "poisson")) for (kind in c("duplicated", "sums", "indicators")) for (seed in 9101:9103) {
    d <- collinear_design(kind, seed)
    y <- collinear_response(d, family, seed + 50L)
    fit <- function(...) sparsenal(..., y = y, family = family, nlambda = 20)
    for (penalty in c("lasso", "mcp")) {
      expect_regular(fit(d$x, penalty = penalty))
      expect_regular(fit(d$x, penalty = penalty, penalty.factor = d$free))
    }
    expect_regular(fit(d$x, penalty = "groupmcp", groups = d$groups))
  }
})

test_that("sparse GLM paths with unpenalized dependent columns are certified", {
  for (family in c("binomial", "poisson")) for (kind in c("duplicated", "indicators")) {
    d <- collinear_design(kind, 9111L)
    y <- collinear_response(d, family, 9161L)
    for (penalty in c("lasso", "mcp"))
      expect_regular(sparsenal(Matrix::Matrix(d$x, sparse = TRUE), y, family = family, penalty = penalty,
                               nlambda = 20, penalty.factor = d$free))
  }
})

test_that("duplicated unpenalized columns leave the logistic lasso fit unchanged", {
  d <- collinear_design("duplicated", 9121L)
  y <- collinear_response(d, "binomial", 9171L)
  z <- d$x[, 1:10]
  one <- sparsenal(z, y, family = "binomial", nlambda = 20, penalty.factor = rep(c(0, 1), c(4, 6)))
  two <- sparsenal(cbind(z, z), y, family = "binomial", lambda = one$lambda, penalty.factor = rep(rep(c(0, 1), c(4, 6)), 2))
  expect_regular(two)
  expect_equal(predict(two, cbind(z, z)), predict(one, z), tolerance = 1e-3, ignore_attr = TRUE)
})

test_that("Gaussian group MCP on dependent groups does not depend on the order of the rows", {
  set.seed(9131L)
  n <- 60L; p <- 24L
  sets <- lapply(seq(1L, p - 5L, by = 3L), function(i) i:(i + 5L))
  x <- matrix(rnorm(n * p), n)
  y <- drop(x[, 4:9] %*% c(1.5, -1, 1, 0.8, -1.2, 1)) + rnorm(n)
  long <- unlist(sets); groups <- rep(seq_along(sets), lengths(sets))
  fits <- lapply(1:8, function(k) {
    o <- if (k == 1L) seq_len(n) else sample(n)
    sparsenal(x[o, long], y[o], penalty = "groupmcp", groups = groups, nlambda = 12, lambda.min.ratio = 0.05)
  })
  for (f in fits) {
    expect_regular(f)
    expect_equal(predict(f, x[, long]), predict(fits[[1]], x[, long]), tolerance = 1e-4, ignore_attr = TRUE)
  }
})
