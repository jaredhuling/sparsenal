test_that("sparse MCP GLM coordinate descent reaches the dense certificate", {
  set.seed(825201)
  X <- as(Matrix::rsparsematrix(360, 20, .12), "dgCMatrix")
  X[, 1] <- 0
  X[, 2] <- 3
  w <- runif(nrow(X), .3, 2)
  w[1:5] <- 0
  off <- rnorm(nrow(X), sd = .15)
  eta <- .3 + as.numeric(X[, 3:5] %*% c(.5, -.3, .4))
  ys <- list(
    gaussian = eta + rnorm(nrow(X)),
    binomial = rbinom(nrow(X), 1, plogis(eta + off)),
    poisson = rpois(nrow(X), exp((eta + off) / 2))
  )

  for (fam in c("binomial", "poisson")) {
    args <- list(y = ys[[fam]], family = fam, penalty = "mcp",
      standardize = TRUE, tol = 1e-7, fdev = 0, devmax = 2, dfmax = -1,
      weights = w, offset = off, lambda = c(.15, .08, .04), gamma = 3)
    sparse <- do.call(sparsenal, exported_args(c(list(x = X), args)))
    dense <- do.call(sparsenal, exported_args(c(list(x = as.matrix(X)), args)))

    expect_identical(sparse$certified, dense$certified, info = fam)
    expect_true(all(sparse$certified), info = fam)
    expect_equal(sparse$objective, dense$objective, tolerance = 1e-7,
      info = fam)
    expect_equal(sparse$beta, dense$beta, tolerance = 1e-5, info = fam)
    expect_equal(sparse$a0, dense$a0, tolerance = 1e-5, info = fam)
    expect_equal(sparse$diagnostics$line_search_exhausted,
      dense$diagnostics$line_search_exhausted, info = fam)
    expect_equal(sparse$diagnostics$line_search_exhausted, rep(0, 3),
      info = fam)
  }
})
