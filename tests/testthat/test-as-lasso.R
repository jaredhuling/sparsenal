test_that("AS lasso path == full-solve lasso path (exact), several shapes", {
  set.seed(3)
  for (cfg in list(c(n=200,p=600), c(n=400,p=150), c(n=150,p=1200))) {
    n <- cfg["n"]; p <- cfg["p"]
    x <- matrix(rnorm(n*p), n); b <- rnorm(p); b[sample(p, max(0,p-15))] <- 0
    y <- as.numeric(x %*% b + 0.1*rnorm(n))
    full <- sparsenal(x, y, penalty="lasso", nlambda=50, control = list(sieve=FALSE))
    as_  <- sparsenal(x, y, penalty="lasso", nlambda=50, control = list(sieve=TRUE))
    expect_equal(dim(as_$beta), dim(full$beta))
    expect_lt(max(abs(as_$beta - full$beta)), 1e-5)
  }
})
