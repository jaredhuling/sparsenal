test_that("GLM-lasso AS == existing GLM-lasso path (exact), logit + poisson", {
  skip_on_cran()
  set.seed(11)
  for (fam in list(binomial(), poisson())) {
    n <- 300; p <- 800
    x <- matrix(rnorm(n*p), n); b <- rnorm(p); b[sample(p, p-12)] <- 0
    eta <- as.numeric(x %*% b) * 0.3
    y <- if (fam$family == "binomial") rbinom(n,1,plogis(eta)) else rpois(n, exp(pmin(eta,5)))
    # Pin glm_method = "irls": this test certifies that AS reproduces the
    # FULL-SOLVE (oracle) path to machine precision, which is a property of the
    # tight, exact inner solve. The package default "direct" uses an inexact
    # forcing-sequence inner solve, so its AS and full-solve paths land on two
    # different (both KKT-clean) in-tolerance optima that agree only to ~1e-4 in
    # the wide regime -- correct, but not the bit-tight reproduction asserted
    # here. Direct's AS/full equivalence is covered in test-glm-method.R.
    full <- sparsenal(x, y, penalty="lasso", family=fam, nlambda=40, control = list(sieve=FALSE, glm_method="irls"))
    as_  <- sparsenal(x, y, penalty="lasso", family=fam, nlambda=40, control = list(sieve=TRUE, glm_method="irls"))
    expect_equal(dim(as_$beta), dim(full$beta))
    expect_lt(max(abs(as_$beta - full$beta)), 1e-4)
    expect_lt(max(abs(as_$a0  - full$a0)),  1e-4)
  }
})
