# tests/testthat/test-predict-link.R
test_that("predict(type='response') applies the true inverse link for every native pair", {
  set.seed(1); n <- 120; p <- 8
  X <- matrix(rnorm(n * p), n, p); b <- c(0.6, -0.5, 0.4, rep(0, p - 3))
  eta <- as.numeric(X %*% b)
  cases <- list(
    list(fam = binomial("logit"),   y = rbinom(n, 1, plogis(eta))),
    list(fam = binomial("probit"),  y = rbinom(n, 1, pnorm(eta))),
    list(fam = binomial("cloglog"), y = rbinom(n, 1, 1 - exp(-exp(eta)))),
    list(fam = poisson("log"),      y = rpois(n, exp(eta - 1))),
    list(fam = poisson("sqrt"),     y = rpois(n, pmax(eta + 5, 0.1)^2)),
    list(fam = Gamma("log"),        y = rgamma(n, 2, scale = exp(eta + 0.5) / 2)),
    list(fam = Gamma("inverse"),    y = rgamma(n, 2, scale = 1 / pmax(eta + 3, 0.5) / 2)),
    list(fam = gaussian("log"),     y = exp(eta + 0.2) + rnorm(n, sd = 0.1))
  )
  for (cs in cases) {
    fit <- sparsenal(X, cs$y, family = cs$fam, nlambda = 10)
    lp  <- predict(fit, X, s = fit$lambda[5], type = "link")
    got <- predict(fit, X, s = fit$lambda[5], type = "response")
    expect_equal(as.numeric(got), as.numeric(cs$fam$linkinv(lp)),
                 tolerance = 1e-10,
                 label = paste(cs$fam$family, cs$fam$link))
  }
})
test_that("gaussian identity predict(type='response') is unchanged (equals the linear predictor)", {
  set.seed(2); X <- matrix(rnorm(60 * 5), 60, 5); y <- as.numeric(X %*% c(1, -1, 0, 0, 0) + rnorm(60))
  fit <- sparsenal(X, y)                             # gaussian identity native path
  expect_equal(as.numeric(predict(fit, X, s = fit$lambda[5], type = "response")),
               as.numeric(predict(fit, X, s = fit$lambda[5], type = "link")))
})
