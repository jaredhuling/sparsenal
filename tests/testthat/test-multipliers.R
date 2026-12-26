# multipliers = "estimated": one variance per term by restricted maximum
# likelihood, and multipliers from the variances.

multiplier_data <- function(seed, n = 250) {
  set.seed(seed)
  age <- factor(sample(1:10, n, TRUE), ordered = TRUE)
  z <- matrix(rnorm(n * 2), n)
  g <- matrix(rnorm(n * 12), n)
  x <- matrix(rnorm(n * 40), n)
  eta <- 0.9 * (as.integer(age) > 5) + drop(z %*% c(1, -0.5)) + 0.4 * x[, 1]
  d <- data.frame(age, y = eta + rnorm(n), b = rbinom(n, 1, plogis(eta - 0.5)), k = rpois(n, exp(eta / 2)),
                  time = rexp(n, exp(eta)), status = rbinom(n, 1, 0.8))
  d$z <- z; d$g <- g; d$x <- x
  d
}
multiplier_formula <- function(lhs)
  eval(bquote(.(lhs) ~ fuse(age) + group(g[, 1:6]) + group(g[, 7:12]) + lasso(x) + lasso(z, multiplier = 0)))
estimated <- function(fit) attr(fit$terms, "estimated")

test_that("the variances maximize the restricted likelihood of the ridge model", {
  set.seed(90311)
  n <- 120
  u <- matrix(rnorm(n * 2), n); a <- matrix(rnorm(n * 8), n); b <- matrix(rnorm(n * 15), n)
  w <- runif(n, 0.5, 2)
  y <- drop(1 + u %*% c(2, -1) + a %*% rnorm(8, 0, 0.5) + b %*% rnorm(15, 0, 0.15)) + rnorm(n) / sqrt(w)
  f <- sparsenal(cbind(u, a, b), y, terms = list(lasso(1:2, multiplier = 0), lasso(3:10), lasso(11:25)),
                 weights = w, multipliers = "estimated", nlambda = 5)
  v <- estimated(f)$variance
  expect_true(is.na(v[1]))
  # direct computation with n by n matrices
  p <- w / sum(w)
  scaled <- function(m) apply(m, 2, function(s) { s <- s - sum(p * s); s / sqrt(sum(p * s^2)) })
  root <- sqrt(w / mean(w)); U <- root * cbind(1, u)
  P <- diag(n) - U %*% solve(crossprod(U), t(U)); basis <- eigen(P, symmetric = TRUE)$vectors[, 1:(n - 3)]
  e <- crossprod(basis, root * y); A <- crossprod(basis, root * scaled(a)); B <- crossprod(basis, root * scaled(b))
  loss <- function(v) {
    V <- diag(n - 3) + v[1] * tcrossprod(A) + v[2] * tcrossprod(B)
    (n - 3) * log(drop(crossprod(e, solve(V, e)))) + as.numeric(determinant(V)$modulus)
  }
  best <- optim(log(v[2:3]), function(t) loss(exp(t)), control = list(reltol = 1e-14))
  expect_lt(loss(v[2:3]) - best$value, 1e-6)
  expect_equal(v[2:3], exp(best$par), tolerance = 1e-2)
})

test_that("the multipliers follow the documented formula and those of the user", {
  d <- multiplier_data(90322)
  f <- sparsenal(multiplier_formula(quote(y)), data = d, multipliers = "estimated", nlambda = 10)
  e <- estimated(f)
  m <- vapply(f$terms, `[[`, 0, "multiplier")
  expect_equal(m, e$multiplier)
  expect_equal(m[5], 0)
  expect_equal(prod(m[1:4]), 1, tolerance = 1e-10)
  expect_equal(which.min(m[1:4]), 1L)             # the factor with the effect
  # for lasso() terms, m is proportional to 1 / sqrt(1 + n v)
  x <- cbind(d$x, d$z)
  h <- sparsenal(x, d$y, terms = list(lasso(1:40), lasso(41:42, multiplier = 3)), multipliers = "estimated", nlambda = 5)
  s <- 1 / sqrt(1 + nrow(x) * estimated(h)$variance)
  expect_equal(estimated(h)$multiplier, c(1, 3) * s / exp(mean(log(s))), tolerance = 1e-8)
})

test_that("the fit is that of the same multipliers given in the terms", {
  d <- multiplier_data(90333)
  for (penalty in c("lasso", "mcp")) {
    f <- sparsenal(multiplier_formula(quote(y)), data = d, penalty = penalty, multipliers = "estimated", nlambda = 12)
    m <- estimated(f)$multiplier
    by_hand <- eval(bquote(y ~ fuse(age, multiplier = .(m[1])) + group(g[, 1:6], multiplier = .(m[2])) +
                             group(g[, 7:12], multiplier = .(m[3])) + lasso(x, multiplier = .(m[4])) + lasso(z, multiplier = 0)))
    h <- sparsenal(by_hand, data = d, penalty = penalty, lambda = f$lambda)
    expect_true(all(f$certified))
    expect_equal(as.matrix(f$beta), as.matrix(h$beta), tolerance = 1e-6)
  }
})

test_that("the default leaves the multipliers of the terms unchanged", {
  d <- multiplier_data(90344)
  a <- sparsenal(multiplier_formula(quote(y)), data = d, nlambda = 8)
  b <- sparsenal(multiplier_formula(quote(y)), data = d, multipliers = "fixed", nlambda = 8)
  expect_identical(a$beta, b$beta)
  expect_null(estimated(a))
  expect_equal(vapply(a$terms, `[[`, 0, "multiplier"), c(1, 1, 1, 1, 0))
})

test_that("columns in no term have an estimated multiplier when they are penalized", {
  d <- multiplier_data(90355)
  x <- cbind(d$x, d$g)
  f <- suppressMessages(sparsenal(x, d$y, terms = group(41:52), multipliers = "estimated", nlambda = 5))
  expect_length(f$terms, 2L)
  expect_equal(vapply(f$terms, `[[`, 0, "multiplier"), estimated(f)$multiplier)
})

test_that("the other models and cross-validation, prediction, summary and inference work", {
  d <- multiplier_data(90366)
  for (family in c("gaussian", "binomial", "poisson", "cox")) {
    skip_if_not_installed("survival")
    lhs <- list(gaussian = quote(y), binomial = quote(b), poisson = quote(k), cox = quote(survival::Surv(time, status)))[[family]]
    cv <- cv.sparsenal(multiplier_formula(lhs), data = d, family = family, multipliers = "estimated", nfolds = 3, nlambda = 12)
    m <- vapply(cv$sparsenal.fit$terms, `[[`, 0, "multiplier")
    expect_true(all(m[1:4] > 0) && m[5] == 0)
    expect_lt(m[1], max(m))
    expect_length(predict(cv, d[1:7, ], s = "lambda.min"), 7L)
    expect_output(print(summary(cv)), "estimated from the data")
  }
  cv <- cv.sparsenal(multiplier_formula(quote(y)), data = d, multipliers = "estimated", nfolds = 3, nlambda = 12)
  r <- infer(cv, data = d, seed = 31)
  again <- estimated(r$selection$sparsenal.fit)
  expect_false(isTRUE(all.equal(again$multiplier, estimated(cv$sparsenal.fit)$multiplier)))
  expect_equal(again$given, c(1, 1, 1, 1, 0))
})

test_that("the null model for survival times is that of coxph()", {
  skip_if_not_installed("survival")
  d <- multiplier_data(90377)
  o <- 0.3 * d$x[, 2]; half <- rep(1:2, length.out = nrow(d))
  null <- sparsenal:::.null_model(cbind(1, d$z), cbind(time = d$time, status = d$status), "cox", NULL, o, half)
  h <- survival::coxph(survival::Surv(time, status) ~ z + offset(o) + survival::strata(half), data = d, ties = "breslow",
                       control = survival::coxph.control(eps = 1e-10, toler.chol = 1e-13, iter.max = 50))
  expect_equal(null$e * sqrt(null$w), unname(residuals(h, type = "martingale")), tolerance = 1e-6)
})

test_that("requests that are not available give an error", {
  d <- multiplier_data(90388)
  x <- d$x; y <- d$y
  expect_error(sparsenal(x, y, multipliers = "estimated"), "requires terms")
  expect_error(sparsenal(x, y, terms = lasso(1:40), multipliers = 2), "fixed")
  expect_message(sparsenal(x, y, terms = lasso(1:40), multipliers = "estimated", nlambda = 3), "single penalized term")
  expect_error(sparsenal(x, y, terms = list(lasso(1:40), group(1:5)), multipliers = "estimated"), "common columns")
  expect_error(sparsenal(x, y, terms = list(lasso(1:20), lasso(21:40)), standardize = FALSE, multipliers = "estimated"), "standardize")
  expect_error(sparsenal(x, exp(y), terms = list(lasso(1:20), lasso(21:40)), family = Gamma("log"), multipliers = "estimated"), "available")
})
