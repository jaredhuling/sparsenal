skip_if_not_installed("glmnet")
mkg <- function(seed=1, n=200, p=20) {
  set.seed(seed); x <- matrix(rnorm(n*p), n, p)
  list(x=x, y=as.numeric(x %*% c(2,-1.5,1,-1, rep(0,p-4)) + rnorm(n)))
}

test_that("adaptive lasso matches glmnet (gaussian)", {
  for (cfg in list(c(300,20), c(80,60))) {
    d <- mkg(1, cfg[1], cfg[2]); p <- cfg[2]
    b0 <- as.numeric(coef(glmnet::glmnet(d$x, d$y), s = 0.05)[-1])
    pf <- 1/(abs(b0) + 1e-2)
    gl <- glmnet::glmnet(d$x, d$y, penalty.factor = pf, thresh = 1e-12)
    sp <- sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = pf, lambda = gl$lambda)
    expect_lt(max(abs(as.matrix(sp$beta) - as.matrix(gl$beta))), 1e-3)
  }
})

test_that("force-in (pf=0) keeps a coefficient always nonzero, matches glmnet", {
  d <- mkg(2); p <- 20; pf <- rep(1, p); pf[1:2] <- 0
  gl <- glmnet::glmnet(d$x, d$y, penalty.factor = pf, thresh = 1e-12)
  sp <- sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = pf, lambda = gl$lambda)
  expect_true(all(sp$beta[1, ] != 0) && all(sp$beta[2, ] != 0))
  expect_lt(max(abs(as.matrix(sp$beta) - as.matrix(gl$beta))), 1e-3)
})

test_that("force-out (pf=Inf) pins a coefficient at zero, matches glmnet", {
  d <- mkg(3); p <- 20; pf <- rep(1, p); pf[3] <- Inf
  gl <- glmnet::glmnet(d$x, d$y, penalty.factor = pf, thresh = 1e-12)
  sp <- sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = pf, lambda = gl$lambda)
  expect_true(all(sp$beta[3, ] == 0))
  expect_lt(max(abs(as.matrix(sp$beta) - as.matrix(gl$beta))), 1e-3)
})

test_that("penalty.factor=rep(1,p) equals NULL fit; NULL stores nothing", {
  d <- mkg(4); p <- 20
  a <- sparsenal(d$x, d$y, penalty = "lasso")
  b <- sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = rep(1, p))
  # Two solvers, each certified at 1e-6.
  expect_lt(max(abs(a$objective - b$objective) / b$objective), 1e-9)
  expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5)
  expect_null(a$penalty.factor)
  expect_false(is.null(b$penalty.factor))
})

test_that("validation + non-lasso errors", {
  d <- mkg(5); p <- 20
  expect_error(sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = rep(1, p-1)), "length")
  expect_error(sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = c(-1, rep(1, p-1))), "negative|non-negative")
  expect_error(sparsenal(d$x, d$y, penalty = "genlasso", D = fusion_matrix_1d(p),
                         penalty.factor = rep(1, p)), "d.weights")
})

test_that("adaptive lasso matches glmnet (binomial + poisson)", {
  set.seed(7); n <- 300; p <- 15; x <- matrix(rnorm(n*p), n, p)
  eta <- x %*% c(1.2, -1, 0.8, rep(0, p-3))
  yb <- rbinom(n, 1, plogis(eta)); yp <- rpois(n, exp(pmin(eta, 5)))
  for (fam in c("binomial","poisson")) {
    y <- if (fam == "binomial") yb else yp
    b0 <- as.numeric(coef(glmnet::glmnet(x, y, family = fam), s = 0.05)[-1])
    pf <- 1/(abs(b0) + 1e-2)
    gl <- glmnet::glmnet(x, y, family = fam, penalty.factor = pf, thresh = 1e-12)
    sp <- sparsenal(x, y, family = fam, penalty = "lasso", penalty.factor = pf, lambda = gl$lambda)
    expect_lt(max(abs(as.matrix(sp$beta) - as.matrix(gl$beta))), 5e-3)
  }
})

test_that("cv.sparsenal threads penalty.factor", {
  d <- mkg(9); p <- 20; pf <- rep(1, p); pf[1] <- 0
  cv <- cv.sparsenal(d$x, d$y, penalty = "lasso", penalty.factor = pf, nfolds = 5)
  expect_false(is.null(cv$sparsenal.fit$penalty.factor))
  expect_true(all(cv$sparsenal.fit$beta[1, ] != 0))  # pf=0 => always in
})
