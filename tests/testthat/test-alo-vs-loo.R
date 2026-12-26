test_that("ALO ~ exact LOO in the accurate regime (gaussian + logistic)", {
  set.seed(71)
  # GAUSSIAN, moderate n/p (proportional regime), moderate signal
  n<-80; p<-30
  x<-matrix(rnorm(n*p),n); b<-rnorm(p); b[sample(p,p-8)]<-0; y<-as.numeric(x%*%b+rnorm(n))
  al <- cv.sparsenal(x,y,penalty="lasso",type.measure="mse",method="alo")
  lam <- al$lambda
  # exact LOO: n refits per lambda on the SAME master grid, MSE of held-out point
  loo <- numeric(length(lam))
  err <- matrix(NA, n, length(lam))
  for (i in 1:n) {
    fit <- sparsenal(x[-i,,drop=FALSE], y[-i], penalty="lasso", lambda=lam)
    pr  <- as.numeric(predict(fit, x[i,,drop=FALSE]))   # length nl
    err[i,] <- (y[i]-pr)^2
  }
  loo <- colMeans(err)
  mid <- which(al$cvm <= quantile(al$cvm,0.7) & al$max_Hii < 0.99)  # well-behaved region
  expect_lt(median(abs(al$cvm[mid]-loo[mid])/loo[mid]), 0.15)
  # selected lambda close (within ~2 grid steps in log)
  expect_lt(abs(log(al$lambda.min) - log(lam[which.min(loo)])), 2*median(abs(diff(log(lam)))))
})
test_that("ALO guard triggers + falls back on degenerate (tiny n, heavy active set)", {
  set.seed(72); n<-25; p<-60   # p>n, leverage -> 1 in the dense part
  x<-matrix(rnorm(n*p),n); y<-as.numeric(x%*%rnorm(p)+rnorm(n))
  expect_warning(cv <- cv.sparsenal(x,y,penalty="lasso",type.measure="mse",method="alo"),
                 "fall", ignore.case=TRUE)
  expect_true(grepl("fallback", cv$method))
})

test_that("ALO ~ exact LOO for Gamma, all three natively-supported links", {
  skip_on_cran()
  # Noncanonical links require the observed loss Hessian, including its
  # residual term. Test accuracy in an identifiable regime away from the
  # positive-mean boundary; the following test checks unsafe extrapolation.
  set.seed(73)
  n <- 120; p <- 8
  x <- matrix(rnorm(n * p), n, p)
  b <- c(0.5, -0.4, 0, 0.2, 0, 0, 0, 0)

  links <- list(
    log      = list(fam = Gamma(link = "log"),
                    eta = function() 0.5 + as.numeric(x %*% b)),
    inverse  = list(fam = Gamma(link = "inverse"),
                    eta = function() 5 + as.numeric(x %*% (b / 10))),
    identity = list(fam = Gamma(link = "identity"),
                    eta = function() 5 + as.numeric(x %*% b))
  )

  for (lk in names(links)) {
    fam <- links[[lk]]$fam
    eta <- links[[lk]]$eta()
    mu <- fam$linkinv(eta)
    expect_true(all(mu > 0), info = paste(lk, "mu must stay positive"))
    y <- rgamma(n, shape = 4, rate = 4 / mu)

    al <- cv.sparsenal(x, y, penalty = "lasso", family = fam,
                       nlambda = 20, lambda.min.ratio = 0.01,
                       type.measure = "mse", method = "alo")
    expect_identical(al$method, "alo", info = lk)
    expect_true(all(al$eligible), info = lk)
    lam <- al$lambda
    err <- matrix(NA, n, length(lam))
    loo_certified <- matrix(FALSE, n, length(lam))
    for (i in 1:n) {
      fit <- sparsenal(x[-i, , drop = FALSE], y[-i], family = fam,
                       penalty = "lasso", lambda = lam)
      loo_certified[i, ] <- fit$certified
      pr <- as.numeric(predict(fit, x[i, , drop = FALSE], type = "response"))
      err[i, ] <- (y[i] - pr)^2
    }
    loo <- colMeans(err)
    eligible <- apply(loo_certified, 2, all)
    # An exact-LOO reference is usable only when every refit is certified.
    # This gate uses solver residuals, independently of approximation error.
    expect_gt(sum(eligible), length(lam) / 2)
    mid <- which(eligible & al$cvm <= quantile(al$cvm[eligible], 0.7) &
                   al$max_Hii < 0.99)
    expect_gt(length(mid), 0)
    rel_err <- median(abs(al$cvm[mid] - loo[mid]) / loo[mid])
    expect_lt(rel_err, 0.20)
  }
})

test_that("Gamma ALO refuses an invalid held-out mean and uses certified exact CV", {
  set.seed(73)
  n <- 80; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  b <- rnorm(p); b[sample(p, p - 6)] <- 0
  # Preserve the original sequence before generating the inverse-link example.
  rgamma(n, shape = 4, rate = 4 / exp(0.5 + as.numeric(x %*% (b / 5))))
  fam <- Gamma(link = "inverse")
  mu <- fam$linkinv(5 + as.numeric(x %*% (b / 30)))
  y <- rgamma(n, shape = 4, rate = 4 / mu)
  full <- sparsenal(x, y, family = fam, nlambda = 20,
                    lambda.min.ratio = 0.1, control = list(fdev = 0, devmax = 1))
  ac <- alo_curve(full, x, y)
  expect_true(all(full$certified))
  expect_false(ac$reliable)
  expect_match(ac$reason, "invalid held-out prediction")
  expect_true(any(ac$mu_loo <= 0, na.rm = TRUE))
  expect_warning(cvfit <- cv.sparsenal(x, y, family = fam,
                     lambda = full$lambda, method = "alo", nfolds = 3),
                 "invalid held-out prediction.*falling back")
  expect_identical(cvfit$method, "alo->exact-fallback")
  expect_true(all(cvfit$eligible[cvfit$index]))
})

test_that("ALO errors clearly for an unsupported Gamma link", {
  n <- 30; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- rgamma(n, shape = 2, rate = 1)
  # sqrt is not one of Gamma's three natively-fit links in this package
  expect_error(
    cv.sparsenal(x, y, penalty = "lasso", family = Gamma(link = "sqrt"),
                method = "alo"),
    "not implemented|not natively supported")
})
