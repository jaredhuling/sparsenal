test_that("GLM standardization, weights, and offsets match the requested lasso objective", {
  skip_if_not_installed("glmnet")
  set.seed(1006)
  n <- 100L
  z <- matrix(rnorm(n * 6L), n, 6L)
  x <- sweep(z, 2L, c(8, .2, 3, .5, 1, 2), "*")
  weights <- seq(.3, 2, length.out = n)
  offset <- .2 * z[, 3L]
  for (family in c("binomial", "poisson")) {
    y <- if (family == "binomial") rbinom(n, 1, plogis(.6*z[,1]-.7*z[,2]+offset))
         else rpois(n, exp(.3*z[,1]-.2*z[,2]+offset))
    for (standardize in c(TRUE, FALSE)) {
      fit <- sparsenal(x, y, family = family, lambda = c(.1, .04),
                       standardize = standardize, weights = weights,
                       offset = offset, tol = 1e-8)
      ref <- glmnet::glmnet(x, y, family = family, lambda = fit$lambda,
                           standardize = standardize, weights = weights,
                           offset = offset, thresh = 1e-13)
      expect_equal(as.numeric(predict(fit, x, newoffset = offset)),
                   as.numeric(predict(ref, x, newoffset = offset)), tolerance = 2e-5)
    }
  }
})

test_that("unstandardized GLM SGL matches lasso when alpha is one", {
  skip_if_not_installed("glmnet")
  set.seed(1106)
  n <- 100L
  z <- matrix(rnorm(n * 6L), n, 6L)
  x <- sweep(z, 2L, c(8, .2, 3, .5, 1, 2), "*")
  y <- rbinom(n, 1, plogis(.6*z[,1]-.7*z[,2]))
  for (sieve in c(FALSE, TRUE)) {
    fit <- sparsenal(x, y, family = "binomial", penalty = "sgl",
                     groups = rep(1:3, each = 2), alpha = 1,
                     lambda = c(.1, .04), standardize = FALSE, tol = 1e-8,
                     control = list(sieve = sieve))
    ref <- glmnet::glmnet(x, y, family = "binomial", lambda = fit$lambda,
                         standardize = FALSE, thresh = 1e-13)
    expect_equal(as.numeric(predict(fit, x)),
                 as.numeric(predict(ref, x)), tolerance = 2e-5)
  }
})

test_that("overlap heads honor unstandardized physical coordinates", {
  set.seed(1206)
  x <- sweep(matrix(rnorm(80*5), 80, 5), 2, c(8,.2,3,.5,1), "*")
  y <- x[, 1]/8 + rnorm(80)
  groups <- list(1:3, 3:5)
  map <- build_overlap_map(groups, 5)
  centered <- sweep(x, 2, colMeans(x))
  g <- drop(crossprod(centered, y-mean(y))) / nrow(x)
  head <- max(vapply(seq_along(groups), function(j)
    sqrt(sum(g[groups[[j]]]^2)) / map$w[j], numeric(1)))
  expect_equal(overlap_lambda_max(x, y, map, alpha=0, standardize=FALSE), head)
  fit <- sparsenal(x, y, penalty="sgl", groups=groups, alpha=0,
                   standardize=FALSE, nlambda=3, tol=1e-8)
  expect_equal(fit$lambda[1], head, tolerance=1e-10)
  expect_lt(max(abs(fit$beta[,1])), 1e-6)
})

test_that("overlapping GLM groups honor unstandardized coordinates and heads", {
  skip_if_not_installed("glmnet")
  set.seed(1406)
  n <- 90L
  z <- matrix(rnorm(n*4), n, 4)
  x <- sweep(z, 2, c(2,.5,1.5,1), "*")
  y <- rbinom(n, 1, plogis(.6*z[,1]-.7*z[,2]))
  fit <- sparsenal(x,y,penalty="sgl",family="binomial",groups=list(1:3,3:4),
                   alpha=1,standardize=FALSE,nlambda=3,lambda.min.ratio=.1,tol=1e-8)
  head <- max(abs(drop(crossprod(x, y-mean(y)))))/n
  expect_equal(fit$lambda[1],head,tolerance=1e-10)
  ref <- glmnet::glmnet(x,y,family="binomial",lambda=fit$lambda,
                       standardize=FALSE,thresh=1e-13)
  expect_equal(as.numeric(predict(fit,x)),as.numeric(predict(ref,x)),tolerance=2e-5)
})

test_that("Gaussian identity unit weights and zero offsets reproduce the unweighted fit", {
  set.seed(1306)
  x <- matrix(rnorm(40*6), 40, 6)
  y <- drop(x[, 1:2] %*% c(1, -1)) + rnorm(40)
  for (penalty in c("lasso", "sgl", "genlasso", "genmcp", "groupfused",
                    "mcp", "ssl", "twin.b")) {
    args <- list(x=x, y=y, penalty=penalty)
    if (penalty=="sgl") args$groups <- rep(1:3, each=2)
    if (penalty %in% c("genlasso","genmcp","groupfused")) args$D <- fusion_matrix_1d(6)
    if (penalty=="groupfused") args$d.groups <- seq_len(5)
    f0 <- do.call(sparsenal, c(args, list(nlambda=5)))
    path <- if (penalty=="ssl") list(lambda0=f0$lambda) else list(lambda=f0$lambda)
    for (obs in list(list(weights=rep(1,40)), list(offset=rep(0,40)))) {
      f1 <- do.call(sparsenal, c(args, path, obs))
      expect_equal(unname(as.matrix(f1$beta)), unname(as.matrix(f0$beta)), tolerance=1e-10)
      expect_equal(f1$objective, f0$objective, tolerance=1e-10)
    }
  }
  expect_true(is.finite(cv.sparsenal(x,y,weights=rep(1,40),nfolds=3,nlambda=5,parallel=FALSE)$lambda.min))
})
