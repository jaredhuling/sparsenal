test_that("implicit sparse preprocessing agrees with centered weighted columns", {
  set.seed(810101)
  X <- as(Matrix::rsparsematrix(211, 13, density = .06), "dgCMatrix")
  X[, 1] <- 0
  X[, 2] <- 7
  X[, 3] <- 1e4 + rnorm(nrow(X), sd = .02)
  w <- runif(nrow(X)); w[1:9] <- 0
  y <- rnorm(nrow(X))
  for (std in c(FALSE, TRUE)) for (wt in list(NULL, w)) {
    a <- sparsenal:::.sparse_standardize_inputs(X, y, std, wt)
    b <- sparsenal:::standardize_inputs(as.matrix(X), y, std, wt)
    expect_equal(a$center, b$center, tolerance = 1e-11)
    expect_equal(a$scale, b$scale, tolerance = 1e-11)
    expect_equal(a$yc, b$yc, tolerance = 1e-12)
    expect_null(a$Xs)
  }
})

test_that("sparse Gaussian lasso retains solver choices, paths, and certificates", {
  set.seed(810102)
  X <- as(Matrix::rsparsematrix(160, 37, density = .09), "dgCMatrix")
  X[, 1] <- 0; X[, 2] <- 4
  y <- as.numeric(X[, 3:6] %*% c(.7, -.3, .5, -.8)) + rnorm(nrow(X))
  for (std in c(FALSE, TRUE)) for (sv in list("auto", FALSE, TRUE)) {
    a <- sparsenal(X, y, nlambda = 12, lambda.min.ratio = .08,
      standardize = std, control = list(sieve = sv, fdev = 0, devmax = 2), tol = 1e-8)
    b <- sparsenal(as.matrix(X), y, lambda = a$lambda,
      standardize = std, control = list(sieve = sv, fdev = 0, devmax = 2), tol = 1e-8)
    expect_true(all(a$certified))
    expect_equal(a$beta, b$beta, tolerance = 1e-5)
    expect_equal(a$a0, b$a0, tolerance = 1e-6)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_match(a$fit_spec$entry_point, "^sparse_ssnal")
  }
  cg <- sparsenal(X, y, lambda = a$lambda, control = list(solver = "cg", sieve = FALSE, fdev = 0, devmax = 2),
    tol = 1e-8)
  ref <- sparsenal(as.matrix(X), y, lambda = a$lambda, control = list(solver = "cg", sieve = FALSE, fdev = 0, devmax = 2),
    tol = 1e-8)
  expect_true(all(cg$certified))
  expect_equal(cg$objective, ref$objective, tolerance = 1e-7)
  expect_identical(cg$fit_spec$solver_controls$solver_code, 2L)
})

test_that("sparse weighted canonical GLMs agree across inner and sieve routes", {
  set.seed(810103)
  X <- as(Matrix::rsparsematrix(240, 23, density = .12), "dgCMatrix")
  X[, 1] <- 0; X[, 2] <- 3
  w <- runif(nrow(X), .2, 2); w[1:8] <- 0
  off <- rnorm(nrow(X), sd = .2)
  eta <- off + .4 + as.numeric(X[, 3:5] %*% c(.4, -.3, .2))
  ys <- list(binomial = rbinom(nrow(X), 1, plogis(eta)),
             poisson = rpois(nrow(X), exp(eta)))
  for (fam in names(ys)) for (method in c("cd", "irls")) for (sv in c(FALSE, TRUE)) {
    a <- sparsenal(X, ys[[fam]], family = fam, nlambda = 8,
      lambda.min.ratio = .15, weights = w, offset = off, control = list(glm_method = method, sieve = sv, fdev = 0, devmax = 2), tol = 1e-7)
    b <- sparsenal(as.matrix(X), ys[[fam]], family = fam, lambda = a$lambda,
      weights = w, offset = off, control = list(glm_method = method, sieve = sv, fdev = 0, devmax = 2),
      tol = 1e-7)
    expect_true(all(a$certified))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(predict(a, X, offset = off), predict(b, X, offset = off), tolerance = 1e-5)
    expect_match(a$fit_spec$entry_point, "^sparse_glm")
    expect_identical(a$fit_spec$solver_controls$glm_method,
                     if (method == "cd") 2L else 0L)
    if (method == "cd") expect_false(a$fit_spec$solver_control_usage[["max_outer"]])
  }
})

test_that("conditional sparse lasso heads include zero-factor variables", {
  set.seed(810104)
  X <- as(Matrix::rsparsematrix(280, 29, density = .1), "dgCMatrix")
  eta <- .5 + as.numeric(X[, 1:3] %*% c(.8, -.4, .3))
  pf <- rep(1, ncol(X)); pf[1] <- 0
  ys <- list(gaussian = eta + rnorm(nrow(X)),
    binomial = rbinom(nrow(X), 1, plogis(eta)), poisson = rpois(nrow(X), exp(eta)))
  for (fam in names(ys)) for (std in c(FALSE, TRUE)) {
    a <- sparsenal(X, ys[[fam]], family = fam, penalty.factor = pf, standardize = std,
      nlambda = 10, lambda.min.ratio = .12, control = list(fdev = 0, devmax = 2), tol = 1e-7)
    b <- sparsenal(as.matrix(X), ys[[fam]], family = fam, penalty.factor = pf,
      standardize = std, nlambda = 10, lambda.min.ratio = .12,
      control = list(fdev = 0, devmax = 2), tol = 1e-7)
    expect_true(all(a$certified))
    expect_equal(a$lambda, b$lambda, tolerance = 1e-8)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_gt(abs(a$beta[1, 1]), .01)
  }
})

test_that("sparse lasso CV keeps fold-specific preprocessing and dense results", {
  set.seed(810105)
  X <- as(Matrix::rsparsematrix(210, 26, density = .1), "dgCMatrix")
  fold <- sample(rep(1:3, length.out = nrow(X)))
  eta <- .3 + as.numeric(X[, 1:3] %*% c(.4, -.5, .3))
  ys <- list(gaussian = eta + rnorm(nrow(X)),
    binomial = rbinom(nrow(X), 1, plogis(eta)), poisson = rpois(nrow(X), exp(eta)))
  for (fam in names(ys)) {
    a <- cv.sparsenal(X, ys[[fam]], family = fam, foldid = fold, nlambda = 12,
      lambda.min.ratio = .15, control = list(fdev = 0, devmax = 2), tol = 1e-7)
    b <- cv.sparsenal(as.matrix(X), ys[[fam]], family = fam, foldid = fold,
      lambda = a$lambda, control = list(fdev = 0, devmax = 2), tol = 1e-7)
    expect_equal(a$cvm, b$cvm, tolerance = 1e-5)
    expect_identical(a$eligible, b$eligible)
    expect_equal(a$lambda.min, b$lambda.min)
    expect_equal(a$lambda.1se, b$lambda.1se)
    expect_match(a$sparsenal.fit$fit_spec$entry_point, "^sparse_")
    expect_true(is.matrix(predict(a, X)))
  }
})

test_that("infinite lasso factors agree with physically excluded GLM variables", {
  set.seed(810107)
  X <- as(Matrix::rsparsematrix(240, 13, density = .15), "dgCMatrix")
  eta <- .4 + as.numeric(X[, 1]) * .5
  pf <- rep(1, ncol(X)); pf[2] <- Inf
  ys <- list(binomial = rbinom(nrow(X), 1, plogis(eta)),
             poisson = rpois(nrow(X), exp(eta / 2)))
  for (fam in names(ys)) for (sparse in c(FALSE, TRUE)) {
    xx <- if (sparse) X else as.matrix(X)
    a <- sparsenal(xx, ys[[fam]], family = fam, lambda = c(.1, .04), penalty.factor = pf,
      tol = 1e-8, control = list(fdev = 0, devmax = 2))
    b <- sparsenal(xx[, -2, drop = FALSE], ys[[fam]], family = fam, lambda = c(.1, .04),
      tol = 1e-8, control = list(fdev = 0, devmax = 2))
    expect_true(all(a$certified))
    expect_true(all(is.finite(a$objective)))
    expect_equal(a$beta[2, ], c(0, 0))
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(predict(a, xx), predict(b, xx[, -2, drop = FALSE]), tolerance = 1e-6)
  }
})

test_that("sparse capability labels include bounded-link domain solvers", {
  cap <- sparsenal_capabilities(penalty = "lasso", engine = "cpp", design = "sparse")
  # GLM family/link rows (the default output also lists Cox and mgaussian rows)
  cap <- cap[!cap$family %in% c("cox", "mgaussian"), ]
  expect_true(all(grepl("implicit centering", cap$storage[!cap$bounded])))
  expect_true(all(grepl("implicit centering", cap$cv_storage[!cap$bounded])))
  expect_true(all(grepl("implicit centering",cap$storage[cap$bounded])))
  set.seed(810106)
  X <- as(Matrix::rsparsematrix(70, 8, density = .1), "dgCMatrix")
  y <- rpois(nrow(X), 2)
  a <- sparsenal(X, y, family = poisson("identity"), lambda = c(.5, .2), tol = 1e-6)
  b <- sparsenal(as.matrix(X), y, family = poisson("identity"), lambda = c(.5, .2), tol = 1e-6)
  expect_equal(a$beta, b$beta,tolerance=1e-8)
  expect_true(all(a$certified,b$certified))
  expect_identical(a$fit_spec$entry_point, "sparse_glm_sieve_path_cpp")
})

test_that("sparse noncanonical GLM links retain the original objective", {
  set.seed(810108)
  X <- as(Matrix::rsparsematrix(120, 7, density = .25) * .06, "dgCMatrix")
  families <- list(gaussian("log"), gaussian("inverse"), binomial("probit"),
    binomial("cloglog"), Gamma("log"), Gamma("inverse"), Gamma("identity"))
  for (fam in families) {
    y <- if (fam$family == "binomial") rbinom(nrow(X), 1, .45) else
      rgamma(nrow(X), shape = 3, rate = 1.5)
    for (sv in c(FALSE, TRUE)) {
      a <- sparsenal(X, y, family = fam, lambda = c(.02, .01, .005),
        control = list(sieve = sv, fdev = 0, devmax = 2), tol = 1e-7)
      b <- sparsenal(as.matrix(X), y, family = fam, lambda = a$lambda,
        control = list(sieve = sv, fdev = 0, devmax = 2), tol = 1e-7)
      expect_true(all(a$certified))
      expect_true(all(b$certified))
      expect_equal(a$objective, b$objective, tolerance = 1e-6)
      expect_equal(predict(a, X), predict(b, X), tolerance = 1e-4)
    }
  }
})
