test_that("sparse GLM genlasso preserves raw weighted objectives and dual conditions", {
  set.seed(101201)
  n <- 180; p <- 15
  X <- Matrix::rsparsematrix(n, p, .15)
  X[, 1] <- 0; X[, 2] <- 1
  w <- sample(0:3, n, replace = TRUE); off <- runif(n, -.3, .3)
  eta <- .2 + as.numeric(X[, 3:5] %*% c(.6, -.4, .3)) + off
  Ds <- list(fusion_matrix_1d(p), trendfilter_matrix(p, k = 2),
    graph_diff_matrix(rbind(cbind(1:(p-1), 2:p), c(p, 1)), p))
  for (fam in list(binomial(), poisson())) {
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    for (D in Ds) for (gm in c(0, .3)) {
      args <- list(y = y, family = fam, penalty = "genlasso", D = D,
        gamma = gm, lambda = c(4, 2), weights = w, offset = off,
        sieve = FALSE, tol = 1e-8)
      dense <- do.call(sparsenal, exported_args(c(list(x = as.matrix(X)), args)))
      sparse <- do.call(sparsenal, exported_args(c(list(x = X), args)))
      expect_true(all(dense$certified)); expect_true(all(sparse$certified))
      expect_equal(sparse$objective, dense$objective, tolerance = 1e-7)
      expect_equal(predict(sparse, X, newoffset = off),
        predict(dense, X, newoffset = off), tolerance = 1e-5)
      expect_identical(sparse$fit_spec$entry_point, "sparse_glm_genlasso_path_cpp")
      expect_equal(sparse$diagnostics$dense_fallback, c(0, 0))
      spec <- sparsenal:::glm_family_spec(fam)
      native <- sparsenal:::sparse_glm_genlasso_path_cpp(
        sparsenal:::.as_dgC_matrix(X), as.double(y), as.double(w), off,
        spec$code, spec$theta, spec$var_power, sparsenal:::.as_dgC_matrix(D),
        sparse$lambda, gm, 1, 1e-8, 200L, 200L, 100L, TRUE)
      b <- native$beta[, 2]; a <- native$a0[2]; lam <- sparse$lambda[2]
      mu <- fam$linkinv(a + as.numeric(X %*% b) + off)
      score <- w * (mu - y)
      grad <- as.numeric(crossprod(X, score)); Db <- as.numeric(D %*% b)
      z1 <- native$dual[seq_len(p)]; z2 <- tail(native$dual, nrow(D))
      scale <- 1 + max(abs(b)) + max(abs(grad)) + lam * (1 + gm)
      expect_lt(max(abs(grad + z1 + as.numeric(crossprod(D, z2))),
        abs(sum(score))) / scale, 1e-8)
      expect_lte(max(abs(z1)), gm * lam + 1e-6)
      expect_lte(max(abs(z2)), lam + 1e-6)
      active <- abs(Db) > 1e-5
      if (any(active)) expect_equal(z2[active], lam * sign(Db[active]), tolerance = 1e-5)
      expected <- .5 * sum(fam$dev.resids(y[w > 0], mu[w > 0], w[w > 0])) +
        lam * (gm * sum(abs(b)) + sum(abs(Db)))
      expect_equal(sparse$objective[2], expected, tolerance = 1e-10)
    }
  }
})

test_that("sparse GLM genlasso automatic heads and sieving retain original certificates", {
  set.seed(101202)
  n <- 160; p <- 20
  X <- Matrix::rsparsematrix(n, p, .2); D <- fusion_matrix_1d(p)
  eta <- .2 + as.numeric(X %*% rep(c(.3, -.2), each = p / 2))
  for (fam in list(binomial(), poisson())) {
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    # Tall (p <= 2n): sieve = "auto" takes the oracle path; force AS to cover it.
    auto <- sparsenal(X, y, family = fam, penalty = "genlasso", D = D,
      nlambda = 30, lambda.min.ratio = .3, tol = 1e-7, control = list(sieve = TRUE))
    routed <- sparsenal(X, y, family = fam, penalty = "genlasso", D = D,
      lambda = auto$lambda, tol = 1e-7)
    expect_identical(routed$fit_spec$entry_point, "sparse_glm_genlasso_path_cpp")
    dense <- sparsenal(as.matrix(X), y, family = fam, penalty = "genlasso", D = D,
      lambda = auto$lambda, control = list(sieve = TRUE), tol = 1e-7)
    full <- sparsenal(X, y, family = fam, penalty = "genlasso", D = D,
      lambda = auto$lambda, control = list(sieve = FALSE), tol = 1e-7)
    expect_identical(auto$fit_spec$entry_point, "sparse_glm_genlasso_sieve_path_cpp")
    expect_true(all(auto$certified)); expect_true(all(dense$certified)); expect_true(all(full$certified))
    expect_lt(max(abs(D %*% auto$beta[, 1])), 1e-5)
    expect_equal(auto$objective, dense$objective, tolerance = 1e-7)
    expect_equal(auto$objective, full$objective, tolerance = 1e-6)
    expect_equal(predict(auto, X), predict(full, X), tolerance = 1e-5)
  }
})

test_that("sparse GLM genlasso CV retains fold weights, offsets, and prediction", {
  set.seed(101203)
  n <- 150; p <- 12
  X <- Matrix::rsparsematrix(n, p, .2); D <- fusion_matrix_1d(p)
  w <- sample(1:3, n, replace = TRUE); off <- runif(n, -.4, .4)
  eta <- .1 + as.numeric(X[, 1:3] %*% c(.5, -.3, .2)) + off
  fold <- sample(rep(1:3, length.out = n))
  for (fam in list(binomial(), poisson())) for (sv in c(FALSE, TRUE)) {
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    args <- list(y = y, family = fam, penalty = "genlasso", D = D,
      gamma = 0, lambda = c(4, 2, 1), weights = w, offset = off,
      foldid = fold, sieve = sv, tol = 1e-7)
    a <- do.call(cv.sparsenal, exported_args(c(list(x = X), args)))
    b <- do.call(cv.sparsenal, exported_args(c(list(x = as.matrix(X)), args)))
    expect_identical(a$eligible, b$eligible); expect_true(all(a$eligible))
    expect_equal(a$cvm, b$cvm, tolerance = 1e-6)
    expect_equal(a$cvsd, b$cvsd, tolerance = 1e-6)
    expect_equal(a$lambda.min, b$lambda.min); expect_equal(a$lambda.1se, b$lambda.1se)
    for (k in 1:3) {
      train <- a$workflow_spec$foldid != k
      spec <- a$fold_diagnostics$specifications[[k]]
      expect_identical(spec$capability$design, "sparse")
      expect_match(spec$entry_point, "^sparse_glm_genlasso")
      expect_equal(spec$resolved$observation_weights, as.double(w[train]))
      expect_equal(spec$resolved$offset, off[train])
    }
    for (type in c("link", "response")) for (s in c("lambda.min", "lambda.1se"))
      expect_equal(predict(a, X, s = s, newoffset = off, type = type),
        predict(b, as.matrix(X), s = s, newoffset = off, type = type), tolerance = 1e-5)
  }
})

test_that("wide sparse GLM genlasso records dense working fallback honestly", {
  skip_if_not_installed("withr")
  set.seed(101204)
  n <- 45; p <- 80
  X <- Matrix::rsparsematrix(n, p, .1); D <- fusion_matrix_1d(p)
  eta <- .1 + as.numeric(X[, 1:3] %*% c(.6, -.3, .2))
  for (fam in list(binomial(), poisson())) {
    y <- if (fam$family == "binomial") rbinom(n, 1, plogis(eta)) else rpois(n, exp(eta))
    args <- list(y = y, family = fam, penalty = "genlasso", D = D,
      lambda = c(2, 1), gamma = .3, sieve = FALSE, tol = 1e-7)
    a <- withr::with_envvar(c(SSNAL_NO_DENSE_FACE = "1"), do.call(sparsenal, exported_args(c(list(x = X), args))))
    b <- do.call(sparsenal, exported_args(c(list(x = as.matrix(X)), args)))
    expect_true(all(a$certified)); expect_true(all(b$certified))
    expect_gt(sum(a$diagnostics$dense_fallback), 0)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(predict(a, X), predict(b, X), tolerance = 1e-5)
  }
})

test_that("sparse genlasso registry distinguishes implicit and bounded dense routes", {
  for (fam in list(binomial(), poisson())) {
    cap <- sparsenal_capabilities(penalty = "genlasso", family = fam, design = "sparse", engine = "cpp")
    expect_true(cap$fit); expect_true(cap$cv)
    expect_match(cap$storage, "implicit GLM")
    expect_match(cap$cv_storage, "sparse row folds")
  }
  for (fam in list(binomial("log"), poisson("identity"), poisson("sqrt"))) {
    cap <- sparsenal_capabilities(penalty = "genlasso", family = fam, design = "sparse", engine = "cpp")
    expect_identical(cap$storage, "densified")
  }
})
