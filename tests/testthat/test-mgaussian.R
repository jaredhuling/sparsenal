mg_data <- function(n, p, K, seed, intercept = TRUE, rho = 0.6) {
  set.seed(seed)
  X <- matrix(rnorm(n * p), n, p)
  B <- matrix(0, p, K); s <- min(4L, p)
  B[seq_len(s), ] <- matrix(rnorm(s * K), s, K)
  E <- matrix(rnorm(n * K), n, K)
  E <- rho * E[, 1] + sqrt(1 - rho^2) * E          # correlated response errors
  Y <- X %*% B + E
  if (intercept) { Y <- sweep(Y, 2L, seq(2, by = 1.5, length.out = K), "+"); X <- X + 3 }
  list(X = X, Y = Y)
}

mg_obj <- function(X, Y, a0, B, lambda, sx = rep(1, ncol(X))) {
  n <- nrow(X)
  r <- Y - matrix(a0, n, ncol(Y), byrow = TRUE) - X %*% B
  sum(r^2) / (2 * n) + lambda * sum(sx * sqrt(rowSums(B^2)))
}

test_that("mgaussian equals the Gaussian group lasso on I_K (x) X and matches glmnet", {
  skip_if_not_installed("glmnet")
  for (cfg in list(list(150, 20, 2, 1L), list(120, 300, 3, 2L), list(200, 30, 10, 3L))) {
    d <- mg_data(cfg[[1]], cfg[[2]], cfg[[3]], cfg[[4]])
    X <- d$X; Y <- d$Y; K <- cfg[[3]]
    g <- glmnet::glmnet(X, Y, family = "mgaussian", thresh = 1e-14, maxit = 1e6, nlambda = 12)
    fit <- sparsenal(X, Y, family = "mgaussian", lambda = g$lambda, tol = 1e-8)
    expect_s3_class(fit, "sparsenal_mgaussian")
    expect_equal(fit$lambda, g$lambda)
    sx <- sqrt(colMeans(sweep(X, 2L, colMeans(X), "-")^2))
    cf <- coef(fit)
    gb <- coef(g)
    for (l in unique(c(3L, 7L, length(g$lambda)))) {
      Bs <- sapply(cf, function(m) m[-1, l]); a0s <- sapply(cf, function(m) m[1, l])
      Bg <- sapply(gb, function(m) as.numeric(m[-1, l])); a0g <- sapply(gb, function(m) m[1, l])
      os <- mg_obj(X, Y, a0s, Bs, g$lambda[l], sx)
      og <- mg_obj(X, Y, a0g, Bg, g$lambda[l], sx)
      expect_lt(os - og, 1e-9 * abs(og))
      expect_lt(max(abs(Bs - Bg)), 1e-4)
      expect_equal(unname(which(rowSums(Bs^2) > 0)), unname(which(rowSums(Bg^2) > 0)))
    }
  }
})

test_that("mgaussian path generation, predict, standardize options and penalty.factor", {
  skip_if_not_installed("glmnet")
  d <- mg_data(100, 15, 3, 11L); X <- d$X; Y <- d$Y
  fit <- sparsenal(X, Y, family = "mgaussian", nlambda = 15)
  g <- glmnet::glmnet(X, Y, family = "mgaussian", nlambda = 15)
  expect_equal(fit$lambda[1], g$lambda[1], tolerance = 1e-8)
  # at lambda_max the null model is optimal; rounding can leave one row at ~1e-9
  expect_lte(max(abs(unlist(lapply(fit$beta, function(b) b[, 1])))), 1e-6)
  pr <- predict(fit, X)
  expect_equal(dim(pr), c(100, 3, length(fit$lambda)))
  expect_equal(dim(predict(fit, X, s = fit$lambda[5])), c(100, 3))
  expect_equal(unname(predict(fit, X, s = fit$lambda[5])),
               unname(pr[, , 5]), tolerance = 1e-12)
  expect_length(predict(fit, X, type = "nonzero"), length(fit$lambda))
  # standardize = FALSE and standardize.response = TRUE agree with glmnet
  for (opt in list(list(standardize = FALSE), list(standardize.response = TRUE))) {
    gg <- do.call(glmnet::glmnet, c(list(X, Y, family = "mgaussian", lambda = g$lambda[2:8],
                                         thresh = 1e-14, maxit = 1e6),
                                    opt))
    ff <- do.call(sparsenal, exported_args(c(list(X, Y, family = "mgaussian", lambda = g$lambda[2:8], tol = 1e-9), opt)))
    for (l in c(2L, 6L)) {
      d1 <- max(abs(sapply(coef(ff), function(m) m[, l]) -
                    sapply(coef(gg), function(m) as.numeric(m[, l]))))
      expect_lt(d1, 1e-5)
    }
  }
  pf <- c(0, rep(1, 14))
  ffp <- sparsenal(X, Y, family = "mgaussian", penalty.factor = pf, lambda = g$lambda[4:6], tol = 1e-9)
  ggp <- glmnet::glmnet(X, Y, family = "mgaussian", penalty.factor = pf, lambda = g$lambda[4:6],
                        thresh = 1e-14, maxit = 1e6)
  expect_lt(max(abs(sapply(coef(ffp), function(m) m[, 2]) -
                    sapply(coef(ggp), function(m) as.numeric(m[, 2])))), 1e-5)
})

test_that("mgaussian print, plot, errors and size cap", {
  d <- mg_data(80, 10, 2, 21L)
  fit <- sparsenal(d$X, d$Y, family = "mgaussian", nlambda = 10)
  expect_output(print(fit), "mgaussian")
  if (requireNamespace("ggplot2", quietly = TRUE) && utils::packageVersion("ggplot2") >= "3.5.0") {
    expect_s3_class(plot(fit), "ggplot")
    expect_s3_class(plot(fit, type.coef = "coef"), "ggplot")
  }
  expect_error(sparsenal(d$X, d$Y[, 1], family = "mgaussian"), "matrix")
  expect_error(sparsenal(d$X, d$Y, family = "mgaussian", penalty = "mcp"), "row-wise group lasso")
  expect_error(sparsenal(d$X, d$Y, family = "mgaussian", weights = rep(1, 79)), "weights")
  withr::local_options(sparsenal.mgaussian_max_bytes = 1e4)
  withr::local_envvar(SPARSENAL_NO_MGAUSSIAN_CD = "1")   # the cap applies to the wrapper route
  expect_error(sparsenal(d$X, d$Y, family = "mgaussian"), "cap")
})

test_that("cv.sparsenal for mgaussian matches the glmnet measure on shared folds", {
  skip_if_not_installed("glmnet")
  d <- mg_data(120, 12, 3, 31L); X <- d$X; Y <- d$Y
  set.seed(5); foldid <- sample(rep(1:5, length.out = 120))
  # An explicit lambda makes cv.glmnet fit every fold on that grid; with
  # lambda = NULL it interpolates fold paths, an approximation not made here.
  lam0 <- glmnet::glmnet(X, Y, family = "mgaussian", nlambda = 20)$lambda
  g <- glmnet::cv.glmnet(X, Y, family = "mgaussian", foldid = foldid, lambda = lam0,
                         thresh = 1e-14, maxit = 1e6)
  cv <- cv.sparsenal(X, Y, family = "mgaussian", foldid = foldid, lambda = g$lambda, tol = 1e-8)
  expect_s3_class(cv, "cv.sparsenal")
  expect_equal(cv$cvm, g$cvm, tolerance = 1e-5)
  expect_equal(cv$cvsd, g$cvsd, tolerance = 1e-4)
  expect_equal(cv$lambda.min, g$lambda.min)
  expect_equal(cv$lambda.1se, g$lambda.1se)
  expect_output(print(cv), "mgaussian")
  expect_equal(length(coef(cv)), 3L)
  expect_equal(dim(predict(cv, X)), c(120, 3))
  if (requireNamespace("ggplot2", quietly = TRUE) && utils::packageVersion("ggplot2") >= "3.5.0")
    expect_s3_class(plot(cv), "ggplot")
})

test_that("native block coordinate descent equals the wrapper (group lasso on I_K (x) X)", {
  for (cfg in list(list(150, 20, 2, 1L, list()), list(100, 200, 3, 2L, list(standardize = FALSE)),
                   list(120, 40, 4, 3L, list(standardize.response = TRUE)),
                   list(90, 30, 3, 4L, list(penalty.factor = c(0, 2, rep(1, 28)))))) {
    d <- mg_data(cfg[[1]], cfg[[2]], cfg[[3]], cfg[[4]])
    args <- c(list(d$X, d$Y, family = "mgaussian", nlambda = 25, tol = 1e-9), cfg[[5]])
    nat <- do.call(sparsenal, exported_args(args))
    expect_identical(nat$route, "native-bcd")
    lam <- nat$lambda
    withr::with_envvar(c(SPARSENAL_NO_MGAUSSIAN_CD = "1"),
      ref <- do.call(sparsenal, exported_args(c(args[-which(names(args) == "nlambda")], list(lambda = lam)))))
    expect_identical(ref$route, "wrapper-group")
    expect_true(all(nat$certified))
    # the objectives are on the same scale; native may only be (numerically) better
    expect_lt(max((nat$objective - ref$objective) / abs(ref$objective)), 1e-9)
    expect_lt(max(abs(sapply(nat$beta, function(b) b) - sapply(ref$beta, function(b) b))), 1e-4)
    expect_equal(nat$df[-1], ref$df[-1])   # lambda_max is a boundary point
  }
})

test_that("native route handles constant columns, glmnet path truncation and dfmax", {
  skip_if_not_installed("glmnet")
  d <- mg_data(100, 15, 3, 51L); X <- d$X; X[, 5] <- 1
  fit <- sparsenal(X, d$Y, family = "mgaussian")
  expect_true(all(fit$beta[[1]][5, ] == 0))
  g <- glmnet::glmnet(X, d$Y, family = "mgaussian")
  expect_equal(fit$lambda[1], g$lambda[1], tolerance = 1e-8)
  expect_lte(length(fit$lambda), 100L)
  fd <- sparsenal(X, d$Y, family = "mgaussian", dfmax = 4)
  expect_lte(max(fd$df[-length(fd$df)]), 4L)
  expect_true(all(fit$certified))
})

test_that("covariance and residual updates give the same path, including the hybrid switch", {
  d <- mg_data(80, 150, 3, 61L)     # wide: the automatic mode switches with the active set
  objs <- lapply(c(0L, 1L, -1L), function(m) {
    withr::local_options(sparsenal.mgaussian_cov_mode = m)
    sparsenal(d$X, d$Y, family = "mgaussian", nlambda = 30, tol = 1e-9)
  })
  expect_equal(objs[[1]]$lambda, objs[[2]]$lambda)
  for (o in objs[-1]) {
    expect_lt(max(abs(o$objective - objs[[1]]$objective) / abs(objs[[1]]$objective)), 1e-9)
    expect_true(all(o$certified))
  }
  d2 <- mg_data(200, 40, 3, 62L)    # tall: covariance mode throughout
  a <- sparsenal(d2$X, d2$Y, family = "mgaussian", nlambda = 20, tol = 1e-9)
  withr::local_options(sparsenal.mgaussian_cov_mode = 0L)
  b <- sparsenal(d2$X, d2$Y, family = "mgaussian", nlambda = 20, tol = 1e-9)
  expect_lt(max(abs(a$objective - b$objective) / abs(b$objective)), 1e-9)
  expect_lt(max(a$gap, na.rm = TRUE), 1e-8)
})

test_that("SPARSENAL_NO_MGAUSSIAN_CD=1 selects the wrapper route", {
  d <- mg_data(60, 10, 2, 63L)
  withr::local_envvar(SPARSENAL_NO_MGAUSSIAN_CD = "1")
  expect_identical(sparsenal(d$X, d$Y, family = "mgaussian", nlambda = 5)$route, "wrapper-group")
})

test_that("arguments outside the supported set are refused, in sparsenal and cv.sparsenal", {
  d <- mg_data(60, 10, 2, 71L)
  for (a in list(list(alpha = 0.5), list(groups = rep(1:5, 2)), list(gamma = 3), list(D = diag(10)),
                 list(tau = 0.2), list(warm_beta = matrix(0, 10, 2)), list(sieve = TRUE)))
    expect_error(do.call(sparsenal, exported_args(c(list(d$X, d$Y, family = "mgaussian"), a))), "does not support")
  expect_error(sparsenal(d$X, d$Y, family = "mgaussian", intercept = FALSE), "intercept")
  for (a in list(list(alpha = 0.5), list(groups = rep(1:5, 2)), list(gamma = 3)))
    expect_error(do.call(cv.sparsenal, exported_args(c(list(d$X, d$Y, family = "mgaussian", nfolds = 3), a))), "does not support")
  expect_s3_class(sparsenal(d$X, d$Y, family = "mgaussian", nlambda = 5, tol = 1e-8), "sparsenal_mgaussian")
})

test_that("the reported certificate is reproduced by an independent KKT computation", {
  d <- mg_data(100, 60, 3, 72L); X <- d$X; Y <- d$Y; n <- nrow(X)
  fit <- sparsenal(X, Y, family = "mgaussian", nlambda = 25, tol = 1e-8)
  sx <- sqrt(colMeans(sweep(X, 2, colMeans(X))^2))
  Xs <- sweep(sweep(X, 2, colMeans(X)), 2, sx, "/")
  gscale <- max(sqrt(rowSums((crossprod(Xs, sweep(Y, 2, colMeans(Y))) / n)^2)))
  cf <- coef(fit)
  for (l in seq_along(fit$lambda)) {
    B <- sapply(cf, function(m) m[-1, l]) * sx; a0 <- sapply(cf, function(m) m[1, l])
    R <- Y - matrix(a0, n, 3, byrow = TRUE) - Xs %*% B
    G <- crossprod(Xs, R) / n; bn <- sqrt(rowSums(B^2)); gn <- sqrt(rowSums(G^2))
    r <- ifelse(bn > 0, sqrt(rowSums((G - fit$lambda[l] * B / ifelse(bn > 0, bn, 1))^2)),
                pmax(gn - fit$lambda[l], 0))
    expect_lt(abs(max(r) / gscale - fit$kkt[l]), 1e-9)
    expect_true(fit$certified[l] == (fit$kkt[l] <= 1e-8 && fit$gap[l] <= 1e-8))
  }
})

test_that("cv.sparsenal agrees between the native and the reference route", {
  d <- mg_data(120, 15, 3, 73L)
  foldid <- rep(1:4, length.out = 120)
  a <- cv.sparsenal(d$X, d$Y, family = "mgaussian", foldid = foldid, nlambda = 15, tol = 1e-9)
  b <- withr::with_envvar(c(SPARSENAL_NO_MGAUSSIAN_CD = "1"),
    cv.sparsenal(d$X, d$Y, family = "mgaussian", foldid = foldid, nlambda = 15, tol = 1e-9))
  expect_identical(a$sparsenal.fit$route, "native-bcd")
  expect_identical(b$sparsenal.fit$route, "wrapper-group")
  m <- min(length(a$lambda), length(b$lambda))
  expect_equal(a$cvm[1:m], b$cvm[1:m], tolerance = 1e-7)
  expect_equal(a$lambda.min, b$lambda.min)
})

test_that("pmax truncates an automatic path after the first point that exceeds it", {
  d <- mg_data(100, 30, 3, 74L)
  full <- sparsenal(d$X, d$Y, family = "mgaussian")
  cut <- sparsenal(d$X, d$Y, family = "mgaussian", pmax = 3)
  L <- length(cut$lambda)
  expect_lt(L, length(full$lambda))
  expect_true(all(cut$df[-L] <= 3))
  expect_gt(cut$df[L], 3)
})

test_that("multi-response prediction keeps sparse designs through multiplication", {
  d <- mg_data(80, 12, 3, 15L)
  colnames(d$Y) <- c("a", "b", "c")
  fit <- sparsenal(d$X, d$Y, family = "mgaussian", lambda = c(2, .5, .1))
  newx <- Matrix::sparseMatrix(i = c(2, 2, 4), j = c(3, 8, 5), x = c(2, -3, 1),
    dims = c(4, 12), dimnames = list(letters[1:4], NULL))
  for (s in list(NULL, .5, c(.1, 2, .1, .5))) {
    expected <- predict(fit, as.matrix(newx), s)
    for (kind in c("CsparseMatrix", "RsparseMatrix", "TsparseMatrix"))
      expect_equal(predict(fit, methods::as(newx, kind), s, type = "response"), expected)
  }
  one <- predict(fit, newx[1, , drop = FALSE], .5)
  expect_identical(dim(one), c(1L, 3L))
  expect_identical(rownames(one), "a")
  expect_equal(drop(one), fit$a0[, 2])
  sym <- Matrix::forceSymmetric(Matrix::crossprod(newx))
  expect_equal(predict(fit, sym), predict(fit, as.matrix(sym)))
  expect_error(predict(fit, newx[, -1]), "11 columns")
  expect_error(predict(fit, newx != 0), "numeric matrix")
  expect_error(predict(fit, methods::as(newx, "nMatrix")), "numeric matrix")
  cv <- cv.sparsenal(d$X, d$Y, family = "mgaussian", lambda = fit$lambda,
    foldid = rep(1:4, 20))
  expect_equal(predict(cv, newx), predict(cv, as.matrix(newx)))
})
