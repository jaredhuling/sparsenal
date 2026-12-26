# Gaussian observation weights and offsets. Integer weights must reproduce the
# fit on data with row i repeated w_i times (zero weights drop the row): on the
# standardized scale the weights are rescaled to sum to n, so
# (1/2n) sum_i wn_i r_i^2 = (1/2n') sum_i w_i r_i^2 with n' = sum(w); on the raw
# scale the loss is (1/2) sum_i w_i r_i^2 and the MCP mass is sum(w) = n'.
.gw_dup <- function(x, y, w) {
  i <- rep(seq_along(y), w)
  list(x = if (is.null(x)) NULL else x[i, , drop = FALSE], y = y[i])
}
.gw_check <- function(fw, fd, beta_tol = 1e-5) {
  expect_equal(fw$lambda, fd$lambda, tolerance = 1e-8)
  expect_true(all(fw$certified)); expect_true(all(fd$certified))
  expect_equal(fw$objective, fd$objective, tolerance = 1e-7)
  if (!is.null(beta_tol)) {
    expect_equal(unname(as.matrix(fw$beta)), unname(as.matrix(fd$beta)), tolerance = beta_tol)
    expect_equal(fw$a0, fd$a0, tolerance = beta_tol)
  }
}

set.seed(20261019)
.gw_n <- 80; .gw_p <- 24
.gw_x <- matrix(rnorm(.gw_n * .gw_p), .gw_n, .gw_p)
.gw_y <- drop(.gw_x[, 1:6] %*% c(1.5, -1, 1, 0.8, -0.6, 0.5)) + rnorm(.gw_n)
.gw_w <- sample(0:3, .gw_n, replace = TRUE, prob = c(0.15, 0.4, 0.3, 0.15))
.gw_d <- .gw_dup(.gw_x, .gw_y, .gw_w)
.gw_grp <- rep(1:8, each = 3)

test_that("weighted coordinate penalties reproduce row duplication", {
  for (pen in c("lasso", "mcp", "twin.a", "twin.b")) {
    fd <- sparsenal(.gw_d$x, .gw_d$y, penalty = pen, nlambda = 20)
    fw <- sparsenal(.gw_x, .gw_y, penalty = pen, weights = .gw_w, lambda = fd$lambda)
    # Convex lasso: unique solution. Nonconvex: equal objectives at equal lambdas.
    .gw_check(fw, fd, if (pen == "lasso") 1e-5 else NULL)
    fa <- sparsenal(.gw_x, .gw_y, penalty = pen, weights = .gw_w, nlambda = 20)
    expect_equal(fa$lambda[1], fd$lambda[1], tolerance = 1e-8)
  }
})

test_that("weighted group penalties reproduce row duplication", {
  for (pen in c("sgl", "groupmcp", "grouptwin.a", "grouptwin.b")) {
    for (al in if (pen == "sgl") c(0, 0.4) else 0) {
      # the whole sequence for the penalty with rules of its own
      st <- if (pen == "sgl") list(fdev = 0, devmax = 2) else list()
      fd <- do.call(sparsenal, exported_args(c(list(.gw_d$x, .gw_d$y, penalty = pen, groups = .gw_grp, alpha = al,
                                      nlambda = 15), st)))
      fw <- sparsenal(.gw_x, .gw_y, penalty = pen, groups = .gw_grp, alpha = al,
                      weights = .gw_w, lambda = fd$lambda)
      .gw_check(fw, fd, if (pen == "sgl") 1e-5 else NULL)
    }
  }
  og <- list(1:6, 4:12, 10:18, 16:24)
  fd <- sparsenal(.gw_d$x, .gw_d$y, penalty = "sgl", groups = og, nlambda = 12, control = list(fdev = 0, devmax = 2))
  fw <- sparsenal(.gw_x, .gw_y, penalty = "sgl", groups = og, weights = .gw_w, nlambda = 12,
                  control = list(fdev = 0, devmax = 2))
  .gw_check(fw, fd, 1e-5)
})

test_that("weighted SSL reproduces duplication when the weights sum to n", {
  # SSL keeps the GLM convention: weights are rescaled to sum to n, so the
  # duplication identity is exact when sum(w) = n (n' = n).
  w <- rep(c(0, 2), length.out = .gw_n); d <- .gw_dup(.gw_x, .gw_y, w)
  fd <- sparsenal(d$x, d$y, penalty = "ssl", nlambda = 10)
  fw <- sparsenal(.gw_x, .gw_y, penalty = "ssl", weights = w, lambda0 = fd$lambda)
  .gw_check(fw, fd, NULL)
})

test_that("weighted raw-scale penalties reproduce row duplication", {
  p <- 30; n <- 60; D <- sparsenal:::fusion_matrix_1d(p)
  x <- matrix(rnorm(n * p), n, p); y <- drop(x %*% rep(c(0, 1, -1), each = 10)) + rnorm(n)
  w <- sample(0:3, n, replace = TRUE); d <- .gw_dup(x, y, w)
  dg <- seq_len(nrow(D))
  for (pen in c("genlasso", "genmcp", "groupfused", "groupfusedmcp")) {
    extra <- if (pen %in% c("groupfused", "groupfusedmcp")) list(d.groups = dg) else list()
    fd <- do.call(sparsenal, exported_args(c(list(d$x, d$y, penalty = pen, D = D, nlambda = 12), extra)))
    fw <- do.call(sparsenal, exported_args(c(list(x, y, penalty = pen, D = D, weights = w, lambda = fd$lambda), extra)))
    .gw_check(fw, fd, if (pen %in% c("genlasso", "groupfused")) 1e-5 else NULL)
    fa <- do.call(sparsenal, exported_args(c(list(x, y, penalty = pen, D = D, weights = w, nlambda = 12), extra)))
    expect_equal(fa$lambda[1], fd$lambda[1], tolerance = 1e-6)
  }
})

test_that("weighted denoising equals the duplicated identity design", {
  p <- 40; D <- sparsenal:::fusion_matrix_1d(p)
  y <- rep(c(0, 2, -1, 1), each = 10) + rnorm(p, sd = 0.5)
  w <- sample(1:3, p, replace = TRUE); i <- rep(seq_len(p), w)
  xi <- diag(p)[i, , drop = FALSE]
  for (pen in c("genlasso", "genmcp", "groupfused", "groupfusedmcp")) {
    extra <- if (pen %in% c("groupfused", "groupfusedmcp")) list(d.groups = seq_len(nrow(D))) else list()
    if (pen == "groupfused") extra <- c(extra, list(fdev = 0, devmax = 2))   # the whole sequence
    fd <- do.call(sparsenal, exported_args(c(list(xi, y[i], penalty = pen, D = D, nlambda = 12), extra)))
    fw <- do.call(sparsenal, exported_args(c(list(NULL, y, penalty = pen, D = D, weights = w, lambda = fd$lambda), extra)))
    .gw_check(fw, fd, if (pen %in% c("genlasso", "groupfused")) 1e-5 else NULL)
  }
  fg <- sparsenal(NULL, y, penalty = "genlasso", D = D, gamma = 0.3, weights = w, nlambda = 10)
  fx <- sparsenal(xi, y[i], penalty = "genlasso", D = D, gamma = 0.3, lambda = fg$lambda)
  .gw_check(fg, fx, 1e-5)
  expect_error(sparsenal(NULL, y, penalty = "genlasso", D = D, weights = c(0, w[-1])), "positive")
})

test_that("sparse x with weights matches dense x with weights", {
  xs <- .gw_x; xs[abs(xs) < 0.8] <- 0; Xs <- Matrix::Matrix(xs, sparse = TRUE)
  for (pen in c("lasso", "mcp", "sgl")) {
    extra <- if (pen == "sgl") list(groups = .gw_grp, alpha = 0.3) else list()
    if (pen %in% c("mcp", "sgl")) extra <- c(extra, list(fdev = 0, devmax = 2))   # the whole sequence
    fd <- do.call(sparsenal, exported_args(c(list(xs, .gw_y, penalty = pen, weights = .gw_w, nlambda = 15), extra)))
    fs <- do.call(sparsenal, exported_args(c(list(Xs, .gw_y, penalty = pen, weights = .gw_w, nlambda = 15), extra)))
    .gw_check(fs, fd, if (pen == "mcp") NULL else 1e-5)
  }
})

test_that("an offset equals fitting y - offset, and predict adds newoffset", {
  o <- rnorm(.gw_n)
  fo <- sparsenal(.gw_x, .gw_y, offset = o, nlambda = 15)
  fr <- sparsenal(.gw_x, .gw_y - o, lambda = fo$lambda)
  expect_equal(unname(as.matrix(fo$beta)), unname(as.matrix(fr$beta)), tolerance = 1e-8)
  expect_equal(fo$a0, fr$a0, tolerance = 1e-8)
  expect_equal(fo$objective, fr$objective, tolerance = 1e-10)
  pr <- predict(fo, .gw_x[1:5, ], newoffset = o[1:5])
  expect_equal(unname(pr), unname(predict(fr, .gw_x[1:5, ]) + o[1:5]), tolerance = 1e-10)
})

test_that("the weighted Gaussian lasso agrees with glmnet", {
  skip_if_not_installed("glmnet")
  w <- runif(.gw_n, 0.2, 3)
  f <- sparsenal(.gw_x, .gw_y, weights = w, nlambda = 20)
  g <- glmnet::glmnet(.gw_x, .gw_y, weights = w, lambda = f$lambda, thresh = 1e-14, standardize = TRUE)
  expect_equal(unname(as.matrix(f$beta)), unname(as.matrix(g$beta)), tolerance = 1e-5)
  expect_equal(f$a0, unname(g$a0), tolerance = 1e-5)
})

test_that("cv.sparsenal accepts Gaussian weights and offsets", {
  cv <- cv.sparsenal(.gw_x, .gw_y, weights = .gw_w + 0.5, offset = rnorm(.gw_n, sd = 0.1),
                     nfolds = 3, nlambda = 12, parallel = FALSE)
  expect_true(is.finite(cv$lambda.min))
  cvg <- cv.sparsenal(.gw_x, .gw_y, penalty = "groupmcp", groups = .gw_grp,
                      weights = .gw_w + 0.5, nfolds = 3, nlambda = 10, parallel = FALSE)
  expect_true(is.finite(cvg$lambda.min))
})

test_that("reported deviances of weighted lasso fits equal the weighted RSS", {
  w <- runif(.gw_n, 0.2, 3); o <- rnorm(.gw_n, sd = 0.3); wn <- w * .gw_n / sum(w)
  xs <- .gw_x; xs[abs(xs) < 0.8] <- 0
  for (xx in list(xs, Matrix::Matrix(xs, sparse = TRUE))) {
    f <- sparsenal(xx, .gw_y, weights = w, offset = o, nlambda = 15)
    eta <- as.matrix(xs %*% f$beta) + rep(f$a0, each = .gw_n) + o
    expect_equal(f$deviance, colSums(wn * (.gw_y - eta)^2), tolerance = 1e-9)
    expect_equal(f$objective, f$deviance / (2 * .gw_n) + f$lambda * colSums(abs(f$beta * apply(xs, 2, function(v)
      sqrt(sum(wn * (v - sum(wn * v) / .gw_n)^2) / .gw_n)))), tolerance = 1e-9)
  }
})

test_that("weighted K-fold CV equals the held-out weighted loss pooled by fold mass", {
  w <- runif(.gw_n, 0.2, 3); o <- rnorm(.gw_n, sd = 0.2); fid <- rep(1:4, length.out = .gw_n)
  cv <- cv.sparsenal(.gw_x, .gw_y, weights = w, offset = o, foldid = fid, nlambda = 8,
                     type.measure = "mse", parallel = FALSE)
  tot <- 0; mass <- 0
  for (k in 1:4) {
    tr <- fid != k
    fk <- sparsenal(.gw_x[tr, ], .gw_y[tr], weights = w[tr], offset = o[tr], lambda = cv$lambda)
    mu <- predict(fk, .gw_x[!tr, ], newoffset = o[!tr])
    tot <- tot + colSums(w[!tr] * (.gw_y[!tr] - mu)^2); mass <- mass + sum(w[!tr])
  }
  expect_equal(unname(cv$cvm), unname(tot / mass), tolerance = 1e-10)
})
