mg_weight_data <- function() {
  set.seed(317)
  x <- matrix(rnorm(60 * 8) + 2, 60, 8)
  y <- cbind(x[, 2] - x[, 5], 2 * x[, 2] + 5) + matrix(rnorm(120), 60)
  w <- sample(rep(0:4, 12))
  list(x = x, y = y, w = w, ii = rep(seq_len(60), w))
}

test_that("weighted multi-response fits agree with repeating rows", {
  d <- mg_weight_data()
  fit <- function(x, y, w, ...) sparsenal(x, y, family = "mgaussian", weights = w,
    tol = 1e-9, nlambda = 10, lambda.min.ratio = 0.04, ...)
  for (sy in c(FALSE, TRUE)) {
    a <- fit(d$x, d$y, d$w, standardize.response = sy)
    b <- fit(d$x[d$ii, ], d$y[d$ii, ], NULL, standardize.response = sy)
    z <- fit(Matrix::Matrix(d$x, sparse = TRUE), d$y, 3 * d$w, standardize.response = sy)
    expect_true(all(a$certified & a$gap <= a$tol & a$kkt <= a$tol))
    expect_equal(a$lambda, b$lambda, tolerance = 1e-10)
    expect_equal(predict(a, d$x), predict(b, d$x), tolerance = 1e-7)
    expect_equal(a$dev.ratio, b$dev.ratio, tolerance = 1e-7)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(coef(a), coef(z), tolerance = 1e-7)
  }
  d$x[d$w == 0, ] <- 1e5
  d$x[d$w > 0, 1] <- 4
  a <- fit(d$x, d$y, d$w, lambda = c(.2, .1), penalty.factor = c(1, 0, rep(1, 6)))
  b <- fit(d$x[d$ii, ], d$y[d$ii, ], NULL, lambda = c(.2, .1), penalty.factor = c(1, 0, rep(1, 6)))
  expect_equal(coef(a), coef(b), tolerance = 1e-7)
  expect_true(all(a$certified & is.na(a$gap)))
  expect_true(all(is.na(fit(d$x, d$y, d$w, lambda = 0)$gap)))
  expect_error(fit(d$x, d$y, -d$w), "weights")
  expect_error(fit(d$x, d$y, d$w * 0), "weights")
  expect_error(fit(d$x, d$y, d$w, offset = d$w), "offset")
})

test_that("the reported objective and row scores use the same weights", {
  d <- mg_weight_data()
  f <- sparsenal(d$x, d$y, family = "mgaussian", lambda = .18, standardize = FALSE,
                 weights = d$w, tol = 1e-9)
  B <- do.call(cbind, f$beta)
  r <- d$y - predict(f, d$x)
  q <- d$w / sum(d$w)
  g <- crossprod(d$x, q * r)
  bn <- sqrt(rowSums(B^2))
  on <- bn > 0
  expect_lt(max(abs(colSums(q * r))), 1e-10)
  expect_equal(sum(q * r^2) / 2 + .18 * sum(bn), f$objective, tolerance = 1e-10)
  expect_lt(max(abs(g[on, ] - .18 * B[on, , drop = FALSE] / bn[on])), 1e-7)
  expect_true(all(sqrt(rowSums(g^2))[!on] <= .18 + 1e-7))
})

test_that("weighted multi-response validation uses training weights and held-out mass", {
  d <- mg_weight_data()
  folds <- rep(1:4, c(8, 12, 16, 24))
  for (what in c("mse", "mae")) {
    cv <- function(x, y, w, id) cv.sparsenal(x, y, family = "mgaussian",
      weights = w, foldid = id, type.measure = what, lambda = c(.5, .15), tol = 1e-9)
    a <- cv(d$x, d$y, d$w, folds)
    b <- cv(d$x[d$ii, ], d$y[d$ii, ], NULL, folds[d$ii])
    expect_equal(a$cvm, b$cvm, tolerance = 1e-7)
    expect_equal(a$cvsd, b$cvsd, tolerance = 1e-7)
    expect_true(all(a$eligible) && all(a$fold_diagnostics$certified))
    tab <- sparsenal_diagnostics(a, folds = TRUE)
    expect_equal(tab$sample, rep(c("full", paste0("fold-", 1:4)), each = 2))
    expect_equal(tab$eligible, rep(a$eligible, 5))
    expect_equal(tab$certified[tab$sample != "full"], as.vector(a$fold_diagnostics$certified))
    losses <- matrix(0, 60, 2)
    for (k in 1:4) {
      te <- folds == k
      f <- sparsenal(d$x[!te, ], d$y[!te, ], weights = d$w[!te],
                     family = "mgaussian", lambda = a$lambda, tol = 1e-9)
      r <- sweep(predict(f, d$x[te, ]), 1:2, d$y[te, ], "-")
      losses[te, ] <- apply(if (what == "mse") r^2 else abs(r), c(1, 3), sum)
    }
    expect_equal(a$cvm, colSums(losses * d$w) / sum(d$w), tolerance = 1e-9)
  }
  expect_error(cv(d$x, d$y, d$w * (folds != 2), folds), "positive total weight")
  a <- cv.sparsenal(d$x, d$y, family = "mgaussian", weights = d$w, nfolds = 4, nlambda = 5)
  expect_true(all(rowsum(d$w, a$foldid) > 0))
  cap <- sparsenal_capabilities(family = "mgaussian")
  expect_true(any(cap$fit) && all(cap$observation_weights == cap$fit))
  expect_false(any(cap$offset | cap$observation_options))
})

test_that("weighted multi-response predictions agree with glmnet on a fixed grid", {
  skip_if_not_installed("glmnet")
  d <- mg_weight_data()
  lam <- c(.4, .1)
  a <- sparsenal(d$x, d$y, family = "mgaussian", lambda = lam, weights = d$w, tol = 1e-9)
  b <- glmnet::glmnet(d$x, d$y, family = "mgaussian", lambda = lam, weights = d$w,
                      thresh = 1e-14, maxit = 100000L)
  expect_lt(max(abs(predict(a, d$x) - predict(b, d$x))), 1e-5)
})

test_that("a wide weighted path checks both criteria on automatic and fixed grids", {
  set.seed(91821L)
  x <- matrix(rnorm(64 * 95), 64)
  y <- matrix(rnorm(64 * 3), 64) + x[, 1]
  w <- runif(64)
  fit <- function(...) sparsenal(x, y, family = "mgaussian", weights = w, ...)
  a <- fit(nlambda = 18, lambda.min.ratio = .02)
  b <- fit(lambda = a$lambda)
  for (z in list(a, b)) {
    expect_true(all(z$certified))
    expect_true(all(z$kkt <= z$tol & z$gap <= z$tol))
  }
  expect_equal(a$objective, b$objective, tolerance = 1e-7)
  expect_error(fit(nlambda = 0), "nlambda")
  expect_error(fit(tol = NA_real_), "tol")
})

test_that("near interpolation admits a feasible multivariate dual point", {
  d <- mg_weight_data()
  v <- d$w / sum(d$w)
  x <- sweep(d$x, 2, colSums(v * d$x))
  y <- x[, 1:3] %*% matrix(c(1, 2, -1, 1, -1, 1), 3) + 1e-9 * d$y
  y <- sweep(y, 2, colSums(v * y))
  lam <- 1e-9
  for (mode in 0:1) {
    withr::local_options(sparsenal.mgaussian_cov_mode = mode)
    f <- sparsenal(x, y, family = "mgaussian", lambda = c(.01, 1e-6, lam),
                   weights = d$w, tol = 1e-7, standardize = FALSE)
    B <- do.call(cbind, lapply(f$beta, function(b) b[, 3]))
    r <- y - x %*% B
    bn <- sqrt(rowSums(B^2))
    a <- which(bn > 0)
    xa <- x[, a, drop = FALSE]
    rhs <- lam * B[a, , drop = FALSE] / bn[a] - crossprod(xa, v * r)
    u <- r + xa %*% solve(crossprod(xa, v * xa), rhs)
    score <- function(z) sqrt(rowSums(crossprod(x, v * z)^2))
    u <- u * min(1, lam / max(score(u)))
    primal <- sum(v * r^2) / 2 + lam * sum(bn)
    dual <- sum(v * (y * u - u^2 / 2))
    expect_true(all(f$certified))
    expect_true(all(f$gap <= f$tol & f$kkt <= f$tol))
    expect_lt(max(score(u)), lam * (1 + 1e-10))
    expect_lt(abs(primal - dual) / primal, f$tol)
    expect_lt(abs(primal - f$objective[3]) / primal, 1e-10)
  }
})
