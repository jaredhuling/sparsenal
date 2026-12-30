test_that("only mutually exclusive indicators with positive level weights are compressed", {
  level <- rep(1:9, each = 4)
  x <- outer(level, 2:9, "==") * 1
  w <- seq_along(level) %% 5
  cols <- 1:8
  idx <- .terms_indicator(x, cols, w)
  expect_equal(idx$level, level)
  expect_equal(idx$W, as.numeric(rowsum(w, level)))
  expect_equal(x[idx$first, ][idx$level, ], x)
  expect_null(.terms_indicator(x[level != 4, ], cols, NULL))
  expect_null(.terms_indicator(x, cols, w * (level != 4)))
  x[1, 3] <- .5
  expect_null(.terms_indicator(x, cols, w))
  x[1, 3:4] <- 1
  expect_null(.terms_indicator(x, cols, w))
})

test_that("weighted trends preserve joint fits with correlated predictors", {
  set.seed(20261230L + 17L)
  t <- sample(rep(1:17, times = 5 + 1:17 %% 4))
  x <- sin(t / 2) + rnorm(length(t), sd = .25)
  d <- data.frame(t, x, z = rnorm(length(t)), v = rnorm(length(t)),
                  u = cumsum(1 + 1:17 %% 3)[t], w = runif(length(t), .3, 2))
  eta <- .4 * x + cos(t / 5) + .2 * d$z
  for (family in c("gaussian", "binomial", "poisson")) {
    d$y <- switch(family, gaussian = eta + rnorm(length(t)),
                  binomial = rbinom(length(t), 1, plogis(eta)), poisson = rpois(length(t), exp(eta)))
    fit <- function() sparsenal(y ~ fuse(u, order = 3) + group(x, z) + lasso(v),
                                data = d, weights = w, family = family, lambda = c(.1, .04, .02))
    a <- fit()
    b <- withr::with_envvar(c(SSNAL_TERMS_COMPACT = "0"), fit())
    expect_true(all(a$certified & b$certified))
    expect_equal(a$term_penalty$w, b$term_penalty$w, tolerance = 1e-8)
    expect_equal(a$objective, b$objective, tolerance = 1e-7)
    expect_equal(predict(a, d, type = "link"), predict(b, d, type = "link"), tolerance = 1e-6)
  }
})

test_that("graph and trend scales use the original sample size in each fold", {
  set.seed(20261230L + 29L)
  t <- rep(1:12, 9)
  edges <- cbind(as.character(c(1:11, 1, 2)), as.character(c(2:12, 7, 9)))
  d <- data.frame(t, g = factor(t), v = rnorm(length(t)), w = 1 + t %% 3,
                  y = sin(t / 3) + rnorm(length(t)))
  for (fold in list(rep(1:3, each = 36), 1 + t %% 3)) {
    fit <- function() cv.sparsenal(y ~ fuse(g, neighbors = edges, reference = "4") + lasso(v),
      data = d, foldid = fold, weights = w, lambda = c(.1, .05, .02), threads = 1)
    a <- fit()
    b <- withr::with_envvar(c(SSNAL_TERMS_COMPACT = "0"), fit())
    expect_equal(a$cvm, b$cvm, tolerance = 1e-6)
    expect_identical(a$eligible, b$eligible)
  }
})

test_that("component labels preserve the joint basis of multiple penalties", {
  set.seed(20261230L + 31L)
  x <- matrix(rnorm(90 * 34), 90)
  D <- Matrix::bdiag(trendfilter_matrix(17, 2), trendfilter_matrix(15, 3), Matrix::Diagonal(2))
  D <- D[sample(nrow(D)), sample(ncol(D))]
  id <- seq_len(nrow(D))
  basis <- function() .terms_basis(x, D, id, rep(1, length(id)), NULL, FALSE)
  a <- basis()
  b <- withr::with_envvar(c(SSNAL_TERMS_COMPACT = "0"), basis())
  expect_false(is.null(a$T))
  expect_equal(as.matrix(a$T), as.matrix(b$T), tolerance = 1e-8)
  expect_equal(a$X, x %*% as.matrix(a$T), tolerance = 1e-8)
})
