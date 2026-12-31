test_that("group paths condition on unpenalized predictors with weights and offsets", {
  set.seed(20261231L + 7312L)
  n <- 180L
  x <- matrix(rnorm(n * 8), n)
  x[abs(x) < .3] <- 0
  x[, 3] <- .85 * x[, 1] + .2 * x[, 3]
  g <- c(1, 1, 2, 3, 4, 2, 3, 4)
  weights <- rep(c(0, 1, 2, 1, 1), length.out = n)
  off <- rnorm(n, sd = 0.2)
  gw <- c(0, 1.4, 1, 2)
  eta <- .65 * x[, 1] + .24 * x[, 4] + off
  w <- weights / sum(weights)
  X <- sweep(x, 2, as.numeric(crossprod(w, x)))
  X <- sweep(X, 2, sqrt(colSums(w * X^2)), "/")
  for (family in c("gaussian", "binomial", "poisson")) {
    y <- switch(family, gaussian = eta + rnorm(n),
                binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(eta)))
    null <- stats::glm.fit(cbind(1, x[, 1:2]), y, weights = weights, offset = off,
      family = get(family, envir = asNamespace("stats"))(),
      control = stats::glm.control(epsilon = 1e-12))
    score <- drop(crossprod(X, w * (y - null$fitted.values)))
    for (latent in c(FALSE, TRUE)) {
      groups <- if (latent) list(1:2, 2:4, 4:6, 6:8) else g
      members <- if (latent) groups else split(seq_len(ncol(x)), g)
      head <- max(vapply(2:4, function(j) sqrt(sum(score[members[[j]]]^2)) / gw[j], 0))
      for (design in list(x, methods::as(x, "CsparseMatrix"))) {
        fit <- sparsenal(design, y, family = family, weights = weights, offset = off,
          penalty = "group", groups = groups, group.weights = gw, nlambda = 3L,
          lambda.min.ratio = 0.6)
        expect_equal(fit$lambda[1], head, tolerance = 1e-7)
        expect_true(fit$certified[1])
        expect_lt(max(abs(fit$beta[3:8, 1])), 1e-4)
        expect_lt(max(abs(predict(fit, design, newoffset = off, type = "link")[, 1] -
                            null$linear.predictors)), 2e-4)
      }
    }
  }
})

test_that("a zero group weight and a positive lasso weight still penalize the group", {
  set.seed(20261231L + 7313L)
  n <- 140L
  x <- matrix(rnorm(n * 6), n)
  y <- 2 * x[, 2] + rnorm(n)
  g <- rep(1:3, each = 2L)
  f <- sparsenal(x, y, penalty = "sgl", groups = g, group.weights = c(0, 1, 1),
                 alpha = 0.25, standardize = FALSE, nlambda = 3L)
  expected <- max(abs(crossprod(x[, 1:2], y - mean(y)))) / n / .25
  expect_equal(f$lambda[1], expected, tolerance = 1e-8)
  expect_lt(max(abs(f$beta[, 1])), 1e-5)
  expect_error(sparsenal(x, y, penalty = "group", groups = g, group.weights = rep(0, 3)),
               "at least one positive group weight")
  fixed <- sparsenal(x, y, penalty = "group", groups = g, group.weights = rep(0, 3),
                     lambda = c(.2, .1))
  ref <- stats::lm.fit(cbind(1, x), y)
  expect_lt(max(abs(predict(fixed, x) - ref$fitted.values)), 2e-4)
})

test_that("Gaussian groups with no penalty can be removed from the initial score", {
  set.seed(20261231L + 7314L)
  n <- 150L
  x <- matrix(rnorm(n * 6), n)
  x[, 4] <- .8 * x[, 1] + x[, 4]
  y <- .7 * x[, 1] + .4 * x[, 5] + rnorm(n)
  g <- rep(1:3, each = 2L)
  gw <- c(0, 1, 1.3)
  null <- stats::lm.fit(cbind(1, x[, 1:2]), y)
  for (pen in c("group", "groupmcp", "grouptwin.b")) {
    fit <- function(y) sparsenal(x, y, groups = g, group.weights = gw,
      penalty = pen, nlambda = 3L, lambda.min.ratio = 0.6)
    f <- fit(y)
    h <- fit(null$residuals)
    expect_equal(f$lambda, h$lambda, tolerance = 1e-7)
    expect_lt(max(abs(f$beta[3:6, 1])), 1e-4)
  }
})


test_that("the free set respects overlapping membership and a vanishing initial score", {
  colmap <- c(0L, 1L, 1L, 2L, 3L)
  g <- c(0L, 0L, 1L, 1L, 1L)
  expect_identical(.sgl_free_columns(4, g, c(0, 1), 0, colmap),
                   c(TRUE, TRUE, FALSE, FALSE))
  expect_null(.sgl_free_columns(4, g, c(0, 1), .1, colmap))
  expect_error(.sgl_path_start(0), "Supply lambda explicitly")
})
