test_that("predict.sparsenal applies newoffset on link and response scales", {
  set.seed(1301)
  n <- 100
  x <- matrix(rnorm(n * 4), n, 4)
  off <- seq(-0.8, 0.8, length.out = n)
  y <- rpois(n, exp(0.2 + 0.5 * x[, 1] + off))
  fit <- sparsenal(x, y, family = "poisson", lambda = c(0.1, 0.03),
                   offset = off)

  expected <- sweep(x %*% fit$beta, 2, fit$a0, "+") + off
  expect_equal(predict(fit, x, type = "link", newoffset = off), expected,
               tolerance = 1e-12)
  expect_equal(predict(fit, x, type = "response", newoffset = off),
               exp(expected), tolerance = 1e-12)
  expect_error(predict(fit, x, newoffset = off[-1]), "newoffset.*length")
})

test_that("cv_measure uses held-out prior weights for every measure", {
  y <- c(0, 1, 0, 1)
  mu <- cbind(c(0.1, 0.6, 0.8, 0.9), c(0.4, 0.3, 0.2, 0.7))
  w <- c(1, 2, 7, 3)
  wm <- function(z) colSums(w * z) / sum(w)

  expect_equal(sparsenal:::cv_measure(y, mu, "binomial", "mse", w),
               wm((y - mu)^2))
  expect_equal(sparsenal:::cv_measure(y, mu, "binomial", "mae", w),
               wm(abs(y - mu)))
  expect_equal(sparsenal:::cv_measure(y, mu, "binomial", "class", w),
               wm((mu > 0.5) != y))
  expect_equal(sparsenal:::cv_measure(y, mu, "binomial", "auc", w),
               vapply(seq_len(ncol(mu)),
                      function(j) sparsenal:::.cv_auc(y, mu[, j], w),
                      numeric(1)))
})

test_that("exact CV scores held-out offsets and weights", {
  set.seed(1302)
  n <- 90
  p <- 6
  x <- matrix(rnorm(n * p), n, p)
  off <- rep(c(-1, 0.2, 0.9), length.out = n)
  w <- rep(c(0.2, 1, 5), length.out = n)
  y <- rpois(n, exp(0.1 + 0.45 * x[, 1] - 0.3 * x[, 2] + off))
  foldid <- rep(1:3, each = n / 3)
  lambda <- c(0.12, 0.05, 0.02)

  cv <- cv.sparsenal(
    x, y, family = "poisson", lambda = lambda, foldid = foldid,
    weights = w, offset = off, type.measure = "deviance", parallel = FALSE
  )

  reference <- vapply(1:3, function(k) {
    train <- foldid != k
    fit <- sparsenal(
      x[train, , drop = FALSE], y[train], family = "poisson",
      lambda = lambda, weights = w[train], offset = off[train]
    )
    mu <- predict(fit, x[!train, , drop = FALSE], type = "response",
                  newoffset = off[!train])
    sparsenal:::cv_measure(y[!train], mu, "poisson", "deviance", w[!train])
  }, numeric(length(lambda)))

  expect_equal(cv$cvm, rowMeans(reference), tolerance = 1e-10)
})
