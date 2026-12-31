test_that("mixed formulas and direct overlapping groups retain the free predictor", {
  set.seed(1226219431L)
  n <- 168L
  X <- matrix(rnorm(n * 12), n)
  colnames(X) <- letters[1:12]
  u <- X[, 2]
  X[, 2] <- X[, 1] + 1e-8 * u
  h <- (X[, 2] - X[, 1]) / 1e-8
  y <- 0.32 * u + 0.24 * X[, 5] - 0.28 * X[, 6] + rnorm(n)
  off <- rnorm(n, sd = 0.2)
  w <- sample(1:3, n, TRUE)
  dat <- data.frame(y, X, site = factor(rep(1:6, length.out = n)))
  for (pen in c("lasso", "mcp")) {
    f <- suppressMessages(sparsenal(y ~ a + b + group(c, d, e, f) +
      fuse(site) + lasso(j, k, l), data = dat, penalty = pen, weights = w,
      offset = off, lambda = c(0.22, 0.06), other = "unpenalized"))
    expect_true(all(f$certified))
    r <- y - predict(f, newdata = dat, type = "link", newoffset = off)
    expect_equal(as.numeric(f$loss), as.numeric(colSums(w * r^2) / (2 * sum(w))),
                 tolerance = 1e-9)
    gain <- colSums(w * h * r)^2 / (2 * sum(w * h^2) * sum(w))
    expect_lt(max(gain), 1e-7)
  }
  time <- rexp(n, exp(0.6 * h + 0.3 * X[, 6]))
  status <- rbinom(n, 1, 0.82)
  i <- order(time, decreasing = TRUE)
  f <- sparsenal(X, cbind(time, status), family = "cox", weights = w,
    offset = off, lambda = c(0.22, 0.06), penalty = "group",
    groups = list(3:7, 6:12, 9:12), overlap = "direct")
  expect_true(all(f$certified))
  E <- predict(f, X, type = "link", newoffset = off)
  for (j in seq_len(ncol(E))) {
    partial <- function(step) {
      z <- (E[, j] + step * h)[i]
      sum(w[i] * status[i] * (log(cumsum(w[i] * exp(z))) - z)) / sum(w)
    }
    expect_lt(partial(0) - optimize(partial, c(-2, 2), tol = 1e-10)$objective, 1e-7)
  }
})

test_that("weighted multivariate and Huber fits check the returned coefficients", {
  set.seed(20261230L + 1604L)
  n <- 120L
  X <- matrix(rnorm(n * 8), n)
  X[, 2] <- X[, 1] + 1e-7 * X[, 2]
  h <- (X[, 2] - X[, 1]) / 1e-7
  w <- rep(1:3, length.out = n)
  y <- h / 2 + X[, 7] / 3 + rnorm(n)
  Y <- cbind(y, y + rnorm(n))
  m <- sparsenal(X, Y, family = "mgaussian", weights = w,
    penalty.factor = c(0, 0, rep(1, 6)), lambda = c(0.15, 0.03))
  expect_true(all(m$certified))
  P <- predict(m, X)
  for (j in seq_along(m$lambda)) {
    g <- colSums(w * h * (Y - P[, , j]))
    expect_lt(sum(g^2) / (2 * sum(w * h^2) * sum(w)), 1e-7)
  }
  f <- fit_robust(X, y, weights = w, groups = rep(1:4, each = 2),
    group.weights = c(0, 1, 1, 1), penalty = "group", lambda = 6, delta = 1.35)
  expect_true(isTRUE(f$audit$valid))
  r <- y - as.numeric(predict(f, X))
  expect_equal(as.numeric(f$residual), r, tolerance = 1e-9)
  H <- function(step) {
    a <- abs(r - step * h)
    sum(w * ifelse(a <= 1.35, a^2 / 2, 1.35 * (a - 1.35 / 2)))
  }
  expect_lt(H(0) - optimize(H, c(-1, 1), tol = 1e-10)$objective, 1e-6)
})

test_that("weighted CV scores use the recovered training fit on held out rows", {
  set.seed(20261230L + 1605L)
  n <- 120L
  X <- matrix(rnorm(n * 8), n)
  y <- rpois(n, exp(X[, 2] / 3))
  X[, 2] <- X[, 1] + 1e-9 * X[, 2]
  w <- sample(1:3, n, TRUE)
  off <- runif(n, -0.1, 0.1)
  fold <- rep(1:3, n / 3)
  pf <- c(0, 0, rep(1, 6))
  grid <- c(0.15, 0.05)
  cv <- cv.sparsenal(X, y, family = "poisson", foldid = fold, penalty.factor = pf,
                     weights = w, offset = off, lambda = grid)
  loss <- numeric(2)
  for (k in 1:3) {
    i <- which(fold == k)
    f <- sparsenal(X[-i, ], y[-i], family = "poisson", weights = w[-i],
                   offset = off[-i], penalty.factor = pf, lambda = grid)
    eta <- predict(f, X[i, ], type = "link", newoffset = off[i])
    for (j in 1:2) loss[j] <- loss[j] + sum(poisson()$dev.resids(y[i], exp(eta[, j]), w[i]))
  }
  expect_equal(as.numeric(cv$cvm), loss / sum(w), tolerance = 1e-9)
})
