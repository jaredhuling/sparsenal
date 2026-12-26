# The Gaussian lasso on a sparse matrix: the active-set solver of
# lasso_block_path.h, with coordinate descent on stretches of the path where it
# is estimated to be cheaper (src/gaussian_paths.cpp). SSNAL_LASSO_DESIGN=0
# restores the earlier solvers.

# Largest violation of the optimality conditions, relative to lambda_max,
# computed from the raw data.
raw_kkt <- function(f, x, y, w = rep(1, nrow(x)), pf = rep(1, ncol(x)), std = TRUE) {
  X <- as.matrix(x); w <- w / sum(w)
  X <- sweep(X, 2, colSums(w * X)); s <- if (std) sqrt(colSums(w * X^2)) else rep(1, ncol(X))
  constant <- s < 1e-12; s[constant] <- 1
  fin <- is.finite(pf); scaled <- pf; scaled[fin] <- pf[fin] * sum(fin) / sum(pf[fin])
  worst <- vapply(seq_along(f$lambda), function(k) {
    b <- f$beta[, k]
    r <- y - f$a0[k] - as.numeric(x %*% b)
    g <- colSums(X * w * r) / s; l <- f$lambda[k] * scaled
    v <- ifelse(b != 0, abs(g - l * sign(b)), pmax(abs(g) - l, 0))
    max(v[fin & !constant], abs(sum(w * r)), abs(b[!fin]))
  }, 0)
  max(worst) / f$lambda[1L]
}
sparse_problem <- function(label, n, p, density = 0.05) {
  set.seed(sum(utf8ToInt(label)))
  x <- methods::as(Matrix::rsparsematrix(n, p, density, rand.x = function(k) sample(1:3, k, TRUE)), "CsparseMatrix")
  x[, 3] <- x[, 2]; x[, 5] <- 0; x[, 6] <- 7                 # a repeated and two constant columns
  x <- methods::as(x, "CsparseMatrix")
  list(x = x, y = as.numeric(x[, 1:8] %*% c(1, -1, 1, 0, 0, 0, 1, 2)) + 2 * rnorm(n))
}
earlier <- function(expr) withr::with_envvar(c(SSNAL_LASSO_DESIGN = "0"), expr)

test_that("a sparse lasso path satisfies the optimality conditions of the raw data", {
  for (shape in list(c(300, 150), c(150, 400))) {
    d <- sparse_problem("sparse-active-set", shape[1], shape[2]); n <- shape[1]; p <- shape[2]
    set.seed(sum(utf8ToInt("sparse-active-set-weights")))
    w <- rexp(n) + 0.05; pf <- runif(p, 0.3, 3); pf[9] <- Inf; free <- rep(1, p); free[c(1, 20)] <- 0
    for (std in c(TRUE, FALSE)) for (case in list(list(), list(weights = w), list(penalty.factor = pf), list(penalty.factor = free))) {
      f <- do.call(sparsenal, c(list(d$x, d$y, nlambda = 40, standardize = std), case))
      expect_true(all(f$certified))
      expect_true(all(grepl("signed-newton|coordinate-descent", f$solver_route)))
      expect_lt(raw_kkt(f, d$x, d$y, case$weights %||% rep(1, n), case$penalty.factor %||% rep(1, p), std), 1e-6)
    }
  }
})

test_that("the sparse path agrees with the dense path and with the earlier solvers", {
  d <- sparse_problem("sparse-active-set-dense", 200, 300)
  f <- sparsenal(d$x, d$y); g <- sparsenal(as.matrix(d$x), d$y); h <- earlier(sparsenal(d$x, d$y))
  expect_equal(f$lambda, g$lambda, tolerance = 1e-10)
  expect_equal(f$lambda, h$lambda, tolerance = 1e-10)
  expect_equal(f$objective, g$objective, tolerance = 1e-9)
  expect_equal(f$objective, h$objective, tolerance = 1e-7)
  expect_true(any(grepl("signed-newton", f$solver_route)))
  expect_false(any(grepl("signed-newton", h$solver_route)))
})

test_that("the path is continued across changes of solver", {
  skip_on_cran()
  # Nearly orthogonal columns with many selected predictors: coordinate descent
  # is the cheaper solver for the second part of this path.
  set.seed(sum(utf8ToInt("sparse-active-set-switch")))
  x <- methods::as(Matrix::rsparsematrix(5000, 800, 0.01), "CsparseMatrix")
  y <- as.numeric(x[, 1:20] %*% rep(c(1, -1), 10)); y <- y + rnorm(5000) * sd(y)
  f <- sparsenal(x, y)
  expect_true(any(grepl("signed-newton", f$solver_route)) && any(grepl("coordinate-descent", f$solver_route)))
  expect_true(all(f$certified))
  expect_lt(raw_kkt(f, x, y), 1e-6)
  h <- earlier(sparsenal(x, y))
  expect_equal(length(f$lambda), length(h$lambda))
  expect_equal(f$objective, h$objective, tolerance = 1e-9)
})

test_that("cross-validation uses the sparse path in serial and in threads", {
  d <- sparse_problem("sparse-active-set-cv", 200, 120)
  id <- rep(1:5, length.out = 200)
  a <- cv.sparsenal(d$x, d$y, foldid = id, nlambda = 30, threads = 1)
  b <- cv.sparsenal(d$x, d$y, foldid = id, nlambda = 30, threads = 2)
  h <- earlier(cv.sparsenal(d$x, d$y, foldid = id, nlambda = 30))
  expect_equal(a$cvm, b$cvm, tolerance = 1e-10)
  expect_equal(a$cvm, h$cvm, tolerance = 1e-5)
})
