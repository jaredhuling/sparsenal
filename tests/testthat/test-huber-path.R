# Working-set Newton path for Huber fits with separable penalties
# (inst/include/huber_path.h) and the products shared along a path.
path_problem <- function(n, p, seed, copies = FALSE) {
  withr::local_seed(seed)
  x <- matrix(rnorm(n * p), n); if (copies) x[, 3] <- x[, 1]
  x <- sweep(x, 2, rep_len(c(0.2, 1, 5), p), "*")
  list(x = x, y = as.numeric(x[, 1:5] %*% c(2, -1, 0.3, 1, -1)) + rt(n, 2), w = sample(c(0, 0.5, 1, 2), n, TRUE))
}

test_that("the points satisfy the optimality conditions", {
  for (case in list(c(120, 30, 1.35), c(80, 300, 1.35), c(80, 300, 0.05), c(200, 40, 5))) {
    d <- path_problem(case[1], case[2], 20270101 + sum(case[1:2])); n <- case[1]; p <- case[2]
    X <- cbind(1, d$x); sw <- sqrt(d$w[d$w > 0]); X <- X[d$w > 0, ] * sw; y <- d$y[d$w > 0] * sw; delta <- case[3] * sw
    lam <- max(abs(crossprod(X[, -1], pmax(-delta, pmin(delta, y - median(y)))))) * 10^seq(0, -1.5, length.out = 12)
    o <- sparsenal:::.robust_separable_path_cpp(X, y, delta, c(0, rep(1, p)), lam, c(median(d$y), numeric(p)), 2 * lam[1], 1e-9, 200L)
    expect_identical(o$points, 12L)
    for (l in seq_len(o$points)) {
      b <- o$beta[, l]; g <- as.numeric(crossprod(X, pmax(-delta, pmin(delta, y - as.numeric(X %*% b))))); mu <- c(0, rep(lam[l], p))
      expect_lt(max(ifelse(b != 0, abs(g - mu * sign(b)), pmax(0, abs(g) - mu))), 1e-8 * lam[l])
    }
  }
})

test_that("fit_robust() has the same solutions with and without the path", {
  for (penalty in c("lasso", "genlasso")) for (weighted in c(FALSE, TRUE)) for (intercept in c(TRUE, FALSE)) {
    d <- path_problem(150, 40, 20270201, copies = penalty == "lasso")
    args <- list(d$x, d$y, penalty = penalty, lambda = 60 * 10^seq(0, -2, length.out = 10), delta = 1, intercept = intercept,
                 weights = if (weighted) d$w else rep(1, 150))
    if (penalty == "genlasso") args$D <- fusion_matrix_1d(40)
    new <- do.call(fit_robust, args)
    old <- withr::with_envvar(c(SSNAL_ROBUST_PATH = "0"), do.call(fit_robust, args))
    expect_true(all(new$status == "validated_numerically"))
    expect_equal(new$objective, old$objective, tolerance = 1e-9)
    if (penalty == "genlasso") expect_equal(new$beta, old$beta, tolerance = 1e-5)
  }
})

test_that("products are reused only for the same matrix and vector", {
  X <- Matrix::Matrix(matrix(as.numeric(1:12), 4), sparse = TRUE); Z <- X; Z[1, 1] <- 7
  old <- sparsenal:::.robust_memo_begin(list(X = X)); on.exit(sparsenal:::.robust_memo_end(old))
  b <- c(1, 0, 2); s <- c(1, 2, 0, -1)
  for (i in 1:2) {
    expect_equal(sparsenal:::.robust_xb(X, b), as.numeric(X %*% b))
    expect_equal(sparsenal:::.robust_xb(X, b + i), as.numeric(X %*% (b + i)))
    expect_equal(sparsenal:::.robust_xb(Z, b), as.numeric(Z %*% b))
    expect_equal(sparsenal:::.robust_xs(X, s), as.numeric(Matrix::crossprod(X, s)))
    expect_equal(sparsenal:::.robust_xs(Z, s), as.numeric(Matrix::crossprod(Z, s)))
  }
  sparsenal:::.robust_memo_end(old)
  expect_null(sparsenal:::.robust_memo$path)
})
