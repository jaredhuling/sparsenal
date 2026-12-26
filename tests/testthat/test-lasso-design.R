# Gaussian lasso on a dense design read in place (R/lasso-design.R,
# inst/include/lasso_block_path.h).

# Largest violation of the optimality conditions, computed from the original
# data, relative to the largest correlation with the response.
lasso_violation <- function(x, y, fit, w = rep(1, nrow(x)), standardize = TRUE) {
  w <- w / sum(w)
  center <- colSums(w * x)
  z <- sweep(x, 2, center)
  s <- if (standardize) sqrt(colSums(w * z^2)) else rep(1, ncol(x))
  s[s < 1e-10 * pmax(1, abs(center))] <- Inf
  worst <- 0
  for (k in seq_along(fit$lambda)) {
    b <- as.numeric(fit$beta[, k])
    r <- y - fit$a0[k] - as.numeric(x %*% b)
    g <- colSums(w * r * z) / s
    v <- ifelse(b != 0, abs(g - fit$lambda[k] * sign(b)), pmax(0, abs(g) - fit$lambda[k]))
    worst <- max(worst, v, abs(sum(w * r)))
  }
  worst / fit$lambda[1]
}

old_engine <- function(expr) withr::with_envvar(c(SSNAL_LASSO_DESIGN = "0"), expr)

lasso_data <- function(n, p, seed, noise = 1) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  list(x = x, y = as.numeric(x[, 1:5] %*% c(2, -1.5, 1, -1, 0.5)) + noise * rnorm(n))
}

test_that("fits satisfy the optimality conditions of the original problem", {
  for (dims in list(c(150, 40), c(100, 100), c(60, 300))) {
    d <- lasso_data(dims[1], dims[2], 20270401 + dims[2])
    fit <- sparsenal(d$x, d$y, nlambda = 40)
    expect_true(all(fit$certified))
    expect_lt(lasso_violation(d$x, d$y, fit), 1e-9)
    w <- rexp(dims[1]) * rbinom(dims[1], 1, 0.8)
    fit <- sparsenal(d$x, d$y, weights = w, nlambda = 40)
    expect_true(all(fit$certified))
    expect_lt(lasso_violation(d$x, d$y, fit, w), 1e-9)
    x <- d$x %*% diag(exp(rnorm(dims[2], 0, 0.5)))
    fit <- sparsenal(x, d$y, standardize = FALSE, nlambda = 40)
    expect_true(all(fit$certified))
    expect_lt(lasso_violation(x, d$y, fit, standardize = FALSE), 1e-9)
  }
})

test_that("the earlier engine gives the same path", {
  for (dims in list(c(150, 40), c(60, 300))) {
    d <- lasso_data(dims[1], dims[2], 20270411 + dims[2])
    new <- sparsenal(d$x, d$y, nlambda = 30, tol = 1e-9)
    old <- old_engine(sparsenal(d$x, d$y, nlambda = 30, tol = 1e-9))
    expect_equal(new$lambda, old$lambda, tolerance = 1e-12)
    expect_equal(as.matrix(new$beta), as.matrix(old$beta), tolerance = 1e-6)
    expect_equal(new$a0, old$a0, tolerance = 1e-6)
  }
})

test_that("constant, duplicated and nearly duplicated columns are solved", {
  d <- lasso_data(60, 200, 20270421)
  x <- d$x
  x[, 3] <- 2
  x[, 7] <- x[, 1]
  x[, 2] <- x[, 8] + 1e-7 * x[, 9]
  y <- as.numeric(x[, c(1, 8, 9)] %*% c(2, -1.5, 1)) + 0.5 * rnorm(60)
  fit <- sparsenal(x, y, nlambda = 40)
  expect_true(all(fit$certified))
  expect_lt(lasso_violation(x, y, fit), 1e-8)
  expect_true(all(fit$beta[3, ] == 0))
})

test_that("paths that select nearly as many predictors as rows are certified", {
  d <- lasso_data(80, 90, 20270431, noise = 2)
  full <- sparsenal(d$x, d$y)
  grid <- full$lambda[1] * 10^seq(0, -4, length.out = 60)
  fit <- sparsenal(d$x, d$y, lambda = grid)
  expect_length(fit$lambda, 60)
  expect_true(all(fit$certified))
  expect_lte(max(colSums(as.matrix(fit$beta) != 0)), 79)
  expect_gt(max(colSums(as.matrix(fit$beta) != 0)), 70)
  expect_lt(lasso_violation(d$x, d$y, fit), 1e-9)
})

test_that("large column means use a standardized copy", {
  d <- lasso_data(80, 30, 20270441)
  x <- d$x
  x[, 4] <- x[, 4] + 1e7
  expect_null(sparsenal:::.lasso_design(x, d$y))
  fit <- sparsenal(x, d$y, nlambda = 20)
  shifted <- sparsenal(d$x, d$y, lambda = fit$lambda)
  expect_true(all(fit$certified))
  expect_equal(as.matrix(fit$beta), as.matrix(shifted$beta), tolerance = 1e-5)
})

test_that("cross-validation folds equal fits to the training rows", {
  for (dims in list(c(200, 30), c(60, 150))) for (weighted in c(FALSE, TRUE)) {
    d <- lasso_data(dims[1], dims[2], 20270451 + dims[2])
    foldid <- rep(1:5, length.out = dims[1])
    w <- if (weighted) runif(dims[1], 0.5, 2)
    args <- list(x = d$x, y = d$y, foldid = foldid, nlambda = 25, weights = w)
    cv <- do.call(cv.sparsenal, c(args, threads = 1))
    loss <- mass <- NULL
    for (k in 1:5) {
      train <- foldid != k
      fit <- sparsenal(d$x[train, ], d$y[train], weights = w[train], lambda = cv$lambda)
      e <- (d$y[!train] - predict(fit, d$x[!train, ]))^2
      wk <- if (weighted) w[!train] else rep(1, sum(!train))
      loss <- cbind(loss, colSums(wk * e) / sum(wk))
      mass <- c(mass, sum(wk))
    }
    expect_equal(cv$cvm, as.numeric(loss %*% mass) / sum(mass), tolerance = 1e-8)
    expect_equal(do.call(cv.sparsenal, c(args, threads = 2))$cvm, cv$cvm, tolerance = 0)
  }
})

test_that("folds use the cross-products of all rows when many predictors are selected", {
  set.seed(20270461)
  n <- 240; p <- 24
  x <- matrix(rnorm(n * p), n) %*% diag(10^runif(p, -3, 3)) + 5
  y <- as.numeric(scale(x) %*% rnorm(p)) + rnorm(n)
  w <- rexp(n)
  foldid <- rep(1:4, length.out = n)
  full <- sparsenal(x, y, weights = w)
  shared <- sparsenal:::.lasso_cv_cross(full, x, w, "lasso")
  expect_false(is.null(shared))
  m <- cov.wt(x, w / sum(w), method = "ML")
  low <- lower.tri(shared$cross$cross, diag = TRUE)
  expect_equal(shared$cross$cross[low] / sum(w), m$cov[low], tolerance = 1e-12)
  for (weights in list(NULL, w)) {
    with <- cv.sparsenal(x, y, weights = weights, foldid = foldid)
    without <- withr::with_envvar(c(SSNAL_LASSO_CV_GRAM = "0"),
                                  cv.sparsenal(x, y, weights = weights, foldid = foldid))
    expect_equal(with$cvm, without$cvm, tolerance = 1e-9)
    expect_true(all(with$fold_diagnostics$certified))
  }
  expect_null(sparsenal:::.cvt$cross)
})

test_that("a column that is nearly constant in a fold is handled", {
  set.seed(20270471)
  n <- 100; p <- 10
  x <- matrix(rnorm(n * p), n)
  foldid <- rep(1:5, length.out = n)
  x[, 2] <- ifelse(foldid == 1, rnorm(n), 1e-6 * rnorm(n))
  x[, 5] <- ifelse(foldid == 2, 1, 0)
  y <- as.numeric(x[, c(1, 3)] %*% c(1, -1)) + rnorm(n)
  with <- cv.sparsenal(x, y, foldid = foldid)
  without <- withr::with_envvar(c(SSNAL_LASSO_CV_GRAM = "0"), cv.sparsenal(x, y, foldid = foldid))
  expect_equal(with$cvm, without$cvm, tolerance = 1e-8)
})

test_that("penalty factors, with unpenalized and excluded predictors, are solved in place", {
  factors <- list(varied = function(p) rep(c(0.5, 1, 2), length.out = p),
                  open = function(p) c(0, 0, 0, rep(1, p - 3)),
                  mixed = function(p) c(0, 0, 0, Inf, Inf, rep(c(1, 3), length.out = p - 5)))
  for (dims in list(c(150, 40), c(60, 300))) for (f in names(factors)) {
    d <- lasso_data(dims[1], dims[2], 20270481 + dims[2])
    pf <- factors[[f]](dims[2])
    args <- list(d$x, d$y, penalty.factor = pf, nlambda = 30, tol = 1e-9, weights = if (f == "open") rexp(dims[1]))
    new <- do.call(sparsenal, args)
    old <- old_engine(do.call(sparsenal, args))
    expect_identical(unique(new$solver_route), "signed-newton")
    expect_true(all(new$certified))
    expect_equal(new$lambda, old$lambda, tolerance = 1e-10)
    expect_equal(as.matrix(new$beta), as.matrix(old$beta), tolerance = 1e-6)
    expect_true(all(new$beta[is.infinite(pf), ] == 0))
    foldid <- rep(1:4, length.out = dims[1])
    cv <- cv.sparsenal(d$x, d$y, penalty.factor = pf, foldid = foldid, nlambda = 20, threads = 1)
    expect_equal(cv.sparsenal(d$x, d$y, penalty.factor = pf, foldid = foldid, nlambda = 20, threads = 2)$cvm, cv$cvm, tolerance = 0)
    expect_equal(old_engine(cv.sparsenal(d$x, d$y, penalty.factor = pf, foldid = foldid, nlambda = 20, tol = 1e-9))$cvm,
                 cv$cvm, tolerance = 1e-5)
  }
})

test_that("duplicated unpenalized predictors are solved", {
  d <- lasso_data(80, 150, 20270491)
  d$x[, 2] <- d$x[, 1]
  fit <- sparsenal(d$x, d$y, penalty.factor = c(0, 0, rep(1, 148)), nlambda = 30)
  expect_true(all(fit$certified))
  # Factors are rescaled to sum to the number of predictors, 150 and 149.
  one <- sparsenal(d$x[, -2], d$y, penalty.factor = c(0, rep(1, 148)), lambda = fit$lambda * 150 / 149)
  expect_equal(unname(fit$deviance), unname(one$deviance), tolerance = 1e-8)
})
