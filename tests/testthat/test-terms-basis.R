# Trends (fuse() with order above 1) are fitted in the coefficients theta = D b.

trend_data <- function(n = 240L, levels = 24L) {
  set.seed(20262711)
  t <- c(seq_len(levels), sample(levels, n - levels, TRUE))
  data.frame(t = t, u = rnorm(n), v = rnorm(n), w = runif(n, 0.4, 2), y = sin(t / 5) + rnorm(n, sd = 0.5))
}

without_basis <- function(code) {
  old <- Sys.getenv("SSNAL_NO_TERMS_BASIS", unset = NA)
  Sys.setenv(SSNAL_NO_TERMS_BASIS = "1")
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_NO_TERMS_BASIS") else Sys.setenv(SSNAL_NO_TERMS_BASIS = old))
  code
}

# Loss (mean) plus penalty of the coefficients of x, from their definition.
objective_by_hand <- function(fit, x, y, w, op) {
  vapply(seq_along(fit$lambda), function(l) {
    b <- as.matrix(fit$beta)[, l]
    r <- as.numeric(op$D %*% b[op$from])
    sum(w * (y - fit$a0[l] - x %*% b)^2) / (2 * sum(w)) + fit$lambda[l] * sum(op$w * sqrt(tapply(r^2, op$id, sum)))
  }, 0)
}

test_that("the new basis reproduces D and the unpenalized directions", {
  d <- trend_data()
  x <- outer(d$t, 1:24, `==`) * 1
  X <- unname(sweep(cbind(x, d$u, d$v), 2L, colMeans(cbind(x, d$u, d$v))))
  D <- Matrix::bdiag(trendfilter_matrix(24, 3)[, -1], Matrix::Diagonal(2))
  X <- X[, -1]
  id <- seq_len(nrow(D)); w <- seq(0.5, 2, length.out = nrow(D))
  b <- .terms_basis(X, D, id, w, NULL, FALSE)
  expect_equal(b$X, X %*% as.matrix(b$T), tolerance = 1e-9)
  # weights and rows are scaled together
  expect_equal(as.matrix(w * (D %*% b$T)), as.matrix(b$w * b$D), tolerance = 1e-8)
  expect_true(all(diff(methods::as(b$D, "RsparseMatrix")@p) == 1L))
  mcp <- .terms_basis(X, D, id, w, NULL, TRUE)
  expect_identical(mcp$w, w)
  expect_equal(as.matrix(D %*% mcp$T), as.matrix(mcp$D), tolerance = 1e-8)
  # nothing to do for differences and single coefficients
  expect_null(.terms_basis(X, Matrix::bdiag(trendfilter_matrix(23, 1), Matrix::Diagonal(2)), 1:24, rep(1, 24), NULL, FALSE)$X)
})

test_that("trends reach the solution of the general solver", {
  d <- trend_data()
  x <- cbind(outer(d$t, 2:24, `==`) * 1, d$u, d$v)
  for (order in 2:3) for (w in list(rep(1, nrow(d)), d$w)) {
    terms <- list(fuse(1:23, reference = TRUE, order = order), group(24:25))
    new <- sparsenal(x, d$y, terms = terms, weights = w, nlambda = 25)
    old <- without_basis(sparsenal(x, d$y, terms = terms, weights = w, lambda = new$lambda))
    expect_true(all(new$certified))
    op <- .terms_setup(terms, "penalized", x, w * nrow(d) / sum(w), TRUE, FALSE)
    a <- objective_by_hand(new, x, d$y, w, op)
    b <- objective_by_hand(old, x, d$y, w, op)
    expect_equal(a, new$objective, tolerance = 1e-8)
    expect_true(all(a <= b * (1 + 1e-9)))
    expect_equal(a, b, tolerance = 1e-5)
  }
})

test_that("cross-validation of trends with one observation per level is complete", {
  skip_on_cran()
  set.seed(20262712)
  d <- data.frame(t = 1:60, y = pmin(1:60, 30) / 10 + rnorm(60, sd = 0.3))
  d$count <- rpois(60, exp(d$y / 2))
  fold <- sample(rep_len(1:5, 60))
  # At the smallest lambda some fitted means of the counts are close to zero.
  complete <- function(cv) all(is.finite(cv$cvm[seq_len(min(length(cv$cvm), which.min(cv$cvm) + 10L))]))
  for (order in 2:3) {
    cv <- cv.sparsenal(y ~ fuse(t, order = order), d, foldid = fold, nlambda = 40)
    expect_true(all(is.finite(cv$cvm)))
    expect_lt(min(cv$cvm), 0.25)
    cv <- suppressWarnings(cv.sparsenal(count ~ fuse(t, order = order), d, family = "poisson", foldid = fold, nlambda = 40))
    expect_true(complete(cv))
  }
})

test_that("trends are certified in folds without observations at some times", {
  skip_if_not_installed("MASS")
  d <- MASS::mcycle
  for (seed in c(20261899, 20263003, 20264025)) {
    set.seed(seed)
    fold <- sample(rep_len(1:10, nrow(d)))
    expect_no_warning(cv <- cv.sparsenal(accel ~ fuse(times, order = 2), data = d, foldid = fold))
    expect_true(all(cv$fold_diagnostics$certified))
    expect_true(all(is.finite(cv$cvm)))
  }
})

test_that("the right inverse of a trend is exact and gives the products with x", {
  set.seed(20270109L)
  for (o in 2:4) for (drop in list(NULL, 1L, 7L)) {
    A <- trendfilter_matrix(40, o); if (!is.null(drop)) A <- A[, -drop]
    X <- matrix(rnorm(25 * ncol(A)), 25); f <- .right_inverse(A); B <- f$B()
    expect_lt(max(abs(A %*% B - diag(nrow(A)))), 1e-7)
    expect_lt(max(abs(A %*% f$N)), 1e-7)
    expect_equal(f$times(X), X %*% B, tolerance = 1e-8)
  }
  expect_null(.right_inverse(rbind(trendfilter_matrix(10, 2), trendfilter_matrix(10, 2)[1, ])))
})

test_that("the noise levels of a trend do not depend on how they are computed", {
  d <- trend_data()
  fit <- function() sparsenal(y ~ fuse(t, order = 2) + u, data = d, nlambda = 4)$term_penalty$w
  expect_equal(fit(), without_basis(fit()), tolerance = 1e-8)
})
