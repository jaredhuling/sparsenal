.robust_lad_case <- function(n = 120, p = 40, shift = 0, seed = 20261028) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  b <- c(1.5, -1, 1, numeric(p - 3))
  y <- 0.5 + drop(x %*% b) + rt(n, 3)
  bad <- sample(n, n %/% 4); y[bad] <- y[bad] + shift
  list(x = x, y = y)
}

.robust_lad_contract <- function(d, D = Matrix::Diagonal(ncol(d$x)), pilot = "lad", y = d$y,
                                 group_spec = NULL) {
  split <- sparsenal:::.robust_make_split(seq_along(y), 3L, 0.5, 10L)
  sparsenal:::.robust_scale_contract(d$x, y, D, seq_along(y), split, 1, 0.01, 1.345,
    10L, 1e-8, TRUE, group_spec = group_spec, pilot = pilot)
}

test_that("the LAD scale pilot is scale equivariant", {
  d <- .robust_lad_case()
  a <- .robust_lad_contract(d)
  b <- .robust_lad_contract(d, y = 7 * d$y)
  expect_identical(a$scale_pilot, "lad")
  expect_equal(b$pivotal_level, a$pivotal_level)
  expect_equal(b$selected_fraction, a$selected_fraction)
  expect_equal(b$scale, 7 * a$scale, tolerance = 1e-5)
})

test_that("one-sided gross outliers inflate the LAD scale far less than the Gaussian scale", {
  d <- .robust_lad_case(shift = 15)
  lad <- .robust_lad_contract(d)
  gauss <- .robust_lad_contract(d, pilot = "gaussian")
  expect_identical(gauss$scale_pilot, "gaussian")
  expect_lt(lad$scale, 0.5 * gauss$scale)
})

test_that("the generic dual norm agrees with the identity route", {
  d <- .robust_lad_case()
  p <- ncol(d$x)
  a <- .robust_lad_contract(d)
  # A permuted identity is not recognized as D = I but defines the same penalty.
  b <- .robust_lad_contract(d, D = Matrix::Diagonal(p)[sample(p), ])
  expect_equal(b$pivotal_level, a$pivotal_level, tolerance = 2e-3)
  expect_equal(b$scale, a$scale, tolerance = 1e-3)
})

test_that("fit_robust uses the LAD pilot by default and keeps the Gaussian pilot on request", {
  d <- .robust_lad_case(n = 80, p = 20, shift = 10)
  split <- sparsenal:::.robust_make_split(seq_along(d$y), 1L, 0.5, 10L)
  legacy <- sparsenal:::.robust_scale_contract(d$x, d$y, Matrix::Diagonal(20), seq_along(d$y),
    split, 1, 0.01, 1.345, 10L, 1e-8, TRUE, pilot = "gaussian")
  f_lad <- fit_robust(d$x, d$y, penalty = "lasso", level = 0.01)
  f_gauss <- fit_robust(d$x, d$y, penalty = "lasso", level = 0.01, scale_pilot = "gaussian")
  expect_identical(f_lad$scale_contract$scale_pilot, "lad")
  expect_equal(f_gauss$scale_contract$scale, legacy$scale, tolerance = 1e-12)
  expect_equal(f_gauss$scale_contract$pilot_beta, legacy$pilot_beta, tolerance = 1e-12)
  expect_identical(f_lad$status, "validated_numerically")
  expect_identical(f_gauss$status, "validated_numerically")
})

test_that("the LAD pilot handles groups and a rank-deficient D", {
  d <- .robust_lad_case(n = 100, p = 30, shift = 12)
  g <- fit_robust(d$x, d$y, penalty = "group", groups = rep(1:10, each = 3), level = 0.01)
  expect_identical(g$scale_contract$scale_pilot, "lad")
  expect_true(is.finite(g$scale_contract$scale))
  f <- fit_robust(d$x, d$y, penalty = "genlasso", D = fusion_matrix_1d(30), level = 0.01)
  expect_identical(f$scale_contract$scale_pilot, "lad")
  expect_true(is.finite(f$scale_contract$scale) && f$scale_contract$scale > 0)
})

test_that("the scale pilot level is invariant to reversal of chain contrasts", {
  x <- .robust_lad_case(n = 90, p = 32, seed = 20261230)$x
  D <- fusion_matrix_1d(ncol(x))
  id <- ceiling(seq_len(nrow(D)) / 3)
  groups <- list(id = id, group.weights = sqrt(tabulate(id)))
  for (group in list(NULL, groups)) for (intercept in c(FALSE, TRUE)) {
    level <- function(A) .robust_lad_pivotal_level(x, A, intercept, group, 20261230, draws = 40L)
    expect_equal(level(D), level(-D), tolerance = 1e-9)
  }
})
