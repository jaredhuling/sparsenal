# A long-tailed (strongly skewed) predictor crowds the quantile knots into a
# small part of its normalized range, and ties or a point mass make this
# worse. The fixture has both. The whitened spline basis then misses the block
# solver's orthonormality requirement, which used to end the whole fit
# ("Basis blocks fail the orthonormality requirement") or silently drop a
# capacity. The basis now falls back to the largest knot count that meets the
# requirement and the fit records and reports the reduction.

tied_tail_predictor <- function(n = 90L) {
  sparsenal:::.sam_local_seed(1801L, function() {
    x <- c(rep(0, round(n / 4)), round(exp(3 * rnorm(n - round(n / 4))), 3))
    sample(x)
  })
}

test_that("a tied long-tailed predictor gets an orthonormal reduced basis", {
  x <- tied_tail_predictor()
  for (k in c(3L, 7L)) {
    b <- sparsenal:::.additive_basis(x, NULL, k)
    a <- b$Z * sqrt(b$weights)
    expect_lte(max(abs(crossprod(a) - diag(ncol(a)))), 1e-7)
    expect_identical(b$interior_requested, k)
    expect_lt(b$interior_used, k)
    expect_true(isTRUE(b$basis_reduction$reduced))
    expect_identical(b$basis_reduction$interior_used, b$interior_used)
    # The reduced basis is an ordinary natural spline basis: prediction at the
    # training rows reproduces it.
    expect_equal(unname(sparsenal:::.additive_basis_predict(b, x)), unname(b$Z),
                 tolerance = 1e-10)
  }
})

test_that("a basis that meets the requirement is the requested basis, unchanged", {
  # A continuous predictor, and tied predictors with a short tail (integer
  # ages; half zeros), which already met the requirement before the fallback.
  xs <- list(uniform = sparsenal:::.sam_local_seed(1802L, function() runif(90L)),
             age = sparsenal:::.sam_local_seed(1806L, function() sample(20:80, 90L, TRUE)),
             zeros = sparsenal:::.sam_local_seed(1807L, function() c(rep(0, 45L), runif(45L))))
  for (x in xs) for (k in c(3L, 7L)) {
    b <- sparsenal:::.additive_basis(x, NULL, k)
    expect_null(b$basis_reduction)
    expect_identical(b, sparsenal:::.additive_basis_fixed(x, NULL, k))
  }
})

test_that("fit_additive fits with a tied long-tailed predictor and names it", {
  x <- tied_tail_predictor()
  d <- data.frame(x = x, z = sparsenal:::.sam_local_seed(1803L, function() runif(90L)))
  d$y <- sparsenal:::.sam_local_seed(1804L, function() sin(2 * pi * d$z) + rnorm(90L, sd = 0.3))
  expect_warning(
    fit <- fit_additive(y ~ x + z, d, inference = FALSE, interior = c(3L, 7L),
                        lambda_fraction = c(1, 0.2, 0.05), curvature_fraction = c(0, 1)),
    "predictor `x`")
  status <- fit$selection$capacity_status
  expect_identical(status$basis_size, c(3L, 7L))
  expect_identical(status$status, c("eligible", "eligible"))
  expect_true(all(status$evaluated))
  r <- fit$selection$basis_reduction
  expect_true(nrow(r) > 0L)
  expect_true(all(r$predictor == "x"))
  expect_true(all(r$interior_used < r$interior_requested))
  expect_true(all(c(0, 1, 2, 3) %in% r$fold))
  # basis_knots covers every predictor in every sample, reduced or not.
  kn <- fit$selection$basis_knots
  expect_equal(nrow(kn), 2L * 4L * 2L)
  expect_true(all(kn$interior_used[kn$predictor == "x" & kn$reduced] <
                  kn$basis_size[kn$predictor == "x" & kn$reduced]))
  expect_false(any(kn$reduced[kn$predictor == "z"]))
  expect_true(isTRUE(fit$selection$fit$converged))
  expect_lte(fit$selection$fit$audit$fixed_point, 1e-6)
  expect_true(all(vapply(fit$selection$prepared$A, function(a)
    max(abs(crossprod(a) - diag(ncol(a)))), numeric(1)) <= 1e-7))
  dg <- sparsenal_diagnostics(fit)
  expect_identical(attr(dg, "basis_reduction"), r)
  expect_identical(attr(dg, "capacity_status"), status)
})

test_that("basis preparation errors name the predictor", {
  x <- cbind(a = sparsenal:::.sam_local_seed(1805L, function() rnorm(20L)), b = rep(1, 20L))
  expect_error(sparsenal:::.additive_prepare(x, interior = 2L), "predictor `b`")
})

test_that("capacity status separates unfitted capacities from fitted ones with no eligible candidate", {
  z <- list(x = sparsenal:::.sam_local_seed(1808L, function() {
    matrix(rnorm(48), nrow = 24L, dimnames = list(NULL, c("x1", "x2")))
  }), y = sparsenal:::.sam_local_seed(1809L, function() rnorm(24L)))
  d <- data.frame(y = z$y, z$x)
  original_select <- getFromNamespace(".sam_select", "sparsenal")
  testthat::local_mocked_bindings(.sam_select = function(x, u, foldid, penalty, config) {
    # Capacity 0: every candidate is fitted but none can converge.
    # The largest lambda is left out, because its fit is zero and converges at once.
    if (config$interior == 0L) { config$tol <- 1e-16; config$maxit <- 1L; config$lambda_fraction <- c(.5, .2) }
    original_select(x, u, foldid, penalty, config)
  }, .package = "sparsenal")
  expect_warning(f <- fit_additive(y ~ x1 + x2, d, inference = FALSE, interior = c(0, 1),
    foldid = rep(1:2, each = 12L), lambda_fraction = c(1, .2), curvature_fraction = 0, maxit = 300),
    "capacity 0 \\(interior knots\\) was evaluated, but no tuning candidate was eligible")
  st <- f$selection$capacity_status
  expect_identical(st$status, c("no_eligible_candidate", "eligible"))
  expect_identical(st$evaluated, c(TRUE, TRUE))
  expect_identical(st$eligible, c(FALSE, TRUE))
})
