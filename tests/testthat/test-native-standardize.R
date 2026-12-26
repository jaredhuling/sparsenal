# One-pass native standardization and finiteness check (src/utilities.cpp).
# Without weights the native pass performs the
# operations of the R reference in the same order, so it is bit-identical;
# with weights the weighted sums are accumulated differently (long double
# against BLAS) and agree to rounding. SSNAL_NATIVE_STANDARDIZE=0 restores
# the R arithmetic.

ns_ref <- function(expr) withr::with_envvar(c(SSNAL_NATIVE_STANDARDIZE = "0"), expr)

ns_design <- function(n = 157, p = 23, seed = 20261120) {
  set.seed(seed)
  x <- matrix(rnorm(n * p, mean = 3, sd = 2), n, p)
  x[, 5] <- 7            # a constant column (scale guarded to 1)
  x[, 9] <- x[, 9] * 1e6
  list(x = x, y = rnorm(n, 10), w = runif(n, 0.2, 2))
}

ns_rel <- function(a, b) max(abs(a - b) / pmax(abs(b), 1e-300))

test_that("standardize_inputs matches the R reference", {
  d <- ns_design()
  for (st in c(TRUE, FALSE)) {
    a <- sparsenal:::standardize_inputs(d$x, d$y, st)
    b <- ns_ref(sparsenal:::standardize_inputs(d$x, d$y, st))
    expect_identical(a, b)
    a <- sparsenal:::standardize_inputs(d$x, d$y, st, d$w)
    b <- ns_ref(sparsenal:::standardize_inputs(d$x, d$y, st, d$w))
    expect_identical(names(a), names(b))
    expect_lt(ns_rel(a$center, b$center), 1e-14)
    expect_lt(ns_rel(a$scale, b$scale), 1e-14)
    expect_lt(max(abs(a$Xs - b$Xs)) / max(abs(b$Xs)), 1e-14)
    expect_identical(a$yc, b$yc)
  }
})

test_that("the Gaussian engine design is formed in the same pass", {
  d <- ns_design(); n <- nrow(d$x)
  for (st in c(TRUE, FALSE)) {
    a <- sparsenal:::.gaussian_standardize(d$x, d$y, st, design = TRUE)
    b <- ns_ref(sparsenal:::.gaussian_standardize(d$x, d$y, st))
    expect_identical(a$A, b$Xs / sqrt(n))
    expect_identical(a$center, b$center); expect_identical(a$scale, b$scale)
    expect_identical(a$yc, b$yc)
    rw <- d$w * n / sum(d$w)
    a <- sparsenal:::.gaussian_standardize(d$x, d$y, st, rw, design = TRUE)
    b <- ns_ref(sparsenal:::.gaussian_standardize(d$x, d$y, st, rw))
    expect_lt(max(abs(a$A - b$Xs / sqrt(n))) / max(abs(b$Xs / sqrt(n))), 1e-14)
    expect_lt(ns_rel(a$center, b$center), 1e-14)
    expect_lt(max(abs(a$yc - b$yc)) / max(abs(b$yc)), 1e-14)
    expect_identical(a$row_sqrt, b$row_sqrt)
  }
})

test_that("fits are unchanged by the native standardization", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  d <- ns_design(n = 300, p = 40)
  d$x[, 5] <- rnorm(300)
  y <- drop(d$x[, 1:4] %*% c(1, -1, 0.5, 0.2)) + rnorm(300)
  a <- sparsenal(d$x, y); b <- ns_ref(sparsenal(d$x, y))
  expect_equal(a$beta, b$beta, tolerance = 1e-10); expect_equal(a$a0, b$a0, tolerance = 1e-10)
  a <- sparsenal(d$x, y, penalty = "mcp"); b <- ns_ref(sparsenal(d$x, y, penalty = "mcp"))
  expect_equal(a$beta, b$beta, tolerance = 1e-10)
  yb <- rbinom(300, 1, 0.5)
  a <- sparsenal(d$x, yb, family = "binomial", nlambda = 20)
  b <- ns_ref(sparsenal(d$x, yb, family = "binomial", nlambda = 20))
  expect_equal(a$beta, b$beta, tolerance = 1e-10)
})

test_that("the design check gives the same errors", {
  msg <- "x must contain only finite, non-missing values."
  x <- matrix(rnorm(60), 20, 3)
  for (v in list(NA_real_, NaN, Inf, -Inf)) {
    xb <- x; xb[7, 2] <- v
    expect_error(sparsenal:::.validate_x(xb), msg, fixed = TRUE)
    expect_error(ns_ref(sparsenal:::.validate_x(xb)), msg, fixed = TRUE)
    expect_error(sparsenal(xb, rnorm(20)), msg, fixed = TRUE)
  }
  xi <- matrix(1:60, 20, 3); xi[3, 1] <- NA_integer_
  expect_error(sparsenal:::.validate_x(xi), msg, fixed = TRUE)
  df <- as.data.frame(x); df[2, 3] <- NA
  expect_error(sparsenal:::.validate_x(df), msg, fixed = TRUE)
  xl <- matrix(rnorm(70000), 35000, 2); xl[34999, 2] <- Inf   # past the first block
  expect_error(sparsenal:::.validate_x(xl), msg, fixed = TRUE)
  ok <- sparsenal:::.validate_x(matrix(1:60, 20, 3))
  expect_identical(storage.mode(ok), "double")
  expect_identical(sparsenal:::.validate_x(x), x)
  expect_error(sparsenal:::.validate_x(matrix(letters[1:6], 3)), "x must be numeric")
})

test_that("names match the R reference for a named design", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  d <- ns_design(n = 120, p = 9)
  dimnames(d$x) <- list(paste0("r", seq_len(nrow(d$x))), paste0("v", seq_len(ncol(d$x))))
  names(d$y) <- rownames(d$x)
  for (st in c(TRUE, FALSE)) {
    expect_identical(sparsenal:::standardize_inputs(d$x, d$y, st),
                     ns_ref(sparsenal:::standardize_inputs(d$x, d$y, st)))
    expect_identical(sparsenal:::.gaussian_standardize(d$x, d$y, st),
                     ns_ref(sparsenal:::.gaussian_standardize(d$x, d$y, st)))
    expect_identical(sparsenal:::.gaussian_standardize(d$x, d$y, st, design = TRUE),
                     ns_ref(sparsenal:::.gaussian_standardize(d$x, d$y, st, design = TRUE)))
    a <- sparsenal:::standardize_inputs(d$x, d$y, st, d$w)
    b <- ns_ref(sparsenal:::standardize_inputs(d$x, d$y, st, d$w))
    expect_identical(lapply(a, names), lapply(b, names))
    expect_identical(dimnames(a$Xs), dimnames(b$Xs))
  }
  xs <- d$x; xs[, 5] <- rnorm(nrow(xs))
  yy <- drop(xs[, 1:3] %*% c(1, -1, 0.5)) + rnorm(nrow(xs))
  a <- sparsenal(xs, yy); b <- ns_ref(sparsenal(xs, yy))
  expect_identical(a$fit_spec$center, b$fit_spec$center)
  expect_identical(a$fit_spec$scale, b$fit_spec$scale)
  expect_identical(a$beta, b$beta)
})

# With weights the weighted sums are accumulated in another order, so the
# design differs by rounding, and the solver can return other points within
# the certified accuracy (as it does for any rounding-level change of the
# design); which points are certified must not change.
test_that("weighted fits certify the same points as the R reference", {
  set.seed(20261121)
  n <- 300; p <- 40
  x <- matrix(rnorm(n * p), n, p) + 0.5 * rnorm(n)
  y <- drop(x[, 1:5] %*% c(1, -1, 0.5, 0.5, -0.8)) + rnorm(n)
  w <- runif(n, 0.3, 2)
  pass <- function(f) {
    g <- if (is.null(f$gap)) f$local_gap else f$gap
    f$kkt <= 1e-6 & g <= 1e-6
  }
  for (args in list(list(), list(standardize = FALSE), list(penalty = "mcp"))) {
    a <- do.call(sparsenal, c(list(x, y, weights = w), args))
    b <- ns_ref(do.call(sparsenal, c(list(x, y, weights = w), args)))
    expect_identical(length(a$lambda), length(b$lambda))
    expect_identical(pass(a), pass(b))
    expect_lt(max(abs(as.matrix(a$beta) - as.matrix(b$beta))), 1e-4)
  }
  yb <- rbinom(n, 1, plogis(x[, 1] - x[, 2]))
  a <- sparsenal(x, yb, family = "binomial", weights = w, nlambda = 30)
  b <- ns_ref(sparsenal(x, yb, family = "binomial", weights = w, nlambda = 30))
  expect_identical(a$kkt <= 1e-6, b$kkt <= 1e-6)
  expect_lt(max(abs(as.matrix(a$beta) - as.matrix(b$beta))), 1e-4)
})
