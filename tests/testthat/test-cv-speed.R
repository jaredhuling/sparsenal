# Faster cross-validation with unchanged results: lean fold fits (bit-identical
# helpers under R's reference BLAS) and parallel folds by threads (identical to
# serial).

cv_core <- function(cv) cv[c("lambda", "cvm", "cvsd", "lambda.min", "lambda.1se",
                             "index", "eligible", "nzero", "fold_diagnostics")]

# R's own reference BLAS accumulates x %*% B column by column; optimized
# libraries block the inner dimension and agree with it to rounding only.
reference_blas <- function() grepl("libRblas", extSoftVersion()[["BLAS"]], fixed = TRUE)

expect_same <- function(a, b, ...) {
  if (reference_blas()) expect_identical(a, b, ...) else expect_equal(a, b, tolerance = 1e-12, ...)
}

sim_cv <- function(n, p, family = "gaussian", seed_key = "data") {
  set.seed(sum(utf8ToInt(paste0("t34-", seed_key, n, p, family))))
  x <- matrix(rnorm(n * p), n, p) + 0.3 * rnorm(n)
  x[, 2] <- x[, 2] * 5 + 20   # a column with a large mean and scale
  eta <- drop(x[, 1:4] %*% c(1, -0.2, 0.8, 0.5)) - 4
  y <- switch(family, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta / 3)),
              poisson = rpois(n, exp(eta / 10)))
  list(x = x, y = y, foldid = rep_len(1:5, n)[sample.int(n)])
}

test_that("column sweeps are identical to sweep() and other inputs go to sweep()", {
  set.seed(34001)
  X <- matrix(rnorm(300), 30, 10, dimnames = list(NULL, letters[1:10]))
  v <- runif(10, 0.5, 2)
  for (op in c("-", "/", "+", "*"))
    expect_identical(sparsenal:::.sweep_cols(X, v, op), sweep(X, 2, v, op))
  L <- matrix(c(TRUE, FALSE), 4, 5)
  expect_identical(sparsenal:::.sweep_cols(L, 1:5, "-"), sweep(L, 2, 1:5, "-"))
  expect_identical(sparsenal:::.sweep_cols(matrix(1:6, 2, 3), c(1, 2, 3), "*"),
                   sweep(matrix(1:6, 2, 3), 2, c(1, 2, 3), "*"))
})

test_that("the nonzero-row product matches x %*% B", {
  set.seed(34002)
  X <- matrix(rnorm(300), 30, 10)
  B <- matrix(0, 10, 6); B[c(2, 7), 2:5] <- rnorm(8); B[9, 6] <- -1
  expect_same(sparsenal:::.xbeta(X, B), as.matrix(X %*% B))
  expect_same(sparsenal:::.xbeta(X[1, , drop = FALSE], B), as.matrix(X[1, , drop = FALSE] %*% B))
  expect_same(sparsenal:::.xbeta(X, B[, 1, drop = FALSE]), as.matrix(X %*% B[, 1, drop = FALSE]))
  expect_same(sparsenal:::.xbeta(X, B[, 3, drop = FALSE]), as.matrix(X %*% B[, 3, drop = FALSE]))
})

test_that("lean fold fits leave cross-validation unchanged", {
  for (fam in c("gaussian", "binomial")) {
    d <- sim_cv(300, 40, fam)
    lean <- cv.sparsenal(d$x, d$y, family = fam, penalty = "sgl", groups = rep(1:8, each = 5),
                         foldid = d$foldid, nlambda = 20, threads = 1)
    full <- withr::with_options(list(sparsenal.lean = FALSE),
      cv.sparsenal(d$x, d$y, family = fam, penalty = "sgl", groups = rep(1:8, each = 5),
                   foldid = d$foldid, nlambda = 20, threads = 1))
    a <- cv_core(lean); b <- cv_core(full)
    # The residuals of the folds are near rounding error, and agree less closely.
    expect_equal(a$fold_diagnostics, b$fold_diagnostics, tolerance = if (reference_blas()) 1e-12 else 1e-4, info = fam)
    a$fold_diagnostics <- b$fold_diagnostics <- NULL
    expect_same(a, b, info = fam)
  }
})

test_that("threaded folds return exactly the serial result", {
  skip_on_cran()
  for (fam in c("gaussian", "binomial", "poisson")) {
    d <- sim_cv(300, 30, fam)
    for (pen in c("lasso", "mcp")) {
      s <- cv.sparsenal(d$x, d$y, family = fam, penalty = pen, foldid = d$foldid, nlambda = 20,
                        threads = 1)
      t2 <- cv.sparsenal(d$x, d$y, family = fam, penalty = pen, foldid = d$foldid, nlambda = 20,
                         threads = 2)
      expect_identical(cv_core(t2), cv_core(s), info = paste(fam, pen))
      if (pen == "lasso" && fam != "gaussian")
        expect_gt(t2$workflow_spec$threads[["threaded_calls"]], 0)
    }
  }
  # Gaussian lasso on the dual-space route (p <= 2 n_train) and on a wide
  # design (adaptive sieving, threaded); five folds over two
  # threads leave an incomplete last batch.
  for (dims in list(c(150, 60), c(60, 200))) {
    d <- sim_cv(dims[1], dims[2])
    s <- cv.sparsenal(d$x, d$y, foldid = d$foldid, nlambda = 20, threads = 1)
    t2 <- cv.sparsenal(d$x, d$y, foldid = d$foldid, nlambda = 20, threads = 2)
    expect_identical(cv_core(t2), cv_core(s))
    expect_gt(t2$workflow_spec$threads[["threaded_calls"]], 0)
  }
})

test_that("threaded folds on sparse designs return exactly the serial result", {
  skip_on_cran()
  set.seed(sum(utf8ToInt("t43-threads-sparse")))
  for (dims in list(c(120, 400), c(400, 60))) {
    n <- dims[1]; p <- dims[2]
    x <- methods::as(Matrix::rsparsematrix(n, p, density = 0.05), "CsparseMatrix")
    eta <- as.numeric(x[, 1:4] %*% c(2, -1.5, 1, 0.8))
    foldid <- rep_len(1:5, n)[sample.int(n)]
    for (fam in c("gaussian", "binomial")) {
      y <- if (fam == "gaussian") eta + rnorm(n) else rbinom(n, 1, plogis(eta))
      s <- cv.sparsenal(x, y, family = fam, foldid = foldid, nlambda = 20, threads = 1)
      t2 <- cv.sparsenal(x, y, family = fam, foldid = foldid, nlambda = 20, threads = 2)
      expect_identical(cv_core(t2), cv_core(s), info = paste(fam, n, p))
      expect_gt(t2$workflow_spec$threads[["threaded_calls"]], 0)
      expect_identical(t2$workflow_spec$threads[["serial_folds"]], 0L)
    }
    # The off switch (SSNAL_GAUSS_SPARSE_CD=0) threads the earlier routes too.
    y <- eta + rnorm(n)
    withr::with_envvar(c(SSNAL_GAUSS_SPARSE_CD = "0"), {
      s <- cv.sparsenal(x, y, foldid = foldid, nlambda = 20, threads = 1)
      t2 <- cv.sparsenal(x, y, foldid = foldid, nlambda = 20, threads = 2)
    })
    expect_identical(cv_core(t2), cv_core(s))
  }
})

test_that("threads are validated and fall back under profiling variables", {
  d <- sim_cv(200, 20)
  expect_error(cv.sparsenal(d$x, d$y, threads = 0), "positive integer")
  expect_error(cv.sparsenal(d$x, d$y, threads = 1.5), "positive integer")
  expect_error(cv.sparsenal(d$x, d$y, threads = "many"), "positive integer")
  a <- withr::with_envvar(c(SSNAL_DIAG = "1"),
    suppressMessages(cv.sparsenal(d$x, d$y, foldid = d$foldid, nlambda = 10, threads = 2)))
  expect_identical(a$workflow_spec$threads[["threads"]], 1L)
})

test_that("threads = 'auto' resolves only on threaded routes above the size threshold", {
  res <- function(x, family = stats::binomial(), penalty = "lasso", n_train = nrow(x), ...)
    sparsenal:::.cv_threads_resolve("auto", x = x, penalty = penalty, family = family,
                                    n_train = n_train, nfolds = 10L, ...)
  big <- matrix(0, 1000, 50); small <- matrix(0, 60, 50)
  withr::with_envvar(c("_R_CHECK_LIMIT_CORES_" = "", OMP_THREAD_LIMIT = ""), {
    expected <- sparsenal:::.cv_threads_auto_count(10L)
    expect_identical(res(big), expected)
    expect_identical(res(small), 1L)                                   # below the size threshold
    expect_identical(res(big, penalty = "mcp"), 1L)                    # not a threaded route
    expect_identical(res(big, penalty.factor = rep(1, 50)), 1L)        # GLM with pf: no sieve route
    expect_identical(res(big, parallel = TRUE), 1L)                    # fork requested
    expect_identical(res(big, family = stats::gaussian()), 1L)         # Gaussian with n >= 3 p
    expect_identical(res(matrix(0, 300, 200), family = stats::gaussian()), expected)
    wide <- matrix(0, 100, 500)                                        # Gaussian sieve (p > 2 n)
    expect_identical(res(wide, family = stats::gaussian()), expected)
    expect_identical(res(wide, family = stats::gaussian(), sieve = FALSE), 1L)
    expect_identical(res(wide, family = stats::gaussian(), penalty.factor = rep(1, 500)), expected)
    sp <- Matrix::sparseMatrix(i = 1, j = 1, x = 1, dims = c(1000, 50))
    expect_identical(res(sp), expected)                                # sparse GLM sieve
    expect_identical(res(sp, family = stats::gaussian()), expected)    # sparse Gaussian
    expect_identical(res(sp, penalty = "mcp"), 1L)
    # Memory gate: threads x the per-fold bound (.cv_fold_bytes) must fit
    # in mem_bytes.
    one <- sparsenal:::.cv_fold_design_bytes(wide, 100)
    expect_identical(one, 8 * 100 * 500)
    fw <- sparsenal:::.cv_fold_bytes(wide, stats::gaussian(), 100)
    signed <- 8 * (2 * 123^2 + 99^2)
    expect_identical(fw, 2 * one + 8 * (500^2 + 166 * 600) + 8 * 500 + signed)
    tiny <- matrix(0, 60, 500)
    expect_identical(sparsenal:::.cv_fold_bytes(tiny, "gaussian", 60), 2 * 8 * 60 * 500)
    wider <- matrix(0, 100, 4000)
    expect_identical(sparsenal:::.cv_fold_bytes(wider, "gaussian", 100),
                     2 * 8 * 100 * 4000 + 8 * (2048^2 + 682 * 2148) + 8 * 4000 + signed)
    expect_identical(res(wide, family = stats::gaussian(), mem_bytes = 2 * fw), min(expected, 2L))
    expect_identical(res(wide, family = stats::gaussian(), mem_bytes = 1.5 * fw), 1L)
    glm <- matrix(0, 1000, 50); g1 <- sparsenal:::.cv_fold_bytes(glm, "binomial", 1000)
    expect_identical(g1, 4 * 8 * 1000 * 50 + 8 * 1000 * 50 + 8 * 50 * 1050)
    expect_identical(res(glm, mem_bytes = g1), 1L)
    expect_identical(res(glm, mem_bytes = 2 * g1), min(expected, 2L))
    # With SSNAL_CV_NATIVE_OVERHEAD=0 the bound adds the repeated subsets.
    withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = "0"), {
      expect_identical(sparsenal:::.cv_fold_bytes(glm, "binomial", 1000), g1 + 2 * 8 * 1000 * 50)
      expect_identical(res(glm, mem_bytes = 2 * g1), 1L)
    })
    expect_lte(expected, 4L)
  })
  withr::with_envvar(c("_R_CHECK_LIMIT_CORES_" = "TRUE"),
    expect_lte(sparsenal:::.cv_threads_auto_count(10L), 2L))
  withr::with_envvar(c("_R_CHECK_LIMIT_CORES_" = "", OMP_THREAD_LIMIT = "1"),
    expect_identical(sparsenal:::.cv_threads_auto_count(10L), 1L))
  expect_identical(sparsenal:::.cv_threads_auto_count(1L), 1L)
})
