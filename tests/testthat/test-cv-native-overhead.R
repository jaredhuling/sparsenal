# Per-fold cross-validation overhead: native held-out losses, fold
# training rows as an index into x, and one standardization per fold. Every
# result must be identical to the code that SSNAL_CV_NATIVE_OVERHEAD=0 restores.

t46_seed <- function(key) set.seed(sum(utf8ToInt(paste0("t46-", key))) * 7L + 11L)

t46_data <- function(n, p, family = "gaussian", key = "d", sparse = FALSE) {
  t46_seed(paste(key, n, p, family, sparse))
  x <- matrix(rnorm(n * p), n, p)
  x[, 2] <- x[, 2] * 4 + 10
  eta <- drop(x[, 1:4] %*% c(1, -0.6, 0.8, 0.5)) - 0.2 * x[, 2] + 2
  y <- switch(family, gaussian = eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta / 2)),
              poisson = rpois(n, exp(eta / 6)))
  if (sparse) { x[abs(x) < 0.8] <- 0; x <- Matrix::Matrix(x, sparse = TRUE) }
  list(x = x, y = y, foldid = rep_len(1:4, n)[sample.int(n)],
       w = runif(n, 0.3, 2), off = rnorm(n, sd = 0.2))
}

t46_core <- function(cv) cv[c("lambda", "cvm", "cvsd", "lambda.min", "lambda.1se",
                              "index", "eligible", "nzero", "fold_diagnostics")]

# cv.sparsenal with the overhead changes on and off, and the fold loss matrix
# each passes to the CV summary.
t46_cv_pair <- function(...) {
  ns <- asNamespace("sparsenal")
  env <- new.env()
  suppressMessages(trace(".cv_weighted_summary", where = ns, print = FALSE,
                         tracer = bquote(assign("cvraw", loss, envir = .(env)))))
  on.exit(suppressMessages(untrace(".cv_weighted_summary", where = ns)), add = TRUE)
  run <- function(flag) withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = flag), {
    env$cvraw <- NULL
    fit <- suppressWarnings(cv.sparsenal(...))
    list(core = t46_core(fit), cvraw = env$cvraw)
  })
  list(on = run(""), off = run("0"))
}

expect_cv_identical <- function(pair) {
  expect_identical(pair$on$cvraw, pair$off$cvraw)
  expect_identical(pair$on$core, pair$off$core, ignore_function_env = TRUE)
}

test_that("the native held-out product equals .xbeta on the held-out rows", {
  t46_seed("xbeta")
  for (sh in list(c(60, 25, 7, 15), c(60, 25, 1, 15), c(60, 25, 7, 1), c(30, 80, 5, 10))) {
    x <- matrix(rnorm(sh[1] * sh[2]), sh[1], sh[2])
    B <- matrix(rnorm(sh[2] * sh[3]), sh[2], sh[3]); B[runif(length(B)) < 0.6] <- 0
    B[1:3, ] <- 0
    test <- seq_len(sh[1]) %in% sort(sample.int(sh[1], sh[4]))
    nz <- which(rowSums(B != 0) > 0)
    expect_identical(sparsenal:::cv_heldout_xbeta_cpp(x, which(test), nz, B),
                     unname(sparsenal:::.xbeta(x[test, , drop = FALSE], B)))
    expect_identical(sparsenal:::cv_heldout_xbeta_cpp(x, which(test), seq_len(sh[2]), B),
                     unname(x[test, , drop = FALSE] %*% B))
    expect_identical(sparsenal:::cv_heldout_xbeta_cpp(x, which(test), integer(), B),
                     matrix(0, sum(test), sh[3]))
  }
  # R's imprecise NaN/Inf screen: two finite values whose sum overflows send
  # R's product to its own loops, so the native product declines.
  x <- matrix(1, 4, 2); x[1:2, 1] <- 1.7e308
  expect_null(sparsenal:::cv_heldout_xbeta_cpp(x, 1:4, 1:2, matrix(1, 2, 2)))
})

test_that("native held-out losses equal predict() and cv_measure()", {
  cases <- list(
    list(family = "gaussian", measures = c("mse", "mae", "deviance")),
    list(family = "binomial", measures = c("deviance", "mse", "mae", "class", "auc")),
    list(family = "poisson", measures = c("deviance", "mse", "mae")))
  for (cs in cases) for (sparse in c(FALSE, TRUE)) {
    d <- t46_data(150, 12, cs$family, "loss", sparse)
    x <- sparsenal:::.validate_x(d$x, preserve_sparse = TRUE)
    test <- d$foldid == 2
    for (wo in c(FALSE, TRUE)) {
      w <- if (wo) d$w else NULL; off <- if (wo) d$off else NULL
      fit <- suppressWarnings(sparsenal(x[!test, , drop = FALSE], d$y[!test], family = cs$family,
        weights = if (wo) w[!test], offset = if (wo) off[!test]))
      for (m in cs$measures) {
        nat <- sparsenal:::.cv_fold_loss_native(fit, x, test, d$y, off, w, cs$family, m)
        ref <- sparsenal:::cv_measure(d$y[test],
          predict(fit, x[test, , drop = FALSE], type = "response",
                  newoffset = if (wo) off[test]), cs$family, m, weights = if (wo) w[test])
        if (m == "auc") expect_null(nat) else {
          expect_false(is.null(nat))
          expect_identical(nat, ref)
          expect_identical(sparsenal:::.cv_fold_loss(fit, x, test, d$y, off, w, cs$family, m), ref)
        }
      }
    }
  }
})

test_that("held-out losses fall back to R for nonfinite values and empty weights", {
  d <- t46_data(80, 6, "gaussian", "fallback")
  test <- d$foldid == 1
  fit <- sparsenal(d$x[!test, ], d$y[!test])
  bad <- fit; bad$beta[1, 3] <- NA_real_
  expect_null(sparsenal:::.cv_fold_loss_native(bad, d$x, test, d$y, NULL, NULL, "gaussian", "mse"))
  zero_w <- d$w; zero_w[test] <- 0
  expect_null(sparsenal:::.cv_fold_loss_native(fit, d$x, test, d$y, NULL, zero_w, "gaussian", "mse"))
  expect_error(sparsenal:::.cv_fold_loss(fit, d$x, test, d$y, NULL, zero_w, "gaussian", "mse"),
               "positive sum")
  withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = "0"),
    expect_null(sparsenal:::.cv_fold_loss_native(fit, d$x, test, d$y, NULL, NULL, "gaussian", "mse")))
  withr::with_options(list(matprod = "internal"),
    expect_null(sparsenal:::.cv_fold_loss_native(fit, d$x, test, d$y, NULL, NULL, "gaussian", "mse")))
})

test_that("standardizing rows of x in place equals standardizing x[rows, ]", {
  t46_seed("std")
  x <- matrix(rnorm(400), 40, 10, dimnames = list(paste0("r", 1:40), paste0("c", 1:10)))
  x[, 3] <- 7                                    # a constant column
  rows <- sort(sample.int(40, 29))
  w <- runif(29, 0.2, 3); rm <- sqrt(w)
  for (args in list(list(NULL, TRUE, NULL, 1), list(w, TRUE, rm, sqrt(29)), list(NULL, FALSE, NULL, 2),
                    list(w, FALSE, NULL, 1)))
    expect_identical(do.call(sparsenal:::dense_standardize_cpp, c(list(x), args, list(rows = rows)))[c("center", "scale")],
                     do.call(sparsenal:::dense_standardize_cpp, c(list(x[rows, ]), args))[c("center", "scale")])
  expect_identical(sparsenal:::dense_standardize_cpp(x, w, TRUE, rm, 3, rows = rows)$X,
                   sparsenal:::dense_standardize_cpp(x[rows, ], w, TRUE, rm, 3)$X)
  fr <- structure(list(x = x, rows = rows, cache = new.env()), class = "sparsenal_fold_rows")
  yy <- rnorm(29)
  expect_identical(sparsenal:::standardize_inputs(fr, yy, TRUE, w), sparsenal:::standardize_inputs(x[rows, ], yy, TRUE, w))
  expect_identical(sparsenal:::standardize_inputs(fr, yy), sparsenal:::standardize_inputs(x[rows, ], yy))
  expect_identical(sparsenal:::.gaussian_standardize(fr, yy, TRUE, w * 29 / sum(w), design = TRUE),
                   sparsenal:::.gaussian_standardize(x[rows, ], yy, TRUE, w * 29 / sum(w), design = TRUE))
  expect_null(fr$cache$x)                        # the rows were never copied
  expect_error(sparsenal:::dense_standardize_cpp(x, NULL, TRUE, NULL, 1, rows = c(1L, 41L)), "out of range")
})

test_that("a fit on fold rows equals the fit on x[rows, ] without copying them", {
  # The working-set lasso path reads the rows in place and agrees to rounding
  # only (test-lasso-design.R).
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")
  for (fam in c("gaussian", "binomial", "poisson")) {
    d <- t46_data(140, 15, fam, "rows")
    rows <- which(d$foldid != 3)
    fr <- structure(list(x = d$x, rows = rows, cache = new.env()), class = "sparsenal_fold_rows")
    a <- sparsenal(fr, d$y[rows], family = fam, weights = d$w[rows], offset = d$off[rows])
    b <- sparsenal(d$x[rows, ], d$y[rows], family = fam, weights = d$w[rows], offset = d$off[rows])
    a$call <- b$call <- NULL
    expect_identical(a, b, ignore_function_env = TRUE)
    expect_null(fr$cache$x)                      # standardized from x in place
  }
  d <- t46_data(140, 15, "gaussian", "rows-nc")
  rows <- which(d$foldid != 1)
  for (pen in c("mcp", "ssl")) {
    fr <- structure(list(x = d$x, rows = rows, cache = new.env()), class = "sparsenal_fold_rows")
    a <- sparsenal(fr, d$y[rows], penalty = pen)
    b <- sparsenal(d$x[rows, ], d$y[rows], penalty = pen)
    a$call <- b$call <- NULL
    expect_identical(a, b, ignore_function_env = TRUE)
  }
})

test_that("cross-validation is identical with the overhead changes off", {
  skip_on_cran()
  # The working-set lasso path reads the rows in place and agrees to rounding
  # only (test-lasso-design.R).
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")
  g <- t46_data(160, 12, "gaussian", "cv")
  for (th in list(1L, 2L)) {
    expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, threads = th))
    expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, threads = th, weights = g$w, offset = g$off,
                                    type.measure = "mae"))
  }
  expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, penalty.factor = c(0, rep(1, 11)),
                                  standardize = FALSE))
  wide <- t46_data(40, 120, "gaussian", "cv-wide")
  for (th in list(1L, 2L))
    expect_cv_identical(t46_cv_pair(wide$x, wide$y, foldid = wide$foldid, threads = th))
  for (fam in c("binomial", "poisson")) {
    d <- t46_data(200, 10, fam, "cv")
    for (th in list(1L, 2L))
      expect_cv_identical(t46_cv_pair(d$x, d$y, family = fam, foldid = d$foldid, threads = th,
                                      weights = d$w, offset = d$off))
  }
  b <- t46_data(200, 10, "binomial", "cv-measures")
  for (m in c("class", "auc", "mse"))
    expect_cv_identical(t46_cv_pair(b$x, b$y, family = "binomial", foldid = b$foldid, type.measure = m))
  s <- t46_data(160, 30, "gaussian", "cv-sparse", sparse = TRUE)
  for (th in list(1L, 2L))
    expect_cv_identical(t46_cv_pair(s$x, s$y, foldid = s$foldid, threads = th, weights = s$w))
  sb <- t46_data(200, 20, "binomial", "cv-sparse", sparse = TRUE)
  expect_cv_identical(t46_cv_pair(sb$x, sb$y, family = "binomial", foldid = sb$foldid, threads = 2L))
  expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, penalty = "mcp"))
  expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, penalty = "ssl"))
  expect_cv_identical(t46_cv_pair(g$x, g$y, foldid = g$foldid, penalty = "sgl", groups = rep(1:4, each = 3)))
})

test_that("threaded folds subset and standardize once and hold one design", {
  # The working-set lasso path reads the rows in place and agrees to rounding
  # only (test-lasso-design.R).
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")
  d <- t46_data(150, 120, "gaussian", "memo")   # n_train < 3 p: threaded dual-path folds
  ns <- asNamespace("sparsenal")
  cnt <- new.env(); cnt$n <- 0L
  suppressMessages(trace("dense_standardize_cpp", where = ns, print = FALSE,
                         tracer = bquote(assign("n", get("n", envir = .(cnt)) + 1L, envir = .(cnt)))))
  on.exit(suppressMessages(untrace("dense_standardize_cpp", where = ns)), add = TRUE)
  count <- function(flag) withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = flag), {
    cnt$n <- 0L
    fit <- cv.sparsenal(d$x, d$y, foldid = d$foldid, threads = 2L)
    c(standardize = cnt$n, threaded = fit$workflow_spec$threads[["threaded_calls"]])
  })
  on <- count(""); off <- count("0")
  expect_identical(on[["threaded"]], 4L)
  expect_identical(on[["standardize"]], 1L + 4L)     # the full fit and one per fold
  expect_identical(off[["standardize"]], 1L + 2L * 4L) # one per round of each fold
  # The per-fold memory bound (.cv_fold_bytes): D = 8 n_t p, G = 8 p^2.
  fb <- function(...) sparsenal:::.cv_fold_bytes(...)
  D <- 8 * 112 * 120; G <- 8 * 120^2
  expect_identical(fb(d$x, "gaussian", 112), 4 * D + 2 * G)
  expect_identical(fb(d$x, "binomial", 112), 4 * D + 8 * 112 * 112 + 8 * 120 * 232)
  cache <- 8 * (500^2 + 166 * (75 + 500)) + 4 * 500
  signed <- 8 * (2 * 92^2 + 74^2) + 4 * 500
  expect_identical(fb(matrix(0, 100, 500), "gaussian", 75), 2 * 8 * 75 * 500 + cache + signed)
  sp <- Matrix::Matrix(d$x, sparse = TRUE)
  cd <- 24 * length(sp@x) + 20 * ncol(sp)
  expect_identical(fb(sp, "gaussian", 112),
                   4 * sparsenal:::.cv_fold_design_bytes(sp, 112) + 2 * G + cd)
  expect_identical(fb(sp, "gaussian", 50),
                   4 * sparsenal:::.cv_fold_design_bytes(sp, 50) + 2 * G + cd +
                     12 * (ncol(sp) + 50))
  for (family in c("binomial", "poisson"))
    expect_identical(fb(sp, family, 112),
                     4 * sparsenal:::.cv_fold_design_bytes(sp, 112) + 2 * G +
                       24 * ncol(sp) + 12 * 112)
  expect_identical(fb(matrix(0, 10, 4000), "gaussian", 3500), 4 * 8 * 3500 * 4000)  # no Gram above p = 3000
  withr::with_envvar(c(SSNAL_CV_NATIVE_OVERHEAD = "0"), {
    expect_identical(fb(d$x, "gaussian", 112), 6 * D + 2 * G)
    expect_identical(fb(d$x, "binomial", 112), 6 * D + 8 * 112 * 112 + 8 * 120 * 232)
  })
})
