additive_fast_args <- function(...) {
  utils::modifyList(list(interior = c(0L, 2L), lambda_fraction = c(1, 0.1),
         curvature_fraction = 0, linear_candidate = TRUE, nfolds = 2L,
         seed = 11L, tol = 1e-5, maxit = 300L), list(...))
}

additive_data <- function(n = 64L) {
  x <- seq(-1, 1, length.out = n)
  z <- sin(seq_len(n) / 4)
  data.frame(y = 1 + 1.5 * x + 0.2 * z + sin(3 * x) * 0.3,
             x = x, z = z)
}

test_that("public additive fit predicts with a decomposable term matrix", {
  d <- additive_data()
  fit <- do.call(fit_additive, c(list(formula = y ~ x + z, data = d), additive_fast_args()))
  term <- predict(fit, d[1:9, ], type = "terms")
  response <- predict(fit, d[1:9, ])
  expect_equal(rowSums(term), response, tolerance = 1e-10)
  expect_equal(unname(coef(fit)[["(Intercept)"]]), unname(term[1, "(Intercept)"]))
  expect_named(summary(fit)$states, c("x", "z"))
  expect_true(fit$inference_status$ok)
  expect_equal(predict(fit, d[1:9, ], target = "inference"),
               predict(fit, d[1:9, ], target = "inference", type = "terms")[, 1] +
                 rowSums(predict(fit, d[1:9, ], target = "inference", type = "terms")[, -1, drop = FALSE]),
               tolerance = 1e-10)
  expect_equal(predict(fit, fit$selection_x, type = "terms"),
               predict(fit, d[fit$partition$selection, ], type = "terms"),
               tolerance = 1e-10)
  inf <- infer(fit)
  expect_s3_class(inf, "sparsenal_additive_inference")
  expect_equal(vcov(inf), fit$refit$vcov)
  ci <- confint(inf)
  expect_equal(unname(ci[, 2] - coef(inf)),
    unname(stats::qt(.975, inf$residual_df) * sqrt(diag(vcov(inf)))), tolerance = 1e-12)
  full_ci <- confint(inf, simultaneous = TRUE)
  subset_ci <- confint(inf, parm = names(coef(inf))[1], simultaneous = TRUE)
  expect_equal(unname(subset_ci[1, ]), unname(full_ci[1, ]))
  expect_true(all(full_ci[, 2] >= ci[, 2]))
  expect_error(confint(inf, parm = "missing"), "distinct fitted")
  expect_error(predict(fit, d[1:9, ], interval = "confidence"), "Unused arguments")
  con <- additive_contrast(fit, "x", from = -0.5, to = 0.5)
  expect_length(con$estimate, 1L)
  expect_true(is.finite(con$se))
  diagnostics <- .additive_diagnostics(fit, folds = TRUE)
  expect_s3_class(diagnostics, "data.frame")
  expect_true(all(diagnostics$eligible %in% c(TRUE, FALSE)))
  expect_true(any(grepl("fold-", diagnostics$sample)))
  expect_true(!is.null(attr(diagnostics, "selected_fit")))
})

test_that("selection is isolated from held-out outcomes and fitting preserves RNG", {
  d <- additive_data(64L)
  rows <- c(seq_len(20L), 45:64)
  fold <- rep(1:2, length.out = length(rows))
  args <- c(list(formula = y ~ x + z, data = d, selection_rows = rows, foldid = fold),
            additive_fast_args(nfolds = 2L))
  set.seed(921)
  before <- .Random.seed
  f1 <- do.call(fit_additive, args)
  expect_identical(.Random.seed, before)
  changed <- d
  changed$y[-rows] <- changed$y[-rows] + seq_along(changed$y[-rows]) * 100
  args$data <- changed
  f2 <- do.call(fit_additive, args)
  before_selection <- f1$selection
  after_selection <- f2$selection
  before_selection$basis_elapsed_seconds <- after_selection$basis_elapsed_seconds <- NULL
  before_selection$basis_selection$elapsed_seconds <- after_selection$basis_selection$elapsed_seconds <- NULL
  expect_identical(before_selection, after_selection)
  expect_false(isTRUE(all.equal(f1$refit$theta, f2$refit$theta)))
})

test_that("rank failure keeps the selection prediction and reports no fallback", {
  d <- additive_data(64L)
  d$x[41:64] <- 2
  rows <- 1:40
  fit <- do.call(fit_additive, c(list(formula = y ~ x, data = d,
    selection_rows = rows, foldid = rep(1:2, each = 20)), additive_fast_args()))
  expect_null(fit$refit)
  expect_false(fit$inference_status$ok)
  expect_identical(fit$inference_status$code, "rank_deficient")
  expect_length(predict(fit, d[1:5, ]), 5L)
  expect_error(predict(fit, d[1:5, ], target = "inference"), "inference prediction is unavailable")
  expect_error(coef(fit, target = "inference"), "inference coefficients are unavailable")
})

test_that("additive formula and data validation reject unsupported inputs", {
  d <- additive_data()
  expect_error(fit_additive(y ~ log(x), d), "bare numeric columns")
  expect_error(fit_additive(y ~ x:z, d), "bare numeric columns")
  expect_error(fit_additive(y ~ 0 + x, d), "include an intercept")
  expect_error(fit_additive(y ~ x + z, transform(d, z = factor(z))), "finite numeric vector")
  missing <- d
  missing$x[1] <- NA_real_
  expect_error(fit_additive(y ~ x, missing), "finite numeric vector")
  expect_error(fit_additive(y ~ x, d, inference = FALSE, selection_rows = 1:30),
               "only valid when inference = TRUE")
  expect_error(fit_additive(y ~ x, d, lambda_fraction = c(0.1, 1)), "strictly decreasing")
  expect_error(fit_additive(y ~ x, d, inference = FALSE,
    foldid = rep(1, nrow(d))), "at least two folds")
})

test_that("additive fits survive serialization", {
  d <- additive_data()
  fit <- do.call(fit_additive, c(list(formula = y ~ x, data = d, inference = FALSE), additive_fast_args()))
  path <- tempfile(fileext = ".rds")
  on.exit(unlink(path), add = TRUE)
  saveRDS(fit, path)
  restored <- readRDS(path)
  expect_s3_class(restored, "sparsenal_additive_fit")
  expect_equal(predict(restored, d[1:4, ]), predict(fit, d[1:4, ]))
})
