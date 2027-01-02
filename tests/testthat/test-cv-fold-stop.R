test_that("fold.stop leaves the curve unchanged on the fitted prefix", {
  # The opt-in early end of the fold paths fits each fold on a prefix
  # of the master grid; on that prefix the curve is that of a single pass, to
  # the solver tolerance (the folds continue from their last solutions). Past
  # it the values have no fold estimate and are not eligible.
  set.seed(5805801)
  n <- 300; p <- 150
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(x[, 1] - x[, 2] + 0.5 * x[, 3]))
  foldid <- rep_len(1:5, n)
  full <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 1)
  warnings <- capture_warnings(
    early <- cv.sparsenal(x, y, family = "binomial", foldid = foldid,
                          lambda.min.ratio = 1e-4, threads = 1, control = list(fold.stop = TRUE))
  )
  fs <- early$workflow_spec$fold_stop
  expect_null(full$workflow_spec$fold_stop)
  expect_equal(fs$patience, 5L)
  expect_true(fs$stopped)
  m <- fs$fitted
  expect_lt(m, length(full$lambda))
  expect_identical(early$lambda, full$lambda)
  expect_equal(early$cvm[seq_len(m)], full$cvm[seq_len(m)], tolerance = 1e-6)
  expect_equal(early$cvsd[seq_len(m)], full$cvsd[seq_len(m)], tolerance = 1e-5)
  expect_true(all(is.na(early$cvm[-seq_len(m)])))
  expect_false(any(early$eligible[-seq_len(m)]))
  # Penalties outside the fitted prefix are ineligible by design.
  expect_true(all(early$eligible[seq_len(m)]))
  expect_false(any(grepl("not certified", warnings)))
  d <- sparsenal_diagnostics(early, folds = TRUE)
  expect_equal(nrow(d), length(early$lambda) + 5L * m)
  expect_identical(d$eligible[d$sample == "full"], early$eligible)
  for (i in seq_len(5L)) {
    use <- d$sample == paste0("fold-", i)
    expect_equal(d$lambda[use], early$lambda[seq_len(m)])
    expect_identical(d$eligible[use], early$eligible[seq_len(m)])
  }
  expect_identical(early$lambda.min, full$lambda.min)
  expect_identical(early$lambda.1se, full$lambda.1se)
  # print() notes the truncation; the default prints no such line
  expect_output(print(early), sprintf("first %d of %d path points \\(fold.stop\\)", m, length(full$lambda)))
  expect_false(any(grepl("fold.stop", capture.output(print(full)))))
  # the full-data fit keeps the whole grid
  expect_identical(as.matrix(early$sparsenal.fit$beta), as.matrix(full$sparsenal.fit$beta))
  # threaded folds give the same prefix
  thr <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 2,
                      control = list(fold.stop = TRUE))
  expect_identical(thr$cvm, early$cvm)
  # a measure that increases (AUC) stops on the same prefix rule
  auc <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 1,
                      type.measure = "auc", control = list(fold.stop = 3))
  expect_equal(auc$workflow_spec$fold_stop$patience, 3L)
  ma <- auc$workflow_spec$fold_stop$fitted
  fa <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 1,
                     type.measure = "auc")
  expect_equal(auc$cvm[seq_len(ma)], fa$cvm[seq_len(ma)], tolerance = 1e-6)
})

test_that("fold.stop fits the whole grid when the rule does not hold", {
  # With a patience of 20 values the curve does not rise far enough, so the
  # rule never holds and the result is that of a single pass.
  set.seed(5805801)
  n <- 240; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(x[, 1] - x[, 2] + 0.5 * x[, 3]))
  foldid <- rep_len(1:5, n)
  full <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 1)
  cv <- cv.sparsenal(x, y, family = "binomial", foldid = foldid, lambda.min.ratio = 1e-4, threads = 1,
                     control = list(fold.stop = 20))
  expect_false(cv$workflow_spec$fold_stop$stopped)
  expect_equal(cv$workflow_spec$fold_stop$fitted, length(cv$lambda))
  expect_gt(length(cv$workflow_spec$fold_stop$prefixes), 1)
  expect_equal(cv$cvm, full$cvm, tolerance = 1e-6)
  expect_identical(cv$lambda.min, full$lambda.min)
})

test_that("fold.stop validates its argument", {
  x <- matrix(rnorm(60), 20, 3); y <- rnorm(20)
  expect_error(cv.sparsenal(x, y, control = list(fold.stop = 0)), "fold.stop")
  expect_error(cv.sparsenal(x, y, control = list(fold.stop = "yes")), "fold.stop")
  expect_error(cv.sparsenal(x, y, control = list(fold.stop = 2.5)), "fold.stop")
  expect_error(cv.sparsenal(NULL, rnorm(30), penalty = "genlasso", D = fusion_matrix_1d(30), control = list(fold.stop = TRUE)),
               "fold.stop")
  # SSL: the lambda0 grid increases, so lambda.1se lies past lambda.min
  expect_error(cv.sparsenal(x, y, penalty = "ssl", control = list(fold.stop = TRUE)), "fold.stop is not available for penalty = 'ssl'")
})
