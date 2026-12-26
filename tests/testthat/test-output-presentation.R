presentation_fit <- function(penalty = "lasso", family = "gaussian") {
  beta <- matrix(c(0, 1, 0, 2, 0, 0), nrow = 3,
                 dimnames = list(c("a", "b", "c"), NULL))
  structure(list(
    beta = beta, a0 = c(0.5, 0.25), lambda = c(0.1, 1),
    df = c(1L, 2L), family = family, penalty = penalty,
    deviance = c(8, 6), nulldev = 10,
    kkt = c(1e-6, 2e-6), certified = c(TRUE, FALSE),
    certificate_valid = c(TRUE, TRUE), residual_type = "KKT",
    stopping_reason = c("certificate_passed", "iteration_limit")
  ), class = "sparsenal")
}

presentation_cv <- function(fit = presentation_fit(), method = "exact",
                            name = "Mean-Squared Error") {
  structure(list(
    lambda = c(0.1, 0.5, 1), cvm = c(2, 1, 1.5),
    cvsd = c(0.2, 0.3, 0.4), cvup = c(2.2, 1.3, 1.9),
    cvlo = c(1.8, 0.7, 1.1), lambda.min = 0.5, lambda.1se = 1,
    index = c(min = 2L, `1se` = 3L), nzero = c(0L, 1L, 2L),
    name = name, type.measure = if (name == "AUC") "auc" else "mse",
    method = method, eligible = c(TRUE, TRUE, TRUE), sparsenal.fit = fit
  ), class = "cv.sparsenal")
}

test_that("fit output explains activity, training deviance, and certificates", {
  fit <- presentation_fit()
  before <- unserialize(serialize(fit, NULL))
  activity <- sparsenal:::.fit_activity_info(fit)
  expect_true(nzchar(activity$label))
  expect_true(nzchar(activity$note))

  printed <- paste(capture.output(ret <- print(fit)), collapse = "\n")
  summarized <- paste(capture.output(sret <- summary(fit)), collapse = "\n")
  expect_identical(ret, fit)
  expect_identical(sret, fit)
  expect_match(printed, activity$label, fixed = TRUE)
  expect_match(printed, "training", ignore.case = TRUE)
  expect_match(printed, "20")
  expect_match(printed, "40")
  expect_match(printed, "1/2")
  expect_match(printed, "certificate", ignore.case = TRUE)
  expect_match(summarized, activity$label, fixed = TRUE)
  expect_match(summarized, "training", ignore.case = TRUE)
  expect_match(summarized, "certificate", ignore.case = TRUE)
  expect_identical(fit, before)
})

test_that("group fusion reports contrasts and incomplete certificate data safely", {
  fit <- presentation_fit("groupfused")
  info <- sparsenal:::.fit_activity_info(fit)
  expect_match(info$label, "contrast", ignore.case = TRUE)

  fit$certified <- NULL
  fit$certificate_valid <- NULL
  fit$kkt <- c(NA_real_, NaN)
  out <- paste(capture.output(print(fit)), collapse = "\n")
  expect_match(out, "Active contrasts", ignore.case = TRUE)
  expect_false(grepl("-Inf|NaN", out))
  expect_silent(capture.output(summary(fit)))
})

test_that("CV display explains direction, uncertainty, and tuning parameter", {
  kfold <- sparsenal:::.cv_display_info(presentation_cv(method = "exact"))
  expect_identical(kfold$direction, "lower is better")
  expect_match(kfold$se_note, "fold", ignore.case = TRUE)
  expect_match(kfold$tuning, "lambda")
  expect_true(nzchar(kfold$title))

  auc <- sparsenal:::.cv_display_info(presentation_cv(name = "AUC"))
  expect_identical(auc$direction, "higher is better")
  expect_false(grepl("zero", auc$se_note, ignore.case = TRUE))
  alo <- sparsenal:::.cv_display_info(presentation_cv(method = "alo"))
  expect_match(alo$se_note, "observation", ignore.case = TRUE)
  alo_auc <- sparsenal:::.cv_display_info(
    presentation_cv(method = "alo", name = "AUC")
  )
  expect_identical(alo_auc$direction, "higher is better")
  expect_match(alo_auc$se_note, "zero", ignore.case = TRUE)
  ssl <- sparsenal:::.cv_display_info(presentation_cv(presentation_fit("ssl")))
  expect_identical(ssl$tuning, "lambda0")
})

test_that("coefficient labels use active coefficients at the smallest lambda", {
  fit <- presentation_fit()
  xv <- c(10, 20)
  lab <- sparsenal:::.coefficient_label_data(fit, xv)
  expect_identical(lab$x, 10)
  expect_identical(lab$y, 1)
  expect_identical(lab$labels, "b")

  rownames(fit$beta) <- NULL
  lab <- sparsenal:::.coefficient_label_data(fit, xv)
  expect_identical(lab$labels, "2")
})

test_that("CV selection handles AUC, increasing SSL grids, and ineligible entries", {
  fit <- presentation_fit()
  fit$certified <- c(TRUE, FALSE, TRUE, TRUE)
  fit$df <- 0:3
  auc <- sparsenal:::.cv_build(
    master = c(1, 2, 3, 4), cvm = c(.7, .99, .95, .9),
    cvsd = c(.02, .01, .06, .1), full = fit, resolved = "auc",
    method = "exact", call = NULL,
    eligible = fit$certified
  )
  expect_identical(auc$index[["min"]], 3L)
  expect_identical(auc$index[["1se"]], 4L)
  expect_true(is.na(auc$cvm[2]))
  expect_identical(auc$name, "AUC")

  fit$certified <- rep(TRUE, 4)
  ssl <- sparsenal:::.cv_build(
    master = c(.2, .5, 1, 2), cvm = c(3, 1, 1.1, 1.8),
    cvsd = c(.1, .2, .2, .3), full = fit, resolved = "mse",
    method = "exact", call = NULL
  )
  expect_identical(ssl$lambda.min, .5)
  expect_identical(ssl$lambda.1se, 1)

  fit$certified <- rep(TRUE, 3)
  coincident <- sparsenal:::.cv_build(
    master = c(.2, .5, 1), cvm = c(1, 2, 3), cvsd = rep(.1, 3),
    full = fit, resolved = "mse", method = "exact", call = NULL
  )
  expect_identical(unname(coincident$index), c(1L, 1L))
})

test_that("all nonfinite CV entries and missing certificates fail clearly", {
  fit <- presentation_fit()
  fit$certified <- NULL
  expect_error(sparsenal:::.cv_build(
    master = c(.1, 1), cvm = c(NA_real_, Inf), cvsd = c(0, 0),
    full = fit, resolved = "mse", method = "exact", call = NULL,
    eligible = c(TRUE, TRUE)
  ), "No lambda is certified")
})

test_that("fit and CV plots accept the standard overrides", {
  skip_if_not_installed("ggplot2", "3.5.0")
  fit <- presentation_fit()
  cv <- presentation_cv()
  labels <- function(p) c(p$labels$title, p$labels$caption, p$labels$x, p$labels$y)
  p <- plot(fit, xlab = "chosen x", ylab = "chosen y",
            main = "fit title", sub = "fit subtitle", ylim = c(-3, 3))
  expect_identical(labels(p), c("fit title", "fit subtitle", "chosen x", "chosen y"))
  expect_equal(p$coordinates$limits$y, c(-3, 3))
  p <- plot(cv, xlab = "chosen x", ylab = "chosen y",
            main = "CV title", sub = "CV subtitle", ylim = c(0, 4))
  expect_identical(labels(p), c("CV title", "CV subtitle", "chosen x", "chosen y"))
  expect_equal(p$coordinates$limits$y, c(0, 4))
  expect_error(plot(cv, sign.lambda = 0), "sign.lambda")
  expect_error(plot(cv, sign.lambda = 2), "sign.lambda")
})

test_that("CV presentation retains missing points and explains coincident and ALO selections", {
  cv <- presentation_cv()
  cv$cvm[1] <- cv$cvsd[1] <- cv$cvlo[1] <- cv$cvup[1] <- NA_real_
  cv$eligible[1] <- FALSE
  cv$lambda.1se <- cv$lambda.min
  cv$index['1se'] <- cv$index['min']
  before <- serialize(cv, NULL)
  out <- paste(capture.output(print(cv)), collapse = "\n")
  expect_match(out, "same fitted path point")
  expect_match(out, "2/3 path points", fixed = TRUE)
  expect_length(sparsenal:::.cv_selection_labels(cv), 1L)
  if (sparsenal:::.plot_has_ggplot2())
    expect_s3_class(plot(cv, sign.lambda = -1), "ggplot")
  expect_identical(serialize(cv, NULL), before)

  alo <- presentation_cv(method = "alo", name = "AUC")
  alo$cvsd[] <- 0
  alo$cvlo <- alo$cvup <- alo$cvm
  out <- paste(capture.output(print(alo)), collapse = "\n")
  expect_match(out, "zero SE by convention")
  expect_match(out, "not an uncertainty estimate")
  if (sparsenal:::.plot_has_ggplot2()) expect_s3_class(plot(alo), "ggplot")
})
