public_sharing_data <- function() {
  set.seed(101)
  d <- data.frame(site = rep(c("A", "B", "C"), each = 18),
    x1 = rnorm(54, 2), x2 = rnorm(54, -1), offset = rnorm(54), w = runif(54, .5, 2))
  d$y <- d$x1 + .5*d$x2 + d$offset + rnorm(54, sd = .5)
  d$w[1] <- 0
  d
}
public_sharing_models <- function() {
  build <- function(mode, ...) sharing_model("y", c("x1", "x2"), "site", mode,
    weight = "w", offset = "offset", population_levels = c("A", "B", "C"), ...)
  list(Pooled = build("pooled"), Separate = build("separate"), Sparse = build("sparse"),
    Adaptive = build("adaptive", edges = rbind(c("A", "B"), c("B", "C"))))
}

test_that("public declarations enforce their structural meanings", {
  models <- public_sharing_models()
  expect_equal(models$Sparse$sharing, "adaptive")
  expect_equal(models$Pooled$sparsity, 0)
  expect_equal(models$Adaptive$fusion[[1]]$weights, c(1, 1))
  expect_error(sharing_model("y", "x", "site"), "Declare population pairs")
  expect_error(sharing_model("y", "x", "site", "pooled", sparsity = 1), "unpenalized")
  expect_error(sharing_model("y", "x", "site", "separate", fusion = 1), "only to adaptive")
  expect_error(sharing_model("y", "x", "site", "sparse", edges = rbind(c("A", "B"))), "only to adaptive")
  expect_error(sharing_model("y", "x", NULL, "separate"), "population")
  expect_error(sharing_model("y", "x", "site", "sparse", sparsity = 0), "positive")
  expect_output(print(models$Adaptive), "predictor-specific")
})

test_that("public fits recover original-unit coefficients and data-frame predictions", {
  d <- public_sharing_data(); models <- public_sharing_models()
  for (model in models) {
    lambda <- if (model$mode %in% c("pooled", "separate")) NULL else c(.08, .02)
    f <- fit_sharing(model, d, lambda)
    b <- coef(f)
    expect_equal(as.numeric(b), as.numeric(.coef_structured_model(f$fit)))
    expect_equal(attr(b, "coefficient_map"), f$coefficient_map)
    expect_equal(attr(b, "lambda"), f$lambda)
    expect_true(is.matrix(b))
    expect_false(any(grepl("coefficient_map", capture.output(print(b)))))
    new <- d[54:1, c("site", "x1", "x2", "offset")]
    predicted <- predict(f, new)
    manual <- matrix(NA_real_, nrow(new), ncol(b))
    map <- f$coefficient_map
    for (i in seq_len(nrow(new))) {
      rows <- which(map$population == new$site[i])
      manual[i, ] <- c(1, new$x1[i], new$x2[i]) %*% b[rows, , drop = FALSE] + new$offset[i]
    }
    expect_equal(as.numeric(predicted), as.numeric(manual), tolerance = 1e-10)
    expect_equal(dim(predict(f, new[FALSE, ])), c(0L, ncol(b)))
    expect_equal(coef(unserialize(serialize(f, NULL))), b)
    expect_true(all(is.finite(sparsenal_diagnostics(f)$residual)))
    expect_output(print(f), "training observations")
    expect_error(infer(f), "not implemented")
    new$site[1] <- "unseen"
    expect_error(predict(f, new), "Unknown")
    expect_error(predict(f, d, nonsense = 1), "Unused")
  }
})

test_that("public tuning selection preserves exact grid identities", {
  d <- public_sharing_data(); m <- public_sharing_models()$Sparse
  expect_error(fit_sharing(m, d), "explicit lambda")
  f <- fit_sharing(m, d, c(.1, .01))
  expect_error(coef(f, s = .05), "match a fitted")
  for (s in list(".1", matrix(.1), .1+1i, NA_real_, Inf, -1))
    expect_error(coef(f, s = s), "numeric lambda")
  expect_equal(attr(coef(f, s = .1*(1+.Machine$double.eps)), "lambda"), f$lambda[1])
  p <- list(lambda = c(1 + 2*.Machine$double.eps, 1))
  expect_identical(.sharing_exact_s(p, 1), 1)
  expect_error(.sharing_exact_s(p, 1 + .Machine$double.eps), "match a fitted")
  expect_equal(.sharing_exact_s(list(lambda = 0), 0), 0)
  expect_error(.sharing_exact_s(list(lambda = 0), .Machine$double.eps), "match a fitted")
  tiny <- data.frame(site = "A", x = 1:3, y = c(.2, .5, 1.1))
  expect_error(fit_sharing(sharing_model("y", "x", "site", "sparse"), tiny,
    c(0.40000000000000008, 0.40000000000000013)), "distinct and decreasing")
})

test_that("comparison methods use eligible CV choices and preserve failure diagnostics", {
  d <- public_sharing_data(); models <- public_sharing_models(); folds <- rep(1:3, 18)
  r <- compare_sharing(models, d, folds, c(.08, .02))
  full <- compare_sharing(models, d, folds, c(.08, .02), keep_folds = TRUE)
  expect_equal(r$scores, full$scores)
  expect_equal(r$diagnostics, full$diagnostics)
  expect_null(r$preparations)
  expect_true(all(vapply(r$fits, function(f) identical(names(f), ".full"), logical(1))))
  expect_equal(length(full$fits$Adaptive), 4L)
  expect_equal(nrow(sparsenal_diagnostics(r, folds = TRUE)), 24L)
  expect_equal(nrow(sparsenal_diagnostics(r)), 6L)
  expect_true(all(is.finite(r$diagnostics$residual)))
  expect_true(all(is.finite(r$diagnostics$tolerance)))
  expect_equal(coef(r), coef(r, model = r$winner))
  expect_equal(predict(r, d), predict(r, d, model = r$winner))
  expect_equal(nrow(summary(r)), 4L)
  expect_output(print(r), "Selected model")
  expect_error(infer(r), "not implemented")
  expect_error(coef(r, model = "absent"), "named model")
  # A duplicated predictor makes both unpenalized models rank deficient.
  d$x2 <- d$x1
  failed <- compare_sharing(models[1:2], d, folds)
  expect_true(is.na(failed$winner))
  expect_equal(nrow(summary(failed)), 2L)
  expect_true(all(grepl("rank deficient", summary(failed)$failure_reason)))
  expect_true(all(!sparsenal_diagnostics(failed, folds = TRUE)$certified))
  expect_error(coef(failed), "eligible")
  expect_error(predict(failed, d, model = "Separate", s = 0), "ineligible")
  expect_output(print(failed), "none")
})

test_that("comparison extraction cannot substitute an uncertified point", {
  d <- public_sharing_data(); models <- public_sharing_models()
  r <- compare_sharing(models, d, rep(1:3, 18), c(.08, .02))
  r$scores$eligible[r$scores$candidate == "Adaptive" & r$scores$lambda == .08] <- FALSE
  expect_error(coef(r, model = "Adaptive", s = .08), "ineligible")
  expect_equal(ncol(coef(r, model = "Adaptive", s = .02)), 1L)
  held <- which(rep(1:3, 18) == 1)
  retained <- compare_sharing(models, d, rep(1:3, 18), c(.08, .02), keep_folds = TRUE)
  d$y[held] <- d$y[held] + 100
  altered <- compare_sharing(models, d, rep(1:3, 18), c(.08, .02), keep_folds = TRUE)
  for (id in names(models))
    expect_equal(retained$fits[[id]][["1"]]$beta, altered$fits[[id]][["1"]]$beta)
})

test_that("numerical certification stays separate from a failed validation score", {
  d <- public_sharing_data(); folds <- rep(1:3, 18)
  d$y[folds == 1] <- Inf
  r <- compare_sharing(public_sharing_models()[1], d, folds)
  diagnostics <- sparsenal_diagnostics(r, folds = TRUE)
  first <- diagnostics[diagnostics$sample == "fold-1", ]
  expect_true(first$certified)
  expect_false(first$check_passed)
  expect_false(first$eligible)
  expect_match(first$reason, "held-out")
})

test_that("public plots display the extracted values and require meaningful selections", {
  d <- public_sharing_data(); models <- public_sharing_models()
  r <- compare_sharing(models, d, rep(1:3, 18), c(.08, .02))
  skip_if_not_installed("ggplot2", "3.5.0")
  expect_error(plot(r), "term must name")
  plotted <- plot(r, term = "x1")$data
  expect_equal(nrow(plotted), 12L)
  for (id in names(models)) expect_equal(plotted$estimate[plotted$candidate == id],
    as.numeric(coef(r, model = id)[paste0(c("A", "B", "C"), "::x1"), 1]))
  expect_equal(nrow(plot(r, type = "cv")$data), nrow(r$scores))
  f <- fit_sharing(models$Sparse, d, c(.08, .02))
  expect_error(plot(f, term = "x1"), "Select one")
  expect_equal(nrow(plot(f, term = "x1", s = .02)$data), 3L)
})
