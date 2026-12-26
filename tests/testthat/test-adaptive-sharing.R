sharing_fixture <- function() {
  set.seed(261022)
  d <- data.frame(pop = rep(c("A", "B", "C"), c(19, 28, 43)),
    x1 = rnorm(90, 3, 2), x2 = rnorm(90, -2, 0.5),
    w = runif(90, 0.2, 2), offset = rnorm(90, sd = 0.2))
  d$y <- c(1, -1, 2)[match(d$pop, c("A", "B", "C"))] +
    0.7*d$x1 + c(0.2, 0.2, -1)[match(d$pop, c("A", "B", "C"))]*d$x2 +
    d$offset + rnorm(90, sd = 0.2)
  d$w[c(1, 25)] <- 0
  d
}
sharing_spec <- function(mode, standardize = TRUE, intercept = TRUE) {
  .structured_spec("y", c("x1", "x2"), population = "pop", population_levels = c("A", "B", "C"),
    sharing = mode, standardize = standardize, intercept = intercept, weight = "w", offset = "offset")
}

testthat::test_that("unpenalized baselines match independent weighted model matrices", {
  d <- sharing_fixture()
  for (intercept in c(TRUE, FALSE)) for (mode in c("pooled", "separate")) {
    f <- .fit_structured_model(.prepare_structured_model(sharing_spec(mode, intercept = intercept), d), 0)
    Z <- if (mode == "pooled") {
      if (intercept) stats::model.matrix(~0 + pop + x1 + x2, d) else as.matrix(d[c("x1", "x2")])
    } else {
      if (intercept) stats::model.matrix(~0 + pop + pop:x1 + pop:x2, d) else
        stats::model.matrix(~0 + pop:x1 + pop:x2, d)
    }
    ref <- stats::lm.wfit(Z, d$y - d$offset, d$w)
    expected <- as.numeric(Z %*% ref$coefficients) + d$offset
    testthat::expect_equal(as.numeric(.predict_structured_model(f, d)), expected, tolerance = 1e-10)
    testthat::expect_equal(f$objective, sum(d$w * (d$y - expected)^2) / (2*sum(d$w)), tolerance = 1e-12)
    testthat::expect_true(f$certified)
    testthat::expect_equal(nrow(f$fit_spec$model_context$D_raw), 0)
    testthat::expect_false(inherits(f, "sparsenal"))
    # Recover predictions entirely in original predictor and coefficient units.
    b <- .coef_structured_model(f)
    map <- f$fit_spec$model_context$coefficient_map
    manual <- vapply(seq_len(nrow(d)), function(i) {
      rows <- which(map$population == d$pop[i])
      sum(c(if (intercept) 1, d$x1[i], d$x2[i]) * b[rows, 1]) + d$offset[i]
    }, numeric(1))
    testthat::expect_equal(manual, expected, tolerance = 1e-10)
    testthat::expect_equal(dim(.predict_structured_model(f, d[FALSE, ])), c(0L, 1L))
  }
})

testthat::test_that("baseline fits preserve their meaning under scaling and zero weights", {
  d <- sharing_fixture()
  for (mode in c("pooled", "separate")) {
    f <- .fit_structured_model(.prepare_structured_model(sharing_spec(mode), d), 0)
    raw <- .fit_structured_model(.prepare_structured_model(sharing_spec(mode, FALSE), d), 0)
    testthat::expect_equal(.coef_structured_model(f), .coef_structured_model(raw), tolerance = 1e-10)
    b <- .coef_structured_model(f)
    if (mode == "pooled") for (term in c("x1", "x2"))
      testthat::expect_equal(unname(b[grepl(paste0("::", term, "$"), rownames(b)), 1]), rep(b[paste0("A::", term), 1], 3))
    testthat::expect_equal(f$audit$free_parameters, if (mode == "pooled") 5 else 9)
    d0 <- d; d0$y[d$w == 0] <- 1e8
    f0 <- .fit_structured_model(.prepare_structured_model(sharing_spec(mode), d0), 0)
    testthat::expect_identical(f$beta, f0$beta)
    d0$x1[d$w == 0] <- 1e200
    f0 <- .fit_structured_model(.prepare_structured_model(sharing_spec(mode), d0), 0)
    testthat::expect_identical(f$beta, f0$beta)
  }
})

testthat::test_that("baselines reject penalty ambiguity and unidentified effects", {
  testthat::expect_error(.structured_spec("y", "x", sharing = "pooled", sparsity = 1), "unpenalized")
  d <- sharing_fixture(); d$x2 <- d$x1
  for (mode in c("pooled", "separate"))
    testthat::expect_error(.fit_structured_model(.prepare_structured_model(sharing_spec(mode), d), 0), "rank deficient")
  p <- .prepare_structured_model(sharing_spec("pooled"), sharing_fixture())
  testthat::expect_error(.fit_structured_model(p, 0.01), "single lambda")
  for (bad in list("0", FALSE, matrix(0), 1i, NA_real_, Inf, numeric(), c(0, 0)))
    testthat::expect_error(.fit_structured_model(p, bad), "single lambda")
  constants <- data.frame(y = 1:4, x = c(0.1, 0.1, 0.3, 0.3),
    g = c("a", "a", "b", "b"), w = c(1, 2, 3, 4))
  for (standardize in c(FALSE, TRUE)) {
    s <- .structured_spec("y", "x", population = "g", weight = "w",
      standardize = standardize, sharing = "pooled")
    testthat::expect_error(.fit_structured_model(.prepare_structured_model(s, constants), 0), "rank deficient")
  }
})

testthat::test_that("baselines enter common-fold comparison once without tuning", {
  d <- sharing_fixture()
  candidates <- list(pooled = sharing_spec("pooled"), separate = sharing_spec("separate"),
    adaptive = .structured_spec("y", c("x1", "x2"), population = "pop",
      sparsity = 0.2, weight = "w", offset = "offset", standardize = TRUE,
      fusion = .model_fusion(rbind(c("A", "B"), c("B", "C")), axis = "population")))
  folds <- ave(seq_len(nrow(d)), d$pop, FUN = function(i) rep(1:3, length.out = length(i)))
  r <- .compare_structured_models(d, candidates, folds, c(0.1, 0.01))
  testthat::expect_equal(nrow(r$scores), 4L)
  testthat::expect_equal(nrow(r$ledger), 16L)
  testthat::expect_true(all(r$scores$eligible))
  testthat::expect_equal(r$candidate_grids$pooled, 0)
  testthat::expect_equal(r$candidate_grids$separate, 0)
  testthat::expect_equal(r$selected$lambda[r$selected$candidate == "pooled"], 0)
  testthat::expect_true(all(r$ledger$numerical_check[r$ledger$candidate == "pooled"] == "Unpenalized QR stationarity"))
  d$y[folds == 1] <- d$y[folds == 1] + 1000
  altered <- .compare_structured_models(d, candidates, folds, c(0.1, 0.01))
  for (mode in c("pooled", "separate")) {
    testthat::expect_identical(r$fits[[mode]][["1"]]$beta, altered$fits[[mode]][["1"]]$beta)
    testthat::expect_identical(r$preparations[[mode]][["1"]], altered$preparations[[mode]][["1"]])
  }
  # Rank deficiency remains visible and cannot be selected.
  d$x2 <- d$x1
  bad <- .compare_structured_models(d, candidates[1:2], folds, c(0.1, 0.01))
  testthat::expect_true(is.na(bad$winner))
  testthat::expect_true(all(grepl("rank deficient", bad$ledger$reason)))
})
