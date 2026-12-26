# Self-contained fixtures; runner attaches sparsenal and sources M01/M02 first.
comparison_fixture <- function(weight = FALSE) {
  set.seed(1048)
  d <- data.frame(pop = rep(c("A", "B", "C"), each = 12L),
    x1 = rnorm(36L, 2, 1), x2 = rnorm(36L, -1, 0.6))
  d$y <- d$x1 + c(0.4, 0.4, -0.7)[match(d$pop, c("A", "B", "C"))] * d$x2 + rnorm(36L, sd = 0.3)
  if (weight) d$w <- 1
  spec <- .structured_spec("y", c("x1", "x2"), population = "pop", population_levels = c("A", "B", "C"),
    sparsity = 1, standardize = TRUE, weight = if (weight) "w" else NULL,
    fusion = .model_fusion(rbind(c("A", "B"), c("B", "C")), axis = "population", weights = 0.5))
  list(data = d, candidates = list(example = spec), folds = rep(1:3, 12L), grid = c(0.02, 0.005))
}
compare_fixture <- function(a, ...) .compare_structured_models(a$data, a$candidates, a$folds, a$grid, ...)

testthat::test_that("explicit fold labels and candidate names have strict guards", {
  a <- comparison_fixture()
  for (bad in list(matrix(a$folds), as.list(a$folds), as.complex(a$folds),
                   replace(a$folds, 1, Inf), replace(a$folds, 1, NaN),
                   replace(a$folds, 1, NA), replace(as.character(a$folds), 1, ""))) {
    b <- a; b$folds <- bad
    testthat::expect_error(compare_fixture(b), "explicit fold")
  }
  b <- a; b$folds <- replace(as.character(a$folds), 1, ".full")
  testthat::expect_error(compare_fixture(b), "reserved")
  for (name in c(NA_character_, "")) {
    b <- a; names(b$candidates) <- name
    testthat::expect_error(compare_fixture(b), "named list")
  }
  b <- a; b$folds <- factor(b$folds)
  testthat::expect_true(all(compare_fixture(b)$scores$eligible))
})

testthat::test_that("lambda grids reject malformed and nonpositive inputs", {
  a <- comparison_fixture()
  for (bad in list(as.complex(a$grid), matrix(a$grid), as.list(a$grid),
                   c(0.02, Inf), c(0.02, NA), c(0.02, 0), c(0.02, -1), c(0.02, 0.02))) {
    b <- a; b$grid <- bad
    testthat::expect_error(compare_fixture(b), "lambda grid")
  }
})

testthat::test_that("ordered native paths preserve tiny distinct lambda identities", {
  a <- comparison_fixture(); a$grid <- c(1e-20, 2e-20)
  r <- compare_fixture(a)
  testthat::expect_true(all(r$scores$eligible))
  testthat::expect_equal(nrow(r$ledger), 8L)
  testthat::expect_setequal(r$scores$lambda, a$grid)
  # One nearly equal lambda in a returned native path must not stand in for another.
  shifted <- function(p, lambda) {
    f <- .fit_structured_model(p, lambda); f$lambda[1] <- f$lambda[1] * (1 + 1e-12); f
  }
  r <- compare_fixture(a, fit_fun = shifted)
  testthat::expect_equal(sum(!r$scores$eligible), 1L)
  testthat::expect_true(all(grepl("mismatches", r$ledger$reason[!r$ledger$certified_finite])))
  rounded <- function(p, lambda) {
    f <- .fit_structured_model(p, lambda)
    f$lambda <- lambda * (1 + .Machine$double.eps)
    f$certified[1L] <- FALSE
    f
  }
  r <- compare_fixture(a, fit_fun = rounded)
  testthat::expect_false(r$scores$eligible[r$scores$lambda == 2e-20])
  testthat::expect_true(r$scores$eligible[r$scores$lambda == 1e-20])
  testthat::expect_true(all(r$ledger$reason[r$ledger$lambda == 2e-20] == "Native fit is not certified"))
  testthat::expect_true(all(r$ledger$native_lambda != r$ledger$lambda))
  short <- function(p, lambda) .fit_structured_model(p, min(lambda))
  r <- compare_fixture(a, fit_fun = short)
  testthat::expect_false(r$scores$eligible[r$scores$lambda == 2e-20])
  testthat::expect_true(r$scores$eligible[r$scores$lambda == 1e-20])
  testthat::expect_true(all(grepl("absent", r$ledger$reason[r$ledger$lambda == 2e-20])))
  near <- function(p, lambda) {
    f <- .fit_structured_model(p, lambda); f$lambda <- lambda * (1 + .Machine$double.eps); f
  }
  r <- compare_fixture(a, fit_fun = near)
  testthat::expect_true(all(r$scores$eligible))
})

testthat::test_that("held-out response changes preserve fold training and fits", {
  a <- comparison_fixture(); r <- compare_fixture(a)
  held <- which(a$folds == 1L); a$data$y[held] <- a$data$y[held] + 1000
  altered <- compare_fixture(a)
  testthat::expect_identical(r$preparations$example[["1"]], altered$preparations$example[["1"]])
  testthat::expect_identical(r$fits$example[["1"]]$beta, altered$fits$example[["1"]]$beta)
  testthat::expect_true(all(altered$ledger$validation_mse[altered$ledger$fold == "1" & altered$ledger$stage == "fold"] > 1e5, na.rm = TRUE))
  testthat::expect_true(all(is.na(r$ledger$validation_mse[r$ledger$stage == "full"])))
})

testthat::test_that("uncertified, nonfinite, and thrown failures remain in the ledger", {
  a <- comparison_fixture(); calls <- 0L
  injected <- function(p, lambda) {
    calls <<- calls + 1L; f <- .fit_structured_model(p, lambda)
    if (calls == 1L) f$certified[1L] <- FALSE
    if (calls == 4L) f$beta[1L, 2L] <- NA_real_
    f
  }
  r <- compare_fixture(a, fit_fun = injected)
  testthat::expect_equal(nrow(r$ledger), 8L)
  testthat::expect_equal(sum(!r$ledger$certified_finite), 2L)
  testthat::expect_false(any(r$scores$eligible))
  testthat::expect_true(all(nzchar(r$ledger$reason[!r$ledger$certified_finite])))
  testthat::expect_true(is.na(r$winner))
  r <- compare_fixture(a, fit_fun = function(p, lambda) stop("injected solver failure"))
  testthat::expect_equal(nrow(r$ledger), 8L)
  testthat::expect_true(all(r$ledger$reason == "injected solver failure"))
  testthat::expect_false(any(r$scores$eligible))
})

testthat::test_that("held-out weight mass must be finite", {
  a <- comparison_fixture(weight = TRUE)
  # Each individual weight is finite, while one validation fold's total overflows.
  a$data$w[which(a$folds == 1L)[1:2]] <- .Machine$double.xmax * 0.75
  r <- compare_fixture(a)
  rows <- r$ledger$stage == "fold" & !is.na(r$ledger$fold) & r$ledger$fold == "1"
  testthat::expect_true(all(!r$ledger$certified_finite[rows]))
  testthat::expect_true(all(grepl("held-out", r$ledger$reason[rows])))
  testthat::expect_false(any(r$scores$eligible))
})
