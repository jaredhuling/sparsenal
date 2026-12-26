additive_failure_fixture <- function() {
  x <- sparsenal:::.sam_local_seed(401L, function() {
    matrix(rnorm(48), nrow = 24L, dimnames = list(NULL, c("x1", "x2")))
  })
  y <- sparsenal:::.sam_local_seed(402L, function() rnorm(24L))
  list(x = x, y = y, foldid = rep(1:2, each = 12L))
}

additive_failure_config <- function(...) {
  utils::modifyList(list(interior = 0L, lambda_fraction = c(1, 0.2),
    curvature_fraction = 0, linear_candidate = TRUE, gamma = 3, tau = 1,
    tol = 1e-16, maxit = 1L), list(...))
}

test_that("no eligible tuning candidate retains every fold and solver attempt", {
  # rounding on some platforms meets even a tolerance of 1e-16
  testthat::local_mocked_bindings(.sam_acceptable = function(...) FALSE, .package = "sparsenal")
  z <- additive_failure_fixture()
  failure <- tryCatch(sparsenal:::.sam_select(z$x, z$y, z$foldid,
    config = additive_failure_config()), error = identity)
  expect_s3_class(failure, "sparsenal_additive_selection_error")
  expect_identical(dim(failure$candidates), c(4L, 7L))
  expect_true(all(!failure$candidates$eligible))
  expect_true(all(nzchar(failure$candidates$error)))
  expect_setequal(failure$ledger$fold, c(0, 1, 2))
  expect_equal(nrow(failure$ledger), 12L)
  expect_true(any(!failure$ledger$converged))
  expect_length(failure$candidate_errors, 4L)
})

test_that("all failed capacities aggregate full candidate and fold ledgers", {
  # rounding on some platforms meets even a tolerance of 1e-16
  testthat::local_mocked_bindings(.sam_acceptable = function(...) FALSE, .package = "sparsenal")
  z <- additive_failure_fixture()
  failure <- tryCatch(sparsenal:::.sam_select_basis(z$x, z$y, z$foldid,
    interior_grid = c(0L, 1L), config = additive_failure_config()), error = identity)
  expect_s3_class(failure, "sparsenal_additive_selection_error")
  expect_setequal(failure$candidates$basis_size, c(0L, 1L))
  expect_equal(nrow(failure$candidates), 8L)
  expect_setequal(failure$ledger$fold, c(0, 1, 2))
  expect_equal(as.integer(table(failure$ledger$basis_size, failure$ledger$fold)),
               rep(4L, 6L))
  expect_length(failure$basis_errors, 2L)
})

test_that("partial capacity failure keeps failed-fold rows beside successful fits", {
  z <- additive_failure_fixture()
  original_select <- getFromNamespace(".sam_select", "sparsenal")
  acceptable <- getFromNamespace(".sam_acceptable", "sparsenal")
  failing <- FALSE
  testthat::local_mocked_bindings(.sam_acceptable = function(...) !failing && acceptable(...),
    .sam_select = function(x, u, foldid, penalty, config) {
    failing <<- config$interior == 0L
    if (failing) {
      config$tol <- 1e-16
      config$maxit <- 1L
    } else {
      config$tol <- 1e-7
      config$maxit <- 300L
    }
    original_select(x, u, foldid, penalty, config)
  }, .package = "sparsenal")

  selected <- sparsenal:::.sam_select_basis(z$x, z$y, z$foldid,
    interior_grid = c(0L, 1L), config = additive_failure_config(tol = 1e-7, maxit = 300L))
  ledger <- selected$basis_ledger
  failed <- ledger[ledger$basis_size == 0L, , drop = FALSE]
  expect_true(any(selected$basis_candidates$basis_size == 0L &
                  !selected$basis_candidates$eligible))
  expect_identical(unname(selected$basis_errors[["0"]]),
                   "No numerically eligible tuning candidate")
  expect_equal(nrow(failed), 12L)
  expect_setequal(failed$fold, c(0, 1, 2))
  expect_true(any(!failed$converged))
  expect_true(all(ledger$basis_size == 1L | ledger$basis_size == 0L))
  expect_true(selected$basis_selection$fit_attempts[["0"]] == 12L)
})

test_that("a later fold preparation error preserves earlier and later attempts", {
  x <- sparsenal:::.sam_local_seed(501L, function() {
    matrix(rnorm(60), nrow = 30L, dimnames = list(NULL, c("x1", "x2")))
  })
  y <- sparsenal:::.sam_local_seed(502L, function() rnorm(30L))
  original_path <- getFromNamespace(".sam_selection_path", "sparsenal")
  calls <- 0L
  testthat::local_mocked_bindings(.sam_selection_path = function(x, y, newx, penalty, config) {
    calls <<- calls + 1L
    if (calls == 2L) stop("mocked constant-predictor preparation error", call. = FALSE)
    original_path(x, y, newx, penalty, config)
  }, .package = "sparsenal")

  failure <- tryCatch(sparsenal:::.sam_select(x, y, rep(1:3, each = 10L),
    config = additive_failure_config(tol = 1e-7, maxit = 300L)), error = identity)
  expect_s3_class(failure, "sparsenal_additive_selection_error")
  expect_identical(calls, 4L)
  expect_true(all(!failure$candidates$eligible))
  expect_match(failure$fold_errors[["2"]], "mocked constant-predictor preparation error")
  expect_true(all(grepl("fold 2: mocked constant-predictor preparation error",
                        failure$candidates$error, fixed = TRUE)))
  expect_true(sum(failure$ledger$fold == 1L) > 1L)
  expect_true(sum(failure$ledger$fold == 3L) > 1L)
  expect_true(sum(failure$ledger$fold == 0L) > 1L)
  failed_fold <- failure$ledger[failure$ledger$fold == 2L, , drop = FALSE]
  expect_equal(nrow(failed_fold), 1L)
  expect_identical(failed_fold$start, "preparation")
  expect_match(failed_fold$error, "mocked constant-predictor preparation error")
})

test_that("public diagnostics retain preparation failures without blank rows", {
  z <- additive_failure_fixture()
  original_select <- getFromNamespace(".sam_select", "sparsenal")
  testthat::local_mocked_bindings(.sam_select = function(x, u, foldid, penalty, config) {
    if (config$interior == 0L) stop("test preparation failure")
    original_select(x, u, foldid, penalty, config)
  }, .package = "sparsenal")
  expect_warning(f <- fit_additive(y ~ x1 + x2, data.frame(y = z$y, z$x),
    inference = FALSE, interior = c(0, 1), foldid = z$foldid,
    lambda_fraction = c(1, .2), curvature_fraction = 0, maxit = 300),
    "capacity 0 \\(interior knots\\) was not evaluated: test preparation failure")
  expect_identical(f$selection$capacity_status$evaluated, c(FALSE, TRUE))
  d <- sparsenal_diagnostics(f)
  expect_false(anyNA(d$sample))
  expect_equal(d$error[d$sample == "preparation"], "test preparation failure")
  expect_false(any(d$selected[d$sample == "preparation"]))
})
