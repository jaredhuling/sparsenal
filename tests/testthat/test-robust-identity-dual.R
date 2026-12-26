test_that("coefficient-selecting penalty matrices are recognized", {
  p <- 6
  sel <- function(D) sparsenal:::.robust_selection_columns(D)
  expect_identical(sel(Matrix::Diagonal(p)), 1:6)
  expect_identical(sel(Matrix::sparseMatrix(1:p, 1:p, x = 1)), 1:6)
  expect_identical(sel(cbind(0, diag(p))), 2:7)                    # unpenalized intercept
  expect_identical(sel(Matrix::sparseMatrix(1:3, c(5, 2, 7), x = 1, dims = c(3, 7))), c(5L, 2L, 7L))
  expect_null(sel(Matrix::Diagonal(p, 2)))
  expect_null(sel(fusion_matrix_1d(p)))
  expect_null(sel(Matrix::sparseMatrix(c(1, 2), c(3, 3), x = 1, dims = c(2, 4))))   # same column twice
})

test_that("the selection dual point is feasible and certifies wide Huber lasso and group fits", {
  set.seed(20261028)
  n <- 60; p <- 200
  x <- matrix(rnorm(n * p), n, p); beta <- c(rep(1.5, 5), numeric(p - 5))
  y <- 0.5 + drop(x %*% beta) + rt(n, 3); y[1:6] <- y[1:6] + 15
  for (pen in c("lasso", "group")) {
    args <- list(x = x, y = y, penalty = pen, alpha = 0.1)
    if (pen == "group") args$groups <- rep(seq_len(p / 5), each = 5)
    f <- do.call(fit_robust, exported_args(args, robust = TRUE))
    expect_identical(f$status, "validated_numerically")
    expect_identical(f$audit$projection_reason, "selection_penalty")
    expect_lte(f$audit$dual_equality_residual, 1e-10)
    expect_lte(f$audit$dual_box_residual, 1e-12)
    # Weak duality: the dual value cannot exceed the primal objective.
    expect_lte(f$audit$dual_value, f$audit$objective + 1e-8 * (1 + abs(f$audit$objective)))
    expect_lte(abs(f$audit$relative_dual_gap), 1e-6)
  }
})
