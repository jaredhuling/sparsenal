# Some tests compare two routes that do the same arithmetic. R's own reference
# BLAS gives them the same bits. Optimized libraries choose their code by the
# processor and the alignment of the data, and repeated calls agree to rounding.
reference_blas <- function() grepl("libRblas", extSoftVersion()[["BLAS"]], fixed = TRUE)

expect_same <- function(a, b, ...) {
  if (reference_blas()) expect_identical(a, b, ...) else expect_equal(a, b, tolerance = 1e-12, ...)
}

# Cross-validation results: the residuals of the folds are near rounding error,
# so with an optimized library only their size is compared.
expect_same_cv <- function(a, b, ...) {
  if (reference_blas()) return(expect_identical(a, b, ...))
  expect_identical(a$fold_diagnostics$certified, b$fold_diagnostics$certified, ...)
  expect_lt(max(abs(a$fold_diagnostics$kkt - b$fold_diagnostics$kkt), na.rm = TRUE), 1e-8)
  a$fold_diagnostics <- b$fold_diagnostics <- NULL
  expect_equal(a, b, tolerance = 1e-10, ...)
}
