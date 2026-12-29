# Many tests compare two routes that do the same arithmetic. R's own reference
# BLAS gives them the same bits. Optimized libraries choose their code by the
# processor and the alignment of the data, so repeated calls agree only to
# rounding. With such a library, numbers in double precision are compared to
# 1e-9 (relative to the largest value when that exceeds one), and everything
# else, including attributes, types and missing values, is still compared
# exactly (functions by their arguments and body, environments by content).
# The package's own use of Apple's library (apple_products.h) counts as one.
# Exact comparisons are a check during development; on CRAN all of them allow
# for rounding.
reference_blas <- function()
  identical(Sys.getenv("NOT_CRAN"), "true") && !isTRUE(sparsenal:::apple_products_cpp(NA)) &&
    grepl("libRblas", extSoftVersion()[["BLAS"]], fixed = TRUE)

same_to_rounding <- function(a, b, tolerance = 1e-9) {
  if (identical(a, b)) return(TRUE)
  if (is.function(a) && is.function(b)) return(isTRUE(all.equal(a, b, check.environment = FALSE)))
  if (is.environment(a) || is.language(a)) return(isTRUE(all.equal(a, b)))
  if (isS4(a) && isS4(b)) {
    if (!identical(class(a), class(b))) return(FALSE)
    parts <- methods::slotNames(a)
    return(all(vapply(parts, function(s) same_to_rounding(methods::slot(a, s), methods::slot(b, s), tolerance), logical(1))))
  }
  if (typeof(a) != typeof(b) || length(a) != length(b)) return(FALSE)
  if (!same_to_rounding(attributes(a), attributes(b), tolerance)) return(FALSE)
  if (is.list(a)) return(all(vapply(seq_along(a), function(i) same_to_rounding(a[[i]], b[[i]], tolerance), logical(1))))
  if (!is.double(a)) return(FALSE)
  a <- as.numeric(unclass(a)); b <- as.numeric(unclass(b))
  if (!identical(is.na(a), is.na(b)) || !identical(is.finite(a), is.finite(b))) return(FALSE)
  finite <- is.finite(a)
  identical(a[!finite], b[!finite]) &&
    (!any(finite) || max(abs(a[finite] - b[finite])) <= tolerance * max(1, abs(b[finite])))
}

expect_identical <- function(object, expected, info = NULL, label = NULL, expected.label = NULL, ...) {
  if (is.null(label)) label <- deparse1(substitute(object))
  if (is.null(expected.label)) expected.label <- deparse1(substitute(expected))
  if (reference_blas())
    return(testthat::expect_identical(object, expected, info = info, label = label, expected.label = expected.label, ...))
  testthat::expect_true(same_to_rounding(object, expected), info = info,
                        label = paste(label, "equal to", expected.label, "up to rounding"))
  invisible(object)
}
expect_same <- expect_identical

# Cross-validation results: the residuals of the folds are near rounding error,
# so with an optimized library only their size is compared.
expect_same_cv <- function(a, b, ...) {
  if (reference_blas()) return(expect_identical(a, b, ...))
  expect_identical(a$fold_diagnostics$certified, b$fold_diagnostics$certified, ...)
  expect_lt(max(abs(a$fold_diagnostics$kkt - b$fold_diagnostics$kkt), na.rm = TRUE), 1e-8)
  a$fold_diagnostics <- b$fold_diagnostics <- NULL
  expect_identical(a, b, ...)
}
