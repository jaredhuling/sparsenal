# Products with the design and look-ups of the penalty matrix that repeat within
# one path. The solver, the exact-zero step, the penalty dual and the audit of a
# point all need X b and X's for the same b and s. While a path is running, the
# last few products with its design are kept and returned when the matrix and the
# vector are identical; other calls compute as usual. The products use the dense
# copy of the design when the path has one.
.robust_memo <- new.env(parent = emptyenv())
.robust_memo$path <- NULL

# Starts the products of a path; returns the previous ones for .robust_memo_end().
.robust_memo_begin <- function(aug) {
  old <- .robust_memo$path
  path <- new.env(parent = emptyenv())
  path$X <- aug$X; path$dense <- NULL
  path$xb <- path$xs <- path$select <- path$columns <- list()
  .robust_memo$path <- path
  old
}
.robust_memo_end <- function(old) .robust_memo$path <- old

.robust_memo_get <- function(path, kind, key, compute, keep = 4L) {
  for (e in path[[kind]]) if (identical(e$key, key)) return(e$value)
  value <- compute()
  path[[kind]] <- c(list(list(key = key, value = value)), utils::head(path[[kind]], keep - 1L))
  value
}

# X b and X's as numeric vectors.
.robust_xb <- function(X, b) {
  path <- .robust_memo$path; b <- as.numeric(b)
  if (is.null(path) || !identical(X, path$X)) return(as.numeric(X %*% b))
  .robust_memo_get(path, "xb", b, function() if (is.null(path$dense)) as.numeric(X %*% b) else .robust_dense_xb_cpp(path$dense, b))
}
.robust_xs <- function(X, s) {
  path <- .robust_memo$path; s <- as.numeric(s)
  if (is.null(path) || !identical(X, path$X)) return(as.numeric(Matrix::crossprod(X, s)))
  .robust_memo_get(path, "xs", s, function() if (is.null(path$dense)) as.numeric(Matrix::crossprod(X, s)) else .robust_dense_xs_cpp(path$dense, s))
}
# Columns U of X as a dense matrix.
.robust_columns <- function(X, U) {
  path <- .robust_memo$path; compute <- function() as.matrix(X[, U, drop = FALSE])
  if (is.null(path) || !identical(X, path$X)) return(compute())
  .robust_memo_get(path, "columns", U, compute, 1L)
}
