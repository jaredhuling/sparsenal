# Methods for the generics tidy() and glance(), registered when the package
# generics (or broom, which reexports them) is loaded.

#' Tidy data frames of fits, cross-validation curves and inference
#'
#' Methods for `tidy()` and `glance()` of the packages generics and broom. The
#' columns have the names that broom uses for `glmnet` objects.
#'
#' @param x a fit from [sparsenal()], a result of [cv.sparsenal()], or a result
#'   of [infer()].
#' @param return_zeros if `TRUE`, the rows of `tidy()` include coefficients
#'   equal to zero.
#' @param ... ignored.
#' @return `tidy()` returns a data frame.
#'   \describe{
#'   \item{Fit}{One row for each nonzero coefficient at each value of the tuning
#'     parameter: `term`, `step` (the position in the path), `estimate`,
#'     `lambda` and `dev.ratio`, the fraction of the null deviance explained.}
#'   \item{Cross-validation}{One row for each value of the tuning parameter:
#'     `lambda`, `estimate` (the mean of the error measure), `std.error`,
#'     `conf.low` and `conf.high` (one standard error below and above the mean)
#'     and `nzero`.}
#'   \item{Inference}{The table of estimates, standard errors, p-values and
#'     confidence intervals.}
#'   }
#'   `glance()` returns a data frame with one row. For a fit, the columns are
#'   `nulldev`, `npasses`, `nobs`, `nlambda` and `certified`, the number of
#'   values of `lambda` at which the solution meets the tolerance. For
#'   cross-validation they are `lambda.min`, `lambda.1se`, `measure` and `nobs`.
#' @examples
#' set.seed(20261225)
#' x <- matrix(rnorm(100 * 10), 100)
#' y <- x[, 1] + rnorm(100)
#' cv <- cv.sparsenal(x, y)
#' if (requireNamespace("generics", quietly = TRUE)) {
#'   print(head(generics::tidy(cv)))
#'   print(generics::glance(cv))
#' }
#' @name tidy.sparsenal
NULL

.tidy_path <- function(x, return_zeros) {
  b <- as.matrix(x$beta)
  terms <- rownames(b) %||% paste0("V", seq_len(nrow(b)))
  if (length(x$a0) == ncol(b)) { b <- rbind(as.numeric(x$a0), b); terms <- c("(Intercept)", terms) }
  keep <- which(if (return_zeros) rep(TRUE, length(b)) else as.vector(b) != 0)
  step <- (keep - 1L) %/% nrow(b) + 1L
  ratio <- x$dev.ratio
  if (is.null(ratio)) { ratio <- .fit_training_deviance(x); if (!is.null(ratio)) ratio <- ratio / 100 }
  data.frame(term = terms[(keep - 1L) %% nrow(b) + 1L], step = step, estimate = as.vector(b)[keep],
             lambda = x$lambda[step], dev.ratio = if (is.null(ratio)) NA_real_ else ratio[step], stringsAsFactors = FALSE)
}
.tidy_nobs <- function(x) as.integer(x$n %||% unname(x$fit_spec$dimensions["n"]) %||% NA)

#' @rdname tidy.sparsenal
#' @exportS3Method generics::tidy
tidy.sparsenal <- function(x, return_zeros = FALSE, ...) .tidy_path(x, return_zeros)
#' @rdname tidy.sparsenal
#' @exportS3Method generics::tidy
tidy.sparsenal_cox <- function(x, return_zeros = FALSE, ...) .tidy_path(x, return_zeros)
#' @rdname tidy.sparsenal
#' @exportS3Method generics::tidy
tidy.cv.sparsenal <- function(x, ...)
  data.frame(lambda = x$lambda, estimate = x$cvm, std.error = x$cvsd, conf.low = x$cvlo %||% (x$cvm - x$cvsd),
             conf.high = x$cvup %||% (x$cvm + x$cvsd), nzero = as.integer(x$nzero))
#' @rdname tidy.sparsenal
#' @exportS3Method generics::tidy
tidy.sparsenal_psi <- function(x, ...) as.data.frame(x$table)

.glance_path <- function(x)
  data.frame(nulldev = if (length(x$nulldev)) as.numeric(x$nulldev)[1L] else NA_real_, npasses = as.numeric(sum(x$npasses)),
             nobs = .tidy_nobs(x), nlambda = length(x$lambda), certified = sum(x$certified %in% TRUE))
.glance_cv <- function(x, fit)
  data.frame(lambda.min = x$lambda.min, lambda.1se = x$lambda.1se, measure = as.character(x$name), nobs = .tidy_nobs(fit),
             stringsAsFactors = FALSE)

#' @rdname tidy.sparsenal
#' @exportS3Method generics::glance
glance.sparsenal <- function(x, ...) .glance_path(x)
#' @rdname tidy.sparsenal
#' @exportS3Method generics::glance
glance.sparsenal_cox <- function(x, ...) .glance_path(x)
#' @rdname tidy.sparsenal
#' @exportS3Method generics::glance
glance.cv.sparsenal <- function(x, ...) .glance_cv(x, x$sparsenal.fit)
