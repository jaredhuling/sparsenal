#' sparsenal: Penalized Regression with Structured Convex and Nonconvex Penalties
#'
#' Fits penalized regression models that select individual predictors, select
#' groups of predictors, which may overlap, or fuse coefficients that are
#' neighbors in time, in space or on a graph. [sparsenal()] computes a solution
#' path over the tuning parameter, [cv.sparsenal()] chooses the tuning parameter
#' by cross-validation, and [infer()] computes intervals and p-values that
#' account for selection. [sparsenal_capabilities()] lists the penalties
#' available for each response type.
#'
#' Most solution paths are computed with active-set Newton methods or coordinate
#' descent. The semismooth Newton augmented Lagrangian (SSNAL) method, after
#' which the package is named, is used for trend filtering, the spike-and-slab
#' lasso and several other cases. Each solution is checked against the optimality
#' conditions of the original problem.
#'
#' @keywords internal
#' @importFrom Rcpp evalCpp
#' @importFrom methods as
#' @importFrom stats predict coef sd
#' @useDynLib sparsenal, .registration = TRUE
"_PACKAGE"
