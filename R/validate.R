# Internal input-validation helpers. These are no-ops on already-valid input
# (a clean numeric matrix x, an in-domain numeric y): no coercion message, no
# numeric change. 

#' Resolve a family argument to its character family name
#' @keywords internal
.family_name <- function(family) {
  if (is.character(family)) return(family[1])
  if (is.function(family)) family <- family()
  if (inherits(family, "family")) {
    nm <- .native_family_name(family)
    # Tweedie objects: report the stats family for the integer powers that
    # glm_family_spec maps to it, and keep var.power for response checks.
    if (identical(nm, "Tweedie")) {
      vp <- tryCatch(.tweedie_powers(family)[["var_power"]], error = function(e) NA_real_)
      target <- c("0" = "gaussian", "1" = "poisson", "2" = "Gamma",
                  "3" = "inverse.gaussian")[as.character(vp)]
      if (!is.na(target)) return(unname(target))
      return(structure(nm, var_power = vp))
    }
    return(nm)
  }
  NA_character_
}

#' Is this the ordinary Gaussian identity-link model?
#' @keywords internal
#' @noRd
.is_gaussian_identity <- function(family) {
  if (is.character(family))
    return(length(family) >= 1L && identical(family[1L], "gaussian"))
  if (is.function(family)) family <- family()
  inherits(family, "family") &&
    identical(family$family, "gaussian") &&
    identical(family$link, "identity")
}

#' Validate/coerce the response y for a family; returns a numeric vector
#' @keywords internal
.validate_y <- function(y, family_name) {
  if (is.matrix(y) || is.data.frame(y)) {
    if (ncol(y) == 1L) {
      # An n x 1 matrix (e.g. the common y <- X %*% beta idiom) is a vector in
      # disguise; flatten it as as.numeric() always did. Only a genuine
      # multi-column y is unsupported.
      y <- as.numeric(y[, 1L])
    } else if (identical(family_name, "binomial")) {
      stop("two-column binomial y (successes/failures) is not yet supported; ",
           "pass a 0/1 vector.", call. = FALSE)
    } else {
      stop("matrix y with more than one column is not supported; ",
           "pass a numeric vector.", call. = FALSE)
    }
  }
  if (is.factor(y)) {
    if (identical(family_name, "binomial")) {
      if (nlevels(y) != 2L)
        stop(sprintf("binomial y factor must have exactly 2 levels; got %d.",
                     nlevels(y)), call. = FALSE)
      lev <- levels(y)
      message(sprintf("binomial y: level '%s' -> 0, '%s' -> 1", lev[1], lev[2]))
      return(as.numeric(as.integer(y) - 1L))
    }
    stop(sprintf("y is a factor but family '%s' expects a numeric response.",
                 family_name), call. = FALSE)
  }
  y <- as.numeric(y)
  if (length(y) == 0L)
    stop("y must contain at least one observation.", call. = FALSE)
  if (anyNA(y) || any(!is.finite(y)))
    stop("y must contain only finite, non-missing values.", call. = FALSE)
  if (identical(family_name, "binomial")) {
    bad <- !(y %in% c(0, 1))
    if (any(bad))
      stop(sprintf("binomial y must be in {0,1}; got other values (e.g. %s).",
                   paste(utils::head(unique(y[bad]), 3L), collapse = ", ")),
           call. = FALSE)
  } else if (identical(family_name, "poisson")) {
    if (any(y < 0, na.rm = TRUE))
      stop("poisson y must be non-negative.", call. = FALSE)
  } else if (identical(family_name, "Gamma")) {
    if (any(y <= 0, na.rm = TRUE))
      stop("Gamma y must be strictly positive.", call. = FALSE)
  } else if (identical(family_name, "inverse.gaussian")) {
    if (any(y <= 0, na.rm = TRUE))
      stop("inverse Gaussian y must be strictly positive.", call. = FALSE)
  } else if (identical(family_name, "negbin")) {
    if (any(y < 0, na.rm = TRUE))
      stop("negative binomial y must be non-negative.", call. = FALSE)
  } else if (identical(as.vector(family_name), "Tweedie")) {
    vp <- attr(family_name, "var_power")
    if (isTRUE(vp >= 2) && any(y <= 0, na.rm = TRUE))
      stop("Tweedie y must be strictly positive when var.power >= 2.", call. = FALSE)
    if (any(y < 0, na.rm = TRUE))
      stop("Tweedie y must be non-negative.", call. = FALSE)
  }
  y
}

# TRUE when every entry of x is finite and not missing. Double and integer
# storage are checked in one native pass (src/utilities.cpp);
# otherwise, or with SSNAL_NATIVE_STANDARDIZE=0 or options(sparsenal.lean =
# FALSE), by the range: it is finite exactly when every entry is (NA, NaN and
# Inf all propagate), without allocating an n x p logical matrix.
.all_finite_x <- function(x) {
  if ((is.double(x) || is.integer(x)) && !isFALSE(getOption("sparsenal.lean")) &&
      !identical(Sys.getenv("SSNAL_NATIVE_STANDARDIZE"), "0"))
    return(dense_all_finite_cpp(x))
  !(anyNA(x) || (length(x) && !all(is.finite(range(x)))))
}

#' Validate/coerce a design; preserve sparse storage only for supported consumers
#' @keywords internal
.validate_x <- function(x, preserve_sparse = FALSE, allow_empty_rows = FALSE) {
  if (isTRUE(preserve_sparse) && methods::is(x, "sparseMatrix"))
    return(.as_dgC_matrix(x, name = "x", allow_empty_rows = allow_empty_rows))
  if (is.data.frame(x)) {
    num <- vapply(x, is.numeric, logical(1))
    if (!all(num))
      stop(sprintf(paste0("x columns must be numeric; non-numeric: %s. ",
                          "Expand factors first, e.g. with model.matrix()."),
                   paste(sprintf('"%s"', names(x)[!num]), collapse = ", ")),
           call. = FALSE)
    x <- data.matrix(x)
  }
  x <- as.matrix(x)
  if (!is.numeric(x))
    stop(sprintf("x must be numeric; got a %s matrix.", typeof(x)), call. = FALSE)
  if (length(dim(x)) != 2L || nrow(x) < as.integer(!allow_empty_rows) || ncol(x) < 1L)
    stop("x must have at least one row and one column.", call. = FALSE)
  if (!.all_finite_x(x))
    stop("x must contain only finite, non-missing values.", call. = FALSE)
  # R numeric matrices include integer storage; native zero-copy Eigen maps
  # require doubles. Normalize here for raw-design structured routes as well.
  # The assignment copies the matrix even when it is already double.
  if (typeof(x) != "double") storage.mode(x) <- "double"
  x
}

#' Validate GLM observation weights and offsets
#' @keywords internal
#' @noRd
.validate_observation_args <- function(weights, offset, n) {
  if (!is.null(weights)) {
    if (!is.numeric(weights) || length(weights) != n)
      stop(sprintf("weights must be numeric with length n = %d.", n),
           call. = FALSE)
    if (anyNA(weights) || any(!is.finite(weights)) || any(weights < 0) ||
        sum(weights) <= 0)
      stop("weights must be finite, nonnegative, and have positive sum.",
           call. = FALSE)
    weights <- as.double(weights)
  }
  if (!is.null(offset)) {
    if (!is.numeric(offset) || length(offset) != n)
      stop(sprintf("offset must be numeric with length n = %d.", n),
           call. = FALSE)
    if (anyNA(offset) || any(!is.finite(offset)))
      stop("offset must contain only finite, non-missing values.",
           call. = FALSE)
    offset <- as.double(offset)
  }
  list(weights = weights, offset = offset)
}

#' Validate path construction and solver scalar controls
#' @keywords internal
#' @noRd
.validate_path_controls <- function(lambda, nlambda, lambda_min_ratio, tol,
                                    sigma_max, fdev, devmax) {
  if (!is.null(lambda)) {
    lambda <- as.numeric(lambda)
    if (length(lambda) == 0L || anyNA(lambda) ||
        any(!is.finite(lambda)) || any(lambda <= 0))
      stop("lambda must be a non-empty vector of finite positive values.",
           call. = FALSE)
  }
  if (length(nlambda) != 1L || !is.finite(nlambda) ||
      nlambda < 1 || nlambda != as.integer(nlambda))
    stop("nlambda must be a positive integer.", call. = FALSE)
  if (!is.null(lambda_min_ratio) &&
      (length(lambda_min_ratio) != 1L || !is.finite(lambda_min_ratio) ||
       lambda_min_ratio <= 0 || lambda_min_ratio > 1))
    stop("lambda_min_ratio must be a finite scalar in (0, 1].", call. = FALSE)
  if (length(tol) != 1L || !is.finite(tol) || tol <= 0)
    stop("tol must be a finite positive scalar.", call. = FALSE)
  if (!is.null(sigma_max) &&
      (length(sigma_max) != 1L || !is.finite(sigma_max) || sigma_max <= 0))
    stop("sigma_max must be a finite positive scalar.", call. = FALSE)
  if (length(fdev) != 1L || !is.finite(fdev) || fdev < 0)
    stop("fdev must be a finite nonnegative scalar.", call. = FALSE)
  if (length(devmax) != 1L || !is.finite(devmax) || devmax < 0)
    stop("devmax must be a finite nonnegative scalar.", call. = FALSE)
  lambda
}

#' Reject response configurations with no estimable likelihood direction
#' @keywords internal
#' @noRd
.validate_response_degeneracy <- function(y, family_name, weights = NULL) {
  active <- if (is.null(weights)) rep(TRUE, length(y)) else weights > 0
  ya <- y[active]
  if (identical(family_name, "binomial") && length(unique(ya)) < 2L)
    stop("binomial y must contain both 0 and 1 among positive-weight observations.",
         call. = FALSE)
  if (identical(family_name, "poisson") && all(ya == 0))
    stop("poisson y must contain a positive count among positive-weight observations.",
         call. = FALSE)
  if (identical(family_name, "negbin") && all(ya == 0))
    stop("negative binomial y must contain a positive count among positive-weight observations.",
         call. = FALSE)
  if (identical(as.vector(family_name), "Tweedie") && all(ya == 0))
    stop("Tweedie y must contain a positive value among positive-weight observations.",
         call. = FALSE)
  if (identical(family_name, "gaussian") && length(unique(ya)) < 2L)
    stop("gaussian y must have positive variance among positive-weight observations.",
         call. = FALSE)
  invisible(NULL)
}

#' Convert a matrix-like structured-penalty operator to compressed sparse double
#'
#' Unlike `as.matrix()` followed by a sparse conversion, this never materializes
#' a dense copy when `x` is already sparse.  The `generalMatrix` hop avoids
#' deprecated direct coercions from diagonal/symmetric Matrix classes, and
#' multiplication by a double scalar normalizes logical/integer storage while
#' preserving sparsity.
#' @keywords internal
#' @noRd
#' @importFrom Matrix Matrix
.as_dgC_matrix <- function(x, name = "D", allow_empty_rows = FALSE) {
  out <- if (inherits(x, "dgCMatrix")) x else {
    z <- Matrix::Matrix(x, sparse = TRUE)
    if (!methods::is(z, "generalMatrix"))
      z <- methods::as(z, "generalMatrix")
    z <- methods::as(z * 1.0, "CsparseMatrix")
    methods::as(z, "dgCMatrix")
  }
  if (nrow(out) < as.integer(!allow_empty_rows) || ncol(out) < 1L)
    stop(sprintf("%s must have at least one row and one column.", name), call. = FALSE)
  if (anyNA(out@x) || any(!is.finite(out@x)))
    stop(sprintf("%s must contain only finite, non-missing values.", name), call. = FALSE)
  out
}
