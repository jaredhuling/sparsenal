# Internal structured-model prototype. Public syntax is deliberately unsettled.
# The declared objective is .5 * sum(w * residual^2) / sum(w) +
# lambda * ||D_raw beta_raw||_1. All penalty units are original coefficient units.

.model_names <- function(x, what, scalar = FALSE) {
  if (!is.character(x) || is.object(x) || !is.null(dim(x)) || !length(x) || anyNA(x) ||
      any(!nzchar(x)) || anyDuplicated(x) || (scalar && length(x) != 1L))
    stop(what, " must contain distinct nonempty names", call. = FALSE)
  x
}

.model_number <- function(x, what, positive = FALSE) {
  if (!is.numeric(x) || is.complex(x) || !is.null(dim(x)) ||
      length(x) != 1L || !is.finite(x) || x < 0 || (positive && x == 0))
    stop(what, " must be a finite ", if (positive) "positive" else "nonnegative",
         " number", call. = FALSE)
  x
}

.model_fusion <- function(edges, axis = c("predictor", "population"),
                          terms = NULL, weights = 1) {
  axis <- match.arg(axis)
  edges <- as.matrix(edges)
  if (!is.character(edges) || length(dim(edges)) != 2L || ncol(edges) != 2L ||
      !nrow(edges) || anyNA(edges) || any(!nzchar(edges)))
    stop("edges must be a two-column matrix of nonempty names", call. = FALSE)
  if (any(edges[, 1L] == edges[, 2L]))
    stop("Fusion edges must join distinct names", call. = FALSE)
  if (!is.numeric(weights) || is.complex(weights) || !is.null(dim(weights)) ||
      !(length(weights) %in% c(1L, nrow(edges))) ||
      any(!is.finite(weights)) || any(weights < 0))
    stop("weights must be nonnegative, with one value or one per edge", call. = FALSE)
  if (!is.null(terms)) terms <- .model_names(terms, "terms")
  if (axis == "predictor" && !is.null(terms))
    stop("terms applies only to population fusion", call. = FALSE)
  structure(list(axis = axis, edges = edges, terms = terms,
                 weights = rep_len(weights, nrow(edges))), class = "sparsenal_model_fusion")
}

.structured_spec <- function(response, predictors, population = NULL,
                             population_levels = NULL, fusion = list(),
                             sparsity = 0, standardize = FALSE,
                             intercept = TRUE, weight = NULL, offset = NULL,
                             family = stats::gaussian(),
                             sharing = c("adaptive", "pooled", "separate")) {
  sharing <- match.arg(sharing)
  response <- .model_names(response, "response", TRUE)
  predictors <- .model_names(predictors, "predictors")
  for (nm in c("population", "weight", "offset")) {
    value <- get(nm)
    if (!is.null(value)) .model_names(value, nm, TRUE)
  }
  roles <- c(response, predictors, population, weight, offset)
  if (anyDuplicated(roles))
    stop("Response, predictor, population, weight, and offset columns must be distinct", call. = FALSE)
  if (!is.null(population_levels)) {
    population_levels <- .model_names(population_levels, "population_levels")
    if (is.null(population)) stop("population_levels requires population", call. = FALSE)
  }
  if (!is.logical(standardize) || length(standardize) != 1L || is.na(standardize) ||
      !is.logical(intercept) || length(intercept) != 1L || is.na(intercept))
    stop("standardize and intercept must be single logical values", call. = FALSE)
  if (!inherits(family, "family") || !identical(family$family, "gaussian") || !identical(family$link, "identity"))
    stop("The model adapter currently supports Gaussian identity only", call. = FALSE)
  glm_family_spec(family)
  if (inherits(fusion, "sparsenal_model_fusion")) fusion <- list(fusion)
  if (!is.list(fusion) || !all(vapply(fusion, inherits, logical(1), "sparsenal_model_fusion")))
    stop("fusion must contain model fusion specifications", call. = FALSE)
  for (block in fusion) {
    if (block$axis == "predictor" && any(!block$edges %in% predictors))
      stop("Predictor fusion names must occur in predictors", call. = FALSE)
    if (block$axis == "population" && is.null(population))
      stop("Population fusion requires a population column", call. = FALSE)
    if (block$axis == "population" && !is.null(block$terms) && any(!block$terms %in% predictors))
      stop("Population fusion terms must occur in predictors", call. = FALSE)
  }
  sparsity <- .model_number(sparsity, "sparsity")
  if (sharing != "adaptive" && (sparsity != 0 || length(fusion)))
    stop("Pooled and separate baselines are unpenalized; omit sparsity and fusion", call. = FALSE)
  if (sharing == "adaptive" && sparsity == 0 && !any(vapply(fusion, function(z) any(z$weights > 0), logical(1))))
    stop("Specify at least one positive sparsity or fusion weight", call. = FALSE)
  structure(list(version = 1L, response = response, predictors = predictors,
    population = population, population_levels = population_levels, fusion = fusion,
    sparsity = sparsity, standardize = standardize, intercept = intercept,
    weight = weight, offset = offset, family = family, sharing = sharing,
    penalty_units = "original coefficient units", loss_normalization = "weighted mean"),
    class = "sparsenal_model_spec")
}

.model_numeric <- function(data, names) {
  for (nm in names) if (!is.numeric(data[[nm]]) || is.complex(data[[nm]]) ||
                        !is.null(dim(data[[nm]])) || any(!is.finite(data[[nm]])))
    stop("Column '", nm, "' must contain finite numeric values", call. = FALSE)
}

.model_data <- function(data, columns) {
  if (!is.data.frame(data) || anyDuplicated(names(data)))
    stop("data must be a data frame with distinct column names", call. = FALSE)
  missing <- setdiff(columns, names(data))
  if (length(missing)) stop("Missing columns: ", paste(missing, collapse = ", "), call. = FALSE)
}

.model_population <- function(spec, data) {
  if (is.null(spec$population)) return(rep("all", nrow(data)))
  population <- data[[spec$population]]
  if (!(is.factor(population) || is.character(population) || is.numeric(population) || is.logical(population)) ||
      is.complex(population) || !is.null(dim(population)) || length(population) != nrow(data))
    stop("Population must be a vector of labels, with one per observation", call. = FALSE)
  if (anyNA(population) || (is.numeric(population) && any(!is.finite(population))))
    stop("Population labels must be finite and nonmissing", call. = FALSE)
  population <- as.character(population)
  if (any(!nzchar(population))) stop("Population labels must be nonempty", call. = FALSE)
  population
}

.model_path_columns <- function(fit, s) {
  if (is.null(s)) return(seq_along(fit$lambda))
  if (!is.numeric(s) || is.complex(s) || !is.null(dim(s)) || !length(s) || any(!is.finite(s)))
    stop("s must contain finite numeric lambda values", call. = FALSE)
  vapply(s, function(x) which.min(abs(fit$lambda-x)), integer(1))
}

.model_design <- function(spec, data, levels, center, scale, coefficient_map) {
  .model_data(data, c(spec$predictors, spec$population, spec$offset))
  .model_numeric(data, c(spec$predictors, spec$offset))
  population <- .model_population(spec, data)
  if (anyNA(population) || any(!population %in% levels))
    stop("Unknown or missing population level; prediction for new populations is undefined", call. = FALSE)
  X <- as.matrix(data[spec$predictors])
  X <- sweep(sweep(X, 2L, center, "-"), 2L, scale, "/")
  if (spec$intercept) X <- cbind(rep(1, nrow(X)), X)
  n <- nrow(X); k <- ncol(X); q <- nrow(coefficient_map)
  design <- Matrix::sparseMatrix(i = rep(seq_len(n), each = k),
    j = rep((match(population, levels) - 1L) * k, each = k) + rep(seq_len(k), n),
    x = as.vector(t(X)), dims = c(n, q),
    dimnames = list(NULL, coefficient_map$label))
  design <- methods::as(Matrix::drop0(design), "dgCMatrix")
  list(x = design, offset = if (is.null(spec$offset)) rep(0, n) else data[[spec$offset]])
}

.prepare_structured_model <- function(spec, data, rows = seq_len(nrow(data))) {
  if (!inherits(spec, "sparsenal_model_spec")) stop("spec must be a structured model specification", call. = FALSE)
  .model_data(data, c(spec$response, spec$predictors, spec$population, spec$weight, spec$offset))
  if (!is.numeric(rows) || is.complex(rows) || !is.null(dim(rows)) || !length(rows) ||
      any(!is.finite(rows)) || any(rows != trunc(rows)) || anyDuplicated(rows) ||
      any(rows < 1 | rows > nrow(data)))
    stop("rows must contain distinct valid training-row indices", call. = FALSE)
  data <- data[rows, , drop = FALSE]
  .model_numeric(data, c(spec$response, spec$predictors, spec$weight, spec$offset))
  w <- if (is.null(spec$weight)) rep(1, nrow(data)) else data[[spec$weight]]
  if (any(w < 0) || !is.finite(sum(w)) || sum(w) <= 0)
    stop("Training weights must be nonnegative with finite positive sum", call. = FALSE)
  w <- w / sum(w)
  pop <- .model_population(spec, data)
  if (anyNA(pop) || any(!nzchar(pop))) stop("Training population labels must be nonmissing", call. = FALSE)
  levels <- if (is.null(spec$population)) "all" else spec$population_levels
  if (is.null(levels)) levels <- sort(unique(pop))
  if (any(!pop %in% levels) || any(!levels %in% pop[w > 0]))
    stop("Each declared population must have positive-weight training observations, with no unknown levels", call. = FALSE)
  terms <- c(if (spec$intercept) "(Intercept)", spec$predictors)
  if (anyDuplicated(terms)) stop("Predictor names conflict with the intercept name", call. = FALSE)
  map <- data.frame(index = seq_len(length(terms) * length(levels)),
    term = rep(terms, length(levels)), population = rep(levels, each = length(terms)),
    intercept = rep(seq_along(terms) == 1L & spec$intercept, length(levels)), stringsAsFactors = FALSE)
  map$label <- make.unique(paste(map$population, map$term, sep = "::"))
  X <- as.matrix(data[spec$predictors])
  active_X <- X[w > 0, , drop = FALSE]
  active_w <- w[w > 0]
  mean <- colSums(active_X * active_w)
  center <- stats::setNames(rep(0, length(spec$predictors)), spec$predictors)
  scale <- stats::setNames(rep(1, length(spec$predictors)), spec$predictors)
  if (spec$standardize) {
    constant <- vapply(seq_len(ncol(X)), function(j) {
      values <- X[w > 0, j]
      min(values) == max(values)
    }, logical(1))
    scale <- sqrt(colSums(sweep(active_X, 2L, mean, "-")^2 * active_w))
    if (any(constant) || any(!is.finite(scale)) || any(scale <= 0))
      stop("Standardization requires positive finite training variation for each predictor", call. = FALSE)
    if (spec$intercept) center <- mean
  }
  design <- .model_design(spec, data, levels, center, scale, map)
  ri <- cj <- vx <- metadata <- list(); row <- 0L
  push <- function(indices, values, kind, term, from, to, population, weight) {
    row <<- row + 1L
    ri[[row]] <<- rep(row, length(indices)); cj[[row]] <<- indices; vx[[row]] <<- values
    metadata[[row]] <<- data.frame(row = row, kind = kind, term = term,
      from = from, to = to, population = population, weight = weight, stringsAsFactors = FALSE)
  }
  term_index <- list2env(as.list(stats::setNames(seq_along(terms), terms)), hash = TRUE, parent = emptyenv())
  population_index <- list2env(as.list(stats::setNames(seq_along(levels), levels)), hash = TRUE, parent = emptyenv())
  index <- function(term, population) (get(population, population_index, inherits = FALSE)-1L) * length(terms) +
    get(term, term_index, inherits = FALSE)
  if (spec$sparsity > 0) for (g in levels) for (term in spec$predictors)
    push(index(term, g), spec$sparsity, "sparsity", term, NA_character_, NA_character_, g, spec$sparsity)
  for (block in spec$fusion) {
    if (block$axis == "population" && any(!block$edges %in% levels))
      stop("Population fusion edges reference unavailable levels", call. = FALSE)
    for (e in seq_len(nrow(block$edges))) {
      a <- block$edges[e, 1L]; b <- block$edges[e, 2L]; weight <- block$weights[e]
      if (block$axis == "predictor") for (g in levels)
        push(c(index(a,g), index(b,g)), c(-weight,weight), "predictor fusion", NA_character_, a,b,g,weight)
      if (block$axis == "population") for (term in if (is.null(block$terms)) spec$predictors else block$terms)
        push(c(index(term,a),index(term,b)), c(-weight,weight), "population fusion", term,a,b,NA_character_,weight)
    }
  }
  D_raw <- Matrix::sparseMatrix(i = as.integer(unlist(ri, use.names = FALSE)),
    j = as.integer(unlist(cj, use.names = FALSE)), x = as.numeric(unlist(vx, use.names = FALSE)), dims = c(row, nrow(map)),
    dimnames = list(if (row) paste0("contrast", seq_len(row)) else character(), map$label))
  D_raw <- methods::as(Matrix::drop0(D_raw), "dgCMatrix")
  multipliers <- rep(1, nrow(map))
  multipliers[!map$intercept] <- 1 / scale[map$term[!map$intercept]]
  D <- methods::as(D_raw %*% Matrix::Diagonal(x = multipliers), "dgCMatrix")
  dimnames(D) <- dimnames(D_raw)
  if (any(!is.finite(D@x)) || any(!is.finite(design$x@x))) stop("Model construction overflow; rescale the data", call. = FALSE)
  structure(list(spec = spec, x = design$x, y = data[[spec$response]],
    weights = w, offset = design$offset, D = D, D_raw = D_raw,
    coefficient_map = map, contrasts = do.call(rbind, metadata),
    levels = levels, population_index = match(pop, levels),
    center = center, scale = scale, training_rows = as.integer(rows),
    storage = list(design_nonzeros = Matrix::nnzero(design$x), operator_nonzeros = Matrix::nnzero(D),
      design_bytes = as.numeric(utils::object.size(design$x)), operator_bytes = as.numeric(utils::object.size(D)))),
    class = "sparsenal_prepared_model")
}

.fit_structured_model <- function(prepared, lambda, tol = 1e-8) {
  if (!inherits(prepared, "sparsenal_prepared_model")) stop("Prepare the model before fitting", call. = FALSE)
  if (!is.null(prepared$spec$sharing) && prepared$spec$sharing != "adaptive") {
    if (!is.numeric(lambda) || is.complex(lambda) || !is.null(dim(lambda)) ||
        length(lambda) != 1L || !is.finite(lambda) || lambda != 0)
      stop("Unpenalized baselines require the single lambda value zero", call. = FALSE)
    return(.fit_sharing_baseline(prepared, tol = tol))
  }
  if (!is.numeric(lambda) || is.complex(lambda) || !is.null(dim(lambda)) || !length(lambda) ||
      any(!is.finite(lambda)) || any(lambda <= 0) || anyDuplicated(lambda))
    stop("lambda must contain distinct finite positive values", call. = FALSE)
  .model_number(tol, "tol", TRUE)
  positive <- prepared$weights > 0
  fit <- .sparsenal_fit(prepared$x[positive, , drop = FALSE], prepared$y[positive], family = prepared$spec$family,
    penalty = "genlasso", D = prepared$D, gamma = 0, lambda = sort(lambda, decreasing = TRUE),
    standardize = FALSE, weights = prepared$weights[positive], offset = prepared$offset[positive],
    tol = tol, fdev = 0, devmax = 2, dfmax = -1, pmax = -1)
  context <- prepared[c("spec", "coefficient_map", "contrasts", "levels", "center", "scale", "training_rows", "storage", "D_raw")]
  context$version <- 1L
  context$native_training_rows <- prepared$training_rows[positive]
  context$prediction_scope <- "observed population levels"
  context$loss_normalization <- "weighted mean; native observation weights sum to one"
  context$inference_support <- "Unsupported through this adapter: normalized weights and explicit offsets disable current polyhedral and split inference"
  fit$fit_spec$model_context <- context
  fit
}

.structured_context <- function(fit) {
  context <- fit$fit_spec$model_context
  if (is.null(context)) stop("Fit has no structured model context", call. = FALSE)
  context
}

.predict_structured_model <- function(fit, newdata, s = NULL) {
  context <- .structured_context(fit)
  .model_path_columns(fit, s)
  design <- .model_design(context$spec, newdata, context$levels,
                          context$center, context$scale, context$coefficient_map)
  if (inherits(fit, "sparsenal_sharing_baseline")) {
    cols <- .model_path_columns(fit, s)
    return(as.matrix(design$x %*% fit$beta[, cols, drop = FALSE]) + design$offset)
  }
  stats::predict(fit, newx = design$x, newoffset = design$offset, s = s, type = "response")
}

.coef_structured_model <- function(fit, s = NULL) {
  context <- .structured_context(fit)
  cols <- .model_path_columns(fit, s)
  b <- as.matrix(fit$beta[, cols, drop = FALSE])
  map <- context$coefficient_map
  k <- length(context$spec$predictors) + as.integer(context$spec$intercept)
  for (g in seq_along(context$levels)) {
    block <- (g-1L)*k + seq_len(k)
    slopes <- block[!map$intercept[block]]
    b[slopes, ] <- b[slopes, , drop = FALSE] / context$scale[map$term[slopes]]
    intercept <- block[map$intercept[block]]
    if (length(intercept)) b[intercept, ] <- b[intercept, ] -
      as.numeric(crossprod(context$center[map$term[slopes]], b[slopes, , drop = FALSE]))
  }
  rownames(b) <- map$label
  b
}
