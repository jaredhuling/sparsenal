#' Terms for penalties on structured coefficients
#'
#' Each function describes a penalty for some of the columns of a design
#' matrix. A list of such terms is the `terms` argument of [sparsenal()] and
#' [cv.sparsenal()], which combine them in one model.
#'
#' With `b` the coefficients on the original scale of `x`, a model with terms
#' minimizes
#' `(1/n) loss(a0 + X b) + lambda sum_t m_t sum_g w_tg rho(||(D_t b)_g||_2)`,
#' where `rho` is the identity (`penalty = "lasso"`) or the MCP, `m_t` is the
#' `multiplier` of term `t`, and the rows of `D_t` are as follows.
#'
#' * `lasso()`: each column is one block, `s_j b_j`.
#' * `group()`: each group is one block, the vector of the `s_j b_j` in the
#'   group. Groups that overlap are represented by copies of the shared columns
#'   (`overlap = "latent"`, so that the selected columns form a union of groups)
#'   or penalized as they are (`overlap = "direct"`, so that the columns that are
#'   not selected form a union of groups).
#' * `fuse()`: each block is a difference of coefficients, so that coefficients
#'   become equal. With `order` greater than one the blocks are higher order
#'   differences, as in trend filtering. For a factor, adjacent levels in
#'   their specified order and all pairs of unordered levels give the two
#'   constructions in Gertheiss and Tutz (2010, Sections 2.1 and 2.2).
#'   The design determines the default weights described below.
#' * `hierarchy()`: overlapping groups with the direct penalty. With `tree`,
#'   every set of columns in the list is a branch, and a branch is dropped as a
#'   whole. With `main` and `interactions`, each interaction is a block, and each
#'   main effect forms a block with all of its interactions, so that apart from
#'   coincidental zeros an interaction is selected only with both main effects.
#'
#' Here `s_j` is the standard deviation of column `j` (1 when
#' `standardize = FALSE`). Differences use the original scale, on which equal
#' coefficients have the same meaning for indicators of the levels of a factor.
#'
#' With `direction`, a coefficient of `lasso()` or a difference of `fuse()` is
#' also constrained to one sign: `b_j >= 0` or `b_j <= 0` for `lasso()`, effects
#' that never decrease or never increase along each pair of `fuse()`, and a convex
#' or concave curve for `fuse()` with `order = 2`. The penalty of the term is
#' unchanged. With `multiplier = 0` only the constraint remains. For `group()`,
#' `direction = "common"` favors groups whose coefficients have the same sign,
#' without a choice of that sign: a group has the penalty
#' `w_tg (||u_+||_2 + ||u_-||_2)`, where `u` is the vector of the `s_j b_j`, and
#' `u_+` and `u_-` are its positive and negative parts, the cooperative lasso of
#' Chiquet, Grandvalet and Charbonnier (2012). With the MCP, each of the two
#' norms has its own MCP, so that large parts are not shrunk. Both signs remain
#' possible in a group. The direction is an assumption: if it is wrong, the estimates are biased for every value of
#' `lambda`. A comparison of the cross-validation errors with and without the
#' direction, on the same folds, can show this.
#'
#' A training fold can omit a level. Suppose the slopes on either side
#' of that level are 1 and 3 and only the two adjacent differences
#' penalize the missing slope. With equal weights, each value between
#' 1 and 3 gives the same lasso penalty and the same training loss.
#' The prediction at that level uses 2. Under MCP, a single change
#' from 1 to 3 minimizes the penalty given these endpoints. The fit
#' uses the earlier slope, 1, at the missing level.
#'
#' This convention applies to consecutive empty levels between two
#' observed levels on a chain of first differences. The lasso divides
#' the total change equally among the intervening edges. MCP puts the
#' change on the last edge. For a chain specified by pairs, traversal
#' starts at the endpoint listed first among the levels of the term.
#' The same rule applies to vectors of slopes with `joint = TRUE`.
#' A column is empty if it is zero on all training rows of positive
#' weight. All columns of a joint slope must be empty. The rule requires
#' equal positive edge weights, equal MCP scales and no other penalty
#' or constraint on the missing coefficients. An empty reference level
#' also requires that a common shift of the other levels be unpenalized.
#'
#' The fit records these runs in `empty_levels`, with the term number,
#' the original column numbers in chain order (including both endpoints,
#' with 0 for a reference), the rule and the path indices where the
#' endpoints differ. For prediction within observed levels, assign
#' observations to folds within each level when possible.
#'
#' With the MCP, a block of term `t` has the concavity `c_t / gamma` in the units
#' above, where `c_t` is 1 for `lasso()`, `group()` and `hierarchy()`, as for
#' `penalty = "mcp"` and `"groupmcp"`. For `fuse()` it is the squared noise level
#' of the block, divided by the number of differences in the block.
#'
#' @section Noise level of a difference:
#' The default weights of `fuse()` make differences comparable with standardized
#' columns. If the response is unrelated to the columns `X_t` of the term, the
#' score of the centered columns has covariance `V = X_t'X_t / n` up to the error
#' variance. The dual vector `z` of smallest norm with `D_t'z` equal to this score
#' has covariance `B V B'`, where `B` is the transpose of the Moore-Penrose
#' inverse of `D_t`, and the noise level of a block is the square root of the sum
#' of the variances of its entries. Combinations of the columns that `D_t` leaves
#' unpenalized are first removed from `X_t` by regression. The same definition
#' gives 1 for a standardized column and the square root of the size for a group
#' of standardized columns. For adjacent levels of a factor it gives
#' `sqrt(F_j (1 - F_j))`, with `F_j` the proportion of observations up to level
#' `j`, the standard deviation of the indicator of a higher level. The noise level
#' is at least `1 / sqrt(n)` times the largest one of the term, so that a level
#' without observations is penalized.
#'
#' A column can appear in several terms, whose penalties then add: for example
#' `list(group(g), lasso(unlist(g)))` is a sparse group penalty.
#'
#' @param columns the columns of the term, as numbers or names. For `fuse()`,
#'   the coefficients in their order, or a list of vectors of the same length,
#'   one for each site, stratum or other unit, whose first entries are the
#'   coefficients of the same predictor, and so on.
#' @param groups a list of vectors of columns, or one vector for a single group.
#' @param weights weights `w_tg` of the blocks of the term, in their order. The
#'   defaults are the square root of the number of columns for the blocks of
#'   `group()`, 1 for those of `lasso()`, and the noise level (see below) for
#'   those of `fuse()`. For `hierarchy()`, and for `group()` with
#'   `overlap = "direct"`, the square roots of the numbers of columns are
#'   multiplied by one constant (see below). With `standardize = FALSE` each
#'   difference of `fuse()` has weight 1, and a joint block the square root of its size. The
#'   blocks of `hierarchy(main, interactions)` are the main effects followed by
#'   the interactions, and those of `fuse()` with a list of columns are the
#'   differences between units for the first predictor, then for the second, and
#'   so on.
#' @param multiplier a nonnegative number `m_t` for the penalty of the term
#'   relative to the other terms.
#' @param overlap the penalty for groups with common columns.
#' @param neighbors which coefficients are fused: `"adjacent"` (each with the
#'   next one), `"all"` pairs, or a matrix with two columns that gives one pair
#'   in each row, as positions or names. For a list of columns these are pairs of
#'   units. Names are those of the list, or the column names of `x`.
#' @param reference for a factor coded by indicators of all levels but one:
#'   `TRUE`, or the name of the omitted level. The omitted level comes first and
#'   has the coefficient zero, so its position in `neighbors` is 1.
#' @param order the order of the differences for `neighbors = "adjacent"`. With a
#'   reference level the omitted level is the first one in the order.
#' @param joint for a list of columns: whether the differences between two units
#'   form one block, so that two units have either all coefficients equal or none.
#' @param direction the sign of the coefficients or differences, `"none"` by
#'   default. For `lasso()`, `"positive"` or `"negative"`, one value or one for
#'   each column. For `fuse()`, `"increasing"` or `"decreasing"` from the first to
#'   the second coefficient of each pair, and with `order = 2` `"convex"` or
#'   `"concave"`. It is not available with `joint = TRUE`. For `group()`,
#'   `"common"` favors coefficients of the same sign within a group; it requires
#'   positive weights, and the columns cannot be in another term.
#' @param tree a list of vectors of columns, one for each branch.
#' @param main,interactions the columns of the main effects and of the
#'   interactions. A list gives variables or interactions with several columns.
#' @param parents a matrix with two columns and one row for each interaction, the
#'   positions of its main effects in `main` (or their names, for a named list or
#'   a vector of column names).
#' @section Default weights of overlapping blocks:
#' The blocks of `hierarchy()` overlap, so each interaction is penalized in its
#' own block and in the blocks of both main effects. With `overlap = "direct"` the
#' groups of `group()` are such blocks as well. With weights equal to the square
#' root of the size of a block, these terms are penalized more strongly than
#' `lasso()` or `group()` without common columns. The dual vector of smallest norm
#' divides the score of a column equally among the `m_j` blocks that contain it.
#' The noise level of a block is then the square root of the sum of the
#' `1 / m_j^2` over its columns. The default weights are the square roots of the
#' sizes, times the ratio of the sum of the noise levels to the sum of the square
#' roots. If no blocks overlap the constant is 1. If the term is the only
#' penalized one, the constant changes the scale of `lambda` and not the
#' solutions on the default path.
#' @section Estimated multipliers:
#' The tuning parameter of term `t` is `lambda` times its multiplier `m_t`, and
#' cross-validation chooses `lambda` only. With `multipliers = "estimated"` in
#' [sparsenal()] or [cv.sparsenal()], the `m_t` are estimated from the data before
#' the path is computed. A Gaussian working model assigns one variance
#' component to each penalized term. For Gaussian regression the components
#' are estimated by restricted likelihood over a bounded range. For the
#' other supported models the calculation uses a weighted least squares
#' approximation at the fit with just the unpenalized columns.
#'
#' A separate calculation converts the estimated variances into penalty
#' multipliers using each term's rank and the sizes of its blocks. These
#' factors are divided by their geometric mean before multiplication by
#' the user supplied values. A term with `multiplier = 0` remains free.
#' See `summary()` for the estimates.
#'
#' The default is `multipliers = "fixed"`. With estimated multipliers, all
#' observations contribute to their estimation before the folds are fit.
#' Thus the cross-validation error can be optimistic. To assess prediction
#' for the entire procedure, estimate the multipliers within each training
#' sample of an outer validation loop. For supported models, [infer()] repeats
#' estimation on the selection response.
#'
#' Estimated multipliers require at least two penalized terms without common
#' columns, `standardize = TRUE`, and a Gaussian, binomial (logit), Poisson (log)
#' or Cox model.
#' @return an object of class `sparsenal_term`.
#' @references
#' Gertheiss, J. and Tutz, G. (2010). Sparse modeling of categorial
#' explanatory variables. \doi{10.1214/10-AOAS355}
#'
#' Chiquet, J., Grandvalet, Y. and Charbonnier, C. (2012). Sparsity with
#' sign-coherent groups of variables via the cooperative-Lasso. *The Annals of
#' Applied Statistics*, 6(2), 795-830. \doi{10.1214/11-AOAS520}
#' @seealso [formula_terms] for the same terms in a formula, [plot_terms] and
#'   [summary.cv.sparsenal()] for the fitted terms, [sparsenal()],
#'   [cv.sparsenal()]
#' @examples
#' set.seed(20261229)
#' n <- 200
#' age <- factor(sample(1:6, n, TRUE))
#' z <- matrix(rnorm(n * 5), n, dimnames = list(NULL, paste0("z", 1:5)))
#' x <- cbind(model.matrix(~ age)[, -1], z)
#' y <- c(0, 0, 0, 1, 1, 1)[age] + z[, 1] + rnorm(n)
#' fit <- cv.sparsenal(x, y, terms = list(fuse(paste0("age", 2:6), reference = "age1"),
#'                                        lasso(colnames(z))))
#' coef(fit)
#' @name penalty_terms
NULL

.new_term <- function(type, ...) structure(list(type = type, ...), class = "sparsenal_term")

.term_number <- function(m, name = "multiplier") {
  if (!is.numeric(m) || length(m) != 1L || !is.finite(m) || m < 0)
    stop(sprintf("%s must be a single finite nonnegative number", name), call. = FALSE)
  as.numeric(m)
}

.term_direction <- function(direction, choices, several = FALSE) {
  if (!is.character(direction) || !length(direction) || (!several && length(direction) != 1L) || !all(direction %in% c("none", choices)))
    stop(sprintf("direction must be %s", paste0("\"", c("none", choices), "\"", collapse = ", ")), call. = FALSE)
  direction
}

#' @rdname penalty_terms
#' @export
lasso <- function(columns, weights = NULL, multiplier = 1, direction = "none")
  .new_term("lasso", columns = columns, weights = weights, multiplier = .term_number(multiplier),
            direction = .term_direction(direction, c("positive", "negative"), several = TRUE))

#' @rdname penalty_terms
#' @export
group <- function(groups, weights = NULL, multiplier = 1, overlap = c("latent", "direct"), direction = "none") {
  direction <- .term_direction(direction, "common")
  multiplier <- .term_number(multiplier)
  if (direction == "common" && (multiplier == 0 || (is.numeric(weights) && any(weights == 0, na.rm = TRUE))))
    stop("group(): direction = \"common\" requires a positive multiplier and positive weights", call. = FALSE)
  .new_term("group", columns = if (is.list(groups)) groups else list(groups), weights = weights,
            multiplier = multiplier, overlap = match.arg(overlap), direction = direction)
}

#' @rdname penalty_terms
#' @export
fuse <- function(columns, neighbors = "adjacent", reference = FALSE, order = 1, joint = FALSE, weights = NULL,
                 multiplier = 1, direction = "none") {
  if (is.character(neighbors) && is.null(dim(neighbors))) {
    if (length(neighbors) != 1L || !neighbors %in% c("adjacent", "all"))
      stop("neighbors must be \"adjacent\", \"all\" or a matrix with two columns", call. = FALSE)
  } else {
    neighbors <- as.matrix(neighbors)
    if (ncol(neighbors) != 2L || nrow(neighbors) < 1L || anyNA(neighbors))
      stop("neighbors must have two columns, at least one row and no missing values", call. = FALSE)
  }
  if (!(is.logical(reference) || is.character(reference)) || length(reference) != 1L || is.na(reference))
    stop("reference must be TRUE, FALSE or the name of the omitted level", call. = FALSE)
  if (!is.numeric(order) || length(order) != 1L || !is.finite(order) || order < 1 || order != round(order))
    stop("order must be a positive integer", call. = FALSE)
  if (order > 1 && !identical(neighbors, "adjacent")) stop("order > 1 requires neighbors = \"adjacent\"", call. = FALSE)
  if (is.list(columns) && !isFALSE(reference))
    stop("reference applies to one vector of columns, not to a list", call. = FALSE)
  if (!is.logical(joint) || length(joint) != 1L || is.na(joint)) stop("joint must be TRUE or FALSE", call. = FALSE)
  if (joint && !is.list(columns)) stop("joint = TRUE requires a list of columns", call. = FALSE)
  direction <- .term_direction(direction, c("increasing", "decreasing", "convex", "concave"))
  if (direction != "none") {
    if (joint) stop("direction is not available with joint = TRUE", call. = FALSE)
    if (order != if (direction %in% c("convex", "concave")) 2 else 1)
      stop("direction is \"increasing\" or \"decreasing\" with order = 1, and \"convex\" or \"concave\" with order = 2", call. = FALSE)
  }
  .new_term("fuse", columns = columns, neighbors = neighbors, reference = reference, order = as.integer(order),
            joint = joint, weights = weights, multiplier = .term_number(multiplier), direction = direction)
}

#' @rdname penalty_terms
#' @export
hierarchy <- function(tree = NULL, main = NULL, interactions = NULL, parents = NULL, weights = NULL, multiplier = 1) {
  pairs <- !is.null(main) || !is.null(interactions) || !is.null(parents)
  if (is.null(tree) == !pairs)
    stop("hierarchy() takes either tree, or main with interactions and parents", call. = FALSE)
  if (!pairs) {
    if (!is.list(tree)) stop("tree must be a list of vectors of columns", call. = FALSE)
    return(.new_term("hierarchy", columns = tree, weights = weights, multiplier = .term_number(multiplier)))
  }
  if (is.null(main) || is.null(interactions) || is.null(parents))
    stop("main, interactions and parents are all required", call. = FALSE)
  names_of <- if (is.list(main)) names(main) else if (is.character(main)) main
  main <- as.list(main); interactions <- as.list(interactions)
  parents <- as.matrix(parents)
  if (ncol(parents) != 2L || nrow(parents) != length(interactions))
    stop("parents must have two columns and one row for each interaction", call. = FALSE)
  at <- .term_positions(parents, names_of, length(main), "parents")
  if (any(at[, 1] == at[, 2])) stop("an interaction needs two different main effects", call. = FALSE)
  blocks <- lapply(seq_along(main), function(j) c(main[[j]], unlist(interactions[at[, 1] == j | at[, 2] == j])))
  .new_term("hierarchy", columns = c(blocks, interactions), weights = weights, multiplier = .term_number(multiplier),
            n_main = length(main))
}

#' @export
print.sparsenal_term <- function(x, ...) {
  size <- if (is.list(x$columns)) sprintf("%d sets of columns", length(x$columns)) else
    sprintf("%d columns", length(x$columns))
  direction <- unique(x$direction %||% "none")
  cat(sprintf("%s term: %s%s%s\n", x$type, size, if (!identical(direction, "none")) paste(",", paste(setdiff(direction, "none"), collapse = "/")) else "",
              if (x$multiplier != 1) sprintf(", multiplier %g", x$multiplier) else ""))
  invisible(x)
}

# Positions 1..k from numbers or names.
.term_positions <- function(v, names, k, what) {
  out <- if (is.character(v)) match(v, names) else suppressWarnings(as.numeric(v))
  if (anyNA(out) || any(out != round(out)) || any(out < 1) || any(out > k))
    stop(sprintf("%s must be positions between 1 and %d%s", what, k,
                 if (is.character(v)) sprintf("; not found: %s", paste(unique(v[is.na(out)]), collapse = ", ")) else
                   if (!is.null(names)) " or names" else ""), call. = FALSE)
  array(as.integer(out), dim(v) %||% length(v))
}

.term_columns <- function(v, names, p) {
  if (!length(v)) stop("a term has an empty set of columns", call. = FALSE)
  if (is.factor(v) || !(is.numeric(v) || is.character(v)))
    stop("columns must be given as numbers or names", call. = FALSE)
  if (is.character(v) && is.null(names)) stop("columns are given by name, but x has no column names", call. = FALSE)
  at <- as.integer(.term_positions(v, names, p, "columns"))
  if (anyDuplicated(at)) stop("a set of columns must not repeat a column", call. = FALSE)
  at
}

# Blocks of one term: rows of D as triplets (i, j, v), the block of each row,
# the default weights, and the columns. `own` lists the columns to copy.
.term_blocks <- function(term, names, p, s) {
  set <- function(v) .term_columns(v, names, p)
  if (term$type == "fuse") {
    units <- is.list(term$columns)
    cols <- if (units) lapply(term$columns, set) else set(term$columns)
    if (units && length(unique(lengths(cols))) != 1L)
      stop("fuse(): the vectors in the list must have the same length", call. = FALSE)
    if (units && anyDuplicated(unlist(cols))) stop("fuse(): the units must not share a column", call. = FALSE)
    ref <- !isFALSE(term$reference)
    k <- length(cols) + ref
    if (k < 2L) stop("fuse() needs at least two coefficients", call. = FALSE)
    labels <- if (units) base::names(cols) else names[cols]
    if (ref) labels <- c(if (is.character(term$reference)) term$reference else "(reference)", labels %||% rep(NA, k - 1L))
    M <- if (term$order > 1L) {
      if (term$order >= k) stop("order must be smaller than the number of coefficients", call. = FALSE)
      if (is.null(term$positions)) trendfilter_matrix(k, term$order) else trendfilter_matrix_irregular(term$positions, term$order)
    } else {
      E <- if (identical(term$neighbors, "adjacent")) cbind(seq_len(k - 1L), 2:k) else
        if (identical(term$neighbors, "all")) t(utils::combn(k, 2L)) else .term_positions(term$neighbors, labels, k, "neighbors")
      if (any(E[, 1] == E[, 2])) stop("neighbors must be pairs of different coefficients", call. = FALSE)
      if (anyDuplicated(cbind(pmin(E[, 1], E[, 2]), pmax(E[, 1], E[, 2]))))
        stop("neighbors must list each pair once", call. = FALSE)
      graph_diff_matrix(E, k)
    }
    # Rows are signed so that the coefficients have the direction when M b >= 0.
    direction <- term$direction %||% "none"
    if (direction != "none") {
      up <- if (term$order > 1L) as.numeric(M %*% (term$positions %||% seq_len(k))^2) else M[cbind(seq_len(nrow(M)), E[, 2L])]
      M <- Matrix::Diagonal(x = sign(up) * if (direction %in% c("increasing", "convex")) 1 else -1) %*% M
    }
    chain <- !ref && term$order == 1L && nrow(E) == k - 1L &&
      all(pmin(E[, 1L], E[, 2L]) == seq_len(k - 1L)) && all(abs(E[, 1L] - E[, 2L]) == 1L)
    if (ref) M <- M[, -1L, drop = FALSE]
    M <- methods::as(methods::as(M, "generalMatrix"), "TsparseMatrix")
    r <- nrow(M)
    q <- if (units) length(cols[[1L]]) else 1L
    all <- if (units) matrix(unlist(cols), q) else matrix(cols, 1L)   # predictor by unit
    i <- rep(M@i + 1L, q) + r * rep(seq_len(q) - 1L, each = length(M@i))
    j <- as.integer(t(all[, M@j + 1L, drop = FALSE]))
    id <- if (term$joint) rep(seq_len(r), q) else seq_len(r * q)
    return(list(i = i, j = j, v = rep(M@x, q), id = id, w = rep(if (term$joint) sqrt(q) else 1, max(id)),
                cols = sort(unique(as.integer(all))), scaled = FALSE, M = methods::as(M, "CsparseMatrix"),
                edges = if (term$order == 1L) E,
                all = all, chain = chain, joint = term$joint, smooth = term$order > 1L, dir = rep(direction != "none", max(id))))
  }
  sets <- if (term$type == "lasso") as.list(set(term$columns)) else lapply(term$columns, set)
  j <- unlist(sets)
  size <- lengths(sets)
  if (term$type == "group" && identical(term$direction, "common")) return(.common_blocks(sets, j, size, s, term$overlap))
  copies <- term$type == "group" && term$overlap == "latent" && anyDuplicated(j) > 0L
  direction <- if (term$type == "lasso") term$direction %||% "none" else "none"
  if (!length(direction) %in% c(1L, length(j)))
    stop(sprintf("lasso(): direction must have length 1 or %d", length(j)), call. = FALSE)
  direction <- rep_len(direction, length(j))
  w <- sqrt(size)
  if (term$type == "hierarchy" || identical(term$overlap, "direct")) w <- .overlap_weights(j, size)
  list(i = seq_along(j), j = j, v = s[j] * ifelse(direction == "negative", -1, 1), dir = if (term$type == "lasso") direction != "none", id = rep(seq_along(sets), size), w = w, cols = sort(unique(j)),
       scaled = TRUE, copies = copies)
}

# Square roots of the block sizes times one constant, for blocks with common
# columns. A column in m blocks has the noise level 1 / m in each of them (see
# ?penalty_terms).
.overlap_weights <- function(j, size) {
  noise <- sqrt(as.numeric(rowsum(1 / tabulate(j)[j]^2, rep(seq_along(size), size), reorder = FALSE)))
  sqrt(size) * sum(noise) / sum(sqrt(size))
}

# Groups with direction = "common". A coefficient is the sum of a nonnegative and
# a nonpositive part, two copies of its column, and each part of a group is one
# block. The constraints are blocks of one row without a penalty. With the
# latent penalty every group has its own copies. `parts` gives the positions of
# the two copies of each member of each group.
.common_blocks <- function(sets, j, size, s, overlap) {
  own <- if (overlap == "latent") j else unique(j)
  at <- if (overlap == "latent") seq_along(j) else match(j, own)
  m <- length(own); g <- length(sets); r <- length(j)
  w <- if (overlap == "direct") .overlap_weights(j, size) else sqrt(size)
  list(i = seq_len(2L * (r + m)), j = c(at, m + at, seq_len(2L * m)), v = c(s[j], s[j], s[own], -s[own]),
       id = c(rep(seq_len(g), size), g + rep(seq_len(g), size), 2L * g + seq_len(2L * m)),
       w = c(w, w, rep(0, 2L * m)), dir = rep(c(FALSE, TRUE), 2L * c(g, m)), cols = sort(unique(j)),
       scaled = TRUE, copies = TRUE, own = c(own, own), parts = cbind(at, m + at), groups = g)
}

# One row per observed factor level, including the reference. Check the
# actual columns since reference = TRUE also accepts arbitrary matrices.
# In a fold with missing levels, keep the original rank and weight checks.
.terms_indicator <- function(x, cols, w) {
  n <- nrow(x); k <- length(cols) + 1L
  if (n < 2 * k) return(NULL)
  z <- if (identical(cols, seq_len(ncol(x)))) x else x[, cols, drop = FALSE]
  at <- which(z != 0)
  if (length(at) > n || any(z[at] != 1)) return(NULL)
  row <- (at - 1L) %% n + 1L
  if (anyDuplicated(row)) return(NULL)
  level <- rep(1L, n)
  level[row] <- (at - 1L) %/% n + 2L
  first <- match(seq_len(k), level)
  if (anyNA(first)) return(NULL)
  count <- tabulate(level, k)
  W <- if (is.null(w)) count else as.numeric(rowsum(w, level))
  if (any(W <= 0)) return(NULL)
  list(cols = cols, first = first, level = level, W = W, count = count)
}

# A varying slope has one column per stratum. With adjacent differences
# its free direction is the sum of those columns, and the regressor for
# difference j is the sum over strata after j. When columns within each
# slope have disjoint supports, the squared norms of these sums are
# cumulative sums too. Project off the intercept and ALL common slopes.
.chain_noise <- function(b, raw, w) {
  k <- ncol(b$all); q <- nrow(b$all); n <- nrow(raw)
  if (k < 8L || n < 4 * k || q > 16L) return(NULL)
  parts <- vector("list", q)
  sw <- if (is.null(w)) rep(1, n) else sqrt(w)
  A <- matrix(sw, n, q + 1L)
  for (l in seq_len(q)) {
    Z <- raw[, b$all[l, ], drop = FALSE]
    at <- which(Z != 0)
    if (length(at) > n || !length(at)) return(NULL)
    i <- (at - 1) %% n + 1L
    if (anyDuplicated(i)) return(NULL)
    j <- (at - 1) %/% n + 1L
    # An unobserved stratum can have several optimal slopes. Keep the
    # original projection in that case, including in training folds.
    if (any(tabulate(j[sw[i] > 0], nbins = k) == 0L)) return(NULL)
    x <- sw[i] * Z[at]
    A[, l + 1L] <- 0
    A[i, l + 1L] <- x
    parts[[l]] <- list(i = i, j = j, x = x)
  }
  size <- sqrt(colSums(A^2))
  if (any(!is.finite(size)) || min(size) <= 1e-8 * max(size)) return(NULL)
  f <- qr(.sweep_cols(A, size, "/"))
  if (f$rank < ncol(A) || rcond(qr.R(f), triangular = TRUE) < 1e-4) return(NULL)
  Q <- qr.Q(f)
  v <- matrix(0, k - 1L, q)
  for (l in seq_len(q)) {
    z <- parts[[l]]
    # Partition the squared norm and the coordinates in the QR basis.
    # Both sides of each cut give the same residual up to sign. Use the
    # smaller side to limit cancellation near either end of the chain.
    g <- rowsum(z$x * cbind(z$x, Q[z$i, , drop = FALSE]), z$j)
    tab <- matrix(0, k, ncol(g))
    tab[as.integer(rownames(g)), ] <- g
    left <- apply(tab, 2L, cumsum)[-k, , drop = FALSE]
    right <- apply(tab[k:1L, , drop = FALSE], 2L, cumsum)[(k - 1L):1L, , drop = FALSE]
    use <- right[, 1L] < left[, 1L]
    left[use, ] <- right[use, , drop = FALSE]
    r <- left[, 1L] - rowSums(left[, -1L, drop = FALSE]^2)
    if (any(!is.finite(r)) || any(r < 1e-5 * left[, 1L])) return(NULL)
    v[, l] <- r / n
  }
  v <- if (b$joint) rowSums(v) else as.numeric(v)
  sqrt(pmax(v, max(v) / n))
}

# Noise levels of the blocks of a fuse() term, from the centered columns X with
# weights w that sum to n. The rows of b$M are repeated for each predictor, a row
# of b$all.
.fuse_noise <- function(b, X, w, index = NULL, n = nrow(X)) {
  force(n)
  q <- nrow(b$all); r <- nrow(b$M)
  # For indicators, replacing identical rows by one with their total
  # weight preserves every weighted inner product, including those
  # used in the projection below. The denominator and floor still use n.
  if (!is.null(index)) {
    X <- X[index$first, index$cols, drop = FALSE]
    w <- index$W
  } else X <- X[, as.integer(t(b$all)), drop = FALSE]
  if (!is.null(w)) X <- sqrt(w) * X
  N <- .sparse_null_basis(b$M)
  if (ncol(N) > 0L) {
    XN <- as.matrix(X %*% Matrix::bdiag(rep(list(N), q)))
    size <- sqrt(colSums(XN^2))
    XN <- XN[, size > 1e-9 * max(sqrt(colSums(X^2))), drop = FALSE]
    if (ncol(XN)) X <- qr.resid(qr(XN), X)
  }
  # The rows of the transpose of M^+, in parts. The penalty matrix of a graph or
  # of a factor is sparse, and that of higher order differences has full row rank.
  k <- ncol(b$M)
  # X is orthogonal to X N, so X M^+ = X B for every right inverse B of M.
  f <- if (!nzchar(Sys.getenv("SSNAL_NO_TERMS_BASIS"))) .right_inverse(b$M)
  if (!is.null(f)) {
    v <- vapply(seq_len(q), function(l) colSums(f$times(X[, (l - 1L) * k + seq_len(k), drop = FALSE])^2), numeric(r)) / n
    v <- if (b$joint) rowSums(matrix(v, r)) else as.numeric(v)
    return(sqrt(pmax(v, max(v) / n)))
  }
  if (b$smooth) {
    Q <- qr(as.matrix(Matrix::t(b$M)), LAPACK = TRUE)
    P <- matrix(0, r, k); P[Q$pivot, ] <- backsolve(qr.R(Q), t(qr.Q(Q)))
    part <- function(at) t(P[at, , drop = FALSE])
  } else {
    A <- Matrix::crossprod(b$M)
    A <- Matrix::Cholesky(Matrix::forceSymmetric(A), Imult = 1e-12 * max(Matrix::diag(A)), LDL = FALSE)
    part <- function(at) as.matrix(Matrix::solve(A, Matrix::t(b$M[at, , drop = FALSE])))
  }
  rows <- seq_len(nrow(X))
  gram <- function(Z) .robust_weighted_gram_cpp(Z, rows, rep(1, length(rows)))
  v <- matrix(0, r, q)
  parts <- split(seq_len(r), (seq_len(r) - 1L) %/% 1000L)
  for (l in seq_len(q)) {
    Z <- X[, (l - 1L) * k + seq_len(k), drop = FALSE]
    if (!b$smooth && ncol(N) == 0L) {       # the diagonal of M A^-1 Z'Z A^-1 M', for a sparse M
      H <- as.matrix(Matrix::solve(A, t(as.matrix(Matrix::solve(A, gram(Z))))))
      v[, l] <- pmax(Matrix::rowSums((b$M %*% H) * b$M), 0) / n
      next
    }
    V <- if (n > k) gram(Z)
    for (at in parts) {
      P_at <- part(at)
      v[at, l] <- (if (is.null(V)) colSums((Z %*% P_at)^2) else colSums((V %*% P_at) * P_at)) / n
    }
  }
  v <- if (b$joint) rowSums(v) else as.numeric(v)
  sqrt(pmax(v, max(v) / n))
}

# All terms as one penalty: D on the coefficients of x[, from], where `from`
# repeats the columns that latent groups share.
# `s` are the units of the coefficients, X the centered columns and w_obs
# the observation weights, which sum to n, or NULL.
.resolve_terms <- function(terms, x_names, p, s, X, w_obs, standardize, other, mcp, raw = NULL, n = nrow(X)) {
  if (inherits(terms, "sparsenal_term")) terms <- list(terms)
  if (!is.list(terms) || !length(terms) || !all(vapply(terms, inherits, NA, "sparsenal_term")))
    stop("terms must be a list of lasso(), group(), fuse() and hierarchy() terms", call. = FALSE)
  used <- unique(unlist(lapply(terms, function(t) unlist(lapply(if (is.list(t$columns)) t$columns else list(t$columns),
                                                                .term_columns, x_names, p)))))
  rest <- setdiff(seq_len(p), used)
  if (length(rest)) {
    shown <- if (is.null(x_names)) rest else x_names[rest]
    message(structure(class = c("sparsenal_terms_message", "message", "condition"), list(call = NULL,
      message = sprintf("%d column(s) in no term, %s: %s\n", length(rest),
                        if (other == "penalized") "penalized one at a time" else "not penalized",
                        paste(c(utils::head(shown, 6L), if (length(shown) > 6L) "..."), collapse = ", ")))))
    if (other == "penalized") { free <- lasso(rest, multiplier = attr(terms, "rest_multiplier") %||% 1); free$rest <- TRUE
      terms <- structure(c(terms, list(free)), estimated = attr(terms, "estimated")) }
  }
  blocks <- lapply(terms, .term_blocks, x_names, p, s)
  copied <- unlist(lapply(blocks, function(b) if (isTRUE(b$copies)) b$cols))
  plain <- unlist(lapply(blocks, function(b) if (!isTRUE(b$copies)) b$cols))
  if (anyDuplicated(copied) || length(intersect(copied, plain)))
    stop(if (any(vapply(blocks, function(b) !is.null(b$parts), NA)))
           "the columns of groups with direction = \"common\" cannot appear in another term" else
           "the columns of overlapping groups with overlap = \"latent\" cannot appear in another term; use overlap = \"direct\"",
         call. = FALSE)
  from <- setdiff(seq_len(p), copied)
  at <- integer(p); at[from] <- seq_along(from)
  i <- j <- v <- id <- w <- dir <- NULL; rows <- 0L
  pair <- integer(length(from))         # the column of the other part of a coefficient with two parts
  indicators <- list()
  index <- copies <- vector("list", length(blocks))
  for (t in seq_along(blocks)) {
    b <- blocks[[t]]; term <- terms[[t]]
    if (!is.null(b$parts)) { jt <- length(from) + b$j; copies[[t]] <- length(from) + b$parts; half <- length(b$own) / 2; pair <- c(pair, length(from) + c(half + seq_len(half), seq_len(half))); from <- c(from, b$own) } else
      if (isTRUE(b$copies)) { jt <- copies[[t]] <- length(from) + seq_along(b$j); from <- c(from, b$j) } else jt <- at[b$j]
    pair <- c(pair, integer(length(from) - length(pair)))
    idx <- if (!is.null(raw) && term$type == "fuse" && !isFALSE(term$reference))
      .terms_indicator(raw, as.integer(b$all), w_obs)
    if (!is.null(idx) && !length(copied)) indicators[[length(indicators) + 1L]] <- idx
    noise <- NULL
    if (!b$scaled && (mcp || (standardize && is.null(term$weights)))) {
      if (!is.null(raw) && isTRUE(b$chain) && !nzchar(Sys.getenv("SSNAL_NO_TERMS_BASIS")))
        noise <- .chain_noise(b, raw, w_obs)
      if (is.null(noise)) noise <- .fuse_noise(b, X, w_obs, idx, n)
    }
    if (!is.null(noise) && !all(is.finite(noise) & noise > 0))
      stop(sprintf("%s(): the columns of the term are constant", term$type), call. = FALSE)
    wt <- term$weights %||% (if (standardize && !b$scaled) noise else b$w)
    if (!is.null(b$parts) && !is.null(term$weights)) {
      if (length(wt) != b$groups) stop(sprintf("group(): weights must be %d finite nonnegative numbers", b$groups), call. = FALSE)
      wt <- c(wt, wt, rep(0, length(b$w) - 2L * b$groups))
    }
    if (!is.numeric(wt) || length(wt) != length(b$w) || any(!is.finite(wt)) || any(wt < 0))
      stop(sprintf("%s(): weights must be %d finite nonnegative numbers", term$type, length(b$w)), call. = FALSE)
    # Multiplying the rows by a and dividing the weights by a leaves the slope
    # of the MCP unchanged and multiplies its concavity by a^2. A fused level is
    # then treated as the standardized column of the equivalent lasso.
    a <- if (!mcp || b$scaled) rep(1, length(wt)) else noise / sqrt(tabulate(b$id, length(wt)))
    index[[t]] <- length(w) + seq_along(wt)
    i <- c(i, rows + b$i); j <- c(j, jt); v <- c(v, a[b$id[b$i]] * b$v); id <- c(id, length(w) + b$id)
    w <- c(w, term$multiplier * wt / a); rows <- rows + max(b$i)
    dir <- c(dir, b$dir %||% logical(length(wt)))
  }
  D <- Matrix::sparseMatrix(i = i, j = j, x = v, dims = c(rows, length(from)))
  on <- w[id] > 0 | dir[id]             # a weight of zero removes the block, except for its direction
  if (!any(w[id] > 0)) stop("the terms contain no penalty (all weights are zero)", call. = FALSE)
  kept <- which(w > 0 | dir)
  list(D = methods::as(D[on, , drop = FALSE], "CsparseMatrix"), id = match(id[on], kept), w = w[kept], dir = if (any(dir)) structure(dir[kept], pair = pair), from = from,
       indicators = indicators, terms = terms, blocks = lapply(index, function(k) match(k, kept)), rest = rest, copies = copies, scale = s)
}
