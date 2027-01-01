#' Formulas with structured penalties
#'
#' The first argument of [sparsenal()] and [cv.sparsenal()] can be a formula,
#' followed by a data frame. Penalties for sets of coefficients are written as
#' terms of the formula, and factors, splines and interactions are coded from
#' the data. The formula is translated into a design matrix and the `terms` of
#' [penalty_terms], which defines the objective and the default weights.
#'
#' @section Terms:
#' * `fuse(f)`: the coefficients of the levels of `f` are fused. The default
#'   compares adjacent levels when `f` is an ordered factor or numeric (one
#'   coefficient for each distinct value), and all pairs of levels otherwise.
#'   `neighbors` changes this to `"adjacent"`, `"all"`, a matrix or data frame
#'   with two columns that gives a pair of levels in each row, or an adjacency
#'   matrix with the levels as row names. A pair can be listed in both
#'   directions.
#' * `fuse(time, order = 2)`: differences of higher order, for a numeric variable
#'   or an ordered factor. The spacing of a numeric variable is used, as in
#'   [trendfilter_matrix_irregular()].
#' * `fuse(z, by = f)`: one slope of `z` for each level of `f`, and the slopes are
#'   fused. The defaults for `neighbors` follow `f`. With several columns, as in
#'   `fuse(cbind(z1, z2), by = f)`, `joint = TRUE` fuses all slopes of two levels
#'   or none. The levels of `f` have separate intercepts only if `f` is also in
#'   the formula.
#' * `fuse(curve)`: the coefficients of the columns of a matrix, in their order.
#' * `group(z1, z2)`, `group(splines::bs(z))`, `group(f)`: all columns of the
#'   variables form one group.
#' * `group(z, by = f)`: one slope of `z` for each level of `f`, and the slopes
#'   form one group, so that `z` has an effect at all levels or at none. With
#'   several columns, as in `group(cbind(z1, z2), by = f)`, there is one group for
#'   each column. The coefficients are those of `fuse(z, by = f)`, and `f` needs
#'   its own term in the same way. `direction = "common"` favors slopes of the
#'   same sign.
#' * `group(sets)`, with `sets` a list of vectors of column names: one group for
#'   each vector, and `overlap` is the penalty for common columns.
#' * `hierarchy((a + b + c)^2)`: main effects and interactions of two variables,
#'   where an interaction is selected only with both main effects.
#'   `hierarchy(a * b + c)` has a single interaction. With a list of vectors of
#'   column names, each vector is a branch that can be dropped as a whole.
#' * `lasso(z1, z2)`: each column is penalized by itself. `multiplier = 0` gives
#'   columns without a penalty.
#' * `offset(z)`, and `strata(f)` for Cox models.
#'
#' Other terms, such as `sex`, `log(z)` or `z1:z2`, are coded as in
#' [stats::model.matrix()]. The argument `other` sets their treatment: penalized
#' one column at a time (the default) or not penalized. A `.` stands for the
#' columns of the data that are not elsewhere in the formula, and `. - id` leaves
#' out `id`. A formula without the four terms above gives the fit of the matrix
#' version with the same `penalty`.
#'
#' The arguments `weights`, `multiplier`, `order`, `joint` and `direction` are
#' those of [penalty_terms]. For example, `fuse(stage, direction = "increasing")`
#' gives effects that never decrease with an ordered factor, and
#' `lasso(z1, z2, direction = "positive")` gives coefficients that are not
#' negative. `group(sets, direction = "common")` favors groups whose coefficients
#' have the same sign. The weights of `fuse()` follow the rows of `neighbors`.
#' The multipliers can also be estimated from the data, with
#' `multipliers = "estimated"` in [sparsenal()] or [cv.sparsenal()].
#'
#' @section Coding:
#' Factors, character and logical variables are coded by indicators of all levels
#' but one. The omitted level of `fuse()` is the first one with observations, or
#' `reference`; the choice changes the coefficients but not the fitted values.
#' The penalties of `group()` and `lasso()` depend on the omitted level, which is
#' the first one.
#'
#' With `neighbors` given as pairs, a level of the factor without observations is
#' kept when it is connected to levels with observations, and its coefficient
#' follows from the penalty. Names that are not levels of the factor are left
#' out. Messages list both cases. [droplevels()] removes unused levels.
#'
#' Suppose the only predictor in a Gaussian model is day of the week.
#' With first differences from Monday to Tuesday and Tuesday to Wednesday
#' and equal edge costs, the fitted means on Monday and Wednesday are 1
#' and 3. If the training fold has no observations on Tuesday, the lasso
#' assigns Tuesday the midpoint, 2. MCP assigns it the preceding value,
#' 1. In a generalized linear model this rule applies on the link scale.
#' See [penalty_terms] for the conditions and the rule for longer runs.
#'
#' In `hierarchy()`, columns are centered before their products are formed, so
#' that a main effect refers to the average value of the other variables.
#'
#' Names in a list are looked up among the columns of the data, and then among
#' the columns of matrices in the data. Names that are not found are left out,
#' with a message. A column that appears in several terms enters the design once,
#' and its penalties add.
#'
#' @section Rows and new data:
#' Rows with a missing value in a variable of the model are left out, with a
#' message. `weights`, `offset`, `foldid` and `strata` are evaluated in the data
#' and follow the same rows. [predict()][predict.sparsenal] takes a data frame,
#' and uses the levels, knots and centers of the training data.
#'
#' @seealso [plot_terms] and [summary.cv.sparsenal()] for the fitted terms;
#'   [penalty_terms], [sparsenal()], [cv.sparsenal()]
#' @examples
#' set.seed(20261224)
#' n <- 300
#' d <- data.frame(age = factor(sample(c("18-34", "35-49", "50-64", "65+"), n, TRUE), ordered = TRUE),
#'                 region = sample(c("NW", "NE", "SW", "SE"), n, TRUE),
#'                 dose = runif(n), sex = sample(c("F", "M"), n, TRUE))
#' d$y <- (d$age > "35-49") + (d$region %in% c("NW", "NE")) + 2 * sin(3 * d$dose) + rnorm(n)
#' borders <- rbind(c("NW", "NE"), c("SW", "SE"), c("NW", "SW"), c("NE", "SE"))
#' fit <- cv.sparsenal(y ~ fuse(age) + fuse(region, neighbors = borders) + group(poly(dose, 3)) + sex,
#'                     data = d, penalty = "mcp")
#' coef(fit)
#' predict(fit, newdata = d[1:3, ])
#' @name formula_terms
NULL

# The formula interface: y ~ fuse(state, neighbors = borders) + group(bs(dose)) + sex.
# The formula and the data frame are translated into x, y and a list of terms
# (R/terms.R), and the matrix version is called. The design kept with the fit
# rebuilds x for new data.
#
# A variable is an expression of the formula, evaluated in the data. A column of
# x is a product of one or two factors, each a column of a numeric variable
# (minus a center) or the indicator of a level.

.formula_terms <- list(
  lasso = function(..., weights = NULL, multiplier = 1, direction = "none") NULL,
  group = function(..., by = NULL, weights = NULL, multiplier = 1, overlap = "latent", direction = "none") NULL,
  fuse = function(columns, neighbors = NULL, by = NULL, reference = NULL, order = 1, joint = FALSE, weights = NULL,
                  multiplier = 1, direction = "none") NULL,
  hierarchy = function(..., weights = NULL, multiplier = 1) NULL)

.formula_stop <- function(...) stop(sprintf(...), call. = FALSE)
.formula_text <- function(e) paste(trimws(deparse(e, width.cutoff = 500L)), collapse = " ")
.formula_shown <- function(v) paste(c(utils::head(v, 6L), if (length(v) > 6L) "..."), collapse = ", ")

# The name of the function in a call, without a package prefix.
.formula_head <- function(e) {
  if (!is.call(e)) return("")
  h <- e[[1L]]
  if (is.call(h) && length(h) == 3L && as.character(h[[1L]]) %in% c("::", ":::")) h <- h[[3L]]
  if (is.name(h)) as.character(h) else ""
}

# The summands of the right-hand side, with their signs.
.formula_summands <- function(e, sign = 1) {
  if (is.call(e)) {
    h <- .formula_head(e)
    if (h == "(") return(.formula_summands(e[[2L]], sign))
    if (h %in% c("+", "-")) {
      last <- .formula_summands(e[[length(e)]], if (h == "-") -sign else sign)
      return(if (length(e) == 3L) c(.formula_summands(e[[2L]], sign), last) else last)
    }
  }
  list(list(expr = e, sign = sign))
}

.formula_is_level <- function(v) is.factor(v) || is.character(v) || is.logical(v)

# The value of a variable on the rows of `data`, and the expression that gives
# the same transformation on new rows (for example the knots of a spline).
.formula_variable <- function(e, data, env) {
  text <- .formula_text(e)
  if (.formula_head(e) %in% c("+", "-", "*", "/", "^", ":", "%in%"))
    .formula_stop("%s: separate variables by commas, and write arithmetic as I(%s)", text, text)
  value <- if (is.name(e)) data[[text]]
  own <- !is.null(value)                                           # a column of the data
  if (!own) value <- .formula_flat(eval(e, data, env))
  if (is.data.frame(value)) .formula_stop("%s is a data frame; convert it with as.matrix()", text)
  if (is.list(value) || is.function(value) || is.null(value))
    .formula_stop("%s is not a variable with one value for each observation", text)
  if (inherits(value, c("Date", "POSIXct", "difftime"))) { value <- as.numeric(value); e <- call("as.numeric", e) }
  if (!(is.numeric(value) || .formula_is_level(value))) .formula_stop("%s is not numeric, logical, character or a factor", text)
  if (is.call(e)) {
    form <- stats::as.formula(call("~", e), env)
    frame <- stats::model.frame(form, data, na.action = stats::na.pass)
    e <- attr(attr(frame, "terms"), "predvars")[[2L]]
  }
  list(text = text, expr = e, value = value, levels = NULL, uses = if (own) text else intersect(all.vars(e), names(data)))
}

# One-dimensional arrays, as returned by tapply(), are used as vectors.
.formula_flat <- function(v) { if (length(dim(v)) == 1L) dim(v) <- NULL; v }
.formula_length <- function(v) if (is.null(dim(v))) length(v) else nrow(v)
.formula_missing <- function(v) if (is.data.frame(v)) !stats::complete.cases(v) else if (is.null(dim(v)) || inherits(v, "Surv"))
  is.na(v) else rowSums(is.na(v)) > 0L
.formula_rows <- function(v, at) if (is.null(dim(v))) v[at] else v[at, , drop = FALSE]

# The values of one factor of a column. `v` holds the value and, for levels, the
# position of each row in the levels of the variable.
.formula_factor <- function(v, f) {
  if (f$type == "level") return(as.numeric(v$code == f$at))
  (if (is.null(dim(v$value))) as.numeric(v$value) else as.numeric(v$value[, f$at])) - f$center
}
.formula_column <- function(values, column) {
  out <- .formula_factor(values[[column[[1L]]$variable]], column[[1L]])
  if (length(column) == 2L) out * .formula_factor(values[[column[[2L]]$variable]], column[[2L]]) else out
}

# Pairs of levels from two columns of names, or from an adjacency matrix with
# row names. Pairs are kept once, in the order given.
.formula_pairs <- function(E, text) {
  if (is.data.frame(E)) E <- vapply(E, as.character, character(nrow(E)))
  if (methods::is(E, "Matrix")) E <- as.matrix(E)
  if (!is.matrix(E)) .formula_stop("neighbors of %s must be \"adjacent\", \"all\", a matrix with two columns, or an adjacency matrix with row names", text)
  square <- nrow(E) == ncol(E) && !is.character(E) && !is.null(rownames(E)) &&
    (is.null(colnames(E)) || identical(rownames(E), colnames(E)))
  if (square) {
    if (anyNA(E)) .formula_stop("neighbors of %s must not contain missing values", text)
    at <- which(E != 0, arr.ind = TRUE)
    E <- cbind(rownames(E)[at[, 1L]], rownames(E)[at[, 2L]])
  }
  if (ncol(E) != 2L || nrow(E) < 1L || anyNA(E))
    .formula_stop("neighbors of %s must have two columns, at least one row and no missing values", text)
  E <- matrix(as.character(E), ncol = 2L)
  keep <- E[, 1L] != E[, 2L] & !duplicated(paste(pmin(E[, 1L], E[, 2L]), pmax(E[, 1L], E[, 2L]), sep = "\r"))
  list(E = E[keep, , drop = FALSE], keep = if (!square) keep)
}

# Whether each of 1..k is connected to one of `from` by the pairs E.
.formula_reached <- function(E, k, from) {
  on <- seq_len(k) %in% from
  repeat {
    new <- on
    new[c(E[on[E[, 1L]], 2L], E[on[E[, 2L]], 1L])] <- TRUE
    if (identical(new, on)) return(on)
    on <- new
  }
}

# x, y and the terms of a formula. `extra` holds the unevaluated arguments with
# one value for each observation.
.formula_design <- function(formula, data, extra, cox, indexed = FALSE) {
  env <- environment(formula) %||% parent.frame()
  if (length(formula) != 3L) stop("the formula needs a response on its left-hand side", call. = FALSE)
  if (!is.null(data) && !is.data.frame(data)) stop("data must be a data frame", call. = FALSE)
  # Surv() is found when the survival package is not attached.
  if (!exists("Surv", envir = env, mode = "function")) { env <- new.env(parent = env); env$Surv <- survival::Surv }
  y <- .formula_flat(eval(formula[[2L]], data, env))
  n <- if (is.null(data)) .formula_length(y) else nrow(data)
  if (!is.null(data)) data[] <- lapply(data, .formula_flat)
  uses <- attr(extra, "uses")
  extra <- lapply(extra, function(e) .formula_flat(eval(e, data, env)))
  extra <- extra[!vapply(extra, is.null, NA)]

  parts <- .formula_summands(formula[[3L]])
  heads <- vapply(parts, function(p) .formula_head(p$expr), "")
  signs <- vapply(parts, `[[`, 0, "sign")
  one <- vapply(parts, function(p) is.numeric(p$expr), NA)
  if (any(vapply(parts[one], function(p) !identical(as.numeric(p$expr) * p$sign, 1), NA)))
    stop("the intercept cannot be removed from the formula, and 1 is the only number that can be a term", call. = FALSE)
  special <- heads %in% names(.formula_terms)
  bad <- (special | heads %in% c("offset", "strata")) & signs < 0
  if (any(bad)) .formula_stop("%s cannot be subtracted", .formula_text(parts[[which(bad)[1L]]]$expr))
  dot <- vapply(parts, function(p) identical(p$expr, quote(.)), NA)
  if (any(dot) && is.null(data)) stop("`.` in the formula requires data", call. = FALSE)
  if (any(dot & signs < 0)) stop("`.` cannot be subtracted", call. = FALSE)
  ordinary <- !(one | special | dot | heads %in% c("offset", "strata"))
  # Subtracted names are left out of `.`.
  left_out <- unlist(lapply(parts[ordinary & signs < 0], function(p) if (is.name(p$expr)) as.character(p$expr)))
  if (any(dot)) ordinary <- ordinary & !(signs < 0 & vapply(parts, function(p) is.name(p$expr), NA))
  for (p in parts[ordinary]) {
    inside <- intersect(all.names(p$expr), names(.formula_terms))
    if (length(inside) && any(vapply(inside, function(h) grepl(paste0("(^|[^[:alnum:]._])", h, "\\("), .formula_text(p$expr)), NA)))
      .formula_stop("%s: %s() must be a term by itself", .formula_text(p$expr), inside[1L])
    if ("." %in% all.vars(p$expr)) stop("`.` must be a term by itself", call. = FALSE)
  }

  # ---- variables: evaluated first, so that rows with missing values are known
  variables <- list()
  entered <- new.env(hash = TRUE)                                  # position of a variable by its text
  add <- function(v) {
    if (!is.null(entered[[v$text]])) return(entered[[v$text]])
    if (.formula_length(v$value) != n)
      .formula_stop("%s has %d values, and %s %d", v$text, .formula_length(v$value),
                    if (is.null(data)) "the response has" else "data has", n)
    variables[[length(variables) + 1L]] <<- v
    assign(v$text, length(variables), envir = entered)
  }
  matrices <- if (!is.null(data)) names(data)[vapply(data, function(v) is.matrix(v) && !is.null(colnames(v)), NA)]
  inner <- lapply(data[matrices], colnames)
  # Names of columns of the data, or of the columns of a matrix in the data.
  inner_names <- unlist(inner, use.names = FALSE)
  known <- function(v) v %in% names(data) | v %in% inner_names
  by_name <- function(v) {
    if (!is.null(data[[v]])) return(list(variable = add(.formula_variable(as.name(v), data, env)), at = NULL))
    m <- matrices[vapply(inner, function(k) v %in% k, NA)]
    if (length(m) > 1L) .formula_stop("%s is a column of more than one matrix in data: %s", v, paste(m, collapse = ", "))
    list(variable = add(.formula_variable(as.name(m), data, env)), at = match(v, inner[[m]]))
  }
  # An argument of a term: a list of sets of columns given by name, or a variable.
  argument <- function(e, sets = TRUE) {
    text <- .formula_text(e)
    if (!.formula_head(e) %in% c("+", "-", "*", "/", "^", ":")) {
      v <- eval(e, data, env)
      named <- if (is.list(v) && !is.data.frame(v)) v else if (is.character(v) && length(v) && !(is.name(e) && text %in% names(data)) && all(known(v))) list(v)
      if (!is.null(named)) {
        if (!length(named) || !all(vapply(named, is.character, NA)))
          .formula_stop("%s must be a list of vectors with the names of columns of data", text)
        if (!sets && is.list(v)) .formula_stop("%s: a list of sets of columns is an argument of group() without by, or of hierarchy()", text)
        absent <- setdiff(unlist(named), c(names(data), inner_names))
        found <- lapply(named, function(k) unique(k[known(k)]))
        some <- lengths(found) > 0L
        if (!any(some)) .formula_stop("%s names no column of data", text)
        if (length(absent))
          message(sprintf("%s: %d name(s) that are not columns of data are left out: %s", text, length(absent), .formula_shown(absent)))
        sets <- found[some]
        # Lists of names often refer to a single matrix. Locate all the
        # columns at once. A data column with the same name takes precedence.
        keys <- unlist(sets, use.names = FALSE)
        if (length(matrices) == 1L && !any(keys %in% names(data))) {
          k <- add(.formula_variable(as.name(matrices), data, env))
          at <- match(keys, inner[[1L]])
          indices <- split(at, rep.int(seq_along(sets), lengths(sets)))
          sets <- lapply(indices, function(index) lapply(index, function(i) list(variable = k, at = i)))
          names(sets) <- names(found[some])
        } else sets <- lapply(sets, function(k) lapply(k, by_name))
        return(list(text = text, sets = sets, kept = some, list = is.list(v)))
      }
    }
    list(text = text, variable = add(.formula_variable(e, data, env)))
  }
  option <- function(e) if (is.null(e)) NULL else eval(e, data, env)

  calls <- lapply(parts[special], function(p) {
    type <- .formula_head(p$expr); template <- .formula_terms[[type]]
    e <- p$expr; e[[1L]] <- as.name(type)
    a <- as.list(tryCatch(match.call(template, e, expand.dots = FALSE), error = function(err)
      .formula_stop("%s: %s", .formula_text(p$expr), conditionMessage(err))))[-1L]
    if (type != "fuse") {
      a$vars <- a[["..."]]; a[["..."]] <- NULL
      extra_names <- setdiff(names(a$vars), c("", "columns", "groups", "tree"))
      if (length(extra_names)) .formula_stop("%s has no argument %s", .formula_text(p$expr), paste(extra_names, collapse = ", "))
    } else { a$vars <- a["columns"]; a$columns <- NULL }
    if (!length(a$vars) || is.null(a$vars[[1L]])) .formula_stop("%s names no variable", .formula_text(p$expr))
    out <- list(type = type, text = .formula_text(p$expr), weights = option(a$weights),
                multiplier = if (is.null(a$multiplier)) 1 else option(a$multiplier),
                direction = if (is.null(a$direction)) "none" else option(a$direction))
    if (type == "group") out$overlap <- option(a$overlap) %||% "latent"
    if (type == "fuse") {
      out$arg <- argument(a$vars[[1L]], sets = FALSE)
      out$by <- if (!is.null(a$by)) add(.formula_variable(a$by, data, env))
      out$neighbors <- option(a$neighbors); out$reference <- option(a$reference)
      out$order <- if (is.null(a$order)) 1 else option(a$order)
      out$joint <- if (is.null(a$joint)) FALSE else option(a$joint)
    } else if (type == "hierarchy") {
      if (length(a$vars) != 1L) .formula_stop("%s: give the interactions as one expression, such as (a + b + c)^2", out$text)
      e <- a$vars[[1L]]
      if (.formula_head(e) %in% c("+", "-", "*", "^", ":", "(")) {
        tt <- stats::terms(stats::as.formula(call("~", e), env))
        in_term <- attr(tt, "factors") > 0
        if (any(attr(tt, "order") > 2L)) .formula_stop("%s: interactions of more than two variables are not available", out$text)
        main <- which(attr(tt, "order") == 1L); pairs <- which(attr(tt, "order") == 2L)
        if (!length(pairs)) .formula_stop("%s contains no interaction", out$text)
        parents <- t(apply(in_term[, pairs, drop = FALSE], 2L, which))
        at <- apply(in_term[, main, drop = FALSE], 2L, which)      # the variable of each main effect
        if (!all(parents %in% at)) .formula_stop("%s: each interaction needs both of its main effects", out$text)
        out$parents <- matrix(match(parents, at), ncol = 2L)
        out$main <- vapply(as.list(attr(tt, "variables"))[-1L][at], function(v) add(.formula_variable(v, data, env)), 0L)
      } else {
        out$args <- list(argument(e))
        if (!isTRUE(out$args[[1L]]$list)) .formula_stop("%s: give interactions such as a * b, or a list of branches with the names of their columns", out$text)
      }
    } else {
      if (!is.null(a$by)) out$by <- add(.formula_variable(a$by, data, env))
      out$args <- lapply(unname(a$vars), argument, sets = type == "group" && is.null(out$by))
      if (length(out$args) > 1L && any(vapply(out$args, function(g) isTRUE(g$list), NA)))
        .formula_stop("%s: a list of groups must be the only variable of the term", out$text)
    }
    out
  })
  offsets <- vapply(parts[heads == "offset"], function(p) add(.formula_variable(call("I", p$expr[[2L]]), data, env)), 0L)
  if (any(heads == "strata")) {
    if (!cox) stop("strata() in the formula requires family = \"cox\"", call. = FALSE)
    if (!is.null(extra$strata) || sum(heads == "strata") > 1L) stop("strata are given more than once", call. = FALSE)
    s <- lapply(as.list(parts[[which(heads == "strata")]]$expr)[-1L], eval, data, env)
    extra$strata <- if (length(s) == 1L) s[[1L]] else interaction(s, drop = TRUE)
  }
  plain <- NULL
  if (any(ordinary)) {
    rhs <- NULL
    for (p in parts[ordinary]) rhs <- if (is.null(rhs)) (if (p$sign > 0) p$expr else call("-", p$expr)) else call(if (p$sign > 0) "+" else "-", rhs, p$expr)
    frame <- stats::model.frame(stats::as.formula(call("~", rhs), env), data, na.action = stats::na.pass)
    plain <- list(terms = attr(frame, "terms"), frame = frame)
    if (nrow(frame) != n) .formula_stop("the variables of %s have %d values instead of %d", .formula_text(rhs), nrow(frame), n)
  }
  if (any(dot)) {
    in_calls <- unlist(lapply(c(list(formula[[2L]]), lapply(parts[!dot], `[[`, "expr")), all.vars))
    rest <- setdiff(names(data), c(in_calls, left_out, uses))
    rest <- vapply(rest, function(v) add(.formula_variable(as.name(v), data, env)), 0L)
  }

  # ---- rows with missing values
  if (.formula_length(y) != n) .formula_stop("the response has %d values, and data has %d rows", .formula_length(y), n)
  for (a in names(extra)) if (.formula_length(extra[[a]]) != n)
    .formula_stop("%s must have one value for each of the %d rows of data", a, n)
  ok <- !.formula_missing(y)
  for (v in variables) ok <- ok & !.formula_missing(v$value)
  for (v in extra) ok <- ok & !.formula_missing(v)
  if (!is.null(plain)) ok <- ok & !.formula_missing(plain$frame)
  if (!any(ok)) stop("each row has a missing value", call. = FALSE)
  if (!all(ok)) {
    message(sprintf("%d row(s) with missing values are not used", sum(!ok)))
    y <- .formula_rows(y, ok); extra <- lapply(extra, .formula_rows, ok)
    for (k in seq_along(variables)) variables[[k]]$value <- .formula_rows(variables[[k]]$value, ok)
    if (!is.null(plain)) plain$frame <- plain$frame[ok, , drop = FALSE]
  }
  if (is.factor(y)) y <- droplevels(y)
  m <- sum(ok)

  # ---- columns of x
  columns <- list(); values <- list(); titles <- character(0)
  position <- new.env(hash = TRUE)                                 # of a column name
  # Delay constructing the indicators until we know whether the model
  # needs a dense design. Compare the actual values on a name collision.
  slopes <- indexed && !identical(Sys.getenv("SSNAL_TERMS_SLOPES"), "0") &&
    any(vapply(calls, function(t) !is.null(t$by), NA))
  indexed <- indexed && (slopes || any(heads == "fuse"))
  value_at <- function(j) if (is.list(values[[j]])) value_of(columns[[j]]) else values[[j]]
  enter <- function(name, column, value, longer = NULL, defer = FALSE) {
    for (k in c(name, longer)) {
      at <- position[[k]]
      if (!is.null(at) && identical(value_at(at), value)) return(at)
      if (is.null(at)) { name <- k; break }
      name <- NULL
    }
    if (is.null(name)) name <- utils::tail(make.unique(c(titles, longer %||% k)), 1L)
    at <- length(columns) + 1L
    columns[[at]] <<- column; values[[at]] <<- if (defer) list() else value; titles[at] <<- name
    assign(name, at, envir = position)
    at
  }
  # The levels of a variable, in the order of a factor or of the numbers.
  code <- function(k, levels = NULL) {
    v <- variables[[k]]$value
    if (!is.null(dim(v))) .formula_stop("%s is a matrix; a factor is required", variables[[k]]$text)
    if (is.null(variables[[k]]$code)) {
      f <- if (is.factor(v)) v else factor(v)
      variables[[k]]$levels <<- base::levels(f)
      variables[[k]]$code <<- as.integer(f)
      variables[[k]]$ordered <<- is.ordered(v) || is.numeric(v)
      variables[[k]]$known <<- tabulate(as.integer(f), nlevels(f)) > 0L
    }
    variables[[k]]
  }
  center <- function(v) if (is.null(extra$weights)) mean(v) else sum(extra$weights * v) / sum(extra$weights)
  value_of <- function(column) .formula_column(variables, column)
  # The columns that code a variable: itself, or the indicators of the levels
  # after the first one.
  factors <- function(k, at = NULL) {
    v <- variables[[k]]
    if (.formula_is_level(v$value)) {
      v <- code(k); on <- which(v$known)
      if (length(on) < 2L) .formula_stop("%s has a single level", v$text)
      return(list(f = lapply(on[-1L], function(l) list(variable = k, type = "level", at = l, center = 0)),
                  names = paste0(v$text, v$levels[on[-1L]])))
    }
    q <- if (is.null(dim(v$value))) 1L else ncol(v$value)
    inner <- colnames(v$value)
    keep <- at %||% seq_len(q)
    # A set may request just one of thousands of columns in a matrix.
    longer <- if (is.null(dim(v$value))) v$text else if (!length(keep)) character() else
      paste0(v$text, (inner %||% seq_len(q))[keep])
    short <- if (!is.null(inner) && is.name(v$expr)) inner[keep] else longer
    list(f = lapply(keep, function(l) list(variable = k, type = "value", at = l, center = 0)), names = short, longer = longer)
  }
  enter_all <- function(k, at = NULL) {
    f <- factors(k, at)
    vapply(seq_along(f$f), function(l) enter(f$names[l], f$f[l], value_of(f$f[l]), f$longer[l]), 0L)
  }
  set_columns <- function(set) unique(unlist(lapply(set, function(k) enter_all(k$variable, k$at))))

  # Pairs of levels to fuse, as positions in `levels`, the levels that are kept,
  # and the row weights that belong to the pairs.
  level_pairs <- function(t, v) {
    E <- t$neighbors; text <- v$text
    observed <- which(v$known)
    if (length(observed) < 2L) .formula_stop("%s: %s has a single level with observations", t$text, text)
    if (!identical(t$direction, "none") && is.null(E) && !v$ordered)
      .formula_stop("%s: direction requires an order of the levels. Use an ordered factor, or give pairs of levels (lower, higher) in neighbors", t$text)
    rule <- if (is.null(E)) (if (v$ordered) "adjacent" else "all") else if (is.character(E) && is.null(dim(E)) && length(E) == 1L) E
    if (!is.null(rule)) {
      if (!rule %in% c("adjacent", "all")) .formula_stop("%s: neighbors must be \"adjacent\", \"all\" or pairs of levels", t$text)
      k <- length(observed)
      if (rule == "all" && is.null(E) && k > 300L)
        .formula_stop("%s: %s has %d levels without an order. Give the pairs of levels to compare in neighbors, or neighbors = \"all\" for all %d pairs", t$text, text, k, k * (k - 1) / 2)
      E <- if (rule == "adjacent") cbind(seq_len(k - 1L), seq_len(k)[-1L]) else t(utils::combn(k, 2L))
      return(list(keep = observed, E = E, weights = t$weights, rule = rule))
    }
    pairs <- .formula_pairs(E, text)
    at <- matrix(match(pairs$E, v$levels), ncol = 2L)
    inside <- !is.na(at[, 1L]) & !is.na(at[, 2L])
    if (!any(inside)) .formula_stop("%s: no pair in neighbors names two levels of %s", t$text, text)
    if (!all(inside))
      message(sprintf("%s: %d pair(s) in neighbors with a name that is not a level of %s are left out: %s", t$text, sum(!inside), text,
                      .formula_shown(setdiff(pairs$E, v$levels))))
    if (!is.null(t$weights)) {
      if (is.null(pairs$keep) || length(t$weights) != length(pairs$keep))
        .formula_stop("%s: weights must have one entry for each row of neighbors, a matrix with two columns", t$text)
      t$weights <- t$weights[pairs$keep][inside]
    }
    at <- at[inside, , drop = FALSE]
    reached <- .formula_reached(at, length(v$levels), observed)
    use <- reached[at[, 1L]]
    keep <- which(reached)
    empty <- setdiff(keep, observed)
    if (length(empty))
      message(sprintf("%s: %d level(s) without observations are estimated from their neighbors: %s", t$text, length(empty),
                      .formula_shown(v$levels[empty])))
    alone <- setdiff(observed, at)
    if (length(alone))
      message(sprintf("%s: %d level(s) have no neighbor and are not fused: %s", t$text, length(alone), .formula_shown(v$levels[alone])))
    list(keep = keep, E = matrix(match(at[use, ], keep), ncol = 2L), weights = t$weights[use], rule = "pairs")
  }

  # One column for each predictor and level of `by`: a list with the columns of
  # each level in `keep`.
  slope_columns <- function(f, by, keep) {
    v <- variables[[by]]
    lapply(keep, function(l) vapply(seq_along(f$f), function(j) {
      column <- list(f$f[[j]], list(variable = by, type = "level", at = l, center = 0))
      enter(paste0(f$names[j], ":", v$text, v$levels[l]), column, value_of(column), defer = slopes)
    }, 0L))
  }

  build <- list(
    lasso = function(t) {
      cols <- unique(unlist(lapply(t$args, function(a) if (is.null(a$sets)) enter_all(a$variable) else set_columns(unlist(a$sets, FALSE)))))
      list(term = lasso(cols, t$weights, t$multiplier, t$direction), info = list(columns = cols))
    },
    group = function(t) {
      if (!is.null(t$by)) {
        f <- lapply(t$args, function(a) factors(a$variable))
        f <- list(f = unlist(lapply(f, `[[`, "f"), FALSE), names = unlist(lapply(f, `[[`, "names")))
        v <- code(t$by)
        keep <- which(v$known)
        if (length(keep) < 2L) .formula_stop("%s: %s has a single level with observations", t$text, v$text)
        units <- slope_columns(f, t$by, keep)
        sets <- lapply(seq_along(f$f), function(j) vapply(units, `[`, 0L, j))
        return(list(term = group(sets, t$weights, t$multiplier, t$overlap, t$direction),
                    info = list(columns = sets, labels = f$names, by = t$by, levels = v$levels[keep])))
      }
      a <- t$args[[1L]]
      if (isTRUE(a$list)) {
        sets <- lapply(a$sets, set_columns)
        labels <- names(a$sets) %||% paste("group", which(a$kept))
        if (!is.null(t$weights) && length(t$weights) == length(a$kept)) t$weights <- t$weights[a$kept]
      } else {
        sets <- list(unique(unlist(lapply(t$args, function(a) if (is.null(a$sets)) enter_all(a$variable) else set_columns(a$sets[[1L]])))))
        labels <- paste(vapply(t$args, `[[`, "", "text"), collapse = ", ")
      }
      # A transformation of one numeric variable, such as a spline, is plotted as a curve.
      curve <- NULL
      if (!isTRUE(a$list) && length(t$args) == 1L && is.null(a$sets)) {
        v <- variables[[a$variable]]
        raw <- if (is.call(v$expr) && is.matrix(v$value) && length(v$uses) == 1L) data[[v$uses]]
        if (is.numeric(raw) && is.null(dim(raw)))
          curve <- list(variable = a$variable, name = v$uses, range = range(raw[ok]), center = unname(apply(v$value, 2L, center)))
      }
      list(term = group(unname(sets), t$weights, t$multiplier, t$overlap, t$direction), info = list(columns = sets, labels = labels, curve = curve))
    },
    hierarchy = function(t) {
      if (is.null(t$main)) {
        a <- t$args[[1L]]
        sets <- lapply(a$sets, set_columns)
        if (!is.null(t$weights) && length(t$weights) == length(a$kept)) t$weights <- t$weights[a$kept]
        return(list(term = hierarchy(tree = unname(sets), weights = t$weights, multiplier = t$multiplier),
                    info = list(columns = sets, labels = names(a$sets) %||% paste("branch", which(a$kept)))))
      }
      main <- lapply(t$main, enter_all)
      coded <- lapply(t$main, function(k) {
        f <- factors(k)
        f$f <- lapply(f$f, function(g) { g$center <- center(value_of(list(g))); g })
        f
      })
      inter <- lapply(seq_len(nrow(t$parents)), function(r) {
        a <- coded[[t$parents[r, 1L]]]; b <- coded[[t$parents[r, 2L]]]
        cols <- NULL
        for (j in seq_along(b$f)) for (i in seq_along(a$f)) {
          column <- list(a$f[[i]], b$f[[j]])
          v <- value_of(column)
          if (any(v != 0)) cols <- c(cols, enter(paste(a$names[i], b$names[j], sep = ":"), column, v))
        }
        cols
      })
      labels <- vapply(t$main, function(k) variables[[k]]$text, "")
      list(term = hierarchy(main = main, interactions = inter, parents = t$parents, weights = t$weights, multiplier = t$multiplier),
           info = list(columns = c(main, inter), labels = c(labels, paste(labels[t$parents[, 1L]], labels[t$parents[, 2L]], sep = ":")),
                       parents = t$parents))
    },
    fuse = function(t) {
      a <- t$arg
      if (!is.null(t$by)) return(build$by(t))
      v <- if (is.null(a$sets)) variables[[a$variable]]
      if (is.null(v) || !is.null(dim(v$value))) {                  # the columns in their order
        cols <- if (is.null(v)) set_columns(unlist(a$sets, FALSE)) else enter_all(a$variable)
        if (!is.null(t$reference)) .formula_stop("%s: reference applies to a factor", t$text)
        term <- fuse(cols, t$neighbors %||% "adjacent", order = t$order, joint = t$joint, weights = t$weights, multiplier = t$multiplier, direction = t$direction)
        if (is.character(term$neighbors) && !is.null(dim(term$neighbors))) term$neighbors <- .term_positions(term$neighbors, titles[cols], length(cols), "neighbors")
        return(list(term = term, info = list(columns = cols, labels = titles[cols])))
      }
      if (t$joint) .formula_stop("%s: joint = TRUE requires `by`", t$text)
      v <- code(a$variable)
      smooth <- !identical(as.numeric(t$order), 1)
      if (smooth) {
        if (!v$ordered || !is.null(t$neighbors) || !is.null(t$reference))
          .formula_stop("%s: order > 1 requires a numeric variable or an ordered factor, without neighbors or reference", t$text)
        L <- list(keep = which(v$known), weights = t$weights, rule = "adjacent")
      } else L <- level_pairs(t, v)
      labels <- v$levels[L$keep]
      first <- if (is.null(t$reference)) match(TRUE, v$known[L$keep]) else match(as.character(t$reference), labels)
      if (length(first) != 1L || is.na(first)) .formula_stop("%s: reference must be one of the levels %s", t$text, .formula_shown(labels))
      rows <- c(first, seq_along(labels)[-first])                  # the reference level comes first
      cols <- vapply(L$keep[rows[-1L]], function(l) {
        column <- list(list(variable = a$variable, type = "level", at = l, center = 0))
        enter(paste0(v$text, v$levels[l]), column, value_of(column), defer = indexed)
      }, 0L)
      term <- fuse(cols, if (smooth) "adjacent" else matrix(match(L$E, rows), ncol = 2L), reference = labels[first],
                   order = t$order, weights = L$weights, multiplier = t$multiplier, direction = t$direction)
      if (first != 1L && !smooth) term$level_order <- rows
      if (smooth && is.numeric(v$value)) term$positions <- sort(unique(v$value))
      list(term = term, info = list(columns = cols, variable = a$variable, levels = labels, reference = labels[first], rule = L$rule,
                                    n = tabulate(v$code, length(v$levels))[L$keep], positions = if (is.numeric(v$value)) sort(unique(v$value))))
    },
    by = function(t) {
      if (!is.null(t$reference)) .formula_stop("%s: reference applies to a factor without `by`", t$text)
      if (is.null(t$arg$sets)) { f <- factors(t$arg$variable) } else {
        f <- lapply(unlist(t$arg$sets, FALSE), function(k) factors(k$variable, k$at))
        f <- list(f = unlist(lapply(f, `[[`, "f"), FALSE), names = unlist(lapply(f, `[[`, "names")))
      }
      v <- code(t$by)
      smooth <- !identical(as.numeric(t$order), 1)
      L <- if (smooth) {
        if (!v$ordered || !is.null(t$neighbors)) .formula_stop("%s: order > 1 requires a numeric or ordered `by`, without neighbors", t$text)
        list(keep = which(v$known), weights = t$weights, rule = "adjacent")
      } else level_pairs(t, v)
      units <- slope_columns(f, t$by, L$keep)
      labels <- v$levels[L$keep]
      term <- fuse(units, if (smooth) "adjacent" else L$E, order = t$order, joint = t$joint, weights = L$weights, multiplier = t$multiplier,
                   direction = t$direction)
      if (smooth && is.numeric(v$value)) term$positions <- sort(unique(v$value))
      list(term = term, info = list(columns = units, by = t$by, predictors = f$names, levels = labels, rule = L$rule,
                                    n = tabulate(v$code, length(v$levels))[L$keep], positions = if (is.numeric(v$value)) sort(unique(v$value))))
    })

  built <- lapply(calls, function(t) {
    b <- build[[t$type]](t)
    b$info <- c(list(type = t$type, text = t$text, keys = unique(c(
      if (!is.null(t$arg)) t$arg$text, unlist(lapply(t$args, `[[`, "text")), b$info$curve$name,
      vapply(variables[c(t$by, t$main)], `[[`, "", "text")))), b$info)
    b
  })
  if (!is.null(plain)) {
    frame <- droplevels(plain$frame)
    attr(plain$terms, "intercept") <- 1L
    M <- stats::model.matrix(plain$terms, frame)
    plain <- list(terms = plain$terms, levels = stats::.getXlevels(plain$terms, frame), contrasts = attr(M, "contrasts"))
    M <- M[, colnames(M) != "(Intercept)", drop = FALSE]
    for (j in seq_len(ncol(M))) enter(colnames(M)[j], list(plain = j), as.numeric(M[, j]))
  }
  if (any(dot)) for (k in rest) if (!.formula_is_level(variables[[k]]$value) || sum(code(k)$known) > 1L) enter_all(k)
  if (!length(columns)) stop("the formula contains no predictor", call. = FALSE)
  x <- if (indexed) .formula_index(values, titles, built, variables, m, columns, slopes)
  if (is.null(x)) {
    if (indexed) for (j in which(vapply(values, is.list, NA))) values[[j]] <- value_at(j)
    x <- matrix(unlist(values, use.names = FALSE), m, dimnames = list(NULL, titles))
  }
  names(columns) <- titles
  if (length(offsets)) {
    total <- Reduce(`+`, lapply(offsets, function(k) as.numeric(variables[[k]]$value)))
    extra$offset <- (extra$offset %||% 0) + total
  }
  keep <- lapply(variables, `[`, c("text", "expr", "levels", "uses"))
  # A retained reference level has no column but is valid in predictions.
  used <- unlist(columns, FALSE, FALSE)
  used <- used[vapply(used, function(f) is.list(f) && f$type == "level", NA)]
  used <- split(vapply(used, function(f) as.integer(f$at), 0L), vapply(used, function(f) f$variable, 0L))
  for (k in seq_along(keep)) if (!is.null(keep[[k]]$levels))
    keep[[k]]$known <- variables[[k]]$known | seq_along(keep[[k]]$levels) %in% used[[as.character(k)]]
  for (b in built) if (!is.null(b$info$reference)) {
    k <- b$info$variable
    keep[[k]]$known[match(b$info$reference, keep[[k]]$levels)] <- TRUE
  }
  list(x = x, y = y, terms = lapply(built, `[[`, "term"), extra = extra, rows = if (all(ok)) NULL else which(ok),
       design = list(formula = formula, env = env, variables = keep, columns = columns, offsets = offsets, plain = plain,
                     info = lapply(built, `[[`, "info")))
}

# x and the offset for new data; rows with missing values are marked in `ok`.
.formula_newx <- function(design, data) {
  n <- nrow(data); env <- design$env
  absent <- setdiff(unlist(c(lapply(design$variables, `[[`, "uses"), if (!is.null(design$plain)) all.vars(design$plain$terms))), names(data))
  absent <- absent[!vapply(absent, exists, NA, envir = env)]
  if (length(absent)) .formula_stop("newdata has no column %s", .formula_shown(absent))
  ok <- rep(TRUE, n)
  values <- lapply(design$variables, function(v) {
    value <- if (is.name(v$expr)) data[[as.character(v$expr)]]
    value <- .formula_flat(if (is.null(value)) eval(v$expr, data, env) else value)
    if (.formula_length(value) != n) .formula_stop("%s has %d values for the %d rows of newdata", v$text, .formula_length(value), n)
    ok <<- ok & !.formula_missing(value)
    code <- if (!is.null(v$levels)) match(as.character(value), v$levels)
    if (!is.null(code)) {
      new <- !is.na(value) & (is.na(code) | !v$known[code])
      if (any(new)) .formula_stop("%s has value(s) that are not in the training data: %s", v$text, .formula_shown(unique(as.character(value[new]))))
    }
    list(value = value, code = code)
  })
  M <- NULL
  if (!is.null(design$plain)) {
    frame <- stats::model.frame(design$plain$terms, data, na.action = stats::na.pass, xlev = design$plain$levels)
    ok <- ok & !.formula_missing(frame)
    M <- stats::model.matrix(design$plain$terms, frame, contrasts.arg = design$plain$contrasts)
    M <- M[, colnames(M) != "(Intercept)", drop = FALSE]
  }
  x <- vapply(design$columns, function(column) if (!is.null(column$plain)) as.numeric(M[, column$plain]) else
    .formula_column(values, column), numeric(n))
  offset <- if (length(design$offsets)) Reduce(`+`, lapply(design$offsets, function(k) as.numeric(values[[k]]$value)))
  list(x = matrix(x, n, dimnames = list(NULL, names(design$columns))), offset = offset, ok = ok)
}

# Predictions for a data frame; `predict_x` takes a matrix and an offset.
.formula_predict <- function(object, newdata, newoffset, predict_x) {
  if (!is.null(newoffset) && length(newoffset) != nrow(newdata))
    .formula_stop("newoffset has length %d but newdata has %d rows", length(newoffset), nrow(newdata))
  new <- .formula_newx(object$design, newdata)
  offset <- if (is.null(new$offset)) newoffset else new$offset + (newoffset %||% 0)
  if (all(new$ok)) return(predict_x(new$x, offset))
  some <- predict_x(new$x[new$ok, , drop = FALSE], offset[new$ok])
  out <- matrix(NA_real_, nrow(newdata), ncol(some), dimnames = list(NULL, colnames(some)))
  out[new$ok, ] <- some
  out
}

# sparsenal() or cv.sparsenal() called with a formula. `call` is the matched
# call with all arguments, `frame` the environment of the caller.
.formula_fit <- function(call, frame, fitter) {
  args <- as.list(call)[-1L]
  at <- if ("x" %in% names(args)) "x" else "formula"
  formula <- eval(args[[at]], frame)
  if (!inherits(formula, "formula")) stop("formula must be a formula such as y ~ fuse(age) + sex", call. = FALSE)
  data <- if (!is.null(args$data)) eval(args$data, frame)
  if (!is.null(args$y)) {                                          # the second argument by position
    second <- eval(args$y, frame)
    if (!is.null(data) || !is.data.frame(second)) stop("with a formula, y is the left-hand side and the second argument is data", call. = FALSE)
    data <- second
  }
  if (!is.null(args$terms)) stop("terms are given in the formula", call. = FALSE)
  by_row <- intersect(c("weights", "offset", "strata", "foldid"), names(args))
  extra <- structure(args[by_row], uses = unlist(lapply(args[by_row], all.vars)))
  rest <- lapply(args[setdiff(names(args), c(at, "x", "y", "data", by_row))], eval, frame)
  if (is.null(environment(formula))) environment(formula) <- frame
  family <- rest$family
  indexed <- (identical(fitter, sparsenal) ||
              (identical(fitter, cv.sparsenal) && !isTRUE(rest$parallel) &&
               !identical(Sys.getenv("SSNAL_TERMS_CV_MOMENTS"), "0"))) &&
    identical(family %||% "gaussian", "gaussian") &&
    identical(rest$multipliers %||% "fixed", "fixed") &&
    (is.null(rest$tol) || (is.numeric(rest$tol) && length(rest$tol) == 1L && isTRUE(rest$tol >= 1e-9))) &&
    !identical(Sys.getenv("SSNAL_TERMS_MOMENTS"), "0")
  d <- .formula_design(formula, data, extra, cox = identical(family, "cox"), indexed = indexed)
  if (!length(d$terms) && !is.null(rest$other) && identical(rest$other[1L], "unpenalized"))
    stop("other = \"unpenalized\" requires a term lasso(), group(), fuse() or hierarchy() in the formula", call. = FALSE)
  if (!length(d$terms)) rest$other <- NULL
  out <- do.call(fitter, c(list(x = d$x, y = d$y), if (length(d$terms)) list(terms = d$terms), d$extra, rest), quote = TRUE)
  out$call <- call
  keep <- function(fit) { fit$call <- call; fit$design <- d$design; fit$rows <- d$rows; fit }
  if (is.null(out$sparsenal.fit)) keep(out) else { out$sparsenal.fit <- keep(out$sparsenal.fit); out }
}

.formula_line <- function(x) if (!is.null(x$design)) cat("  Formula: ", .formula_text(x$design$formula), "\n", sep = "")

# Whether sparsenal() was called with a formula, as x or as formula = .
.is_formula_call <- function(x, dots) if (missing(x)) "formula" %in% names(dots) else inherits(x, "formula")
