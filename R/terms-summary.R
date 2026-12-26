# Summaries and plots of a fit at one value of lambda. Each term gives one table
# (.term_table), from which both the printed summary and the plot are made.

# Components of a graph on 1..k with the edges E, numbered by first vertex.
.term_sets <- function(E, k) {
  set <- seq_len(k)
  if (nrow(E)) repeat {
    low <- pmin(set[E[, 1L]], set[E[, 2L]])
    new <- set
    for (side in 1:2) {
      at <- tapply(low, E[, side], min)
      new[as.integer(names(at))] <- pmin(new[as.integer(names(at))], at)
    }
    new <- new[new]                                  # each vertex takes the label of its label
    if (identical(new, set)) break
    set <- new
  }
  match(set, unique(set))
}

# Coefficients closer than this count as equal: the solvers set differences to
# zero exactly, up to the rounding of the coefficients.
.term_tolerance <- function(b) 1e-6 * max(abs(b), 0)

.term_text <- function(term, names) {
  cols <- if (is.list(term$columns)) unique(unlist(term$columns)) else term$columns
  if (is.numeric(cols) && !is.null(names)) cols <- names[cols]
  sprintf("%s(%s)", term$type, if (length(cols) > 4L) sprintf("%s, ..., %s", cols[1L], cols[length(cols)]) else paste(cols, collapse = ", "))
}

# The table of term t at path point l, with the pieces that the plot needs.
.term_table <- function(fit, t, l) {
  term <- fit$terms[[t]]; info <- if (t <= length(fit$design$info)) fit$design$info[[t]]
  beta <- fit$beta; names <- rownames(beta); p <- nrow(beta)
  if (is.null(names)) names <- paste0("V", seq_len(p))
  b <- as.numeric(beta[, l]); size <- fit$term_penalty$scale * b
  out <- list(type = term$type, text = info$text %||% .term_text(term, rownames(beta)), keys = info$keys, info = info)
  columns <- function(v) .term_columns(v, rownames(beta), p)
  norm <- function(v) sqrt(sum(v^2))

  if (term$type == "fuse") {
    k <- .term_blocks(term, rownames(beta), p, rep(1, p))
    ref <- !isFALSE(term$reference)
    units <- is.list(term$columns)
    B <- matrix(b[k$all], nrow(k$all)); if (ref) B <- cbind(0, B)     # predictor by level
    q <- nrow(B); m <- ncol(B)
    labels <- if (ref) c(if (is.character(term$reference)) term$reference else "(reference)", info$short %||% names[k$all[1L, ]]) else
      if (units) names(term$columns) %||% (info$levels %||% paste("unit", seq_len(m))) else names[k$all[1L, ]]
    if (!is.null(info$levels) && ref) labels <- c(info$reference, setdiff(info$levels, info$reference))
    if (!is.null(info$levels) && units) labels <- info$levels
    predictors <- if (units) info$predictors %||% names[k$all[, 1L]] else NA_character_
    change <- as.matrix(k$M %*% t(if (ref) B[, -1L, drop = FALSE] else B))      # contrast by predictor
    zero <- abs(change) <= .term_tolerance(B)
    if (term$joint) zero[] <- rowSums(!zero) == 0
    out$smooth <- k$smooth
    out$reference <- if (ref) labels[1L]
    out$ordered <- if (is.null(info$rule)) identical(term$neighbors, "adjacent") else info$rule == "adjacent"
    order <- if (ref && !is.null(info$levels)) match(info$levels, labels) else seq_len(m)
    per <- lapply(seq_len(q), function(j) {
      d <- data.frame(predictor = predictors[j], level = labels, coefficient = B[j, ], stringsAsFactors = FALSE)
      if (k$smooth) {
        d$change <- FALSE
        d$change[which(!zero[, j]) + (term$order %/% 2L)] <- TRUE
      } else {
        M <- methods::as(k$M, "TsparseMatrix")
        E <- lapply(split(M@j + 1L + ref, factor(M@i + 1L, seq_len(nrow(M)))), function(v) if (length(v) == 1L) c(1L, v) else v)
        E <- matrix(as.integer(unlist(E)), ncol = 2L, byrow = TRUE)
        if (j == 1L) out$edges <<- matrix(match(E, order), ncol = 2L)
        d$set <- .term_sets(E[zero[, j], , drop = FALSE], m)
      }
      d <- d[order, , drop = FALSE]
      if (!k$smooth) d$set <- match(d$set, unique(d$set))
      if (!is.null(info$n)) d$observations <- info$n
      d
    })
    d <- do.call(rbind, per); rownames(d) <- NULL
    if (!units) d$predictor <- NULL
    names(d)[names(d) == "level"] <- if (is.null(info$levels) && !ref && !units) "column" else "level"
    out$kind <- if (units) "slopes" else "levels"
    out$order <- term$order
    out$table <- d
    return(out)
  }

  if (term$type == "lasso") {
    cols <- columns(term$columns)
    out$kind <- "columns"
    if (isTRUE(term$rest)) { out$text <- "Columns in no term"; out$keys <- "other" }
    out$table <- data.frame(column = names[cols], coefficient = b[cols], selected = b[cols] != 0, stringsAsFactors = FALSE)
    return(out)
  }

  if (!is.null(term$n_main)) {
    blocks <- lapply(term$columns, columns)
    main <- seq_len(term$n_main)
    pairs <- unlist(blocks[-main])
    own <- c(lapply(blocks[main], setdiff, pairs), blocks[-main])
    parents <- info$parents %||% t(vapply(blocks[-main], function(v) which(vapply(blocks[main], function(g) all(v %in% g), NA))[1:2], integer(2)))
    labels <- info$labels %||% {
      a <- vapply(own[main], function(v) paste(names[v], collapse = ","), "")
      c(a, paste(a[parents[, 1L]], a[parents[, 2L]], sep = ":"))
    }
    out$kind <- "interactions"; out$parents <- parents
    out$table <- data.frame(effect = labels, type = rep(c("main", "interaction"), c(length(main), length(own) - length(main))),
      columns = lengths(own), coefficient = vapply(own, function(v) if (length(v) == 1L) b[v] else NA_real_, 0),
      norm = vapply(own, function(v) norm(size[v]), 0), selected = vapply(own, function(v) any(b[v] != 0), NA), stringsAsFactors = FALSE)
    return(out)
  }

  sets <- lapply(term$columns, columns)
  at <- fit$term_penalty$copies[[t]]                 # each group has its own copies of shared columns
  value <- if (is.null(at)) lapply(sets, function(v) size[v]) else {
    v <- (if (is.matrix(at)) fit$latent[at[, 1L], l] + fit$latent[at[, 2L], l] else fit$latent[at, l]) * fit$term_penalty$scale[unlist(sets)]
    unname(split(v, rep(seq_along(sets), lengths(sets))))
  }
  out$kind <- "groups"
  labels <- info$labels %||% names(term$columns) %||% (if (length(sets) == 1L) .term_text(term, rownames(beta)) else paste(if (term$type == "group") "group" else "branch", seq_along(sets)))
  out$table <- data.frame(group = labels, columns = lengths(sets), nonzero = vapply(value, function(v) sum(v != 0), 0L),
    norm = vapply(value, norm, 0), selected = vapply(value, function(v) any(v != 0), NA), stringsAsFactors = FALSE)
  if (identical(term$direction, "common"))
    out$table$sign <- vapply(value, function(v) if (all(v == 0)) "" else if (all(v >= 0)) "positive" else if (all(v <= 0)) "negative" else "both", "")
  out$members <- lapply(sets, function(v) names[v])
  out
}

.term_tables <- function(fit, l) {
  out <- lapply(seq_along(fit$terms), function(t) .term_table(fit, t, l))
  free <- if (identical(fit$other, "unpenalized")) fit$term_penalty$rest
  names <- rownames(fit$beta) %||% paste0("V", seq_len(nrow(fit$beta)))
  if (length(free))
    out <- c(out, list(list(type = "free", text = "Columns in no term, not penalized", keys = "other", kind = "columns",
      table = data.frame(column = names[free], coefficient = fit$beta[free, l], selected = TRUE, stringsAsFactors = FALSE))))
  if (is.null(fit$terms)) {
    b <- fit$beta[, l]
    out <- list(list(type = "coefficients", text = "Coefficients", keys = "coefficients", kind = "columns",
      table = data.frame(column = names, coefficient = b, selected = b != 0, stringsAsFactors = FALSE, row.names = NULL)))
  }
  out
}

.model_summary <- function(fit, s, name = NULL, measure = NULL) {
  if (is.list(fit$beta) || is.null(dim(fit$beta)) || length(dim(fit$beta)) != 2L) stop("a summary at one lambda needs a fit with one response", call. = FALSE)
  l <- .lambda_columns(fit, s)
  if (length(l) != 1L) stop("s must be a single value of lambda", call. = FALSE)
  tables <- .term_tables(fit, l)
  structure(list(call = fit$call, formula = fit$design$formula, family = fit$family,
    penalty = if (is.null(fit$terms)) fit$penalty %||% "lasso" else if (identical(fit$penalty, "groupfusedmcp")) "mcp" else "lasso",
    tuning = .fit_tuning_name(fit), lambda = fit$lambda[l], selection = name, measure = measure,
    intercept = if (!is.null(fit$a0)) fit$a0[l], certified = fit$certified[l],
    multipliers = .multiplier_table(fit, vapply(tables, `[[`, "", "text"), fit$lambda[l]),
    tables = stats::setNames(lapply(tables, `[[`, "table"), make.unique(vapply(tables, `[[`, "", "text"))), details = tables),
    class = "sparsenal_model_summary")
}

#' Summary of the selected model
#'
#' Describes a fit at one value of `lambda` in the units of the model. For a
#' model with structured terms (see [formula_terms] and [penalty_terms]) there is
#' one table for each term: the sets of levels that share a coefficient, the
#' selected groups, or the selected main effects and interactions. Other fits
#' have one table with the nonzero coefficients.
#'
#' @param object a `cv.sparsenal` object.
#' @param s `"lambda.1se"` (default), `"lambda.min"`, or a value of lambda.
#' @param ... ignored.
#' @param x a summary.
#' @param digits significant digits.
#' @param max the largest number of rows printed for a term.
#' @return An object of class `sparsenal_model_summary`. Its element `tables` is a
#'   list of data frames, one for each term, with all rows:
#'   * `fuse()`: the coefficient of each level, with the reference level at zero,
#'     and the `set` of levels that share it, where levels are in one set when
#'     fused differences connect them. For `order > 1`, `change` marks the points
#'     at which the polynomial changes. With `by`, there are rows for each
#'     `predictor`.
#'   * `group()` and branches of `hierarchy()`: the number of columns and of
#'     nonzero coefficients, and the norm of the coefficients of the group. The
#'     norm refers to standardized columns unless the fit used
#'     `standardize = FALSE`. For overlapping groups with `overlap = "latent"` it
#'     refers to the part of the coefficients that belongs to the group. With
#'     `direction = "common"`, `sign` is the sign of the nonzero coefficients, or
#'     `"both"`.
#'   * main effects and interactions: the coefficient, when the effect has a
#'     single column, and the norm.
#'   * `lasso()` and columns in no term: the coefficients.
#' @seealso [plot.cv.sparsenal()] with the argument `term` for plots of one term.
#' @examples
#' set.seed(20261224)
#' n <- 300
#' d <- data.frame(age = factor(sample(c("18-34", "35-49", "50-64", "65+"), n, TRUE), ordered = TRUE),
#'                 z1 = rnorm(n), z2 = rnorm(n), z3 = rnorm(n))
#' d$y <- (d$age > "35-49") + d$z1 + rnorm(n)
#' fit <- cv.sparsenal(y ~ fuse(age) + group(z1, z2) + z3, data = d)
#' summary(fit)
#' summary(fit)$tables[["fuse(age)"]]
#' @method summary cv.sparsenal
#' @export
summary.cv.sparsenal <- function(object, s = c("lambda.1se", "lambda.min"), ...) {
  name <- if (is.character(s)) match.arg(s, c("lambda.1se", "lambda.min"))
  value <- if (is.null(name)) s else object[[name]]
  l <- .lambda_columns(object$sparsenal.fit, value)
  at <- if (length(l) == 1L) match(object$sparsenal.fit$lambda[l], object$lambda)
  .model_summary(object$sparsenal.fit, value, name,
                 if (length(at) && !is.na(at)) list(name = object$name, value = object$cvm[at], se = object$cvsd[at]))
}

#' @rdname summary.cv.sparsenal
#' @export
print.sparsenal_model_summary <- function(x, digits = 3, max = 20, ...) {
  # A column of numbers has as many decimals as its largest entry needs.
  number <- function(v) {
    top <- max(abs(v), 0)
    if (!top) return(rep("0", length(v)))
    places <- digits - floor(log10(top)) - (length(v) == 1L)
    if (places > 8 || places < -2) return(format(signif(v, digits), trim = TRUE))
    text <- formatC(v, format = "f", digits = max(places, 0), big.mark = ",")
    small <- v != 0 & abs(v) < 10^-places
    text[small] <- formatC(v[small], format = "g", digits = 1)
    text
  }
  cat(sprintf("%s model, %s, at %s = %s%s\n", .family_title(x$family),
              if (all(vapply(x$details, function(d) d$type == "coefficients", NA))) paste("penalty =", x$penalty) else
                sprintf("structured terms with the %s penalty", if (x$penalty == "mcp") "MCP" else "lasso"),
              x$tuning, format(signif(x$lambda, 4)), if (is.null(x$selection)) "" else sprintf(" (%s)", x$selection)))
  if (!is.null(x$formula)) cat(strwrap(.formula_text(x$formula), width = min(getOption("width"), 100L), indent = 2L, exdent = 6L), sep = "\n")
  if (!is.null(x$measure)) cat(sprintf("  %s: %s (standard error %s)\n", x$measure$name, number(x$measure$value), number(x$measure$se)))
  if (isFALSE(x$certified)) cat("  This fitted point did not pass the numerical certificate.\n")
  if (!is.null(x$intercept)) cat(sprintf("  Intercept: %s\n", number(x$intercept)))
  if (!is.null(m <- x$multipliers)) {
    cat("\nMultipliers of lambda, estimated from the data\n")
    shown <- data.frame(term = m$term, multiplier = vapply(m$multiplier, number, ""), "tuning parameter" = format(signif(m$tuning, digits), trim = TRUE), check.names = FALSE)
    cat(paste0("  ", utils::capture.output(print(shown, row.names = FALSE, right = TRUE))), sep = "\n")
  }
  for (d in x$details) { cat("\n"); .print_term(d, number, max) }
  invisible(x)
}

.family_title <- function(family) {
  family <- as.character(family)[1L]
  switch(family, gaussian = "Gaussian", binomial = "Binomial", poisson = "Poisson", cox = "Cox", family)
}

.count <- function(n, what, plural = paste0(what, "s")) sprintf("%d %s", n, if (n == 1L) what else plural)

.print_term <- function(d, number, max) {
  z <- d$table
  width <- min(getOption("width"), 100L)
  more <- function(n, what) if (n > max) cat(sprintf("    ... and %s\n", .count(n - max, paste("more", what))))
  # Coefficients with the names that share them.
  shared <- function(z, name) {
    sets <- split(seq_len(nrow(z)), z$set)
    value <- vapply(sets, function(i) z$coefficient[i[1L]], 0)
    if (!d$ordered) { sets <- sets[order(value)]; value <- sort(value) }
    show <- seq_len(min(length(sets), max))
    text <- formatC(c("coefficient", number(value[show])), width = 15)
    what <- if (name == "column") "columns" else "levels"
    cat(text[1L], "  ", what, "\n", sep = "")
    for (k in show) {
      at <- z[[name]][sets[[k]]]
      label <- if (d$ordered && length(at) > 3L) sprintf("%s to %s (%d %s)", at[1L], at[length(at)], length(at), what) else
        if (length(at) > 40L) sprintf("%s, ... (%d %s)", paste(at[1:20], collapse = ", "), length(at), what) else paste(at, collapse = ", ")
      cat(strwrap(label, width = width, initial = paste0(text[k + 1L], "  "), prefix = strrep(" ", 17L)), sep = "\n")
    }
    more(length(sets), "set")
  }
  if (d$kind == "levels") {
    name <- if ("column" %in% names(z)) "column" else "level"
    from <- if (!is.null(d$reference)) sprintf("; coefficients are differences from %s", d$reference) else ""
    if (d$smooth) {
      at <- z[[name]][z$change]
      cat(sprintf("%s: %s, %s%s\n", d$text, .count(nrow(z), name), .count(length(at), "change point"), from))
      if (length(at)) cat(strwrap(paste("changes at", paste(utils::head(at, 5 * max), collapse = ", "), if (length(at) > 5 * max) "..."), width = width, prefix = "    "), sep = "\n")
      return(invisible())
    }
    k <- max(z$set)
    cat(if (k == 1L) sprintf("%s: all %s share a coefficient\n", d$text, .count(nrow(z), name)) else
      sprintf("%s: %s in %s%s\n", d$text, .count(nrow(z), name), .count(k, "set"), from))
    if (k > 1L) shared(z, name)
  } else if (d$kind == "slopes") {
    q <- unique(z$predictor)
    cat(sprintf("%s: slopes for %s\n", d$text, .count(nrow(z) / length(q), "level")))
    for (v in utils::head(q, max)) {
      one <- z[z$predictor == v, , drop = FALSE]
      if (d$smooth) {
        at <- one$level[one$change]
        cat(sprintf("  %s: %s%s\n", v, .count(length(at), "change point"), if (length(at)) paste0(" at ", paste(at, collapse = ", ")) else ""))
      } else {
        k <- max(one$set)
        cat(sprintf("  %s: %s\n", v, if (k == 1L) paste("one slope,", number(one$coefficient[1L])) else .count(k, "set")))
        if (k > 1L) shared(one, "level")
      }
    }
    more(length(q), "predictor")
  } else if (d$kind == "groups" && nrow(z) == 1L) {
    cat(sprintf("%s: %s%s\n", d$text, if (z$selected) "selected" else "not selected",
                if (z$selected) sprintf(" (%s, norm %s)", .count(z$columns, "column"), number(z$norm)) else ""))
  } else {
    on <- z[z$selected, , drop = FALSE]
    what <- switch(d$kind, groups = if (d$type == "group") "group" else "branch", columns = "column", interactions = "effect")
    if (d$type == "free") cat(sprintf("%s: %s\n", d$text, .count(nrow(z), "column"))) else
      if (d$type == "coefficients") cat(sprintf("Coefficients: %d of %d nonzero\n", nrow(on), nrow(z))) else
      if (d$kind == "interactions") cat(sprintf("%s: %d of %s and %d of %s selected\n", d$text, sum(on$type == "main"), .count(sum(z$type == "main"), "main effect"),
                                                sum(on$type == "interaction"), .count(sum(z$type == "interaction"), "interaction"))) else
        cat(sprintf("%s: %d of %s selected\n", d$text, nrow(on), .count(nrow(z), what, if (what == "branch") "branches" else paste0(what, "s"))))
    if (!nrow(on)) return(invisible())
    on <- if (d$kind == "columns") on[order(-abs(on$coefficient)), c("column", "coefficient")] else if (d$kind == "groups")
      on[order(-on$norm), c("group", "columns", "nonzero", if (!is.null(on$sign)) "sign", "norm")] else on[, c("effect", if (!all(is.na(on$coefficient))) "coefficient", if (anyNA(on$coefficient)) "norm")]
    shown <- utils::head(on, max)
    for (v in intersect(c("coefficient", "norm"), names(shown))) {
      known <- !is.na(shown[[v]])
      text <- rep("", nrow(shown)); text[known] <- number(shown[[v]][known]); shown[[v]] <- text
    }
    text <- utils::capture.output(print(shown, row.names = FALSE, right = TRUE))
    cat(paste0("   ", text), sep = "\n")
    more(nrow(on), what)
  }
  invisible()
}
