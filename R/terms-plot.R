# Plots of one term at one value of lambda, made from the tables of
# R/terms-summary.R.

#' Plots of the terms of a model
#'
#' With the argument `term`, the `plot()` methods of fits and cross-validation
#' results show one term of a model with structured terms (see [formula_terms]
#' and [penalty_terms]) at one value of `lambda`:
#' `plot(cvfit, term = "age")`, `plot(fit, term = "fuse(age)", s = 0.1)`.
#'
#' @details The form of the plot depends on the term.
#'   * `fuse()`: the coefficient of each level, with a line that joins levels in
#'     one set. Ordered levels are on the horizontal axis; unordered levels have
#'     one row each and are sorted by coefficient, and with more than 40 levels
#'     there is one row for each set. For `order > 1` the fitted curve is drawn,
#'     with points at the positions where the polynomial changes.
#'   * `fuse()` with `map`: the regions filled by coefficient, with a dark line
#'     around the regions that share a coefficient. Coefficients of levels are
#'     differences from a reference level, which is arbitrary, so the map shows
#'     differences from the average over the observations. `map` is an `sf` object
#'     or a data frame of polygons with columns `long`, `lat` and `group`, such as
#'     `ggplot2::map_data("state")`. Without `by`, the column of `map` that
#'     contains the most levels is used.
#'   * `group()` with several groups, and branches of `hierarchy()`: the norm of
#'     the coefficients of each group.
#'   * `group()` with one transformed variable, such as
#'     `group(splines::bs(dose))`: the fitted effect as a function of the
#'     variable.
#'   * `hierarchy()` with main effects and interactions: a table with main effects
#'     on the diagonal and interactions below it.
#'   * `lasso()`, a single group, and columns in no term (`term = "other"`): the
#'     coefficients.
#'
#'   For the binomial, Poisson and Cox models the coefficients are log odds
#'   ratios, log rate ratios and log hazard ratios. The tables behind the plots
#'   are returned by [summary.cv.sparsenal()].
#' @return A `ggplot` object. The arguments `main`, `sub`, `xlab`, `ylab`, `xlim`
#'   and `ylim` are accepted as for the other plots, except that maps and tables of
#'   interactions do not use limits.
#' @examples
#' set.seed(20261224)
#' n <- 500
#' d <- data.frame(job = sample(LETTERS[1:8], n, TRUE), dose = runif(n, 0, 3),
#'                 a = rnorm(n), b = rnorm(n), c = rnorm(n))
#' d$y <- (d$job %in% c("B", "D", "F")) + 2 * sin(2 * d$dose) + d$a + d$b + d$a * d$b + rnorm(n)
#' cvfit <- cv.sparsenal(y ~ fuse(job) + group(splines::bs(dose, df = 6)) + hierarchy((a + b + c)^2),
#'                       data = d, penalty = "mcp")
#' if (requireNamespace("ggplot2", quietly = TRUE) &&
#'     utils::packageVersion("ggplot2") >= "3.5.0") {
#'   print(plot(cvfit, term = "job"))
#'   print(plot(cvfit, term = "dose"))
#'   print(plot(cvfit, term = "hierarchy((a + b + c)^2)"))
#' }
#' @name plot_terms
NULL

# Whether a plot is of one term, with a check of the arguments that need one.
.plot_one_term <- function(term, s, map, by) {
  if (!is.null(term)) {
    if (is.null(s)) stop("s, the value of lambda, is required with term", call. = FALSE)
    return(TRUE)
  }
  if (!is.null(map) || !is.null(by) || is.numeric(s)) stop("s, map and by are for the plot of one term; name it with term", call. = FALSE)
  FALSE
}

.plot_cv_term <- function(x, s, term, map, by, dots) {
  name <- if (is.character(s)) match.arg(s, c("lambda.1se", "lambda.min"))
  .plot_model_term(x$sparsenal.fit, if (is.null(name)) s else x[[name]], term, map, by, dots, name)
}

# Poles and midpoint of coefficients shown by color. The poles come from the
# coefficient palette, so that no color is read as a method.
.term_colors <- c(low = .sn_coefficient_colors[1L], mid = "#EFEFEF", high = .sn_coefficient_colors[5L])

.term_fill <- function(value, name) {
  top <- max(abs(value), 0, na.rm = TRUE); if (!top) top <- 1
  ggplot2::scale_fill_gradient2(name = name, low = .term_colors[["low"]], mid = .term_colors[["mid"]],
    high = .term_colors[["high"]], midpoint = 0, limits = c(-top, top), na.value = "white",
    guide = ggplot2::guide_colourbar(theme = ggplot2::theme(legend.key.width = ggplot2::unit(9, "lines"),
      legend.key.height = ggplot2::unit(0.6, "lines"), legend.title.position = "top")))
}

.term_find <- function(tables, term) {
  text <- vapply(tables, `[[`, "", "text")
  if (is.numeric(term) && length(term) == 1L && term %in% seq_along(tables)) return(tables[[term]])
  plain <- function(v) gsub("[[:space:]]", "", v)
  if (is.character(term) && length(term) == 1L && !is.na(term)) {
    hit <- which(plain(text) == plain(term))
    if (!length(hit)) hit <- which(vapply(tables, function(d) plain(term) %in% plain(d$keys), NA))
    if (length(hit) == 1L) return(tables[[hit]])
    if (length(hit)) stop(sprintf("'%s' appears in more than one term: %s", term, paste(text[hit], collapse = ", ")), call. = FALSE)
  }
  stop("term must name one term by its text, its variable or its position: ", paste(text, collapse = ", "), call. = FALSE)
}

.count_label <- function(names, max = 4L) {
  if (length(names) <= max) paste(names, collapse = ", ") else
    sprintf("%s, ... (%d levels)", paste(names[seq_len(max - 1L)], collapse = ", "), length(names))
}

.plot_model_term <- function(fit, s, term, map = NULL, by = NULL, dots = list(), name = NULL) {
  .plot_require_ggplot2("terms")
  model <- .model_summary(fit, s, name)
  d <- .term_find(model$details, term)
  unit <- switch(.family_title(fit$family), Binomial = "log odds ratio", Poisson = "log rate ratio", Cox = "log hazard ratio", "coefficient")
  style <- .sn_methods[.sn_method_key(fit), ]
  at <- sprintf("%s = %s%s", model$tuning, format(signif(model$lambda, 4)), if (is.null(name)) "" else sprintf(" (%s)", name))
  finish <- function(p, sub, xlab, ylab, limits = TRUE, width = 95L) {
    options <- .sn_plot_options(dots, list(main = d$text, sub = .sn_wrap_text(paste0(sub, " ", at, "."), width), xlab = xlab, ylab = ylab))
    p + .sn_plot_labs(options) + (if (limits) .sn_plot_limits(options)) + .sn_plot_theme() +
      ggplot2::theme(plot.caption.position = "plot")
  }
  zero <- function(...) ggplot2::geom_vline(xintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.4)
  if (!is.null(map)) {
    if (!d$kind %in% c("levels", "slopes") || d$smooth) stop("map requires a fuse() term with levels", call. = FALSE)
    return(.plot_term_map(d, map, by, unit, finish))
  }
  z <- d$table
  about <- if (is.null(d$reference)) "" else sprintf(" relative to %s", d$reference)
  Unit <- paste0(toupper(substr(unit, 1L, 1L)), substring(unit, 2L))

  if (d$kind %in% c("levels", "slopes")) {
    names(z)[names(z) == "column"] <- "level"
    if (is.null(z$predictor)) z$predictor <- ""
    many <- length(unique(z$predictor)) > 1L
    shared <- if (d$smooth || anyDuplicated(z[c("predictor", "set")])) "Levels joined by a line share a coefficient;" else "No levels share a coefficient;"
    facet <- if (many) ggplot2::facet_wrap(ggplot2::vars(.data$predictor), scales = if (d$ordered) "free_y" else "free_x")
    ylab <- if (d$kind == "slopes") paste("Slope", if (unit == "coefficient") "" else sprintf("(%s)", unit)) else paste0(Unit, about)
    if (d$ordered) {
      values <- d$info$positions
      if (is.null(values) && d$smooth) values <- suppressWarnings(as.numeric(z$level[seq_len(sum(z$predictor == z$predictor[1L]))]))
      m <- nrow(z) / length(unique(z$predictor))
      numeric <- length(values) == m && !anyNA(values)
      z$x <- rep(if (numeric) values else seq_len(m), length.out = nrow(z))
      p <- ggplot2::ggplot(z, ggplot2::aes(x = .data$x, y = .data$coefficient)) +
        ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.4)
      if (d$smooth) {
        p <- p + ggplot2::geom_line(colour = style$color, linewidth = 0.8) +
          ggplot2::geom_point(data = z[z$change, , drop = FALSE], shape = 21, size = 3, fill = style$color, colour = "white", stroke = 0.8)
        sub <- "Points mark the positions at which the polynomial changes;"
      } else {
        runs <- do.call(rbind, lapply(split(z, list(z$predictor, z$set), drop = TRUE), function(v)
          data.frame(predictor = v$predictor[1L], x = min(v$x), xend = max(v$x), y = v$coefficient[1L])))
        p <- p + ggplot2::geom_segment(data = runs, ggplot2::aes(x = .data$x, xend = .data$xend, y = .data$y, yend = .data$y),
            colour = style$color, linewidth = 1) +
          ggplot2::geom_point(shape = 21, size = if (m > 40) 1.8 else 3, fill = style$color, colour = "white", stroke = if (m > 40) 0.4 else 0.8)
        sub <- shared
      }
      labels <- z$level[seq_len(m)]
      p <- p + facet + if (numeric) ggplot2::scale_x_continuous() else ggplot2::scale_x_continuous(breaks = seq_len(m), labels = labels,
        minor_breaks = NULL, guide = ggplot2::guide_axis(check.overlap = TRUE, angle = if (sum(nchar(labels) + 2) > 80) 45 else NULL))
      return(finish(p, sub, d$keys[1L] %||% "Column", trimws(ylab)))
    }
    # Levels without an order: one row for each, or one for each set.
    rows <- if (max(tabulate(match(z$predictor, unique(z$predictor)))) <= 40L) z else
      do.call(rbind, lapply(split(z, list(z$predictor, z$set), drop = TRUE), function(v)
        data.frame(level = .count_label(v$level), coefficient = v$coefficient[1L], set = v$set[1L], predictor = v$predictor[1L])))
    grouped <- nrow(rows) < nrow(z)
    order <- order(rows$predictor, rows$coefficient, rows$set)
    rows <- rows[order, , drop = FALSE]
    if (many) {                                      # the order of the average slope, with ties kept together
      average <- tapply(rows$coefficient, rows$level, mean)
      rows$y <- match(rows$level, names(sort(average)))
      labels <- names(sort(average))
    } else { rows$y <- seq_len(nrow(rows)); labels <- rows$level }
    runs <- do.call(rbind, lapply(split(rows, list(rows$predictor, rows$set), drop = TRUE), function(v)
      data.frame(predictor = v$predictor[1L], x = v$coefficient[1L], y = min(v$y), yend = max(v$y))))
    p <- ggplot2::ggplot(rows, ggplot2::aes(x = .data$coefficient, y = .data$y)) + zero()
    if (!grouped) p <- p + ggplot2::geom_segment(data = runs, ggplot2::aes(x = .data$x, xend = .data$x, y = .data$y, yend = .data$yend),
                                                 colour = style$color, linewidth = 1)
    p <- p + ggplot2::geom_point(shape = 21, size = 3, fill = style$color, colour = "white", stroke = 0.8) + facet +
      ggplot2::scale_y_continuous(breaks = seq_along(labels), labels = labels, minor_breaks = NULL,
                                  guide = ggplot2::guide_axis(check.overlap = TRUE))
    return(finish(p, if (grouped) "One row for each set of levels that share a coefficient;" else shared, trimws(ylab), NULL))
  }

  if (d$kind == "interactions") return(.plot_term_interactions(d, z, unit, finish))
  if (d$kind == "groups" && nrow(z) == 1L && !is.null(d$info$curve)) {
    v <- d$info$curve; x <- seq(v$range[1L], v$range[2L], length.out = 200L)
    basis <- eval(fit$design$variables[[v$variable]]$expr, stats::setNames(list(x), v$name), fit$design$env)
    basis <- matrix(as.numeric(basis), length(x))
    b <- fit$beta[d$info$columns[[1L]], match(model$lambda, fit$lambda)]
    curve <- data.frame(x = x, effect = as.numeric(sweep(basis, 2L, v$center) %*% b))
    p <- ggplot2::ggplot(curve, ggplot2::aes(x = .data$x, y = .data$effect)) +
      ggplot2::geom_hline(yintercept = 0, colour = .sn_plot_colors[["rule"]], linewidth = 0.4) +
      ggplot2::geom_line(colour = style$color, linewidth = 0.9)
    return(finish(p, "The effect averages zero over the training data;", v$name, if (unit == "coefficient") "Effect" else sprintf("Effect (%s)", unit)))
  }
  single <- d$kind == "groups" && nrow(z) == 1L
  value <- if (d$kind == "columns" || single) "coefficient" else "norm"
  if (single) {
    j <- if (is.null(names <- rownames(fit$beta))) as.integer(sub("^V", "", d$members[[1L]])) else match(d$members[[1L]], names)
    z <- data.frame(column = d$members[[1L]], coefficient = as.numeric(fit$beta[j, match(model$lambda, fit$lambda)]))
    z$selected <- z$coefficient != 0
  }
  names(z)[names(z) %in% c("column", "group")] <- "label"
  z$value <- z[[value]]
  total <- nrow(z); on <- sum(z$selected)
  note <- if (d$type == "free") "These columns are not penalized" else sprintf("%d of %s selected", on, .count(total, if (value == "norm") (if (d$type == "group") "group" else "branch") else "column",
                                                  if (value == "norm" && d$type != "group") "branches" else paste0(if (value == "norm") "group" else "column", "s")))
  if (total > 40L) z <- z[z$selected, , drop = FALSE]
  if (nrow(z) > 40L) { z <- z[order(-abs(z$value))[1:40], , drop = FALSE]; note <- paste0(note, "; the 40 largest are shown") }
  z <- z[order(if (value == "norm") z$value else -seq_len(nrow(z))), , drop = FALSE]
  if (value == "coefficient" && total > 12L) z <- z[order(z$value), , drop = FALSE]
  z$y <- seq_len(nrow(z))
  z$state <- factor(ifelse(z$selected, "selected", "not selected"), c("selected", "not selected"))
  p <- ggplot2::ggplot(z, ggplot2::aes(x = .data$value, y = .data$y)) + zero() +
    ggplot2::geom_segment(ggplot2::aes(x = 0, xend = .data$value, yend = .data$y), colour = style$color, linewidth = 0.8) +
    ggplot2::geom_point(ggplot2::aes(fill = .data$state, colour = .data$state), shape = 21, size = 3, stroke = 0.8) +
    ggplot2::scale_fill_manual(name = NULL, values = c(selected = style$color, "not selected" = "white"), guide = if (length(unique(z$state)) > 1L) "legend" else "none") +
    ggplot2::scale_colour_manual(name = NULL, values = c(selected = "white", "not selected" = .sn_plot_colors[["neutral"]]), guide = if (length(unique(z$state)) > 1L) "legend" else "none") +
    ggplot2::scale_y_continuous(breaks = z$y, labels = z$label, minor_breaks = NULL, expand = ggplot2::expansion(add = 0.6))
  finish(p, paste0(note, ";"), if (value == "norm") "Norm of the coefficients of the group (standardized columns)" else Unit, NULL)
}

# Main effects on the diagonal and interactions below it.
.plot_term_interactions <- function(d, z, unit, finish) {
  main <- which(z$type == "main"); q <- length(main)
  cells <- rbind(data.frame(row = seq_len(q), column = seq_len(q), k = main),
                 data.frame(row = pmax(d$parents[, 1L], d$parents[, 2L]), column = pmin(d$parents[, 1L], d$parents[, 2L]), k = setdiff(seq_len(nrow(z)), main)))
  signed <- !anyNA(z$coefficient)
  cells$value <- if (signed) z$coefficient[cells$k] else z$norm[cells$k]
  cells$selected <- z$selected[cells$k]
  keep <- if (q > 15L) sort(unique(c(cells$row[cells$selected], cells$column[cells$selected]))) else seq_len(q)
  if (!length(keep)) keep <- seq_len(min(q, 15L))
  cells <- cells[cells$row %in% keep & cells$column %in% keep, , drop = FALSE]
  cells$row <- match(cells$row, keep); cells$column <- match(cells$column, keep)
  labels <- z$effect[main][keep]; m <- length(keep)
  cells$fill <- ifelse(cells$selected, cells$value, NA)
  top <- max(abs(cells$value), 0)
  cells$text <- ifelse(cells$selected, formatC(cells$value, format = "f", digits = if (top >= 100) 0 else if (top >= 10) 1 else 2), "")
  cells$text <- sub("^-(0[.]?0*)$", "\\1", cells$text)
  cells$ink <- ifelse(cells$selected & abs(cells$value) > 0.75 * top, "white", .sn_plot_colors[["ink"]])
  name <- if (signed) paste0(toupper(substr(unit, 1L, 1L)), substring(unit, 2L)) else "Norm"
  p <- ggplot2::ggplot(cells, ggplot2::aes(x = .data$column, y = .data$row)) +
    ggplot2::geom_tile(ggplot2::aes(fill = .data$fill), width = 0.94, height = 0.94,
                       colour = .sn_plot_colors[["tick"]], linewidth = 0.3) +
    (if (signed) .term_fill(cells$value, name) else
      ggplot2::scale_fill_gradient(name = name, low = .term_colors[["mid"]], high = .term_colors[["high"]], limits = c(0, if (top) top else 1), na.value = "white"))
  if (m <= 12L) p <- p + ggplot2::geom_text(ggplot2::aes(label = .data$text), colour = cells$ink, size = 3.1)
  p <- p + ggplot2::scale_x_continuous(breaks = seq_len(m), labels = labels, minor_breaks = NULL, expand = ggplot2::expansion(add = 0.1),
                                       guide = ggplot2::guide_axis(angle = if (sum(nchar(labels) + 2) > 50) 45 else NULL)) +
    ggplot2::scale_y_reverse(breaks = seq_len(m), labels = labels, minor_breaks = NULL, expand = ggplot2::expansion(add = 0.1)) +
    ggplot2::coord_equal()
  finish(p, sprintf("Main effects are on the diagonal and interactions below it; white cells are not selected.%s",
                    if (m < q) sprintf(" %d of %d main effects are shown;", m, q) else ""), NULL, NULL, limits = FALSE, width = 72L) +
    ggplot2::theme(panel.grid.major = ggplot2::element_blank())
}

# Regions filled by coefficient, with a dark line around each fused set. `map`
# is an sf object or a data frame of polygons (columns long, lat, group).
.plot_term_map <- function(d, map, by, unit, finish) {
  z <- d$table
  if (is.null(z$predictor)) z$predictor <- ""
  names(z)[names(z) == "column"] <- "level"
  spatial <- inherits(map, "sf")
  if (!is.data.frame(map)) stop("map must be an sf object or a data frame of polygons with columns long, lat and group", call. = FALSE)
  if (!spatial && !all(c("long", "lat", "group") %in% names(map)))
    stop("map must be an sf object or a data frame of polygons with columns long, lat and group", call. = FALSE)
  if (spatial && !requireNamespace("sf", quietly = TRUE)) stop("a map of class sf requires the sf package", call. = FALSE)
  if (is.null(by)) {
    text <- names(map)[vapply(map, function(v) (is.character(v) || is.factor(v) || is.numeric(v)) && is.null(dim(v)), NA)]
    share <- vapply(text, function(v) mean(unique(z$level) %in% as.character(map[[v]])), 0)
    if (!length(share) || max(share) == 0) stop("no column of map has the levels of the term; name it with `by`", call. = FALSE)
    by <- text[which.max(share)]
  } else if (!is.character(by) || length(by) != 1L || !by %in% names(map)) stop("by must name a column of map", call. = FALSE)
  region <- as.character(map[[by]])
  absent <- setdiff(unique(z$level), region)
  if (length(absent) == length(unique(z$level))) stop(sprintf("no level of the term is in map$%s", by), call. = FALSE)
  if (length(absent)) message(sprintf("%d level(s) not on the map: %s", length(absent), .formula_shown(absent)))
  slopes <- d$kind == "slopes"
  # Coefficients of levels are relative to an arbitrary reference; the map shows
  # them relative to their average over the observations.
  if (!slopes) {
    n <- if (is.null(z$observations)) rep(1, nrow(z)) else z$observations
    z$coefficient <- z$coefficient - sum(n * z$coefficient) / sum(n)
  }
  title <- if (slopes) paste0("Slope", if (unit != "coefficient") sprintf(" (%s)", unit)) else paste(paste0(toupper(substr(unit, 1L, 1L)), substring(unit, 2L)), "relative to average")
  line <- .sn_plot_colors[["ink"]]
  parts <- unique(z$predictor)
  p <- ggplot2::ggplot()
  for (v in parts) {
    one <- z[z$predictor == v, , drop = FALSE]
    k <- match(region, one$level)
    here <- map; here$.value <- one$coefficient[k]; here$.set <- one$set[k]; here$predictor <- v
    if (spatial) {
      sets <- split(seq_len(nrow(here)), here$.set)
      shape <- lapply(sets, function(i) sf::st_union(sf::st_geometry(here)[i]))
      edge <- sf::st_sf(predictor = v, geometry = do.call(c, unname(shape)))
      p <- p + ggplot2::geom_sf(data = here, ggplot2::aes(fill = .data$.value), colour = "white", linewidth = 0.15) +
        ggplot2::geom_sf(data = edge, fill = NA, colour = line, linewidth = 0.45)
    } else {
      p <- p + ggplot2::geom_polygon(data = here, ggplot2::aes(x = .data$long, y = .data$lat, group = .data$group, fill = .data$.value),
                                     colour = "white", linewidth = 0.15)
      edge <- .map_edges(here)
      if (nrow(edge)) {
        edge$predictor <- v
        p <- p + ggplot2::geom_segment(data = edge, ggplot2::aes(x = .data$x, y = .data$y, xend = .data$xend, yend = .data$yend),
                                       colour = line, linewidth = 0.45, lineend = "round")
      }
    }
  }
  if (length(parts) > 1L) p <- p + ggplot2::facet_wrap(ggplot2::vars(.data$predictor))
  if (!spatial) {
    lat <- range(map$lat, na.rm = TRUE)
    p <- p + if (all(abs(lat) <= 90) && all(abs(map$long) <= 360, na.rm = TRUE)) ggplot2::coord_fixed(1 / cos(mean(lat) * pi / 180)) else ggplot2::coord_fixed()
  }
  empty <- setdiff(region, z$level)
  sets <- vapply(split(z$set, factor(z$predictor, parts)), max, 0)
  sub <- sprintf("Dark lines enclose the regions that share a coefficient (%s).%s", paste(.count(sets, "set"), collapse = ", "),
                 if (length(empty)) " Regions in white are not in the model." else "")
  finish(p + .term_fill(z$coefficient, title), sub, NULL, NULL, limits = FALSE) +
    ggplot2::theme(axis.text = ggplot2::element_blank(), axis.ticks = ggplot2::element_blank(),
                   panel.grid.major = ggplot2::element_blank(), panel.border = ggplot2::element_blank())
}

# Boundaries of the sets in polygon data: the sides that belong to one set.
.map_edges <- function(map) {
  n <- nrow(map)
  i <- which(map$group[-n] == map$group[-1L])
  if (!length(i)) return(data.frame())
  a <- paste(signif(map$long[i], 9), signif(map$lat[i], 9)); b <- paste(signif(map$long[i + 1L], 9), signif(map$lat[i + 1L], 9))
  side <- ifelse(a < b, paste(a, b), paste(b, a))
  set <- map$.set[i]
  own <- !is.na(set) & a != b
  i <- i[own]; side <- side[own]; set <- set[own]
  # A side met twice by one set is inside it.
  pair <- paste(side, set)
  outer <- !(pair %in% pair[duplicated(pair)])
  i <- i[outer & !duplicated(side)]
  data.frame(x = map$long[i], y = map$lat[i], xend = map$long[i + 1L], yend = map$lat[i + 1L])
}
