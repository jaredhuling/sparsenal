# Shared style for the package's plot methods. Package code cannot source
# vignettes/_style.R, so the approved values are repeated here for the methods
# fit by this package. tests/testthat/test-plot-style.R compares the two
# definitions whenever the vignette file is available.

# One color per family of methods; comparators are grays.
.sn_family_colors <- c(
  lasso = "#0B5394", mcp = "#B3261E", twin = "#18987F", ssl = "#CB8315",
  fusion = "#C657CD",
  comparator_dark = "#595959", comparator_mid = "#767676",
  comparator_light = "#949494"
)

# Label, family, line and point of each method these plots can show.
.sn_methods <- utils::read.table(sep = "|", header = TRUE, strip.white = TRUE,
  stringsAsFactors = FALSE, colClasses = c(rep("character", 4), "integer"), text = "
key                    | label                  | family           | linetype | shape
lasso                  | Lasso                  | lasso            | solid    | 1
group_lasso            | Group lasso            | lasso            | 13       | 16
linear_lasso           | Linear lasso           | lasso            | 42       | 10
sparse_group_lasso     | Sparse-group lasso     | lasso            | 1343     | 13
huber_lasso            | Huber lasso            | lasso            | 73       | 7
mcp                    | MCP                    | mcp              | 13       | 2
group_mcp              | Group MCP              | mcp              | 42       | 17
generalized_mcp        | Generalized MCP        | mcp              | 1343     | 6
group_fused_mcp        | Group fused MCP        | mcp              | solid    | 11
twin                   | TWIN                   | twin             | 42       | 0
group_twin             | Group TWIN             | twin             | solid    | 15
generalized_twin       | Generalized TWIN       | twin             | 13       | 12
group_fused_twin       | Group fused TWIN       | twin             | 1343     | 14
ssl                    | Spike-and-slab lasso   | ssl              | 73       | 18
fused_lasso            | Fused lasso            | fusion           | solid    | 18
generalized_lasso      | Generalized lasso      | fusion           | 42       | 5
sparse_fused_lasso     | Sparse fused lasso     | fusion           | 1343     | 9
group_fused            | Group fused            | fusion           | 73       | 3
least_squares          | Least squares          | comparator_dark  | 73       | 1
pooled_least_squares   | Pooled least squares   | comparator_dark  | 1343     | 2
separate_least_squares | Separate least squares | comparator_light | 13       | 0
")
.sn_methods$color <- unname(.sn_family_colors[.sn_methods$family])
rownames(.sn_methods) <- .sn_methods$key

# Registry key of each value of a fit's `penalty`. `sgl` depends on `alpha`, and
# additive and sharing models have their own rules; see .sn_method_key().
.sn_penalty_keys <- c(
  lasso = "lasso", group = "group_lasso",
  mcp = "mcp", groupmcp = "group_mcp", genmcp = "generalized_mcp",
  groupfusedmcp = "group_fused_mcp",
  twin.a = "twin", twin.b = "twin", grouptwin.a = "group_twin",
  grouptwin.b = "group_twin", gentwin.a = "generalized_twin",
  gentwin.b = "generalized_twin", groupfusedtwin.a = "group_fused_twin",
  groupfusedtwin.b = "group_fused_twin",
  ssl = "ssl", genlasso = "generalized_lasso", groupfused = "group_fused"
)

# Neutrals for data, rugs, reference lines and text. Taken from the comparator
# grays and from the theme below. A color that is not one of these identifies a
# method, except the coefficient palette that follows.
.sn_plot_colors <- c(
  neutral_dark = .sn_family_colors[["comparator_dark"]],
  neutral = .sn_family_colors[["comparator_mid"]],
  neutral_light = .sn_family_colors[["comparator_light"]],
  ink = "grey15", ink_muted = "grey30", tick = "grey70", rule = "grey75", grid = "grey93"
)

# Colors that separate the coefficients of one fit in a path plot. No method uses
# them, so a line in one of these colors is never read as a method. All pairs pass
# the dataviz validator on the light surface (run with --pairs all): worst
# colorblind distance 10.0 (target 8), worst normal-vision distance 16.2 (floor
# 15), and contrast at least 3:1. Paths with more than five coefficients repeat
# the colors. The linetypes also differ, so that no line is identified by color
# alone, and the first 25 coefficients have 25 combinations of the two.
.sn_coefficient_colors <- c("#2E94D8", "#7C9A10", "#6A55D6", "#EE6090", "#9C5A2A")
.sn_coefficient_linetypes <- c("solid", "42", "13", "1343", "73")

# Color and linetype index of the coefficients 1, ..., n of a path plot.
.sn_coefficient_styles <- function(n) {
  k <- length(.sn_coefficient_colors); i <- seq_len(n) - 1L
  list(shade = factor(i %% k + 1L, levels = seq_len(k)), line = factor((i + i %/% k) %% k + 1L, levels = seq_len(k)))
}
.sn_coefficient_scales <- function() {
  k <- as.character(seq_along(.sn_coefficient_colors))
  list(ggplot2::scale_colour_manual(guide = "none", drop = FALSE, values = stats::setNames(.sn_coefficient_colors, k)),
       ggplot2::scale_linetype_manual(guide = "none", drop = FALSE, values = stats::setNames(.sn_coefficient_linetypes, k)))
}

# A solid tint of a "#RRGGBB" color: amount 0 is white and amount 1 is the color.
.sn_tint <- function(color, amount) {
  channels <- strtoi(substring(color, c(2L, 4L, 6L), c(3L, 5L, 7L)), 16L)
  tinted <- round(255 - (255 - channels) * amount)
  sprintf("#%02X%02X%02X", tinted[1L], tinted[2L], tinted[3L])
}

# requireNamespace(versionCheck =) does not apply to a namespace that is already
# loaded, so the version is checked directly.
.plot_ggplot2_version <- function() utils::packageVersion("ggplot2")

.plot_has_ggplot2 <- function() {
  requireNamespace("ggplot2", quietly = TRUE) && .plot_ggplot2_version() >= "3.5.0"
}

.plot_require_ggplot2 <- function(what) {
  if (!.plot_has_ggplot2())
    stop("plotting ", what, " requires the optional ggplot2 package, version 3.5.0 or later; ",
         "install it with install.packages('ggplot2')", call. = FALSE)
}

# The registry key of a fit, a cross-validation result's fit, or a declared model:
# the single place that decides which method an object is. NA means no registered
# method, as for the error condition of a failed fit or a penalty not in the table.
.sn_method_key <- function(object) {
  if (inherits(object, "sparsenal_additive_fit")) {
    # With no spline columns each predictor's group has one column, so the group
    # penalty reduces to the scalar one. A term that turns out linear within a
    # spline basis still belongs to the group method.
    penalty <- object$selection$penalty
    if (is.null(penalty)) return(NA_character_)
    linear <- identical(as.numeric(object$selection$selected_basis_size), 0)
    keys <- if (linear) c(lasso = "linear_lasso", mcp = "mcp", twin.b = "twin") else
      c(lasso = "group_lasso", mcp = "group_mcp", twin.b = "group_twin")
    return(unname(keys[penalty]))
  }
  if (inherits(object, "sparsenal_sharing_model")) {
    if (object$mode == "pooled") return("pooled_least_squares")
    if (object$mode == "separate") return("separate_least_squares")
    sparse <- isTRUE(object$sparsity > 0)
    fused <- any(vapply(object$fusion, function(z) any(z$weights > 0), logical(1)))
    return(if (sparse && fused) "sparse_fused_lasso" else if (fused) "fused_lasso" else "lasso")
  }
  if (inherits(object, c("sparsenal_robust_fit", "sparsenal_robust_cv"))) {
    if (is.null(object$penalty)) return(NA_character_)
    if (identical(object$penalty, "lasso")) return("huber_lasso")
    return(unname(.sn_penalty_keys[object$penalty]))
  }
  if (!is.list(object)) return(NA_character_)
  if (inherits(object, "error")) return(NA_character_)
  penalty <- if (is.null(object$penalty)) "lasso" else object$penalty
  # Models with terms apply one penalty, the lasso or MCP, to all of their terms.
  if (!is.null(object$terms)) return(if (identical(penalty, "groupfusedmcp")) "mcp" else "lasso")
  if (identical(penalty, "sgl")) {
    # penalty = "group" is stored as "sgl" with alpha = 0, and alpha = 1 is the lasso.
    alpha <- if (is.null(object$alpha)) 0 else object$alpha
    return(if (alpha == 0) "group_lasso" else if (alpha == 1) "lasso" else "sparse_group_lasso")
  }
  unname(.sn_penalty_keys[penalty])
}

# The display label of an object's method. A Huber fit's label names the loss and
# then the penalty, following "Huber lasso" in the registry.
.sn_method_label <- function(object) {
  key <- .sn_method_key(object)
  if (is.na(key)) return(NA_character_)
  label <- .sn_methods[key, "label"]
  if (is.list(object) && !is.null(object$terms)) return(sprintf("Structured terms (%s)", if (key == "mcp") "MCP" else "lasso"))
  if (key != "huber_lasso" && inherits(object, c("sparsenal_robust_fit", "sparsenal_robust_cv"))) {
    if (grepl("^[A-Z][a-z]", label)) substr(label, 1L, 1L) <- tolower(substr(label, 1L, 1L))
    label <- paste("Huber", label)
  }
  label
}

# The method color of an object. Anything without a method is gray: a reference, a
# failed fit, or a penalty not in the table.
.sn_method_color <- function(object) {
  key <- .sn_method_key(object)
  if (is.na(key)) .sn_plot_colors[["neutral"]] else .sn_methods[key, "color"]
}

# A title naming the object's method, when it has a registered one.
.sn_method_title <- function(title, object) {
  label <- .sn_method_label(object)
  if (is.na(label)) title else paste0(title, ": ", label)
}

.sn_fit_description <- function(fit) {
  label <- .sn_method_label(fit)
  if (is.na(label)) label <- fit$penalty
  if (is.null(fit$family)) label else paste0(label, ", ", fit$family, " family")
}

# Further lines for models beyond the rows of a family.
.sn_extra_linetypes <- c("3313", "6212", "2282", "1262", "4343", "8222",
                         "2161", "5151", "1181", "3151", "22", "44")

# One style per model named by the user. A model takes its method's row, a second
# model of the method takes another row of the family, and models beyond the
# family's rows keep its color with a further line and point, so that each model
# stays distinct. A style repeats, with a warning, only after every line or point
# is in use.
.sn_model_styles <- function(keys) {
  styles <- vector("list", length(keys))
  used <- character()
  repeated <- FALSE
  for (i in seq_along(keys)) {
    family <- .sn_methods[keys[i], "family"]
    pool <- c(keys[i], setdiff(.sn_methods$key[.sn_methods$family == family], keys[i]))
    unused <- setdiff(pool, used)
    if (length(unused)) {
      used <- c(used, unused[1L])
      styles[[i]] <- .sn_methods[unused[1L], , drop = FALSE]
    } else {
      same <- do.call(rbind, styles[seq_len(i - 1L)])
      same <- same[same$family == family, , drop = FALSE]
      linetypes <- setdiff(.sn_extra_linetypes, same$linetype)
      shapes <- setdiff(0:18, same$shape)
      row <- .sn_methods[keys[i], , drop = FALSE]
      if (length(linetypes) && length(shapes)) {
        row$linetype <- linetypes[1L]
        row$shape <- shapes[1L]
      } else repeated <- TRUE
      styles[[i]] <- row
    }
  }
  if (repeated)
    warning("More models share a method than this plot has lines and points, ",
            "so some models look alike; plot fewer models.", call. = FALSE)
  out <- do.call(rbind, styles)
  rownames(out) <- NULL
  out
}

# Wrap a caption to fit a figure seven inches wide, keeping its line breaks. A
# subtitle has larger type and takes width = 85.
.sn_wrap_text <- function(text, width = 100L) {
  lines <- unlist(strsplit(paste(text, collapse = "\n"), "\n", fixed = TRUE))
  lines <- lines[nzchar(lines)]
  paste(unlist(lapply(lines, strwrap, width = width)), collapse = "\n")
}

# The same theme as theme_sn() in vignettes/_style.R.
.sn_plot_theme <- function(base_size = 11) {
  ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(
      text = ggplot2::element_text(colour = .sn_plot_colors[["ink"]]),
      axis.text = ggplot2::element_text(colour = .sn_plot_colors[["ink_muted"]]),
      axis.ticks = ggplot2::element_line(colour = .sn_plot_colors[["tick"]], linewidth = 0.3),
      panel.border = ggplot2::element_rect(colour = .sn_plot_colors[["rule"]], linewidth = 0.4),
      panel.grid.major = ggplot2::element_line(colour = .sn_plot_colors[["grid"]], linewidth = 0.3),
      panel.grid.minor = ggplot2::element_blank(),
      panel.spacing = ggplot2::unit(0.9, "lines"),
      strip.background = ggplot2::element_blank(),
      strip.placement = "outside",
      strip.text = ggplot2::element_text(colour = .sn_plot_colors[["ink"]], size = ggplot2::rel(1)),
      legend.position = "top",
      legend.justification = "left",
      legend.key.width = ggplot2::unit(2.4, "lines"),
      legend.key.spacing.x = ggplot2::unit(16, "pt"),
      legend.text = ggplot2::element_text(margin = ggplot2::margin(l = 1)),
      legend.margin = ggplot2::margin(0, 0, 0, 0),
      legend.box.margin = ggplot2::margin(0, 0, -4, 0),
      legend.spacing.y = ggplot2::unit(0.1, "lines"),
      plot.margin = ggplot2::margin(5.5, 12, 5.5, 5.5),
      plot.title = ggplot2::element_text(face = "plain"),
      plot.caption = ggplot2::element_text(colour = .sn_plot_colors[["ink_muted"]], hjust = 0)
    )
}

# Labels and limits accepted through `...`, merged over the method's defaults.
# Base graphical parameters have no ggplot2 equivalent here, so they are rejected
# rather than ignored.
.sn_plot_options <- function(dots, defaults = list()) {
  allowed <- c("main", "sub", "xlab", "ylab", "xlim", "ylim")
  nms <- names(dots)
  if (is.null(nms)) nms <- rep("", length(dots))
  bad <- !nms %in% allowed
  if (any(bad))
    stop("Unused arguments: ",
         paste(ifelse(nzchar(nms[bad]), nms[bad], "(unnamed)"), collapse = ", "),
         ". This plot is a ggplot object: it accepts ", paste(allowed, collapse = ", "),
         "; change anything else by adding ggplot2 layers, scales, or a theme.",
         call. = FALSE)
  for (limit in c("xlim", "ylim")) {
    value <- dots[[limit]]
    if (!is.null(value) && (!is.numeric(value) || length(value) != 2L ||
        any(!is.finite(value)) || value[1L] >= value[2L]))
      stop(limit, " must be a finite, strictly increasing numeric vector of length two",
           call. = FALSE)
  }
  utils::modifyList(defaults, dots, keep.null = TRUE)
}

# Limits zoom without removing data, as they do in base graphics.
.sn_plot_limits <- function(options) {
  ggplot2::coord_cartesian(xlim = options$xlim, ylim = options$ylim)
}

.sn_plot_labs <- function(options) {
  ggplot2::labs(title = options$main, caption = options$sub,
                x = options$xlab, y = options$ylab)
}

# A top axis counting active terms at the given positions, in increasing order
# of position. Positions that are not finite have no place on the axis.
.sn_top_axis <- function(at, labels, name) {
  keep <- is.finite(at)
  at <- at[keep]; labels <- labels[keep]
  ord <- order(at)
  ggplot2::sec_axis(~ ., name = name, breaks = at[ord], labels = as.character(labels[ord]))
}

# Counts bunch where the path slows down; drop those that would overlap, as base
# graphics did.
.sn_top_axis_guide <- function() {
  ggplot2::guides(x.sec = ggplot2::guide_axis(check.overlap = TRUE))
}
