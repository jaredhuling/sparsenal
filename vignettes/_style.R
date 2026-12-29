# Shared style for every sparsenal document (package vignettes and website
# articles). Source this file in the setup chunk. It defines only values and
# functions and has no side effects at load.

# Optional-package check used to guard chunks that need a Suggests package.
# It checks for an installed copy without loading the namespace.
has_pkg <- function(pkg) {
  nzchar(system.file(package = pkg))
}

# Page layout of the package vignettes, which are standalone HTML files. The
# website has its own layout, so nothing is written there (pkgdown sets
# IN_PKGDOWN). `extra` holds further rules for one document.
sn_page_style <- function(extra = "") {
  if (identical(Sys.getenv("IN_PKGDOWN"), "true")) return("")
  paste(c("<style>",
    "body { box-sizing: border-box; width: 100%; max-width: 900px; padding: 0 1.25em; font-size: 16px; line-height: 1.55; }",
    "#TOC { width: auto; max-width: 100%; margin-left: 0; }",
    "table, pre { display: block; max-width: 100%; overflow-x: auto; }",
    "img { max-width: 100%; height: auto; margin: 0; }",
    "p code, td code, li code { white-space: normal; overflow-wrap: anywhere; }",
    "a:focus-visible, summary:focus-visible { outline: 2px solid #006c77; outline-offset: 2px; }",
    extra, "</style>"), collapse = "\n")
}

# One color per family of methods. sparsenal families carry the saturated
# colors and comparators are grays, visible but recessive. The five colors pass
# the all-pairs colorblind check (OKLab distance at least 10.8 under simulated
# protanopia and deuteranopia, and at least 20 under normal vision), and every
# color has a contrast of at least 3:1 on white.
sn_family_colors <- c(
  lasso = "#0B5394", mcp = "#B3261E", twin = "#18987F", ssl = "#CB8315",
  fusion = "#C657CD",
  comparator_dark = "#595959", comparator_mid = "#767676",
  comparator_light = "#949494"
)

# The registry of methods: one row per method, so that a method has the same
# label, color, line and point in every figure. Variants of a family share a
# color and differ by linetype and shape. Linetypes are also assigned so that
# methods of one structure (the group penalties, say) differ from each other.
sn_methods <- utils::read.table(sep = "|", header = TRUE, strip.white = TRUE,
  stringsAsFactors = FALSE, colClasses = c(rep("character", 4), "integer"), text = "
key                    | label                  | family           | linetype | shape
lasso                  | Lasso                  | lasso            | solid    | 1
group_lasso            | Group lasso            | lasso            | 13       | 16
linear_lasso           | Linear lasso           | lasso            | 42       | 10
sparse_group_lasso     | Sparse-group lasso     | lasso            | 1343     | 13
overlap_latent         | Latent overlapping group lasso | lasso      | 22       | 17
overlap_latent_swapped | Latent penalty with the direct groups | lasso | 11 | 2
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
trend_filtering        | Trend filtering        | fusion           | 13       | 8
sparse_fused_lasso     | Sparse fused lasso     | fusion           | 1343     | 9
group_fused            | Group fused            | fusion           | 73       | 3
overlap_direct         | Direct overlapping group lasso | fusion     | 22       | 15
overlap_direct_swapped | Direct penalty with the latent groups | fusion | 11 | 0
glmnet                 | glmnet                 | comparator_dark  | solid    | 4
grpreg                 | grpreg                 | comparator_dark  | 42       | 3
ncvreg                 | ncvreg                 | comparator_dark  | 13       | 8
SSLASSO                | SSLASSO                | comparator_mid   | 1343     | 5
genlasso               | genlasso               | comparator_mid   | 73       | 6
CVXR                   | CVXR                   | comparator_light | solid    | 0
least_squares_log      | Least squares, log ozone | comparator_light | 22     | 6
rlm                    | MASS::rlm              | comparator_mid   | 22       | 4
hqreg                  | hqreg                  | comparator_dark  | 44       | 5
mgcv                   | mgcv                   | comparator_mid   | 73       | 1
mgcv_select            | mgcv, select = TRUE    | comparator_mid   | 1343     | 2
lme4                   | Mixed model (lme4)     | comparator_light | 42       | 5
least_squares          | Least squares          | comparator_dark  | 73       | 1
pooled_least_squares   | Pooled least squares   | comparator_dark  | 1343     | 2
separate_least_squares | Separate least squares | comparator_light | 13       | 0
DNAcopy                | DNAcopy                | comparator_mid   | 13       | 3
changepoint            | Changepoint model      | comparator_light | 73       | 4
hierNet                | hierNet                | comparator_dark  | 22       | 4
adelie                 | adelie                 | comparator_mid   | 42       | 17
biglasso               | biglasso               | comparator_mid   | 13       | 15
sparsegl               | sparsegl               | comparator_light | 1343     | 18
gglasso                | gglasso                | comparator_light | 73       | 12
")
sn_methods$color <- unname(sn_family_colors[sn_methods$family])
rownames(sn_methods) <- sn_methods$key

# One style per package, for the figures that compare several packages at once.
# No figure identifies a package by color alone: each has its own combination of
# point shape and line type (shapes 21 to 25, so that a white fill can mark a run
# that missed its target), and its name is written next to its line. The colors
# also differ in lightness. For the packages drawn in one panel, with sparsenal,
# the smallest OKLab distance (x 100) is 15 for simulated deuteranopia and
# protanopia (Machado et al. 2009, full severity).
sn_packages <- utils::read.table(sep = "|", header = TRUE, strip.white = TRUE, comment.char = "",
  stringsAsFactors = FALSE, colClasses = c(rep("character", 3), "integer", "numeric"), text = "
key       | color   | linetype | shape | linewidth
sparsenal | #0B5394 | solid    | 21    | 1.0
glmnet    | #1F1F1F | 22       | 22    | 0.55
adelie    | #D48300 | solid    | 24    | 0.55
biglasso  | #8C2D04 | 62       | 25    | 0.55
ncvreg    | #9883DC | 4212     | 23    | 0.55
grpreg    | #5C1A3A | 22       | 23    | 0.55
sparsegl  | #A33C00 | 62       | 22    | 0.55
gglasso   | #4F9BD9 | 4212     | 25    | 0.55
genlasso  | #6B6B6B | 62       | 24    | 0.55
fusednet  | #D48300 | 22       | 22    | 0.55
hqreg     | #8C2D04 | 22       | 25    | 0.55
SSLASSO   | #6B6B6B | 4212     | 22    | 0.55
vennLasso | #8C2D04 | 22       | 22    | 0.55
flsa      | #D48300 | 4212     | 23    | 0.55
")
rownames(sn_packages) <- sn_packages$key
sn_package_colors <- stats::setNames(sn_packages$color, sn_packages$key)[sn_packages$key != "sparsenal"]
# Color, line type, line width, shape and fill scales of the packages in `keys`.
# The fill aesthetic holds the package name, or "open" for a white point.
sn_package_scales <- function(keys) {
  if (length(setdiff(keys, sn_packages$key))) stop("Not in sn_packages: ", paste(setdiff(keys, sn_packages$key), collapse = ", "), call. = FALSE)
  v <- function(f) stats::setNames(sn_packages[keys, f], keys)
  list(ggplot2::scale_colour_manual(values = v("color"), guide = "none"),
       ggplot2::scale_linetype_manual(values = v("linetype"), guide = "none"),
       ggplot2::scale_linewidth_manual(values = v("linewidth"), guide = "none"),
       ggplot2::scale_shape_manual(values = v("shape"), guide = "none"),
       ggplot2::scale_fill_manual(values = c(v("color"), open = "white"), guide = "none"))
}

# The earlier name-to-color vector, for documents not yet converted to the
# registry. Its colors come from the same families.
sn_palette <- c(
  "sparsenal"            = sn_family_colors[["lasso"]],
  "sparsenal-MCP"        = sn_family_colors[["mcp"]],
  "sparsenal-SSL"        = sn_family_colors[["ssl"]],
  "sparsenal-TWIN"       = sn_family_colors[["twin"]],
  "sparsenal-genlasso"   = sn_family_colors[["fusion"]],
  "sparsenal-groupfused" = sn_family_colors[["fusion"]],
  "glmnet"               = sn_methods["glmnet", "color"],
  "grpreg"               = sn_methods["grpreg", "color"],
  "ncvreg"               = sn_methods["ncvreg", "color"],
  "SSLASSO"              = sn_methods["SSLASSO", "color"],
  "genlasso"             = sn_methods["genlasso", "color"],
  "CVXR"                 = sn_methods["CVXR", "color"]
)

# Registry rows for the given keys, stopping on a key that is not registered.
sn_method_rows <- function(keys) {
  unknown <- setdiff(keys, sn_methods$key)
  if (length(unknown)) {
    stop("Not in sn_methods: ", paste(unknown, collapse = ", "), call. = FALSE)
  }
  sn_methods[keys, ]
}

# Display labels and colors, named by key.
sn_label <- function(keys) stats::setNames(sn_method_rows(keys)$label, keys)
sn_color <- function(keys) stats::setNames(sn_method_rows(keys)$color, keys)

# A solid tint of a method's color: amount 0 is white and amount 1 is the color.
sn_tint <- function(key, amount) {
  rgb_method <- grDevices::col2rgb(sn_color(key))
  grDevices::rgb(t(255 - (255 - rgb_method) * amount), maxColorValue = 255)
}

# Scales for a plot whose aesthetics hold registry keys. `keys` gives the legend
# order. Scales built from the same keys merge into one legend with full names.
sn_scale_color <- function(keys, ...) {
  ggplot2::scale_color_manual(name = NULL, values = sn_color(keys), breaks = keys,
                              labels = sn_label(keys), ...)
}
sn_scale_linetype <- function(keys, ...) {
  ggplot2::scale_linetype_manual(name = NULL, breaks = keys, labels = sn_label(keys),
    values = stats::setNames(sn_method_rows(keys)$linetype, keys), ...)
}
sn_scale_shape <- function(keys, ...) {
  ggplot2::scale_shape_manual(name = NULL, breaks = keys, labels = sn_label(keys),
    values = stats::setNames(sn_method_rows(keys)$shape, keys), ...)
}
# Comparator lines are drawn thinner than sparsenal lines.
sn_scale_linewidth <- function(keys, ...) {
  comparator <- startsWith(sn_method_rows(keys)$family, "comparator")
  ggplot2::scale_discrete_manual("linewidth", name = NULL, breaks = keys,
    labels = sn_label(keys), values = stats::setNames(ifelse(comparator, 0.55, 0.85), keys), ...)
}

# theme_sn() is always defined. Without ggplot2 it returns NULL, so
# `p + theme_sn()` is harmless in a chunk that is itself guarded. Grid and axes
# are hairlines; the legend sits above the panels, where it is read first, with
# keys wide enough to show a linetype.
theme_sn <- function(base_size = 11) {
  if (!has_pkg("ggplot2")) return(NULL)
  ggplot2::theme_bw(base_size = base_size) +
    ggplot2::theme(
      text = ggplot2::element_text(colour = "grey15"),
      axis.text = ggplot2::element_text(colour = "grey30"),
      axis.ticks = ggplot2::element_line(colour = "grey70", linewidth = 0.3),
      panel.border = ggplot2::element_rect(colour = "grey75", linewidth = 0.4),
      panel.grid.major = ggplot2::element_line(colour = "grey93", linewidth = 0.3),
      panel.grid.minor = ggplot2::element_blank(),
      panel.spacing = ggplot2::unit(0.9, "lines"),
      strip.background = ggplot2::element_blank(),
      strip.placement = "outside",
      strip.text = ggplot2::element_text(colour = "grey15", size = ggplot2::rel(1)),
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
      plot.caption = ggplot2::element_text(colour = "grey30", hjust = 0)
    )
}
