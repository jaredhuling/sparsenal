#' Explore coefficient structure in a local interactive HTML document
#'
#' Write an offline graph/contrast explorer with linked tables, coefficient and
#' component coloring, boundary filtering, search, and a path slider. No server
#' or internet connection is required. The document contains the supplied
#' summaries, including coefficient values and labels; share it accordingly.
#'
#' @param x a [structure_summary()] result, or a list of results for different
#'   lambda values sharing the same vertices, operator, and tolerances.
#' @param file output HTML path. Defaults to a temporary file.
#' @param coordinates optional finite numeric p-by-2 matrix of display
#'   coordinates, in vertex order. Otherwise a circular layout is used. Display
#'   positions do not affect the summaries or imply spatial distances.
#' @param title document title.
#' @param open whether to open the document in a browser; defaults to `FALSE`.
#' @param overwrite whether to replace an existing file; defaults to `FALSE`.
#' @return The normalized HTML file path, invisibly. `jsonlite` is required only
#'   for this optional visualization function.
#' @details
#' Use `lapply(fit$lambda, function(z) structure_summary(fit, s = z))` to explore
#' a fitted path. Summaries are computed in R; moving the slider selects a saved
#' summary without fitting or recomputing the grouping in JavaScript. The slider
#' follows the supplied list order. Component IDs are local to each summary.
#'
#' The graph view distinguishes boundary edges by dashed lines as well as color.
#' Selecting a vertex or region links to its coefficient/range information.
#' General operators instead show normalized linear contrasts with their
#' contributing coefficients. Tables provide a keyboard-accessible alternative
#' to the graph; CSV export includes the selected lambda and tolerances.
#' The graph can be zoomed and panned. Layout is fixed across the path.
#'
#' This first viewer supports at most 1,500 vertices, 5,000 contrasts, 100 path
#' points, and one million total vertex/contrast/operator-entry records across
#' frames. Larger inputs fail explicitly; they are never silently sampled.
#' Tables show the first 200 matching rows with the total count displayed; CSV
#' export includes all rows. [structure_summary()] has no such display limits.
#' @examples
#' if (requireNamespace("jsonlite", quietly = TRUE)) {
#'   z <- structure_summary(c(1, 1, 3, 3), D = fusion_matrix_1d(4))
#'   html <- structure_view(z)
#'   # utils::browseURL(html)
#' }
#' @export
structure_view <- function(x, file = tempfile(fileext = ".html"),
                           coordinates = NULL, title = "Coefficient structure",
                           open = FALSE, overwrite = FALSE) {
  if (!requireNamespace("jsonlite", quietly = TRUE))
    stop("Install jsonlite to use structure_view()", call. = FALSE)
  frames <- if (inherits(x, "sparsenal_structure")) list(x) else x
  if (!is.list(frames) || !length(frames) ||
      !all(vapply(frames, inherits, logical(1), "sparsenal_structure")))
    stop("x must be a structural summary or a nonempty list of summaries", call. = FALSE)
  first <- frames[[1L]]
  p <- nrow(first$vertices)
  m <- nrow(first$contrasts)
  if (p > 1500L || m > 5000L || length(frames) > 100L ||
      length(frames) * (p + m + nrow(first$terms)) > 1e6)
    stop("Viewer size limit exceeded; summarize fewer vertices/contrasts or select fewer path points (no data were sampled)", call. = FALSE)
  for (z in frames) {
    if (!identical(z$kind, first$kind) ||
        !identical(z$vertices[, c("vertex", "label")], first$vertices[, c("vertex", "label")]) ||
        !identical(z$terms, first$terms) || !identical(z$tolerance, first$tolerance) ||
        !identical(z$contrasts[, c("row", "label")], first$contrasts[, c("row", "label")]) ||
        (first$kind == "graph" && !identical(z$edges[, c("row", "from", "to", "weight")],
                                            first$edges[, c("row", "from", "to", "weight")])))
      stop("Path summaries must share vertices, labels, operator, edges, and tolerances", call. = FALSE)
  }
  if (!is.null(coordinates) && (!is.matrix(coordinates) || !is.numeric(coordinates) ||
      is.complex(coordinates) || !identical(dim(coordinates), c(p, 2L)) ||
      any(!is.finite(coordinates))))
    stop("coordinates must be a finite numeric matrix with one row per vertex and two columns", call. = FALSE)
  if (!is.character(title) || length(title) != 1L || is.na(title))
    stop("title must be one non-missing string", call. = FALSE)
  if (!is.character(file) || length(file) != 1L || is.na(file) || !nzchar(file))
    stop("file must be one nonempty path", call. = FALSE)
  if (!is.logical(open) || length(open) != 1L || is.na(open) ||
      !is.logical(overwrite) || length(overwrite) != 1L || is.na(overwrite))
    stop("open and overwrite must be single logical values", call. = FALSE)
  if (file.exists(file) && !overwrite) stop("file already exists; choose another path or set overwrite = TRUE", call. = FALSE)
  payload <- jsonlite::toJSON(list(title = title, coordinates = coordinates,
    frames = lapply(frames, unclass)), auto_unbox = TRUE, dataframe = "rows",
    matrix = "rowmajor", digits = NA, na = "null", null = "null")
  # Escape HTML delimiters in JSON, including hostile labels containing a
  # closing script tag. User strings are rendered with textContent in the UI.
  payload <- gsub("<", "\\u003c", payload, fixed = TRUE)
  payload <- gsub(">", "\\u003e", payload, fixed = TRUE)
  payload <- gsub("&", "\\u0026", payload, fixed = TRUE)
  template <- paste(readLines(.structure_view_template(), warn = FALSE, encoding = "UTF-8"), collapse = "\n")
  parts <- strsplit(template, "__SPARSENAL_DATA__", fixed = TRUE)[[1L]]
  if (length(parts) != 2L) stop("Invalid structure viewer template", call. = FALSE)
  writeLines(enc2utf8(paste0(parts[1L], payload, parts[2L])), file, useBytes = TRUE)
  path <- normalizePath(file, mustWork = TRUE)
  if (open) utils::browseURL(path)
  invisible(path)
}

.structure_view_template <- function() {
  system.file("structure", "explorer.html", package = "sparsenal", mustWork = TRUE)
}
