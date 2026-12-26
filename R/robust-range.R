# Helpers for proposing bounded follow-up alpha grids after robust CV.
# These helpers inspect only the supplied inner-CV summary; they do not fit
# models or modify the original alpha values.

.robust_cv_alpha_grid <- function(alpha = NULL) {
  explicitly_supplied <- !is.null(alpha)
  if (is.null(alpha)) alpha <- c(0.001, 0.003, 0.01, 0.03, 0.1)
  if (!is.numeric(alpha) || is.complex(alpha) || !is.null(dim(alpha)) ||
      !length(alpha) || anyNA(alpha) || any(!is.finite(alpha)) ||
      any(alpha <= 0) || anyDuplicated(alpha))
    stop("alpha must contain distinct positive finite values", call. = FALSE)
  list(alpha = as.numeric(alpha),
    source = if (explicitly_supplied) "explicit" else "default",
    auto_extend = !explicitly_supplied)
}

.robust_cv_alpha_extension <- function(alpha, scores, eligible, status,
                                       extension_count = 0L,
                                       max_extensions = 2L,
                                       source = "explicit",
                                       extend_explicit = FALSE) {
  if (!is.numeric(alpha) || is.complex(alpha) || !is.null(dim(alpha)) ||
      length(alpha) < 1L || anyNA(alpha) || any(!is.finite(alpha)) ||
      any(alpha <= 0) || anyDuplicated(alpha))
    stop("alpha must contain distinct positive finite values", call. = FALSE)
  n <- length(alpha)
  if (!is.numeric(scores) || is.complex(scores) || !is.null(dim(scores)) ||
      length(scores) != n)
    stop("scores must have one numeric value per alpha", call. = FALSE)
  if (!is.logical(eligible) || !is.null(dim(eligible)) || length(eligible) != n ||
      anyNA(eligible))
    stop("eligible must have one nonmissing logical value per alpha", call. = FALSE)
  if (!is.character(status) || !is.null(dim(status)) || length(status) != n ||
      anyNA(status) || any(!nzchar(status)))
    stop("status must have one nonempty value per alpha", call. = FALSE)
  extension_count <- .robust_cv_count(extension_count, "extension_count")
  max_extensions <- .robust_cv_count(max_extensions, "max_extensions")
  if (!is.character(source) || length(source) != 1L ||
      !source %in% c("default", "explicit"))
    stop("source must be 'default' or 'explicit'", call. = FALSE)
  if (!is.logical(extend_explicit) || length(extend_explicit) != 1L ||
      is.na(extend_explicit))
    stop("extend_explicit must be TRUE or FALSE", call. = FALSE)

  alpha <- as.numeric(alpha)
  scores <- as.numeric(scores)
  ord <- order(alpha)
  sorted_alpha <- alpha[ord]
  usable <- eligible & is.finite(scores) & status == "validated_numerically"
  usable_sorted <- usable[ord]
  status_sorted <- status[ord]
  result <- list(alpha = alpha, proposed_candidates = numeric(),
    next_alpha = alpha, selected_alpha = NA_real_, boundary = NA_character_,
    stop_reason = NA_character_, extension_count = extension_count,
    next_extension_count = extension_count,
    max_extensions = max_extensions,
    tie = list(tied = FALSE, tied_alpha = numeric(),
      resolution = "first supplied alpha among exact score ties"),
    numerical_eligibility = list(eligible = eligible, usable = usable,
      status = status, endpoint_alpha = sorted_alpha[c(1L, n)],
      endpoint_usable = usable_sorted[c(1L, n)],
      endpoint_status = status_sorted[c(1L, n)]),
    source = source)

  if (!any(usable)) {
    result$stop_reason <- "no_eligible_alpha"
    return(result)
  }
  winners <- which(usable & scores == min(scores[usable]))
  result$selected_alpha <- alpha[winners[1L]]
  result$tie <- list(tied = length(winners) > 1L, tied_alpha = alpha[winners],
    resolution = "first supplied alpha among exact score ties")
  # A failed endpoint leaves the searched objective range open. An eligible
  # interior point cannot turn that endpoint into a numerical bracket.
  if (!all(usable_sorted[c(1L, n)])) {
    result$boundary <- if (!usable_sorted[1L] && !usable_sorted[n]) "both" else
      if (!usable_sorted[1L]) "lower" else "upper"
    result$stop_reason <- "numerical_failure_endpoint"
    return(result)
  }
  if (n == 1L) {
    result$boundary <- "both"
    result$stop_reason <- "insufficient_grid_for_boundary_check"
    return(result)
  }

  minimum <- min(scores[usable])
  winners <- which(usable & scores == minimum)
  if (length(winners) > 1L) {
    result$tie <- list(tied = TRUE, tied_alpha = alpha[winners],
      resolution = "first supplied alpha among exact score ties")
    result$selected_alpha <- alpha[winners[1L]]
    at_lower <- any(winners == ord[1L])
    at_upper <- any(winners == ord[n])
    result$boundary <- if (at_lower && at_upper) "both" else
      if (at_lower) "lower" else if (at_upper) "upper" else "interior"
    result$stop_reason <- "tied_minimum"
    return(result)
  }

  winner_position <- match(winners, ord)
  result$selected_alpha <- alpha[winners]
  if (winner_position > 1L && winner_position < n) {
    result$boundary <- "interior"
    result$stop_reason <- "interior_minimum"
    return(result)
  }
  side <- if (winner_position == 1L) "lower" else "upper"
  result$boundary <- side

  if (source == "explicit" && !extend_explicit) {
    result$stop_reason <- "explicit_grid_preserved"
    return(result)
  }
  if (extension_count >= max_extensions) {
    result$stop_reason <- "max_extensions_exhausted"
    return(result)
  }

  endpoint <- if (side == "lower") min(alpha) else max(alpha)
  proposed <- if (side == "lower") endpoint * c(0.3, 0.1) else endpoint * c(3, 10)
  if (length(proposed) != 2L || any(!is.finite(proposed)) || any(proposed <= 0) ||
      anyDuplicated(proposed) || any(proposed %in% alpha)) {
    result$stop_reason <- "no_representable_candidates"
    return(result)
  }
  result$proposed_candidates <- proposed
  result$next_alpha <- c(alpha, proposed)
  result$next_extension_count <- extension_count + 1L
  result$stop_reason <- "extension_proposed"
  result
}

.robust_cv_count <- function(x, name) {
  if (!is.numeric(x) || is.complex(x) || length(x) != 1L ||
      !is.finite(x) || x != floor(x) || x < 0 ||
      x > .Machine$integer.max)
    stop(name, " must be a nonnegative integer", call. = FALSE)
  as.integer(x)
}

# Whether the selected alpha is adjacent, in the sorted grid, to an alpha that
# failed the original-Huber audit in at least one fold. A score cannot be
# computed at such a neighbor, so the searched minimum is not bracketed by
# eligible candidates on that side and the selection may reflect numerical
# failures rather than prediction error.
.robust_cv_failure_adjacency <- function(alpha, eligible, selected_alpha) {
  out <- list(adjacent_failed = FALSE, failed_neighbors = numeric(),
    selected_alpha = selected_alpha)
  if (!length(alpha) || !is.finite(selected_alpha)) return(out)
  ord <- order(alpha)
  pos <- match(selected_alpha, alpha[ord])
  if (is.na(pos)) return(out)
  nb <- ord[intersect(c(pos - 1L, pos + 1L), seq_along(alpha))]
  failed <- alpha[nb][!eligible[nb]]
  out$failed_neighbors <- sort(failed)
  out$adjacent_failed <- length(failed) > 0L
  out
}

.robust_selection_label <- function(check) {
  if (is.null(check) || !isTRUE(check$adjacent_failed)) return(NULL)
  paste0("adjacent to alpha ", paste(format(check$failed_neighbors), collapse = ", "),
    ", which failed the numerical audit; the CV minimum may lie among failed penalties")
}

# Human-readable range status for printed and plotted CV results.
.robust_range_label <- function(range) {
  if (range$stop_reason %in% c("max_extensions_exhausted", "explicit_grid_preserved") &&
      isTRUE(range$extensions == 0L))
    return(paste0("fixed range; selected minimum at ", range$boundary,
      " endpoint (use extend > 0 to check farther)"))
  reason <- switch(range$stop_reason,
    interior_minimum = "selected minimum lies inside the searched range",
    numerical_failure_endpoint = "search stopped at a numerically failed endpoint",
    max_extensions_exhausted = "extension limit reached",
    tied_minimum = "tied minima; range was not extended further",
    no_eligible_alpha = "no candidate passed every fold",
    explicit_grid_preserved = "user-supplied grid retained",
    insufficient_grid_for_boundary_check = "too few candidates to check the boundary",
    no_representable_candidates = "numeric range prevents further candidates",
    extension_proposed = "additional candidates proposed",
    range$stop_reason)
  paste0(reason, "; ", range$extensions, " extension(s)")
}
