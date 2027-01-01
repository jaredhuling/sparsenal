# For Gaussian responses with the correct noise level and for Poisson
# counts, U and V are independent. For binary outcomes the logistic refit
# conditions on U using the offset in Neufeld et al. (2025), Example 3 of
# arXiv:2409.03069v1. Selection is repeated on U. Given U, the
# selected structure is a fixed set of columns: one for each set of merged
# levels, for each segment of a linear trend and for each selected column. The
# refit of V on these columns gives ordinary normal intervals and Wald tests.

# The formula side: x, y and the offset from a data frame.
.terms_infer_data <- function(fit, x, y) {
  if (is.null(x)) stop("infer() needs the data of the fit, as in infer(object, data = data)", call. = FALSE)
  if (!is.data.frame(x) || is.null(fit$design)) {
    if (is.null(y)) stop(if (is.null(fit$design)) "infer() needs the matrix x and the response y of the fit" else
      "infer() needs the data frame of the fit, as in infer(object, data)", call. = FALSE)
    x <- .validate_x(if (is.data.frame(x)) as.matrix(x) else x)
    if (ncol(x) != nrow(fit$beta)) stop(sprintf("x has %d columns but the fit has %d", ncol(x), nrow(fit$beta)), call. = FALSE)
    if (length(y) != nrow(x)) stop(sprintf("x has %d rows but y has length %d", nrow(x), length(y)), call. = FALSE)
    return(list(x = x, y = y, offset = fit$fit_spec$offset))
  }
  if (!is.null(y)) stop("with a data frame, the response is the left-hand side of the formula", call. = FALSE)
  if (!is.null(fit$rows)) x <- x[seq_len(nrow(x)) %in% fit$rows, , drop = FALSE]
  new <- .formula_newx(fit$design, x)
  y <- eval(fit$design$formula[[2L]], x, fit$design$env)
  if (length(y) != nrow(x)) stop(sprintf("the response has length %d for %d rows of data", length(y), nrow(x)), call. = FALSE)
  if (!all(new$ok) || anyNA(y)) stop("the data have missing values in rows that the fit used; pass the data of the fit", call. = FALSE)
  offset <- fit$fit_spec$offset
  if (length(y) != fit$fit_spec$dimensions[["n"]]) stop("the data do not have the rows of the fit", call. = FALSE)
  list(x = new$x, y = y, offset = offset)
}

# Columns of the selected model at path point l: a matrix Z and, for each
# column, its label, and for each term a description with the columns in it.
.terms_selected_design <- function(fit, l, x) {
  names <- colnames(x) %||% paste0("V", seq_len(ncol(x)))
  Z <- list(); label <- character(0); parts <- list()
  add <- function(z, name) { Z[[length(Z) + 1L]] <<- z; label[length(label) + 1L] <<- name; length(Z) }
  own <- new.env()                                       # a column of x enters once
  column <- function(j) {
    key <- as.character(j)
    if (is.null(own[[key]])) own[[key]] <- add(x[, j], names[j])
    own[[key]]
  }
  tables <- .term_tables(fit, l)
  for (t in seq_along(tables)) {
    d <- tables[[t]]; z <- d$table
    term <- if (t <= length(fit$terms)) fit$terms[[t]]
    out <- list(text = d$text, type = d$type, kind = d$kind, ordered = !isFALSE(d$ordered))
    if (d$kind %in% c("levels", "slopes")) {
      k <- .term_blocks(term, names, ncol(x), rep(1, ncol(x)))
      ref <- !isFALSE(term$reference)
      m <- ncol(k$all) + ref
      B <- matrix(fit$beta[k$all, l], nrow(k$all)); if (ref) B <- cbind(0, B)
      change <- as.matrix(k$M %*% t(if (ref) B[, -1L, drop = FALSE] else B))
      zero <- abs(change) <= .term_tolerance(B)
      if (term$joint) zero[] <- rowSums(!zero) == 0
      levels <- if (ref && !is.null(d$info$levels)) c(d$reference, setdiff(d$info$levels, d$reference)) else
        unique(z[[if ("level" %in% base::names(z)) "level" else "column"]])
      out$groups <- lapply(seq_len(nrow(k$all)), function(j) {
        at <- function(i) if (ref && i == 1L) numeric(nrow(x)) else x[, k$all[j, i - ref]]
        prefix <- if (d$kind == "slopes") paste0(unique(z$predictor)[j], ", ") else ""
        name <- paste0(prefix, .term_variable(d))
        if (k$smooth) {
          free <- k$M[zero[, j], , drop = FALSE]
          N <- if (nrow(free)) as.matrix(.sparse_null_basis(free)) else diag(ncol(k$M))
          if (term$order == 2L && ref) {                 # one slope for each segment
            pos <- term$positions %||% seq_len(m)
            knot <- c(1L, which(!zero[, j]) + 1L, m)
            N <- vapply(seq_len(length(knot) - 1L), function(s) pmin(pmax(pos, pos[knot[s]]), pos[knot[s + 1L]]) - pos[knot[s]], numeric(m))[-1L, , drop = FALSE]
            text <- sprintf("slope from %s to %s", levels[knot[-length(knot)]], levels[knot[-1L]])
          } else text <- paste("basis", seq_len(ncol(N)))
          Zj <- x[, k$all[j, ], drop = FALSE] %*% N
          cols <- vapply(seq_len(ncol(N)), function(s) add(Zj[, s], sprintf("%s: %s", name, text[s])), 0L)
          return(list(predictor = prefix, cols = cols, label = text, show = term$order == 2L && ref))
        }
        d1 <- z; if (d$kind == "slopes") d1 <- z[z$predictor == unique(z$predictor)[j], , drop = FALSE]
        sets <- split(match(d1[[if ("level" %in% base::names(z)) "level" else "column"]], levels), d1$set)
        # The prediction convention adds no independent information.
        # Exclude empty levels from labels and from the unpenalized
        # refit. If the reference is absent use the first observed set.
        if (length(fit$empty_levels)) {
          for (r in fit$empty_levels) if (r$term == t) {
            mid <- r$columns[, -c(1L, ncol(r$columns)), drop = FALSE]
            omit <- match(as.integer(mid), c(if (ref) 0L, k$all[j, ]), nomatch = 0L)
            sets <- lapply(sets, setdiff, omit)
          }
          sets <- sets[lengths(sets) > 0L]
        }
        first <- if (ref) which(vapply(sets, function(s) 1L %in% s, NA)) else 0L
        if (ref && !length(first)) first <- 1L
        text <- vapply(sets, function(s) paste(levels[s], collapse = ", "), "")
        keep <- setdiff(seq_along(sets), first)
        cols <- vapply(keep, function(s) add(Reduce(`+`, lapply(sets[[s]], at)), sprintf("%s: %s", name, text[s])), 0L)
        list(predictor = prefix, cols = cols, label = unname(text[keep]), show = TRUE, reference = if (ref) unname(text[first]))
      })
    } else if (d$kind == "columns") {
      j <- match(z$column[z$selected], names)
      out$groups <- list(list(cols = vapply(j, column, 0L), label = names[j], show = TRUE, joint = FALSE))
    } else {
      sets <- if (d$kind == "groups") lapply(d$members, match, names) else {
        blocks <- lapply(term$columns, .term_columns, names, ncol(x)); main <- seq_len(term$n_main)
        c(lapply(blocks[main], setdiff, unlist(blocks[-main])), blocks[-main])
      }
      text <- z[[1L]]
      on <- which(z$selected)
      out$groups <- lapply(on, function(g) {
        j <- sets[[g]]; j <- j[fit$beta[j, l] != 0]
        list(cols = vapply(j, column, 0L), label = if (length(j) == 1L) text[g] else names[j],
             name = if (nrow(z) == 1L) d$text else text[g], show = length(j) == 1L, joint = length(j) > 1L)
      })
      out$groups <- out$groups[lengths(lapply(out$groups, `[[`, "cols")) > 0L]
      out$count <- c(length(on), nrow(z))
    }
    parts[[t]] <- out
  }
  list(Z = matrix(unlist(Z), nrow(x), length(Z)), label = make.unique(label), parts = parts)
}

# The name of the variable of a fuse() term: its argument in the formula.
.term_variable <- function(d) {
  e <- tryCatch(str2lang(d$text), error = function(e) NULL)
  if (is.call(e) && length(e) > 1L) .formula_text(e[[2L]]) else d$text
}

.infer_terms <- function(fit, x, y, select_s = "lambda.min", level = 0.95, method = "auto", which = NULL, noise_ratio = 1,
                         thin_frac = NULL, sigma = NULL, nfolds = 10, seed = NULL, ...) {
  if (identical(method, "polyhedral")) stop("models with terms use method = 'split'", call. = FALSE)
  if (!is.null(which)) stop("`which` is not available for models with terms", call. = FALSE)
  spec <- fit$fit_spec
  code <- glm_family_spec(spec$family)
  if (code$fallback || !code$code %in% c(0L, 3L, 7L))
    stop("infer() with terms is available for the Gaussian, binomial (logit) and Poisson (log) models", call. = FALSE)
  if (!is.null(spec$weights)) stop("infer() does not support observation weights", call. = FALSE)
  if (!is.numeric(level) || length(level) != 1L || !is.finite(level) || level <= 0 || level >= 1) stop("level must be between 0 and 1", call. = FALSE)
  family <- spec$family$family
  d <- .terms_infer_data(fit, x, y)
  x <- d$x; y <- .validate_y(d$y, family); n <- nrow(x); offset <- d$offset %||% numeric(n)
  if (!is.null(seed)) {
    old <- if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) get(".Random.seed", envir = .GlobalEnv)
    on.exit(if (!is.null(old)) assign(".Random.seed", old, envir = .GlobalEnv) else
      if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) rm(".Random.seed", envir = .GlobalEnv), add = TRUE)
    set.seed(seed)
  }
  args <- utils::modifyList(.fit_spec_selection_args(fit), list(...))
  args <- args[setdiff(names(args), c("weights", "offset"))]
  select <- function(response) {
    if (!is.null(attr(args$terms, "estimated")))
      args$terms <- .estimate_multipliers(x, response, spec$family, NULL, if (!is.null(d$offset)) offset, NULL,
                                          .given_multipliers(args$terms), args$other, args$standardize)
    cv <- .terms_quiet(do.call(.cv_sparsenal_quiet, c(list(x = x, y = response, family = spec$family, penalty = fit$penalty, nfolds = nfolds),
                                               if (!is.null(d$offset)) list(offset = offset), args), quote = TRUE))
    cv$sparsenal.fit$design <- fit$design
    cv
  }
  design_of <- function(cv, s) {
    l <- .lambda_columns(cv$sparsenal.fit, cv[[s]])
    .terms_selected_design(cv$sparsenal.fit, l, x)
  }
  supplied <- family != "gaussian" || !is.null(sigma)
  shift <- numeric(n)
  if (family == "gaussian") {
    if (!is.numeric(noise_ratio) || length(noise_ratio) != 1L || !is.finite(noise_ratio) || noise_ratio <= 0) stop("noise_ratio must be positive", call. = FALSE)
    if (is.null(sigma)) sigma <- .terms_sigma(x, y - offset, function() design_of(select(y), "lambda.min")$Z)
    if (!is.numeric(sigma) || length(sigma) != 1L || !is.finite(sigma) || sigma <= 0) stop("sigma must be a positive number", call. = FALSE)
    noise <- stats::rnorm(n, sd = sigma)
    U <- y + noise_ratio * noise; V <- y - noise / noise_ratio
    scale <- sigma * sqrt(1 + 1 / noise_ratio^2)
  } else {
    thin_frac <- thin_frac %||% if (family == "binomial") 0.8 else 0.5
    if (!is.numeric(thin_frac) || length(thin_frac) != 1L || !is.finite(thin_frac) || thin_frac <= 0 || thin_frac >= 1)
      stop("thin_frac must be strictly between 0 and 1", call. = FALSE)
    if (family == "poisson") {
      if (any(y != round(y))) stop("infer() for Poisson models needs counts", call. = FALSE)
      U <- stats::rbinom(n, y, thin_frac); V <- y - U
      shift <- rep(log(1 - thin_frac), n)
    } else {
      if (!all(y %in% c(0, 1))) stop("infer() for logistic models needs a binary response", call. = FALSE)
      flip <- stats::rbinom(n, 1L, thin_frac)
      U <- ifelse(flip == 1L, 1 - y, y); V <- y
      shift <- ifelse(U == 1, 1, -1) * log((1 - thin_frac) / thin_frac)
    }
    scale <- 1
  }
  cv <- select(U)
  m <- design_of(cv, select_s)
  Z <- cbind(1, m$Z); label <- c("(Intercept)", m$label); q <- ncol(Z)
  if (q >= n - 1L) stop(sprintf("the selected model has %d coefficients for %d observations", q, n), call. = FALSE)
  if (family == "gaussian") {
    f <- qr(Z)
    if (f$rank < q) stop("the columns of the selected model are linearly dependent", call. = FALSE)
    theta <- as.numeric(qr.coef(f, V - offset)); vcov <- matrix(0, q, q)
    vcov[f$pivot, f$pivot] <- scale^2 * chol2inv(qr.R(f))
  } else {
    g <- stats::glm.fit(Z, V, family = spec$family, offset = offset + shift, control = stats::glm.control(epsilon = 1e-10, maxit = 100))
    if (g$rank < q || !g$converged) stop("the refit of the selected model did not converge or is not identified", call. = FALSE)
    theta <- as.numeric(g$coefficients); vcov <- matrix(0, q, q)
    vcov[g$qr$pivot, g$qr$pivot] <- chol2inv(g$qr$qr[seq_len(q), seq_len(q), drop = FALSE])
  }
  names(theta) <- label; dimnames(vcov) <- list(label, label)
  shown <- c(1L, 1L + unlist(lapply(m$parts, function(p) lapply(p$groups, function(g) if (isTRUE(g$show)) g$cols))))
  shown <- unique(shown)
  table <- .split_z_table(label[shown], theta[shown], sqrt(diag(vcov))[shown], level)
  # Wald tests: a fused term, a group or an effect with several columns has no effect.
  tests <- list()
  for (t in seq_along(m$parts)) for (g in m$parts[[t]]$groups) {
    if (isFALSE(g$joint) || !length(g$cols)) next
    at <- 1L + g$cols
    p <- m$parts[[t]]
    name <- g$name %||% if (nzchar(g$predictor %||% "")) paste0(p$text, ", ", sub(", $", "", g$predictor)) else p$text
    w <- sum(theta[at] * solve(vcov[at, at, drop = FALSE], theta[at]))
    tests[[length(tests) + 1L]] <- data.frame(term = name, statistic = w, df = length(at), p.value = stats::pchisq(w, length(at), lower.tail = FALSE))
  }
  tests <- if (length(tests)) do.call(rbind, tests) else data.frame(term = character(0), statistic = numeric(0), df = integer(0), p.value = numeric(0))
  structure(c(list(method = "split", table = table, tests = tests, theta = theta, vcov = vcov, parts = m$parts, family = family,
    link = spec$family$link, level = level, call = sys.call(-1L), formula = fit$design$formula,
    validity = if (!supplied) "approximate plug-in" else if (family == "gaussian") "conditional Gaussian" else "asymptotic Wald",
    nuisance_source = if (supplied) "supplied" else "estimated",
    selection_lambda = cv[[select_s]], select_s = select_s, selection = cv),
    if (family == "gaussian") list(sigma = sigma, sigma_V = scale, noise_ratio = noise_ratio) else list(thin_frac = thin_frac)),
    class = c("split_terms", "split_infer", "sparsenal_psi"))
}

# The noise level: from the least-squares fit on all columns when it leaves
# enough degrees of freedom, since no selection is involved; otherwise from
# the refit on the structure selected by cross-validation.
.terms_sigma <- function(x, y, selected) {
  n <- length(y)
  f <- if (ncol(x) + 1L <= n - 50L) qr(cbind(1, x))
  if (is.null(f)) {
    f <- qr(cbind(1, selected()))
    if (f$rank > n - 10L) stop("sigma cannot be estimated: the selected model has almost as many coefficients as observations; supply sigma", call. = FALSE)
  }
  sqrt(sum(qr.resid(f, y)^2) / (n - f$rank))
}

#' @rdname infer
#' @param digits significant digits.
#' @export
print.split_terms <- function(x, digits = 3, ...) {
  copy <- switch(x$family, gaussian = sprintf("a randomized copy of the response (noise ratio %s)", format(x$noise_ratio)),
                 poisson = sprintf("a thinned copy of the counts (fraction %s)", format(x$thin_frac)),
                 sprintf("a copy of the response with random changes (probability %s)", format(x$thin_frac)))
  cat("Inference after selection for a model with terms\n")
  cat(strwrap(sprintf("Structure selected again on %s, %s = %s; estimates from the other copy.", copy, x$select_s,
                      format(signif(x$selection_lambda, 4))), width = min(getOption("width"), 100L)), sep = "\n")
  number <- function(v) formatC(v, format = "f", digits = max(0, digits - max(0, floor(log10(max(abs(v), 1e-8))) + 1L)))
  pval <- function(p) ifelse(p < 0.001, "<0.001", sprintf("%.3f", p))
  z <- x$table; label <- names(x$theta)
  rows <- function(cols, text, reference = NULL, sorted = FALSE) {
    s <- z[match(label[1L + cols], z$term), , drop = FALSE]
    if (sorted) { o <- order(s$estimate); s <- s[o, , drop = FALSE]; text <- text[o] }
    value <- cbind(number(s$estimate), number(s$conf.low), number(s$conf.high), pval(s$p.value))
    if (!is.null(reference)) value <- rbind(c("0", "", "", ""), value)
    value <- paste0("  ", apply(rbind(c("estimate", "low", "high", "p"), value), 1L, function(v) paste(formatC(v, width = 9), collapse = "")), "  ")
    cat(value[1L], "\n", sep = "")
    text <- c(reference, text)
    for (i in seq_along(text)) cat(strwrap(text[i], width = max(60L, min(getOption("width"), 100L)), initial = value[i + 1L],
                                           prefix = strrep(" ", 40L)), sep = "\n")
  }
  test <- function(name) {
    s <- x$tests[match(name, x$tests$term), ]
    sprintf("joint test p %s (%d df)", if (s$p.value < 0.001) "< 0.001" else paste("=", pval(s$p.value)), s$df)
  }
  cat(sprintf("Intervals have level %s%%.\n", format(100 * x$level)))
  for (p in x$parts) {
    cat("\n")
    if (!length(unlist(lapply(p$groups, `[[`, "cols")))) {
      cat(sprintf("%s: %s\n", p$text, if (p$type == "fuse") "all levels share a coefficient" else "not selected")); next
    }
    if (p$type == "fuse") {
      for (g in p$groups) {
        name <- if (nzchar(g$predictor)) paste0(p$text, ", ", sub(", $", "", g$predictor)) else p$text
        if (!length(g$cols)) { cat(sprintf("%s: all levels share a coefficient\n", name)); next }
        cat(sprintf("%s: %s\n", name, test(name)))
        if (isTRUE(g$show)) rows(g$cols, g$label, g$reference, sorted = !p$ordered)
      }
    } else if (p$kind == "columns") { cat(p$text, "\n", sep = ""); rows(p$groups[[1L]]$cols, p$groups[[1L]]$label) } else {
      single <- vapply(p$groups, function(g) isTRUE(g$show), NA)
      if (length(p$groups) == 1L && !single) { cat(sprintf("%s: %s\n", p$text, test(p$text))); next }
      cat(p$text, "\n", sep = "")
      if (any(single)) rows(vapply(p$groups[single], `[[`, 0L, "cols"), vapply(p$groups[single], `[[`, "", "label"))
      for (g in p$groups[!single]) cat(sprintf("    %s: %s\n", g$name, test(g$name)))
    }
  }
  invisible(x)
}
