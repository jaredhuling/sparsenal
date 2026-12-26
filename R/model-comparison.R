# Bounded Gaussian comparison. No test data argument exists by design.
.compare_structured_models <- function(data, candidates, folds, lambda_grid,
                                       fit_fun = .fit_structured_model) {
  if (!is.list(candidates) || !length(candidates) || is.null(names(candidates)) ||
      anyNA(names(candidates)) || any(!nzchar(names(candidates))) || anyDuplicated(names(candidates)) ||
      !all(vapply(candidates, inherits, logical(1), "sparsenal_model_spec")))
    stop("Supply a named list of model specifications")
  if (!(is.character(folds) || is.numeric(folds) || is.logical(folds) || is.factor(folds)) ||
      is.complex(folds) || !is.null(dim(folds)) || length(folds) != nrow(data) ||
      anyNA(folds) || (is.numeric(folds) && any(!is.finite(folds))) ||
      any(!nzchar(as.character(folds))) || length(unique(folds)) < 2L)
    stop("Supply one explicit fold label per training row and at least two folds")
  if (any(as.character(folds) == ".full")) stop("Fold label '.full' is reserved for the full training fit")
  all_baselines <- all(vapply(candidates, function(spec)
    !is.null(spec$sharing) && spec$sharing != "adaptive", logical(1)))
  if (is.null(lambda_grid) && all_baselines) lambda_grid <- numeric()
  if (!is.numeric(lambda_grid) || is.complex(lambda_grid) || !is.null(dim(lambda_grid)) ||
      (!length(lambda_grid) && !all_baselines) || any(!is.finite(lambda_grid)) ||
      any(lambda_grid <= 0) || anyDuplicated(lambda_grid)) stop("Invalid shared lambda grid")
  if (length(unique(vapply(candidates, `[[`, "", "response"))) != 1L ||
      length(unique(vapply(candidates, function(s) if (is.null(s$weight)) "" else s$weight, ""))) != 1L)
    stop("Candidates must use the same response and observation weights")
  lambda_grid <- sort(lambda_grid, decreasing = TRUE)
  grids <- lapply(candidates, function(spec)
    if (!is.null(spec$sharing) && spec$sharing != "adaptive") 0 else lambda_grid)
  fold_levels <- unique(as.character(folds)); folds <- as.character(folds)
  ledger <- list(); fits <- preparations <- list(); summaries <- list(); z <- 0L
  for (id in names(candidates)) {
    spec <- candidates[[id]]; grid <- grids[[id]]
    baseline <- !is.null(spec$sharing) && spec$sharing != "adaptive"
    fits[[id]] <- preparations[[id]] <- list()
    for (stage in c(fold_levels, ".full")) {
      full <- identical(stage, ".full")
      rows <- if (full) seq_len(nrow(data)) else which(folds != stage)
      held <- if (full) integer() else which(folds == stage)
      attempt <- tryCatch({
        p <- .prepare_structured_model(spec, data, rows)
        f <- fit_fun(p, grid)
        list(prepared = p, fit = f)
      }, error = function(e) list(error = conditionMessage(e)))
      preparations[[id]][[stage]] <- attempt$prepared
      fits[[id]][[stage]] <- attempt$fit
      for (lambda in grid) {
        ok <- FALSE; loss <- NA_real_; mass <- NA_real_; native_lambda <- NA_real_; reason <- attempt$error
        if (is.null(reason)) {
          check <- tryCatch({
            f <- attempt$fit
            native <- f$lambda
            if (!is.numeric(native) || is.complex(native) || !is.null(dim(native)) ||
                !length(native) || any(!is.finite(native)) ||
                (if (baseline) !identical(as.numeric(native), 0) else any(native <= 0)) ||
                any(diff(native) >= 0))
              stop("Invalid or unordered native lambda path")
            if (length(native) == length(grid)) {
              # The adapter supplies a sorted explicit grid and disables truncation.
              # Align complete paths one-to-one, allowing only relative roundoff.
              j <- match(lambda, grid)
              native_lambda <- native[j]
              if (abs(native_lambda - lambda) > 8 * .Machine$double.eps * abs(lambda))
                stop("Requested lambda mismatches the ordered native path")
            } else {
              # Short paths are matched by value, up to relative roundoff.
              j <- which(abs(native - lambda) <= 8 * .Machine$double.eps * abs(lambda))
              if (length(j) != 1L) stop("Requested lambda absent from native path")
              native_lambda <- native[j]
            }
            if (!isTRUE(f$certified[j])) stop("Native fit is not certified")
            if (any(!is.finite(f$beta[, j])) || !is.finite(f$a0[j]) ||
                !is.finite(f$objective[j])) stop("Nonfinite full or fold fit diagnostic/coefficient")
            if (!full) {
              # Prediction inputs contain no held-out response or weight column.
              newdata <- data[held, unique(c(spec$predictors, spec$population, spec$offset)), drop = FALSE]
              pred <- as.numeric(.predict_structured_model(f, newdata, s = native_lambda))
              y <- data[[spec$response]][held]
              w <- if (is.null(spec$weight)) rep(1, length(held)) else data[[spec$weight]][held]
              mass <- sum(w)
              if (any(!is.finite(c(pred, y, w))) || any(w < 0) || !is.finite(mass) || mass <= 0)
                stop("Invalid held-out prediction, response, or weight")
              loss <- sum((w / mass) * (pred - y)^2)
              if (!is.finite(loss)) stop("Nonfinite held-out loss")
            }
            TRUE
          }, error = function(e) conditionMessage(e))
          ok <- isTRUE(check)
          reason <- if (ok) "" else check
        }
        z <- z + 1L
        ledger[[z]] <- data.frame(candidate = id, lambda = lambda, native_lambda = native_lambda,
          requested_lambda_text = sprintf("%.17g", lambda), native_lambda_text = sprintf("%.17g", native_lambda),
          stage = if (full) "full" else "fold", fold = if (full) NA_character_ else stage,
          n_training = length(rows), n_validation = length(held), certified_finite = ok,
          validation_mse = loss, validation_weight = mass, reason = reason,
          numerical_check = if (baseline) "Unpenalized QR stationarity" else "Native solver certificate")
      }
    }
  }
  ledger <- do.call(rbind, ledger)
  for (id in names(candidates)) for (lambda in grids[[id]]) {
    a <- ledger[ledger$candidate == id & ledger$lambda == lambda, ]
    cv <- a[a$stage == "fold", ]; eligible <- nrow(a) == length(fold_levels) + 1L && all(a$certified_finite)
    summaries[[length(summaries) + 1L]] <- data.frame(candidate = id, lambda = lambda,
      eligible = eligible, cv_mse = if (eligible) stats::weighted.mean(cv$validation_mse, cv$validation_weight / max(cv$validation_weight)) else NA_real_,
      fold_min = if (eligible) min(cv$validation_mse) else NA_real_,
      fold_max = if (eligible) max(cv$validation_mse) else NA_real_,
      failure_reason = paste(unique(a$reason[nzchar(a$reason)]), collapse = "; "))
  }
  scores <- do.call(rbind, summaries); selected <- list()
  for (id in names(candidates)) {
    a <- scores[scores$candidate == id & scores$eligible, , drop = FALSE]
    if (nrow(a)) selected[[id]] <- a[order(a$cv_mse, -a$lambda), , drop = FALSE][1L, ]
  }
  selected <- if (length(selected)) do.call(rbind, selected) else scores[FALSE, ]
  winner <- if (nrow(selected)) selected$candidate[which.min(selected$cv_mse)] else NA_character_
  structure(list(scores = scores, selected = selected, winner = winner, ledger = ledger,
    folds = folds, lambda_grid = lambda_grid, candidate_grids = grids, candidates = candidates,
    fits = fits, preparations = preparations,
    contract = "Shared explicit folds and penalized lambda grid; unpenalized baselines use a single zero value. All fold and full fits must pass their recorded numerical check and be finite; full response loss and final test data never enter selection"),
    class = "sparsenal_model_comparison")
}
