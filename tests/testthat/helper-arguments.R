# Many tests keep the settings of a fit in one list, with the names used by the
# internal functions, and use the list for several functions. This helper gives
# the list as the exported functions take it: settings of the algorithm in
# `control`, `lambda.min.ratio`, and `level` for fit_robust() and cv_robust().
exported_args <- function(args, robust = FALSE) {
  nm <- names(args)
  if (is.null(nm)) return(args)
  if (robust) {
    names(args)[nm == "alpha"] <- "level"
    return(args)
  }
  names(args)[nm == "lambda_min_ratio"] <- "lambda.min.ratio"
  inside <- nm %in% names(formals(sparsenal.control))
  at <- which(nm == "control")
  if (!any(inside) && length(at) < 2L) return(args)
  given <- c(if (length(at)) unlist(unname(args[at]), recursive = FALSE), args[inside])
  c(args[!inside & nm != "control"], list(control = given))
}
