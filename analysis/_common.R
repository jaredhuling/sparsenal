# Shared helpers for the analysis scripts that produce article numbers.
# Defines functions only; no side effects at load.

.sn_find_root <- function(start = getwd()) {
  d <- normalizePath(start, mustWork = TRUE)
  repeat {
    if (file.exists(file.path(d, "DESCRIPTION"))) return(d)
    parent <- dirname(d)
    if (identical(parent, d)) stop("no DESCRIPTION found above ", start)
    d <- parent
  }
}

# Deterministic seed: a polynomial hash of the deparsed arguments, reduced
# modulo a prime below .Machine$integer.max. Uses doubles only (every product
# stays below 2^53), so the value is identical across sessions and platforms.
make_seed <- function(study, ...) {
  parts <- c(study, list(...))
  key <- paste(vapply(parts, function(x) paste(deparse(x), collapse = ""), ""),
               collapse = "\r")
  p <- 2147483629  # prime, < .Machine$integer.max
  h <- 5381
  for (ch in utf8ToInt(key)) h <- (h * 131 + ch) %% p
  as.integer(h)
}

.sn_results_path <- function(study, name, root) {
  file.path(root, "vignettes", "articles", "results", study, paste0(name, ".rds"))
}

# Session information without the folders in which packages are installed.
.sn_session <- function(s = utils::sessionInfo()) {
  for (k in intersect(c("otherPkgs", "loadedOnly"), names(s)))
    s[[k]] <- lapply(s[[k]], function(d) { attr(d, "file") <- NULL; d })
  s
}

write_results <- function(obj, study, name, root = .sn_find_root(),
                          seed_info = NULL) {
  path <- .sn_results_path(study, name, root)
  dir.create(dirname(path), recursive = TRUE, showWarnings = FALSE)
  attr(obj, "sparsenal_version") <- as.character(utils::packageVersion("sparsenal"))
  attr(obj, "seed_info") <- seed_info
  attr(obj, "date") <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
  attr(obj, "machine") <- unname(Sys.info()[c("sysname", "release", "machine")])
  attr(obj, "sessionInfo") <- .sn_session()
  saveRDS(obj, path)
  invisible(path)
}

read_results <- function(study, name, check_version = TRUE, root = .sn_find_root()) {
  path <- .sn_results_path(study, name, root)
  if (!file.exists(path)) {
    stop("results file not found: ", path,
         ". Run the study script in analysis/ first.", call. = FALSE)
  }
  obj <- readRDS(path)
  if (check_version) {
    stored <- attr(obj, "sparsenal_version")
    current <- as.character(utils::packageVersion("sparsenal"))
    if (is.null(stored) || !identical(stored, current)) {
      stop("results file ", path, " was written by a different sparsenal version (",
           if (is.null(stored)) "unrecorded" else stored,
           ") than the installed one (", current, "). Re-run the study script.",
           call. = FALSE)
    }
  }
  obj
}
