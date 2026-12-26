# Response-independent numerical check, run before any fit to the response.
# Each predictor is fit alone by fit_additive() (group lasso, the study's knot
# grid, rows and folds) to a pure-noise response; a predictor whose fit fails
# is excluded from the study (rule in README.md). Writes nothing to the repo.
#   Rscript analysis/spirometry/noise_check.R
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages(library(sparsenal))
d <- utils::read.csv(file.path("vignettes", "articles", "data", "spirometry", "spirometry.csv"))
cb <- utils::read.csv(file.path("vignettes", "articles", "data", "spirometry", "spirometry-codebook.csv"))
training <- rbind(d[d$role == "selection", ], d[d$role == "inference", ])
ns <- sum(d$role == "selection")
set.seed(make_seed("spirometry", "noise-check"))
training$noise <- stats::rnorm(nrow(training))
res <- do.call(rbind, lapply(cb$variable, function(v) {
  t0 <- proc.time()[["elapsed"]]
  r <- tryCatch(fit_additive(stats::reformulate(v, "noise"), training, selection_rows = seq_len(ns),
                             foldid = training$fold[seq_len(ns)], interior = c(3L, 7L, 15L)),
                error = function(e) e)
  x <- training[[v]][seq_len(ns)]
  # basis sizes whose preparation fails in some sample (added after the main
  # fits; see README.md, "Changes and events")
  bad <- if (inherits(r, "error")) NULL else {
    dg <- sparsenal_diagnostics(r, folds = TRUE)
    dg[!is.na(dg$error) & nzchar(dg$error), , drop = FALSE] }
  data.frame(variable = v, status = if (inherits(r, "error")) "FAIL" else "ok",
             failing_basis = if (length(bad) && nrow(bad)) paste(unique(bad$basis_size), collapse = ",") else "",
             failing_samples = if (length(bad)) nrow(bad) else NA_integer_,
             message = if (inherits(r, "error")) substr(conditionMessage(r), 1, 120) else "",
             top_share = round(max(table(x)) / length(x), 3), distinct = length(unique(x)),
             seconds = round(proc.time()[["elapsed"]] - t0, 1))
}))
print(res, right = FALSE)
cat("whole-fit failures:", sum(res$status == "FAIL"), "\n")
cat("predictors with a failing basis size:", paste(res$variable[nzchar(res$failing_basis)], collapse = ", "), "\n")
