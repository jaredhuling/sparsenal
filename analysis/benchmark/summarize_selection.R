# Summarize the selection check into vignettes/articles/results/benchmark/selection.rds
# (README, section "Speed and accuracy").
#
#   Rscript analysis/benchmark/summarize_selection.R
#
# The check refits ten lasso scaling points (Gaussian and binomial, n = 1,000
# to 10,000, p = 1,000 to 10,000) on the 50-point lambda grid of each cached
# reference (sparsenal at tol = 1e-10) and compares the selected set of each
# fit with the reference's at every lambda: glmnet at its default thresh, at
# the loosest thresh whose relative objective gap is at most 1e-6, and at the
# loosest thresh meeting both the gap and the KKT residual at 1e-6 (where
# timed), and sparsenal at tol = 1e-4 and 1e-6. A coefficient counts as
# nonzero when it exceeds 1e-10 times the largest reference coefficient at that
# lambda, on the standardized scale. rmse_rel_max gives the largest root
# mean square change in fitted responses over the path relative to the
# in-sample root mean square error of the intercept-only model. Input: output/selection/summary.csv, one
# row per point and fit, written by selection/study.R and
# selection/summarize_study.R (make -f analysis/Makefile benchmark-selection),
# whose header describes the columns.
source(file.path("analysis", "_common.R"))
d <- utils::read.csv(file.path("analysis", "benchmark", "output", "selection", "summary.csv"), stringsAsFactors = FALSE)
d$timed <- !is.na(d$nlam_diff)
stopifnot(nrow(d) == 50L, !anyDuplicated(d[c("point", "fit")]),
          all(is.finite(d$rmse_rel_max[d$timed])), length(unique(d$point)) == 10, all(d$nref_total > 0 | !d$timed), "FI_ref_score_min" %in% names(d))
print(d[d$timed, c("point", "fit", "setting", "gap", "kkt", "nlam_diff", "FI", "FE", "FE_rel_max", "FI_ref_score", "FI_ref_score_min", "FE_fit_score")],
      row.names = FALSE)
write_results(list(table = d, nlambda = 50, threshold = 1e-10), "benchmark", "selection")
