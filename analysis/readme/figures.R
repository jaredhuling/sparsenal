# Inference figure and its facts for the package README. Run from the package root:
#   Rscript analysis/readme/figures.R        (or make -f analysis/Makefile readme)
# Runs the global-null simulation of the post-selection-inference vignette (same
# seeds, 1,000 data sets, about 10 minutes). Writes
# man/figures/README-inference.png and vignettes/articles/results/readme/facts.rds.
out <- file.path("man", "figures")
source(file.path("analysis", "_common.R"))
source(file.path("vignettes", "_style.R"))
suppressPackageStartupMessages({library(ggplot2); library(patchwork); library(sparsenal)})
facts <- list()

## Inference: rejection rates under a global null (vignette design and seeds)
null_pvalue <- function(seed) {
  set.seed(seed)
  n <- 100; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  ols_p <- function(A) {
    if (!length(A)) return(NA)
    fit <- lm(y ~ x[, A, drop = FALSE])
    se <- sqrt(vcov(fit)[2, 2]) / summary(fit)$sigma
    2 * pnorm(-abs(unname(coef(fit)[2]) / se))
  }
  cv <- cv.sparsenal(x, y, nfolds = 5)
  spl <- split_infer(x, y, sigma = 1, nfolds = 5, seed = seed + 1e6)
  pol <- lasso_infer(x, y, lambda = 0.5 * sqrt(2 * log(p) / n), sigma = 1)
  c(cv_ols = ols_p(which(as.numeric(coef(cv, s = "lambda.min"))[-1] != 0)),
    cv_split = if (length(spl$active)) spl$table$p.value[2] else NA,
    fixed_ols = ols_p(pol$active),
    fixed_polyhedral = if (length(pol$active)) pol$table$p.value[1] else NA)
}
pv <- t(sapply(20261110 + 1:1000, null_pvalue))
reject <- colMeans(pv < 0.05, na.rm = TRUE); used <- colSums(!is.na(pv))
se <- sqrt(reject * (1 - reject) / used)
source(file.path("analysis", "readme", "infer_fig.R"))
draw_inference(reject, se, file.path(out, "README-inference.png"))
facts$reject <- reject; facts$se <- se; facts$used <- used
write_results(facts, "readme", "facts", seed_info = list(null_simulation = "set.seed(20261110 + 1:1000), split_infer seed + 1e6"))
print(facts)
