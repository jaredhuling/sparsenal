# Uninsured rates in U.S. counties with slopes shared among states: fit to all
# counties, and 20 random splits for prediction errors and the stability of the
# groups of states.
#   Rscript analysis/stratified/run.R
suppressPackageStartupMessages({ library(sparsenal); library(lme4) })
source(file.path("analysis", "_common.R"))

predictors <- c("low_income", "log_income", "unemp", "bachelor", "no_hs", "rural")
counties <- utils::read.csv(file.path("vignettes", "articles", "data", "stratified", "county_uninsured.csv"),
                            colClasses = c(fips = "character"))
counties$state <- factor(counties$state)
sds <- sapply(counties[predictors], stats::sd)
counties[predictors] <- scale(counties[predictors])

formula <- y ~ lasso(state, multiplier = 0) + fuse(low_income, by = state) + fuse(log_income, by = state) +
  fuse(unemp, by = state) + fuse(bachelor, by = state) + fuse(no_hs, by = state) + fuse(rural, by = state)

folds_of <- function(d, ...) {
  set.seed(make_seed("stratified", "terms folds", ...))
  stats::ave(seq_len(nrow(d)), d$state, FUN = function(i) sample(rep_len(1:5, length(i))))
}
fit <- function(d, penalty, ...) {
  d$fold <- folds_of(d, ...)
  seconds <- system.time(cv <- cv.sparsenal(formula, data = d, penalty = penalty, foldid = fold, nlambda = 40,
                                            lambda.min.ratio = 0.001))[["elapsed"]]
  list(cv = cv, seconds = seconds, excluded = sum(!cv$eligible))
}
# matrix of the slopes, one row per state
slopes <- function(cv, s) {
  b <- as.matrix(coef(cv, s = s))[, 1]
  sapply(predictors, function(v) {
    out <- b[paste0(v, ":state", levels(counties$state))]
    if (anyNA(out)) out <- b[grepl(paste0("(^|:)", v, "($|:)"), names(b))]
    stopifnot(length(out) == nlevels(counties$state), !anyNA(out))
    stats::setNames(as.numeric(out), levels(counties$state))
  })
}
full <- fit(counties, "lasso", "all counties")
estimate <- list(lambda.1se = slopes(full$cv, "lambda.1se"), lambda.min = slopes(full$cv, "lambda.min"))
print(round(full$seconds, 1))

# 20 random splits; one third of the counties of each state is held out (the splits of the earlier version of the study)
common <- stats::reformulate(c("state", predictors), "y")
own <- stats::reformulate(c("state", paste0("state:", predictors)), "y")
mixed <- stats::as.formula(paste("y ~ state +", paste(predictors, collapse = " + "), "+",
                                 paste(sprintf("(0 + %s | state)", predictors), collapse = " + ")))
splits <- lapply(1:20, function(k) {
  set.seed(make_seed("stratified", "split", k))
  test <- unlist(tapply(seq_len(nrow(counties)), counties$state, function(i) sample(i, round(length(i) / 3))))
  tr <- counties[-test, ]; te <- counties[test, ]
  mse <- function(p) mean((te$y - as.numeric(p))^2)
  ours <- lapply(c(lasso = "lasso", mcp = "mcp"), function(p) fit(tr, p, k))
  predicted <- function(f, s) mse(predict(f$cv, te, s = s))
  time_mixed <- system.time(m <- suppressMessages(suppressWarnings(lmer(mixed, tr, REML = TRUE))))[["elapsed"]]
  out <- list(error = c(common = mse(stats::predict(stats::lm(common, tr), te)),
                        separate = mse(suppressWarnings(stats::predict(stats::lm(own, tr), te))),
                        mixed = mse(stats::predict(m, te)),
                        lasso.1se = predicted(ours$lasso, "lambda.1se"), lasso.min = predicted(ours$lasso, "lambda.min"),
                        mcp.1se = predicted(ours$mcp, "lambda.1se"), mcp.min = predicted(ours$mcp, "lambda.min")),
              slopes = list(lambda.1se = slopes(ours$lasso$cv, "lambda.1se"), lambda.min = slopes(ours$lasso$cv, "lambda.min")),
              excluded = c(lasso = ours$lasso$excluded, mcp = ours$mcp$excluded),
              seconds = c(lasso = ours$lasso$seconds, mcp = ours$mcp$seconds, mixed = time_mixed))
  cat(k, round(out$error, 3), "excluded", out$excluded, "\n")
  out
})
errors <- t(sapply(splits, `[[`, "error"))
print(round(rbind(mean = colMeans(errors), median = apply(errors, 2, stats::median)), 3))

# the largest set of states with one slope, and how often each state is outside of it
outside <- function(B) apply(B, 2, function(b) { v <- round(b, 8); v != as.numeric(names(which.max(table(v)))) })
off <- lapply(c("lambda.1se", "lambda.min"), function(s) Reduce(`+`, lapply(splits, function(z) outside(z$slopes[[s]]))) / length(splits))
names(off) <- c("lambda.1se", "lambda.min")
for (s in names(off)) {
  cat("\n", s, "\n"); f <- outside(estimate[[s]]); print(colSums(f))
  for (v in predictors) if (any(f[, v])) print(rbind(slope = round(estimate[[s]][f[, v], v], 2), frequency = off[[s]][f[, v], v]))
}
write_results(list(estimate = estimate, outside = off, errors = errors, seconds = t(sapply(splits, `[[`, "seconds")),
                   excluded = t(sapply(splits, `[[`, "excluded")), excluded_full = full$excluded, seconds_full = full$seconds, sds = sds, n = nrow(counties),
                   counties = table(counties$state), lambda = full$cv$lambda, cvm = full$cv$cvm,
                   chosen = c(lambda.min = full$cv$lambda.min, lambda.1se = full$cv$lambda.1se)), "stratified", "summary")
