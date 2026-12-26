# House prices in Ames, Iowa: Huber and squared-error loss with a group penalty.
#   Rscript analysis/ames/run.R
suppressPackageStartupMessages(library(sparsenal))
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "ames", "design.R"))
houses <- utils::read.csv(file.path("vignettes", "articles", "data", "ames", "ames.csv.gz"))
design <- house_design(houses)
price <- log(houses$Sale_Price)
condition <- houses$Sale_Condition
group <- match(design$group, unique(design$group))
large <- houses$Gr_Liv_Area > 4000        # the five houses that De Cock (2011) recommends to remove
stopifnot(sum(large) == 5)

# columns that vary in the training rows
varying <- function(rows) which(apply(design$x[rows, ], 2, stats::sd) > 0)
result <- function(fitted, b, group, seconds)
  list(fitted = as.numeric(fitted), groups = sum(tapply(b != 0, group, any)), seconds = seconds)
huber <- function(rows, penalty, seed) {
  k <- varying(rows); x <- design$x[, k]
  seconds <- system.time(f <- cv_robust(x[rows, ], price[rows], penalty = penalty, groups = group[k], seed = seed))[["elapsed"]]
  result(predict(f, x), as.numeric(coef(f))[-1], group[k], seconds)
}
squared <- function(rows, penalty, seed) {
  k <- varying(rows); x <- design$x[, k]
  set.seed(seed); fold <- sample(rep_len(1:10, length(rows)))
  seconds <- system.time(f <- cv.sparsenal(x[rows, ], price[rows], penalty = penalty, groups = group[k], foldid = fold))[["elapsed"]]
  result(predict(f, x, s = "lambda.min"), as.numeric(coef(f, s = "lambda.min"))[-1], group[k], seconds)
}

all_rows <- seq_along(price)
full <- list(huber = huber(all_rows, "group", make_seed("ames", "full")), squared = squared(all_rows, "group", make_seed("ames", "full")))
residual <- sapply(full, function(f) price - f$fitted)
print(sapply(full, function(f) round(f$seconds, 1)))
flagged <- apply(residual, 2, function(r) abs(r) > 3 * stats::mad(r))
print(round(sapply(split(seq_along(price), condition), function(i) c(n = length(i), colMeans(flagged[i, ]))), 3))

# 40 random splits, two thirds for training; errors for normal sales in the rest
splits <- lapply(1:40, function(k) {
  set.seed(make_seed("ames", "split", k))
  train <- sort(sample(all_rows, round(2 / 3 * length(all_rows))))
  seed <- make_seed("ames", "folds", k)
  fits <- list(huber = huber(train, "group", seed), huber_mcp = huber(train, "groupmcp", seed),
               squared = squared(train, "group", seed), squared_mcp = squared(train, "groupmcp", seed),
               no_large = squared(train[!large[train]], "group", seed),
               normal_only = squared(train[condition[train] == "Normal"], "group", seed))
  test <- setdiff(all_rows, train); normal <- test[condition[test] == "Normal"]
  r <- sapply(fits, function(f) price - f$fitted)
  # held-out sales beyond three robust standard deviations of the training residuals
  beyond <- sapply(c("huber", "squared"), function(m) abs(r[test, m]) > 3 * stats::mad(r[train, m]))
  out <- list(rmse = sqrt(colMeans(r[normal, ]^2)), mae = colMeans(abs(r[normal, ])), groups = sapply(fits, `[[`, "groups"),
              seconds = sapply(fits, `[[`, "seconds"),
              flagged = rowsum(cbind(n = 1, beyond), condition[test]))
  cat(k, round(1000 * out$rmse, 1), "\n")
  out
})
table_of <- function(v) t(sapply(splits, `[[`, v))
rmse <- table_of("rmse")
print(round(1000 * colMeans(rmse), 1)); print(round(1000 * colMeans(table_of("mae")), 1)); print(round(colMeans(table_of("groups")), 1))
print(colSums(rmse[, "huber"] < rmse))
held <- Reduce(`+`, lapply(splits, function(s) { m <- matrix(0, 6, 3, dimnames = list(sort(unique(condition)), c("n", "huber", "squared"))); m[rownames(s$flagged), ] <- s$flagged; m }))
print(round(cbind(n = held[, 1], held[, -1] / held[, 1]), 3))
write_results(list(residual = residual, scale = apply(residual, 2, stats::mad), condition = condition, large = large, rmse = rmse, mae = table_of("mae"),
                   groups = table_of("groups"), seconds = table_of("seconds"), seconds_full = sapply(full, `[[`, "seconds"),
                   groups_full = sapply(full, `[[`, "groups"), held_out = held, n = length(price), columns = ncol(design$x),
                   characteristics = max(group)), "ames", "summary")
