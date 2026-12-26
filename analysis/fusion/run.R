# Fusion study: numbers read by vignettes/articles/fusion.Rmd.
#
#   Rscript analysis/fusion/run.R [--quick] [--only=county,heart,regions,words]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal, lme4, and for `words` the data of the
# CRAN package rare (installed, or its data files in the folder RARE_DATA).
# --quick uses 2 replicates and writes to analysis/fusion/output/.
# Memory: the largest design is 1536 x 768 (regions), below 0.1 GB.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages({library(sparsenal); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
only <- sub("^--only=", "", grep("^--only=", args, value = TRUE))
blocks <- if (length(only)) strsplit(only, ",")[[1]] else c("county", "heart", "regions", "words")
save_block <- function(obj, name) {
  if (!quick) return(write_results(obj, "fusion", name))
  dir.create(file.path("analysis", "fusion", "output"), recursive = TRUE, showWarnings = FALSE)
  saveRDS(obj, file.path("analysis", "fusion", "output", paste0(name, ".rds")))
}
quiet <- function(e) suppressMessages(suppressWarnings(e))
grid_neighbors <- function(k) {
  id <- matrix(seq_len(k * k), k)
  rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
}
estimate <- function(cv) as.numeric(as.matrix(coef(cv, s = "lambda.min")))[-1]

## County uninsured rates in 45 states: prediction of the counties left out, by
## the number of counties used. At least one county of each state is used, so
## that least squares with state indicators can predict every county.
if ("county" %in% blocks) {
  dir <- file.path("vignettes", "articles", "data", "stratified")
  d <- read.csv(file.path(dir, "county_uninsured.csv"), colClasses = c(fips = "character"))
  borders <- read.csv(file.path(dir, "state_edges.csv"))
  d <- d[d$state != "AK", ]                         # no border with another state
  d$state <- factor(d$state)
  borders <- borders[borders$a %in% levels(d$state) & borders$b %in% levels(d$state), ]
  base <- y ~ low_income + log_income + unemp + bachelor + no_hs + rural
  sizes <- c(100, 200, 400, 800, 1600)
  reps <- if (quick) 2L else 50L
  out <- NULL
  for (r in seq_len(reps)) {
    set.seed(make_seed("fusion", "county", r))
    first <- vapply(split(seq_len(nrow(d)), d$state), function(i) i[sample.int(length(i), 1L)], 0L)
    order <- c(first, sample(setdiff(seq_len(nrow(d)), first)))
    for (n in sizes) {
      train <- d[order[seq_len(n)], ]
      test <- d[order[-seq_len(max(sizes))], ]      # the same counties for every size
      fold <- sample(rep_len(1:10, n))
      error <- function(pred) mean((test$y - pred)^2)
      fused <- function(penalty) {
        cv <- quiet(cv.sparsenal(update(base, . ~ fuse(state, neighbors = borders) + .), data = train,
                                 penalty = penalty, other = "unpenalized", foldid = fold))
        b <- as.matrix(coef(cv, s = "lambda.min"))
        b <- b[grep("state", rownames(b)), 1]
        c(error(as.numeric(predict(cv, test, s = "lambda.min"))), length(unique(round(c(0, b), 7))))
      }
      l1 <- fused("lasso"); mcp <- fused("mcp")
      mixed <- quiet(lme4::lmer(update(base, . ~ . + (1 | state)), train))
      out <- rbind(out, data.frame(rep = r, n = n,
        method = c("none", "separate", "mixed", "fused_lasso", "fused_mcp"),
        error = c(error(predict(lm(base, train), test)), error(predict(lm(update(base, . ~ . + state), train), test)),
                  error(predict(mixed, test)), l1[1], mcp[1]),
        sets = c(1, nlevels(d$state), NA, l1[2], mcp[2])))
    }
  }
  print(aggregate(cbind(error, sets) ~ n + method, out, mean, na.action = na.pass))
  save_block(list(splits = out, states = nlevels(d$state), counties = nrow(d), test = nrow(d) - max(sizes)), "county")
}

## A heart-shaped image of 400 coefficients: 200 observations, noise sd 2.
if ("heart" %in% blocks) {
  k <- 20; n <- 200
  G <- expand.grid(r = 1:k, c = 1:k)
  u <- (G$c - 10.5) / 7.2; v <- (11.5 - G$r) / 7.2
  truth <- as.numeric((u^2 + v^2 - 1)^3 - u^2 * v^3 <= 0)
  pairs <- grid_neighbors(k)
  term <- fuse(seq_len(k * k), neighbors = pairs)
  reps <- if (quick) 2L else 20L
  out <- NULL; example <- list()
  for (r in seq_len(reps)) {
    set.seed(make_seed("fusion", "heart", r))
    x <- matrix(rnorm(n * k * k), n)
    y <- drop(x %*% truth) + rnorm(n, sd = 2)
    fold <- sample(rep_len(1:5, n))
    for (m in c("lasso", "fused_lasso", "fused_mcp")) {
      time <- system.time(cv <- quiet(if (m == "lasso") cv.sparsenal(x, y, foldid = fold) else
        cv.sparsenal(x, y, terms = term, penalty = sub("fused_", "", m), foldid = fold)))[[3]]
      b <- estimate(cv)
      jumps <- abs(b[pairs[, 1]] - b[pairs[, 2]]) > 1e-7; right <- truth[pairs[, 1]] != truth[pairs[, 2]]
      out <- rbind(out, data.frame(rep = r, method = m, error = sqrt(sum((b - truth)^2) / sum(truth^2)),
        false = sum(jumps & !right), missed = sum(!jumps & right), exact = all(jumps == right), time = time))
      if (r == 1L) {
        f <- cv$sparsenal.fit
        example[[m]] <- list(b = b, lambda = f$lambda, chosen = match(cv$lambda.min, f$lambda), beta = as.matrix(f$beta))
      }
    }
  }
  print(aggregate(cbind(error, false, missed, exact, time) ~ method, out, median)); print(aggregate(exact ~ method, out, sum))
  save_block(list(reps = out, truth = truth, k = k, n = n, example = example), "heart")
}

## A regression at each of 256 locations, with three slopes that are equal
## within three regions; six observations at each location.
if ("regions" %in% blocks) {
  k <- 16; m <- k * k; reps_each <- 6
  G <- expand.grid(r = 1:k, c = 1:k)
  disc <- (G$r - 8.5)^2 + (G$c - 8.5)^2 <= 25
  region <- 1 + disc + 2 * (G$c > 11 & G$r > 11 & !disc)
  truth <- rbind(c(0, 0.5, -0.5), c(1, -0.5, 0.3), c(-0.8, 0.8, 0.8))[region, ]
  pairs <- grid_neighbors(k)
  reps <- if (quick) 1L else 10L
  out <- NULL; example <- NULL
  for (r in seq_len(reps)) {
    set.seed(make_seed("fusion", "regions", r))
    d <- data.frame(place = rep(seq_len(m), each = reps_each))
    d$z <- matrix(rnorm(nrow(d) * 3), ncol = 3, dimnames = list(NULL, c("a", "b", "c")))
    d$y <- rowSums(d$z * truth[d$place, ]) + rnorm(nrow(d))
    x <- do.call(cbind, lapply(1:3, function(j) outer(d$place, seq_len(m), `==`) * d$z[, j]))
    fold <- unlist(lapply(seq_len(m), function(i) sample(reps_each)))
    add <- function(method, B, time) {
      out <<- rbind(out, data.frame(rep = r, method = method, mse = mean((B - truth)^2),
                                    regressions = nrow(unique(round(B, 6))), time = time))
      if (r == 1L) example[[method]] <<- B
    }
    add("separate", t(vapply(seq_len(m), function(i) qr.coef(qr(d$z[d$place == i, ]), d$y[d$place == i]), numeric(3))), NA)
    for (joint in c(FALSE, TRUE)) for (penalty in c("lasso", "mcp")) {
      if (!joint && penalty == "mcp") next
      # columns by location for a joint term, and by variable for separate ones
      terms <- if (joint) fuse(lapply(seq_len(m), function(i) i + m * 0:2), neighbors = pairs, joint = TRUE) else
        lapply(1:3, function(j) fuse((j - 1) * m + seq_len(m), neighbors = pairs))
      time <- system.time(cv <- quiet(cv.sparsenal(x, d$y, terms = terms, penalty = penalty, foldid = fold)))[[3]]
      add(paste0(if (joint) "joint_" else "each_", penalty), matrix(estimate(cv), m), time)
      cat(r, joint, penalty, round(time, 1), "s\n")
    }
  }
  print(aggregate(cbind(mse, regressions, time) ~ method, out, median, na.action = na.pass))
  save_block(list(reps = out, truth = truth, k = k, example = example), "regions")
}

## Ratings of 500 hotel reviews and counts of 200 adjectives (package rare, Yan
## and Bien 2020). Each node of the tree of the words has a coefficient, and the
## differences between a node and its parent are penalized.
if ("words" %in% blocks) {
  dir <- Sys.getenv("RARE_DATA")
  if (nzchar(dir)) for (f in list.files(dir, "[.]rda$", full.names = TRUE)) load(f) else
    data(list = c("data.dtm", "data.hc", "data.rating"), package = "rare")
  words <- data.hc$labels; p <- length(words); nodes <- 2 * p - 1
  x <- as.matrix(data.dtm)[, words]; y <- as.numeric(data.rating)
  parent <- integer(nodes)
  for (i in seq_len(p - 1)) for (z in data.hc$merge[i, ]) parent[if (z < 0) -z else p + z] <- p + i
  child <- which(parent > 0)
  tree <- fuse(seq_len(nodes), neighbors = cbind(child, parent[child]), weights = rep(1, length(child)))
  wide <- cbind(x, matrix(0, nrow(x), nodes - p))    # nodes above the words have no column of data
  colnames(wide) <- c(words, paste0("node", seq_len(nodes - p)))
  set.seed(make_seed("fusion", "words", 0))
  cv <- quiet(cv.sparsenal(wide, y, terms = tree, foldid = sample(rep_len(1:5, length(y)))))
  b <- stats::setNames(estimate(cv)[seq_len(p)], words)
  reps <- if (quick) 2L else 20L
  out <- NULL
  for (r in seq_len(reps)) {
    set.seed(make_seed("fusion", "words", r))
    test <- sample(500, 100); fold <- sample(rep_len(1:5, 400))
    f1 <- quiet(cv.sparsenal(wide[-test, ], y[-test], terms = tree, foldid = fold))
    f2 <- quiet(cv.sparsenal(x[-test, ], y[-test], foldid = fold))
    out <- rbind(out, data.frame(rep = r, tree = mean((y[test] - predict(f1, wide[test, ], s = "lambda.min"))^2),
                                 lasso = mean((y[test] - predict(f2, x[test, ], s = "lambda.min"))^2),
                                 none = mean((y[test] - mean(y[-test]))^2)))
  }
  print(colMeans(out)); print(c(difference = mean(out$tree - out$lasso), se = sd(out$tree - out$lasso) / sqrt(nrow(out))))
  cat("distinct coefficients:", length(unique(round(b, 6))), " words in one review:", sum(colSums(x > 0) == 1), "\n")
  save_block(list(coef = b, splits = out, single = sum(colSums(x > 0) == 1), n = nrow(x)), "words")
}
