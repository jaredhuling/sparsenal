# Simulations for the article comparing the lasso, MCP and TWIN
# (vignettes/articles/penalties.Rmd): 200 predictors, 12 nonzero coefficients
# at random positions, five correlation patterns, and a growing sample size.
#
#   Rscript analysis/penalties/run.R [--many] [--quick] [--part=1/4]
#   Rscript analysis/penalties/run.R [--many] --merge=4
# Run from the package root under the memory guard (see analysis/README.md).
# --part=i/K runs every K-th dataset, so that K processes share the work; each
# part is saved to analysis/penalties/output/ after every sample size, and a
# part that is run again continues from there. --merge=K combines the parts and
# writes vignettes/articles/results/penalties/simulation.rds.
# --many uses 40 nonzero coefficients, two of the patterns and three sample
# sizes, and writes many.rds.
# --quick uses 2 datasets and n = 100 and 400, and writes to output/simulation-quick/ or output/many-quick/.
# Memory: the largest design is 3,200 x 200; below 1 GB per process.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages(library(sparsenal))
args <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
many <- "--many" %in% args
option <- function(name, default) { v <- grep(paste0("^--", name, "="), args, value = TRUE); if (length(v)) sub(".*=", "", v[1]) else default }

p <- 200L; sizes <- c(1, 0.5, 0.25)    # each multiplied by a uniform variable on (0.7, 1.3); noise standard deviation 1
signals <- if (many) 40L else 12L
patterns <- if (many) c("independent", "neighbors") else c("independent", "neighbors", "equal", "tracking", "opposite")
ns <- if (quick) c(100L, 400L) else if (many) c(100L, 400L, 1600L) else c(100L, 400L, 800L, 1600L, 3200L)
reps <- if (quick) 2L else 100L
gammas <- c(1.5, 2, 3, 6, 12, 30, 100)                       # MCP; the default is 3
multiples <- c(0.5, 1, 2, 4, 8, 16, 32)                     # TWIN: tau in multiples of sigma sqrt(log(p) / n)
nfolds <- 5L
wrong <- 0:20                                       # numbers of false positives at which paths are compared

# Covariance of the predictors and coefficients of one dataset. The positions,
# the sizes and their order, and the signs are drawn for every dataset. Sizes
# vary within a class because a common size favors TWIN, whose estimates of
# moderate coefficients are close to 2 tau when tau is tuned.
draw_truth <- function(pattern) {
  o <- sample(p); S <- o[seq_len(signals)]; Sigma <- diag(p)
  size <- sample(sort(rep(sizes, length.out = signals), decreasing = TRUE)); sign <- sample(c(-1, 1), signals, replace = TRUE)
  if (pattern == "neighbors") Sigma <- 0.8^abs(outer(1:p, 1:p, "-"))
  if (pattern == "equal") Sigma <- 0.4 * diag(p) + 0.6
  if (pattern == "tracking") {                      # one null predictor for each three signals of a common sign,
    sign <- rep(sample(c(-1, 1), 4, replace = TRUE), each = 3)   # with correlation 0.9 with their sum
    L <- diag(p)
    for (g in 1:4) { k <- o[12 + g]; L[k, S[3 * g - 2:0]] <- 0.9 / sqrt(3); L[k, k] <- sqrt(1 - 0.9^2) }
    Sigma <- tcrossprod(L)
  }
  if (pattern == "opposite") {                      # six pairs with correlation 0.8, equal sizes and opposite signs
    size <- rep(sample(rep(sizes, each = 2)), each = 2); sign <- rep(c(1, -1), 6)
    for (g in 1:6) { a <- S[2 * g - 1]; b <- S[2 * g]; Sigma[a, b] <- Sigma[b, a] <- 0.8 }
  }
  vary <- if (pattern == "opposite") rep(runif(6, 0.7, 1.3), each = 2) else runif(signals, 0.7, 1.3)   # equal within a pair
  beta <- numeric(p); beta[S] <- size * vary * sign
  list(Sigma = Sigma, beta = beta, S = S, size = size)   # size: the class, 1, 0.5 or 0.25
}

one_dataset <- function(pattern, n, rep) {
  set.seed(if (many) make_seed("penalties", "many", pattern, n, rep) else make_seed("penalties", pattern, n, rep))
  d <- draw_truth(pattern)
  x <- matrix(rnorm(n * p), n) %*% chol(d$Sigma); y <- drop(x %*% d$beta) + rnorm(n)
  foldid <- sample(rep(seq_len(nfolds), length.out = n))
  # expected squared error of the predicted mean at a new observation
  risk <- function(b) { e <- b - d$beta; sum(e * (d$Sigma %*% e)) }
  cv <- function(...) suppressWarnings(cv.sparsenal(x, y, foldid = foldid, parallel = FALSE, ...))
  row <- function(method, tuning, parameter, b) {
    at <- b[d$S] != 0
    data.frame(pattern, n, rep, method, tuning, parameter, risk = risk(b), false = sum(b[-d$S] != 0), found = sum(at),
               large = sum(at[d$size == 1]), medium = sum(at[d$size == 0.5]), small = sum(at[d$size == 0.25]))
  }
  # most true positives at a point of the path with at most k false positives
  curve <- function(method, parameter, f) {
    B <- as.matrix(f$sparsenal.fit$beta) != 0
    fa <- colSums(B[-d$S, , drop = FALSE]); fo <- colSums(B[d$S, , drop = FALSE])
    data.frame(pattern, n, rep, method, parameter, wrong, found = vapply(wrong, function(k) max(0, fo[fa <= k]), 0),
               certified = mean(f$sparsenal.fit$certified))
  }
  at <- function(f, s) as.numeric(coef(f, s = s))[-1]
  lasso <- cv(penalty = "lasso")
  unit <- sqrt(min(lasso$cvm)) * sqrt(log(p) / n)   # noise level estimated by the cross-validation error of the lasso
  mcp <- lapply(gammas, function(g) cv(penalty = "mcp", gamma = g))
  twin <- lapply(multiples, function(m) cv(penalty = "twin.b", tau = m * unit))
  best <- function(l) which.min(vapply(l, function(f) min(f$cvm), 0))
  i <- best(mcp); j <- best(twin)
  b <- numeric(p); b[d$S] <- lm.fit(cbind(1, x[, d$S]), y)$coefficients[-1]
  fits <- rbind(row("lasso", "minimum", NA, at(lasso, "lambda.min")), row("lasso", "one se", NA, at(lasso, "lambda.1se")),
                row("mcp", "minimum", gammas[i], at(mcp[[i]], "lambda.min")), row("mcp", "one se", gammas[i], at(mcp[[i]], "lambda.1se")),
                row("twin", "minimum", multiples[j], at(twin[[j]], "lambda.min")), row("twin", "one se", multiples[j], at(twin[[j]], "lambda.1se")),
                row("mcp", "smallest", gammas[1], at(mcp[[1]], "lambda.1se")), row("twin", "smallest", multiples[1], at(twin[[1]], "lambda.1se")),
                row("mcp", "default", 3, at(mcp[[3]], "lambda.min")),
                row("true predictors", "none", NA, b))
  curves <- rbind(curve("lasso", NA, lasso), do.call(rbind, Map(function(g, f) curve("mcp", g, f), gammas, mcp)),
                  do.call(rbind, Map(function(m, f) curve("twin", m, f), multiples, twin)))
  list(fits = fits, curves = curves)
}

name <- if (many) "many" else "simulation"
out_dir <- file.path("analysis", "penalties", "output", paste0(name, if (quick) "-quick"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
file_of <- function(i, K) file.path(out_dir, sprintf("part_%d_of_%d.rds", i, K))
K <- as.integer(option("merge", "0"))
if (K > 0L) {
  parts <- lapply(seq_len(K), function(i) readRDS(file_of(i, K)))
  fits <- do.call(rbind, unlist(lapply(parts, function(z) lapply(z, `[[`, "fits")), recursive = FALSE))
  curves <- do.call(rbind, unlist(lapply(parts, function(z) lapply(z, `[[`, "curves")), recursive = FALSE))
  stopifnot(nrow(fits) == length(patterns) * length(ns) * reps * 10L, !anyNA(fits$risk),
            !anyDuplicated(fits[c("pattern", "n", "rep", "method", "tuning")]))
  # averages and standard errors; the article reads these
  mean_se <- function(v) c(mean = mean(v), se = sd(v) / sqrt(length(v)))
  curve_mean <- do.call(data.frame, aggregate(found ~ pattern + n + method + parameter + wrong, transform(curves, parameter = ifelse(is.na(parameter), 0, parameter)), mean_se))
  key <- c("pattern", "n", "rep", "wrong")
  small <- merge(subset(curves, method == "twin" & parameter == multiples[1])[c(key, "found")],
                 subset(curves, method == "mcp" & parameter == gammas[1])[c(key, "found")], by = key, suffixes = c(".twin", ".mcp"))
  small$difference <- small$found.twin - small$found.mcp
  paired <- do.call(data.frame, aggregate(difference ~ pattern + n + wrong, small, mean_se))
  certified <- aggregate(certified ~ method, curves[curves$wrong == 0, ], mean)
  out <- list(fits = fits, curves = curve_mean, paired = paired, certified = certified, p = p, sizes = sizes, signals = signals, ns = ns, reps = reps, gammas = gammas,
              multiples = multiples, nfolds = nfolds, patterns = patterns)
  if (quick) saveRDS(out, file.path(out_dir, paste0(name, ".rds"))) else
    write_results(out, "penalties", name, seed_info = if (many) "make_seed('penalties', 'many', pattern, n, rep)" else "make_seed('penalties', pattern, n, rep)")
  print(certified)
} else {
  part <- as.integer(strsplit(option("part", "1/1"), "/")[[1]])
  file <- file_of(part[1], part[2]); done <- if (file.exists(file)) readRDS(file) else list()
  for (n in ns) for (pattern in patterns) {
    key <- paste(pattern, n); if (!is.null(done[[key]])) next
    start <- proc.time()[["elapsed"]]
    res <- lapply(seq(part[1], reps, by = part[2]), function(r) one_dataset(pattern, n, r))
    done[[key]] <- list(fits = do.call(rbind, lapply(res, `[[`, "fits")), curves = do.call(rbind, lapply(res, `[[`, "curves")))
    saveRDS(done, file); cat(key, "finished in", round(proc.time()[["elapsed"]] - start), "s\n")
  }
}
