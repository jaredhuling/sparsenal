# Held-out counties for the county study (vignettes/articles/county.Rmd): how
# well the change in a county is predicted from the rest of the map.
#
#   Rscript analysis/county/holdout.R [--penalty=genlasso|genmcp --folds=1,2,...]
#   Rscript analysis/county/holdout.R --merge
#
# Counties are assigned at random to 10 folds. For each fold, the counties of
# the fold get weight 1e-6 (weights must be positive), the fused lasso and
# generalized MCP paths are fit on a common grid of lambda, and the fitted
# values of the fold are compared with the data. Two predictions that use no
# penalty serve as comparisons: the mean of the neighboring counties and the
# mean of the state (which uses the state labels), both from the other folds.
# One block per penalty and fold in analysis/county/output/holdout/; --merge
# writes vignettes/articles/results/county/holdout.rds.
source(file.path("analysis", "_common.R"))
suppressMessages(library(sparsenal))
args <- commandArgs(trailingOnly = TRUE)
arg <- function(k, default) { v <- grep(paste0("^--", k, "="), args, value = TRUE); if (length(v)) sub("^[^=]*=", "", v) else default }
ddir <- file.path("vignettes", "articles", "data", "county")
odir <- file.path("analysis", "county", "output", "holdout"); dir.create(odir, recursive = TRUE, showWarnings = FALSE)
d <- utils::read.csv(file.path(ddir, "county_change.csv"), colClasses = c(fips = "character", state_fips = "character"))
E <- utils::read.csv(file.path(ddir, "county_edges.csv"), colClasses = "character")
P <- cbind(match(E$from, d$fips), match(E$to, d$fips)); n <- nrow(d); y <- d$change
stopifnot(!anyNA(P))
K <- 10L
set.seed(make_seed("county", "holdout")); fold <- sample(rep(seq_len(K), length.out = n))
lambda <- exp(seq(log(30), log(0.2), length.out = 45))
policy <- d$expansion[P[, 1]] != d$expansion[P[, 2]]
at_border <- seq_len(n) %in% P[policy, ]                      # counties that touch a policy border
regions <- function(b) {                                      # connected sets of equal fitted value
  lab <- seq_len(n); same <- P[abs(b[P[, 1]] - b[P[, 2]]) < 1e-6, , drop = FALSE]
  repeat { m <- pmin(lab[same[, 1]], lab[same[, 2]]); new <- lab
    a <- tapply(c(m, m), c(same[, 1], same[, 2]), min); i <- as.integer(names(a)); new[i] <- pmin(new[i], a)
    new <- new[new]; if (identical(as.numeric(new), as.numeric(lab))) break; lab <- new }
  length(unique(lab))
}
if (!"--merge" %in% args) {
  D <- graph_diff_matrix(P, n)
  for (pen in strsplit(arg("penalty", "genlasso,genmcp"), ",")[[1]]) for (k in as.integer(strsplit(arg("folds", paste(1:K, collapse = ",")), ",")[[1]])) {
    file <- file.path(odir, sprintf("%s_%02d.rds", pen, k)); if (file.exists(file)) next
    out <- fold == k
    f <- suppressWarnings(sparsenal(NULL, y, penalty = pen, D = D, weights = ifelse(out, 1e-6, 1), lambda = lambda))
    b <- sweep(as.matrix(f$beta), 2, f$a0, "+")
    e2 <- (y[out] - b[out, , drop = FALSE])^2
    saveRDS(list(penalty = pen, fold = k, lambda = f$lambda, certified = f$certified, regions = apply(b, 2, regions),
                 sse = colSums(e2), n = sum(out), sse_border = colSums(e2[at_border[out], , drop = FALSE]), n_border = sum(at_border[out])), file)
    cat(pen, k, "certified", sum(f$certified), "of", length(f$lambda), "\n")
  }
} else {
  blocks <- lapply(list.files(odir, "rds$", full.names = TRUE), readRDS)
  curve <- do.call(rbind, lapply(c("genlasso", "genmcp"), function(pen) {
    b <- Filter(function(z) z$penalty == pen, blocks); stopifnot(length(b) == K, all(lengths(lapply(b, `[[`, "lambda")) == length(lambda)))
    s <- function(v) Reduce(`+`, lapply(b, `[[`, v))
    mse <- sapply(b, function(z) z$sse / z$n)
    data.frame(penalty = pen, lambda = lambda, regions = s("regions") / K, certified = s("certified"), rmse = sqrt(s("sse") / s("n")),
               rmse_border = sqrt(s("sse_border") / s("n_border")), rmse_inner = sqrt((s("sse") - s("sse_border")) / (s("n") - s("n_border"))),
               mse = rowMeans(mse), se_mse = apply(mse, 1, stats::sd) / sqrt(K))
  }))
  nb <- st <- numeric(n)
  for (k in seq_len(K)) { tr <- fold != k
    a <- c(P[, 1], P[, 2]); o <- c(P[, 2], P[, 1]); u <- tr[o]
    m <- tapply(y[o[u]], factor(a[u], seq_len(n)), mean); m[is.na(m)] <- mean(y[tr])
    s <- tapply(y[tr], factor(d$state_fips[tr], unique(d$state_fips)), mean); s[is.na(s)] <- mean(y[tr])
    nb[!tr] <- m[!tr]; st[!tr] <- s[d$state_fips[!tr]] }
  r <- function(p, i = rep(TRUE, n)) sqrt(mean((y - p)[i]^2))
  base <- data.frame(prediction = c("neighbors", "state"), rmse = c(r(nb), r(st)), rmse_border = c(r(nb, at_border), r(st, at_border)),
                     rmse_inner = c(r(nb, !at_border), r(st, !at_border)))
  noise <- sqrt(mean(d$se_change^2))
  write_results(list(curve = curve, base = base, noise = noise, folds = K, n_border = sum(at_border)), "county", "holdout",
                seed_info = list(rule = 'make_seed("county", "holdout")'))
  print(curve, digits = 3); print(base, digits = 3); cat("published noise", noise, " border counties", sum(at_border), "\n")
}
