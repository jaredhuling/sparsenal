# Fused lasso and generalized MCP for the 15 strains, with the noise standard
# deviation estimated from clones that are 10 apart on the same chromosome.
# Reads the strains prepared by run.R and scores the fits by the same rule.
#   Rscript analysis/coriell/distant.R
suppressPackageStartupMessages(library(sparsenal))
source(file.path("analysis", "_common.R"))
fits <- read_results("coriell", "fits")
scores <- read_results("coriell", "summary")$scores

chain <- function(chromosome) {
  p <- length(chromosome); k <- which(chromosome[-1] == chromosome[-p])
  Matrix::sparseMatrix(i = rep(seq_along(k), 2), j = c(k, k + 1), x = rep(c(-1, 1), each = length(k)), dims = c(length(k), p))
}
noise <- function(y, chromosome, lag) {
  n <- length(y); i <- which(chromosome[seq_len(n - lag)] == chromosome[(1 + lag):n])
  stats::mad(y[i + lag] - y[i]) / sqrt(2)
}
# true and fitted change points are matched within two pairs of clones, closest first
score <- function(b, z, sigma) {
  chromosome <- z$chromosome; edge <- which(diff(chromosome) == 0)
  true <- edge[z$state[edge] != z$state[edge + 1]]
  fitted <- edge[abs(b[edge + 1] - b[edge]) > 1e-6]
  used <- integer(0)
  for (t in true) {
    near <- setdiff(fitted[abs(fitted - t) <= 2 & chromosome[fitted] == chromosome[t]], used)
    if (length(near)) used <- c(used, near[which.min(abs(near - t))])
  }
  false <- setdiff(fitted, used)
  c(true = length(true), detected = length(used), false = length(false),
    false_large = sum(abs(b[false + 1] - b[false]) > 2 * sigma), rmse = sqrt(mean((b - as.numeric(z$mu))^2)))
}
rows <- list(); shown <- NULL
for (z in fits) {
  D <- chain(z$chromosome)
  for (lag in c(1, 10)) for (penalty in c("genlasso", "genmcp")) {
    sigma <- noise(z$y, z$chromosome, lag)
    set.seed(make_seed("coriell", "lag", z$line))
    seconds <- system.time(cv <- cv.sparsenal(NULL, z$y, penalty = penalty, D = D, method = "thin", sigma = sigma))[["elapsed"]]
    for (s in c("lambda.min", "lambda.1se")) {
      b <- utils::tail(as.numeric(as.matrix(coef(cv, s = s))), length(z$y))
      # large false steps are judged by the same noise level for each fit
      rows[[length(rows) + 1L]] <- data.frame(line = z$line, lag, penalty, s, sigma, t(score(b, z, noise(z$y, z$chromosome, 10))), seconds)
      if (z$line == "GM05296" && lag == 10 && penalty == "genlasso" && s == "lambda.1se") shown <- b
    }
  }
  b <- z$methods$dnacopy$beta[[1]]
  rows[[length(rows) + 1L]] <- data.frame(line = z$line, lag = NA, penalty = "dnacopy", s = "", sigma = NA,
                                          t(score(b, z, noise(z$y, z$chromosome, 10))), seconds = NA)
}
out <- do.call(rbind, rows)
key <- paste(out$penalty, out$lag, out$s)
print(rowsum(as.matrix(out[c("true", "detected", "false", "false_large")]), key)); print(tapply(out$rmse, key, stats::median))
old <- scores[scores$method == "dnacopy", ]
stopifnot(all.equal(out$rmse[out$penalty == "dnacopy"][match(old$line, out$line[out$penalty == "dnacopy"])], old$rmse, tolerance = 1e-6))
z <- fits[["GM05296"]]
write_results(list(scores = out, shown = data.frame(y = z$y, mean = as.numeric(z$mu), chromosome = z$chromosome, fit = shown)), "coriell", "distant")
