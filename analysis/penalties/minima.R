# Local minima of the MCP and TWIN objectives, for the article
# comparing the lasso, MCP and TWIN. For the two patterns in which groups of
# predictors must be selected together, each fit of sparsenal() is compared with
# a coordinate descent in R that starts at the true coefficients. Only values of
# lambda with at most 20 false positives are examined.
#
#   Rscript analysis/penalties/minima.R
# Run from the package root under the memory guard; one process, about five
# minutes, below 1 GB. Writes vignettes/articles/results/penalties/minima.rds.
commandArgs <- function(...) character()
src <- parse(file.path("analysis", "penalties", "run.R"))
last <- which(vapply(src, function(z) is.call(z) && identical(z[[1]], as.name("<-")) && identical(z[[2]], as.name("draw_truth")), NA))
for (e in src[seq_len(last)]) eval(e)      # settings and draw_truth() of the main study

shape <- function(t, tau) ifelse(t < 1.5 * tau, 1 - ((t - tau) / tau)^2, ifelse(t <= 2 * tau, ((t - 2 * tau) / tau)^2 + 0.5, 0.5))
penalty_of <- list(mcp = function(t, l, g) ifelse(t <= g * l, l * t - t^2 / (2 * g), g * l^2 / 2), twin = function(t, l, g) l * shape(t, g))
# global minimizer of (t - v)^2 / 2 + penalty(|t|)
update_of <- list(
  mcp = function(v, l, g) { a <- abs(v); if (a <= l) 0 else if (a <= g * l) sign(v) * (a - l) / (1 - 1 / g) else v },
  twin = function(v, l, g) {
    a <- abs(v); q1 <- 1 - 2 * l / g^2; q2 <- 1 + 2 * l / g^2
    t <- c(0, a, 1.5 * g, 2 * g, (a + 4 * l / g) / q2, if (q1 != 0) (a - 2 * l / g) / q1); t <- t[t >= 0]
    sign(v) * t[which.min(t^2 / 2 - a * t + l * shape(t, g))]
  })
descend <- function(G, score, b, kind, l, g) {
  r <- drop(score - G %*% b)
  for (sweep in 1:3000) {
    largest <- 0
    for (j in seq_along(b)) {
      new <- update_of[[kind]](r[j] + b[j], l, g); step <- new - b[j]
      if (step != 0) { r <- r - G[, j] * step; b[j] <- new; largest <- max(largest, abs(step)) }
    }
    if (largest < 1e-9) break
  }
  b
}
rows <- list()
for (pattern in c("tracking", "opposite")) for (n in c(400L, 1600L)) for (rep in 1:40) {
  set.seed(make_seed("penalties", "minima", pattern, n, rep)); d <- draw_truth(pattern)
  x <- matrix(rnorm(n * p), n) %*% chol(d$Sigma); y <- drop(x %*% d$beta) + rnorm(n)
  X <- scale(x, scale = FALSE); s <- sqrt(colMeans(X^2)); X <- sweep(X, 2, s, "/"); Y <- y - mean(y)
  G <- crossprod(X) / n; score <- drop(crossprod(X, Y)) / n
  for (kind in c("mcp", "twin")) {
    g <- if (kind == "mcp") gammas[1] else multiples[1] * sqrt(log(p) / n)
    f <- suppressWarnings(if (kind == "mcp") sparsenal(x, y, penalty = "mcp", gamma = g) else sparsenal(x, y, penalty = "twin.b", tau = g))
    B <- as.matrix(f$beta) * s; size <- colSums(B != 0); K <- which(size > 0 & colSums(B[-d$S, , drop = FALSE] != 0) <= 20)
    K <- unique(K[round(seq(1, length(K), length.out = 8))])
    objective <- function(b, l) mean(Y^2) / 2 - sum(score * b) + sum(b * (G %*% b)) / 2 + sum(penalty_of[[kind]](abs(b), l, g))
    for (k in K) {
      l <- f$lambda[k]; from_fit <- descend(G, score, B[, k], kind, l, g); from_truth <- descend(G, score, d$beta * s, kind, l, g)
      rows[[length(rows) + 1L]] <- data.frame(pattern, n, rep, method = kind, fit = objective(B[, k], l), again = objective(from_fit, l), truth = objective(from_truth, l))
    }
  }
}
z <- do.call(rbind, rows)
stopifnot(max(abs(z$fit - z$again) / z$fit) < 1e-8)       # the fits are minima along each coordinate
z$lower <- (z$fit - z$truth) / z$fit > 1e-6
summary <- aggregate(lower ~ pattern + n + method, z, mean); summary$fits <- aggregate(lower ~ pattern + n + method, z, length)$lower
print(summary)
write_results(list(summary = summary, reps = 40L), "penalties", "minima", seed_info = "make_seed('penalties', 'minima', pattern, n, rep)")
