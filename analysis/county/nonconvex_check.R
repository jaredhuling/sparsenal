# County study, nonconvex check: for generalized MCP and TWIN, the path
# solution at the thinning choice against a cold start (no path) at the same
# lambda (and tau), by objective value and by the package's own certificate.
#   Rscript analysis/county/nonconvex_check.R
# Run from the package root after run.R, under the memory guard. Writes
# results/county/nonconvex.rds. Each path is refit on the grid stored by run.R
# (the path is deterministic). Memory far below 1 GB.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages(library(sparsenal))
r <- read_results("county", "summary")
ddir <- file.path("vignettes", "articles", "data", "county")
d <- utils::read.csv(file.path(ddir, "county_change.csv"), colClasses = c(fips = "character"))
E <- utils::read.csv(file.path(ddir, "county_edges.csv"), colClasses = c(from = "character", to = "character"))
y <- d$change
D <- graph_diff_matrix(cbind(match(E$from, d$fips), match(E$to, d$fips)), nrow(d))
rows <- list()
for (m in c("genmcp", "twin")) {
  f <- r$fits[[m]]
  j <- f$index[["min"]]
  args <- list(NULL, y, penalty = f$penalty, D = D)
  if (!is.na(f$tau)) args$tau <- f$tau
  path <- suppressWarnings(do.call(sparsenal, c(args, list(lambda = f$lambda))))
  stopifnot(isTRUE(all.equal(as.numeric(as.matrix(path$beta)[, j]), r$theta[[m]])))
  cold <- suppressWarnings(do.call(sparsenal, c(args, list(lambda = f$lambda[j]))))
  dp <- sparsenal_diagnostics(path); dc <- sparsenal_diagnostics(cold)
  bp <- as.numeric(as.matrix(path$beta)[, j]); bc <- as.numeric(as.matrix(cold$beta)[, 1])
  rows[[m]] <- data.frame(method = m, lambda = f$lambda[j], tau = f$tau,
                          path_objective = dp$objective[j], cold_objective = dc$objective[1],
                          relative_gap = (dp$objective[j] - dc$objective[1]) / abs(dc$objective[1]),
                          path_certified = dp$certified[j], cold_certified = dc$certified[1],
                          path_residual = dp$residual[j], cold_residual = dc$residual[1],
                          max_abs_beta_diff = max(abs(bp - bc)))
}
out <- do.call(rbind, rows); rownames(out) <- NULL
# Generalized MCP objective written out, (1/2) ||y - b||^2 + sum_l n_X MCP(|(D b)_l|; lambda / n_X, gamma),
# with MCP(u; a, g) = a u - u^2 / (2 g) for u <= g a and g a^2 / 2 beyond (gamma = 3,
# the default) and n_X = 1 for denoising (x = NULL; the package's scaling since
# November 2026, which replaced n). Checked against the package's value at the
# path solution, then evaluated at b = y (no smoothing).
mcp <- function(u, a, g) ifelse(u <= g * a, a * u - u^2 / (2 * g), g * a^2 / 2)
gm_obj <- function(b, lam, g = 3, n_X = 1) {
  0.5 * sum((y - b)^2) + sum(n_X * mcp(abs(as.numeric(D %*% b)), lam / n_X, g))
}
k <- out$method == "genmcp"
out$formula_objective <- NA_real_; out$objective_at_y <- NA_real_
out$formula_objective[k] <- gm_obj(r$theta$genmcp, out$lambda[k])
out$objective_at_y[k] <- gm_obj(y, out$lambda[k])
stopifnot(abs(out$formula_objective[k] - out$path_objective[k]) < 1e-6 * out$path_objective[k])
print(out)
write_results(out, "county", "nonconvex")
