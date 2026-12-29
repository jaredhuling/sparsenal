# The points of the scaling benchmark (functions only). Sourced by scaling.R,
# which times every point over the tolerance ladders, and by defaults.R, which
# runs every package once at its default setting on the same points. Each
# element: list(key, axis, spec), named by the point; quick shrinks the grid.
# spec$comparator is the design's original comparator; spec$comparators, where
# set, is the benchmark comparator set of census/comp.R (bench_comps()), which the
# caller must have sourced (run.R does).
scaling_grid <- function(quick = FALSE) {
  base <- list(
    lasso_gaussian = list(penalty = "lasso", family = "gaussian", k = 20, rho = 0.5, snr = 3,
                          structure = "factor", comparator = "glmnet",
                          comparators = bench_comps("lasso", "gaussian")),
    lasso_binomial = list(penalty = "lasso", family = "binomial", k = 20, rho = 0.5, eta_sd = 2,
                          structure = "factor", comparator = "glmnet",
                          comparators = bench_comps("lasso", "binomial")),
    group_gaussian = list(penalty = "group", family = "gaussian", k = 20, group_size = 5, rho = 0.5,
                          snr = 3, structure = "orthonormal_groups", comparator = "grpreg",
                          comparators = bench_comps("group", "gaussian")),
    mcp_gaussian = list(penalty = "mcp", family = "gaussian", k = 20, rho = 0.5, snr = 3, gamma = 3,
                        structure = "factor", comparator = "ncvreg"),
    fused_signal = list(penalty = "fused", family = "gaussian", k = 20, structure = "signal",
                        comparator = "genlasso", comparators = bench_comps("fused", "gaussian")),
    fused_regression = list(penalty = "fusedreg", family = "gaussian", k = 20, rho = 0.5, snr = 3,
                            structure = "fused_regression", comparator = "genlasso",
                            comparators = bench_comps("fusedreg", "gaussian")),
    huber_lasso = list(penalty = "huber_lasso", family = "huber", k = 20, rho = 0.5, snr = 3,
                       contam = 0.1, shift = 10, kappa = 1.345, structure = "standardized",
                       comparator = "hqreg"))
  sizes <- if (quick) c(300, 1000) else c(1000, 3000, 10000, 30000)
  # n axis only: larger n at the base p (author request, 2026-11-18)
  big_n <- if (quick) NULL else c(1e5, 3e5)
  grid <- list()
  for (key in names(base)) {
    pts <- if (key == "fused_signal") {
      lens <- if (quick) c(1000, 3000) else c(sizes, 1e5)
      data.frame(axis = "n", n = lens, p = lens)
    } else if (key == "fused_regression") {
      # genlasso adds a ridge term when p > n, so only tall designs are compared.
      if (quick) data.frame(axis = c("n", "p"), n = c(1000, 1000), p = c(100, 300)) else
        rbind(data.frame(axis = "n", n = c(sizes, big_n), p = 500),
              data.frame(axis = "p", n = 3000, p = c(100, 300, 1000, 3000)))
    } else rbind(data.frame(axis = "n", n = c(sizes, big_n), p = sizes[1]),
                 data.frame(axis = "p", n = sizes[1], p = sizes))
    for (i in seq_len(nrow(pts))) {
      spec <- base[[key]]
      spec$n <- pts$n[i]; spec$p <- pts$p[i]; spec$nlambda <- if (quick) 10 else 50
      spec$ratio <- if (key == "fused_signal") 1e-3 else if (spec$n >= spec$p) 0.01 else 0.05
      spec$shape <- if (key == "fused_signal") "signal" else if (spec$n >= spec$p) "tall" else "wide"
      nm <- sprintf("%s_n%d_p%d", key, as.integer(spec$n), as.integer(spec$p))
      grid[[nm]] <- list(key = key, axis = pts$axis[i], spec = spec)
    }
  }
  # Smallest problems first, so that a long run reports the whole picture early.
  grid <- grid[order(vapply(grid, function(g) g$spec$n * if (g$key == "fused_signal") 1 else g$spec$p, 0))]
  grid
}
