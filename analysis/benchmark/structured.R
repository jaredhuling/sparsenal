# Structured penalties: sparsenal against each package that fits the same
# penalized problem (fused lasso on a line, a grid, an image or a signal, trend
# filtering, overlapping groups), and the group MCP, the sparse group lasso and
# the lasso for Cox models.
#
#   Rscript analysis/benchmark/structured.R [problem ...]     (all by default)
#   Rscript analysis/benchmark/structured.R --merge
#   Rscript analysis/benchmark/structured.R --quick [problem ...]
#     5 values of lambda, one run, 20 s cap, output to output/structured-quick/
#   Rscript analysis/benchmark/structured.R --overlap-n <family> <n>
#   Rscript analysis/benchmark/structured.R --overlap-n --merge
#     the direct overlapping group lasso with p = 200 for one family (gaussian,
#     binomial or cox) and one n: sparsenal and vennLasso, three data sets, each
#     fit stopped after 900 s. Blocks go to output/overlap_n/, the merged table to
#     vignettes/articles/results/benchmark/overlap_n.rds.
#
#   Rscript analysis/benchmark/structured.R --fused-n <pattern> <n> <p> <package>
#   Rscript analysis/benchmark/structured.R --fused-n --merge
#     the fused lasso as the size grows, for the patterns in fused_patterns: one
#     package on one data set, stopped after 600 s. Blocks go to
#     output/fused_n/, the merged table to
#     vignettes/articles/results/benchmark/fused_n.rds. The list of runs:
#     Rscript analysis/benchmark/structured.R --fused-n --list
#
# line_cox and overlap_direct_cox: a Cox model with the same penalties, no tied times.
#
# Run from the package root, one process, one thread, no other heavy job. Every
# package gets the same data and the same 30 values of lambda, runs at its
# default settings, and is scored by the excess of its objective over the
# smallest objective found, relative to it. Median of 3 runs; one run when it
# exceeds 10 s. The image and the overlapping group problems use five data sets, and the wide one
# with the direct penalty 20, because its times depend on the data: the table has the median time
# over the data sets, its range (low, high) and the largest excess. A package is stopped after `cap` seconds (at its next interrupt
# check). Blocks go to analysis/benchmark/output/structured/, the merged table
# to vignettes/articles/results/benchmark/structured.rds.
#
# quadrupen: fused_lasso() keeps one neighbor per node when it converts an
# adjacency matrix (version 1.1-0, conn_from_adj()), so the grid is passed as
# the FusionGraph object the solver reads, with all neighbors. It then agrees
# with genlasso to 1e-9.
#
# The predictors of the overlapping group problems have mean zero and mean square
# one, so packages that can skip the standardization are told to do so.
#
# penalized: maxiter = 1e4, since its default limit stops before convergence.
# Group MCP: the columns of each group are orthogonal with mean square one, so
# that grpreg's rescaling within groups leaves the problem unchanged. Sparse
# group lasso: correlated columns with mean square one. Group MCP is not convex, so its excess can also be the
# distance between two local solutions. Cox: no tied times, and centered
# predictors with mean square one.
# Times are without Apple's Accelerate library, which only Macs have; accelerate.R measures the gain from it.
Sys.setenv(SPARSENAL_ACCELERATE = "0")
suppressPackageStartupMessages({ library(sparsenal); library(Matrix) })
source(file.path("analysis", "_common.R"))
args <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
out_dir <- file.path("analysis", "benchmark", "output", if (quick) "structured-quick" else "structured")
cap <- if (quick) 20 else 120; K <- if (quick) 5 else 30; runs <- if (quick) 1 else 3

grid_edges <- function(k) {
  id <- matrix(seq_len(k * k), k)
  rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
}
factor_x <- function(n, p, rho = 0.5) {
  x <- sqrt(1 - rho) * matrix(rnorm(n * p), n) + sqrt(rho) * rnorm(n)
  sweep(x, 2, colMeans(x))
}
steps20 <- function(p) rep(rnorm(20, sd = 0.6), length.out = 20)[cut(seq_len(p), 20, labels = FALSE)]
regress <- function(x, b, family) {
  eta <- drop(x %*% b); eta <- 1.7 * eta / sd(eta)
  if (family == "binomial") return(rbinom(nrow(x), 1, plogis(eta)))
  if (family == "cox") {                          # about three quarters of the times are events
    t0 <- rexp(nrow(x), exp(eta / 1.7)); cens <- rexp(nrow(x), 0.3)
    return(cbind(time = pmin(t0, cens), status = as.numeric(t0 <= cens)))
  }
  y <- eta + rnorm(nrow(x)); y - mean(y)
}
line <- function(n, p, family = "gaussian") {
  x <- factor_x(n, p)
  list(type = "fused", x = x, y = regress(x, steps20(p), family), D = fusion_matrix_1d(p), family = family,
       ratio = if (n >= p) 0.01 else 0.05)
}
# overlapping windows of 20 predictors, shared by half with each neighbor; three active
windows <- function(n, p, type, family = "gaussian") {
  x <- factor_x(n, p, 0)
  x <- sweep(x, 2, sqrt(colMeans(x^2)), "/")
  g <- lapply(seq(1, p - 19, by = 10), function(s) s:(s + 19))
  b <- numeric(p); act <- unique(unlist(g[c(1, 3, length(g) %/% 2)])); b[act] <- rnorm(length(act))
  list(type = type, x = x, y = regress(x, b, family), groups = g, family = family, ratio = if (n >= p) 0.01 else 0.1)
}
# disjoint groups of 10 columns with mean square one; five active groups
blocks10 <- function(n, p, type) {
  x <- factor_x(n, p, 0.3); id <- rep(seq_len(p / 10), each = 10)
  if (type == "sgl") x <- sweep(x, 2, sqrt(colMeans(x^2)), "/") else
    for (g in unique(id)) x[, id == g] <- qr.Q(qr(x[, id == g])) * sqrt(n)
  b <- numeric(p); on <- id %in% round(seq(1, p / 10, length.out = 5))
  b[on] <- rnorm(sum(on)) * if (type == "sgl") rbinom(sum(on), 1, 0.5) else 1
  list(type = type, x = x, y = regress(x, b, "gaussian"), id = id, family = "gaussian", ratio = if (n >= p) 0.01 else 0.1)
}
survival_times <- function(n, p) {
  x <- factor_x(n, p, 0.3); x <- sweep(x, 2, sqrt(colMeans(x^2)), "/")
  b <- numeric(p); b[round(seq(1, p, length.out = 10))] <- rep(c(0.5, -0.5), 5)
  t0 <- rexp(n, exp(drop(x %*% b))); cens <- rexp(n, 0.3)
  list(type = "cox", x = x, y = cbind(time = pmin(t0, cens), status = as.numeric(t0 <= cens)), family = "cox",
       ratio = if (n >= p) 0.01 else 0.1)
}
# ---- fused lasso patterns for --fused-n: 20 regions of equal coefficients (or means), about as large as each other ----
tree_edges <- function(p) cbind(2:p %/% 2, 2:p)                 # binary tree
map_edges <- function(p) {                                      # random locations, joined to their five nearest neighbors
  z <- matrix(runif(2 * p), p); z <- z[order(z[, 1]), ]
  nb <- t(vapply(seq_len(p), function(i) order((z[, 1] - z[i, 1])^2 + (z[, 2] - z[i, 2])^2)[2:6], numeric(5)))
  E <- cbind(rep(seq_len(p), 5), c(nb)); E <- unique(cbind(pmin(E[, 1], E[, 2]), pmax(E[, 1], E[, 2])))
  list(edges = E, place = z)
}
pattern <- function(kind, p) {
  if (kind == "line") return(list(region = cut(seq_len(p), 20, labels = FALSE)))
  if (kind == "tree") {                                         # the subtrees below 16 nodes, and the nodes above them
    top <- vapply(seq_len(p), function(i) { while (i > 31) i <- i %/% 2; if (i < 16) 17 else i - 15 }, 0)
    return(list(edges = tree_edges(p), region = top))
  }
  if (kind == "grid") {
    k <- round(sqrt(p)); stopifnot(k^2 == p); part <- function(m) cut(seq_len(k), m, labels = FALSE)
    return(list(edges = grid_edges(k), region = c(outer(part(4), part(5), function(i, j) (j - 1) * 4 + i))))
  }
  m <- map_edges(p); center <- m$place[sample(p, 20), ]
  list(edges = m$edges, region = max.col(-outer(m$place[, 1], center[, 1], "-")^2 - outer(m$place[, 2], center[, 2], "-")^2))
}
fused_regression <- function(kind, family) function(n, p) {
  x <- factor_x(n, p); g <- pattern(kind, p); b <- rnorm(20)[g$region]
  list(type = "fused", x = x, y = regress(x, b, family), D = if (kind == "line") fusion_matrix_1d(p) else graph_diff_matrix(g$edges, p),
       edges = g$edges, family = family, ratio = if (n >= p) 0.01 else 0.05)
}
size_n <- c(1e3, 3e3, 1e4, 3e4, 1e5, 3e5)
by_n <- function(n) data.frame(n = n, p = 400)
by_p <- data.frame(n = 3000, p = c(100, 900, 1600, 2500))
fused_patterns <- list(
  line   = list(label = "Line, linear", make = fused_regression("line", "gaussian"), sizes = rbind(by_n(size_n), by_p), use = c("genlasso", "fusednet")),
  tree   = list(label = "Tree, linear", make = fused_regression("tree", "gaussian"), sizes = rbind(by_n(size_n), by_p), use = "genlasso"),
  grid   = list(label = "Grid, linear", make = fused_regression("grid", "gaussian"), sizes = rbind(by_n(size_n), by_p), use = "genlasso"),
  map    = list(label = "Map, linear", make = fused_regression("map", "gaussian"), sizes = rbind(by_n(size_n), by_p), use = "genlasso"),
  line_logistic = list(label = "Line, logistic", make = fused_regression("line", "binomial"), sizes = rbind(by_n(size_n[1:5]), by_p), use = "fusednet"),
  grid_logistic = list(label = "Grid, logistic", make = fused_regression("grid", "binomial"), sizes = rbind(by_n(size_n[1:5]), by_p), use = character()),
  line_cox = list(label = "Line, Cox", make = fused_regression("line", "cox"), sizes = rbind(by_n(size_n[1:5]), by_p), use = "fusednet"),
  grid_cox = list(label = "Grid, Cox", make = fused_regression("grid", "cox"), sizes = rbind(by_n(size_n[1:5]), by_p), use = character()),
  signal = list(label = "Signal", sizes = data.frame(n = c(size_n, 1e6)), use = c("genlasso", "fusednet", "flsa"), make = function(n, p)
    list(type = "fused", signal = TRUE, y = 4 * steps20(n) + rnorm(n), D = fusion_matrix_1d(n), family = "gaussian", ratio = 1e-3)),
  image  = list(label = "Image", sizes = data.frame(n = c(20, 30, 50, 70, 100, 200, 300)^2), use = c("genlasso", "flsa"), make = function(n, p) {
    k <- round(sqrt(n))
    list(type = "fused", side = k, y = as.numeric(outer(1:k, 1:k, function(i, j) 1.5 * (i > 0.5 * k) + (j > 0.62 * k))) + rnorm(n),
         D = graph_diff_matrix(grid_edges(k), n), family = "gaussian", ratio = 1e-3) }),
  trend  = list(label = "Linear trend", sizes = data.frame(n = c(300, 1e3, 3e3, 1e4)), use = "genlasso", make = function(n, p)
    list(type = "fused", trend = TRUE, y = 2 * sin(seq_len(n) * 11 / n) + rnorm(n, sd = 0.5), D = trendfilter_matrix(n, 2), family = "gaussian",
         ratio = 1e-3)))
for (k in names(fused_patterns)) if (is.null(fused_patterns[[k]]$sizes$p)) fused_patterns[[k]]$sizes$p <- fused_patterns[[k]]$sizes$n

problems <- list(
  line_tall     = list(label = "Fused lasso on a line", size = "n = 3,000, p = 500", make = function() line(3000, 500)),
  line_wide     = list(label = "Fused lasso on a line", size = "n = 200, p = 1,000", make = function() line(200, 1000)),
  line_logistic = list(label = "Logistic fused lasso on a line", size = "n = 1,000, p = 300",
                       make = function() line(1000, 300, "binomial")),
  grid          = list(label = "Fused lasso on a grid", size = "n = 1,200, p = 400", make = function() {
    x <- factor_x(1200, 400); b <- as.numeric(outer(1:20, 1:20, function(i, j) (i > 10) + (j > 12)))
    list(type = "fused", x = x, y = regress(x, b, "gaussian"), D = graph_diff_matrix(grid_edges(20), 400), edges = grid_edges(20),
         family = "gaussian", ratio = 0.01) }),
  image         = list(label = "Fused lasso for an image", size = "50 by 50", make = function()
    list(type = "fused", side = 50, y = as.numeric(outer(1:50, 1:50, function(i, j) 1.5 * (i > 25) + (j > 31))) + rnorm(2500),
         D = graph_diff_matrix(grid_edges(50), 2500), family = "gaussian", ratio = 1e-3)),
  signal        = list(label = "Fused lasso for a signal", size = "length 100,000", make = function() {
    p <- 1e5
    list(type = "fused", signal = TRUE, y = 4 * steps20(p) + rnorm(p), D = fusion_matrix_1d(p), family = "gaussian", ratio = 1e-3) }),
  trend         = list(label = "Linear trend filtering", size = "length 1,000", make = function()
    list(type = "fused", trend = TRUE, y = 2 * sin(1:1000 / 90) + rnorm(1000, sd = 0.5), D = trendfilter_matrix(1000, 2), family = "gaussian",
         ratio = 1e-3)),
  overlap_direct_tall = list(label = "Overlapping group lasso, direct", size = "n = 5,000, p = 200",
                             make = function() windows(5000, 200, "direct")),
  overlap_direct_wide = list(label = "Overlapping group lasso, direct", size = "n = 200, p = 2,000",
                             make = function() windows(200, 2000, "direct")),
  overlap_latent_tall = list(label = "Overlapping group lasso, latent", size = "n = 5,000, p = 200",
                             make = function() windows(5000, 200, "latent")),
  overlap_latent_wide = list(label = "Overlapping group lasso, latent", size = "n = 200, p = 2,000",
                             make = function() windows(200, 2000, "latent")),
  overlap_direct_logistic = list(label = "Logistic overlapping group lasso, direct", size = "n = 5,000, p = 200",
                                 make = function() windows(5000, 200, "direct", "binomial")),
  overlap_latent_logistic = list(label = "Logistic overlapping group lasso, latent", size = "n = 5,000, p = 200",
                                 make = function() windows(5000, 200, "latent", "binomial")),
  line_cox = list(label = "Cox fused lasso on a line", size = "n = 1,000, p = 300", make = function() line(1000, 300, "cox")),
  overlap_direct_cox = list(label = "Cox overlapping group lasso, direct", size = "n = 1,000, p = 200",
                            make = function() windows(1000, 200, "direct", "cox")),
  line_logistic_small = list(label = "Logistic fused lasso on a line", size = "n = 300, p = 50",
                             make = function() line(300, 50, "binomial")),
  groupmcp_tall = list(label = "Group MCP", size = "n = 2,000, p = 500", make = function() blocks10(2000, 500, "groupmcp")),
  groupmcp_wide = list(label = "Group MCP", size = "n = 300, p = 2,000", make = function() blocks10(300, 2000, "groupmcp")),
  sgl_tall      = list(label = "Sparse group lasso", size = "n = 2,000, p = 500", make = function() blocks10(2000, 500, "sgl")),
  sgl_wide      = list(label = "Sparse group lasso", size = "n = 300, p = 2,000", make = function() blocks10(300, 2000, "sgl")),
  cox_tall      = list(label = "Lasso for a Cox model", size = "n = 2,000, p = 500", make = function() survival_times(2000, 500)),
  cox_wide      = list(label = "Lasso for a Cox model", size = "n = 300, p = 2,000", make = function() survival_times(300, 2000)))

# ---- solvers: fit(d, lam) returns list(beta, a0) (gamma for the latent form), one column per lambda ----
fusion_graph <- function(E, p) {
  nb <- unname(split(c(E[, 2], E[, 1]), factor(c(E[, 1], E[, 2]), seq_len(p))))
  structure(list(conn = lapply(nb, as.integer), weight = lapply(nb, function(v) rep(1, length(v)))), class = "FusionGraph")
}
zero <- function(lam) numeric(length(lam))
fused <- function(d) d$type == "fused"; gaus <- function(d) d$family == "gaussian"
on_line <- function(d) fused(d) && !is.null(d$x) && is.null(d$edges)
latent_z <- function(d) list(Z = d$x[, unlist(d$groups)], id = rep(seq_along(d$groups), lengths(d$groups)))
solvers <- list(
  sparsenal = list(can = function(d) TRUE, fit = function(d, lam) {
    f <- switch(d$type,
      fused = if (is.null(d$x)) sparsenal(NULL, d$y, penalty = "genlasso", D = d$D, lambda = lam) else
        sparsenal(d$x, d$y, family = d$family, penalty = "genlasso", D = d$D, lambda = lam),
      direct = { o <- overlap_group_matrix(d$groups, ncol(d$x))
        sparsenal(d$x, d$y, family = d$family, penalty = "groupfused", D = o$D, d.groups = o$d.groups, lambda = lam) },
      latent = sparsenal(d$x, d$y, family = d$family, penalty = "group", groups = d$groups, lambda = lam),
      groupmcp = sparsenal(d$x, d$y, penalty = "groupmcp", groups = d$id, gamma = 3, lambda = lam),
      sgl = sparsenal(d$x, d$y, penalty = "sgl", groups = d$id, alpha = 0.5, lambda = lam),
      cox = sparsenal(d$x, d$y, family = "cox", lambda = lam))
    list(beta = as.matrix(if (d$type == "latent") f$gamma else f$beta), a0 = if (is.null(f$a0)) zero(lam) else as.numeric(f$a0)) }),
  genlasso = list(can = function(d) fused(d) && gaus(d), fit = function(d, lam) {
    lo <- min(lam); most <- 1e6
    g <- if (isTRUE(d$trend)) genlasso::trendfilter(d$y, ord = 1, minlam = lo, maxsteps = most) else
      if (!is.null(d$side)) genlasso::fusedlasso2d(matrix(d$y, d$side), minlam = lo, maxsteps = most) else
      if (is.null(d$x)) genlasso::fusedlasso1d(d$y, minlam = lo, maxsteps = most) else
      if (is.null(d$edges)) genlasso::fusedlasso1d(d$y, X = d$x, minlam = lo, maxsteps = most) else
        genlasso::fusedlasso(d$y, d$x, D = d$D, minlam = lo, maxsteps = most)
    list(beta = coef(g, lambda = lam)$beta, a0 = zero(lam)) }),
  fusednet = list(can = function(d) on_line(d) || isTRUE(d$signal), fit = function(d, lam) {
    if (is.null(d$x)) return(list(beta = sapply(lam, function(l) fusednet::flsa(d$y, 0, l)), a0 = zero(lam)))
    f <- fusednet::fusednet(d$x, d$y, family = d$family, lambda1 = zero(lam), lambda2 = lam / nrow(d$x),
                            intercept = !gaus(d), early.stop = FALSE)
    list(beta = as.matrix(f$beta), a0 = if (d$family == "cox") zero(lam) else as.numeric(f$a0)) }),
  penalized = list(can = function(d) on_line(d) && d$family == "binomial" && ncol(d$x) <= 50, fit = function(d, lam) {
    f <- lapply(lam, function(l) penalized::penalized(d$y, penalized = d$x, lambda1 = 0, lambda2 = l, fusedl = TRUE,
                                                      model = "logistic", maxiter = 1e4, trace = FALSE))
    list(beta = sapply(f, function(m) penalized::coefficients(m, "penalized")),
         a0 = vapply(f, function(m) as.numeric(penalized::coefficients(m, "unpenalized")), 0)) }),
  grpreg = list(can = function(d) d$type == "groupmcp", fit = function(d, lam) {
    b <- grpreg::grpreg(d$x, d$y, group = d$id, penalty = "grMCP", gamma = 3, lambda = lam)$beta
    list(beta = b[-1, , drop = FALSE], a0 = b[1, ]) }),
  glmnet = list(can = function(d) d$type == "cox", fit = function(d, lam)
    list(beta = as.matrix(glmnet::glmnet(d$x, d$y, family = "cox", lambda = lam)$beta), a0 = zero(lam))),
  ncvreg = list(can = function(d) d$type == "cox", fit = function(d, lam)
    list(beta = as.matrix(ncvreg::ncvsurv(d$x, d$y, penalty = "lasso", lambda = lam)$beta), a0 = zero(lam))),
  quadrupen = list(can = function(d) fused(d) && !is.null(d$x) && gaus(d), fit = function(d, lam) {
    g <- if (!is.null(d$edges)) fusion_graph(d$edges, ncol(d$x))
    list(beta = sapply(lam, function(l) as.numeric(quadrupen::fused_lasso(d$x, d$y, lambda1 = 1e-10, lambda2 = l, struct = g,
      intercept = FALSE, normalize = FALSE, maxfeat = ncol(d$x))$coefficients)), a0 = zero(lam)) }),
  flsa = list(can = function(d) !is.null(d$side) || isTRUE(d$signal), fit = function(d, lam) {
    b <- if (isTRUE(d$signal)) t(flsa::flsa(d$y, lambda2 = sort(lam)))[, rank(lam)] else
      t(matrix(flsa::flsa(matrix(d$y, d$side), lambda2 = sort(lam)), length(lam)))[, rank(lam)]   # one call for all lambdas
    list(beta = b, a0 = zero(lam)) }),
  vennLasso = list(can = function(d) d$type == "direct", fit = function(d, lam) {
    if (d$family == "cox") {
      b <- as.matrix(vennLasso::oglasso(d$x, d$y[, 1], delta = d$y[, 2], group = d$groups, family = "coxph", lambda = lam / nrow(d$x),
                                        intercept = FALSE, standardize = FALSE)$beta)
      return(list(beta = b[(nrow(b) - ncol(d$x) + 1):nrow(b), , drop = FALSE], a0 = zero(lam)))
    }
    b <- as.matrix(vennLasso::oglasso(d$x, d$y, group = d$groups, family = d$family, lambda = lam / nrow(d$x), intercept = !gaus(d),
                                      standardize = FALSE)$beta)
    list(beta = b[-1, , drop = FALSE], a0 = b[1, ]) }),
  gglasso = list(can = function(d) d$type == "latent", fit = function(d, lam) {
    z <- latent_z(d); f <- if (gaus(d)) gglasso::gglasso(z$Z, d$y, group = z$id, loss = "ls", lambda = lam) else
      gglasso::gglasso(z$Z, 2 * d$y - 1, group = z$id, loss = "logit", lambda = lam)
    list(beta = as.matrix(f$beta), a0 = as.numeric(f$b0)) }),
  sparsegl = list(can = function(d) d$type %in% c("latent", "sgl"), fit = function(d, lam) {
    if (d$type == "sgl") {
      f <- sparsegl::sparsegl(d$x, d$y, group = d$id, lambda = lam, asparse = 0.5, standardize = FALSE)
      return(list(beta = as.matrix(f$beta), a0 = as.numeric(f$b0)))
    }
    z <- latent_z(d); f <- sparsegl::sparsegl(z$Z, d$y, group = z$id, family = d$family, lambda = lam, asparse = 0, standardize = FALSE)
    list(beta = as.matrix(f$beta), a0 = as.numeric(f$b0)) }),
  adelie = list(can = function(d) d$type %in% c("latent", "cox"), fit = function(d, lam) {
    if (d$type == "cox") {
      f <- adelie::grpnet(d$x, adelie::glm.cox(stop = d$y[, 1], status = d$y[, 2]), lambda = lam, standardize = FALSE,
                          early_exit = FALSE, progress_bar = FALSE)
      return(list(beta = t(as.matrix(coef(f)$betas)), a0 = zero(lam)))
    }
    z <- latent_z(d)
    f <- adelie::grpnet(z$Z, if (gaus(d)) adelie::glm.gaussian(d$y) else adelie::glm.binomial(d$y), groups = which(!duplicated(z$id)), lambda = lam, standardize = FALSE,
                        early_exit = FALSE, progress_bar = FALSE)
    co <- coef(f); list(beta = t(as.matrix(co$betas)), a0 = as.numeric(co$intercepts)) }))

# ---- objectives ----
norms <- function(v, id) sqrt(as.numeric(rowsum(v^2, id, reorder = TRUE)))
mcp <- function(z, l, gamma = 3) ifelse(z <= gamma * l, l * z - z^2 / (2 * gamma), gamma * l^2 / 2)
cox_loss <- function(y, e) {                 # negative log partial likelihood without ties
  o <- order(y[, 1], decreasing = TRUE); m <- max(e)
  -sum(y[o, 2] * (e[o] - m - log(cumsum(exp(e[o] - m)))))
}
other_objective <- function(d, l, b, a0) {   # losses divided by n
  e <- drop(d$x %*% b)
  if (d$type == "cox") return(cox_loss(d$y, e) / nrow(d$x) + l * sum(abs(b)))
  z <- norms(b, d$id); w <- sqrt(tabulate(d$id))
  sum((d$y - a0 - e)^2) / (2 * nrow(d$x)) +
    if (d$type == "sgl") l * (0.5 * sum(abs(b)) + 0.5 * sum(w * z)) else sum(mcp(z, l * w))
}
objective <- function(d, lam, f) {
  if (d$type %in% c("groupmcp", "sgl", "cox"))
    return(vapply(seq_along(lam), function(j) other_objective(d, lam[j], as.numeric(f$beta[, j]), f$a0[j]), 0))
  if (d$type != "fused") { id <- rep(seq_along(d$groups), lengths(d$groups)); w <- sqrt(lengths(d$groups)); idx <- unlist(d$groups) }
  vapply(seq_along(lam), function(j) {
    b <- as.numeric(f$beta[, j])
    e <- if (is.null(d$x)) b else drop((if (d$type == "latent") d$x[, idx] else d$x) %*% b) + f$a0[j]
    loss <- if (d$family == "cox") cox_loss(d$y, e) else if (d$family == "binomial") sum(pmax(e, 0) + log1p(exp(-abs(e))) - d$y * e) else sum((d$y - e)^2) / 2
    if (d$type == "latent") return(loss / nrow(d$x) + lam[j] * sum(w * norms(b, id)))
    loss + lam[j] * (if (d$type == "direct") sum(w * norms(b[idx], id)) else sum(abs(as.numeric(d$D %*% b))))
  }, 0)
}
lambda_grid <- function(d) {
  fit <- function(r) switch(d$type,
    fused = if (is.null(d$x)) sparsenal(NULL, d$y, penalty = "genlasso", D = d$D, nlambda = 2, lambda.min.ratio = r) else
      sparsenal(d$x, d$y, family = d$family, penalty = "genlasso", D = d$D, nlambda = 2, lambda.min.ratio = r),
    direct = { o <- overlap_group_matrix(d$groups, ncol(d$x))
      sparsenal(d$x, d$y, family = d$family, penalty = "groupfused", D = o$D, d.groups = o$d.groups, nlambda = 2, lambda.min.ratio = r) },
    latent = sparsenal(d$x, d$y, family = d$family, penalty = "group", groups = d$groups, nlambda = 2, lambda.min.ratio = r),
    groupmcp = sparsenal(d$x, d$y, penalty = "groupmcp", groups = d$id, gamma = 3, nlambda = 2, lambda.min.ratio = r),
    sgl = sparsenal(d$x, d$y, penalty = "sgl", groups = d$id, alpha = 0.5, nlambda = 2, lambda.min.ratio = r),
    cox = sparsenal(d$x, d$y, family = "cox", nlambda = 2, lambda.min.ratio = r))
  exp(seq(0, log(d$ratio), length.out = K)) * fit(0.5)$lambda[1]
}
timed <- function(f) {
  s <- numeric(0); v <- NULL
  for (i in seq_len(runs)) {
    gc(FALSE)
    t <- system.time(v <- tryCatch({ setTimeLimit(elapsed = cap, transient = TRUE); f() },
                                   error = function(e) structure(list(msg = conditionMessage(e)), class = "failed")))[[3]]
    setTimeLimit(); s <- c(s, t)
    if (inherits(v, "failed") || t > 10) break
  }
  list(seconds = median(s), value = v)
}
compare_packages <- function(d, use) {
  lam <- lambda_grid(d)
  # load the packages first
  invisible(suppressWarnings(lapply(use, function(s) try(solvers[[s]]$fit(d, lam[1:2]), silent = TRUE))))
  res <- lapply(use, function(s) timed(function() suppressWarnings(solvers[[s]]$fit(d, lam))))
  obj <- lapply(res, function(r) if (inherits(r$value, "failed")) rep(NA_real_, K) else objective(d, lam, r$value))
  best <- do.call(pmin, c(obj, na.rm = TRUE))
  data.frame(solver = use, seconds = vapply(res, `[[`, 0, "seconds"), excess = vapply(obj, function(o) max((o - best) / best), 0),
    finished = !vapply(res, function(r) inherits(r$value, "failed"), TRUE),
    message = vapply(res, function(r) if (inherits(r$value, "failed")) r$value$msg else "", ""))
}
run_set <- function(nm, set) {
  set.seed(if (set == 1L) make_seed("structured", nm) else make_seed("structured", nm, set))
  d <- problems[[nm]]$make()
  use <- names(solvers)[vapply(solvers, function(s) isTRUE(s$can(d)), TRUE)]
  if (nm == "trend") use <- setdiff(use, "flsa")
  compare_packages(d, use)
}
run_overlap_n <- function(family, n, dir, sets = 3L) {
  tab <- do.call(rbind, lapply(seq_len(sets), function(set) {
    set.seed(make_seed("overlap_n", family, n, set))
    r <- compare_packages(windows(n, 200, "direct", family), c("sparsenal", "vennLasso"))
    data.frame(family = family, n = n, p = 200, set = set, r[c("solver", "seconds", "excess", "finished")],
               version = vapply(r$solver, function(s) as.character(utils::packageVersion(s)), ""), row.names = NULL)
  }))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(tab, file.path(dir, sprintf("%s_%d.rds", family, as.integer(n))))
  print(tab, digits = 3)
}
run_fused_n <- function(kind, n, p, solver, dir) {
  file <- file.path(dir, sprintf("%s_%d_%d__%s.rds", kind, as.integer(n), as.integer(p), solver))
  set.seed(make_seed("fused_n", kind, n, p)); d <- fused_patterns[[kind]]$make(n, p); lam <- lambda_grid(d)
  row <- data.frame(pattern = kind, label = fused_patterns[[kind]]$label, n = n, p = p, solver = solver, seconds = NA_real_, finished = FALSE,
                    message = "stopped", version = as.character(utils::packageVersion(solver)))
  dir.create(dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(list(row = row, objective = rep(NA_real_, K)), file)          # stays when the process is stopped from outside
  fit <- function() suppressWarnings(solvers[[solver]]$fit(d, lam))
  small <- d; if (!is.null(d$x)) { i <- seq_len(min(n, 500)); small$x <- d$x[i, ]; small$y <- if (is.matrix(d$y)) d$y[i, ] else d$y[i] }
  if (!is.null(d$x)) try(suppressWarnings(solvers[[solver]]$fit(small, lam[1:2])), silent = TRUE) else loadNamespace(solver)   # load the package first
  r <- timed(fit); ok <- !inherits(r$value, "failed")
  row$seconds <- r$seconds; row$finished <- ok; row$message <- if (ok) "" else r$value$msg
  saveRDS(list(row = row, objective = if (ok) objective(d, lam, r$value) else rep(NA_real_, K)), file)
  print(row, digits = 3)
}
run_problem <- function(nm) {
  sets <- if (quick || !grepl("^overlap|^image", nm)) 1L else if (nm == "overlap_direct_wide") 20L else 5L
  each <- do.call(rbind, lapply(seq_len(sets), function(i) run_set(nm, i)))
  use <- unique(each$solver)
  over <- function(v, f) vapply(use, function(s) f(each[[v]][each$solver == s]), each[[v]][1])
  tab <- data.frame(problem = nm, label = problems[[nm]]$label, size = problems[[nm]]$size, solver = use,
    seconds = over("seconds", median), excess = over("excess", max), finished = over("finished", all),
    message = over("message", function(m) m[which.max(nzchar(m))]),
    version = vapply(use, function(s) as.character(utils::packageVersion(s)), ""),
    low = over("seconds", min), high = over("seconds", max), sets = sets, row.names = NULL)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  saveRDS(tab, file.path(out_dir, paste0(nm, ".rds")))
  print(tab[, c("problem", "solver", "seconds", "low", "high", "excess", "finished", "message")], digits = 3)
}
if ("--fused-n" %in% args) {
  dir <- file.path("analysis", "benchmark", "output", "fused_n"); cap <- 600
  if ("--list" %in% args) {
    for (k in names(fused_patterns)) for (i in seq_len(nrow(fused_patterns[[k]]$sizes))) for (s in c("sparsenal", fused_patterns[[k]]$use))
      cat(k, format(as.numeric(fused_patterns[[k]]$sizes[i, c("n", "p")]), scientific = FALSE, trim = TRUE), s, "\n")
  } else if ("--merge" %in% args) {
    z <- lapply(list.files(dir, "[.]rds$", full.names = TRUE), readRDS)
    tab <- do.call(rbind, lapply(z, `[[`, "row")); at <- paste(tab$pattern, tab$n, tab$p)
    tab$excess <- NA_real_                                       # over the smallest objective at each lambda, relative to it
    for (a in unique(at)) { i <- which(at == a); best <- do.call(pmin, c(lapply(z[i], `[[`, "objective"), na.rm = TRUE))
      tab$excess[i] <- vapply(z[i], function(b) max((b$objective - best) / best), 0) }
    tab <- tab[order(match(tab$pattern, names(fused_patterns)), tab$n, tab$p, tab$solver), ]; rownames(tab) <- NULL
    write_results(list(table = tab, lambdas = K, cap = cap), "benchmark", "fused_n")
    print(tab[c("pattern", "n", "p", "solver", "seconds", "excess", "finished")], digits = 3)
  } else {
    a <- args[args != "--fused-n"]; run_fused_n(match.arg(a[1], names(fused_patterns)), as.numeric(a[2]), as.numeric(a[3]), a[4], dir)
  }
} else if ("--overlap-n" %in% args) {
  dir <- file.path("analysis", "benchmark", "output", "overlap_n")
  if ("--merge" %in% args) {
    tab <- do.call(rbind, lapply(list.files(dir, "[.]rds$", full.names = TRUE), readRDS))
    tab <- tab[order(match(tab$family, c("gaussian", "binomial", "cox")), tab$n, tab$set, tab$solver), ]
    rownames(tab) <- NULL
    write_results(list(table = tab, lambdas = K, cap = 900), "benchmark", "overlap_n")
    print(aggregate(seconds ~ solver + n + family, tab, median))
  } else {
    a <- setdiff(args, "--overlap-n"); cap <- 900
    run_overlap_n(match.arg(a[1], c("gaussian", "binomial", "cox")), as.numeric(a[2]), dir)
  }
} else if ("--merge" %in% args) {
  # A problem without a block keeps its rows of the stored table.
  file <- file.path("vignettes", "articles", "results", "benchmark", "structured.rds")
  old <- if (file.exists(file)) readRDS(file)$table
  if (!is.null(old) && is.null(old$sets)) old <- transform(old, low = seconds, high = seconds, sets = 1L)
  tab <- do.call(rbind, lapply(names(problems), function(nm) {
    block <- file.path(out_dir, paste0(nm, ".rds"))
    if (file.exists(block)) readRDS(block) else old[old$problem == nm, ]
  }))
  saveRDS(list(table = tab, lambdas = K, cap = cap, date = format(Sys.Date())), file)
} else {
  chosen <- setdiff(args, "--quick")
  for (nm in if (length(chosen)) chosen else names(problems)) run_problem(nm)
}
