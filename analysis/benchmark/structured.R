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
# line_cox and overlap_direct_cox: a Cox model with the same penalties, no tied times.
#
# Run from the package root, one process, one thread, no other heavy job. Every
# package gets the same data and the same 30 values of lambda, runs at its
# default settings, and is scored by the excess of its objective over the
# smallest objective found, relative to it. Median of 3 runs; one run when it
# exceeds 10 s. The overlapping group problems use five data sets, and the wide one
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
      sapply(lam, function(l) as.numeric(flsa::flsa(matrix(d$y, d$side), lambda2 = l)))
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
run_problem <- function(nm) {
  sets <- if (quick || !grepl("^overlap", nm)) 1L else if (nm == "overlap_direct_wide") 20L else 5L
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
if ("--overlap-n" %in% args) {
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
