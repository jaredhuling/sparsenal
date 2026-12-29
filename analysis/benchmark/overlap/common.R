# Shared helpers: designs, the two objectives, scoring and solver
# wrappers. Functions only; no side effects at load (except loading packages).
#
# Every solver receives the same preprocessed data: Xs = columns centered and
# divided by their root mean square (divisor n), yc = y - mean(y) (Gaussian).
# On these data sparsenal's standardization is the identity, every intercept
# is zero at the optimum, and each package's own scaling options can be
# switched off, so that all packages minimize one objective per form:
#
#   direct:  F_d(b0, b) = 1/2 ||yc - b0 - Xs b||^2 + lam sum_g w_g ||b_{G_g}||
#            (sparsenal "groupfused" lambda; vennLasso oglasso lambda = lam / n)
#   latent:  F_l(a0, gamma) = 1/(2n) ||yc - a0 - Z gamma||^2 + lam sum_g w_g ||gamma_g||
#            Z = Xs[, colmap] (one copy of each column per group containing it)
#   latent binomial: (1/n) sum [log(1 + e^eta) - y eta] + lam sum_g w_g ||gamma_g||
# with w_g = sqrt(|G_g|) throughout (the default of every package used).

# Times are without Apple's Accelerate library, which only Macs have; accelerate.R measures the gain from it.
Sys.setenv(SPARSENAL_ACCELERATE = "0")
suppressPackageStartupMessages({
  library(sparsenal); library(Matrix)
})

# Run from the package root. Outputs (gitignored) under
# analysis/benchmark/output/overlap/<design>_<family>/ (OVERLAP_OUT overrides);
# make_seed() from analysis/_common.R (the designs are
# reproduced exactly). The diabetes designs need the lars package (data only).
OVL_OUT <- Sys.getenv("OVERLAP_OUT", file.path("analysis", "benchmark", "output", "overlap"))
source(file.path("analysis", "_common.R"))

exact_std <- function(x) {
  x <- sweep(x, 2, colMeans(x), "-")
  sweep(x, 2, sqrt(colMeans(x^2)), "/")
}
win_groups <- function(p, size, step) lapply(seq(1, p - size + 1, by = step), function(s) s:(s + size - 1))

## ------------------------------------------------------------- designs
# spec: name, n, p, groups (function of p and a seed), family.
design_specs <- list(
  diab_anc  = list(kind = "diabetes", groupset = "ancestor"),
  diab_desc = list(kind = "diabetes", groupset = "descendant"),
  venn      = list(kind = "venn", n = 1000, p = 50),
  tall_win  = list(kind = "sim", n = 10000, p = 200, gfun = function(p) win_groups(p, 10, 5)),
  wide_win  = list(kind = "sim", n = 200, p = 2000, gfun = function(p) win_groups(p, 20, 10)),
  nested    = list(kind = "sim", n = 1000, p = 60, gfun = function(p) lapply(1:p, function(j) j:p)),
  random    = list(kind = "sim", n = 500, p = 200, gfun = function(p) {
                 set.seed(make_seed("t27", "random-groups"))
                 lapply(1:200, function(g) sort(sample(p, sample(5:15, 1)))) }),
  large_win = list(kind = "sim", n = 20000, p = 1000, gfun = function(p) win_groups(p, 10, 5)),
  # latent designs
  tall_big  = list(kind = "sim", n = 50000, p = 500, gfun = function(p) win_groups(p, 10, 5)),
  wide_big  = list(kind = "sim", n = 500, p = 10000, gfun = function(p) win_groups(p, 20, 10))
)

make_data <- function(name, family = "gaussian", spec = design_specs[[name]]) {
  if (spec$kind == "diabetes") {
    data(diabetes, package = "lars", envir = environment())
    X0 <- unclass(diabetes$x); y <- as.numeric(diabetes$y); q <- ncol(X0)
    X0 <- exact_std(X0)                      # main effects scaled before products
    pr <- t(utils::combn(q, 2))
    XI <- sapply(seq_len(nrow(pr)), function(r) X0[, pr[r, 1]] * X0[, pr[r, 2]])
    x <- cbind(X0, XI); p <- ncol(x); main <- 1:q; inter <- q + seq_len(nrow(pr))
    G <- if (spec$groupset == "descendant")
      c(lapply(main, function(j) c(j, inter[pr[, 1] == j | pr[, 2] == j])), as.list(inter)) else
      c(as.list(main), lapply(seq_along(inter), function(r) c(pr[r, 1], pr[r, 2], inter[r])))
    if (family == "binomial") stop("diabetes design is Gaussian only")
  } else if (spec$kind == "venn") {
    set.seed(make_seed("t27", "venn", family))
    n <- spec$n; p <- spec$p
    tb <- c(rep(0, 2), 1, -1, rep(0, 8), 0.5, -0.5, 1, rep(0, 35))
    x <- matrix(stats::rnorm(n * p), n, p)
    eta <- drop(x %*% tb)
    y <- if (family == "gaussian") stats::rnorm(n, sd = 3) + eta else
      stats::rbinom(n, 1, stats::plogis(eta))
    G <- c(list(c(1, 2), c(2, 3), c(3, 4, 5), 5:10, 6:12, 7:15), lapply(16:50, function(j) j))
  } else {
    set.seed(make_seed("t27", name, family))
    n <- spec$n; p <- spec$p
    G <- spec$gfun(p)
    b <- numeric(p)
    act <- if (name == "nested") 1:8 else unique(unlist(G[c(1, 3, length(G) %/% 2)]))
    b[act] <- stats::rnorm(length(act))
    x <- matrix(stats::rnorm(n * p), n, p)
    eta <- drop(x %*% b)
    y <- if (family == "gaussian") eta + stats::rnorm(n, sd = 2) else {
      eta <- eta * 2 / stats::sd(eta); stats::rbinom(n, 1, stats::plogis(eta)) }
  }
  G <- lapply(G, as.integer)
  Xs <- exact_std(x)
  yy <- if (family == "gaussian") y - mean(y) else y
  og <- overlap_group_matrix(G, ncol(Xs))
  colmap <- unlist(G); gid <- rep(seq_along(G), lengths(G))
  list(name = name, family = family, x = Xs, y = yy, n = nrow(Xs), p = ncol(Xs), G = G,
       w = sqrt(lengths(G)), D = og$D, dg = og$d.groups, colmap = colmap, gid = gid,
       Z = Xs[, colmap, drop = FALSE])
}

## ---------------------------------------------------------- objectives
gnorms <- function(v, id) sqrt(as.numeric(rowsum(v^2, id, reorder = TRUE)))

# Direct: objective, and sparsenal's relative duality gap without a dual hint
# (the dual is completed from the residual; .genlasso_gap_point), so every
# solver is certified by the same computation. b0 enters the objective as
# n b0^2 / 2 (columns of Xs have mean zero), which is added to the bound.
direct_setup <- function(d) sparsenal:::.genlasso_gap_setup(d$x, d$y, d$D, 0,
  grp = list(id = as.integer(d$dg), w = d$w))
score_direct <- function(d, st, lam, cf, gap = FALSE) {
  L <- length(lam); out <- matrix(NA_real_, L, 2, dimnames = list(NULL, c("objective", "gap")))
  for (j in seq_len(min(L, ncol(cf$beta)))) {
    b <- as.numeric(cf$beta[, j]); b0 <- cf$a0[j]
    if (!all(is.finite(b))) next
    r <- d$y - b0 - drop(d$x %*% b)
    F <- 0.5 * sum(r^2) + lam[j] * sum(d$w * gnorms(as.numeric(d$D %*% b), d$dg))
    g <- if (gap) {
      gp <- sparsenal:::.genlasso_gap_point(st, lam[j], b)
      (gp$bound + 0.5 * d$n * b0^2) / F
    } else NA_real_
    out[j, ] <- c(F, g)
  }
  out
}

# Latent: objective and the group lasso KKT residual of the expanded problem,
# with A = Z / sqrt(n) (as analysis/benchmark/helpers.R for the group lasso):
#   max|g - prox(g - grad)| / (1 + max|g| + max|A'b|)
.gprox <- function(v, id, t) {
  nr <- gnorms(v, id)[id]
  v * pmax(1 - t[id] / pmax(nr, .Machine$double.xmin), 0)
}
latent_scale <- function(d) {
  if (d$family == "gaussian") max(abs(crossprod(d$Z, d$y))) / d$n else NA_real_
}
score_latent <- function(d, lam, cf, Atb = latent_scale(d)) {
  L <- length(lam); out <- matrix(NA_real_, L, 2, dimnames = list(NULL, c("objective", "kkt")))
  for (j in seq_len(min(L, ncol(cf$gamma)))) {
    gm <- as.numeric(cf$gamma[, j]); a0 <- cf$a0[j]
    if (!all(is.finite(gm))) next
    eta <- a0 + drop(d$Z %*% gm)
    pen <- lam[j] * sum(d$w * gnorms(gm, d$gid))
    if (d$family == "gaussian") {
      r <- eta - d$y
      F <- 0.5 * sum(r^2) / d$n + pen
      grad <- drop(crossprod(d$Z, r)) / d$n
      kkt <- max(max(abs(gm - .gprox(gm - grad, d$gid, lam[j] * d$w))), abs(mean(r))) /
        (1 + max(abs(gm)) + Atb)
    } else {
      mu <- stats::plogis(eta)
      F <- mean(pmax(eta, 0) + log1p(exp(-abs(eta))) - d$y * eta) + pen
      sc <- mu - d$y
      grad <- drop(crossprod(d$Z, sc)) / d$n
      map <- gm - .gprox(gm - grad, d$gid, lam[j] * d$w)
      kkt <- max(sqrt(sum(map^2)), abs(mean(sc))) / (1 + sqrt(sum(gm^2)) + sqrt(sum(grad^2)))
    }
    out[j, ] <- c(F, kkt)
  }
  out
}

## ------------------------------------------------------------- grids
grid_direct <- function(d, nl, ratio) {
  f <- sparsenal(d$x, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, nlambda = 2,
                 lambda.min.ratio = 0.5)
  lmax <- f$lambda[1]
  exp(seq(log(lmax), log(ratio * lmax), length.out = nl))
}
grid_latent <- function(d, nl, ratio) {
  r <- if (d$family == "gaussian") d$y else d$y - mean(d$y)
  s <- drop(crossprod(d$Z, r)) / d$n
  lmax <- max(gnorms(s, d$gid) / d$w)
  exp(seq(log(lmax), log(ratio * lmax), length.out = nl))
}

## ----------------------------------------------------- solver wrappers
# Each returns the fitted object; cf_* extract list(a0, beta) or list(a0, gamma).
fit_sparsenal_direct <- function(d, lam, s) suppressWarnings(
  sparsenal(d$x, d$y, penalty = "groupfused", D = d$D, d.groups = d$dg, lambda = lam,
            tol = s$tol))
cf_sparsenal_direct <- function(f) list(a0 = rep(0, ncol(f$beta)), beta = as.matrix(f$beta))

# VennLasso 0.2.0 (fixed, fu/t53/libv). intercept = FALSE is kept so the
# objective is the direct objective; its standardization (divisor n) is the
# identity on these data. Note on 0.1.7:
# intercept = FALSE: with the default intercept = TRUE the Gaussian oglasso()
# indexes past the end of two Eigen vectors (the solver is built with p while
# the design has p + 1 columns) and R aborts (vennLasso 0.1.7; see report).
# On centered data the optimal intercept is zero, so the objective is unchanged.
fit_oglasso <- function(d, lam, s) suppressWarnings(
  vennLasso::oglasso(d$x, d$y, group = d$G, family = d$family, lambda = lam / d$n,
                     abs.tol = s$tol, rel.tol = s$tol, maxit = s$maxit, intercept = FALSE))
cf_oglasso <- function(f) { b <- as.matrix(f$beta); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) }  # row 1 is 0 with intercept = FALSE

fit_sparsenal_latent <- function(d, lam, s) suppressWarnings(
  sparsenal(d$x, d$y, family = d$family, penalty = "group", groups = d$G, lambda = lam,
            tol = s$tol))
cf_sparsenal_latent <- function(f) list(a0 = as.numeric(f$a0), gamma = as.matrix(f$gamma))

fit_gglasso <- function(d, lam, s) {
  yy <- if (d$family == "gaussian") d$y else 2 * d$y - 1
  gglasso::gglasso(d$Z, yy, group = d$gid, loss = if (d$family == "gaussian") "ls" else "logit",
                   lambda = lam, eps = s$eps, maxit = s$maxit)
}
cf_gglasso <- function(f) list(a0 = as.numeric(f$b0), gamma = as.matrix(f$beta))

fit_sparsegl <- function(d, lam, s) sparsegl::sparsegl(d$Z, d$y, group = d$gid, family = d$family,
  lambda = lam, asparse = 0, standardize = FALSE, eps = s$eps, maxit = s$maxit)
cf_sparsegl <- function(f) list(a0 = as.numeric(f$b0), gamma = as.matrix(f$beta))

fit_adelie <- function(d, lam, s) {
  starts <- as.integer(c(1, 1 + cumsum(lengths(d$G))[-length(d$G)]))   # 1-based group starts
  glm <- if (d$family == "gaussian") adelie::glm.gaussian(d$y) else adelie::glm.binomial(d$y)
  args <- list(X = d$Z, glm = glm, groups = starts, lambda = lam, standardize = FALSE,
               progress_bar = FALSE)
  if (!is.null(s$tol)) { args$tol <- s$tol; args$irls_tol <- s$tol; args$early_exit <- FALSE
                         args$max_iters <- as.integer(1e7) }
  do.call(adelie::grpnet, args)
}
cf_adelie <- function(f) { cf <- stats::coef(f); list(a0 = as.numeric(cf$intercepts), gamma = t(as.matrix(cf$betas))) }

# grpreg on the expanded design is what grpregOverlap::grpregOverlap() runs
# (grpregOverlap 2.2-0, R/grpregOverlap.R); its objective differs (within-group
# orthonormalization), so it is scored but not timed at matched accuracy.
fit_grpreg <- function(d, lam, s) grpreg::grpreg(d$Z, d$y, group = d$gid, penalty = "grLasso",
  family = d$family, lambda = lam, eps = s$eps, max.iter = s$maxit)
cf_grpreg <- function(f) { b <- as.matrix(stats::coef(f)); list(a0 = b[1, ], gamma = b[-1, , drop = FALSE]) }

## ------------------------------------------------------------- ladders
tols5 <- c(1e-4, 1e-5, 1e-6, 1e-7, 1e-8)
ladders <- list(
  sparsenal_direct = lapply(tols5, function(t) list(label = sprintf("tol = %g%s", t, if (t == 1e-6) " (default)" else ""), tol = t)),
  sparsenal_latent = lapply(tols5, function(t) list(label = sprintf("tol = %g%s", t, if (t == 1e-6) " (default)" else ""), tol = t)),
  oglasso = c(list(list(label = "tol = 1e-05, maxit = 500 (default)", tol = 1e-5, maxit = 500L)),
              lapply(6:12, function(e) list(label = sprintf("tol = 1e-%02d, maxit = 1e6", e), tol = 10^-e, maxit = 1e6L))),
  gglasso = c(list(list(label = "eps = 1e-08 (default)", eps = 1e-8, maxit = 3e8)),
              lapply(9:14, function(e) list(label = sprintf("eps = 1e-%02d", e), eps = 10^-e, maxit = 3e8))),
  sparsegl = c(list(list(label = "eps = 1e-08 (default)", eps = 1e-8, maxit = 3e6)),
               lapply(9:14, function(e) list(label = sprintf("eps = 1e-%02d", e), eps = 10^-e, maxit = 3e8))),
  adelie = c(list(list(label = "tol = 1e-07 (default)")),
             lapply(8:14, function(e) list(label = sprintf("tol = 1e-%02d, no early exit", e), tol = 10^-e))),
  grpreg = list(list(label = "eps = 1e-04 (default)", eps = 1e-4, maxit = 1e4),
                list(label = "eps = 1e-10", eps = 1e-10, maxit = 1e7))
)
solver_fun <- list(
  sparsenal_direct = list(fit = fit_sparsenal_direct, cf = cf_sparsenal_direct, form = "direct"),
  oglasso = list(fit = fit_oglasso, cf = cf_oglasso, form = "direct"),
  sparsenal_latent = list(fit = fit_sparsenal_latent, cf = cf_sparsenal_latent, form = "latent"),
  gglasso = list(fit = fit_gglasso, cf = cf_gglasso, form = "latent"),
  sparsegl = list(fit = fit_sparsegl, cf = cf_sparsegl, form = "latent"),
  adelie = list(fit = fit_adelie, cf = cf_adelie, form = "latent"),
  grpreg = list(fit = fit_grpreg, cf = cf_grpreg, form = "latent")
)

## ------------------------------------------------------------- timing
elapsed <- function(f) {
  gc(FALSE)
  t0 <- proc.time()[["elapsed"]]
  out <- f()
  list(seconds = proc.time()[["elapsed"]] - t0, value = out)
}
# Other R processes (not this one or its parent) using more than 50% CPU, as
# "pid pcpu command" lines; none means the machine is quiet for timing.
busy_r <- function() {
  ps <- tryCatch(system("ps -axo pid=,ppid=,pcpu=,comm=", intern = TRUE), error = function(e) character())
  v <- strsplit(trimws(ps), "\\s+")
  pid <- as.integer(vapply(v, `[`, "", 1)); cpu <- as.numeric(vapply(v, `[`, "", 3))
  cmd <- vapply(v, function(z) paste(z[-(1:3)], collapse = " "), "")
  me <- Sys.getpid()
  par <- as.integer(vapply(v, `[`, "", 2))[pid == me]
  keep <- grepl("(/R|Rscript)$", cmd) & cpu > 50 & !pid %in% c(me, par)
  ps[keep]
}
# Wait until no other R process is busy; recheck every minute. Returns the
# number of waits. OVERLAP_NO_WAIT=1 (smoke runs only) skips the wait.
wait_quiet <- function(log = cat) {
  waits <- 0L
  if (identical(Sys.getenv("OVERLAP_NO_WAIT"), "1")) return(waits)
  repeat {
    b <- busy_r(); st <- c(if (length(b)) "BUSY" else "QUIET", b)
    if (identical(st[1], "QUIET")) return(waits)
    waits <- waits + 1L
    log(sprintf("  [%s] busy, waiting 1 min: %s\n", format(Sys.time(), "%H:%M"),
                paste(utils::head(st[-1], 3), collapse = " | ")))
    Sys.sleep(60)
  }
}
