# Benchmark census: competitor registry (functions and tables only).
#
# Each entry: fit(ctx, lam, s) -> fitted object; cf(obj, ctx) -> list(a0, beta)
# on the original scale over the grid lam; cv(ctx, foldid, s, lam) -> list(lambda,
# cvm, lambda.min) for the package's own CV at the same folds (lam = NULL: the
# package's own grid); ladder (first entry = package default). ctx fields: x, y,
# fam (family object), famkey, penalty, alpha, gamma, group, D, gratio (genlasso
# lasso ratio), d.groups, groups (overlap list), delta (Huber), lambda1, theta.
#
# The lambda maps are the objective mappings checked numerically in verify.R
# (results in out/verify.csv); "status" there decides matched or not matched.

.fam_string <- function(ctx) {
  k <- ctx$famkey
  if (k %in% c("gaussian", "binomial", "poisson")) k else NULL
}
.lad <- function(first, name, exps, extra = list())
  c(list(c(list(label = first$label), first[setdiff(names(first), "label")])),
    lapply(exps, function(e) c(list(label = sprintf("%s = 1e-%02d", name, e)), stats::setNames(list(10^-e), name), extra)))

COMP <- list()
.L <- function(lam) if (is.null(lam)) list() else list(lambda = lam)
# Normalize a CV object to list(lambda, cvm, lambda.min, own_grid).
.cvn <- function(o, own_grid = FALSE, cvm = "cvm") list(lambda = as.numeric(o$lambda), cvm = as.numeric(o[[cvm]]),
  lambda.min = as.numeric(o$lambda.min), own_grid = own_grid)

## glmnet: (1/2n) RSS or -(1/n) loglik (half deviance / n) + lambda ||b||_1 on
## population-sd standardization; any family object through glmnet.path.
COMP$glmnet <- list(
  fit = function(ctx, lam, s) glmnet::glmnet(ctx$x, ctx$y, family = .fam_string(ctx) %||% ctx$fam,
    lambda = lam, control = list(thresh = s$thresh %||% 1e-7, maxit = s$maxit %||% 1e5)),
  cf = function(f, ctx) list(a0 = as.numeric(f$a0), beta = as.matrix(f$beta)),
  cv = function(ctx, foldid, s, lam) .cvn(do.call(glmnet::cv.glmnet, c(list(ctx$x, ctx$y, family = .fam_string(ctx) %||% ctx$fam,
    foldid = foldid, control = list(thresh = s$thresh %||% 1e-7, maxit = s$maxit %||% 1e5)), .L(lam))), is.null(lam)),
  oob = function(ctx) glmnet::glmnet(ctx$x, ctx$y, family = .fam_string(ctx) %||% ctx$fam),
  ladder = .lad(list(label = "thresh = 1e-07 (default)", thresh = 1e-7, maxit = 1e5), "thresh", 8:14, list(maxit = 1e7)))

## adelie grpnet: lasso (singleton groups) or group lasso (groups of 5, 1-based
## starts, penalty sqrt(size)); Gaussian (1/2) sum w (y - eta)^2 with w = 1/n.
## Stopping (adelie 1.0.10, ?grpnet): tol (coordinate descent, default 1e-7),
## irls_tol (default 1e-7), max_iters (total coordinate descent iterations,
## default 1e5), and two path rules that end the path early, adev_tol (fraction
## of deviance explained, default 0.9) and ddev_tol (change in that fraction,
## default 0). Both path rules are skipped when early_exit = FALSE
## (solver_base.hpp, early_exit(): `if (!early_exit || !devs.size()) return
## false;`), so every rung after the default sets early_exit = FALSE and fits the
## whole common grid. The default rung keeps early_exit = TRUE, as a user gets it.
## The ladder runs to tol = 1e-20: on a 300 x 100 smoke design the largest KKT
## residual fell by about 10 per factor 100 in tol (4.8e-7 at 1e-14, 5e-10 at
## 1e-20), so 1e-14 can stop short of 1e-6 on larger designs.
## n_threads = ctx$threads (default 1, serial).
.adelie_glm <- function(ctx) switch(ctx$famkey,
  gaussian = adelie::glm.gaussian(ctx$y), binomial = adelie::glm.binomial(ctx$y),
  binomial_probit = adelie::glm.binomial(ctx$y, link = "probit"), poisson = adelie::glm.poisson(ctx$y),
  stop("adelie: family not available"))
.adelie_args <- function(ctx, s, std) {
  a <- list(X = if (inherits(ctx$x, "sparseMatrix")) ctx$x else as.matrix(ctx$x), glm = .adelie_glm(ctx),
            standardize = std, progress_bar = FALSE, n_threads = as.integer(ctx$threads %||% 1L))
  if (!is.null(ctx$group)) { st <- which(!duplicated(ctx$group)); a$groups <- as.integer(st)
    if (ctx$penalty == "sgl" && (ctx$alpha %||% 0) > 0) stop("adelie: no sparse group lasso") }
  if (!is.null(s$tol)) { a$tol <- s$tol; a$irls_tol <- s$tol; a$early_exit <- FALSE; a$max_iters <- as.integer(1e7) }
  a
}
COMP$adelie <- list(
  fit = function(ctx, lam, s) do.call(adelie::grpnet, c(.adelie_args(ctx, s, ctx$std_comp %||% TRUE), list(lambda = lam))),
  cf = function(f, ctx) { cf <- stats::coef(f); list(a0 = as.numeric(cf$intercepts), beta = t(as.matrix(cf$betas))) },
  cv = function(ctx, foldid, s, lam) {
    a <- .adelie_args(ctx, s, ctx$std_comp %||% TRUE); a$foldid <- foldid
    cvf <- do.call(adelie::cv.grpnet, a)
    list(lambda = cvf$lambda, cvm = cvf$cvm, lambda.min = cvf$lambda.min, own_grid = TRUE)
  },
  # Out of the box: every argument at its default, own lambda sequence (100
  # values down to 0.01 lambda_max, early exit on).
  oob = function(ctx) adelie::grpnet(X = if (inherits(ctx$x, "sparseMatrix")) ctx$x else as.matrix(ctx$x),
                                     glm = .adelie_glm(ctx), progress_bar = FALSE),
  ladder = c(list(list(label = "tol = 1e-07 (default)"),
                  list(label = "tol = 1e-07, no early exit", tol = 1e-7, no_stall_check = TRUE)),  # same tol as the default: the stall rule compares only settings that change tol
             lapply(c(8:16, 18, 20), function(e) list(label = sprintf("tol = 1e-%02d, no early exit", e), tol = 10^-e))))

## biglasso: lasso, Gaussian and binomial; dense big.matrix (converted outside
## the timed call; the conversion cost is reported separately).
## Stopping (biglasso 1.7.2, ?biglasso): eps (default 1e-7), "the maximum change
## in the objective after any coefficient update is less than eps times the null
## deviance"; max.iter (default 1000, per lambda in the C++ loops); dfmax
## (default no bound). There is no path rule to turn off, except that the
## binomial solver stops the path when the deviance falls below 1 percent of the
## null deviance ("Model saturated", src/binomial.cpp), which has no argument;
## points past it are counted as missing. ncores = ctx$threads (default 1).
## Binomial: for |eta| > 10 the fitted probability is set to exactly 1 or 0
## (src/binomial.cpp:246-251), so the iterations converge to a slightly
## different problem; on designs with such fitted values the KKT residual
## levels off (stall rule, helpers.R). ncvreg does the same (src/ncvreg_init.c:70-77).
## eps is relative to the null deviance, so values below 1e-14 still end the
## loops; the ladder runs to 1e-20 because on a 300 x 100 Gaussian smoke design
## with unstandardized columns eps = 1e-14 left a KKT residual of 2.0e-6
## (1e-16: 2.0e-7; 1e-20: 2.0e-9) at 1.7 times the time.
COMP$biglasso <- list(
  fit = function(ctx, lam, s) biglasso::biglasso(ctx$bigx, ctx$y, family = ctx$famkey, penalty = "lasso",
    lambda = lam, eps = s$eps %||% 1e-7, max.iter = s$max.iter %||% 1000, ncores = as.integer(ctx$threads %||% 1L)),
  cf = function(f, ctx) { b <- as.matrix(stats::coef(f)); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = function(ctx, foldid, s, lam) .cvn(do.call(biglasso::cv.biglasso, c(list(ctx$bigx, ctx$y, family = ctx$famkey,
    penalty = "lasso", cv.ind = foldid, nfolds = max(foldid), ncores = 1, eps = s$eps %||% 1e-7,
    max.iter = s$max.iter %||% 1000), .L(lam))), is.null(lam), "cve"),
  # Out of the box: the default penalty is the lasso; own lambda sequence (100
  # values down to 0.001 or 0.05 lambda_max).
  oob = function(ctx) biglasso::biglasso(ctx$bigx, ctx$y, family = ctx$famkey),
  ladder = .lad(list(label = "eps = 1e-07 (default)", eps = 1e-7, max.iter = 1000), "eps", c(8:16, 18, 20), list(max.iter = 1e6)))

## picasso: lasso (method l1) or MCP (LLA, 3 stages by default), Gaussian, binomial, Poisson.
COMP$picasso <- list(
  fit = function(ctx, lam, s) picasso::picasso(as.matrix(ctx$x), ctx$y, family = ctx$famkey,
    method = if (ctx$penalty == "mcp") "mcp" else "l1", gamma = ctx$gamma %||% 3, lambda = lam,
    prec = s$prec %||% 1e-7, max.ite = s$max.ite %||% 1000, standardize = TRUE),
  cf = function(f, ctx) list(a0 = as.numeric(f$intercept), beta = as.matrix(f$beta)),
  cv = NULL,
  ladder = .lad(list(label = "prec = 1e-07 (default)", prec = 1e-7, max.ite = 1000), "prec", 8:12, list(max.ite = 1e6)))

## ncvreg: lasso or MCP; Gaussian (1/2n) RSS; GLM MCP is MCP(gamma / v_j) (not matched).
## Stopping (ncvreg 3.16.0, ?ncvreg): eps (default 1e-4), "the RMSD for the change
## in linear predictors for each coefficient is less than eps"; max.iter (default
## 1e4, total across the path); dfmax (default no bound). For GLMs the path ends
## when the deviance falls below 1 percent of the null deviance (src/glm.c,
## "Model saturated"), which has no argument; points past it are counted as
## missing. The default penalty is MCP, so the lasso is requested explicitly.
.ncv_pen <- function(ctx) if (ctx$penalty == "mcp") "MCP" else "lasso"
COMP$ncvreg <- list(
  fit = function(ctx, lam, s) ncvreg::ncvreg(as.matrix(ctx$x), ctx$y, family = ctx$famkey, penalty = .ncv_pen(ctx),
    gamma = ctx$gamma %||% 3, lambda = lam, eps = s$eps %||% 1e-4, max.iter = s$max.iter %||% 1e4),
  cf = function(f, ctx) { b <- as.matrix(stats::coef(f)); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = function(ctx, foldid, s, lam) .cvn(do.call(ncvreg::cv.ncvreg, c(list(as.matrix(ctx$x), ctx$y, family = ctx$famkey,
    penalty = .ncv_pen(ctx), gamma = ctx$gamma %||% 3, fold = foldid,
    eps = s$eps %||% 1e-4, max.iter = s$max.iter %||% 1e4), .L(lam))), is.null(lam), "cve"),
  # Out of the box, except penalty = "lasso" (the problem being solved); own
  # lambda sequence (100 values down to 0.001 or 0.05 lambda_max).
  oob = function(ctx) ncvreg::ncvreg(as.matrix(ctx$x), ctx$y, family = ctx$famkey, penalty = .ncv_pen(ctx)),
  ladder = .lad(list(label = "eps = 1e-04 (default)", eps = 1e-4, max.iter = 1e4), "eps", 5:12, list(max.iter = 1e6)))

## grpreg: grLasso / grMCP, group.multiplier sqrt(size); orthonormal groups make
## its within-group orthonormalization a rotation. Stopping (grpreg 3.6.0,
## ?grpreg): eps (default 1e-4, RMSD of the change in linear predictors);
## max.iter (default 1e4, total across the path); dfmax (default p) and gmax
## (default number of groups) end the path early only when exceeded, which the
## defaults do not allow.
.grp_pen <- function(ctx) if (ctx$penalty == "groupmcp") "grMCP" else "grLasso"
COMP$grpreg <- list(
  fit = function(ctx, lam, s) grpreg::grpreg(ctx$x, ctx$y, group = ctx$group, penalty = .grp_pen(ctx),
    family = ctx$famkey, gamma = ctx$gamma %||% 3, lambda = lam, eps = s$eps %||% 1e-4, max.iter = s$max.iter %||% 1e4),
  cf = function(f, ctx) { b <- as.matrix(stats::coef(f)); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = function(ctx, foldid, s, lam) .cvn(do.call(grpreg::cv.grpreg, c(list(ctx$x, ctx$y, group = ctx$group, penalty = .grp_pen(ctx),
    family = ctx$famkey, gamma = ctx$gamma %||% 3, fold = foldid,
    eps = s$eps %||% 1e-4, max.iter = s$max.iter %||% 1e4), .L(lam))), is.null(lam), "cve"),
  ladder = .lad(list(label = "eps = 1e-04 (default)", eps = 1e-4, max.iter = 1e4), "eps", 5:10, list(max.iter = 1e6)))

## gglasso: (1/2n) RSS (or (1/n) logistic loss with y in {-1, 1}) + lambda sum sqrt(size) ||b_g||; no standardization,
## so it is matched only on designs whose columns already have mean zero and
## mean square one (the orthonormal group designs). Stopping (gglasso 1.6,
## ?gglasso): eps (default 1e-8), compared with the largest squared change of a
## coefficient update (src/ls_f.f90, `IF (dif < eps) EXIT`); maxit (default
## 3e8, per lambda); pmax (default number of groups) ends the path only when
## exceeded. Gaussian ("ls") and binomial ("logit") only: no Poisson.
.gg_y <- function(ctx) if (ctx$famkey == "gaussian") ctx$y else 2 * ctx$y - 1
.gg_loss <- function(ctx) if (ctx$famkey == "gaussian") "ls" else "logit"
COMP$gglasso <- list(
  fit = function(ctx, lam, s) gglasso::gglasso(ctx$x, .gg_y(ctx), group = ctx$group, loss = .gg_loss(ctx),
    lambda = lam, eps = s$eps %||% 1e-8, maxit = s$maxit %||% 3e8),
  cf = function(f, ctx) list(a0 = as.numeric(f$b0), beta = as.matrix(f$beta)),
  cv = function(ctx, foldid, s, lam) .cvn(gglasso::cv.gglasso(ctx$x, .gg_y(ctx), group = ctx$group, loss = .gg_loss(ctx),
    lambda = lam, foldid = foldid, pred.loss = if (ctx$famkey == "gaussian") "L2" else "loss",
    eps = s$eps %||% 1e-8, maxit = s$maxit %||% 3e8), is.null(lam)),
  ladder = .lad(list(label = "eps = 1e-08 (default)", eps = 1e-8, maxit = 3e8), "eps", 9:16, list(maxit = 3e8)))

## sparsegl: (1/2n) RSS + lambda [(1 - asparse) sum pf_g ||b_g|| + asparse ||b||_1]; asparse = alpha.
## Its defaults define a different problem: asparse = 0.05 (a sparse group
## lasso) and standardize = TRUE, which divides each column by its Euclidean norm
## sqrt(sum x^2) (R/sgl_ls.R), not by its standard deviation, and so changes the
## scale of lambda by sqrt(n). Both are set to define the group lasso of
## sparsenal: asparse = 0, standardize = FALSE (matched on the orthonormal group
## designs). Stopping (sparsegl 1.1.1, ?sparsegl): eps (default 1e-8), compared
## with the largest squared scaled change of a coefficient update
## (src/sparsegl.f90, `IF (maxDif < eps) EXIT`); maxit (default 3e6 in the
## function signature; the help page says 3e8); pmax and dfmax end the path only
## when exceeded, which the defaults do not allow.
COMP$sparsegl <- list(
  fit = function(ctx, lam, s) sparsegl::sparsegl(ctx$x, ctx$y, group = ctx$group, family = ctx$famkey,
    lambda = lam, asparse = ctx$alpha %||% 0, standardize = ctx$std_comp %||% FALSE,
    eps = s$eps %||% 1e-8, maxit = s$maxit %||% 3e6),
  cf = function(f, ctx) list(a0 = as.numeric(f$b0), beta = as.matrix(f$beta)),
  cv = function(ctx, foldid, s, lam) .cvn(sparsegl::cv.sparsegl(ctx$x, ctx$y, group = ctx$group, family = ctx$famkey,
    lambda = lam, foldid = foldid, asparse = ctx$alpha %||% 0, standardize = ctx$std_comp %||% FALSE,
    eps = s$eps %||% 1e-8, maxit = s$maxit %||% 3e6), is.null(lam)),
  ladder = .lad(list(label = "eps = 1e-08 (default)", eps = 1e-8, maxit = 3e6), "eps", 9:16, list(maxit = 3e8)))

## SSLASSO separable prior, fixed theta: n times sparsenal's objective, same minimizers.
COMP$SSLASSO <- list(
  fit = function(ctx, lam, s) SSLASSO::SSLASSO(ctx$x, ctx$y, penalty = "separable", variance = "fixed",
    lambda1 = ctx$lambda1, lambda0 = lam, theta = ctx$theta, eps = s$eps %||% 1e-3, max.iter = s$max.iter %||% 500),
  cf = function(f, ctx) list(a0 = as.numeric(f$intercept), beta = as.matrix(f$beta)),
  cv = NULL,
  ladder = .lad(list(label = "eps = 1e-03 (default)", eps = 1e-3, max.iter = 500), "eps", 4:9, list(max.iter = 1e5)))

## genlasso: exact dual path algorithms (no tolerance); 1/2 ||y - X beta||^2 + lambda ||D beta||_1 (+ gamma lambda ||beta||_1).
COMP$genlasso <- list(
  fit = function(ctx, lam, s) {
    ml <- min(lam) * (1 - 1e-8)
    g <- if (ctx$kind %in% c("trend")) genlasso::trendfilter(ctx$y, ord = 1, minlam = ml) else
      if (is.null(ctx$x) && ctx$kind %in% c("chain")) genlasso::fusedlasso1d(ctx$y, minlam = ml) else
      if (is.null(ctx$x)) genlasso::fusedlasso(ctx$y, D = as.matrix(ctx$D), minlam = ml) else
      if (ctx$kind == "fusedreg") genlasso::fusedlasso1d(ctx$y, X = as.matrix(ctx$x), minlam = ml) else
      if (ctx$kind == "sparsefused") genlasso::fusedlasso(ctx$y, X = as.matrix(ctx$x), D = as.matrix(ctx$D), gamma = ctx$gratio, minlam = ml) else
      genlasso::genlasso(ctx$y, X = as.matrix(ctx$x), D = as.matrix(ctx$D), minlam = ml)
    list(beta = stats::coef(g, lambda = lam)$beta, steps = length(g$lambda))
  },
  cf = function(f, ctx) list(a0 = rep(0, ncol(f$beta)), beta = f$beta),
  cv = NULL,
  ladder = list(list(label = "exact path (default)")))

## flsa: exact fused lasso signal approximator; chain or general graph (connListObj).
.flsa_conn <- function(D) {
  Dt <- methods::as(D, "TsparseMatrix"); p <- ncol(D)
  rows <- split(Dt@j, Dt@i)
  nb <- vector("list", p); for (k in seq_len(p)) nb[[k]] <- integer(0)
  for (r in rows) { a <- r[1] + 1L; b <- r[2] + 1L; nb[[a]] <- c(nb[[a]], b - 1L); nb[[b]] <- c(nb[[b]], a - 1L) }
  structure(lapply(nb, as.integer), class = "connListObj")
}
COMP$flsa <- list(
  fit = function(ctx, lam, s) {
    f <- if (ctx$kind == "chain") flsa::flsa(ctx$y) else flsa::flsa(ctx$y, connListObj = .flsa_conn(ctx$D))
    # flsaGetSolution sorts lambda2; ask for increasing values and restore the grid order.
    o <- order(lam)
    sol <- flsa::flsaGetSolution(f, lambda1 = 0, lambda2 = lam[o])
    sol <- matrix(sol, nrow = length(lam))           # L x p (lambda1 is a single value)
    beta <- matrix(0, ncol(sol), length(lam)); beta[, o] <- t(sol)
    list(beta = beta)
  },
  cf = function(f, ctx) list(a0 = rep(0, ncol(f$beta)), beta = f$beta),
  cv = NULL,
  ladder = list(list(label = "exact path (default)")))

## hqreg Huber: (1/n) sum h_gamma + lambda_h ||b||_1, h = rho_delta / delta, so lambda_h = lambda / (n delta).
COMP$hqreg <- list(
  fit = function(ctx, lam, s) hqreg::hqreg(ctx$x, ctx$y, method = "huber", gamma = ctx$delta,
    lambda = lam / (nrow(ctx$x) * ctx$delta),
    eps = s$eps %||% 1e-7, max.iter = s$max.iter %||% 1e4),
  cf = function(f, ctx) { b <- as.matrix(f$beta); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = function(ctx, foldid, s, lam) .cvn(do.call(hqreg::cv.hqreg, c(list(ctx$x, ctx$y, method = "huber", gamma = ctx$delta,
    fold.id = foldid, ncores = 1, eps = s$eps %||% 1e-7, max.iter = s$max.iter %||% 1e4),
    .L(if (is.null(lam)) NULL else lam / (nrow(ctx$x) * ctx$delta)))), is.null(lam), "cve"),
  ladder = .lad(list(label = "eps = 1e-07 (default)", eps = 1e-7, max.iter = 1e4), "eps", 8:14, list(max.iter = 1e6)))

## vennLasso oglasso (direct overlapping group lasso, ADMM), lambda / n, intercept = FALSE.
COMP$oglasso <- list(
  fit = function(ctx, lam, s) suppressWarnings(vennLasso::oglasso(ctx$x, ctx$y, group = ctx$groups,
    family = "gaussian", lambda = lam / nrow(ctx$x), abs.tol = s$tol %||% 1e-5, rel.tol = s$tol %||% 1e-5,
    maxit = s$maxit %||% 500L, intercept = FALSE)),
  cf = function(f, ctx) { b <- as.matrix(f$beta); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = NULL,
  ladder = c(list(list(label = "tol = 1e-05, maxit = 500 (default)", tol = 1e-5, maxit = 500L)),
             lapply(6:12, function(e) list(label = sprintf("tol = 1e-%02d, maxit = 1e6", e), tol = 10^-e, maxit = 1e6L))))

## oem (Gaussian, n > p): xval.oem computes the fold Grams in one pass.
COMP$oem <- list(
  fit = function(ctx, lam, s) oem::oem(ctx$x, ctx$y, family = "gaussian", penalty = if (ctx$penalty == "mcp") "mcp" else "lasso",
    gamma = ctx$gamma %||% 3, lambda = lam, tol = s$tol %||% 1e-7, maxit = s$maxit %||% 5000L, ncores = 1),
  cf = function(f, ctx) { b <- as.matrix(f$beta[[1]]); list(a0 = b[1, ], beta = b[-1, , drop = FALSE]) },
  cv = function(ctx, foldid, s, lam) { cvf <- oem::xval.oem(ctx$x, ctx$y, foldid = foldid, family = "gaussian",
      penalty = if (ctx$penalty == "mcp") "mcp" else "lasso", gamma = ctx$gamma %||% 3,
      lambda = if (is.null(lam)) numeric(0) else lam, tol = s$tol %||% 1e-7, maxit = s$maxit %||% 5000L, ncores = 1)
    list(lambda = as.numeric(cvf$lambda[[1]]), cvm = as.numeric(cvf$cvm[[1]]), lambda.min = as.numeric(cvf$lambda.min.models[1]),
         own_grid = is.null(lam)) },
  ladder = .lad(list(label = "tol = 1e-07 (default)", tol = 1e-7, maxit = 5000L), "tol", 8:12, list(maxit = 1e6L)))

`%||%` <- function(a, b) if (is.null(a)) b else a

# Competitor map: which packages apply to a cell, and the status of the
# objective mapping (set from verify.R; "matched" = same objective verified to
# rounding at tight settings; "not_matched" = a different objective, timed at
# defaults only; "reference" = CVXR, accuracy only; "none").
comp_for <- function(penalty, famkey, route) {
  dense <- route != "sparse"; den <- route == "denoise"
  g <- famkey == "gaussian"
  out <- character()
  if (penalty == "lasso" && !den) {
    if (famkey %in% c("gaussian", "binomial", "poisson", "Gamma_log", "binomial_probit")) out <- c(out, "glmnet")
    if (famkey %in% c("gaussian", "binomial", "poisson", "binomial_probit")) out <- c(out, "adelie")
    if (famkey %in% c("gaussian", "binomial") && dense) out <- c(out, "biglasso")
    if (famkey %in% c("gaussian", "binomial", "poisson") && dense) out <- c(out, "ncvreg", "picasso")
    if (g && route == "tall") out <- c(out, "oem")
  }
  if (penalty == "mcp" && dense && famkey %in% c("gaussian", "binomial", "poisson")) out <- c(out, "ncvreg", "picasso")
  if (penalty == "mcp" && g && route == "tall") out <- c(out, "oem")
  if (penalty == "ssl" && g && dense) out <- c(out, "SSLASSO")
  if (penalty == "sgl0" && dense && famkey %in% c("gaussian", "binomial", "poisson")) {
    out <- c(out, "grpreg", "adelie", "sparsegl")
    if (famkey %in% c("gaussian", "binomial")) out <- c(out, "gglasso")
  }
  if (penalty == "sgl0" && route == "sparse" && famkey %in% c("gaussian", "binomial", "poisson")) out <- c(out, "adelie")
  if (penalty == "sgl5" && dense && famkey %in% c("gaussian", "binomial")) out <- c(out, "sparsegl")
  if (penalty == "groupmcp" && dense && famkey %in% c("gaussian", "binomial", "poisson")) out <- c(out, "grpreg")
  if (penalty == "genlasso" && g) out <- c(out, "genlasso", if (den) "flsa")
  if (penalty == "groupfused" && route == "overlap") out <- c(out, "oglasso")
  if (penalty == "huber_lasso") out <- c(out, "hqreg")
  unique(out)
}

## fusednet: (1/2n) RSS + lambda1 ||b||_1 + lambda2 sum |b_{j+1} - b_j| for
## ordered predictors, so lambda1 = 0 and lambda2 = lambda / n for the sum loss of the
## scaling designs; without predictors, flsa() solves each lambda exactly.
## Stopping (fusednet 0.2.1, ?fusednet): thresh (default 1e-7) and maxit
## (default 1e5); early.stop = FALSE keeps the whole lambda grid. The version
## that CRAN provides for Macs calls dgemm, dgemv and dsyrk of Apple's
## Accelerate library (nm -mu fusednet.so); elsewhere it uses the BLAS of R.
COMP$fusednet <- list(
  fit = function(ctx, lam, s) if (is.null(ctx$x)) sapply(lam, function(l) fusednet::flsa(ctx$y, 0, l)) else
    fusednet::fusednet(ctx$x, ctx$y, lambda1 = numeric(length(lam)), lambda2 = lam / nrow(ctx$x), intercept = FALSE,
                       early.stop = FALSE, thresh = s$thresh %||% 1e-7, maxit = s$maxit %||% 1e5),
  cf = function(f, ctx) { b <- if (is.null(ctx$x)) f else as.matrix(f$beta); list(a0 = numeric(ncol(b)), beta = b) },
  ladder = .lad(list(label = "thresh = 1e-07 (default)", thresh = 1e-7, maxit = 1e5), "thresh", 8:11, list(maxit = 1e7)))

## ------------------------------------------------- benchmark comparator set
# The comparators of the speed benchmark :
# one entry per penalty and family, read by census.R (lasso cells), by
# scaling_grid.R (scaling points) and by defaults.R (default-setting
# accuracy). The first entry of each set is the original comparator of that
# design. A package that cannot fit a family is left out and listed in
# BENCH_OMITTED with the reason; comp_for() applies the same exclusions per cell
# (biglasso and ncvreg take dense x only).
BENCH_COMPARATORS <- list(
  lasso_gaussian = c("glmnet", "adelie", "biglasso", "ncvreg"),
  lasso_binomial = c("glmnet", "adelie", "biglasso", "ncvreg"),
  lasso_poisson  = c("glmnet", "adelie", "ncvreg"),
  group_gaussian = c("grpreg", "adelie", "sparsegl", "gglasso"),
  mcp_gaussian = "ncvreg", mcp_binomial = "ncvreg",
  fused_gaussian = c("genlasso", "fusednet"), fusedreg_gaussian = c("genlasso", "fusednet"),
  huber_lasso_huber = "hqreg", huber_lasso_gaussian = "hqreg")
BENCH_OMITTED <- data.frame(stringsAsFactors = FALSE,
  package = c("biglasso", "biglasso", "ncvreg", "gglasso"),
  where = c("lasso, Poisson", "lasso, sparse x", "lasso, sparse x", "group lasso, Poisson"),
  reason = c("no Poisson family (families: gaussian, binomial, cox, mgaussian; ?biglasso)",
             "takes a dense big.matrix only",
             "takes a dense matrix only (the census sparse-x cells)",
             "losses ls, logit, sqsvm, hsvm only (?gglasso); not in this round (group lasso is Gaussian here)"))
bench_comps <- function(penalty, family) {
  key <- paste(if (penalty == "sgl0") "group" else penalty, family, sep = "_")
  BENCH_COMPARATORS[[key]] %||% character()
}

# The lasso path cells of the broad census stage, in run order: the
# Gaussian large cell, the longest, runs last so the other cells finish first.
# drive.sh and the Makefile target benchmark-broad list the same cells.
BENCH_BROAD_CELLS <- c(
  sprintf("lasso__gaussian__%s____path", c("easy", "corr", "wide", "tall", "sparse", "tecator")),
  sprintf("lasso__binomial__%s____path", c("easy", "corr", "wide", "tall", "large", "sepa", "sparse", "tecator")),
  sprintf("lasso__poisson__%s____path", c("easy", "corr", "wide", "tall", "sparse")),
  "lasso__gaussian__large____path")
