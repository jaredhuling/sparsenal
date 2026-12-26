# Overlap study: latent versus direct overlapping group lasso for main effects
# and pairwise interactions in the diabetes data (Efron et al., 2004).
#
#   Rscript analysis/overlap/run.R [--quick]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal, lars (data), hierNet and CVXR (ECOS and
# CLARABEL). The article reads only the results file, not the data.
# --quick uses 3 splits, 1 timing run and 2 reference lambdas, and writes to
# analysis/overlap/output/ (not read by the article).
# Memory: n = 442, p = 55; the largest object is a 442 x 55 design, far below 1 GB.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages({
  library(sparsenal)
  library(hierNet)
  library(CVXR)
})
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
# --reuse-timing: refit everything but take the wall times from the existing
# results file, which must come from the same package build and fits (used when
# other jobs occupy the machine; recorded in meta$timing_from)
reuse_timing <- "--reuse-timing" %in% commandArgs(trailingOnly = TRUE)
if (reuse_timing) prev <- read_results("overlap", "summary")
timed <- function(f, reps) if (reuse_timing) NA_real_ else median_time(f, reps)

n_split <- if (quick) 3L else 50L
n_time <- if (quick) 1L else 5L
n_ref <- if (quick) 2L else 5L
nfold <- 10L
train_frac <- 0.75
thr <- 0               # a coefficient is selected when it is nonzero (exact zeros)
small_cut <- 1e-6      # diagnostics only: nonzero coefficients at or below this size
hier_tol <- 1e-6       # hierNet coefficients with |coef| <= hier_tol are read as zero (ADMM residues)

# Efron et al. (2004) diabetes data from lars: x centered with unit L2 norm per column
data("diabetes", package = "lars")
X0 <- matrix(as.numeric(unclass(diabetes$x)), nrow(diabetes$x), dimnames = list(NULL, colnames(diabetes$x)))
y <- as.numeric(diabetes$y)
stopifnot(identical(colnames(X0), c("age", "sex", "bmi", "map", "tc", "ldl", "hdl", "tch", "ltg", "glu")),
          all(abs(colMeans(X0)) < 1e-12), all(abs(colSums(X0^2) - 1) < 1e-12))
n <- nrow(X0); q <- ncol(X0)
stopifnot(n == 442L, q == 10L)
pr <- t(utils::combn(q, 2L))                    # 45 pairs (j, k), j < k
main <- seq_len(q); inter <- q + seq_len(nrow(pr))
p <- q + nrow(pr)
term_names <- c(colnames(X0), paste(colnames(X0)[pr[, 1]], colnames(X0)[pr[, 2]], sep = ":"))
inter_of <- lapply(main, function(j) inter[pr[, 1] == j | pr[, 2] == j])

## Design: main effects centered and scaled by their root mean square, their
## pairwise products formed, then every column centered and scaled by its root
## mean square, all with the training rows only; y centered by its training mean.
design <- function(Xtr, ytr, Xte = NULL) {
  rms_scale <- function(A, m, s) sweep(sweep(A, 2L, m), 2L, s, "/")
  mm <- colMeans(Xtr); ms <- sqrt(colMeans(sweep(Xtr, 2L, mm)^2))
  prods <- function(M) M[, pr[, 1], drop = FALSE] * M[, pr[, 2], drop = FALSE]
  Mtr <- rms_scale(Xtr, mm, ms); Ftr <- cbind(Mtr, prods(Mtr))
  fm <- colMeans(Ftr); fs <- sqrt(colMeans(sweep(Ftr, 2L, fm)^2))
  out <- list(x = rms_scale(Ftr, fm, fs), y = ytr - mean(ytr), ybar = mean(ytr))
  if (!is.null(Xte)) {
    Mte <- rms_scale(Xte, mm, ms)
    out$xte <- rms_scale(cbind(Mte, prods(Mte)), fm, fs)
  }
  colnames(out$x) <- term_names
  out
}

## Group sets. Descendant groups: each main effect with all of its
## interactions, and each interaction alone. Ancestor groups: each main effect
## alone, and each interaction with its two main effects.
G_desc <- c(lapply(main, function(j) c(j, inter_of[[j]])), as.list(inter))
G_anc <- c(as.list(main), lapply(seq_along(inter), function(r) c(pr[r, 1], pr[r, 2], inter[r])))
og_desc <- overlap_group_matrix(G_desc, p)
og_anc <- overlap_group_matrix(G_anc, p)
stopifnot(length(G_desc) == 55L, length(G_anc) == 55L, nrow(og_desc$D) == 145L, nrow(og_anc$D) == 145L)

## Methods. The direct form minimizes 1/2 ||y - X b||^2 + lambda sum_g w_g ||b_g||
## (raw scale, no intercept), the latent form and the lasso (1/2n) ||y - b0 - X b||^2
## + lambda * penalty; with the design above the two scales differ by the factor n.
sn_methods_run <- c("lasso", "latent_anc", "direct_desc", "latent_desc", "direct_anc")
cv_fit <- function(method, x, yy, foldid) {
  suppressWarnings(switch(method,
    lasso = cv.sparsenal(x, yy, penalty = "lasso", foldid = foldid),
    latent_anc = cv.sparsenal(x, yy, penalty = "group", groups = G_anc, foldid = foldid),
    latent_desc = cv.sparsenal(x, yy, penalty = "group", groups = G_desc, foldid = foldid),
    direct_desc = cv.sparsenal(x, yy, penalty = "groupfused", D = og_desc$D,
                               d.groups = og_desc$d.groups, foldid = foldid),
    direct_anc = cv.sparsenal(x, yy, penalty = "groupfused", D = og_anc$D,
                              d.groups = og_anc$d.groups, foldid = foldid)))
}
path_fit <- function(method, x, yy) {
  suppressWarnings(switch(method,
    lasso = sparsenal(x, yy, penalty = "lasso"),
    latent_anc = sparsenal(x, yy, penalty = "group", groups = G_anc),
    latent_desc = sparsenal(x, yy, penalty = "group", groups = G_desc),
    direct_desc = sparsenal(x, yy, penalty = "groupfused", D = og_desc$D, d.groups = og_desc$d.groups),
    direct_anc = sparsenal(x, yy, penalty = "groupfused", D = og_anc$D, d.groups = og_anc$d.groups)))
}
hier_fit <- function(Xtr, ytr, foldid) {
  # hierNet at its defaults (20 lambdas, centered and standardized main effects),
  # strong hierarchy, no squared terms; the same folds as sparsenal.
  path <- NULL; cv <- NULL
  warns <- character()
  path_msgs <- withCallingHandlers(
    utils::capture.output(path <- hierNet.path(Xtr, ytr, strong = TRUE, diagonal = FALSE)),
    warning = function(w) { warns <<- c(warns, conditionMessage(w)); invokeRestart("muffleWarning") })
  utils::capture.output(cv <- suppressWarnings(hierNet.cv(path, Xtr, ytr, folds = split(seq_along(ytr), foldid))))
  list(path = path, cv = cv, index = which(path$lamlist == cv$lamhat),
       asym = sum(grepl("not symmetric within the desired", path_msgs)),
       hier_changed = sum(grepl("Had to change", warns)))
}
hier_terms <- function(path, k) {
  # selected main effects and interactions of a hierNet path at index k, in term order
  b <- path$bp[, k] - path$bn[, k]
  # hierNet's model is b'x + (1/2) x' Theta x, so the coefficient of x_j x_k is
  # (Theta_jk + Theta_kj) / 2 (checked against predict())
  th <- path$th[, , k]; th <- 0.5 * (th + t(th))
  c(b, th[pr])
}

## Hierarchy counts on a coefficient vector (selection read as b != 0).
sel_of <- function(b) abs(b) > thr              # sparsenal fits: exact zeros
sel_hn <- function(b) abs(b) > hier_tol         # hierNet: residues of its iterative solver read as zero
viol_strong <- function(s) sum(s[inter] & !(s[pr[, 1]] & s[pr[, 2]]))   # interaction without both main effects
viol_weak <- function(s) sum(s[inter] & !(s[pr[, 1]] | s[pr[, 2]]))     # interaction with neither main effect
full_main <- function(s) sum(vapply(main, function(j) s[j] && all(s[inter_of[[j]]]), NA))  # main effect with all 9 interactions

elapsed <- function(expr) { t0 <- proc.time()[["elapsed"]]; force(expr); proc.time()[["elapsed"]] - t0 }
median_time <- function(f, reps) stats::median(vapply(seq_len(reps), function(r) elapsed(f()), 0))

# largest KKT residual or relative gap among the uncertified points of a CV fit
# (full path and fold paths); NA when every point is certified
unc_stat <- function(cv, col) {
  dg <- sparsenal_diagnostics(cv$sparsenal.fit)
  v <- c(dg[[col]][!dg$certified],
         unlist(lapply(cv$fold_diagnostics$paths, function(z) z[[col]][!z$certified])))
  if (length(v)) max(v, na.rm = TRUE) else NA_real_
}

## Data picture for the article: absolute correlation of each main effect and
## each pairwise product (of the centered and scaled variables) with y.
xs0 <- scale(X0)
data_cor <- abs(stats::cor(cbind(xs0, xs0[, pr[, 1]] * xs0[, pr[, 2]]), y))[, 1]
names(data_cor) <- term_names

## Full data: tuned fits, certification, hierarchy along the path, selection.
des <- design(X0, y)
set.seed(make_seed("overlap", "folds", "full"))
foldid <- sample(rep(seq_len(nfold), length.out = n))
full <- list(); cvfits <- list()
for (m in sn_methods_run) {
  cv <- cv_fit(m, des$x, des$y, foldid)
  fit <- cv$sparsenal.fit
  dg <- sparsenal_diagnostics(fit)
  fd <- cv$fold_diagnostics
  fold_gap <- unlist(lapply(fd$paths, function(z) z$relative_gap))
  B <- as.matrix(fit$beta)
  S <- abs(B) > thr
  jm <- cv$index[["min"]]
  b_min <- B[, jm]
  full[[m]] <- list(
    lambda = fit$lambda, cvm = cv$cvm, cvsd = cv$cvsd, index = cv$index, lambda.min = cv$lambda.min,
    nlambda = length(fit$lambda), certified = sum(dg$certified), max_residual = max(dg$residual),
    max_gap = max(dg$relative_gap, na.rm = TRUE), tolerance = dg$tolerance[1],
    fold_points = length(fd$certified), fold_certified = sum(fd$certified),
    fold_max_residual = max(fd$kkt, na.rm = TRUE), fold_max_gap = max(fold_gap, na.rm = TRUE),
    uncert_max_kkt = unc_stat(cv, "residual"), uncert_max_gap = unc_stat(cv, "relative_gap"),
    terms = colSums(S), mains = colSums(S[main, , drop = FALSE]), inters = colSums(S[inter, , drop = FALSE]),
    viol_strong = apply(S, 2L, viol_strong), viol_weak = apply(S, 2L, viol_weak),
    full_main = apply(S, 2L, full_main),
    beta_min = b_min, selected_min = term_names[sel_of(b_min)],
    # nonzero coefficients at or below small_cut: zero groups not set exactly to zero
    small_nonzero = sum(B != 0 & abs(B) <= small_cut),
    small_nonzero_points = sum(colSums(B != 0 & abs(B) <= small_cut) > 0),
    zb_max = if (any(B != 0 & abs(B) <= small_cut)) max(abs(B)[B != 0 & abs(B) <= small_cut]) else 0,
    small_nonzero_min = sum(b_min != 0 & abs(b_min) <= small_cut),
    min_above = min(abs(B)[abs(B) > small_cut]),
    max_below = max(c(0, abs(B)[abs(B) <= small_cut])),
    uncertified_points = which(!dg$certified),
    small_nonzero_uncertified = if (any(!dg$certified))
      sum(B[, !dg$certified, drop = FALSE] != 0 & abs(B[, !dg$certified, drop = FALSE]) <= small_cut) else 0L,
    zeroed = if (is.null(fit$zeroed)) NA else sum(fit$zeroed, na.rm = TRUE),
    zero_rejected = if (is.null(fit$zero_rejected)) NA else sum(fit$zero_rejected, na.rm = TRUE))
  cvfits[[m]] <- cv
  cat(sprintf("%-11s lambda.min %.4g (index %d of %d) cvm %.1f | certified %d/%d folds %d/%d | gap %.1e kkt %.1e | sel %d (%d main, %d int) | viol %d at min, %d on path | small nonzero %d at %d points (max %.1e, %d at min), min above %.1e, uncertified %s\n",
              m, cv$lambda.min, jm, length(fit$lambda), cv$cvm[jm], sum(dg$certified), nrow(dg),
              sum(fd$certified), length(fd$certified), full[[m]]$max_gap, full[[m]]$max_residual,
              full[[m]]$terms[jm], full[[m]]$mains[jm], full[[m]]$inters[jm], full[[m]]$viol_strong[jm],
              sum(full[[m]]$viol_strong), full[[m]]$small_nonzero, full[[m]]$small_nonzero_points,
              full[[m]]$zb_max, full[[m]]$small_nonzero_min, full[[m]]$min_above,
              paste(full[[m]]$uncertified_points, collapse = ",")))
}
hn <- hier_fit(X0, y, foldid)
HS <- sapply(seq_along(hn$path$lamlist), function(k) sel_hn(hier_terms(hn$path, k)))
# check the coefficient scale of hier_terms() against predict() at the CV choice
hn_xs <- scale(X0, center = hn$path$mx, scale = hn$path$sx)
hn_zz <- scale(hn_xs[, pr[, 1]] * hn_xs[, pr[, 2]], center = hn$path$mzz, scale = FALSE)
hn_b <- hier_terms(hn$path, hn$index)
hn_check <- max(abs(drop(hn_xs %*% hn_b[main] + hn_zz %*% hn_b[inter]) + hn$path$my -
                    predict(hn$path, newx = X0)[, hn$index]))
stopifnot(is.null(hn$path$szz), hn_check < 1e-8)
full$hierNet <- list(
  lambda = hn$path$lamlist, cvm = hn$cv$cv.err, cvsd = hn$cv$cv.se, index = c(min = hn$index),
  nlambda = length(hn$path$lamlist), terms = colSums(HS), mains = colSums(HS[main, ]),
  inters = colSums(HS[inter, ]), viol_strong = apply(HS, 2L, viol_strong),
  viol_weak = apply(HS, 2L, viol_weak), full_main = apply(HS, 2L, full_main),
  beta_min = hier_terms(hn$path, hn$index), selected_min = term_names[HS[, hn$index]], asym = hn$asym,
  hier_changed = hn$hier_changed, predict_check = hn_check)
cat(sprintf("hierNet     lamhat %.4g (index %d of %d) cv %.1f | sel %d (%d main, %d int) | viol at min %d, on path %d\n",
            hn$cv$lamhat, hn$index, length(hn$path$lamlist), hn$cv$cv.err[hn$index],
            full$hierNet$terms[hn$index], full$hierNet$mains[hn$index], full$hierNet$inters[hn$index],
            full$hierNet$viol_strong[hn$index], sum(full$hierNet$viol_strong)))

## Accuracy reference: CVXR at n_ref lambdas of the full-data paths of the two
## hierarchical fits, with ECOS (tolerances 1e-10) and CLARABEL (defaults; the
## squared loss is unweighted, so the CVXR 1.8.2 weight defect does not apply);
## the lower of the two objectives is the reference. Latent objective
## (1/2n)||y - X sum_g v_g||^2 + lambda sum_g w_g ||v_g||; direct objective
## 1/2||y - X b||^2 + lambda sum_g w_g ||b_g||. For matched-accuracy timing,
## CVXR with the first of ECOS defaults, CLARABEL defaults and ECOS at 1e-10
## that reaches a relative objective gap of 1e-6, against a single-lambda
## sparsenal fit at the same lambda.
cvx_solve <- function(prob, solver, tight = TRUE, tol = 1e-10) {
  args <- list(prob, solver = solver)
  if (tight && solver == "ECOS") args <- c(args, list(abstol = tol, reltol = tol, feastol = tol))
  t <- elapsed(v <- suppressWarnings(do.call(psolve, args)))
  list(value = v, status = status(prob), time = t)
}
lift <- function(groups) {
  vs <- lapply(groups, function(g) Variable(length(g)))
  bsum <- Reduce(`+`, lapply(seq_along(groups), function(i) {
    E <- matrix(0, p, length(groups[[i]])); E[cbind(groups[[i]], seq_along(groups[[i]]))] <- 1; E %*% vs[[i]] }))
  pen <- Reduce(`+`, lapply(seq_along(groups), function(i) sqrt(length(groups[[i]])) * p_norm(vs[[i]], 2)))
  list(bsum = bsum, pen = pen)
}
latent_pen <- function(b, groups) {
  # latent penalty of a fixed b: min sum_g w_g ||v_g|| over decompositions sum_g v_g = b
  L <- lift(groups)
  prob <- Problem(Minimize(L$pen), list(L$bsum == b))
  min(cvx_solve(prob, "ECOS")$value, cvx_solve(prob, "CLARABEL")$value)
}
direct_pen <- function(b, groups) sum(sqrt(lengths(groups)) * vapply(groups, function(g) sqrt(sum(b[g]^2)), 0))
ref_rows <- list()
for (m in c("latent_anc", "direct_desc")) {
  fit <- cvfits[[m]]$sparsenal.fit
  K <- length(fit$lambda)
  ks <- unique(c(cvfits[[m]]$index[["min"]], round(seq(2, K, length.out = n_ref))))[seq_len(n_ref)]
  for (k in ks) {
    lam <- fit$lambda[k]
    b_sn <- as.numeric(fit$beta[, k])
    if (m == "latent_anc") {
      L <- lift(G_anc); bv <- L$bsum
      prob <- Problem(Minimize(sum_squares(des$y - des$x %*% bv) / (2 * n) + lam * L$pen))
      F_of <- function(b) sum((des$y - des$x %*% b)^2) / (2 * n) + lam * latent_pen(b, G_anc)
      one <- function() suppressWarnings(sparsenal(des$x, des$y, penalty = "group", groups = G_anc, lambda = lam))
    } else {
      bv <- Variable(p)
      pen <- Reduce(`+`, lapply(G_desc, function(g) sqrt(length(g)) * p_norm(bv[g], 2)))
      prob <- Problem(Minimize(sum_squares(des$y - des$x %*% bv) / 2 + lam * pen))
      F_of <- function(b) sum((des$y - des$x %*% b)^2) / 2 + lam * direct_pen(b, G_desc)
      one <- function() suppressWarnings(sparsenal(des$x, des$y, penalty = "groupfused", D = og_desc$D,
                                                   d.groups = og_desc$d.groups, lambda = lam))
    }
    e <- cvx_solve(prob, "ECOS"); b_e <- as.numeric(value(bv))
    cl <- cvx_solve(prob, "CLARABEL"); b_c <- as.numeric(value(bv))
    F_e <- F_of(b_e); F_c <- F_of(b_c)
    b_ref <- if (F_e <= F_c) b_e else b_c
    F_sn <- F_of(b_sn)
    f1 <- one(); F_one <- F_of(as.numeric(f1$beta[, 1]))
    # ladder for matched-accuracy timing: ECOS defaults, CLARABEL defaults, ECOS at 1e-10
    lad <- list(list(solver = "ECOS", tight = FALSE, label = "ECOS, defaults"),
                list(solver = "CLARABEL", tight = FALSE, label = "CLARABEL, defaults"),
                list(solver = "ECOS", tight = TRUE, label = "ECOS, tolerances 1e-10"))
    ladder <- list(); F_lad <- c()
    for (L in lad) {
      z <- cvx_solve(prob, L$solver, tight = L$tight)
      F_lad <- c(F_lad, F_of(as.numeric(value(bv))))
      ladder[[length(ladder) + 1L]] <- list(status = z$status)
    }
    F_best <- min(F_e, F_c, F_sn, F_one, F_lad)
    rel <- function(F) (F - F_best) / abs(F_best)
    ok <- which(rel(F_lad) <= 1e-6)[1]
    ref_rows[[length(ref_rows) + 1L]] <- data.frame(
      method = m, index = k, lambda = lam, status_ecos = e$status, status_clarabel = cl$status,
      F_sparsenal = F_sn, F_best = F_best, rel_excess = rel(F_sn), rel_excess_ecos = rel(F_e),
      rel_excess_clarabel = rel(F_c), max_coef_diff = max(abs(b_sn - b_ref)),
      ecos_clarabel_diff = max(abs(b_e - b_c)),
      certified = fit$certified[k], gap = fit$gap[k], kkt = fit$kkt[k],
      rel_excess_ecos_default = rel(F_lad[1]), rel_excess_clarabel_default = rel(F_lad[2]),
      rel_excess_ecos_1e10 = rel(F_lad[3]), status_default = ladder[[1]]$status,
      cvxr_matched = !is.na(ok), cvxr_matched_setting = if (is.na(ok)) "not reached" else lad[[ok]]$label,
      seconds_cvxr_matched = if (is.na(ok)) NA_real_ else
        timed(function() cvx_solve(prob, lad[[ok]]$solver, tight = lad[[ok]]$tight), n_time),
      seconds_cvxr_default = timed(function() cvx_solve(prob, "ECOS", tight = FALSE), n_time),
      seconds_sparsenal_one = timed(one, n_time), one_certified = isTRUE(f1$certified[1]),
      rel_excess_one = rel(F_one))
  }
}
reference <- do.call(rbind, ref_rows)
if (reuse_timing) {
  key_new <- paste(reference$method, reference$index); key_old <- paste(prev$reference$method, prev$reference$index)
  stopifnot(setequal(key_new, key_old), identical(reference$cvxr_matched_setting,
                                                  prev$reference$cvxr_matched_setting[match(key_new, key_old)]))
  for (cc in c("seconds_cvxr_matched", "seconds_cvxr_default", "seconds_sparsenal_one"))
    reference[[cc]] <- prev$reference[[cc]][match(key_new, key_old)]
}
print(reference)

## Held-out error over random splits (training data only for scaling and tuning).
split_rows <- list(); split_sel <- list()
for (r in seq_len(n_split)) {
  set.seed(make_seed("overlap", "split", r))
  tr <- sort(sample(n, round(train_frac * n)))
  te <- setdiff(seq_len(n), tr)
  ds <- design(X0[tr, ], y[tr], X0[te, ])
  set.seed(make_seed("overlap", "folds", "split", r))
  fid <- sample(rep(seq_len(nfold), length.out = length(tr)))
  rows <- list()
  for (m in sn_methods_run) {
    cv <- cv_fit(m, ds$x, ds$y, fid)
    fit <- cv$sparsenal.fit
    jm <- cv$index[["min"]]
    b <- as.numeric(fit$beta[, jm])
    a0 <- if (is.null(fit$a0)) 0 else as.numeric(fit$a0[jm])
    pred <- ds$ybar + a0 + as.numeric(ds$xte %*% b)
    s <- sel_of(b)
    rows[[m]] <- data.frame(split = r, method = m, mse = mean((y[te] - pred)^2), terms = sum(s),
                            mains = sum(s[main]), inters = sum(s[inter]), viol_strong = viol_strong(s),
                            index_min = jm, nlambda = length(fit$lambda),
                            all_certified = all(fit$certified) && all(cv$fold_diagnostics$certified),
                            path_uncertified = sum(!fit$certified),
                            fold_points = length(cv$fold_diagnostics$certified),
                            fold_uncertified = sum(!cv$fold_diagnostics$certified),
                            uncert_max_kkt = unc_stat(cv, "residual"), uncert_max_gap = unc_stat(cv, "relative_gap"),
                            min_uncertified = !fit$certified[jm])
  }
  h <- hier_fit(X0[tr, ], y[tr], fid)
  pred_h <- predict(h$path, newx = X0[te, ])[, h$index]
  s <- sel_hn(hier_terms(h$path, h$index))
  rows$hierNet <- data.frame(split = r, method = "hierNet", mse = mean((y[te] - pred_h)^2), terms = sum(s),
                             mains = sum(s[main]), inters = sum(s[inter]), viol_strong = viol_strong(s),
                             index_min = h$index, nlambda = length(h$path$lamlist), all_certified = NA,
                             path_uncertified = NA, fold_points = NA, fold_uncertified = NA,
                             uncert_max_kkt = NA, uncert_max_gap = NA, min_uncertified = NA)
  ls_fit <- stats::lm.fit(cbind(1, X0[tr, ]), y[tr])
  pred_ls <- as.numeric(cbind(1, X0[te, ]) %*% ls_fit$coefficients)
  rows$least_squares <- data.frame(split = r, method = "least_squares", mse = mean((y[te] - pred_ls)^2),
                                   terms = q, mains = q, inters = 0L, viol_strong = 0L, index_min = NA,
                                   nlambda = NA, all_certified = NA, path_uncertified = NA, fold_points = NA,
                                   fold_uncertified = NA, uncert_max_kkt = NA, uncert_max_gap = NA,
                                   min_uncertified = NA)
  rows$mean_only <- data.frame(split = r, method = "mean_only", mse = mean((y[te] - mean(y[tr]))^2),
                               terms = 0L, mains = 0L, inters = 0L, viol_strong = 0L, index_min = NA,
                               nlambda = NA, all_certified = NA, path_uncertified = NA, fold_points = NA,
                               fold_uncertified = NA, uncert_max_kkt = NA, uncert_max_gap = NA,
                               min_uncertified = NA)
  split_rows[[r]] <- do.call(rbind, rows)
  if (r %% 5L == 0L || quick) cat("split", r, "\n")
}
splits <- do.call(rbind, split_rows); rownames(splits) <- NULL
print(stats::aggregate(cbind(mse, terms, inters, viol_strong) ~ method, splits, mean))

if (reuse_timing) {
  timing <- prev$timing; timing_quiet <- prev$meta$timing_quiet
  waited <- prev$meta$timing_waited; load_before <- prev$meta$load_before_timing
  print(timing)
} else {
## Timing: wall time at default settings, medians of n_time runs on the full data.
## Wait (up to 3 hours) until no other R process or benchmark job is running.
other_r <- function() {
  # R binaries (other than this one) and other benchmark jobs
  pids <- suppressWarnings(system("pgrep -f '[e]xec/R|[e]xp13_meb|[e]xp14_meb|[b]ench_cell|[b]ench_pgtn'", intern = TRUE))
  setdiff(as.integer(pids), Sys.getpid())
}
waited <- 0
while (length(other_r()) && waited < 10800) { Sys.sleep(600); waited <- waited + 600 }
timing_quiet <- length(other_r()) == 0L
load_before <- tryCatch(system("sysctl -n vm.loadavg", intern = TRUE), error = function(e) NA_character_)
cat("timing: waited", waited, "s, quiet", timing_quiet, "load", load_before, "\n")
timing <- list()
for (m in sn_methods_run) {
  timing[[length(timing) + 1L]] <- data.frame(
    method = m, task = c("cv.sparsenal, 10 folds", "one path"),
    seconds = c(median_time(function() cv_fit(m, des$x, des$y, foldid), n_time),
                median_time(function() path_fit(m, des$x, des$y), n_time)),
    points = length(cvfits[[m]]$lambda))
}
timing[[length(timing) + 1L]] <- data.frame(
  method = "hierNet", task = c("hierNet.path + hierNet.cv, 10 folds", "hierNet.path"),
  seconds = c(median_time(function() hier_fit(X0, y, foldid), n_time),
              median_time(function() utils::capture.output(hierNet.path(X0, y, strong = TRUE, diagonal = FALSE)), n_time)),
  points = length(hn$path$lamlist))
timing <- do.call(rbind, timing)
print(timing)
}

cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_)
meta <- list(n = n, q = q, p = p, n_groups = c(desc = length(G_desc), anc = length(G_anc)),
             rows_D = nrow(og_desc$D), nfold = nfold, n_split = n_split, train_frac = train_frac,
             n_train = round(train_frac * n), threshold = thr, hier_tol = hier_tol, small_cut = small_cut, n_time = n_time, cpu = cpu,
             R = R.version.string, term_names = term_names, pairs = pr,
             data_source = paste("lars", utils::packageVersion("lars"), "diabetes"),
             timing_quiet = timing_quiet, timing_waited = waited, load_before_timing = load_before,
             timing_from = if (reuse_timing) attr(prev, "date") else NA_character_,
             versions = c(sparsenal = as.character(utils::packageVersion("sparsenal")),
                          hierNet = as.character(utils::packageVersion("hierNet")),
                          CVXR = as.character(utils::packageVersion("CVXR"))),
             quick = quick)
seeds <- list(folds = make_seed("overlap", "folds", "full"),
              split = sapply(seq_len(n_split), function(r) make_seed("overlap", "split", r)),
              split_folds = sapply(seq_len(n_split), function(r) make_seed("overlap", "folds", "split", r)))
summary <- list(full = full, reference = reference, splits = splits, timing = timing, meta = meta,
                data_cor = data_cor)
if (quick) {
  odir <- file.path("analysis", "overlap", "output")
  dir.create(odir, showWarnings = FALSE, recursive = TRUE)
  saveRDS(summary, file.path(odir, "quick_summary.rds"))
} else {
  write_results(summary, "overlap", "summary", seed_info = seeds)
}
cat("done\n")
