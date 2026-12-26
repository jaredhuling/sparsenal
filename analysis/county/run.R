# County study: graph fusion of the 2013 to 2016 change in the percentage of
# uninsured adults (18 to 64) over the county adjacency graph, and the fitted
# jumps at Medicaid-expansion borders against same-policy (placebo) state lines.
#
#   Rscript analysis/county/run.R [--quick]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal, genlasso, igraph and CVXR (with the
# CLARABEL solver). --quick fits the fused lasso and genMCP only, skips TWIN,
# genlasso and repeated timings, uses 199 permutations, and writes to
# analysis/county/output/ (not read by the article).
# Prerequisite: analysis/county/prepare.R (writes the data files).
# Memory: p = 3,108 and 8,890 edges; D is sparse. The genlasso path to the
# selected lambda (about 11,500 steps) stores its dual and primal paths, about
# 1.2 GB; everything else is far below that.
source(file.path("analysis", "_common.R"))
suppressPackageStartupMessages({
  library(sparsenal)
})
quick <- "--quick" %in% commandArgs(trailingOnly = TRUE)
n_time <- if (quick) 1L else 5L
n_perm <- if (quick) 199L else 9999L
K <- 5L                                      # thinning parts, the package default

ddir <- file.path("vignettes", "articles", "data", "county")
d <- utils::read.csv(file.path(ddir, "county_change.csv"),
                     colClasses = c(fips = "character", state_fips = "character"))
E <- utils::read.csv(file.path(ddir, "county_edges.csv"), colClasses = c(from = "character", to = "character"))
states <- utils::read.csv(file.path(ddir, "states.csv"), colClasses = c(state_fips = "character"))
stopifnot(nrow(d) == 3108L, nrow(E) == 8890L, !is.unsorted(d$fips))
y <- d$change; p <- length(y)
i1 <- match(E$from, d$fips); i2 <- match(E$to, d$fips)
D <- graph_diff_matrix(cbind(i1, i2), p)
s1 <- substr(E$from, 1, 2); s2 <- substr(E$to, 1, 2)
cross <- s1 != s2
touches_la <- s1 == "22" | s2 == "22"

elapsed <- function(expr) { t0 <- proc.time()[["elapsed"]]; force(expr); proc.time()[["elapsed"]] - t0 }
median_time <- function(f, reps) stats::median(vapply(seq_len(reps), function(r) elapsed(f()), 0))
beta_at <- function(fit, j) as.numeric(as.matrix(fit$beta)[, j])
objective <- function(b, lam) 0.5 * sum((y - b)^2) + lam * sum(abs(b[i2] - b[i1]))
# An edge carries a fitted jump when its fitted difference exceeds this
# tolerance (the one cv.sparsenal() uses to count fused regions for SURE).
jump_tol <- function(b) 1e-8 * (1 + max(abs(b)))
n_regions <- function(b) {
  fused <- abs(b[i2] - b[i1]) <= jump_tol(b)
  g <- igraph::graph_from_edgelist(cbind(i1[fused], i2[fused]), directed = FALSE)
  g <- igraph::add_vertices(g, max(0L, p - igraph::vcount(g)))
  igraph::components(g)$no
}

## Border statistics, defined before any fit was examined (README, "Estimand").
# For values b on the counties: by edge class, the number of edges, the mean
# absolute difference across the edge and the fraction of edges with a nonzero
# difference; then the same with the edges touching Louisiana removed.
border_stats <- function(b, keep = rep(TRUE, nrow(E))) {
  a <- abs(b[i2] - b[i1]); nz <- a > jump_tol(b)
  do.call(rbind, lapply(c("policy", "placebo", "within"), function(t) {
    k <- E$type == t & keep
    data.frame(type = t, edges = sum(k), mean_abs = mean(a[k]), frac_jump = mean(nz[k]))
  }))
}
# Permutation reference: expansion labels permuted across the 49 jurisdictions
# (29 expansion, 20 not), the values b held fixed. Statistic: mean absolute
# difference over policy edges minus that over placebo edges.
ex_obs <- setNames(states$expansion, states$state_fips)
perm_stat <- function(a, ex) {
  pol <- cross & ex[s1] != ex[s2]; pla <- cross & ex[s1] == ex[s2]
  mean(a[pol]) - mean(a[pla])
}
perm_test <- function(b, seed) {
  a <- abs(b[i2] - b[i1])
  obs <- perm_stat(a, ex_obs)
  set.seed(seed)
  null <- vapply(seq_len(n_perm), function(r) perm_stat(a, setNames(sample(ex_obs), names(ex_obs))), 0)
  list(observed = obs, null = null, p_value = (1 + sum(null >= obs)) / (n_perm + 1))
}
pair_table <- function(b) {
  a <- abs(b[i2] - b[i1])
  key <- paste(pmin(s1, s2), pmax(s1, s2))[cross]
  ab <- states$abbr[match(c(pmin(s1, s2)[cross]), states$state_fips)]
  bb <- states$abbr[match(c(pmax(s1, s2)[cross]), states$state_fips)]
  out <- aggregate(data.frame(mean_abs = a[cross], edges = 1), by = list(pair = key), FUN = sum)
  out$mean_abs <- out$mean_abs / out$edges
  out$label <- paste(ab, bb, sep = "-")[match(out$pair, key)]
  out$type <- E$type[cross][match(out$pair, key)]
  out[order(out$type, -out$mean_abs), ]
}

## Fits: each penalty tuned by Gaussian data thinning (K = 5, sigma by the
## package's MAD estimate), seeds from make_seed().
penalties <- c(fused = "genlasso", genmcp = "genmcp", twin = "gentwin.b")
if (quick) penalties <- penalties[1:2]
fits <- list(); theta <- list(raw = y); cvs <- list()
for (m in names(penalties)) {
  seed <- make_seed("county", m, "thin")
  set.seed(seed)
  t_cv <- elapsed(cv <- suppressWarnings(cv.sparsenal(NULL, y, penalty = penalties[[m]], D = D, nfolds = K)))
  fit <- cv$sparsenal.fit
  dg <- sparsenal_diagnostics(fit)
  j <- cv$index[["min"]]
  b <- beta_at(fit, j)
  theta[[m]] <- b
  cvs[[m]] <- cv
  fits[[m]] <- list(penalty = penalties[[m]], seed = seed, seconds_cv = t_cv,
                    lambda = fit$lambda, cvm = cv$cvm, cvsd = cv$cvsd, index = cv$index,
                    lambda.min = cv$lambda.min, nlambda = length(fit$lambda),
                    tau = if (is.null(cv$tau.min)) NA_real_ else cv$tau.min,
                    sigma = cv$workflow_spec$sigma, eligible = sum(cv$eligible),
                    certified = sum(dg$certified), max_residual = max(dg$residual),
                    residual_at_min = dg$residual[j], tolerance = dg$tolerance[1],
                    fold_certified = sum(cv$fold_diagnostics$certified),
                    fold_points = length(cv$fold_diagnostics$certified),
                    regions = n_regions(b), border = border_stats(b),
                    border_no_la = border_stats(b, !touches_la))
  cat(sprintf("%s: lambda.min %.4f (index %d of %d), certified %d/%d, folds %d/%d, regions %d, %.1f s\n",
              m, cv$lambda.min, j, length(fit$lambda), sum(dg$certified), nrow(dg),
              fits[[m]]$fold_certified, fits[[m]]$fold_points, fits[[m]]$regions, t_cv))
}
# SURE for the fused lasso on the same path, with the same sigma estimate.
cv_sure <- cv.sparsenal(NULL, y, penalty = "genlasso", D = D, method = "sure", lambda = fits$fused$lambda)
j_sure <- cv_sure$index[["min"]]
theta$fused_sure <- beta_at(cv_sure$sparsenal.fit, j_sure)
fits$fused$sure <- list(index = j_sure, lambda.min = cv_sure$lambda.min, sigma = cv_sure$workflow_spec$sigma,
                        regions = n_regions(theta$fused_sure), border = border_stats(theta$fused_sure))

## Sensitivity: weighted fused lasso. SAHIE publishes a 90 percent margin of
## error for each county and year; s_i = sqrt(moe13^2 + moe16^2) / 1.645
## approximates the standard error of the change (an upper bound by the
## Census SAHIE guidance, as it ignores correlation between years).
## cv.sparsenal() does not take observation weights for x = NULL, so this
## script thins by hand with the known s_i: y_k = y / K + e_k - mean_j e_j with
## e_k ~ N(0, diag(s^2) / K), which makes the K parts independent when the
## noise sd of county i is s_i; fold k fits K / (K - 1) (y - y_k) with weights
## w_i proportional to 1 / s_i^2 (mean 1) and scores sum_i w_i (K y_ik - b_i)^2;
## the selection is mapped by sqrt((K - 1) / K), as in the package.
s <- d$se_change
w <- (1 / s^2) / mean(1 / s^2)
fit_w <- sparsenal(NULL, y, penalty = "genlasso", D = D, weights = w)
seed_w <- make_seed("county", "weighted", "thin")
set.seed(seed_w)
Ew <- matrix(stats::rnorm(p * K, sd = rep(s / sqrt(K), K)), p, K)
pieces <- y / K + (Ew - rowMeans(Ew))
master <- fit_w$lambda
loss_w <- matrix(NA_real_, length(master), K); cert_w <- matrix(FALSE, length(master), K)
for (k in seq_len(K)) {
  fk <- sparsenal(NULL, K / (K - 1) * (y - pieces[, k]), penalty = "genlasso", D = D, weights = w,
                  lambda = master, control = list(fdev = 0, devmax = 2), dfmax = -1L)
  Bk <- as.matrix(fk$beta); nk <- ncol(Bk)
  loss_w[seq_len(nk), k] <- colSums(w * (K * pieces[, k] - Bk)^2) / p
  cert_w[seq_len(nk), k] <- fk$certified[seq_len(nk)]
}
cvm_w <- rowMeans(loss_w)
eligible_w <- fit_w$certified & apply(cert_w, 1L, all)
j_tr <- which.min(ifelse(eligible_w, cvm_w, Inf))
j_w <- which.min(abs(log(master) - log(master[j_tr] * sqrt((K - 1) / K))))
theta$weighted <- beta_at(fit_w, j_w)
dgw <- sparsenal_diagnostics(fit_w)
fits$weighted <- list(seed = seed_w, lambda = master, cvm = cvm_w, index = j_w, index_train = j_tr,
                      lambda.min = master[j_w], nlambda = length(master), certified = sum(dgw$certified),
                      max_residual = max(dgw$residual), fold_certified = sum(cert_w),
                      fold_points = length(cert_w), regions = n_regions(theta$weighted),
                      border = border_stats(theta$weighted), weight_range = range(w),
                      se_quantiles = stats::quantile(s, c(0, 0.1, 0.5, 0.9, 1)))
cat(sprintf("weighted: lambda %.4f (index %d of %d), certified %d/%d, folds %d/%d\n", master[j_w], j_w,
            length(master), fits$weighted$certified, nrow(dgw), sum(cert_w), length(cert_w)))

## Border statistics for every set of values, permutation references, pairs.
border <- lapply(theta, border_stats)
border_no_la <- lapply(theta, border_stats, keep = !touches_la)
perm <- lapply(names(theta), function(m) perm_test(theta[[m]], make_seed("county", "perm", m)))
names(perm) <- names(theta)
perm_summary <- data.frame(values = names(perm), observed = vapply(perm, `[[`, 0, "observed"),
                           null_q95 = vapply(perm, function(z) unname(stats::quantile(z$null, 0.95)), 0),
                           null_max = vapply(perm, function(z) max(z$null), 0),
                           p_value = vapply(perm, `[[`, 0, "p_value"), row.names = NULL)
print(perm_summary)
pairs <- list(raw = pair_table(theta$raw), fused = pair_table(theta$fused))

## Accuracy at the fused-lasso selection: objective against two other solvers
## of the same problem, (1/2) ||y - b||^2 + lambda ||D b||_1.
lam <- fits$fused$lambda.min
b_sn <- theta$fused
acc <- list(lambda = lam, sparsenal = objective(b_sn, lam))
if (has_cvxr <- requireNamespace("CVXR", quietly = TRUE)) {
  cvx_solve <- function(tight) {
    bv <- CVXR::Variable(p)
    pr <- CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - bv) + lam * CVXR::p_norm(bv[i2] - bv[i1], 1)))
    val <- if (tight) CVXR::psolve(pr, solver = "CLARABEL", tol_gap_abs = 1e-12, tol_gap_rel = 1e-12, tol_feas = 1e-12)
           else CVXR::psolve(pr, solver = "CLARABEL")
    as.numeric(CVXR::value(bv))
  }
  b_ref <- cvx_solve(TRUE)
  b_cvx <- cvx_solve(FALSE)
  acc$reference <- objective(b_ref, lam)
  acc$cvxr_default <- objective(b_cvx, lam)
  acc$max_abs_diff_ref <- max(abs(b_sn - b_ref))
  acc$cvxr_version <- as.character(utils::packageVersion("CVXR"))
}

## Timing. sparsenal: the default path, the path from the top of the grid to
## the selected lambda, and a single fit at it; cv.sparsenal() as run above.
## genlasso: fusedlasso() on the graph, its exact path from the top down to the
## selected lambda (minlam), coefficients there by coef(). CVXR: one solve at
## the selected lambda with CLARABEL at its default tolerances.
grid_to_min <- fits$fused$lambda[seq_len(fits$fused$index[["min"]])]
timing <- data.frame(
  task = c("sparsenal: default path", "sparsenal: path to the selected lambda",
           "sparsenal: one lambda (the selected)", "cv.sparsenal: path and thinning (fused lasso)"),
  seconds = c(median_time(function() sparsenal(NULL, y, penalty = "genlasso", D = D), n_time),
              median_time(function() sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = grid_to_min), n_time),
              median_time(function() sparsenal(NULL, y, penalty = "genlasso", D = D, lambda = lam), n_time),
              fits$fused$seconds_cv),
  runs = c(n_time, n_time, n_time, 1L), stringsAsFactors = FALSE)
if (has_cvxr) {
  timing <- rbind(timing, data.frame(task = "CVXR (CLARABEL, defaults): one lambda",
                                     seconds = median_time(function() cvx_solve(FALSE), n_time), runs = n_time))
}
gl <- NULL
if (!quick && requireNamespace("genlasso", quietly = TRUE)) {
  g <- igraph::graph_from_edgelist(cbind(i1, i2), directed = FALSE)
  n_gl <- 3L
  gl_secs <- numeric(0)
  for (r in seq_len(n_gl)) {
    t_gl <- elapsed(gpath <- genlasso::fusedlasso(y, graph = g, maxsteps = 100000L, minlam = lam))
    gl_secs <- c(gl_secs, t_gl)
    if (r < n_gl) rm(gpath); gc()
  }
  b_gl <- as.numeric(stats::coef(gpath, lambda = lam)$beta)
  gl <- list(steps = length(gpath$lambda), min_lambda = min(gpath$lambda), seconds = gl_secs,
             objective = objective(b_gl, lam), max_abs_diff_sn = max(abs(b_gl - b_sn)),
             version = as.character(utils::packageVersion("genlasso")))
  acc$genlasso <- gl$objective
  timing <- rbind(timing, data.frame(task = "genlasso: fusedlasso() path to the selected lambda",
                                     seconds = stats::median(gl_secs), runs = n_gl))
  rm(gpath); gc()
}
print(timing)
print(unlist(acc))

cpu <- tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_)
vers <- c(sparsenal = as.character(utils::packageVersion("sparsenal")),
          igraph = as.character(utils::packageVersion("igraph")))
if (has_cvxr) vers <- c(vers, CVXR = acc$cvxr_version,
                        clarabel = as.character(utils::packageVersion("clarabel")))
if (!is.null(gl)) vers <- c(vers, genlasso = gl$version)
meta <- list(p = p, edges = nrow(E), edge_types = table(E$type), states = nrow(states),
             expansion_states = sum(states$expansion == "Y"), K = K, n_perm = n_perm,
             cpu = cpu, R = R.version.string, versions = vers, quick = quick)
summary <- list(fits = fits, theta = theta, border = border, border_no_la = border_no_la,
                perm = perm_summary, perm_null = lapply(perm, `[[`, "null"), pairs = pairs,
                accuracy = acc, genlasso = gl, timing = timing, meta = meta)
seeds <- list(thin = sapply(names(penalties), function(m) make_seed("county", m, "thin")),
              weighted = seed_w, perm = sapply(names(theta), function(m) make_seed("county", "perm", m)))
if (quick) {
  odir <- file.path("analysis", "county", "output")
  dir.create(odir, showWarnings = FALSE, recursive = TRUE)
  saveRDS(summary, file.path(odir, "quick_summary.rds"))
} else {
  write_results(summary, "county", "summary", seed_info = seeds)
}
cat("done\n")
