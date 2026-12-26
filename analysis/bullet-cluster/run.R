# Bullet Cluster study: Chandra X-ray images of the merging galaxy cluster
# 1E 0657-56 (0.8 to 4 keV, 150 x 150 pixels of 2 arcsec), Poisson total
# variation denoising (sparsenal, family = "poisson", penalty = "genlasso" on
# the 4-neighbor grid differences) with a log-exposure offset, tuned by
# Poisson thinning in cv.sparsenal(x = NULL). Fit to the first observation
# (ObsID 554, 2000) alone and scored by Poisson deviance against the nine later
# observations (2002 and 2004), overall and in a sector directed west from
# the bullet (geometry from Markevitch et al. 2002 and ObsID 554 alone);
# comparator a Gaussian kernel ratio estimator whose bandwidth is
# chosen on those held-out observations (and, separately, by thinning). The
# headline map is the fit to the stack of all ten observations.
#
#   Rscript analysis/bullet-cluster/run.R [--quick | --timing-only]
# Run from the package root, one process, under the memory guard (see
# analysis/README.md). Needs sparsenal and igraph.
# --quick uses a 6-value path (down to 0.05 lambda_max) and 3 kernel bandwidths and writes to
# analysis/bullet-cluster/output/ (not read by the article).
# --timing-only reads the existing results file, reruns only the wall times
# (both cross-validations and the kernel bandwidth searches), checks that each
# refit selects the same lambda (or bandwidth) as the stored fit, and rewrites
# only the timing fields and the load, version and hardware records; meant
# for a rerun on an otherwise idle machine.
# Prerequisite: analysis/bullet-cluster/prepare.R (writes the grids).
# Memory: p = 22,500 pixels, D has 44,700 rows; no p x p matrix is formed
# (the kernel smoother uses 150 x 150 matrices). Peak well below 2 GB.
#
# Design (see the README for its history): the later observations enter only
# the scoring of the fits to ObsID 554 and the held-out choices of the kernel
# bandwidth, which the article labels as such. The scoring sector was
# redefined on 2026-11-15, after the first results had been
# seen, from the geometry of Markevitch et al. (2002) and ObsID 554 alone;
# the first draft used a sector drawn on the image of all ten observations
# during exploration.
source(file.path("analysis", "_common.R"))
source(file.path("analysis", "benchmark", "helpers.R"))   # elapsed(), other_r_load()
suppressPackageStartupMessages({
  library(sparsenal)
  library(Matrix)
})
args <- commandArgs(trailingOnly = TRUE)
quick <- "--quick" %in% args
timing_only <- "--timing-only" %in% args
stopifnot(!(quick && timing_only))
logf <- function(...) { cat(...); flush(stdout()) }
load_start <- other_r_load()
uptime_start <- tryCatch(system("uptime", intern = TRUE), error = function(e) NA_character_)

## Data (prepare.R): counts and approximate exposures (seconds) per pixel and
## observation, pixels in the order i (west) fastest, then j (north).
dd <- file.path("vignettes", "articles", "data", "bullet-cluster")
cg <- utils::read.csv(file.path(dd, "counts.csv.gz")); eg <- utils::read.csv(file.path(dd, "exposure.csv.gz"))
obs <- utils::read.csv(file.path(dd, "observations.csv"))
nm <- sprintf("obs%05d", obs$obsid)
C <- as.matrix(cg[, nm]); E <- as.matrix(eg[, nm])
N <- 150L; p <- N * N
stopifnot(nrow(C) == p, identical(cg$i, rep(seq_len(N), N)), all(E > 0), obs$obsid[1] == 554L)
west <- cg$west; north <- cg$north

## Penalty: first differences between 4-neighbor pixels (anisotropic total
## variation), lambda * sum over the 44,700 edges of |beta_i - beta_j|.
id <- matrix(seq_len(p), N, N)
edges <- rbind(cbind(as.vector(id[-N, ]), as.vector(id[-1, ])), cbind(as.vector(id[, -N]), as.vector(id[, -1])))
D <- graph_diff_matrix(edges, p)

## Scoring sector, following Markevitch et al. (2002, Fig. 4: a 120 degree
## sector centered on the bullet and directed west) and using ObsID 554
## alone: the center is the pixel with the largest rate in ObsID 554 smoothed
## by the Gaussian kernel ratio estimator below with h = 3 pixels (the bullet's
## brightness peak); the sector contains the pixels within 60 degrees of due
## west of it, at 0 to 120 arcsec. in_sector() also gives the variants used in
## the sensitivity check.
K3 <- outer(seq_len(N), seq_len(N), function(i, j) stats::dnorm(i - j, sd = 3))
sm554 <- as.vector((K3 %*% matrix(C[, 1], N) %*% t(K3)) / (K3 %*% matrix(E[, 1], N) %*% t(K3)))
ipk <- which.max(sm554)
sector_center <- c(west = west[ipk], north = north[ipk])
in_sector <- function(cw = sector_center[["west"]], cn = sector_center[["north"]], half = 60,
                      r1 = 0, r2 = 120, dir = 0) {
  rr <- sqrt((west - cw)^2 + (north - cn)^2); ang <- atan2(north - cn, west - cw) * 180 / pi
  d <- ((ang - dir + 180) %% 360) - 180
  abs(d) <= half & rr >= r1 & rr <= r2
}
sector <- in_sector()
sector_r <- sqrt((west - sector_center[["west"]])^2 + (north - sector_center[["north"]])^2)

## Measures. Poisson deviance of held-out counts y against expected counts
## c * rate * exposure, with one normalization c per map and held-out set
## chosen to match the total counts (c = sum(y) / sum(rate * exposure)): the
## overall normalization of the later observations differs from that of 2000
## through calibration and background, which the exposure model ignores. The
## sector deviance uses the same normalization as the whole image.
pdev <- function(y, mu) 2 * sum(ifelse(y > 0, y * log(y / mu), 0) - (y - mu))
held_dev <- function(rate, y, e) {
  c0 <- sum(y) / sum(rate * e); mu <- c0 * rate * e
  c(overall = pdev(y, mu), sector = pdev(y[sector], mu[sector]), scale = c0)
}
later <- 2:ncol(C)
Cl <- rowSums(C[, later]); El <- rowSums(E[, later])
per_obs_dev <- function(rate) vapply(later, function(k) held_dev(rate, C[, k], E[, k])[["overall"]], 0)

## Fused regions: connected components of the grid after removing the edges
## whose fitted log-rate difference exceeds 1e-8 (1 + max |log rate|).
n_regions <- function(u) {
  fused <- abs(u[edges[, 2]] - u[edges[, 1]]) <= 1e-8 * (1 + max(abs(u)))
  g <- igraph::graph_from_edgelist(edges[fused, , drop = FALSE], directed = FALSE)
  g <- igraph::add_vertices(g, max(0L, p - igraph::vcount(g)))
  igraph::components(g)$no
}

## Poisson total variation, tuned by Poisson thinning (K = 5 parts, the
## default), on a path of nlambda values from lambda_max down to
## lambda.min.ratio * lambda_max. The thinning draws use the R random number
## stream, seeded with make_seed() before each call.
nlambda <- if (quick) 6L else 30L
lmr <- if (quick) c("554" = 0.05, stack = 0.05) else c("554" = 0.01, stack = 0.002)
fit_tv <- function(y, e, key) {
  set.seed(make_seed("bullet-cluster", "thinning", key))
  cv.sparsenal(NULL, y, family = "poisson", penalty = "genlasso", D = D, offset = log(e),
               nlambda = nlambda, lambda.min.ratio = lmr[[key]])
}
tv_summary <- function(cv) {
  f <- cv$sparsenal.fit; jm <- cv$index[["min"]]
  dg <- sparsenal_diagnostics(f); fd <- cv$fold_diagnostics
  U <- sweep(as.matrix(f$beta), 2, f$a0, "+")                 # log rate per second per pixel
  mx <- function(v) if (length(v) && any(is.finite(v))) max(v[is.finite(v)]) else NA_real_
  list(lambda = f$lambda, index = jm, lambda.min = cv$lambda.min, nlambda = length(f$lambda),
       at_path_end = jm %in% c(1L, length(f$lambda)), cvm = cv$cvm, eligible = cv$eligible,
       certified = f$certified, fold_points = length(fd$certified), fold_certified = sum(fd$certified),
       selected_certified = isTRUE(f$certified[jm]), kkt = f$kkt,
       max_residual = mx(dg$residual[dg$certified]), max_gap = mx(dg$relative_gap[dg$certified]),
       tolerance = dg$tolerance[1], threads = cv$workflow_spec$threads,
       lambda_map = sqrt(5 / 4), log_rate = U)
}

## Gaussian kernel ratio estimator: rate = (K C K') / (K E K') with a
## separable Gaussian kernel of standard deviation h pixels (no edge
## correction is needed for a ratio). Bandwidth grid fixed before scoring.
hgrid <- if (quick) c(1, 1.5, 2) else exp(seq(log(0.5), log(6), length.out = 25))
kmat <- function(h) outer(seq_len(N), seq_len(N), function(i, j) stats::dnorm(i - j, sd = h))
kernel_rate <- function(cnt, e, h) {
  K <- kmat(h); as.vector((K %*% matrix(cnt, N) %*% t(K)) / (K %*% matrix(e, N) %*% t(K)))
}
## Bandwidth by Poisson thinning on ObsID 554 alone (the same construction as
## the package's: 5 multinomial parts, fit on four, deviance of the fifth
## against rate * e / 5); no map to the full data is applied.
kernel_thin <- function(y, e, seed) {
  set.seed(seed)
  parts <- t(vapply(y, function(n) as.vector(stats::rmultinom(1, n, rep(0.2, 5))), numeric(5)))
  dv <- vapply(hgrid, function(h) sum(vapply(1:5, function(k)
    pdev(parts[, k], kernel_rate(y - parts[, k], e * 4 / 5, h) * e / 5), 0)), 0)
  list(dev = dv, h = hgrid[which.min(dv)])
}

out_root <- if (quick) file.path("analysis", "bullet-cluster", "output") else NULL
save_res <- function(res, seed_info) {
  if (quick) {
    dir.create(out_root, recursive = TRUE, showWarnings = FALSE)
    attr(res, "seed_info") <- seed_info
    saveRDS(res, file.path(out_root, "quick_summary.rds"))
  } else write_results(res, "bullet-cluster", "summary", seed_info = seed_info)
}
meta_now <- function() list(
  cpu = tryCatch(system("sysctl -n machdep.cpu.brand_string", intern = TRUE), error = function(e) NA_character_),
  R = R.version.string,
  versions = vapply(c("sparsenal", "Matrix", "igraph"), function(k) as.character(utils::packageVersion(k)), ""),
  other_r_load_start = load_start, other_r_load_end = other_r_load(), uptime_start = uptime_start,
  uptime_end = tryCatch(system("uptime", intern = TRUE), error = function(e) NA_character_))

## --timing-only: rerun the timed steps on the stored results, check the
## selections, rewrite only the timing fields, and stop.
if (timing_only) {
  res <- read_results("bullet-cluster", "summary")
  t1 <- elapsed(function() fit_tv(C[, 1], E[, 1], "554"))
  stopifnot(isTRUE(all.equal(t1$value$sparsenal.fit$lambda, res$tv554$lambda)),
            t1$value$index[["min"]] == res$tv554$index)
  res$tv554$seconds <- t1$seconds; res$tv554$threads <- t1$value$workflow_spec$threads
  t2 <- elapsed(function() fit_tv(rowSums(C), rowSums(E), "stack"))
  stopifnot(isTRUE(all.equal(t2$value$sparsenal.fit$lambda, res$stack$lambda)),
            t2$value$index[["min"]] == res$stack$index)
  res$stack$seconds <- t2$seconds; res$stack$threads <- t2$value$workflow_spec$threads
  t3 <- elapsed(function() kernel_thin(C[, 1], E[, 1], res$kernel$thin_seed))
  stopifnot(t3$value$h == res$kernel$h_thin)
  res$kernel$seconds_thin <- t3$seconds
  t4 <- elapsed(function() vapply(hgrid, function(h) held_dev(kernel_rate(C[, 1], E[, 1], h), Cl, El)[["overall"]], 0))
  stopifnot(hgrid[which.min(t4$value)] == res$kernel$h_held)
  res$kernel$seconds_held <- t4$seconds
  stopifnot(identical(as.character(utils::packageVersion("igraph")), res$meta$versions[["igraph"]]))
  res$meta[names(meta_now())] <- meta_now()
  res$meta$timing_rerun <- format(Sys.time(), "%Y-%m-%d %H:%M:%S %Z")
  write_results(res, "bullet-cluster", "summary", seed_info = attr(res, "seed_info"))
  logf(sprintf("timing-only done: 554 %.1f s, stack %.1f s, kernel %.2f / %.2f s\n",
               res$tv554$seconds, res$stack$seconds, res$kernel$seconds_thin, res$kernel$seconds_held))
  quit(save = "no")
}

seed_info <- list(thin_554 = make_seed("bullet-cluster", "thinning", "554"),
                  thin_stack = make_seed("bullet-cluster", "thinning", "stack"),
                  kernel_thin = make_seed("bullet-cluster", "kernel-thinning", "554"),
                  exposure = stats::setNames(obs$exposure_seed, obs$obsid))
stopifnot(!any(unlist(seed_info) == 42L))

## 1. ObsID 554 alone.
logf("ObsID 554: thinning CV\n")
t1 <- elapsed(function() fit_tv(C[, 1], E[, 1], "554"))
tv <- tv_summary(t1$value); tv$seconds <- t1$seconds
R554 <- exp(tv$log_rate)
hd <- t(apply(R554, 2, held_dev, y = Cl, e = El))
tv$held <- data.frame(lambda = tv$lambda, overall = hd[, "overall"], sector = hd[, "sector"], scale = hd[, "scale"],
                      regions = apply(tv$log_rate, 2, n_regions))
tv$oracle_index <- which.min(hd[, "overall"]); tv$oracle_sector_index <- which.min(hd[, "sector"])
tv$per_obs <- rbind(selected = per_obs_dev(R554[, tv$index]), oracle = per_obs_dev(R554[, tv$oracle_index]))
logf(sprintf("  %.1f s; lambda.min %.4g (index %d of %d), oracle index %d (sector %d); certified %d/%d, folds %d/%d, eligible %d\n",
             tv$seconds, tv$lambda.min, tv$index, tv$nlambda, tv$oracle_index, tv$oracle_sector_index,
             sum(tv$certified), tv$nlambda, tv$fold_certified, tv$fold_points, sum(tv$eligible)))
print(signif(tv$held, 6))

## 2. Kernel comparator on ObsID 554: held-out bandwidth and thinning bandwidth.
logf("kernel\n")
kd <- t(vapply(hgrid, function(h) held_dev(kernel_rate(C[, 1], E[, 1], h), Cl, El), numeric(3)))
t4 <- elapsed(function() vapply(hgrid, function(h) held_dev(kernel_rate(C[, 1], E[, 1], h), Cl, El)[["overall"]], 0))
t3 <- elapsed(function() kernel_thin(C[, 1], E[, 1], seed_info$kernel_thin))
kern <- list(h = hgrid, held = data.frame(h = hgrid, overall = kd[, "overall"], sector = kd[, "sector"], scale = kd[, "scale"]),
             h_held = hgrid[which.min(kd[, "overall"])], h_held_sector = hgrid[which.min(kd[, "sector"])],
             thin_dev = t3$value$dev, h_thin = t3$value$h, thin_seed = seed_info$kernel_thin,
             seconds_thin = t3$seconds, seconds_held = t4$seconds)
kern$per_obs <- rbind(held = per_obs_dev(kernel_rate(C[, 1], E[, 1], kern$h_held)),
                      thin = per_obs_dev(kernel_rate(C[, 1], E[, 1], kern$h_thin)))
print(signif(kern$held, 6)); logf(sprintf("  h held-out %.3g (sector %.3g), h thinning %.3g\n", kern$h_held, kern$h_held_sector, kern$h_thin))

## 3. Reference: a constant rate (one value for the whole image).
const <- held_dev(rep(sum(C[, 1]) / sum(E[, 1]), p), Cl, El)

## 3b. Sector analyses of the fits to ObsID 554 (fused lasso at the thinning
## choice; kernel at the held-out and thinning bandwidths), each map with its
## whole-image normalization: (i) sensitivity of the sector deviances to the
## sector's center (shifts of 10 arcsec), half-angle, radii and direction;
## (ii) deviances in radial bands of 10 arcsec within the sector; (iii) the
## sector deviance for each later observation with its own normalization.
maps <- list(tv = R554[, tv$index], kernel_held = kernel_rate(C[, 1], E[, 1], kern$h_held),
             kernel_thin = kernel_rate(C[, 1], E[, 1], kern$h_thin))
nus <- vapply(maps, function(r) sum(Cl) / sum(r * El), 0)
sdev <- function(s, y = Cl, e = El, nu = nus) vapply(names(maps), function(k)
  pdev(y[s], nu[[k]] * maps[[k]][s] * e[s]), 0)
variants <- list(list(label = "main", type = "main", args = list()))
for (dw in c(-10, 0, 10)) for (dn in c(-10, 0, 10)) if (dw != 0 || dn != 0)
  variants[[length(variants) + 1]] <- list(label = sprintf("center %+d W %+d N", dw, dn), type = "center",
    args = list(cw = sector_center[["west"]] + dw, cn = sector_center[["north"]] + dn))
for (h in c(20, 30, 45, 90)) variants[[length(variants) + 1]] <- list(label = sprintf("half-angle %d", h), type = "half", args = list(half = h))
for (rg in list(c(0, 60), c(0, 90), c(0, 150), c(10, 120))) variants[[length(variants) + 1]] <-
  list(label = sprintf("radii %d-%d", rg[1], rg[2]), type = "radii", args = list(r1 = rg[1], r2 = rg[2]))
for (dir in seq(60, 300, 60)) variants[[length(variants) + 1]] <- list(label = sprintf("direction %d", dir), type = "direction", args = list(dir = dir))
sens <- do.call(rbind, lapply(variants, function(v) {
  s <- do.call(in_sector, v$args); d <- sdev(s)
  data.frame(label = v$label, type = v$type, n_pixels = sum(s), tv = d[["tv"]],
             kernel_held = d[["kernel_held"]], kernel_thin = d[["kernel_thin"]])
}))
print(sens, digits = 6)
bands <- do.call(rbind, lapply(seq(0, 110, 10), function(r0) {
  s <- sector & sector_r >= r0 & sector_r < r0 + 10; d <- sdev(s)
  data.frame(r1 = r0, r2 = r0 + 10, n_pixels = sum(s), tv = d[["tv"]], kernel_held = d[["kernel_held"]],
             kernel_thin = d[["kernel_thin"]])
}))
print(bands, digits = 6)
sec_obs <- do.call(rbind, lapply(later, function(k) {
  nk <- vapply(maps, function(r) sum(C[, k]) / sum(r * E[, k]), 0)
  d <- sdev(sector, C[, k], E[, k], nk)
  data.frame(obsid = obs$obsid[k], tv = d[["tv"]], kernel_held = d[["kernel_held"]], kernel_thin = d[["kernel_thin"]])
}))
print(sec_obs, digits = 6)

## 4. The stack of all ten observations: the headline map.
logf("stack: thinning CV\n")
t2 <- elapsed(function() fit_tv(rowSums(C), rowSums(E), "stack"))
st <- tv_summary(t2$value); st$seconds <- t2$seconds
st$regions <- n_regions(st$log_rate[, st$index])
logf(sprintf("  %.1f s; lambda.min %.4g (index %d of %d), certified %d/%d, folds %d/%d, regions %d\n",
             st$seconds, st$lambda.min, st$index, st$nlambda, sum(st$certified), st$nlambda,
             st$fold_certified, st$fold_points, st$regions))

## Keep the log-rate maps needed by the article (selected and oracle for 554,
## selected for the stack); drop the full paths.
tv$map_selected <- tv$log_rate[, tv$index]; tv$map_oracle <- tv$log_rate[, tv$oracle_index]
st$map_selected <- st$log_rate[, st$index]
tv$log_rate <- NULL; st$log_rate <- NULL

res <- list(tv554 = tv, kernel = kern, constant = const, stack = st,
            sector = list(center = sector_center, half_angle = 60, r = c(0, 120), n_pixels = sum(sector),
                          peak_bandwidth = 3, sensitivity = sens, bands = bands, per_obs = sec_obs),
            totals = list(counts = colSums(C), exposure_max = apply(E, 2, max), counts_later = sum(Cl),
                          counts_sector_later = sum(Cl[sector])),
            meta = c(list(N = N, p = p, n_edges = nrow(edges), nlambda = nlambda, lambda.min.ratio = lmr,
                          K = 5L, hgrid = hgrid, quick = quick), meta_now()))
save_res(res, seed_info)
logf("done\n")
