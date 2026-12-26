# Scoring helpers for the Coriell study. Functions only; no side effects.
# The rule was fixed before any method was scored (see README.md).

TOL_EDGES <- 2L   # a fitted change point matches a true breakpoint within 2 edges
STEP_EPS <- 1e-4  # fitted values differing by more than this form a change point

# Chain difference operator: one row per pair of consecutive clones on the same
# chromosome, none across chromosome boundaries.
chain_D <- function(chrom) {
  p <- length(chrom); keep <- which(chrom[-1] == chrom[-p])
  Matrix::sparseMatrix(i = rep(seq_along(keep), 2), j = c(keep, keep + 1),
                       x = rep(c(-1, 1), each = length(keep)), dims = c(length(keep), p))
}

# Truth level of each clone: the median ratio over the clones of its state.
truth_level <- function(y, state) {
  lev <- tapply(y, state, stats::median)
  unname(lev[as.character(state)])
}

# Edge index e joins clones e and e + 1; only within-chromosome edges count.
.edges <- function(chrom) which(chrom[-1] == chrom[-length(chrom)])

# One-to-one greedy matching of fitted change points to true breakpoints by
# distance (in edges, same chromosome), within TOL_EDGES.
match_breaks <- function(true_e, fit_e, chrom, tol = TOL_EDGES) {
  matched_true <- logical(length(true_e)); matched_fit <- logical(length(fit_e))
  if (length(true_e) && length(fit_e)) {
    pairs <- expand.grid(t = seq_along(true_e), f = seq_along(fit_e))
    pairs$dist <- abs(true_e[pairs$t] - fit_e[pairs$f])
    pairs <- pairs[pairs$dist <= tol & chrom[true_e[pairs$t]] == chrom[fit_e[pairs$f]], ]
    pairs <- pairs[order(pairs$dist, pairs$t), ]
    for (k in seq_len(nrow(pairs))) {
      if (!matched_true[pairs$t[k]] && !matched_fit[pairs$f[k]]) {
        matched_true[pairs$t[k]] <- TRUE; matched_fit[pairs$f[k]] <- TRUE
      }
    }
  }
  list(true = matched_true, fit = matched_fit)
}

score_fit <- function(beta, chrom, state, mu, sigma) {
  e <- .edges(chrom)
  true_e <- e[state[e + 1] != state[e]]
  jump <- abs(beta[e + 1] - beta[e])
  fit_e <- e[jump > STEP_EPS]
  fit_jump <- abs(beta[fit_e + 1] - beta[fit_e])
  mt <- match_breaks(true_e, fit_e, chrom)
  false_jump <- fit_jump[!mt$fit]
  data.frame(true_breaks = length(true_e), detected = sum(mt$true),
             change_points = length(fit_e), false = sum(!mt$fit),
             false_gt_2sigma = sum(false_jump > 2 * sigma),
             rmse = sqrt(mean((beta - mu)^2)))
}

# For each aberration (a maximal run of nonzero state on one chromosome), the
# observed shift (truth level minus the strain's normal level) and each fit's
# shift (mean fit over the run minus the normal level).
region_table <- function(chrom, state, mu, betas) {
  normal <- stats::median(mu[state == 0])
  run <- cumsum(c(1, diff(state) != 0 | diff(chrom) != 0))
  ids <- unique(run[state != 0])
  if (!length(ids)) return(NULL)
  do.call(rbind, lapply(ids, function(r) {
    k <- run == r
    out <- data.frame(chromosome = chrom[k][1], state = state[k][1], clones = sum(k),
                      observed_shift = mean(mu[k]) - normal)
    for (m in names(betas)) out[[paste0("shift_", m)]] <- mean(betas[[m]][k]) - normal
    out
  }))
}
