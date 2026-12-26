# The x = NULL polish solves the reduced problem by projection (identity branch
# of genlasso_polish.h); an explicit x = diag(p) takes the general dense-basis
# branch. Both define the same problem, so they must accept the same points and
# return the same coefficients. Polish is not attempted for gamma > 0
# (genlasso_polish.h returns early), so only gamma = 0 is checked.

polish_pair <- function(D, y, gamma) {
  fit <- sparsenal(NULL, y, penalty = "genlasso", D = D, gamma = gamma,
                   nlambda = 6, tol = 1e-4)
  # sparsenal() has already polished its path; perturb it so polish has work.
  B <- as.matrix(fit$beta)
  B <- B + 1e-7 * matrix(rnorm(length(B)), nrow(B))
  a0 <- rep(0, ncol(B)); kkt <- rep(Inf, ncol(B))
  pid <- sparsenal:::.genlasso_polish(B, a0, kkt, fit$lambda, NULL, y, D, gamma, 1e-7)
  pd  <- sparsenal:::.genlasso_polish(B, a0, kkt, fit$lambda, diag(length(y)), y, D, gamma, 1e-7)
  list(id = pid, dense = pd)
}

graphs <- list(
  chain = function(p) fusion_matrix_1d(p),
  star  = function(p) graph_diff_matrix(cbind(1L, 2:p), p)
)

for (g in names(graphs)) for (gamma in 0) {
  test_that(sprintf("identity polish matches the dense-basis polish (%s, gamma = %g)", g, gamma), {
    set.seed(20261015L + 31L * match(g, names(graphs)) + round(10 * gamma))
    p <- 60
    y <- rep(c(-1, 0, 2), each = p / 3) + rnorm(p, sd = 0.4)
    r <- polish_pair(graphs[[g]](p), y, gamma)
    expect_identical(r$id$polished, r$dense$polished)
    expect_true(any(r$id$polished))
    k <- r$id$polished
    expect_lt(max(abs(r$id$beta[, k] - r$dense$beta[, k])), 1e-8)
    expect_true(all(r$id$kkt[k] <= 1e-7))
  })
}
