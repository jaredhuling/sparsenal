# Selection-row Newton elimination: compare the original projected equations,
# then test path certificates and the explicit dispatch boundary. These tests
# deliberately avoid timing thresholds and do not require an external solver.
.gf_selection_fit <- function(flag, ...) {
  withr::with_envvar(c(SSNAL_GF_SELECTION_NEWTON = flag), sparsenal(...))
}

test_that("selection elimination solves the original projected Newton equations", {
  set.seed(2311201)
  p <- 7L
  # Duplicate membership within a block, overlapping blocks, and an uncovered
  # coefficient exercise the reduction beyond overlap_group_matrix's API.
  cols <- c(1, 2, 2, 2, 3, 4, 4, 5, 6, 1, 5)
  id <- rep(0:3, c(3, 3, 3, 2))
  D <- Matrix::sparseMatrix(i = seq_along(cols), j = cols, x = 1,
                            dims = c(length(cols), p))
  a <- matrix(rnorm(12 * p), 12, p)
  for (gram in list(crossprod(a), matrix(0, p, p), tcrossprod(seq_len(p)))) {
    for (zero_weight in c(FALSE, TRUE)) {
      w <- c(1, 1.3, 0.7, if (zero_weight) 0 else 0.8)
      x <- seq_len(p) / p
      # First block interior, second outward-boundary, third inward-boundary.
      z <- rep(0, nrow(D))
      for (g in 1:2) {
        ii <- which(id == g)
        v <- as.numeric(D[ii, , drop = FALSE] %*% x)
        z[ii] <- (if (g == 1) 1 else -1) * w[g + 1] * v / sqrt(sum(v^2))
      }
      result <- sparsenal:::.groupfused_selection_step_cpp(gram, D, id, w, z, x)
      expect_true(result$eligible)
      expect_true(result$accepted)
      P <- matrix(0, nrow(D), nrow(D)); C <- P
      grad <- as.numeric(D %*% x)
      for (g in 0:3) {
        ii <- which(id == g)
        if (w[g + 1] == 0) next
        normz <- sqrt(sum(z[ii]^2))
        outward <- normz >= w[g + 1] - 1e-12 * (1 + w[g + 1]) &&
          sum(z[ii] * grad[ii]) > 0
        Pg <- diag(length(ii))
        if (outward) {
          u <- z[ii] / normz
          Pg <- Pg - tcrossprod(u)
          C[ii, ii] <- Pg * sum(u * grad[ii]) / w[g + 1]
        }
        P[ii, ii] <- Pg
      }
      H <- gram + diag(p)
      dz <- as.numeric(result$direction)
      lhs <- P %*% as.matrix(D %*% solve(H, as.matrix(Matrix::t(D)))) %*% dz + C %*% dz
      expect_lt(max(abs(lhs - P %*% grad)), 1e-8)
      expect_lt(max(abs(dz - P %*% dz)), 1e-10)
    }
  }
})

test_that("selection elimination rejects unsupported operators and overflowed residuals", {
  p <- 4L
  D <- sparsenal:::.as_dgC_matrix(Matrix::Diagonal(p))
  probe <- function(op = D, x = rep(1, p), multiplier = 1, w = rep(1, p))
    sparsenal:::.groupfused_selection_step_cpp(diag(p), op, 0:3, w,
      rep(0.1, p), x, grad_multiplier = multiplier)
  for (scale in c(1, 1e200)) {
    expect_true(probe(x = rep(scale, p))$accepted)
    expect_false(probe(x = rep(scale, p), multiplier = 2)$accepted)
  }
  for (op in list(-D, 2 * D, {a <- D; a[1, 2] <- 1; a},
                  {a <- D; a[1, 1] <- 0; a}, {a <- D; a[1, 1] <- NaN; a})) {
    result <- probe(op)
    expect_false(result$eligible)
    expect_false(result$accepted)
  }
  expect_false(probe(x = c(Inf, 1, 1, 1))$accepted)
  expect_false(probe(w = c(Inf, 1, 1, 1))$accepted)
})

test_that("selection elimination accepts accurate steps near convergence with large x", {
  # A boundary block with z parallel to its gradient and a large coefficient
  # scale, an interior block with a small gradient, and an ill-conditioned H0:
  # the projected gradient is small while x is of order 1e6. Forming the step
  # by cancelling H0 x left a rounding error above the allowance here.
  p <- 4L
  D <- sparsenal:::.as_dgC_matrix(Matrix::Diagonal(p))
  set.seed(2311207)
  for (k in 1:10) {
    a <- matrix(rnorm(20 * p), 20, p)
    a[, 2] <- a[, 1] + 1e-3 * rnorm(20); a[, 4] <- a[, 3] + 1e-3 * rnorm(20)
    x <- c(c(1, 0.5) * 1e6, rnorm(2) * 1e-3)
    z <- c(x[1:2] / sqrt(sum(x[1:2]^2)), 0.01, -0.01)
    result <- sparsenal:::.groupfused_selection_step_cpp(crossprod(a), D, c(0L, 0L, 1L, 1L),
      c(1, 1), z, x, inv_sigma = 1e-8)
    expect_true(result$accepted)
    dz <- as.numeric(result$direction)
    u <- z[1:2] / sqrt(sum(z[1:2]^2))
    expect_lt(abs(sum(u * dz[1:2])), 1e-12 * (1 + max(abs(dz))))   # tangent on the boundary block
  }
})

test_that("dense correlated overlap and MCP paths preserve their certificates", {
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1", SSNAL_GFMCP_NEWTON = "0"))   # the earlier engine
  set.seed(2311202)
  n <- 75L; p <- 15L
  x <- matrix(rnorm(n * p), n, p) %*% chol(0.85^abs(outer(1:p, 1:p, `-`)))
  y <- drop(x %*% c(2, -1, 1, rep(0, p - 3))) + rnorm(n, sd = 0.4)
  og <- overlap_group_matrix(list(1:5, 3:8, 6:10, 9:14), p)
  for (penalty in c("groupfused", "groupfusedmcp")) {
    args <- list(x = x, y = y, D = og$D, d.groups = og$d.groups,
                 penalty = penalty, group.weights = c(1, 0, 1.5, 0.7),
                 lambda = c(30, 12, 4, 1))
    on <- do.call(.gf_selection_fit, c(list(flag = "1"), args))
    off <- do.call(.gf_selection_fit, c(list(flag = "0"), args))
    expect_true(all(on$certified))
    expect_true(all(off$certified))
    expect_lt(max(abs(on$beta - off$beta)), 1e-5)
    expect_lt(max(abs(on$objective - off$objective) / (1 + abs(off$objective))), 1e-7)
    d <- on$diagnostics
    expect_gt(sum(d$groupfused_selection_accepted), 0)
    expect_equal(d$groupfused_selection_attempted,
                 d$groupfused_selection_accepted + d$groupfused_selection_rejected)
    expect_equal(sum(off$diagnostics$groupfused_selection_attempted), 0)
    if (penalty == "groupfusedmcp") expect_equal(d$lla_stages, off$diagnostics$lla_stages)
  }
})

test_that("selection elimination is the default for eligible fits; 0 switches it off", {
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1", SSNAL_GFMCP_NEWTON = "0"))   # the earlier engine
  set.seed(2311205)
  n <- 60L; p <- 12L
  x <- matrix(rnorm(n * p), n, p) %*% chol(0.8^abs(outer(1:p, 1:p, `-`)))
  y <- drop(x %*% c(1.5, -1, rep(0, p - 2))) + rnorm(n, sd = 0.5)
  og <- overlap_group_matrix(list(1:5, 4:9, 8:12), p)
  for (penalty in c("groupfused", "groupfusedmcp")) {
    args <- list(x = x, y = y, D = og$D, d.groups = og$d.groups,
                 penalty = penalty, lambda = c(20, 6, 2, 0.5))
    unset <- do.call(.gf_selection_fit, c(list(flag = NA), args))
    off <- do.call(.gf_selection_fit, c(list(flag = "0"), args))
    expect_gt(sum(unset$diagnostics$groupfused_selection_accepted), 0, label = penalty)
    expect_equal(sum(off$diagnostics$groupfused_selection_attempted), 0, label = penalty)
    expect_true(all(unset$certified))
    expect_lt(max(abs(unset$objective - off$objective) / (1 + abs(off$objective))), 1e-7)
  }
})

test_that("selection dispatch excludes general operators, wide, and identity designs", {
  set.seed(2311203)
  n <- 40L; p <- 8L
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  og <- overlap_group_matrix(list(1:4, 3:6, 5:8), p)
  base <- list(x = x, y = y, penalty = "groupfused", D = og$D,
               d.groups = og$d.groups, lambda = c(2, 1))
  cases <- list(
    weighted = list(D = 2 * og$D),
    signed = list(D = -og$D),
    graph = list(D = fusion_matrix_1d(p), d.groups = rep(1:3, length.out = p - 1)),
    wide = list(x = x[1:4, ], y = y[1:4]),
    identity = list(x = NULL, y = y[1:p]))
  for (nm in names(cases)) {
    args <- base
    for (key in names(cases[[nm]])) args[key] <- cases[[nm]][key]
    on <- do.call(.gf_selection_fit, c(list(flag = "1"), args))
    off <- do.call(.gf_selection_fit, c(list(flag = "0"), args))
    expect_equal(sum(on$diagnostics$groupfused_selection_attempted), 0, info = nm)
    expect_equal(on$beta, off$beta, tolerance = 0, info = nm)
  }
})

test_that("sparse tall designs take the selection step through the dense Gram", {
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1", SSNAL_GFMCP_NEWTON = "0"))   # the earlier engine
  set.seed(3211605)
  n <- 50L; p <- 10L
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(1.5, -1, rep(0, p - 2))) + rnorm(n, sd = 0.5)
  og <- overlap_group_matrix(list(1:4, 3:7, 6:10), p)
  base <- list(y = y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
               lambda = c(20, 6, 2, 0.5))
  dense <- do.call(.gf_selection_fit, c(list(flag = NA, x = x), base))
  # A Gram that is fully dense, and a diagonal Gram (formerly the sparse
  # saddle route; switching the step off restores it).
  cases <- list(dense_gram = sparsenal:::.as_dgC_matrix(x),
                diagonal_gram = sparsenal:::.as_dgC_matrix(rbind(diag(p), matrix(0, n - p, p))))
  for (nm in names(cases)) {
    on <- do.call(.gf_selection_fit, c(list(flag = NA, x = cases[[nm]]), base))
    off <- do.call(.gf_selection_fit, c(list(flag = "0", x = cases[[nm]]), base))
    expect_gt(sum(on$diagnostics$groupfused_selection_accepted), 0, label = nm)
    expect_equal(sum(off$diagnostics$groupfused_selection_attempted), 0, label = nm)
    expect_true(all(on$certified), label = nm)
    expect_equal(sum(on$certified), sum(off$certified), label = nm)
    expect_lt(max(abs(on$objective - off$objective) / (1 + abs(off$objective))), 1e-7, label = nm)
  }
  # Same Gram, same route as the dense design: equal up to rounding of X'X.
  on <- do.call(.gf_selection_fit, c(list(flag = NA, x = cases$dense_gram), base))
  expect_lt(max(abs(on$beta - dense$beta)), 1e-8)
})

test_that("robust dense workspaces retain their established Newton route", {
  set.seed(2311204)
  x <- matrix(rnorm(30 * 6), 30, 6); y <- rnorm(30)
  og <- overlap_group_matrix(list(1:4, 3:6), 6)
  ws <- sparsenal:::.robust_workspace_create(sparsenal:::.as_dgC_matrix(x), y)
  fit <- function(flag) withr::with_envvar(c(SSNAL_GF_SELECTION_NEWTON = flag),
    sparsenal:::.robust_workspace_solve(ws, og$D, as.integer(og$d.groups - 1L),
      c(1, 1), tol = 1e-8, max_outer = 100L, max_inner = 100L,
      diagonal_bound = FALSE, strict_inner = FALSE))
  on <- fit("1"); off <- fit("0")
  expect_identical(on$workspace_route, "dense-z")
  expect_equal(sum(on$diagnostics$groupfused_selection_attempted), 0)
  expect_equal(on$beta, off$beta, tolerance = 0)
})
