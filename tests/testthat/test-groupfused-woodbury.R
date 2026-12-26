# Woodbury form of the wide coefficient-space Newton system (gf_wood_solve,
# ssnal_engine_groupfused.h): the probe checks the solve against H itself, and
# path tests compare forced Woodbury with the dense Cholesky route. No timing
# thresholds.
.gf_wood_fit <- function(flag, ...) {
  withr::with_envvar(c(SSNAL_GF_WOODBURY = flag), do.call(sparsenal, exported_args(list(...))))
}
.gf_wood_lam <- function(p, blocks, tau, sigma) {
  # tau I + sigma * (sum over blocks of the identity on the block columns),
  # whose pattern is that of the wide Newton matrix for overlapping windows.
  M <- Matrix::Diagonal(p, tau)
  for (b in blocks) M <- M + Matrix::sparseMatrix(i = b, j = b, x = sigma, dims = c(p, p))
  methods::as(methods::as(M, "generalMatrix"), "CsparseMatrix")
}

test_that("Woodbury solve satisfies the original Newton equations", {
  set.seed(3211601)
  n <- 15L; p <- 60L
  A <- matrix(rnorm(n * p), n, p)
  blocks <- lapply(seq(1, 51, by = 5), function(s) s:(s + 9))
  for (sigma in c(1e-2, 1, 1e4, 1e8)) {
    Lam <- .gf_wood_lam(p, blocks, tau = 1e-6 * mean(colSums(A^2)), sigma = sigma)
    rhs <- rnorm(p)
    r <- sparsenal:::.groupfused_wood_solve_cpp(A, Lam, rhs)
    expect_true(r$accepted, label = paste("sigma", sigma))
    H <- crossprod(A) + as.matrix(Lam)
    Hd <- as.numeric(H %*% r$direction)
    expect_lte(sqrt(sum((rhs - Hd)^2)),
               1e-8 * sqrt(sum(rhs^2)) + 1e-10 * sqrt(sum(Hd^2)), label = paste("sigma", sigma))
  }
})

test_that("Woodbury acceptance is checked against H, not against the factor", {
  set.seed(3211602)
  n <- 12L; p <- 50L
  A <- matrix(rnorm(n * p), n, p)
  Lam <- .gf_wood_lam(p, lapply(seq(1, 41, by = 5), function(s) s:(s + 9)), 1e-3, 10)
  rhs <- rnorm(p)
  # A factor of 0.5 Lam with no refinement: the step solves the wrong system
  # and is rejected.
  bad <- sparsenal:::.groupfused_wood_solve_cpp(A, Lam, rhs, factor_scale = 0.5, max_cg = 0L)
  expect_false(bad$accepted)
  # With refinement by conjugate gradients on H, the same wrong factor is only a
  # preconditioner, and the step reaches the equations of H.
  fixed <- sparsenal:::.groupfused_wood_solve_cpp(A, Lam, rhs, factor_scale = 0.5, max_cg = 50L)
  expect_true(fixed$accepted)
  H <- crossprod(A) + as.matrix(Lam)
  expect_lt(max(abs(H %*% fixed$direction - rhs)) / max(abs(rhs)), 1e-7)
})

test_that("forced Woodbury paths match the dense Cholesky route (overlap, MCP, graph)", {
  withr::local_envvar(c(SSNAL_GFMCP_NEWTON = "0"))      # counts work in the LLA stages
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"))   # the earlier engine
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  set.seed(3211603)
  n <- 30L; p <- 90L
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[c(1:10, 41:50)] <- rnorm(20)
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(lapply(seq(1, 81, by = 5), function(s) s:(s + 9)), p)
  for (penalty in c("groupfused", "groupfusedmcp")) {
    args <- list(x = x, y = y, D = og$D, d.groups = og$d.groups, penalty = penalty,
                 nlambda = 10, lambda_min_ratio = 0.05)
    on <- do.call(.gf_wood_fit, c(list(flag = "1"), args))
    off <- do.call(.gf_wood_fit, c(list(flag = "0"), args))
    expect_true(all(grepl("groupfused-beta", on$diagnostics$solver_route)), label = penalty)
    expect_gt(sum(on$diagnostics$groupfused_woodbury_accepted), 0, label = penalty)
    expect_equal(sum(off$diagnostics$groupfused_woodbury_accepted +
                     off$diagnostics$groupfused_woodbury_fallback), 0, label = penalty)
    expect_equal(on$lambda, off$lambda)
    expect_equal(sum(on$certified), sum(off$certified), label = penalty)
    expect_lt(max(abs(on$objective - off$objective) / (1 + abs(off$objective))), 1e-7,
              label = penalty)
  }
  # A grid graph with cycles (general D, rank deficient) on a wide design.
  nr <- 6L; nc <- 6L; id <- matrix(seq_len(nr * nc), nr, nc)
  e <- rbind(cbind(as.vector(id[-nr, ]), as.vector(id[-1, ])),
             cbind(as.vector(id[, -nc]), as.vector(id[, -1])))
  Dg <- Matrix::sparseMatrix(i = rep(seq_len(nrow(e)), 2), j = c(e[, 1], e[, 2]),
                             x = rep(c(1, -1), each = nrow(e)), dims = c(nrow(e), nr * nc))
  D <- methods::as(kronecker(Matrix::Diagonal(2), Dg), "CsparseMatrix")
  pg <- ncol(D); xg <- matrix(rnorm(25 * pg), 25, pg)
  yg <- drop(xg %*% rep(c(1, -1, 0.5), length.out = pg)) + rnorm(25)
  args <- list(x = xg, y = yg, D = D, d.groups = rep(seq_len(nrow(e)), 2),
               penalty = "groupfused", nlambda = 10)
  on <- do.call(.gf_wood_fit, c(list(flag = "1"), args))
  off <- do.call(.gf_wood_fit, c(list(flag = "0"), args))
  expect_gt(sum(on$diagnostics$groupfused_woodbury_accepted), 0)
  expect_equal(sum(on$certified), sum(off$certified))
  expect_lt(max(abs(on$objective - off$objective) / (1 + abs(off$objective))), 1e-7)
})

test_that("the cost rule takes the Woodbury form when p is much larger than n", {
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"))   # the earlier engine
  set.seed(3211604)
  n <- 40L; p <- 400L
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[1:10] <- 2
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(lapply(seq(1, 391, by = 5), function(s) s:(s + 9)), p)
  args <- list(x = x, y = y, D = og$D, d.groups = og$d.groups, penalty = "groupfused",
               nlambda = 6, lambda_min_ratio = 0.1)
  unset <- do.call(.gf_wood_fit, c(list(flag = NA), args))
  off <- do.call(.gf_wood_fit, c(list(flag = "0"), args))
  expect_gt(sum(unset$diagnostics$groupfused_woodbury_accepted), 0)
  expect_equal(sum(off$diagnostics$groupfused_woodbury_accepted), 0)
  expect_true(all(unset$certified))
  expect_lt(max(abs(unset$objective - off$objective) / (1 + abs(off$objective))), 1e-7)
  # Small wide designs keep the dense Cholesky (the cost rule), bit for bit.
  small <- list(x = x[1:20, 1:40], y = y[1:20], penalty = "groupfused",
                D = overlap_group_matrix(lapply(seq(1, 31, by = 5), function(s) s:(s + 9)), 40)$D,
                d.groups = overlap_group_matrix(lapply(seq(1, 31, by = 5), function(s) s:(s + 9)), 40)$d.groups,
                nlambda = 5)
  s_unset <- do.call(.gf_wood_fit, c(list(flag = NA), small))
  s_off <- do.call(.gf_wood_fit, c(list(flag = "0"), small))
  expect_equal(sum(s_unset$diagnostics$groupfused_woodbury_accepted), 0)
  expect_equal(s_unset$beta, s_off$beta, tolerance = 0)
})

test_that("a rejected Woodbury step falls back to the dense factor of the same H", {
  withr::local_envvar(c(SSNAL_GFMCP_NEWTON = "0"))      # counts work in the LLA stages
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"))   # the earlier engine
  set.seed(3211606)
  n <- 30L; p <- 90L
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[c(1:10, 41:50)] <- rnorm(20)
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(lapply(seq(1, 81, by = 5), function(s) s:(s + 9)), p)
  for (penalty in c("groupfused", "groupfusedmcp")) {
    args <- list(x = x, y = y, D = og$D, d.groups = og$d.groups, penalty = penalty,
                 nlambda = 8, lambda_min_ratio = 0.05)
    # "reject" (test switch): each Woodbury step is attempted and treated as
    # rejected; after two rejections in a call the dense factor is used alone.
    rej <- do.call(.gf_wood_fit, c(list(flag = "reject"), args))
    off <- do.call(.gf_wood_fit, c(list(flag = "0"), args))
    d <- rej$diagnostics
    expect_gt(sum(d$groupfused_woodbury_fallback), 0, label = penalty)
    expect_equal(sum(d$groupfused_woodbury_accepted), 0, label = penalty)
    # two rejections per path call at most, then the dense factor is sticky
    expect_lt(sum(d$groupfused_woodbury_fallback), sum(d$newton_inner), label = penalty)
    expect_equal(rej$lambda, off$lambda)
    expect_equal(rej$certified, off$certified, label = penalty)
    expect_lt(max(abs(rej$objective - off$objective) / (1 + abs(off$objective))), 1e-12,
              label = penalty)
    expect_lt(max(abs(rej$kkt - off$kkt)), 1e-9, label = penalty)
  }
})
