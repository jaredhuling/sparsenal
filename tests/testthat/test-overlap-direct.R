# Direct overlapping group lasso (Jenatton, Audibert and Bach, 2011): the
# penalty lambda sum_g w_g ||beta_{G_g}||_2 on the original coefficients,
# fitted as the group fused lasso with D the stacked selection rows of the
# groups (overlap_group_matrix()). Seeds 2311001 onward, one per test.

.ogl_obj <- function(beta, x, y, groups, lam, w) {
  pen <- sum(vapply(seq_along(groups), function(g) w[g] * sqrt(sum(beta[groups[[g]]]^2)), 0))
  0.5 * sum((y - x %*% beta)^2) + lam * pen
}

test_that("overlap_group_matrix stacks the selection rows of each group", {
  groups <- list(1:3, 3:5, c(2, 6))
  og <- overlap_group_matrix(groups, p = 7)
  expect_s4_class(og$D, "dgCMatrix")
  expect_equal(dim(og$D), c(8L, 7L))
  expect_identical(og$d.groups, rep(1:3, c(3L, 3L, 2L)))
  b <- c(1.5, -2, 0.25, 4, -1, 3, 7)
  expect_equal(as.numeric(og$D %*% b), b[unlist(groups)])
  # column 7 lies in no group, so no row of D involves it
  expect_equal(sum(og$D[, 7]), 0)
})

test_that("overlap_group_matrix rejects malformed groups", {
  expect_error(overlap_group_matrix(1:3, p = 3), "list")
  expect_error(overlap_group_matrix(list(1:2, integer(0)), p = 3), "non-empty")
  expect_error(overlap_group_matrix(list(1:2, c(2, 4)), p = 3), "1:p")
  expect_error(overlap_group_matrix(list(c(1, 1, 2)), p = 3), "twice")
  expect_error(overlap_group_matrix(list(c(1, NA)), p = 3), "1:p")
  expect_error(overlap_group_matrix(list(1:2), p = 0), "p")
})

test_that("direct fit minimizes the overlapping group objective (CVXR, ECOS)", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  skip_on_cran()
  set.seed(2311003)
  n <- 50; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(1.5, -1, 1, 0, 0, 0, 0, 0, 0, 0)) + rnorm(n)
  groups <- list(1:4, 3:7, 6:10)
  og <- overlap_group_matrix(groups, p)
  w <- sqrt(lengths(groups))
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 15, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  for (k in c(4L, 9L, 14L)) {
    lam <- fit$lambda[k]
    bv <- CVXR::Variable(p)
    pen <- Reduce(`+`, lapply(seq_along(groups), function(g) w[g] * CVXR::p_norm(bv[groups[[g]]], 2)))
    suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bv) + lam * pen)),
                                  solver = "ECOS", abstol = 1e-10, reltol = 1e-10, feastol = 1e-10))
    bc <- as.numeric(CVXR::value(bv))
    fs <- .ogl_obj(fit$beta[, k], x, y, groups, lam, w)
    fc <- .ogl_obj(bc, x, y, groups, lam, w)
    expect_lt(fs - fc, 1e-7 * (1 + abs(fc)))
    expect_lt(max(abs(fit$beta[, k] - bc)), 1e-4)
  }
})

test_that("the zero pattern of the direct fit is a union of groups", {
  set.seed(2311004)
  n <- 60; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 5:8] %*% c(1, -1, 1, -1)) + rnorm(n)
  groups <- list(1:4, 3:7, 6:10, 9:12)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 25, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  for (k in seq_along(fit$lambda)) {
    b <- fit$beta[, k]
    zero_groups <- vapply(groups, function(g) sqrt(sum(b[g]^2)) <= 1e-6, TRUE)
    covered <- sort(unique(as.integer(unlist(groups[zero_groups]))))
    expect_setequal(which(abs(b) <= 1e-6), covered)
  }
})

test_that("nested groups give hierarchical selection", {
  # Groups {j, ..., p} for j = 1, ..., p: beta_j can be nonzero only if every
  # beta_k with k < j is nonzero, so the support is always a prefix 1:s.
  set.seed(2311005)
  n <- 80; p <- 8
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(2, 1.5, 1, 0.5, 0, 0, 0, 0)) + rnorm(n)
  groups <- lapply(seq_len(p), function(j) j:p)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 20, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  for (k in seq_along(fit$lambda)) {
    s <- which(abs(fit$beta[, k]) > 1e-6)
    expect_identical(s, seq_along(s))
  }
  expect_gt(sum(abs(fit$beta[, length(fit$lambda)]) > 1e-6), 2)
})

test_that("a variable in no group is unpenalized", {
  set.seed(2311006)
  n <- 40; p <- 6
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(1, 0, 0, 0, 0, 2)) + rnorm(n)
  og <- overlap_group_matrix(list(1:3, 3:5), p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 10, control = list(fdev = 0, devmax = 2))
  # at the head every group is zero and beta_6 is the least squares coefficient
  expect_equal(fit$beta[1:5, 1], rep(0, 5), ignore_attr = TRUE)
  expect_equal(fit$beta[6, 1], sum(x[, 6] * y) / sum(x[, 6]^2), tolerance = 1e-6, ignore_attr = TRUE)
})

test_that("default weights are sqrt(group size), in the order of the groups", {
  set.seed(2311007)
  n <- 40; p <- 9
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:3] %*% c(1, 1, -1)) + rnorm(n)
  groups <- list(1:2, 2:6, 6:9)
  og <- overlap_group_matrix(groups, p)
  f0 <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  nlambda = 10, control = list(fdev = 0, devmax = 2))
  f1 <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                  group.weights = sqrt(c(2, 5, 4)), lambda = f0$lambda)
  expect_equal(f0$group.weights, sqrt(c(2, 5, 4)))
  expect_equal(as.matrix(f1$beta), as.matrix(f0$beta), tolerance = 1e-8)
})

test_that("with disjoint groups the direct and latent fits agree after rescaling", {
  # Latent (penalty = "sgl", alpha = 0): (1/2n)||y - a0 - X b||^2 on standardized
  # columns. Direct: 1/2||y - X b||^2, raw scale, no intercept. On centered y and
  # centered columns with mean square one, the two coincide with
  # lambda_direct = n * lambda_latent.
  set.seed(2311008)
  n <- 70; p <- 9
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:3] %*% c(1, -1, 0.5)) + rnorm(n)
  xs <- scale(x, scale = FALSE); xs <- sweep(xs, 2, sqrt(colMeans(xs^2)), "/")
  yc <- y - mean(y)
  groups <- list(1:3, 4:6, 7:9); w <- c(1, 2, 0.5)
  lat <- sparsenal(xs, yc, penalty = "group", groups = groups, group.weights = w,
                   nlambda = 12, control = list(fdev = 0, devmax = 2))
  og <- overlap_group_matrix(groups, p)
  dir <- sparsenal(xs, yc, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   group.weights = w, lambda = n * lat$lambda)
  expect_equal(as.matrix(dir$beta), as.matrix(lat$beta), tolerance = 1e-5, ignore_attr = TRUE)
})

test_that("overlap_group_matrix rejects non-numeric p and data frames, hints at names, warns on repeated groups", {
  expect_error(overlap_group_matrix(list(1:2), p = TRUE), "single positive integer")
  expect_error(overlap_group_matrix(data.frame(a = 1:2), p = 3), "list")
  expect_error(overlap_group_matrix(list(c("a", "b")), p = 3), "colnames")
  expect_warning(og <- overlap_group_matrix(list(1:2, 3, c(2, 1)), p = 3), "same columns")
  expect_identical(og$d.groups, rep(1:3, c(2L, 1L, 2L)))
})

test_that("a zero group weight leaves that group unpenalized on the default path", {
  set.seed(2311009)
  n <- 50; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x[, 1:2] %*% c(1, -1)) + rnorm(n)
  groups <- list(1:3, 3:6, 7:10)
  og <- overlap_group_matrix(groups, p)
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   group.weights = c(0, 1, 1), nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  # at the head groups 2 and 3 are zero, so beta_3 = 0 and beta_1, beta_2 are least squares
  expect_lt(max(abs(fit$beta[3:10, 1])), 1e-6)
  expect_equal(as.numeric(fit$beta[1:2, 1]), unname(coef(lm(y ~ x[, 1:2] - 1))), tolerance = 1e-6)
  # just below the head, group 2 or 3 is nonzero
  expect_gt(max(abs(fit$beta[3:10, 3])), 1e-6)
})

test_that("wide direct fits match CVXR and give union-of-groups zero patterns", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  skip_on_cran()
  set.seed(2311010)
  n <- 20; p <- 30
  groups <- lapply(seq(1, 25, by = 3), function(s) s:(s + 5))
  x <- matrix(rnorm(n * p), n, p)
  b0 <- numeric(p); b0[groups[[2]]] <- rnorm(6)
  y <- drop(x %*% b0) + rnorm(n)
  og <- overlap_group_matrix(groups, p); w <- sqrt(lengths(groups))
  fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  for (k in c(4L, 10L)) {
    lam <- fit$lambda[k]
    bv <- CVXR::Variable(p)
    pen <- Reduce(`+`, lapply(seq_along(groups), function(g) w[g] * CVXR::p_norm(bv[groups[[g]]], 2)))
    suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bv) + lam * pen)),
                                  solver = "ECOS", abstol = 1e-10, reltol = 1e-10, feastol = 1e-10))
    fc <- .ogl_obj(as.numeric(CVXR::value(bv)), x, y, groups, lam, w)
    expect_lt(.ogl_obj(fit$beta[, k], x, y, groups, lam, w) - fc, 1e-7 * (1 + abs(fc)))
  }
  expect_lt(max(abs(fit$beta[, 1])), 1e-6)
  for (k in seq_along(fit$lambda)) {
    b <- fit$beta[, k]
    zero_groups <- vapply(groups, function(g) all(b[g] == 0), TRUE)
    expect_setequal(which(b == 0), sort(unique(as.integer(unlist(groups[zero_groups])))))
  }
})

test_that("denoising (x = NULL) direct fits match CVXR and give prefix supports for nested groups", {
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  skip_on_cran()
  set.seed(2311011)
  p <- 20
  groups <- lapply(seq_len(p), function(j) j:p)
  y <- c(3, 2.5, 2, 1.5, 1, rep(0, p - 5)) + rnorm(p, sd = 0.5)
  og <- overlap_group_matrix(groups, p); w <- sqrt(lengths(groups))
  fit <- sparsenal(NULL, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                   nlambda = 12, control = list(fdev = 0, devmax = 2))
  expect_true(all(fit$certified))
  for (k in c(4L, 10L)) {
    lam <- fit$lambda[k]
    bv <- CVXR::Variable(p)
    pen <- Reduce(`+`, lapply(seq_along(groups), function(g) w[g] * CVXR::p_norm(bv[groups[[g]]], 2)))
    suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - bv) + lam * pen)),
                                  solver = "ECOS", abstol = 1e-10, reltol = 1e-10, feastol = 1e-10))
    fc <- .ogl_obj(as.numeric(CVXR::value(bv)), diag(p), y, groups, lam, w)
    expect_lt(.ogl_obj(fit$beta[, k], diag(p), y, groups, lam, w) - fc, 1e-7 * (1 + abs(fc)))
  }
  for (k in seq_along(fit$lambda)) {
    s <- which(abs(fit$beta[, k]) > 1e-6)
    expect_identical(s, seq_along(s))
  }
})

test_that("wide fits with zero group weights are certified by the duality gap", {
  # Zero-weight blocks impose no dual condition; the gap is formed on the
  # positively weighted rows (before this, the zero radius forced gap = 1).
  skip_if_not_installed("CVXR")
  skip_if_not_installed("ECOSolveR")
  skip_on_cran()
  set.seed(2311013)
  n <- 15; p <- 24
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n) + x[, 3]
  groups <- lapply(seq(1, 19, by = 3), function(s) s:(s + 5))
  og <- overlap_group_matrix(groups, p)
  for (w in list(c(1, 0, 1, 1, 0, 1, 1), c(0, 0, 0, 1, 1, 1, 1))) {
    lam <- c(3, 1.5, 0.7)
    fit <- sparsenal(x, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                     group.weights = w, lambda = lam)
    expect_true(all(fit$certified))
    expect_lt(max(fit$gap), 1e-6)
    for (k in seq_along(lam)) {
      bv <- CVXR::Variable(p)
      pen <- Reduce(`+`, lapply(which(w > 0), function(g) w[g] * CVXR::p_norm(bv[groups[[g]]], 2)))
      suppressWarnings(CVXR::psolve(CVXR::Problem(CVXR::Minimize(0.5 * CVXR::sum_squares(y - x %*% bv) + lam[k] * pen)),
                                    solver = "ECOS", abstol = 1e-10, reltol = 1e-10, feastol = 1e-10))
      fc <- .ogl_obj(as.numeric(CVXR::value(bv)), x, y, groups, lam[k], w)
      fs <- .ogl_obj(fit$beta[, k], x, y, groups, lam[k], w)
      # the certified gap bounds the excess objective
      expect_lte(fs - fc, max(fit$gap[k] * fs, 1e-9 * (1 + abs(fc))))
    }
  }
})
