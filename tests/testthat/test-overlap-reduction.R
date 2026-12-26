test_that("build_overlap_map produces colmap, latent gid, and S mapping", {
  groups <- list(g1 = c(1L, 2L, 3L), g2 = c(3L, 4L))
  m <- sparsenal:::build_overlap_map(groups, p = 4L)
  expect_equal(m$P, 5L)
  expect_equal(m$colmap, c(0L, 1L, 2L, 2L, 3L))   # 0-based expanded->original, group order
  expect_equal(m$gid, c(0L, 0L, 0L, 1L, 1L))      # disjoint latent group ids, 0-based
  expect_equal(m$w, c(sqrt(3), sqrt(2)))          # default weights sqrt(group size)
  gamma <- c(1, 2, 3, 4, 5)
  expect_equal(as.numeric(m$scatter(gamma)), c(1, 2, 3 + 4, 5))  # beta_j = sum of copies
  expect_true(m$overlap)
})

test_that("build_overlap_map flags a disjoint list as non-overlapping", {
  groups <- list(c(1L, 2L), c(3L, 4L))
  m <- sparsenal:::build_overlap_map(groups, p = 4L)
  expect_false(m$overlap)
  expect_equal(m$colmap, c(0L, 1L, 2L, 3L))
})

test_that("overlap lambda_max matches the max group score on original columns", {
  set.seed(1)
  n <- 40; p <- 6
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  groups <- list(c(1L,2L,3L), c(3L,4L), c(4L,5L,6L))
  m <- sparsenal:::build_overlap_map(groups, p = p)
  lm <- sparsenal:::overlap_lambda_max(x, y, m, alpha = 0)
  std <- sparsenal:::standardize_inputs(x, y)   # assert vs the package's real convention
  Xs <- std$Xs; yc <- std$yc
  scores <- vapply(seq_along(groups), function(gi) {
    g <- groups[[gi]]
    sqrt(sum((crossprod(Xs[, g], yc) / n)^2)) / m$w[gi]
  }, numeric(1))
  expect_equal(lm, max(scores), tolerance = 1e-8)
})

test_that("sgl_block_lambda_max reproduces the non-overlap SGL single-group lambda_max", {
  set.seed(7)
  n <- 50; p <- 4
  x <- matrix(rnorm(n * p), n, p); y <- rnorm(n)
  # single group containing all columns -> non-overlap SGL with one group.
  groups_vec <- rep(1L, p)
  for (alpha in c(0, 0.3, 0.7, 1)) {
    fit <- sparsenal(x, y, penalty = "sgl", groups = groups_vec, alpha = alpha,
                     nlambda = 5L)
    lam1_pkg <- fit$lambda[1]
    # replicate the standardized single-group score, then the block rule.
    s <- standardize_inputs_local <- {
      center <- colMeans(x); Xc <- sweep(x, 2, center, "-")
      sc <- sqrt(colMeans(Xc^2)); sc[sc == 0] <- 1
      Xs <- sweep(Xc, 2, sc, "/")
      list(Xs = Xs, yc = y - mean(y))
    }
    score <- as.numeric(crossprod(s$Xs, s$yc)) / n
    wg <- sqrt(p)  # default weight = sqrt(group size)
    lam_block <- sparsenal:::sgl_block_lambda_max(score, wg, alpha)
    expect_equal(lam_block, lam1_pkg, tolerance = 1e-7)
  }
})
