# Denoising with nested groups: one pass from the smallest group to the largest.

.tree_groups <- function(levels, branch = 3L) {
  parent <- 0L; last <- 1L
  for (l in seq_len(levels)) {
    new <- length(parent) + seq_len(branch * length(last))
    parent <- c(parent, rep(last, each = branch)); last <- new
  }
  up <- lapply(seq_along(parent), function(i) { a <- i; while (parent[i] > 0) { i <- parent[i]; a <- c(a, i) }; a })
  unname(split(rep(seq_along(up), lengths(up)), unlist(up)))
}

test_that("the one-pass solution agrees with the general solver", {
  groups <- .tree_groups(3)
  p <- length(groups)
  og <- overlap_group_matrix(groups, p)
  set.seed(81301)
  y <- rnorm(p) + 2 * (seq_len(p) <= 8)
  for (penalty in c("groupfused", "groupfusedmcp")) {
    fit <- function(lam = NULL) sparsenal(NULL, y, penalty = penalty, D = og$D, d.groups = og$d.groups, lambda = lam,
                                          nlambda = 15, lambda.min.ratio = 0.05)
    f <- fit()
    ref <- withr::with_envvar(c(SSNAL_GF_NESTED = "0"), fit(f$lambda))
    expect_true(all(f$certified & ref$certified))
    k <- seq_len(min(length(f$lambda), length(ref$lambda)))
    expect_lt(max(abs(f$objective[k] / ref$objective[k] - 1)), 1e-6)
    if (penalty == "groupfused") {
      expect_true(all(f$solver_route == "groupfused-nested"))
      expect_lt(max(abs(f$beta[, k] - ref$beta[, k])), 1e-5)
      # a node is zero whenever its parent is zero
      zero <- as.matrix(f$beta) == 0
      expect_true(all(vapply(groups, function(g) all(zero[g, zero[g[1], ]]), TRUE)))
    }
  }
})

test_that("a large tree is solved and observation weights keep the general solver", {
  groups <- .tree_groups(6)
  p <- length(groups)
  og <- overlap_group_matrix(groups, p)
  set.seed(81302)
  f <- sparsenal(NULL, rnorm(p) + 2 * (seq_len(p) <= 40), penalty = "groupfused", D = og$D, d.groups = og$d.groups, nlambda = 8)
  expect_true(all(f$certified))
  groups <- .tree_groups(2)
  og <- overlap_group_matrix(groups, length(groups))
  y <- rnorm(length(groups)) + 1
  g <- sparsenal(NULL, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups, nlambda = 8,
                 weights = rep(1:2, length.out = length(y)))
  expect_true(all(g$certified))
  expect_false(any(g$solver_route == "groupfused-nested"))
})
