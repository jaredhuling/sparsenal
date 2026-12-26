test_that("a cycle can certify equalities when the minimum norm flow cannot", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  withr::local_envvar(c(SSNAL_NO_GF_PARTITION = NA_character_,
                        SSNAL_NO_GF_CYCLE = NA_character_, SSNAL_GF_BETA = NA_character_))
  # A triangle with a tail in each of two graphs. The two demands are
  # proportional to (.8, .6). The least squares flow sends 1.2 directly
  # and .6 along the other two edges. Sending 1 and .8 is feasible.
  set.seed(127)
  edges <- rbind(cbind(1:49, 2:50), c(1, 3))
  d <- graph_diff_matrix(edges, 50)
  D <- Matrix::bdiag(d, d)
  id <- rep(1:50, 2)
  h <- kronecker(c(.8, .6), c(1.8, 0, -1.8, rep(0, 47)))
  X <- matrix(rnorm(60 * 100), 60)
  X[1, ] <- h
  y <- c(1, rep(0, 59))
  lam <- c(1, .8)
  fit <- function() sparsenal:::ssnal_groupfused_path_cpp(X, y, D, id-1L, rep(1, 50),
    lam, 1, 1e-6, 500L, 500L, return_dual = TRUE, rank_deficient = TRUE, allow_nested = TRUE)
  f <- fit()
  expect_equal(f$diagnostics$algorithms[1], "groupfused-partition")
  expect_lt(max(abs(f$beta[, 1])), 1e-10)
  expect_gt(max(abs(f$beta[, 2])), 1e-6)
  norm <- function(x) sqrt(as.numeric(rowsum(x^2, id)))
  for (i in 1:2) {
    z <- f$dual[, i]
    u <- as.numeric(D %*% f$beta[, i])
    score <- crossprod(X, y - X %*% f$beta[, i])
    expect_lt(max(abs(score - Matrix::crossprod(D, z))), 1e-5)
    expect_lte(max(norm(z)), lam[i] + 1e-6)
    expect_lt(abs(sum(u * z) - lam[i] * sum(norm(u))), 1e-6)
  }
  ref <- withr::with_envvar(c(SSNAL_NO_GF_CYCLE = "1"), fit())
  expect_false(any(ref$diagnostics$algorithms == "groupfused-partition"))
  expect_lt(max(abs(X %*% (f$beta - ref$beta))), 1e-5)
})

test_that("wide forest paths choose coefficient space for large tangent spaces", {
  skip_if_not_installed("withr")
  withr::local_envvar(c(SSNAL_NO_GF_FACE = "1"))   # the earlier engines
  withr::local_envvar(c(SSNAL_NO_GF_ADAPT = NA_character_, SSNAL_NO_GF_PARTITION = "1",
                        SSNAL_GF_BETA = NA_character_))
  set.seed(102)
  X <- matrix(rnorm(64*128), 64)
  y <- rnorm(64)
  D <- Matrix::bdiag(fusion_matrix_1d(64), fusion_matrix_1d(64))
  fit <- function(id) sparsenal(X, y, penalty = "groupfused", D = D, d.groups = id,
    lambda = c(5, 3), tol = 1e-6)
  id <- rep(1:63, 2)
  f <- fit(id)
  ref <- withr::with_envvar(c(SSNAL_NO_GF_ADAPT = "1"), fit(id))
  expect_true(all(grepl("groupfused-beta", f$diagnostics$solver_route)))
  expect_true(all(grepl("groupfused-y", ref$diagnostics$solver_route)))
  expect_true(all(f$certified & ref$certified))
  expect_equal(f$objective, ref$objective, tolerance = 1e-5)
  expect_true(all(grepl("groupfused-y", fit(1:126)$diagnostics$solver_route)))
})
