# Direct overlap on a forest. These checks use the original objective and
# original row order, independently of the Newton system.
test_that("nested shrinkage solves an orthogonal design in one pass", {
  groups <- list(1:4, 5:6, 2:3, 1:3, 3L, 6L)
  w <- c(2, 1, 1, 1.25, .5, 2)
  og <- overlap_group_matrix(groups, 6)
  perm <- rev(seq_len(nrow(og$D)))
  D <- og$D[perm, , drop = FALSE]
  id <- og$d.groups[perm] - 1L
  y <- c(4, 3, -2, 1, -3, 1)
  lambda <- c(4, 1, .25)
  raw <- sparsenal:::ssnal_groupfused_path_cpp(diag(6), y, D, id, w, lambda,
    1, 1e-9, 500L, 500L, return_dual = TRUE, allow_nested = TRUE)
  expect_true(all(raw$diagnostics$algorithms == "groupfused-nested"))
  expect_true(all(raw$iter == 1L))
  for (k in seq_along(lambda)) {
    b <- y
    for (j in c(5, 6, 3, 2, 4, 1)) {
      ix <- groups[[j]]
      nb <- sqrt(sum(b[ix]^2))
      if (nb > 0) b[ix] <- b[ix] * max(0, 1 - lambda[k] * w[j] / nb)
    }
    expect_equal(raw$beta[, k], b, tolerance = 1e-12)
    z <- raw$dual[, k]
    expect_equal(as.numeric(Matrix::crossprod(D, z)), y - b, tolerance = 1e-12)
    for (j in seq_along(groups)) {
      zz <- z[id == j - 1L]
      v <- as.numeric(D %*% b)[id == j - 1L]
      expect_lte(sqrt(sum(zz^2)), lambda[k] * w[j] + 1e-12)
      expect_equal(sum(v * zz), lambda[k] * w[j] * sqrt(sum(v^2)), tolerance = 1e-12)
    }
  }
})

test_that("a correlated branching forest agrees with the general solver", {
  set.seed(481201)
  p <- 12L
  X <- matrix(rnorm(80 * p), 80) %*% chol(.85^abs(outer(1:p, 1:p, "-")))
  y <- 1.5 * X[, 1] - X[, 3] + .6 * X[, 10] + rnorm(80)
  groups <- list(1:8, 1:3, 4:8, 4:5, 6:8, 9:12, 10:11)
  og <- overlap_group_matrix(groups, p)
  w <- seq(.5, 2, length.out = length(groups))
  fit <- function(lam = NULL, ...) do.call(sparsenal, exported_args(list(X, y, penalty = "groupfused",
    D = og$D, d.groups = og$d.groups, group.weights = w, lambda = lam,
    nlambda = 9L, control = list(fdev = 0, devmax = 2), ...)))
  f <- fit()
  ref <- withr::with_envvar(c(SSNAL_GF_NESTED = "0", SSNAL_NO_OVERLAP_FACE = "1"), fit(f$lambda))
  expect_true(all(f$certified & ref$certified))
  expect_true(all(f$diagnostics$solver_route == "groupfused-nested"))
  expect_true(all(ref$diagnostics$solver_route == "groupfused-z"))
  expect_true(any(f$diagnostics$newton_inner > 0))
  expect_equal(f$fit_spec$solver_controls$nested_max_iter, 40L)
  expect_true(all(f$beta[, 1] == 0))
  expect_lt(max(abs(f$objective / ref$objective - 1)), 1e-7)
  expect_true(all(f$objective * (1 - f$gap) <= ref$objective + 1e-10))
  expect_true(all(ref$objective * (1 - ref$gap) <= f$objective + 1e-10))
  custom <- fit(f$lambda, control = list(max_outer = 400L))
  expect_false(any(grepl("nested", custom$diagnostics$solver_route)))
})

test_that("nested dispatch excludes operators without the required structure", {
  fit <- function(groups, weights = rep(1, length(groups)), scale = 1) {
    og <- overlap_group_matrix(groups, 5L)
    f <- sparsenal(diag(5), 1:5, penalty = "groupfused", D = scale * og$D,
      d.groups = og$d.groups, group.weights = weights, lambda = c(4, 1))
    f$diagnostics$solver_route
  }
  nested <- list(1:5, 2:4, 2:3)
  expect_true(all(fit(nested) == "groupfused-nested"))
  for (route in list(fit(list(1:4, 2:5)), fit(list(1:4, 1:3)),
                     fit(nested, c(1, 0, 1)), fit(nested, scale = -1),
                     fit(nested, scale = 2), fit(list(1:3, 4:5))))
    expect_false(any(grepl("nested", route)))
})

test_that("a failed nested step leaves the original solver available", {
  og <- overlap_group_matrix(list(1:3, 2:3), 3L)
  # The zero Gram matrix has no positive trial curvature.
  f <- sparsenal(matrix(0, 6, 3), 1:6, penalty = "groupfused", D = og$D,
                 d.groups = og$d.groups, lambda = c(2, 1))
  expect_true(all(f$certified))
  expect_true(all(f$beta == 0))
  expect_true(all(f$diagnostics$solver_route == "groupfused-nested+groupfused-z"))
})

test_that("a small active group is preserved when zeroing breaks stationarity", {
  X <- diag(c(1e4, 1e4, 1))
  D <- sparsenal:::.as_dgC_matrix(Matrix::Diagonal(3))
  b <- matrix(c(2e-7, 3e-7, 0), 3)
  z <- matrix(c(1, 1, .1), 3)
  y <- drop(X %*% b) + c(1e-4, 1e-4, .1)
  solve_gap <- function() sparsenal:::.groupfused_gap_certify(
    X, y, D, 0:2, rep(1, 3), 1, b, 0, z, 1e-6, exact_zero = TRUE)
  quick <- sparsenal:::.selection_certify_cpp(X, y, D, 0:2, rep(1, 3),
                                             1, b, z, 1e-6, FALSE)
  expect_true(quick$zero_rejected)
  fast <- solve_gap()
  testthat::local_mocked_bindings(.selection_certify_cpp = function(...) list())
  ref <- solve_gap()
  expect_true(fast$zero_rejected && ref$zero_rejected)
  expect_identical(fast$beta, ref$beta)
  expect_identical(fast$beta, b)
  expect_lt(fast$gap, 1e-6)
})

test_that("correlated designs recover a solution constructed from the KKT equations", {
  # Construct y = X b + r with X'r = D'z. Since X is nonsingular
  # and z is a subgradient at b, b is the unique minimizer.
  groups <- list(1:4, 2:4, 3:4, 5:8, 5:6, 7:8)
  og <- overlap_group_matrix(groups, 8L)
  b <- c(1, -2, 0, 0, 0, 0, .5, -.25)
  w <- c(1, 1.5, 2, 1, .5, .25)
  z <- unlist(lapply(seq_along(groups), function(k) {
    v <- b[groups[[k]]]
    if (all(v == 0)) v <- c(.3, -.4) else v <- v / sqrt(sum(v^2))
    w[k] * v
  }))
  X <- chol(.93^abs(outer(1:8, 1:8, "-")))
  y <- drop(X %*% b + solve(t(X), as.numeric(Matrix::crossprod(og$D, z))))
  f <- sparsenal(X, y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                 group.weights = w, lambda = 1, tol = 1e-9)
  expect_true(f$certified)
  expect_equal(f$diagnostics$solver_route, "groupfused-nested")
  expect_lt(max(abs(f$beta[, 1] - b)), 1e-8)
  expect_true(all(f$beta[b == 0, 1] == 0))
})
