# Active-set correction of the z-form Newton step and the adaptive
# forcing term of the selection-row step. No timing thresholds.
.gf_env_fit <- function(env, ...) withr::with_envvar(env, do.call(sparsenal, exported_args(list(...))))

test_that("nested groups: the corrected step certifies every path point", {
  withr::local_envvar(c(SSNAL_GF_NESTED = "0"))  # exercise the general solver
  # Nested groups j:p put interior blocks close to their ball boundary; the
  # uncorrected Newton step carries them across it and the line search jams,
  # so one point of this path can stop at the precision floor uncertified;
  # that point is re-solved during certification with the active-set
  # correction. Whether the default route jams depends on rounding, so the
  # check of the re-solve is skipped when it does not.
  set.seed(3182810)
  p <- 30L; n <- 300L
  b0 <- numeric(p); b0[1:4] <- rnorm(4)
  x <- matrix(rnorm(n * p), n); y <- drop(x %*% b0) + rnorm(n, sd = 2)
  og <- overlap_group_matrix(lapply(1:p, function(j) j:p), p)
  args <- list(x = x, y = y, penalty = "groupfused", D = og$D,
               d.groups = og$d.groups, nlambda = 50)
  on <- do.call(.gf_env_fit, c(list(env = c(SSNAL_GF_ACTIVE_CORRECTION = NA)), args))
  # Without the correction a point can stop uncertified, with a warning.
  off <- suppressWarnings(do.call(.gf_env_fit, c(list(env = c(SSNAL_GF_ACTIVE_CORRECTION = "0")),
                                                 args, list(lambda = on$lambda))))
  expect_true(all(on$certified))
  rescued <- !off$certified
  # The default route itself is unchanged: points certified without the
  # correction are identical.
  expect_equal(on$beta[, !rescued, drop = FALSE], off$beta[, !rescued, drop = FALSE])
  both <- on$certified & off$certified
  expect_lt(max(abs(on$objective[both] - off$objective[both]) /
                (1 + abs(off$objective[both]))), 1e-7)
  skip_if_not(any(rescued), "the default route certified every point here")
  expect_true(all(on$polished[rescued]))
})

test_that("the forcing term sets the acceptance threshold of the selection step", {
  # grad = (1 + delta) D x is inconsistent with x, so the step's residual is a
  # fixed fraction of the projected gradient; acceptance is monotone in eta.
  p <- 4L
  D <- sparsenal:::.as_dgC_matrix(Matrix::Diagonal(p))
  set.seed(3311401)
  a <- matrix(rnorm(20 * p), 20, p)
  probe <- function(eta, delta = 1e-4, check = TRUE)
    sparsenal:::.groupfused_selection_step_cpp(crossprod(a), D, c(0L, 0L, 1L, 1L),
      c(1, 1), c(0.6, -0.3, 0.01, -0.02), c(1, -0.5, 0.2, 0.1),
      grad_multiplier = 1 + delta, eta = eta, ascent_check = check)$accepted
  acc <- vapply(c(1e-8, 1e-6, 1e-3, 0.1, 0.9), probe, logical(1))
  expect_equal(acc, c(FALSE, FALSE, TRUE, TRUE, TRUE))
  # A larger inconsistency needs a larger forcing term.
  expect_equal(vapply(c(1e-3, 0.1), probe, logical(1), delta = 1e-2), c(FALSE, TRUE))
  # A step is rejected under the fixed term (1e-8, no ascent test) and
  # accepted under the adaptive term at an intermediate iterate.
  expect_false(probe(1e-8, delta = 1e-5, check = FALSE))
  expect_true(probe(1e-3, delta = 1e-5))
})

test_that("adaptive and fixed forcing give the same certified path", {
  withr::local_envvar(c(SSNAL_GF_NESTED = "0"))  # exercise the general solver
  # A design with (nested groups, n = 160, p = 40). Rejection
  # counts depend on rounding in an ill-conditioned direct solve, so only
  # invariants are checked.
  set.seed(2311303)
  p <- 40L; n <- 160L
  x <- matrix(rnorm(n * p), n, p) %*% chol(0.9^abs(outer(1:p, 1:p, `-`)))
  y <- drop(x %*% c(c(1.5, -1, .8, .5), rep(0, p - 4))) + rnorm(n, sd = .5)
  G <- lapply(seq_len(p), function(j) j:p)
  og <- overlap_group_matrix(G, p)
  args <- list(x = x, y = y, penalty = "groupfused", D = og$D, d.groups = og$d.groups,
               group.weights = sqrt(lengths(G)), nlambda = 12, fdev = 0, devmax = 2)
  on <- do.call(.gf_env_fit, c(list(env = c(SSNAL_GF_ADAPTIVE_FORCING = NA)), args))
  off <- do.call(.gf_env_fit, c(list(env = c(SSNAL_GF_ADAPTIVE_FORCING = "0")),
                                args, list(lambda = on$lambda)))
  for (d in list(on$diagnostics, off$diagnostics))
    expect_equal(d$groupfused_selection_attempted,
                 d$groupfused_selection_accepted + d$groupfused_selection_rejected)
  expect_true(all(on$certified))
  expect_equal(on$certified, off$certified)
  expect_lt(max(abs(on$objective - off$objective) / (1 + abs(off$objective))), 1e-7)
})

test_that("the radial step moves forced blocks onto their spheres", {
  # When every free block is forced, the corrected step is the radial moves
  # alone (no free direction remains), and the line search runs on it.
  id <- c(0L, 0L, 1L, 2L, 2L)
  w <- c(1, 2, 0.5)
  z <- c(0.3, 0.4, 0.2, -0.1, 0.2)       # block norms 0.5, 0.2, 0.224: all inside
  dz <- sparsenal:::.groupfused_radial_step_cpp(id, w, z, 1, c(0L, 2L), numeric(5))
  znew <- z + dz
  expect_equal(sqrt(sum(znew[1:2]^2)), 1, tolerance = 1e-14)
  expect_equal(sqrt(sum(znew[4:5]^2)), 0.5, tolerance = 1e-14)
  expect_equal(dz[3], 0)                       # block not listed
  expect_equal(znew[1] / znew[2], z[1] / z[2])  # radial: direction unchanged
  base <- c(0, 0, 0.1, 0, 0)
  expect_equal(sparsenal:::.groupfused_radial_step_cpp(id, w, z, 1, c(0L, 2L), base),
               dz + base)
})
