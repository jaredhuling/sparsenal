test_that("a zero weight above the TWIN peak contributes neither a penalty nor a gap", {
  y <- c(0, .2, 4, 4.1, .1, 0, -3, -3.2)
  D <- kronecker(diag(2), diff(diag(4)))
  id <- rep(1:3, 2)
  use <- id != 2
  fit <- function(pen, rows, w)
    sparsenal(NULL, y, penalty = pen, D = D[rows, , drop = FALSE],
              d.groups = id[rows], group.weights = w, lambda = c(.2, .05), tau = .75)
  for (pen in c("groupfusedtwin.a", "groupfusedtwin.b")) {
    a <- fit(pen, rep(TRUE, length(id)), c(1, 0, 1.3))
    b <- fit(pen, use, c(1, 1.3))
    expect_true(all(a$certified & b$certified))
    expect_lt(max(a$local_gap), 1e-6)
    expect_gt(min(abs(D[!use, ] %*% as.matrix(a$beta))), .75)
    expect_lt(max(abs(a$dual[!use, ])), 1e-7)
    expect_equal(a$objective, b$objective, tolerance = 1e-6)
    expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5)
  }
})

test_that("refinement verifies the returned TWIN coefficients and multiplier together", {
  # Seed derived from the third-difference panel, first replicate.
  set.seed(2053742152L)
  y <- as.numeric(1:32 > 14) + .7 * pmax(0, 1:32 - 23) / 9 + rnorm(32, sd = .2)
  D <- diff(diag(32), differences = 3)
  w <- rep(c(.55, 1, 1.75), length.out = nrow(D))
  f <- sparsenal(NULL, y, D = D, penalty = "gentwin.b", d.weights = w,
                 tau = .75, lambda = c(1.5, .6, .25, .07, .01))
  par <- .ncg_par("twin", D, seq_len(nrow(D)), w, tau = .75, variant = 1L)
  expect_true(all(f$certified))
  for (j in seq_along(f$lambda)) {
    b <- as.numeric(f$beta[, j])
    z <- f$dual[, j]
    expect_lte(.ncg_kkt_twin(par, y, b, z, f$lambda[j]), 1e-6)
    M <- .ncg_majorant(par, drop(D %*% b), f$lambda[j])
    g <- .ncg_dn_bound(par, M, y, rep(1, length(b)), b, z)
    expect_lte(g$bound, 1e-6 * f$objective[j])
  }
})
