.robust_face_dual_case <- function() {
  set.seed(20261101)
  n <- 120; p <- 30
  x <- matrix(rnorm(n * p), n, p)
  b <- rep(c(0, 1.5, 1.5, 0, -1, -1), each = 5)
  y <- as.numeric(x %*% b) + rt(n, 3)
  bad <- sample(n, 12); y[bad] <- y[bad] + 10
  D <- fusion_matrix_1d(p)
  fit <- fit_robust(x, y, penalty = "genlasso", D = D, level = 0.01, seed = 20261102)
  X <- Matrix::Matrix(cbind(1, x), sparse = TRUE)
  DF <- Matrix::Matrix(cbind(0, as.matrix(D)), sparse = TRUE)
  list(fit = fit, X = X, y = y, DF = DF, w = rep(1, n))
}

.robust_face_dual_audit <- function(cs, beta, outlier) {
  sparsenal:::.robust_audit(cs$X, cs$y, cs$DF, beta, outlier, cs$w,
    cs$fit$lambda, cs$fit$delta, 1e-6, 5000L, 1000L)
}

test_that("an accurate scalar fit keeps the bounded least-squares dual", {
  cs <- .robust_face_dual_case()
  expect_identical(cs$fit$status, "validated_numerically")
  u <- as.numeric(cs$DF %*% cs$fit$beta_full)
  # The design must exercise both fused and separated difference rows.
  expect_true(any(abs(u) < 1e-9)); expect_true(any(abs(u) > 1e-3))
  a <- .robust_face_dual_audit(cs, cs$fit$beta_full, cs$fit$outlier)
  expect_true(a$valid)
  expect_identical(a$penalty_dual_candidate, "bounded_least_squares")
})

test_that("an imprecise bounded dual is replaced by the face dual", {
  cs <- .robust_face_dual_case()
  real <- sparsenal:::.robust_penalty_dual
  testthat::local_mocked_bindings(
    .robust_penalty_dual = function(...) {
      out <- real(...)
      # Stop 1e-5 (relative) inside the bounds, as a loose optimizer would.
      out$z <- out$z * (1 - 1e-5)
      out
    }, .package = "sparsenal")
  a <- .robust_face_dual_audit(cs, cs$fit$beta_full, cs$fit$outlier)
  # The shrunken dual alone fails the unchanged audit.
  loose <- sparsenal:::.robust_audit_dual(sparsenal:::.robust_penalty_dual(cs$X,
    cs$DF, cs$fit$beta_full, a$score, cs$fit$lambda)$z, cs$X, cs$y, cs$DF,
    cs$fit$beta_full, cs$fit$outlier, cs$w, cs$fit$lambda, cs$fit$delta, 1e-6,
    1000L, cs$w > 0, cs$y - as.numeric(cs$X %*% cs$fit$beta_full), a$score,
    as.numeric(cs$DF %*% cs$fit$beta_full),
    as.numeric(Matrix::crossprod(cs$X, a$score)),
    sparsenal:::.robust_column_scale(cs$X, cs$w))
  expect_false(loose$valid)
  expect_true(a$valid)
  expect_identical(a$penalty_dual_candidate, "face")
  # Rows with D beta != 0 sit exactly at +-lambda, so complementarity vanishes.
  expect_lte(a$complementarity, 1e-10 * (1 + abs(a$objective)))
  expect_lte(a$box, 0)
  u <- as.numeric(cs$DF %*% cs$fit$beta_full)
  on <- abs(u) > 1e-9 * max(1, max(abs(u)))
  expect_equal(a$penalty_dual[on], cs$fit$lambda * sign(u[on]))
})

test_that("the face dual does not certify a non-optimal coefficient vector", {
  cs <- .robust_face_dual_case()
  beta <- cs$fit$beta_full
  set.seed(20261103)
  beta[-1] <- beta[-1] + rnorm(length(beta) - 1, sd = 1e-3)
  r <- cs$y - as.numeric(cs$X %*% beta)
  outlier <- sparsenal:::.robust_soft_threshold(r, cs$fit$delta)
  a <- .robust_face_dual_audit(cs, beta, outlier)
  expect_false(a$valid)
  expect_identical(a$penalty_dual_candidate, "bounded_least_squares")
  face <- sparsenal:::.robust_face_dual(cs$DF, as.numeric(cs$DF %*% beta),
    as.numeric(Matrix::crossprod(cs$X, pmax(-cs$fit$delta, pmin(cs$fit$delta, r)))),
    cs$fit$lambda, 1000L)
  checked <- sparsenal:::.robust_audit_dual(face, cs$X, cs$y, cs$DF, beta, outlier,
    cs$w, cs$fit$lambda, cs$fit$delta, 1e-6, 1000L, cs$w > 0, r,
    pmax(-cs$fit$delta, pmin(cs$fit$delta, r)), as.numeric(cs$DF %*% beta),
    as.numeric(Matrix::crossprod(cs$X, pmax(-cs$fit$delta, pmin(cs$fit$delta, r)))),
    sparsenal:::.robust_column_scale(cs$X, cs$w))
  expect_false(checked$valid)
})
