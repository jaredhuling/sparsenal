test_that("projected rounding intervals preserve every admissible shift", {
  for (k in 1:3) {
    width <- c(2L, 32L, 20L)[k]
    unit <- seq_len(k) / 7
    Q <- diag(k + 2L)[, seq_len(k), drop = FALSE]
    M <- diag(k + 2L)[, seq_len(k), drop = FALSE]
    M[1, ] <- (-1)^seq_len(k)
    b <- c(rep(0.345, k), 0, 0)
    at <- .robust_offset_grid(b, M, Q, unit, 0.15)
    all <- unit * t(as.matrix(expand.grid(rep(list(seq.int(-width, width)), k))))
    keep <- colSums(abs(crossprod(Q, b - M %*% all)) > 0.15) == 0
    signature <- function(x) apply(round(x / unit), 2, paste, collapse = ",")
    expect_setequal(signature(at), signature(all[, keep, drop = FALSE]))
  }
})

test_that("Huber score adjustments respect the intercept and discrete coordinates", {
  step <- function(A, g, unit = 0.25)
    .robust_offset_step(A, g, 2L, unit, rep(1, 3), diag(3), rep(1, 3),
                        target = 0.01, limit = 1)
  g <- c(0.12, -0.501, -0.2)
  s <- step(diag(3), g)
  expect_equal(s[2], 0.5, tolerance = 1e-10)
  expect_lt(abs(s[3] + g[3]), 1e-12)
  expect_lt(max(abs(s + g)), 0.01)
  expect_null(step(diag(3), c(0, 0.12, 0)))
  expect_null(step(diag(c(0, 1, 1)), g))
})
