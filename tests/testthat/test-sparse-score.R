test_that("a dependent block of scores does not consume unrelated observations", {
  # Four distinct columns occupy rows 2 and 6. The last column is
  # independent of the block. The fourth row belongs to neither.
  B <- matrix(0, 9, 5)
  B[c(2, 6), 1:4] <- rbind(c(2, 3, 4, 5), c(5, 4, 3, 2))
  B[c(1, 3, 7), 5] <- c(1, 1, -1)
  Q <- sparsenal:::.gl_score_basis(B, qr(B))
  expect_equal(Q %*% crossprod(Q, B), B, tolerance = 1e-12)
  expect_lt(max(abs(Q[4, ])), 1e-12)
  expect_equal(crossprod(Q), diag(3), tolerance = 1e-12)
  # A sparse column that shares only part of its support with the
  # other columns must also lie in the span of the returned basis.
  B[6, 5] <- 1
  Q <- sparsenal:::.gl_score_basis(B, qr(B))
  expect_equal(Q %*% crossprod(Q, B), B, tolerance = 1e-12)
})
