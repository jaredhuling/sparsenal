test_that(".family_name resolves string, generator, and object", {
  expect_identical(sparsenal:::.family_name("binomial"), "binomial")
  expect_identical(sparsenal:::.family_name(c("gaussian","binomial")), "gaussian")
  expect_identical(sparsenal:::.family_name(poisson), "poisson")
  expect_identical(sparsenal:::.family_name(Gamma("log")), "Gamma")
})

test_that(".validate_y coerces a 2-level binomial factor to 0/1 with a message", {
  # Explicit level order so first level -> 0, second -> 1 is deterministic
  # (a bare factor() sorts levels alphabetically, an easy-to-miss gotcha this
  # very validator surfaces to the user via its message).
  y <- factor(c("ctrl","case","case","ctrl"), levels = c("ctrl","case"))
  expect_message(out <- sparsenal:::.validate_y(y, "binomial"), "ctrl")
  expect_identical(out, c(0, 1, 1, 0))
})

test_that(".validate_y rejects bad binomial / factor / matrix y", {
  expect_error(sparsenal:::.validate_y(c(0,1,2), "binomial"), "\\{0,1\\}")
  expect_error(sparsenal:::.validate_y(factor(letters[1:3]), "binomial"), "2 levels")
  expect_error(sparsenal:::.validate_y(factor(1:3), "poisson"), "numeric")
  expect_error(sparsenal:::.validate_y(matrix(1:4, 2), "binomial"), "two-column")
  expect_error(sparsenal:::.validate_y(matrix(1:4, 2), "gaussian"), "matrix")
  # an n x 1 matrix (the common X %*% beta idiom) must flatten, not error
  expect_identical(sparsenal:::.validate_y(matrix(c(1.5, 2.5, 3.5), 3), "gaussian"),
                   c(1.5, 2.5, 3.5))
})

test_that(".validate_y enforces poisson/Gamma domains, no-op on valid", {
  expect_error(sparsenal:::.validate_y(c(1,-1,2), "poisson"), "non-negative")
  expect_error(sparsenal:::.validate_y(c(1,0,2), "Gamma"), "positive")
  expect_identical(sparsenal:::.validate_y(c(0,1,1), "binomial"), c(0,1,1))
  expect_identical(sparsenal:::.validate_y(c(1.5, 2.0), "gaussian"), c(1.5, 2.0))
})

test_that(".validate_x coerces numeric data.frame, errors on factor columns", {
  m <- matrix(rnorm(20), 5, 4)
  expect_equal(sparsenal:::.validate_x(as.data.frame(m)), m, ignore_attr = TRUE)
  df <- data.frame(a = 1:3, grp = factor(c("x","y","x")))
  expect_error(sparsenal:::.validate_x(df), "grp")
  expect_identical(sparsenal:::.validate_x(m), m)   # no-op on numeric matrix
})

test_that("dense x and y reject non-finite and empty inputs", {
  expect_error(sparsenal:::.validate_x(matrix(c(1, Inf), 1)), "finite")
  expect_error(sparsenal:::.validate_x(matrix(numeric(), 0, 2)), "one row")
  expect_error(sparsenal:::.validate_y(c(1, NA), "gaussian"), "finite")
  expect_error(sparsenal:::.validate_y(numeric(), "gaussian"), "observation")
})

test_that("observation and path-control validators reject unsafe values", {
  expect_error(sparsenal:::.validate_observation_args(1:2, NULL, 3), "length")
  expect_error(sparsenal:::.validate_observation_args(c(0, 0), NULL, 2),
               "positive sum")
  expect_error(sparsenal:::.validate_observation_args(NULL, c(0, Inf), 2),
               "offset.*finite")
  expect_error(sparsenal:::.validate_path_controls(c(1, 0), 10, NULL, 1e-6,
                                                   NULL, 0, 0.999),
               "lambda.*positive")
  expect_error(sparsenal:::.validate_path_controls(NULL, 0, NULL, 1e-6,
                                                   NULL, 0, 0.999),
               "nlambda")
})

test_that(".as_dgC_matrix preserves sparse operators and safely normalizes classes", {
  dense <- matrix(c(1, 0, -2, 3), 2, 2)
  diagonal <- Matrix::Diagonal(4, x = seq_len(4))
  logical_sparse <- Matrix::Matrix(diag(3) != 0, sparse = TRUE)

  expect_no_warning(dense_sp <- sparsenal:::.as_dgC_matrix(dense))
  expect_no_warning(diag_sp <- sparsenal:::.as_dgC_matrix(diagonal))
  expect_no_warning(logical_sp <- sparsenal:::.as_dgC_matrix(logical_sparse))

  expect_s4_class(dense_sp, "dgCMatrix")
  expect_s4_class(diag_sp, "dgCMatrix")
  expect_s4_class(logical_sp, "dgCMatrix")
  expect_equal(as.matrix(dense_sp), dense)
  expect_equal(as.matrix(diag_sp), as.matrix(diagonal))
  expect_equal(as.matrix(logical_sp), 1.0 * as.matrix(logical_sparse))

  # Already-canonical input is returned directly: no O(m*p) dense round-trip and
  # no unnecessary sparse copy.
  expect_identical(sparsenal:::.as_dgC_matrix(dense_sp), dense_sp)
  bad <- dense_sp
  bad@x[1] <- Inf
  expect_error(sparsenal:::.as_dgC_matrix(bad), "D.*finite")
})

test_that(".native_family_error lists supported pairs", {
  expect_error(sparsenal:::.native_family_error("quasipoisson","log"),
               "binomial.logit")
})
