# Large dense products use Apple's Accelerate library on Macs with Apple
# silicon (inst/include/apple_products.h). apple_products_cpp() is NA elsewhere.
use_apple <- function(on, code) {
  before <- apple_products_cpp(on)
  on.exit(apple_products_cpp(before))
  force(code)
}

test_that("fits agree with and without Apple's library", {
  skip_if(is.na(apple_products_cpp(NA)), "Apple's library is not used here")
  set.seed(20261228)
  for (dims in list(c(1500, 120), c(120, 600))) {
    n <- dims[1]; p <- dims[2]
    x <- matrix(rnorm(n * p), n) + rnorm(n)
    y <- drop(x[, 1:10] %*% rep(c(1, -1), 5)) + rnorm(n)
    calls <- list(
      lasso = function() sparsenal(x, y, nlambda = 15),
      mcp = function() sparsenal(x, y, penalty = "mcp", nlambda = 15),
      group = function() sparsenal(x, y > 0, family = "binomial", penalty = "group", groups = rep(seq_len(p / 5), each = 5), nlambda = 15),
      fused = function() sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(p), nlambda = 15))
    for (nm in names(calls)) {
      a <- use_apple(TRUE, calls[[nm]]()); b <- use_apple(FALSE, calls[[nm]]())
      expect_equal(a$lambda, b$lambda, tolerance = 1e-10, info = nm)
      expect_equal(a$objective, b$objective, tolerance = 1e-9, info = nm)
      expect_equal(as.matrix(a$beta), as.matrix(b$beta), tolerance = 1e-5, info = nm)
      expect_true(all(a$certified), info = nm)
    }
  }
})

test_that("the compiled products agree with those of R", {
  set.seed(20261229)
  x <- matrix(rnorm(400 * 60), 400); B <- matrix(rnorm(60 * 7), 60); r <- matrix(rnorm(400 * 3), 400)
  N <- Matrix::sparseMatrix(i = 1:60, j = rep(1:4, each = 15), x = rnorm(60), dims = c(60, 4))
  for (on in c(TRUE, FALSE)) use_apple(on, {
    expect_equal(.dense_mult(x, B), x %*% B)
    expect_equal(.dense_mult(x, B[, 1]), x %*% B[, 1])
    expect_equal(.dense_crossprod(x, r), crossprod(x, r))
    expect_equal(.dense_mult(x, N), as.matrix(x %*% N))
  })
  expect_error(dense_product_cpp(x, r, FALSE), "dimension")
  expect_error(dense_sparse_product_cpp(x, Matrix::t(N)), "dimension")
})

test_that("forked and profiled fits work after a fit in the same session", {
  skip_on_cran()
  skip_on_os("windows")
  set.seed(20261230)
  x <- matrix(rnorm(3000 * 200), 3000); y <- drop(x[, 1:5] %*% rep(1, 5)) + rnorm(3000)
  f <- function(i) sum(sparsenal(x, y, penalty = "genlasso", D = fusion_matrix_1d(200), nlambda = 20)$objective)
  reference <- f(1)
  forked <- parallel::mclapply(1:2, f, mc.cores = 2)
  expect_equal(forked, list(reference, reference))
  prof <- tempfile(); Rprof(prof, interval = 0.002)
  profiled <- tryCatch(vapply(1:5, f, numeric(1)), finally = Rprof(NULL))
  expect_equal(profiled, rep(reference, 5))
})
