mk_res <- function() {
  set.seed(1); n <- 120; p <- 15
  x <- matrix(rnorm(n * p), n, p)
  y <- x %*% c(rep(1.2, 4), rep(0, p - 4)) + rnorm(n)
  lasso_infer(x, y, lambda = 0.05)
}

test_that("confint.sparsenal_psi returns a 2-col matrix matching the table", {
  r <- mk_res()
  ci <- confint(r)
  expect_true(is.matrix(ci))
  expect_identical(colnames(ci), c("conf.low", "conf.high"))
  expect_identical(rownames(ci), as.character(r$table$term))
  expect_equal(ci[, "conf.low"], r$table$conf.low, ignore_attr = TRUE)
  expect_equal(ci[, "conf.high"], r$table$conf.high, ignore_attr = TRUE)
})

test_that("confint parm subsets, and mismatched level errors", {
  r <- mk_res()
  if (nrow(r$table) >= 1) {
    t1 <- as.character(r$table$term)[1]
    ci1 <- confint(r, parm = t1)
    expect_identical(rownames(ci1), t1)
  }
  expect_error(confint(r, level = 0.90), "level")
})

test_that("coef.sparsenal_psi returns named estimates", {
  r <- mk_res()
  co <- coef(r)
  expect_equal(unname(co), r$table$estimate, ignore_attr = TRUE)
  expect_identical(names(co), as.character(r$table$term))
})

test_that("summary.sparsenal_psi runs and returns invisibly", {
  r <- mk_res()
  expect_output(s <- summary(r))
  expect_identical(s, r)
})
