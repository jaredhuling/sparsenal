test_that("parallel folds stay within the core limit of R CMD check", {
  withr::local_envvar(`_R_CHECK_LIMIT_CORES_` = "TRUE")
  expect_lte(sparsenal:::.cv_fork_count(10), 2L)
  expect_lte(sparsenal:::.cv_threads_auto_count(10), 2L)
  withr::local_envvar(`_R_CHECK_LIMIT_CORES_` = "false")
  expect_lte(sparsenal:::.cv_fork_count(3), 3L)
  expect_gte(sparsenal:::.cv_fork_count(3), 1L)
})
