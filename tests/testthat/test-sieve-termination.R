test_that("Gaussian adaptive sieving exposes the last reduced solve termination", {
  set.seed(26101230)
  x <- matrix(rnorm(40*120),40,120); y <- x[,1]+rnorm(40)
  for (X in list(x,Matrix::Matrix(x,sparse=TRUE))) {
    f <- suppressWarnings(sparsenal(X,y,lambda=c(.02,.01),tol=1e-12,
      control=list(max_outer=1, fdev=0, devmax=1)))
    expect_true(all(grepl("adaptive-sieving",f$solver_route)))
    expect_true(any(!f$certified))
    expect_false(anyNA(f$solver_converged))
    expect_true(all(!f$solver_converged))
    expect_true(all(f$solver_termination_reason=="iteration_limit"))
    expect_true(all(f$stopping_reason[!f$certified]=="iteration_limit"))
    expect_identical(f$certified,is.finite(f$kkt)&f$kkt<=f$tol)
  }
})

test_that("empty sieve status and path trimming preserve the diagnostic contract", {
  withr::local_envvar(SSNAL_LASSO_DESIGN = "0")   # the engine under test, not the working-set lasso path
  set.seed(26101231)
  x <- matrix(rnorm(30*90),30,90); y <- rnorm(30)
  f <- sparsenal(x,y,lambda=1e6,control = list(fdev=0, devmax=1))
  expect_true(f$certified)
  expect_true(is.na(f$solver_converged))
  expect_identical(f$solver_termination_reason,"empty_working_set")
  expect_identical(f$stopping_reason,"certificate_passed")
  res <- list(beta=matrix(0,2,3),solver_converged=c(TRUE,FALSE,NA),
    solver_termination_reason=c("converged","iteration_limit","empty_working_set"))
  trimmed <- sparsenal:::.trim_path(res,c(3,2,1),1)$res
  expect_identical(trimmed$solver_converged,TRUE)
  expect_identical(trimmed$solver_termination_reason,"converged")
  fields <- f; fields$solver_converged <- FALSE
  fields$solver_termination_reason <- "iteration_limit"
  diagnostic <- sparsenal:::.fit_diagnostic_table(fields,f$fit_spec,NULL)
  expect_true(diagnostic$certified)
  expect_identical(diagnostic$stopping_reason,"certificate_passed")
  expect_identical(diagnostic$solver_termination_reason,"iteration_limit")
})
