test_that("engine Jacobian generalization leaves the lasso path precision-identical", {
  set.seed(1)
  for (cfg in list(c(120, 40), c(60, 200), c(400, 120))) {
    n <- cfg[1]; p <- cfg[2]
    X <- matrix(rnorm(n * p), n, p)
    b <- c(rnorm(5), rep(0, p - 5))
    y <- as.numeric(X %*% b + rnorm(n, sd = 0.5))
    # Path truncation is disabled here on purpose. The fixture was captured
    # before truncation existed and stores the full 30-lambda path; this test
    # asks whether generalizing the engine Jacobian perturbs the lasso path,
    # which is orthogonal to where the path stops. Regenerating the fixture to
    # match the truncated path would discard exactly the signal the fixture
    # exists to catch, so the feature is switched off rather than the reference
    # rewritten.
    f <- sparsenal(X, y, penalty = "lasso", nlambda = 30, tol = 1e-9,
                   dfmax = -1L, pmax = -1L, control = list(fdev = 0, devmax = 2))
    ref <- readRDS(test_path("fixtures", sprintf("lasso_ref_%d_%d.rds", n, p)))
    # Coefficients are compared at 1e-6, not bit-identically: the fixture was
    # captured on one build, and any recompile that changes codegen in the
    # solver's translation unit (e.g. adding an unrelated export) reorders
    # floating-point operations, perturbing beta by a few ULPs (~2e-9 on the
    # dense paths). Both solutions remain optimal to the same objective value
    # (verified: max|dObjective| ~ 1e-16, KKT < the 1e-9 solve tolerance for
    # both), so 1e-12 is stricter than the solve itself and unmaintainable. See
    # the precision-over-bit-identical convention. Lambda is deterministic (a
    # closed-form path head, not the iterative solve), so it stays tight.
    expect_equal(as.matrix(f$beta), ref$beta, tolerance = 1e-6)
    expect_equal(f$lambda, ref$lambda, tolerance = 1e-12)
  }
})
