test_that("a small user grid cannot substitute nonzero slopes for the zero fit", {
  fold <- rep(1:3, each = 40L)
  a <- rep(c(-1, 1), 60)
  b <- rep(c(-1, -1, 1, 1), 30)
  x <- cbind(a, b)
  y <- a * c(-1, 0, 1)[fold] + 6e-6 * b
  # Every training mean is zero. Two training slopes remain nonzero
  # even at 1000 times the largest penalty in the requested grid.
  for (pen in c("mcp", "groupmcp", "twin.b")) {
    cv <- cv.sparsenal(x, y, penalty = pen, lambda = c(3e-5, 1e-6), foldid = fold,
                       groups = if (pen == "groupmcp") 1:2)
    expect_true(all(cv$sparsenal.fit$beta[, 1] == 0))
    expect_true(isTRUE(cv$fold_diagnostics$zero_model$verified))
    expect_equal(cv$cvm[1], mean(y^2), tolerance = 1e-11)
    if (pen == "mcp") expect_equal(cv$cvm[2], 1.5, tolerance = 1e-8)
  }
})

test_that("a zero Cox score on pairs agrees with the tied-risk calculation", {
  m <- 24L
  fold <- rep(1:3, each = 2L * m)
  x <- cbind(rep(c(-1, 1), 3 * m), rep(c(-1, -1, 1, 1), 3 * m / 2))
  event <- c(rep(c(-1, 1, 1, 1), m / 4), rep(c(-1, 1), m / 2),
             rep(c(-1, -1, -1, 1), m / 4))
  status <- as.numeric(x[, 1] == rep(event, each = 2L))
  y <- cbind(time = 2 - status, status = status)
  # One death in each risk set of size two, with equal risks under
  # the zero model. A tied risk receives half credit for concordance.
  for (measure in c("deviance", "deviance.lp", "C")) {
    cv <- cv.sparsenal(x, y, family = "cox", penalty = "mcp", foldid = fold,
                       strata = rep(1:(3 * m), each = 2L),
                       lambda = c(1e-5, 2e-6), type.measure = measure)
    expect_true(all(cv$sparsenal.fit$beta == 0))
    expect_true(cv$fold_diagnostics$zero_model$verified)
    expect_equal(cv$cvm, rep(if (measure == "C") 0.5 else log(2), 2), tolerance = 1e-10)
  }
})

test_that("the auxiliary fit has to certify the zero model", {
  expect_warning(z <- .cv_zero_search(1e-8, function(lam) list(ok = FALSE)),
                 "Unable to verify the zero model")
  expect_false(z$diagnostics$verified)
  expect_warning(z <- .cv_zero_search(1e-8, function(lam) stop("fit failed")),
                 "fit failed")
  expect_false(z$diagnostics$verified)
})

test_that("the zero model depends on penalized effects at the given lambda", {
  # A zero or tiny penalty value does not imply a zero effect. The
  # weight-zero column and the scale at other lambdas are irrelevant.
  f <- list(penalty = "mcp", beta = rbind(c(1e11, 1e11, 1), c(0, 1e-6, 1)),
            penalty.factor = c(0, 1), lambda = c(10, 1e-14, 0),
            penalty_value = c(0, 1e-28, 0))
  expect_identical(.cv_zero_fit(f), c(TRUE, FALSE, FALSE))
  f$penalty <- "groupmcp"
  f$groups <- c(1, 2)
  f$group.weights <- c(0, 1)
  expect_identical(.cv_zero_fit(f), c(TRUE, FALSE, FALSE))
  f$groups <- list(1, 1:2)
  f$beta <- rbind(c(1, 0, 0), c(0, 0, 1))
  expect_identical(.cv_zero_fit(f), c(FALSE, TRUE, FALSE))
  f$latent <- rbind(c(1, 1, 0), c(0, -1, 0), c(0, 0, 1))
  expect_identical(.cv_zero_fit(f), c(TRUE, FALSE, FALSE))
})

test_that("a common level can give a zero model with nonzero slopes", {
  # The first contrast is of rounding size on the scale of its own
  # two summands. The third row of beta is a separate, free effect.
  D <- Matrix::Matrix(rbind(c(-1, 1, 0), c(0, 0, 1)), sparse = TRUE)
  b <- cbind(c(2, 2 + 2e-15, 1e10), c(2, 2.0000001, 1e10))
  f <- list(penalty = "groupfusedmcp", lambda = c(3, 1),
            beta = b, D = D, d.groups = 0:1, group.weights = c(1, 0))
  expect_identical(.cv_zero_fit(f), c(TRUE, FALSE))
  f$D <- NULL
  f$term_penalty <- list(D = D, id = 1:2, from = 1:3, w = c(1, 0))
  expect_identical(.cv_zero_fit(f), c(TRUE, FALSE))
  f$latent <- b[, 2:1]
  expect_identical(.cv_zero_fit(f), c(FALSE, TRUE))
})

test_that("a formula with fusion scores the fitted common slope", {
  fold <- rep(1:3, each = 40L)
  x <- rep(c(-1, 1), 60)
  site <- factor(rep(c("a", "a", "b", "b"), 30))
  # Each site has the same number of observations at each value of x.
  # On the full sample both slopes are 2. They differ on two training
  # samples. Requiring the slopes to agree leaves the common slope at 2.
  y <- 2 * x + x * ifelse(site == "a", -1, 1) * c(-1, 0, 1)[fold]
  d <- data.frame(x, site, y)
  f <- cv.sparsenal(y ~ fuse(x, by = site), data = d, penalty = "mcp",
                    foldid = fold, lambda = c(0.2, 0.05))
  expect_true(all(f$eligible))
  expect_true(isTRUE(f$fold_diagnostics$zero_model$verified))
  expect_equal(f$cvm, rep(mean((y - 2 * x)^2), 2), tolerance = 1e-8)
})
