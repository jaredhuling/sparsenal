# Generalized lasso with a small lasso weight: fused lasso plus
# lasso, either through gamma or through a D that stacks a small multiple of
# the identity under first differences. lambda_max grows like 1/gamma.
# Seed: 1811, the task number (18) followed by the position of its letter (k = 11).

# Exact head gauge min ||u||_inf subject to D'u = g by a linear program
# (CVXR with ECOS, on g scaled to unit maximum); NULL without them.
head_lp <- function(g, D) {
  if (!requireNamespace("CVXR", quietly = TRUE) || !requireNamespace("ECOSolveR", quietly = TRUE)) return(NULL)
  s <- max(abs(g)); u <- CVXR::Variable(nrow(D))
  pr <- CVXR::Problem(CVXR::Minimize(CVXR::norm_inf(u)), list(t(as.matrix(D)) %*% u == g / s))
  r <- suppressWarnings(suppressMessages(CVXR::psolve(pr, solver = "ECOS", abstol = 1e-12,
                                                      reltol = 1e-12, feastol = 1e-12)))
  r * s
}

small_gamma_design <- function(n = 40, p = 12) {
  set.seed(1811)
  z <- t(apply(matrix(rnorm(n * p), n, p), 1, cumsum))   # correlated neighbors
  y <- drop(z %*% rep(c(0, 1, 0), each = p / 3)) + rnorm(n)
  list(z = z, y = y, p = p, D1 = as.matrix(fusion_matrix_1d(p)))
}

test_that("stacked fused-plus-small-identity D gets a certified path head", {
  skip_on_cran()
  d <- small_gamma_design()
  x <- cbind(1, d$z)
  for (kappa in c(1e-6, 1e-4)) {
    D <- rbind(cbind(0, d$D1), cbind(0, kappa * diag(d$p)))
    fit <- sparsenal(x, d$y, penalty = "genlasso", D = D, nlambda = 5)
    # The head is the intercept-only fit, optimal and certified.
    b1 <- as.numeric(as.matrix(fit$beta)[, 1])
    expect_lt(max(abs(b1[-1])), 1e-8 * (1 + abs(b1[1])))
    expect_lte(fit$kkt[1], 1e-6)
    # lambda_max is at least the bound from the constant slope direction v,
    # |g'v| / ||D v||_1 (a lower bound for any v).
    g <- drop(crossprod(x, mean(d$y) - d$y))
    v <- c(0, rep(1, d$p))
    lb <- abs(sum(g * v)) / sum(abs(D %*% v))
    expect_gte(fit$lambda[1] / 1.005, lb * (1 - 1e-8))
    # Against the exact value, the linear program min ||u||_inf, D'u = g.
    exact <- head_lp(g, D)
    if (!is.null(exact)) {
      expect_gte(fit$lambda[1] / 1.005, exact * (1 - 1e-6))
      expect_lt(fit$lambda[1] / 1.005, exact * (1 + 2e-4))
    }
  }
})

test_that("rank-deficient head bound is certified by an exact dual", {
  skip_on_cran()
  d <- small_gamma_design()
  x <- cbind(1, d$z)
  D <- Matrix::Matrix(rbind(cbind(0, d$D1), cbind(0, 1e-6 * diag(d$p))), sparse = TRUE)
  g <- drop(crossprod(x, mean(d$y) - d$y))
  got <- sparsenal:::.genlasso_rankdef_lambda_max(g, D)
  v <- c(0, rep(1, d$p))
  lb <- abs(sum(g * v)) / sum(abs(D %*% v))
  expect_gte(got, lb * (1 - 1e-8))
  exact <- head_lp(g, D)
  if (!is.null(exact)) {
    expect_gte(got, exact * (1 - 1e-6))
    expect_lt(got / exact, 1 + 2e-4)
  }
  # The returned dual certifies the value: z1 + D'z2 = g, ||z2||_inf <= value.
  u <- attr(got, "head_dual")
  expect_false(is.null(u))
  z2 <- u[-seq_len(ncol(D))]
  expect_lte(max(abs(z2)), as.numeric(got))
  expect_lt(max(abs(as.numeric(Matrix::crossprod(D, z2)) - g)), 1e-9 * max(abs(g)))
})

test_that("rank-deficient head search matches the closed form on a third-order trend D", {
  # D has full row rank, so lambda_max = ||(DD')^{-1} D g||_inf exactly; the
  # old solver test accepted lambdas below it (0.07 percent low here).
  set.seed(1811)
  p <- 200
  D <- Matrix::Matrix(trendfilter_matrix(p, k = 3), sparse = TRUE)
  g <- as.numeric(Matrix::crossprod(D, rnorm(nrow(D))))
  exact <- max(abs(as.numeric(Matrix::solve(D %*% Matrix::t(D), D %*% g))))
  got <- sparsenal:::.genlasso_rankdef_lambda_max(g, D)
  # cond(DD') is about p^6 here, so the closed form itself carries an error
  # near 1e-8 relative; 1e-6 still separates the old 6.5e-4 shortfall.
  expect_gte(as.numeric(got), exact * (1 - 1e-6))
  expect_lt(as.numeric(got) / exact, 1 + 2e-4)
})

test_that("small gamma path reaches the lambdas where the fused structure forms", {
  d <- small_gamma_design()
  fit <- sparsenal(d$z, d$y, penalty = "genlasso", D = d$D1, gamma = 1e-4,
                   nlambda = 60, lambda.min.ratio = 1e-8)
  B <- as.matrix(fit$beta)
  # Number of distinct fused groups of D beta at each lambda.
  groups <- apply(B, 2, function(b) 1 + sum(abs(diff(b)) > 1e-8 * (1 + max(abs(b)))))
  # Over the head stretch the fit is one constant group; the path must go on
  # until the groups split.
  expect_gt(max(groups), 1)
  # The same holds for the stacked form, which has gamma = 0.
  D <- rbind(cbind(0, d$D1), cbind(0, 1e-4 * diag(d$p)))
  fs <- sparsenal(cbind(1, d$z), d$y, penalty = "genlasso", D = D,
                  nlambda = 60, lambda.min.ratio = 1e-8)
  Bs <- as.matrix(fs$beta)[-1, , drop = FALSE]
  groups_s <- apply(Bs, 2, function(b) 1 + sum(abs(diff(b)) > 1e-8 * (1 + max(abs(b)))))
  expect_gt(max(groups_s), 1)
})

test_that("small gamma path head points are certified", {
  # The fit at the head is fused into one group at lambda near 1e10; the
  # engine's residual differences, times lambda, exceed tol in the
  # complementarity term, and the polish settles them.
  d <- small_gamma_design(60, 30)
  for (gamma in c(1e-6, 1e-4)) {
    fit <- sparsenal(d$z, d$y, penalty = "genlasso", D = d$D1, gamma = gamma,
                     nlambda = 30, lambda.min.ratio = 1e-8)
    expect_true(all(fit$kkt <= 1e-6))
  }
})

test_that("small gamma on a graph D: head points are certified", {
  # Grid graph (incidence rows, not a chain): with gamma > 0 the polish must
  # take the general branch, the graph branch assumes gamma = 0.
  set.seed(1811)
  k <- 8; p <- k * k
  idx <- matrix(seq_len(p), k, k)
  E <- rbind(cbind(as.vector(idx[-k, ]), as.vector(idx[-1, ])),
             cbind(as.vector(idx[, -k]), as.vector(idx[, -1])))
  D <- graph_diff_matrix(E, p)
  n <- 120
  z <- t(apply(matrix(rnorm(n * p), n, p), 1, cumsum)) / 4
  y <- drop(z %*% rep(c(0, 2), each = p / 2)) + rnorm(n)
  fit <- sparsenal(z, y, penalty = "genlasso", D = D, gamma = 1e-6,
                   nlambda = 50, lambda.min.ratio = 1e-8)
  expect_true(all(fit$kkt <= 1e-6))
})

test_that("stacked-form head point is certified (binomial)", {
  set.seed(1811)
  n <- 150; p <- 20
  x <- matrix(rnorm(n * p), n, p)
  y <- rbinom(n, 1, plogis(drop(x %*% rep(c(0, 0.5, 0), c(4, 12, 4)))))
  D <- rbind(as.matrix(fusion_matrix_1d(p)), 1e-4 * diag(p))
  fit <- suppressWarnings(sparsenal(x, y, family = "binomial", penalty = "genlasso", D = D,
                                    nlambda = 5, lambda.min.ratio = 1e-8))
  expect_lte(fit$kkt[1], 1e-6)
  expect_lt(max(abs(as.matrix(fit$beta)[, 1])), 1e-8)
})

test_that("an ordinary path stopped by fdev stops where the rule says", {
  # The first-face hold must not move an fdev stop on an ordinary path: fit
  # the whole grid with the rules off, apply the rule without the hold, and
  # compare with the default fit.
  set.seed(1811)
  n <- 100; p <- 40
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% rep(c(0, 1, -1, 0), each = 10)) + rnorm(n, sd = 3)
  D <- trendfilter_matrix(p, k = 1)
  fit <- sparsenal(x, y, penalty = "genlasso", D = D, nlambda = 100)
  full <- sparsenal(x, y, penalty = "genlasso", D = D, lambda = fit$lambda[1] *
                      exp(seq(0, log(1e-4), length.out = 100)))
  B <- as.matrix(full$beta); dev <- colSums((y - x %*% B)^2)
  nulldev <- sum((y - mean(y))^2)
  stop_fdev <- sparsenal:::.path_stop_nfit(B, dev, -1, -1, 1e-5, 2, nulldev,
                                           trusted = full$kkt <= 1e-6)
  stop_all <- sparsenal:::.path_stop_nfit(B, dev, -1, -1, 1e-5, 0.999, nulldev,
                                          trusted = full$kkt <= 1e-6)
  expect_false(is.null(stop_fdev))          # fdev does fire on this path
  expect_identical(length(fit$lambda), stop_all)
})

test_that("first-face hold: R replica and C++ engine agree", {
  skip_on_cran()
  # Sequence semantics: hold while in the head face or the next one; a third
  # face ends it for good; uncertified points do not move the state.
  ff <- sparsenal:::.genlasso_first_face
  expect_identical(ff(c("a", "a", "b", "b", "a", "c", "b", "a")),
                   c(TRUE, TRUE, TRUE, TRUE, TRUE, FALSE, FALSE, FALSE))
  expect_identical(ff(c("a", "x", "b", "c"), trusted = c(TRUE, FALSE, TRUE, TRUE)),
                   c(TRUE, TRUE, TRUE, FALSE))
  # A path on which the hold matters at both ends: without it fdev fires
  # inside the first face (point 14 here); a third face ends the hold (point
  # 18) and fdev then stops the path (point 34 of 40). The R reference engine
  # and the C++ engine must stop at the same point.
  d <- small_gamma_design()
  args <- list(d$z, d$y, penalty = "genlasso", D = d$D1, gamma = 1e-3, nlambda = 40,
               lambda.min.ratio = 1e-8)
  fc <- do.call(sparsenal, exported_args(args))
  fr <- do.call(sparsenal, exported_args(c(args, engine = "r")))
  expect_lt(length(fc$lambda), 40)
  expect_identical(length(fr$lambda), length(fc$lambda))
  # The same grid with the rules off: the rule without the hold stops
  # earlier, so the hold delayed the stop and the stop still fired after it.
  full <- sparsenal(d$z, d$y, penalty = "genlasso", D = d$D1, gamma = 1e-3,
                    lambda = fc$lambda[1] * exp(seq(0, log(1e-8), length.out = 40)))
  B <- as.matrix(full$beta); dev <- colSums((d$y - d$z %*% B)^2)
  early <- sparsenal:::.path_stop_nfit(B, dev, -1, -1, 1e-5, 0.999, sum((d$y - mean(d$y))^2),
                                       trusted = full$kkt <= 1e-6)
  expect_lt(early, length(fc$lambda))
})

test_that("structured TWIN with a design matrix stops at the capability check", {
  set.seed(1811)
  x <- matrix(rnorm(50 * 10), 50, 10); y <- rnorm(50)
  for (D in list(fusion_matrix_1d(10), cbind(0, as.matrix(fusion_matrix_1d(10))))) {
    xx <- if (ncol(D) == 10) x else cbind(1, x)
    expect_error(sparsenal(xx, y, penalty = "gentwin.b", D = D),
                 "gentwin currently requires Gaussian identity, x = NULL")
  }
})
