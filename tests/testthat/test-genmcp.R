# n_X: mean squared column norm of the design (prior-weighted and centered by
# weighted column means for GLMs), the loss_scale of generalized MCP.
.genmcp_nx <- function(x, w = rep(1, nrow(x)), center = FALSE) {
  s2 <- colSums(w * x^2)
  if (center) s2 <- s2 - colSums(w * x)^2 / sum(w)
  sum(s2) / ncol(x)
}
mcp_analysis_value <- function(beta, D, lambda, gamma, loss_scale) {
  u <- abs(as.numeric(D %*% beta))
  knot <- gamma * lambda / loss_scale
  sum(ifelse(u <= knot,
             lambda * u - loss_scale * u^2 / (2 * gamma),
             gamma * lambda^2 / (2 * loss_scale)))
}

.genmcp_independent_graph <- function(beta,grad,D,xi,lambda,gamma,loss_scale,
                                      intercept_score=0) {
  u <- as.numeric(D%*%beta); tau <- min(1,gamma/(2*loss_scale))
  v <- u+tau*xi; knot <- gamma*lambda/loss_scale
  prox <- ifelse(abs(v)<=tau*lambda,0,
    ifelse(abs(v)<=knot,sign(v)*(abs(v)-tau*lambda)/(1-tau*loss_scale/gamma),v))
  station <- sqrt(sum((grad+as.numeric(crossprod(D,xi)))^2)+intercept_score^2)
  max(station,sqrt(sum(((u-prox)/tau)^2)))/(1+sqrt(sum(beta^2))+sqrt(sum(grad^2)))
}

test_that("analysis MCP certifies its proximal graph without a hard zero cutoff", {
  D <- .as_dgC_matrix(diag(3)); lambda <- 2; gamma <- 3; loss_scale <- 10
  xi <- c(1.2,2-10*.25/3,0); grad <- -xi
  for (epsilon in c(0,1e-14,1e-10,1e-8)) {
    beta <- c(epsilon,.25,1)
    expected <- .genmcp_independent_graph(beta,grad,D,xi,lambda,gamma,loss_scale)
    actual <- genmcp_certificate_cpp(beta,grad,D,xi,lambda,gamma,loss_scale)
    expect_lt(abs(actual-expected),1e-14)
    expect_lt(actual,1e-7)
  }
  # Exact coefficient stationarity alone cannot certify an incompatible dual.
  beta <- c(.1,.25,1); incompatible <- c(0,xi[2:3])
  expect_gt(genmcp_certificate_cpp(beta,-incompatible,D,incompatible,
                                  lambda,gamma,loss_scale),.01)
  expect_gt(genmcp_certificate_cpp(c(0,.25,1),c(-3,grad[2:3]),D,
                                  c(3,xi[2:3]),lambda,gamma,loss_scale),.1)
})

test_that("analysis MCP graph agrees with independent scalar objective minimization", {
  D <- .as_dgC_matrix(matrix(1,1,1)); lambda <- 2; gamma <- 3; scale <- 10
  tau <- gamma/(2*scale)
  for (v in c(-2,-.6,-.4,-.02,.02,.4,.6,2)) {
    objective <- function(u) mcp_analysis_value(u,D,lambda,gamma,scale)+
      (u-v)^2/(2*tau)
    beta <- optimize(objective,c(-4,4),tol=1e-12)$minimum
    # The scalar prox subproblem is strongly convex at this derived step.
    xi <- (v-beta)/tau
    expect_lt(genmcp_certificate_cpp(beta,-xi,D,xi,lambda,gamma,scale),1e-7)
  }
})

test_that("Gaussian generalized MCP descends and reports the original objective", {
  set.seed(901)
  n <- 70; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  truth <- c(0, 0, 1.5, 1.5, 1.5, -1, -1, 0.5, 0.5, 0)
  y <- drop(x %*% truth + rnorm(n, sd = 0.4))
  D <- fusion_matrix_1d(p)
  lambda <- c(80, 45, 25)

  fit <- suppressWarnings(sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 3,
    lambda = lambda, tol = 1e-6, control = list(max_lla = 30)
  ))

  expect_identical(fit$penalty, "genmcp")
  expect_equal(dim(fit$beta), c(p, length(lambda)))
  expect_true(all(is.finite(fit$objective)))
  expect_true(all(fit$lla_stages >= 1L))
  expect_true(all(fit$lla_rejected == 0L))
  expect_identical(fit$cold_restarts, integer(length(lambda)))
  expect_lt(max(fit$kkt), 5e-6)

  objective <- vapply(seq_along(lambda), function(j) {
    0.5 * sum((y - x %*% fit$beta[, j])^2) +
      mcp_analysis_value(fit$beta[, j], D, lambda[j], 3, .genmcp_nx(x))
  }, numeric(1))
  expect_equal(fit$objective, objective, tolerance = 1e-8)

  one <- suppressWarnings(sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 3,
    lambda = lambda[3], tol = 1e-6, control = list(max_lla = 1)
  ))
  # The warm start of a single-lambda fit is zero, so the cold attempt would
  # repeat the warm one exactly and is not run (since November 2026; before,
  # it ran and was reported here as 1).
  expect_identical(one$cold_restarts, 0L)
  many <- suppressWarnings(sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 3,
    lambda = lambda[3], tol = 1e-6, control = list(max_lla = 30)
  ))
  expect_lte(many$objective, one$objective + 1e-8)
})

test_that("generalized MCP approaches generalized lasso as gamma grows", {
  set.seed(902)
  n <- 45; p <- 7
  x <- matrix(rnorm(n * p), n, p)
  y <- rnorm(n)
  D <- fusion_matrix_1d(p)
  lambda <- 4

  gm <- suppressWarnings(sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 1e8,
    lambda = lambda, tol = 1e-7, control = list(max_lla = 5)
  ))
  gl <- sparsenal(
    x, y, penalty = "genlasso", D = D, gamma = 0,
    lambda = lambda, tol = 1e-8, control = list(sieve = FALSE)
  )
  expect_equal(gm$beta, gl$beta, tolerance = 2e-5)
})

test_that("binomial generalized MCP is finite and objective-certified", {
  set.seed(903)
  n <- 90; p <- 9
  x <- matrix(rnorm(n * p), n, p)
  truth <- c(0, 0, 0.7, 0.7, -0.5, -0.5, 0, 0.4, 0.4)
  y <- rbinom(n, 1, plogis(-0.2 + x %*% truth))
  D <- fusion_matrix_1d(p)
  lambda <- c(16, 11, 8)

  fit <- suppressWarnings(sparsenal(
    x, y, family = "binomial", penalty = "genmcp", D = D,
    gamma = 3, lambda = lambda, tol = 1e-6, control = list(max_lla = 30)
  ))
  expect_true(all(is.finite(fit$beta)))
  expect_true(all(is.finite(fit$a0)))
  expect_true(all(fit$lla_rejected == 0L))
  expect_lt(max(fit$kkt), 1e-5)
  expect_true(all(fit$certified))
  for (j in seq_along(lambda)) {
    mu <- plogis(fit$a0[j]+as.numeric(x%*%fit$beta[,j]))
    grad <- as.numeric(crossprod(x,mu-y))
    # The chain has full row rank, so this is an independent least-squares
    # reconstruction of a candidate analysis dual from the original score.
    xi <- as.numeric(qr.solve(t(as.matrix(D)),-grad))
    expected <- .genmcp_independent_graph(fit$beta[,j],grad,D,xi,lambda[j],3,.genmcp_nx(x,center=TRUE),
                                         sum(mu-y))
    expect_lt(expected,2e-6)
  }

  objective <- vapply(seq_along(lambda), function(j) {
    mu <- plogis(fit$a0[j] + x %*% fit$beta[, j])
    0.5 * sum(binomial()$dev.resids(y, mu, rep(1, n))) +
      mcp_analysis_value(fit$beta[, j], D, lambda[j], 3, .genmcp_nx(x, center = TRUE))
  }, numeric(1))
  expect_equal(fit$objective, objective, tolerance = 1e-7)
})

test_that("generalized MCP validates its defining inputs", {
  x <- matrix(rnorm(60), 20, 3)
  y <- rnorm(20)
  D <- fusion_matrix_1d(3)
  expect_error(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 1),
               "gamma > 1", fixed = TRUE)
  expect_error(sparsenal(x, y, penalty = "genmcp", gamma = 3),
               "requires a D matrix", fixed = TRUE)
  expect_error(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3,
                         control = list(max_lla = 0)),
               "max_lla must be a positive integer", fixed = TRUE)
})

test_that("generalized MCP threads through exact CV but rejects ALO", {
  set.seed(904)
  n <- 48; p <- 6
  x <- matrix(rnorm(n * p), n, p)
  y <- drop(x %*% c(1, 1, 0, -1, -1, 0) + rnorm(n))
  D <- fusion_matrix_1d(p)
  foldid <- rep(1:3, length.out = n)

  cvfit <- suppressWarnings(cv.sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 3,
    lambda = c(30, 12, 5), foldid = foldid, parallel = FALSE, control = list(max_lla = 8)
  ))
  expect_length(cvfit$lambda, 3)
  expect_true(any(cvfit$eligible))
  expect_true(all(is.finite(cvfit$cvm[cvfit$eligible])))
  expect_true(all(is.na(cvfit$cvm[!cvfit$eligible])))
  expect_true(all(cvfit$eligible[cvfit$index]))
  expect_equal(cvfit$eligible,
               cvfit$sparsenal.fit$certified &
                 apply(cvfit$fold_diagnostics$certified, 1, all))
  expect_identical(cvfit$method, "exact")
  expect_error(cv.sparsenal(
    x, y, penalty = "genmcp", D = D, gamma = 3, method = "alo"
  ), "ALO is not available", fixed = TRUE)
})

test_that("committed generalized-MCP benchmark summaries are complete and certified", {
  paired_path <- system.file(
    "extdata", "genmcp-genlasso-paired-summary.csv", package = "sparsenal")
  solver_path <- system.file(
    "extdata", "genmcp-genlasso-solver-summary.csv", package = "sparsenal")
  if (!nzchar(paired_path))
    paired_path <- test_path("..", "..", "inst", "extdata",
                             "genmcp-genlasso-paired-summary.csv")
  if (!nzchar(solver_path))
    solver_path <- test_path("..", "..", "inst", "extdata",
                             "genmcp-genlasso-solver-summary.csv")

  paired <- read.csv(paired_path, stringsAsFactors = FALSE)
  solver <- read.csv(solver_path, stringsAsFactors = FALSE)
  expect_equal(nrow(paired), 6L)
  expect_equal(nrow(solver), 12L)
  expect_setequal(unique(solver$penalty), c("genlasso", "genmcp"))
  expect_true(all(paired$repetitions == 10L))
  expect_true(all(paired$gamma == 3))
  expect_true(all(paired$all_selected_converged))
  expect_lte(max(paired$max_selected_genmcp_kkt), 1e-6)
  expect_true(all(is.finite(paired$genlasso_prediction_mse)))
  expect_true(all(is.finite(paired$genmcp_prediction_mse)))
  expect_true(all(paired$genlasso_prediction_mse >= 0))
  expect_true(all(paired$genmcp_prediction_mse >= 0))
  expect_true(any(paired$prediction_improvement_pct > 50))
  expect_true(all(paired$time_ratio > 1))
})

test_that("convex LLA start is optional and finds a lower-objective stationary point", {
  skip_on_cran()
  # Wide fused design (B02 case n = 100, p = 160, repetition 6). From the
  # path warm start, LLA stops at a higher-objective stationary point over
  # much of the path; LLA from the generalized-lasso solution does not.
  set.seed(20261013L + 2000L + 6L)
  n <- 100L; p <- 160L
  b0 <- rep(c(0, 1.6, -1.2, 2.0, 0.4), each = 32L)
  R <- chol(.5^abs(outer(1:p, 1:p, `-`)))
  x <- matrix(rnorm(n * p), n, p) %*% R
  # The study drew validation and test designs here; keep the stream aligned.
  invisible(rnorm(300L * p)); invisible(rnorm(500L * p))
  y <- drop(x %*% b0) + rnorm(n, sd = 1.5)
  D <- fusion_matrix_1d(p)
  lambda <- suppressWarnings(sparsenal(x, y, penalty = "genlasso", D = D, gamma = 0,
    nlambda = 30, lambda.min.ratio = 1e-3, control = list(sieve = FALSE)))$lambda
  path <- suppressWarnings(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3,
                                     lambda = lambda, tol = 1e-6))
  expect_null(path$convex_selected)
  expect_identical(path$fit_spec$lla_start, "path")
  explicit <- suppressWarnings(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3,
                                         lambda = lambda, tol = 1e-6, control = list(lla_start = "path")))
  expect_identical(explicit$beta, path$beta)

  convex <- suppressWarnings(sparsenal(x, y, penalty = "genmcp", D = D, gamma = 3,
                                       lambda = lambda, tol = 1e-6, control = list(lla_start = "convex")))
  expect_type(convex$convex_selected, "logical")
  expect_length(convex$convex_selected, length(lambda))
  expect_true(any(convex$convex_selected))
  expect_identical(convex$fit_spec$lla_start, "convex")
  both <- path$converged & convex$converged
  expect_gt(sum(both), 20)
  rel <- (convex$objective - path$objective) / (1 + abs(path$objective))
  expect_lt(max(rel[both]), 1e-7)
  expect_lt(min(rel[both]), -0.05)
  expect_true(all(convex$kkt[convex$converged] <= 1e-6))
  for (j in which(convex$convex_selected)) {
    b <- convex$beta[, j]
    f <- 0.5 * sum((y - x %*% b)^2) + mcp_analysis_value(b, D, lambda[j], 3, .genmcp_nx(x))
    expect_lt(abs(f - convex$objective[j]) / (1 + abs(f)), 1e-10)
  }
  expect_error(sparsenal(x, y, penalty = "genmcp", D = D, control = list(lla_start = "zero")),
               "should be one of")
})

test_that("convex LLA start runs for GLMs and reaches cross-validation folds", {
  skip_on_cran()
  set.seed(905)
  n <- 80; p <- 12
  x <- matrix(rnorm(n * p), n, p)
  yb <- rbinom(n, 1, plogis(drop(x %*% rep(c(0, 1, -1), each = 4))))
  D <- fusion_matrix_1d(p)
  fit <- suppressWarnings(sparsenal(x, yb, family = "binomial", penalty = "genmcp",
    D = D, gamma = 3, lambda = c(8, 4, 2), control = list(lla_start = "convex")))
  expect_type(fit$convex_selected, "logical")
  expect_length(fit$convex_selected, 3)
  expect_true(all(is.finite(fit$objective)))
  expect_true(all(fit$kkt[fit$converged] <= 1e-6))
  cvfit <- suppressWarnings(cv.sparsenal(x, yb, family = "binomial", penalty = "genmcp",
    D = D, gamma = 3, lambda = c(8, 4, 2), foldid = rep(1:3, length.out = n),
    control = list(lla_start = "convex")))
  expect_identical(cvfit$sparsenal.fit$fit_spec$lla_start, "convex")
  expect_identical(.fit_spec_selection_args(cvfit$sparsenal.fit)$lla_start, "convex")
})

test_that("the generalized MCP path is not cut short by the default fdev rule", {
  # Near the head consecutive lambdas give the same fused fit; the default
  # fractional-deviance stop used to end a 100-lambda path after 5 values.
  set.seed(31); p <- 200
  D <- fusion_matrix_1d(p); y <- rep(c(0, 1.5, -1, 2), each = p / 4) + rnorm(p, sd = 0.5)
  f <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 50)
  expect_gt(length(f$lambda), 25)
  f5 <- sparsenal(NULL, y, penalty = "genmcp", D = D, nlambda = 50, control = list(fdev = 1e-5))
  expect_lte(length(f5$lambda), length(f$lambda))
})
