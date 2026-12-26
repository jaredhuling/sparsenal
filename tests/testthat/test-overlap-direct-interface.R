# overlap = "direct": the group penalties on a list of groups whose norms are
# penalized directly (R/overlap-direct-fit.R).

set.seed(20261223)
n <- 120; p <- 15
x <- sweep(matrix(rnorm(n * p), n, p) %*% diag(seq(0.4, 3, length.out = p)), 2, seq(-2, 2, length.out = p), "+")
colnames(x) <- paste0("v", seq_len(p))
eta <- drop(scale(x)[, 1:3] %*% c(1, -1, 0.5))
w <- runif(n, 0.3, 3); o <- rnorm(n, 0, 0.3)
ys <- list(gaussian = 5 + eta + rnorm(n), binomial = rbinom(n, 1, plogis(eta)), poisson = rpois(n, exp(0.4 * eta)))
disjoint <- split(seq_len(p), rep(1:5, each = 3)); id <- rep(1:5, each = 3)
over <- lapply(seq(1, 10, by = 3), function(j) j:(j + 5))
fold <- rep(1:5, length.out = n)

test_that("direct and latent penalties coincide for groups without overlap", {
  for (f in names(ys)) for (std in c(TRUE, FALSE)) for (obs in list(NULL, list(weights = w, offset = o))) {
    args <- c(list(x = x, y = ys[[f]], family = f, penalty = "sgl", alpha = 0.3, standardize = std, tol = 1e-9), obs)
    a <- do.call(sparsenal, exported_args(c(args, list(groups = id, nlambda = 8))))
    b <- do.call(sparsenal, exported_args(c(args, list(groups = disjoint, overlap = "direct", lambda = a$lambda))))
    expect_true(all(b$certified))
    expect_equal(b$beta, a$beta, tolerance = 1e-6, ignore_attr = TRUE)
    expect_equal(b$a0, a$a0, tolerance = 1e-6)
    expect_equal(b$objective, a$objective, tolerance = 1e-9)
    expect_equal(b$deviance, a$deviance, tolerance = 1e-6)
    expect_equal(predict(b, x), predict(a, x), tolerance = 1e-6, ignore_attr = TRUE)
  }
  a <- sparsenal(x, ys$gaussian, penalty = "groupmcp", groups = id, nlambda = 10)
  b <- sparsenal(x, ys$gaussian, penalty = "groupmcp", groups = disjoint, overlap = "direct", lambda = a$lambda)
  expect_true(all(b$certified))
  expect_equal(b$objective, a$objective, tolerance = 1e-8)
  for (f in c("binomial", "poisson")) for (s in c("curvature", "none")) {
    a <- sparsenal(x, ys[[f]], family = f, penalty = "groupmcp", groups = id, nlambda = 8, weights = w, gamma_scale = s,
                   gamma = if (s == "none") 15 else 3)
    b <- sparsenal(x, ys[[f]], family = f, penalty = "groupmcp", groups = disjoint, overlap = "direct", lambda = a$lambda,
                   weights = w, gamma_scale = s, gamma = if (s == "none") 15 else 3)
    expect_true(all(b$certified))
    expect_equal(b$gamma_effective, a$gamma_effective, tolerance = 1e-8)
    expect_equal(b$objective, a$objective, tolerance = 1e-7)
    expect_equal(b$a0, a$a0, tolerance = 1e-4)
  }
})

test_that("the overlapping penalty is the one stated", {
  s <- sqrt(colMeans(scale(x, scale = FALSE)^2)); z <- scale(x, scale = s)
  og <- overlap_group_matrix(over, p)
  a <- sparsenal(x, ys$gaussian, penalty = "group", groups = over, overlap = "direct", nlambda = 10, tol = 1e-9)
  b <- sparsenal(z, ys$gaussian - mean(ys$gaussian), penalty = "groupfused", D = og$D, d.groups = og$d.groups,
                 lambda = n * a$lambda, tol = 1e-9)
  expect_equal(a$beta * s, b$beta, tolerance = 1e-7, ignore_attr = TRUE)
  k <- 5; r <- ys$gaussian - a$a0[k] - drop(x %*% a$beta[, k])
  by_hand <- sum(r^2) / (2 * n) + a$lambda[k] * sum(vapply(over, function(g) sqrt(6) * sqrt(sum((s * a$beta[, k])[g]^2)), 0))
  expect_equal(a$objective[k], by_hand, tolerance = 1e-10)
  expect_identical(a$penalty, "sgl"); expect_identical(a$overlap, "direct")
  expect_output(print(a), "overlap = direct"); expect_output(summary(a), "overlap = direct")
  expect_equal(sparsenal_diagnostics(a)$lambda, a$lambda)
})

test_that("arguments are matched by their full names", {
  y <- ys$gaussian
  fit <- function(...) do.call(sparsenal, exported_args(list(x, y, groups = over, overlap = "direct", nlambda = 5, ...)))
  for (a in list(list(lambda_min_ratio = 0.1), list(lambda.min.ratio = 0.1))) {
    l <- do.call(fit, c(list(penalty = "group"), a))$lambda
    expect_length(l, 5); expect_equal(l[5] / l[1], 0.1, tolerance = 1e-8)
  }
  expect_equal(fit(penalty = "groupmcp", gamma_scale = "none")$gamma, 3)
  wrapped <- function(g) sparsenal(x, y, penalty = "group", groups = g, overlap = "direct", nlambda = 5)
  expect_equal(wrapped(over)$beta, fit(penalty = "group")$beta)
})

test_that("cross-validation refits the direct penalty in each fold", {
  y <- ys$gaussian
  cv <- cv.sparsenal(x, y, penalty = "group", groups = over, overlap = "direct", foldid = fold, nlambda = 10)
  loss <- sapply(1:5, function(k) {
    tr <- fold != k
    f <- sparsenal(x[tr, ], y[tr], penalty = "group", groups = over, overlap = "direct", lambda = cv$lambda)
    colMeans((y[!tr] - predict(f, x[!tr, ]))^2)
  })
  expect_equal(cv$cvm, rowMeans(loss), tolerance = 1e-8)
  expect_identical(cv$fit$overlap %||% cv$sparsenal.fit$overlap, "direct")
})

test_that("Cox models accept the direct penalty", {
  skip_if_not_installed("survival")
  y <- survival::Surv(rexp(n, exp(eta)), rbinom(n, 1, 0.7))
  a <- sparsenal(x, y, family = "cox", ties = "breslow", penalty = "group", groups = id, nlambda = 8, tol = 1e-8, weights = w)
  b <- sparsenal(x, y, family = "cox", ties = "breslow", penalty = "group", groups = disjoint, overlap = "direct", lambda = a$lambda,
                 tol = 1e-8, weights = w)
  expect_equal(b$beta, a$beta, tolerance = 1e-6, ignore_attr = TRUE)
  expect_equal(b$objective, a$objective, tolerance = 1e-9)
  cv <- cv.sparsenal(x, y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = over, overlap = "direct", foldid = fold, nlambda = 6)
  expect_output(print(cv), "direct overlapping group MCP")
})

test_that("unsupported direct fits stop with a message", {
  y <- ys$gaussian
  expect_error(sparsenal(x, exp(y), family = Gamma("log"), penalty = "groupmcp", groups = over, overlap = "direct"), "available for")
  expect_error(sparsenal(x, y, overlap = "direct"), "requires overlapping `groups`", fixed = TRUE)
  expect_error(sparsenal(Matrix::Matrix(x, sparse = TRUE), y, penalty = "group", groups = over, overlap = "direct"), "dense x")
  expect_error(cv.sparsenal(x, y, penalty = "group", groups = over, overlap = "direct", method = "alo"), "not available")
  expect_error(sparsenal(x, y, penalty = "group", groups = over, overlap = "direct", group.weights = 1:2), "number of groups")
  expect_error(sparsenal(x, cbind(y, y), family = "mgaussian", penalty = "group", groups = over, overlap = "direct"), "available for")
  # a vector of labels has no overlap, so both choices are the ordinary group lasso
  expect_equal(sparsenal(x, y, penalty = "group", groups = id, overlap = "direct", nlambda = 5)$beta,
               sparsenal(x, y, penalty = "group", groups = id, nlambda = 5)$beta)
})
