# Group fused MCP for the Gaussian model by Newton steps on the objective.

.grid_problem <- function(seed, k = 6, reps = 6, K = 2) {
  set.seed(seed)
  m <- k^2
  id <- matrix(seq_len(m), k)
  E <- rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
  effect <- matrix(ifelse(rep(seq_len(k), k) > k / 2, 1, 0), m, K) %*% diag(c(1, -0.8)[seq_len(K)], K)
  at <- rep(seq_len(m), each = reps)
  Z <- matrix(rnorm(m * reps * K), ncol = K)
  X <- do.call(cbind, lapply(seq_len(K), function(q) diag(m)[at, ] * Z[, q]))
  D <- kronecker(diag(K), as.matrix(graph_diff_matrix(E, m)))
  list(x = X, y = rowSums(Z * effect[at, ]) + rnorm(m * reps), D = D, id = rep(seq_len(nrow(E)), K))
}

.objective <- function(z, beta, lambda, gamma = 3) {
  c0 <- sum(z$x^2) / ncol(z$x)
  u <- sqrt(rowsum(as.numeric(z$D %*% beta)^2, z$id)[, 1])
  mu <- lambda * sqrt(tabulate(z$id))
  sum((z$y - z$x %*% beta)^2) / 2 +
    sum(ifelse(u <= gamma * mu / c0, mu * u - c0 * u^2 / (2 * gamma), gamma * mu^2 / (2 * c0)))
}

test_that("the Newton route gives stationary points with the reported objective", {
  for (seed in c(81201, 81202)) {
    z <- .grid_problem(seed)
    fit <- sparsenal(z$x, z$y, penalty = "groupfusedmcp", D = z$D, d.groups = z$id, nlambda = 30, lambda.min.ratio = 0.01)
    expect_identical(fit$solver_route[1], "structured-newton")
    expect_true(all(fit$certified))
    obj <- vapply(seq_along(fit$lambda), function(l) .objective(z, fit$beta[, l], fit$lambda[l]), 0)
    # no nearby point is better
    for (l in c(5, 12, 20)) for (h in c(1e-3, 1e-2)) for (r in 1:5)
      expect_gt(.objective(z, fit$beta[, l] + h * rnorm(ncol(z$x)), fit$lambda[l]), obj[l])
    old <- withr::with_envvar(c(SSNAL_GFMCP_NEWTON = "0"),
      sparsenal(z$x, z$y, penalty = "groupfusedmcp", D = z$D, d.groups = z$id, lambda = fit$lambda))
    was <- vapply(seq_along(old$lambda), function(l) .objective(z, old$beta[, l], old$lambda[l]), 0)
    expect_lt(mean(obj / was) - 1, 0.01)
  }
})

test_that("groups without a penalty and wide designs are solved", {
  z <- .grid_problem(81203, reps = 1)
  fit <- sparsenal(z$x, z$y, penalty = "groupfusedmcp", D = z$D, d.groups = z$id, nlambda = 15, lambda.min.ratio = 0.1)
  expect_true(all(fit$certified))
  w <- rep(sqrt(2), max(z$id)); w[1:3] <- 0
  z <- .grid_problem(81204)
  fit <- sparsenal(z$x, z$y, penalty = "groupfusedmcp", D = z$D, d.groups = z$id, group.weights = w, nlambda = 15,
                   lambda.min.ratio = 0.05)
  expect_true(all(fit$certified))
})

test_that("fits without the overlap solver use the general one", {
  withr::local_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"))
  set.seed(81205)
  n <- 60; p <- 12
  x <- matrix(rnorm(n * p), n)
  og <- overlap_group_matrix(list(1:4, 3:7, 6:10, 9:12), p)
  y <- cbind(time = rexp(n, exp(x[, 1] / 2)), status = 1)
  fit <- sparsenal(x, y, family = "cox", ties = "breslow", penalty = "groupfusedmcp", D = og$D, d.groups = og$d.groups, nlambda = 10,
                   lambda.min.ratio = 0.1)
  expect_true(all(fit$kkt <= 1e-6))
})

test_that("a set of locations that is close to splitting does not stall the path", {
  skip_on_cran()
  # At the last of these values the dual vector takes about 6,000 iterations.
  k <- 16; m <- k * k
  grid <- expand.grid(r = 1:k, c = 1:k)
  disc <- (grid$r - 8.5)^2 + (grid$c - 8.5)^2 <= 25
  slopes <- rbind(c(0, 0.5, -0.5), c(1, -0.5, 0.3), c(-0.8, 0.8, 0.8))[1 + disc + 2 * (grid$c > 11 & grid$r > 11 & !disc), ]
  id <- matrix(seq_len(m), k)
  pairs <- rbind(cbind(c(id[-k, ]), c(id[-1, ])), cbind(c(id[, -k]), c(id[, -1])))
  set.seed(1515087090)
  place <- rep(seq_len(m), each = 6)
  z <- matrix(rnorm(length(place) * 3), ncol = 3)
  y <- rowSums(z * slopes[place, ]) + rnorm(length(place))
  keep <- unlist(lapply(seq_len(m), function(i) sample(6))) != 3
  x <- do.call(cbind, lapply(1:3, function(j) outer(place, seq_len(m), `==`) * z[, j]))
  terms <- fuse(lapply(seq_len(m), function(i) i + m * 0:2), neighbors = pairs, joint = TRUE)
  setTimeLimit(elapsed = 60, transient = TRUE)
  on.exit(setTimeLimit())
  fit <- sparsenal(x[keep, ], y[keep], terms = terms, penalty = "mcp", lambda = 0.2088370385 * 0.9111627561^(0:10))
  expect_length(fit$lambda, 11)
  expect_true(all(fit$certified))
})
