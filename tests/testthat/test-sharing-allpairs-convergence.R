# All-pairs fusion with a sparse design: the free-set Newton steps of the
# sparse-design z-form must use a consistent free set. Before November 2026
# this design left lambda point 22 at a relative KKT residual of 3e-2 after the
# 200 iteration ALM limit, with an objective 6e-4 above the CLARABEL optimum.

allpairs_fixture <- function() {
  # Seed 20261101 + 7919 * 5: the fifth seed of the search that found the case.
  set.seed(20261101 + 7919 * 5)
  G <- 24; q <- 6
  ng <- pmax(3, pmin(80, round(exp(rnorm(G, log(15), 1)))))
  lv <- sprintf("g%02d", seq_len(G))
  site <- rep(lv, ng); n <- length(site)
  X <- matrix(rnorm(n * q), n, q); colnames(X) <- paste0("x", seq_len(q))
  cl <- sample(1:3, G, replace = TRUE)
  centers <- matrix(rnorm(3 * q), 3, q)
  slope <- centers[cl, , drop = FALSE] + matrix(rnorm(G * q, sd = 0.05), G, q)
  X <- 0.6 * matrix(rnorm(n), n, q) + 0.8 * X
  # A binary predictor that is constant within some groups (rank-deficient blocks).
  pr <- runif(G, -0.2, 1.2)
  X[, q] <- as.numeric(runif(n) < pmin(1, pmax(0, pr[match(site, lv)])))
  gi <- match(site, lv)
  y <- 15 + rowSums(X * slope[gi, , drop = FALSE]) + 5 * rnorm(G)[gi] +
    2 * rnorm(n) * exp(rnorm(n, sd = 0.5))
  list(d = data.frame(site = site, y = y, X), lv = lv, preds = colnames(X), X = X, y = y, gi = gi)
}

testthat::test_that("all-pairs sharing paths with a sparse design certify every point", {
  testthat::skip_on_cran()
  P <- allpairs_fixture()
  edges <- t(utils::combn(P$lv, 2))
  model <- sharing_model("y", P$preds, "site", mode = "adaptive", edges = edges, sparsity = 0,
                         population_levels = P$lv, standardize = FALSE)
  grid <- 10^seq(-0.5, -8.5, length.out = 41) * stats::var(P$y)
  # The default solver, then the free-set steps of the engine it falls back to.
  default <- fit_sharing(model, P$d, lambda = grid)
  testthat::expect_true(all(default$fit$certified))
  testthat::skip_if_not_installed("withr")
  fit <- withr::with_envvar(c(SSNAL_NO_GAUSSIAN_FACE = "1"), fit_sharing(model, P$d, lambda = grid))
  testthat::expect_equal(default$fit$objective, fit$fit$objective, tolerance = 1e-8)
  testthat::expect_true(all(fit$fit$certified))
  testthat::expect_true(all(fit$fit$kkt <= 1e-8))
  d <- sparsenal_diagnostics(fit$fit)
  testthat::expect_true(all(grepl("sparse-z", d$solver_route)))
  testthat::expect_lt(max(d$ssnal_outer), 200)
  testthat::skip_if_not_installed("CVXR")
  # Objective at the formerly failing point against an interior-point reference.
  G <- length(P$lv); q <- length(P$preds); k1 <- q + 1; n <- nrow(P$d); j <- 22
  Xf <- matrix(0, n, G * k1)
  for (i in seq_len(n)) Xf[i, (P$gi[i] - 1) * k1 + seq_len(k1)] <- c(1, P$X[i, ])
  e1 <- match(edges[, 1], P$lv); e2 <- match(edges[, 2], P$lv)
  Dm <- matrix(0, nrow(edges) * q, G * k1); r <- 0
  for (e in seq_len(nrow(edges))) for (k in seq_len(q)) {
    r <- r + 1; Dm[r, (e1[e] - 1) * k1 + 1 + k] <- 1; Dm[r, (e2[e] - 1) * k1 + 1 + k] <- -1
  }
  bv <- CVXR::Variable(G * k1)
  problem <- CVXR::Problem(CVXR::Minimize(CVXR::sum_squares(P$y - Xf %*% bv) / (2 * n) +
    fit$lambda[j] * CVXR::p_norm(Dm %*% bv, 1)))
  oracle <- CVXR::psolve(problem, solver = "CLARABEL", tol_gap_abs = 1e-12,
                         tol_gap_rel = 1e-12, tol_feas = 1e-12)
  testthat::expect_lt(abs(fit$fit$objective[j] - oracle) / abs(oracle), 1e-8)
})

# A deterministic all-pairs design (no random numbers): 16 populations, every
# fourth with 3 rows for 7 columns per population. Before November 2026 one
# point of this path ran the augmented Lagrangian to its 200 iteration limit
# (the active-set polish then repaired it); with consistent free sets every
# point stops in at most 11 outer iterations.
testthat::test_that("a deterministic all-pairs design with small populations does not stall", {
  G <- 16; q <- 6
  ng <- ifelse(seq_len(G) %% 4 == 0, 3, 18 + (seq_len(G) * 7) %% 23)
  lv <- sprintf("g%02d", seq_len(G)); site <- rep(lv, ng); n <- length(site)
  gi <- match(site, lv); i <- seq_len(n)
  X <- sapply(seq_len(q), function(k) sin(0.7 * i * k + k^2) + 0.6 * cos(1.3 * i))
  X[, q] <- as.numeric(((i * 37 + gi * 11) %% 10) < (gi %% 5) * 2.5)
  slope <- matrix(cos(seq_len(3 * q)), 3, q)[(seq_len(G) %% 3) + 1, , drop = FALSE] +
    0.05 * sin(outer(seq_len(G), seq_len(q)))
  y <- 15 + rowSums(X * slope[gi, , drop = FALSE]) + 5 * sin(gi * 1.1) +
    2 * sin(i * 2.7183) * (1 + 0.5 * cos(i * 0.577))
  d <- data.frame(site = site, y = y, X = X)
  model <- sharing_model("y", paste0("X.", seq_len(q)), "site", mode = "adaptive",
                         edges = t(utils::combn(lv, 2)), sparsity = 0,
                         population_levels = lv, standardize = FALSE)
  fit <- fit_sharing(model, d, lambda = 10^seq(-0.5, -8.5, length.out = 41) * stats::var(y))
  testthat::expect_true(all(fit$fit$certified))
  testthat::expect_lt(max(sparsenal_diagnostics(fit$fit)$ssnal_outer), 50)
})

# Path head with every edge fused and one population that has no edges and
# fewer rows than columns, with a predictor constant within it: the reduced
# least-squares problem of the all-fused face is singular. Before November 2026
# the active-set polish skipped such faces. On this design the engine alone
# already reaches tol = 1e-12 (residuals near 2e-13), so the test guards the
# mechanism (the polish now accepts the face) together with the solution it
# returns; the outcome failure it prevents was seen on the county adjacency
# fits of the stratified study (residuals 1.2e-8 to 3.7e-8 against 1e-8).
testthat::test_that("the polish certifies all-fused faces with a singular reduced problem", {
  # Points that are already certified skip the polish; turn that off to test the polish.
  old <- Sys.getenv("SSNAL_GAP_SCREEN", NA)
  on.exit(if (is.na(old)) Sys.unsetenv("SSNAL_GAP_SCREEN") else Sys.setenv(SSNAL_GAP_SCREEN = old), add = TRUE)
  Sys.setenv(SSNAL_GAP_SCREEN = "0")
  G <- 10; k <- G - 1
  ng <- c(rep(30, k), 2)
  lv <- sprintf("g%02d", seq_len(G)); site <- rep(lv, ng); n <- length(site)
  gi <- match(site, lv); i <- seq_len(n)
  X <- cbind(sin(0.7 * i), cos(1.9 * i + 1), as.numeric((i %% 3) == 0))
  X[gi == G, 3] <- 1
  y <- 10 + as.vector(X %*% c(1, -0.5, 0.25)) + 3 * sin(gi * 1.3) + 1.5 * sin(2.7183 * i)
  d <- data.frame(site = site, y = y, x1 = X[, 1], x2 = X[, 2], x3 = X[, 3])
  edges <- rbind(cbind(lv[1:k], lv[c(2:k, 1)]), cbind(lv[1:(k - 3)], lv[4:k]))
  model <- sharing_model("y", c("x1", "x2", "x3"), "site", mode = "adaptive", edges = edges,
                         sparsity = 0, population_levels = lv, standardize = FALSE)
  fit <- fit_sharing(model, d, lambda = 10^seq(0, -3, length.out = 13) * stats::var(y), tol = 1e-12)
  testthat::expect_true(all(fit$fit$certified))
  # A point already at rounding error is not replaced; which ones are depends on the platform.
  if (any(fit$fit$polished)) testthat::expect_gte(sum(fit$fit$polished), 10)
  b <- coef(fit)
  slopes <- sapply(c("x1", "x2", "x3"), function(t) b[paste0(lv, "::", t), 1])
  testthat::expect_lt(max(abs(sweep(slopes[1:k, ], 2, slopes[1, ]))), 1e-10)
  testthat::skip_if_not_installed("CVXR")
  Xf <- matrix(0, n, G * 4)
  for (r in seq_len(n)) Xf[r, (gi[r] - 1) * 4 + 1:4] <- c(1, X[r, ])
  e1 <- match(edges[, 1], lv); e2 <- match(edges[, 2], lv)
  Dm <- matrix(0, nrow(edges) * 3, G * 4); r <- 0
  for (e in seq_len(nrow(edges))) for (t in 1:3) {
    r <- r + 1; Dm[r, (e1[e] - 1) * 4 + 1 + t] <- 1; Dm[r, (e2[e] - 1) * 4 + 1 + t] <- -1
  }
  bv <- CVXR::Variable(G * 4)
  problem <- CVXR::Problem(CVXR::Minimize(CVXR::sum_squares(y - Xf %*% bv) / (2 * n) +
    fit$lambda[1] * CVXR::p_norm(Dm %*% bv, 1)))
  oracle <- CVXR::psolve(problem, solver = "CLARABEL", tol_gap_abs = 1e-12,
                         tol_gap_rel = 1e-12, tol_feas = 1e-12)
  testthat::expect_lt(abs(fit$fit$objective[1] - oracle) / abs(oracle), 1e-9)
})

# The polish's reduced solve decides singularity on the Jacobi-equilibrated G
# (pivot screen, then eigenvalues), not by the sign of the smallest LDLT
# pivot, which for an exactly singular G is a rounding residue of either sign.
testthat::test_that("the polish's reduced solve detects singular normal equations, invariant to column scaling", {
  check <- getFromNamespace(".polish_normal_solve_check", "sparsenal")
  i <- seq_len(20); v <- c(0.1, 0.3, -0.7, -1)
  res <- lapply(1:12, function(k) {
    B <- cbind(sin(i * k), cos(0.37 * i + k), (i %% 3) - 1)
    B <- cbind(B, B %*% v[1:3])                      # exactly dependent fourth column
    G <- crossprod(B); h <- as.vector(crossprod(B, cos(i)))
    r <- check(G, h)
    c(singular = r$singular, resid = max(abs(G %*% r$c - h)),
      null_part = abs(sum(r$c * v)) / sqrt(sum(v^2)))
  })
  res <- do.call(rbind, res)
  testthat::expect_true(all(res[, "singular"] == 1))
  testthat::expect_lt(max(res[, "resid"]), 1e-12)
  testthat::expect_lt(max(res[, "null_part"]), 1e-12)   # minimum-norm solution
  pd <- check(diag(c(3, 2, 1)), c(1, 1, 1))
  testthat::expect_false(pd$singular)
  testthat::expect_equal(pd$c, c(1/3, 1/2, 1), tolerance = 1e-15)
  # Full rank but badly column-scaled: equilibration keeps it nonsingular, and
  # the solve stays accurate (a test on G itself called it singular).
  for (scale in c(1e8, 1e12)) {
    B <- cbind(sin(i), cos(0.37 * i + 1), (i %% 3) - 1, sin(2.1 * i) / scale)
    ct <- c(1, -2, 3, 2 * scale); G <- crossprod(B); r <- check(G, as.vector(G %*% ct))
    testthat::expect_false(r$singular)
    testthat::expect_lt(max(abs(r$c - ct) / abs(ct)), 1e-12)
  }
  # Exactly singular after column scaling: still singular, minimum-norm in the
  # original coordinates (null-space part at eps times the scale ratio).
  B <- cbind(sin(i), cos(0.37 * i + 1), (i %% 3) - 1)
  B <- cbind(B, B %*% v[1:3]) %*% diag(c(1, 1e-6, 1, 1))
  w <- v / c(1, 1e-6, 1, 1)                                # null vector of the scaled B
  G <- crossprod(B); h <- as.vector(crossprod(B, cos(i))); r <- check(G, h)
  testthat::expect_true(r$singular)
  # backward-error form: the minimum-norm c has a component of order 1e6 here
  testthat::expect_lt(max(abs(G %*% r$c - h)) / (norm(G, "2") * sqrt(sum(r$c^2))), 1e-14)
  testthat::expect_lt(abs(sum(r$c * w)) / sqrt(sum(w^2)) / sqrt(sum(r$c^2)), 1e-8)
  # A zero column is exactly unidentified and gets a zero coefficient.
  r <- check(diag(c(2, 0, 3)), c(2, 0, 3))
  testthat::expect_true(r$singular)
  testthat::expect_equal(r$c, c(1, 0, 1), tolerance = 1e-15)
})
