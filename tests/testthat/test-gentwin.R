# Generalized and group fused TWIN denoising (penalty = "gentwin.*" / "groupfusedtwin.*"):
#   1/2 ||y - beta||^2 + lambda sum_g w_g rho(||(D beta)_g||; tau).
.gtw_rho <- function(t, tau, v) {
  if (v == "a") ifelse(t <= 4 * tau / 3, 1 - ((t - tau) / tau)^2, (32 * tau / 27) / t)
  else ifelse(t < 1.5 * tau, 1 - ((t - tau) / tau)^2, ifelse(t <= 2 * tau, ((t - 2 * tau) / tau)^2 + 0.5, 0.5))
}
.gtw_gnorm <- function(u, dg) sqrt(as.numeric(rowsum(u^2, dg, reorder = TRUE)[, 1]))
.gtw_obj <- function(beta, y, D, dg, w, lam, tau, v)
  0.5 * sum((y - beta)^2) + lam * sum(w * .gtw_rho(.gtw_gnorm(as.numeric(D %*% beta), dg), tau, v))
# Independent stationarity check: beta - y + D'z = 0 and, at the step tc where the
# proximal subproblem is strongly convex, (D beta)_g = prox_{tc lam w_g rho}((D beta)_g + tc z_g).
.gtw_cert <- function(beta, z, y, D, dg, w, lam, tau, v) {
  stat <- sqrt(sum((beta - y + as.numeric(Matrix::crossprod(D, z)))^2))
  u <- as.numeric(D %*% beta); tc <- min(1, tau^2 / (4 * lam * max(w)))
  q <- u + tc * z; nq <- .gtw_gnorm(q, dg); ng <- length(nq); normal2 <- 0
  for (g in seq_len(ng)) {
    idx <- which(dg == sort(unique(dg))[g])
    r <- if (nq[g] > 0) abs(sparsenal:::.twin_prox_check(nq[g], if (v == "a") 0L else 1L, tau, tc * lam * w[g])$prox) else 0
    sc <- if (nq[g] > 0) r / nq[g] else 0
    normal2 <- normal2 + sum(((u[idx] - sc * q[idx]) / tc)^2)
  }
  max(stat, sqrt(normal2)) / (1 + sqrt(sum(beta^2)) + sqrt(sum((beta - y)^2)))
}
.gtw_chain <- function(p = 120, sd = 0.4, seed = 1) {
  set.seed(seed)
  list(D = sparsenal:::fusion_matrix_1d(p), y = rep(c(0, 2, -1), length.out = p, each = p / 3) + rnorm(p, sd = sd))
}

test_that("gentwin.b on a chain is certified by an independent stationarity check", {
  pr <- .gtw_chain(); D <- pr$D; y <- pr$y; m <- nrow(D); tau <- 0.6
  f <- sparsenal(NULL, y, penalty = "gentwin.b", D = D, tau = tau, nlambda = 10)
  expect_true(all(f$certified))
  for (j in seq_along(f$lambda))
    expect_lt(.gtw_cert(f$beta[, j], f$dual[, j], y, D, seq_len(m), rep(1, m), f$lambda[j], tau, "b"), 2e-6)
  ob <- sapply(seq_along(f$lambda), function(j) .gtw_obj(f$beta[, j], y, D, seq_len(m), rep(1, m), f$lambda[j], tau, "b"))
  expect_equal(f$objective, ob, tolerance = 1e-10)
})

test_that("gentwin.a is certified and its objective matches the twin.a shape", {
  pr <- .gtw_chain(p = 90, seed = 2); D <- pr$D; y <- pr$y; m <- nrow(D); tau <- 0.8
  f <- sparsenal(NULL, y, penalty = "gentwin.a", D = D, tau = tau, nlambda = 8)
  expect_true(all(f$certified))
  for (j in seq_along(f$lambda))
    expect_lt(.gtw_cert(f$beta[, j], f$dual[, j], y, D, seq_len(m), rep(1, m), f$lambda[j], tau, "a"), 2e-6)
  ob <- sapply(seq_along(f$lambda), function(j) .gtw_obj(f$beta[, j], y, D, seq_len(m), rep(1, m), f$lambda[j], tau, "a"))
  expect_equal(f$objective, ob, tolerance = 1e-10)
})

test_that("the path head is the fused point", {
  pr <- .gtw_chain(seed = 3)
  f <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.5, nlambda = 5)
  expect_lt(max(abs(as.numeric(pr$D %*% f$beta[, 1]))), 1e-8)
  expect_equal(f$beta[, 1], rep(mean(pr$y), length(pr$y)), tolerance = 1e-7)
})

test_that("groupfusedtwin with singleton groups and unit weights reproduces gentwin", {
  pr <- .gtw_chain(p = 90, seed = 4); D <- pr$D; m <- nrow(D)
  fg <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = D, tau = 0.7, nlambda = 8)
  ff <- sparsenal(NULL, pr$y, penalty = "groupfusedtwin.b", D = D, tau = 0.7, d.groups = seq_len(m),
                  group.weights = rep(1, m), lambda = fg$lambda)
  expect_true(all(ff$certified))
  expect_equal(ff$objective, fg$objective, tolerance = 1e-8)
})

test_that("d.weights scale the penalty row by row", {
  pr <- .gtw_chain(p = 90, seed = 5); D <- pr$D; m <- nrow(D)
  f1 <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = D, tau = 0.7, nlambda = 6)
  f2 <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = D, tau = 0.7, d.weights = rep(2, m), lambda = f1$lambda / 2)
  expect_true(all(f2$certified))
  expect_equal(f2$objective, f1$objective, tolerance = 1e-8)
  # Unequal weights: the fit is certified against its own weighted objective.
  dw <- rep(c(1, 3), length.out = m)
  f3 <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = D, tau = 0.7, d.weights = dw, nlambda = 6)
  expect_true(all(f3$certified))
  for (j in seq_along(f3$lambda))
    expect_lt(.gtw_cert(f3$beta[, j], f3$dual[, j], pr$y, D, seq_len(m), dw, f3$lambda[j], 0.7, "b"), 2e-6)
})

test_that("group fused TWIN on a two-signal grid is certified independently", {
  set.seed(6); s <- 8
  id <- matrix(seq_len(s * s), s, s)
  e <- rbind(cbind(as.vector(id[-s, ]), as.vector(id[-1, ])), cbind(as.vector(id[, -s]), as.vector(id[, -1])))
  Dg <- Matrix::sparseMatrix(i = rep(seq_len(nrow(e)), 2), j = c(e[, 1], e[, 2]),
                             x = rep(c(1, -1), each = nrow(e)), dims = c(nrow(e), s * s))
  D <- sparsenal:::.as_dgC_matrix(kronecker(Matrix::Diagonal(2), Dg)); ne <- nrow(Dg); dg <- rep(seq_len(ne), times = 2)
  lab <- 1 + (seq_len(s * s) > s * s / 2)
  y <- as.vector(outer(c(0, 1.5)[lab], c(1, -1))) + rnorm(2 * s * s, sd = 0.3)
  f <- sparsenal(NULL, y, penalty = "groupfusedtwin.b", D = D, tau = 0.8, d.groups = dg, nlambda = 8)
  expect_true(all(f$certified))
  for (j in seq_along(f$lambda))
    expect_lt(.gtw_cert(f$beta[, j], f$dual[, j], y, D, dg, rep(sqrt(2), ne), f$lambda[j], 0.8, "b"), 2e-6)
})

test_that("structured TWIN refuses designs, observation weights and bad tau", {
  pr <- .gtw_chain(p = 30, seed = 7)
  expect_error(sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = -1))
  expect_error(sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.5, weights = rep(1, 30)))
  expect_error(sparsenal(matrix(rnorm(900), 30), pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.5))
  expect_error(sparsenal(NULL, pr$y, penalty = "groupfusedtwin.b", D = pr$D, tau = 0.5))
})

test_that("structured TWIN defaults tau to 6 sigma_hat and says so once", {
  pr <- .gtw_chain(p = 60, seed = 9)
  session <- sparsenal:::.sparsenal_session; session$twin_tau_message <- NULL
  expect_message(f1 <- sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, nlambda = 5), "cv.sparsenal")
  r <- as.numeric(pr$D %*% pr$y) / sqrt(2)
  expect_equal(f1$tau, 6 * stats::mad(r, center = 0))
  expect_equal(f1$fit_spec$tau, f1$tau)
  expect_no_message(sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, nlambda = 5))
  expect_no_message(sparsenal(NULL, pr$y, penalty = "gentwin.b", D = pr$D, tau = 0.5, nlambda = 5))
})
