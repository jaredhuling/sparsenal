# family = "cox" with penalty = "group" / "sgl": the Cox group lasso
# and sparse group lasso through the linear-predictor driver, their
# certificates, reductions to the Cox lasso, grpsurv, CV and the R interface.

coxg_sim <- function(n, p, seed, gsize = 5, ties = FALSE, weights = FALSE, strata = 1L,
                     offset = FALSE, ortho = FALSE) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  x[, 2:p] <- 0.5 * x[, 1:(p - 1)] + sqrt(0.75) * x[, 2:p]
  groups <- rep(seq_len(ceiling(p / gsize)), each = gsize)[seq_len(p)]
  if (ortho) for (g in unique(groups)) {
    j <- which(groups == g)
    x[, j] <- qr.Q(qr(scale(x[, j, drop = FALSE], scale = FALSE))) * sqrt(n)
  }
  b <- ifelse(groups <= 2, rep(c(0.6, -0.4, 0.3), length.out = p), 0)
  off <- if (offset) rnorm(n, 0, 0.3) else rep(0, n)
  tt <- rexp(n, exp(drop(x %*% b) + off)); cc <- rexp(n, 0.3)
  time <- pmin(tt, cc); status <- as.numeric(tt <= cc)
  if (ties) time <- ceiling(time * 4) / 4 + 0.25
  list(x = x, y = survival::Surv(time, status), time = time, status = status, groups = groups,
       w = if (weights) runif(n, 0.5, 1.5) else rep(1, n), off = off,
       strata = if (strata > 1L) sample(seq_len(strata), n, TRUE) else rep(1L, n))
}

# Objective on the standardized scale (weights summing to n):
# (l - c_sat) / n + lambda [alpha ||b||_1 + (1 - alpha) sum_g w_g ||b_g||],
# for original-scale coefficients B, with the column scales of standardize.
coxg_objective <- function(B, d, lambda, alpha = 0, groups = d$groups, gw = NULL) {
  n <- nrow(d$x); ww <- d$w / sum(d$w); m <- colSums(ww * d$x)
  s <- sqrt(colSums(ww * sweep(d$x, 2, m)^2))
  gid <- as.integer(factor(groups)); gw <- gw %||% sqrt(tabulate(gid))
  vapply(seq_len(ncol(B)), function(l) {
    b <- B[, l]
    pr <- sparsenal:::cox_probe_cpp(drop(d$x %*% b) + d$off, d$time, d$status, d$w * n / sum(d$w),
                                    as.integer(factor(d$strata)), rep(0, n))
    bs <- b * s
    pr$value + lambda[l] * (alpha * sum(abs(bs)) + (1 - alpha) * sum(gw * sqrt(tapply(bs^2, gid, sum))))
  }, numeric(1))
}
`%||%` <- function(a, b) if (is.null(a)) b else a

test_that("Cox group lasso path is certified and matches grpsurv on orthonormal groups", {
  d <- coxg_sim(300, 40, 20261320L, ortho = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, nlambda = 20)
  expect_s3_class(fit, "sparsenal_cox")
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6) && all(fit$gap <= 1e-6))
  expect_equal(fit$diagnostics$curvature_mismatch, 0L)
  # zero groups stay zero together
  nzg <- tapply(fit$beta[, 10] != 0, d$groups, function(v) length(unique(v)))
  expect_true(all(nzg == 1L))
  # lambda_max: the first point is zero and the second is not
  expect_true(all(fit$beta[, 1] == 0)); expect_true(any(fit$beta[, 2] != 0))
  skip_if_not_installed("grpreg")
  # grpsurv orthonormalizes each group of its standardized design and
  # penalizes sqrt(|g|) ||gamma_g||; on a design whose groups are already
  # orthonormal (X_g'X_g = n I, centered) that is our objective exactly.
  gs <- grpreg::grpsurv(d$x, d$y, group = d$groups, penalty = "grLasso", lambda = fit$lambda,
                        eps = 1e-10, max.iter = 1e6)
  Fs <- coxg_objective(fit$beta, d, fit$lambda)
  Fg <- coxg_objective(gs$beta, d, fit$lambda)
  expect_true(all(Fs <= Fg + 1e-9 * abs(Fg)))
  expect_lt(max(abs(Fs - Fg) / Fg), 1e-6)
})

test_that("Cox group lasso with groups of size one is the Cox lasso; SGL alpha 0 and 1 reduce", {
  d <- coxg_sim(250, 20, 20261321L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  common <- list(x = d$x, y = d$y, family = "cox", ties = "breslow", weights = d$w, offset = d$off, strata = d$strata)
  las <- do.call(sparsenal, c(common, list(nlambda = 15)))
  lam <- las$lambda
  g1 <- do.call(sparsenal, c(common, list(penalty = "group", groups = seq_len(20), lambda = lam)))
  a1 <- do.call(sparsenal, c(common, list(penalty = "sgl", groups = d$groups, alpha = 1, lambda = lam)))
  a0 <- do.call(sparsenal, c(common, list(penalty = "sgl", groups = d$groups, alpha = 0, lambda = lam)))
  gl <- do.call(sparsenal, c(common, list(penalty = "group", groups = d$groups, lambda = lam)))
  for (f in list(g1, a1, a0, gl)) expect_true(all(f$certified))
  Fl <- coxg_objective(las$beta, d, lam, alpha = 1)
  expect_lt(max(abs(coxg_objective(g1$beta, d, lam, alpha = 1) - Fl) / Fl), 1e-9)
  expect_lt(max(abs(coxg_objective(a1$beta, d, lam, alpha = 1) - Fl) / Fl), 1e-9)
  expect_identical(a0$beta, gl$beta)
  # the C++ objective is the one evaluated here
  expect_equal(gl$objective, coxg_objective(gl$beta, d, lam), tolerance = 1e-10)
})

test_that("Cox sparse group lasso is certified with ties, weights, strata and offsets", {
  d <- coxg_sim(200, 30, 20261322L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "sgl", alpha = 0.4, groups = d$groups,
                   weights = d$w, offset = d$off, strata = d$strata, nlambda = 15)
  expect_true(all(fit$certified))
  expect_equal(fit$alpha, 0.4)
  # within an active group some coordinates can be zero (the l1 part)
  expect_true(all(is.finite(fit$gap)))
  # objective not above a much longer solve at a tighter tolerance
  tight <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "sgl", alpha = 0.4, groups = d$groups,
                     weights = d$w, offset = d$off, strata = d$strata, lambda = fit$lambda, tol = 1e-10)
  F1 <- coxg_objective(fit$beta, d, fit$lambda, alpha = 0.4)
  F2 <- coxg_objective(tight$beta, d, fit$lambda, alpha = 0.4)
  expect_true(all((F1 - F2) / F2 <= 1e-6))
})

test_that("Cox group lasso: unpenalized group, wide design, switches", {
  d <- coxg_sim(80, 150, 20261323L)
  ng <- max(d$groups)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups,
                   group.weights = c(0, rep(1, ng - 1) * sqrt(5)), nlambda = 12)
  expect_true(all(fit$certified))
  expect_true(all(fit$beta[d$groups == 1, ] != 0))   # unpenalized group always in
  # wide design without screening reaches the same objectives
  f1 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, nlambda = 12)
  f2 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, lambda = f1$lambda,
                  control = list(sieve = FALSE))
  expect_true(all(f1$certified) && all(f2$certified))
  F1 <- coxg_objective(f1$beta, d, f1$lambda); F2 <- coxg_objective(f2$beta, d, f1$lambda)
  expect_lt(max(abs(F1 - F2) / F2), 1e-6)
})

test_that("Cox group fits: predict, coef, print, plot, CV and input errors", {
  d <- coxg_sim(150, 20, 20261324L)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, nlambda = 10)
  expect_equal(dim(coef(fit)), c(20L, length(fit$lambda)))
  expect_equal(predict(fit, d$x, s = fit$lambda[5]), d$x %*% coef(fit, s = fit$lambda[5]))
  expect_output(print(fit), "group lasso \\(4 groups\\)")
  if (requireNamespace("ggplot2", quietly = TRUE)) expect_s3_class(plot(fit), "ggplot")
  set.seed(20261325L)
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "sgl", alpha = 0.5, groups = d$groups,
                     nfolds = 3, nlambda = 8)
  expect_s3_class(cv, "cv.sparsenal_cox")
  expect_true(all(is.finite(cv$cvm)))
  expect_equal(cv$sparsenal.fit$alpha, 0.5)
  cvc <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, nfolds = 3,
                      nlambda = 8, type.measure = "C", foldid = cv$foldid)
  expect_true(all(cvc$cvm[-1] > 0.5))
  expect_output(print(cvc), "group lasso")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group"), "requires 'groups'")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = list(1:5, 3:9)),
               "at least one group")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups,
                         penalty.factor = rep(1, 20)), "group.weights")
  # penalty = "lasso" with groups is the group lasso
  expect_identical(as.matrix(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "lasso", groups = d$groups, nlambda = 5)$beta),
                   as.matrix(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, nlambda = 5)$beta))
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "sgl", groups = d$groups, alpha = 2),
               "alpha")
  cap <- sparsenal_capabilities(family = "cox", penalty = "group", engine = "cpp", design = "dense")
  expect_true(cap$fit && cap$cv && !cap$penalty_factor)
})

test_that("Cox group lasso: unpenalized group with duplicate or constant columns, and lambda 0", {
  gw0 <- c(0, rep(sqrt(5), 3))
  fitit <- function(d, gw, ...) suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group",
    groups = d$groups, group.weights = gw, weights = d$w, offset = d$off, strata = d$strata, ...))
  d <- coxg_sim(200, 20, 20261326L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  d$x[, 2] <- d$x[, 1]                                      # duplicate column, unpenalized group
  f <- fitit(d, gw0, nlambda = 10)
  expect_true(all(f$certified))
  withr::with_envvar(c(SPARSENAL_NO_COX_GROUP_EXACT = "1", SPARSENAL_NO_COX_GROUP_NEWTON = "1"), fm <- fitit(d, gw0, lambda = f$lambda))
  expect_true(all(fm$certified))
  Fe <- coxg_objective(f$beta, d, f$lambda, gw = gw0); Fm <- coxg_objective(fm$beta, d, f$lambda, gw = gw0)
  expect_lt(max(abs(Fe - Fm) / Fm), 1e-8)
  d2 <- coxg_sim(200, 20, 20261327L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  d2$x[, 3] <- 1                                            # constant column, unpenalized group
  f2 <- fitit(d2, gw0, nlambda = 10)
  expect_true(all(f2$certified))
  expect_true(all(f2$beta[3, ] == 0))
  # constant column in a penalized group: exactly zero
  f3 <- fitit(d2, NULL, nlambda = 10)
  expect_true(all(f3$certified))
  expect_true(all(f3$beta[3, ] == 0))
  # lambda = 0 (every block unpenalized) with a duplicated column
  d3 <- coxg_sim(300, 15, 20261328L, gsize = 3, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  d3$x[, 2] <- d3$x[, 1]
  f4 <- fitit(d3, NULL, lambda = c(0.05, 0.001, 0))
  expect_true(all(f4$certified))
})

test_that("Cox group lasso gap bounds the suboptimality of perturbed points", {
  d <- coxg_sim(250, 30, 20261329L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups, weights = d$w,
                   offset = d$off, strata = d$strata, nlambda = 12, tol = 1e-8)
  expect_true(all(fit$certified))
  n <- nrow(d$x); ww <- d$w / sum(d$w); m <- colSums(ww * d$x)
  s <- sqrt(colSums(ww * sweep(d$x, 2, m)^2)); Xs <- sweep(sweep(d$x, 2, m), 2, s, "/")
  gid <- d$groups; gw <- sqrt(tabulate(gid))
  # independent duality-gap bound for the group lasso (all weights positive):
  # theta = min(1, min_g lambda w_g / ||g_g||), gap = (1 - theta) L + sum_g [lambda w_g ||b_g|| + theta b_g'g_g]
  gapR <- function(bs, lam) {
    pr <- sparsenal:::cox_probe_cpp(drop(Xs %*% bs) + d$off, d$time, d$status, d$w * n / sum(d$w),
                                    as.integer(factor(d$strata)), rep(0, n))
    g <- drop(crossprod(Xs, pr$grad))
    gn <- sqrt(tapply(g^2, gid, sum)); bn <- sqrt(tapply(bs^2, gid, sum))
    th <- min(1, min(lam * gw / pmax(gn, 1e-300)))
    lin <- sum(pmax(0, lam * gw * bn + th * tapply(bs * g, gid, sum)))
    F <- pr$value + lam * sum(gw * bn)
    c(F = F, gap = ((1 - th) * pr$value + lin) / F)
  }
  set.seed(20261330L)
  L <- length(fit$lambda)
  for (l in unique(c(3L, L %/% 2L, L))) {
    lam <- fit$lambda[l]; b0 <- fit$beta[, l] * s
    r0 <- gapR(b0, lam)
    expect_lt(abs(unname(r0["gap"]) - fit$gap[l]), 1e-6)
    for (eps in c(1e-5, 1e-3)) {
      bp <- b0 + eps * max(abs(b0)) * rnorm(length(b0))
      rp <- gapR(bp, lam)
      subopt <- (rp["F"] - r0["F"]) / rp["F"]
      expect_gte(unname(rp["gap"]), unname(subopt) - 1e-8)
      if (eps == 1e-3) expect_gt(unname(rp["gap"]), 1e-8)
    }
  }
})
