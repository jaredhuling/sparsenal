# family = "cox" with penalty = "groupmcp": Cox group MCP through the
# linear-predictor driver, its certificate (stationarity residual and local
# gap), reductions, grpsurv, CV and the R interface.

coxgm_sim <- function(n, p, seed, gsize = 5, ties = FALSE, weights = FALSE, strata = 1L,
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
`%||%` <- function(a, b) if (is.null(a)) b else a

# Independent R pieces on the standardized scale (weights summing to n):
# F = (l - c_sat) / n + sum_g MCP(||b_g||; lambda w_g, gamma), the unit-step
# stationarity residual ||b - prox(b - g)|| / (1 + ||b|| + ||g||) with the
# radial group MCP prox, for original-scale coefficient columns B.
coxgm_std <- function(d) {
  ww <- d$w / sum(d$w); m <- colSums(ww * d$x)
  s <- sqrt(colSums(ww * sweep(d$x, 2, m)^2))
  list(xs = sweep(sweep(d$x, 2, m), 2, s, "/"), s = s, wn = d$w * nrow(d$x) / sum(d$w))
}
coxgm_mcp <- function(t, mu, gamma) ifelse(t <= gamma * mu, mu * t - t^2 / (2 * gamma), gamma * mu^2 / 2)
coxgm_prox <- function(v, gid, mu, gamma, s = 1) {
  t <- sqrt(tapply(v^2, gid, sum))[gid]; m <- mu[gid]
  v * ifelse(t <= s * m, 0, ifelse(t <= gamma * m, (t - s * m) / ((1 - s / gamma) * pmax(t, 1e-300)), 1))
}
coxgm_eval <- function(bs, d, sd) {
  n <- nrow(d$x)
  pr <- sparsenal:::cox_probe_cpp(drop(sd$xs %*% bs) + d$off, d$time, d$status, sd$wn,
                                  as.integer(factor(d$strata)), rep(0, n))
  list(L = pr$value, g = drop(crossprod(sd$xs, pr$grad)))
}
coxgm_assess <- function(B, d, lambda, gamma = 3, gw = NULL, groups = d$groups) {
  sd <- coxgm_std(d); gid <- as.integer(factor(groups)); gw <- gw %||% sqrt(tabulate(gid))
  t(vapply(seq_len(ncol(B)), function(l) {
    bs <- B[, l] * sd$s; e <- coxgm_eval(bs, d, sd)
    P <- sum(coxgm_mcp(sqrt(tapply(bs^2, gid, sum)), lambda[l] * gw, gamma))
    map <- bs - coxgm_prox(bs - e$g, gid, lambda[l] * gw, gamma)
    c(F = e$L + P, kkt = sqrt(sum(map^2)) / (1 + sqrt(sum(bs^2)) + sqrt(sum(e$g^2))))
  }, numeric(2)))
}

test_that("Cox group MCP path is certified, with an independent objective and residual", {
  d <- coxgm_sim(300, 40, 20262301L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                   weights = d$w, offset = d$off, strata = d$strata, nlambda = 30)
  expect_s3_class(fit, "sparsenal_cox")
  expect_identical(fit$penalty, "groupmcp"); expect_equal(fit$gamma, 3)
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6) && all(fit$local_gap <= 1e-6))
  expect_null(fit$gap)
  expect_equal(fit$diagnostics$curvature_mismatch, 0L)
  a <- coxgm_assess(fit$beta, d, fit$lambda)
  expect_lt(max(abs(a[, "F"] - fit$objective) / fit$objective), 1e-10)
  expect_true(all(a[, "kkt"] <= 1e-6))
  # groups enter and leave whole; the head is the group lasso's
  for (l in seq_along(fit$lambda)) {
    nzg <- tapply(fit$beta[, l] != 0, d$groups, function(v) length(unique(v)))
    expect_true(all(nzg == 1L))
  }
  gl <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = d$groups,
                  weights = d$w, offset = d$off, strata = d$strata, nlambda = 5)
  expect_equal(fit$lambda_max, gl$lambda_max)
  expect_true(all(fit$beta[, 1] == 0)); expect_true(any(fit$beta[, 2] != 0))
})

test_that("Cox group MCP with groups of size one matches Cox MCP in objective", {
  d <- coxgm_sim(250, 20, 20262302L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  common <- list(x = d$x, y = d$y, family = "cox", ties = "breslow", weights = d$w, offset = d$off, strata = d$strata)
  m <- do.call(sparsenal, c(common, list(penalty = "mcp", nlambda = 20)))
  g1 <- do.call(sparsenal, c(common, list(penalty = "groupmcp", groups = seq_len(20), lambda = m$lambda)))
  expect_true(all(g1$certified))
  expect_lt(max(abs(g1$objective - m$objective) / m$objective), 1e-9)
  a <- coxgm_assess(g1$beta, d, m$lambda, groups = seq_len(20))
  expect_lt(max(abs(a[, "F"] - m$objective) / m$objective), 1e-9)
  # gamma is passed through
  g4 <- do.call(sparsenal, c(common, list(penalty = "groupmcp", groups = d$groups, gamma = 4, nlambda = 10)))
  expect_true(all(g4$certified))
  a4 <- coxgm_assess(g4$beta, d, g4$lambda, gamma = 4)
  expect_lt(max(abs(a4[, "F"] - g4$objective) / g4$objective), 1e-10)
})

test_that("Cox group MCP points are stationary for an independent proximal gradient method", {
  d <- coxgm_sim(200, 30, 20262303L, weights = TRUE, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                   weights = d$w, offset = d$off, nlambda = 12)
  expect_true(all(fit$certified))
  sd <- coxgm_std(d); gid <- as.integer(factor(d$groups)); gw <- sqrt(tabulate(gid))
  for (l in c(4L, 8L, 12L)) {
    b <- fit$beta[, l] * sd$s; lam <- fit$lambda[l]
    F0 <- coxgm_assess(fit$beta[, l, drop = FALSE], d, lam)[, "F"]
    for (it in 1:300) {            # proximal gradient, step 1/2 (Cox curvature of standardized columns < 1)
      e <- coxgm_eval(b, d, sd)
      b <- coxgm_prox(b - 0.5 * e$g, gid, lam * gw, 3, 0.5)
    }
    F1 <- coxgm_assess(matrix(b / sd$s), d, lam)[, "F"]
    expect_gt(F1, F0 - 1e-9 * F0)
  }
})

test_that("Cox group MCP matches grpsurv grMCP on orthonormal groups", {
  skip_if_not_installed("grpreg")
  d <- coxgm_sim(300, 40, 20262304L, ortho = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, nlambda = 20)
  expect_true(all(fit$certified))
  # grpsurv's grMCP uses unit curvature in its group update (v = 1 in
  # gdfit_cox.c), so its fixed points are stationary points of the textbook
  # group MCP; with groups already orthonormal (X_g'X_g = n I, centered) its
  # objective is ours, with group multiplier sqrt(|g|) = our default w_g
  gs <- grpreg::grpsurv(d$x, d$y, group = d$groups, penalty = "grMCP", gamma = 3, lambda = fit$lambda,
                        eps = 1e-10, max.iter = 1e6)
  k <- seq_along(gs$lambda)
  Fs <- coxgm_assess(fit$beta[, k, drop = FALSE], d, fit$lambda[k])[, "F"]
  Fg <- coxgm_assess(gs$beta, d, fit$lambda[k])[, "F"]
  expect_lt(max(abs(Fs - Fg) / Fg), 1e-6)
})

test_that("Cox group MCP certificate rejects perturbed points, including near the knot", {
  d <- coxgm_sim(300, 30, 20262305L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                   weights = d$w, offset = d$off, strata = d$strata, nlambda = 20)
  expect_true(all(fit$certified))
  n <- nrow(d$x); keep <- order(d$groups)
  sd <- coxgm_std(d)
  at_point <- function(bs, lam) {   # the certificate at a given standardized point (no solve)
    r <- sparsenal:::cox_path_cpp(d$x, as.integer(keep - 1L), integer(0), TRUE, d$time, d$status,
           d$w * n / sum(d$w), as.integer(factor(d$strata)) - 1L, d$off, lam, 1L, 1e-4, 4L, 3, numeric(0),
           1e-6, 2L, 0L, 0, 2, -1L, -1L, -1L, TRUE, TRUE, TRUE, 0.001, TRUE,
           as.integer(factor(d$groups))[keep] - 1L, rep(sqrt(5), 6), 0, 1L, 0.15,
           matrix(bs[keep], ncol = 1), -1L)
    as.logical(r$certified)
  }
  # a point with a zero group and a nonzero group
  l <- max(which(fit$df > 0 & fit$df < 30)); bs <- fit$beta[, l] * sd$s; lam <- fit$lambda[l]
  expect_true(at_point(bs, lam))
  nz <- which(bs != 0)
  for (eps in c(1e-4, 1e-3)) {
    b2 <- bs; b2[nz[1]] <- b2[nz[1]] * (1 + eps)
    expect_false(at_point(b2, lam))
  }
  # a nonzero group moved to the MCP knot gamma lambda w_g and just inside it
  gid <- d$groups; g <- gid[nz[1]]; j <- which(gid == g)
  for (fr in c(1, 1 - 1e-6, 1 + 1e-6)) {
    b2 <- bs; b2[j] <- bs[j] / sqrt(sum(bs[j]^2)) * 3 * lam * sqrt(5) * fr
    expect_false(at_point(b2, lam))
  }
  # a zero group moved off zero
  z <- setdiff(unique(gid), unique(gid[nz]))[1]
  expect_false(is.na(z))
  b2 <- bs; b2[gid == z] <- 1e-3
  expect_false(at_point(b2, lam))
})

test_that("Cox group MCP: unpenalized and constant columns, R interface, CV, errors", {
  d <- coxgm_sim(200, 20, 20262306L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  x <- d$x; x[, 3] <- 1
  gw <- c(0, sqrt(5), sqrt(5), sqrt(5))
  fit <- sparsenal(x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, group.weights = gw,
                   weights = d$w, offset = d$off, strata = d$strata, nlambda = 10)
  expect_true(all(fit$certified))
  expect_true(all(fit$beta[3, ] == 0))
  expect_true(all(fit$beta[c(1, 2, 4, 5), ] != 0))
  # interleaved group labels give the fit of the column-permuted design
  set.seed(20262307L); perm <- sample(20)
  f1 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, nlambda = 10)
  f2 <- sparsenal(d$x[, perm], d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups[perm],
                  lambda = f1$lambda)
  expect_lt(max(abs(f1$objective - f2$objective) / f1$objective), 1e-10)
  expect_lt(max(abs(f2$beta - f1$beta[perm, ])), 1e-7)
  # coef, predict, print, plot
  expect_equal(dim(coef(f1)), c(20L, length(f1$lambda)))
  expect_equal(predict(f1, d$x, s = f1$lambda[5]), d$x %*% coef(f1, s = f1$lambda[5]))
  expect_output(print(f1), "group MCP \\(gamma = 3, 4 groups\\)")
  if (requireNamespace("ggplot2", quietly = TRUE)) expect_s3_class(plot(f1), "ggplot")
  # cross-validation: deviance and C
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, nfolds = 3,
                     nlambda = 8, strata = d$strata, weights = d$w, offset = d$off)
  expect_s3_class(cv, "cv.sparsenal_cox")
  expect_true(all(is.finite(cv$cvm)))
  expect_output(print(cv), "group MCP")
  cvc <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, nfolds = 3,
                      nlambda = 8, type.measure = "C", gamma = 4, foldid = cv$foldid)
  expect_identical(cvc$sparsenal.fit$gamma, 4)
  expect_true(all(cvc$cvm > 0.4 & cvc$cvm <= 1, na.rm = TRUE))
  # errors
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp"), "requires 'groups'")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, gamma = 1),
               "gamma > 1")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                         penalty.factor = rep(1, 20)), "penalty.factor")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = as.list(1:4)),
               "at least one group")
  cap <- sparsenal_capabilities(penalty = "groupmcp", family = "cox")
  cap <- cap[cap$family == "cox" & cap$design == "dense" & cap$engine == "cpp", ]
  expect_true(cap$fit && cap$cv && cap$predict)
  expect_false(cap$penalty_factor)
  expect_identical(cap$residual_type, "stationarity")
})

# Design generator (AR(1) 0.5, three
# signal groups of five): the wide design n 200, p 2000 saturates at point 19.
coxgm_sim_grp <- function(n, p, seed, ties = FALSE, weights = FALSE, strata = 1L, offset = FALSE) {
  set.seed(seed)
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * z[, j]
  grp <- rep(seq_len(ceiling(p / 5)), each = 5)[seq_len(p)]
  bg <- c(0.6, -0.5, 0.4, rep(0, max(0, max(grp) - 3)))
  b <- bg[grp] * rep(c(1, -0.5, 0.8, 0.3, -0.7), length.out = p)
  off <- if (offset) rnorm(n, 0, 0.3) else rep(0, n)
  tt <- rexp(n, exp(drop(x %*% b) * 0.5 + off)); cc <- rexp(n, 0.3)
  time <- pmin(tt, cc); status <- as.numeric(tt <= cc)
  if (ties) time <- ceiling(time * 4) / 4 + 0.25
  list(x = x, y = survival::Surv(time, status), groups = grp,
       w = if (weights) runif(n, 0.5, 1.5) else rep(1, n), off = off,
       strata = if (strata > 1L) sample(seq_len(strata), n, TRUE) else rep(1L, n))
}
coxgm_with_env <- function(var, expr) {
  old <- Sys.getenv(var, unset = NA)
  do.call(Sys.setenv, stats::setNames(list("1"), var))
  on.exit(if (is.na(old)) Sys.unsetenv(var) else do.call(Sys.setenv, stats::setNames(list(old), var)))
  force(expr)
}

test_that("a saturating Cox group MCP default path ends early with the saturation warning", {
  skip_on_cran()
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_GROUP_NEWTON = "1")   # the Newton steps reach these points without the repair
  d <- coxgm_sim_grp(200, 2000, 20262105L)
  expect_lt(sum(d$y[, 2]), ncol(d$x))           # more predictors than events
  expect_warning(fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups),
                 "ended there, at a point with signs of saturation")
  L <- length(fit$lambda)
  expect_lt(L, 100L)
  expect_false(fit$certified[L]); expect_gt(fit$kkt[L], fit$tol)
  expect_true(fit$diagnostics$saturated[L])
  expect_true(all(fit$certified[-L]))
  # the proximal gradient repair runs on this path (at its saturated last
  # point); switching it off leaves the certified points unchanged
  expect_gt(fit$diagnostics$proximal_gradient_steps, 0L)
  f0 <- coxgm_with_env("SPARSENAL_NO_COX_GMCP_PG",
          suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                                     lambda = fit$lambda[-L])))
  expect_equal(f0$diagnostics$proximal_gradient_steps, 0L)
  expect_lt(max(abs(f0$objective - fit$objective[-L]) / fit$objective[-L]), 1e-12)
})

test_that("Cox group MCP off switches give the same certified objectives", {
  withr::local_envvar(SPARSENAL_NO_COX_GROUP_NEWTON = "1")   # the linear-predictor driver
  d <- coxgm_sim_grp(400, 100, 20262802L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  fitf <- function() sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                               weights = d$w, offset = d$off, strata = d$strata, nlambda = 40)
  f <- fitf()
  expect_true(all(f$certified)); expect_equal(f$df[40], 100L)   # every group past its knot at the end
  for (v in c("SPARSENAL_NO_COX_GMCP_PG", "SPARSENAL_NO_COX_GMCP_GRAM", "SPARSENAL_NO_COX_GMCP_CG")) {
    h <- coxgm_with_env(v, fitf())
    expect_true(all(h$certified))
    expect_lt(max(abs(h$objective - f$objective) / f$objective), 1e-12)
  }
})

test_that("Cox group MCP: deviance.lp CV and predictions on new rows with an offset", {
  d <- coxgm_sim(300, 20, 20262803L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  tr <- 1:220; te <- 221:300
  fit <- sparsenal(d$x[tr, ], d$y[tr], family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                   weights = d$w[tr], offset = d$off[tr], strata = d$strata[tr], nlambda = 10)
  p1 <- predict(fit, d$x[te, ], s = fit$lambda[6], newoffset = d$off[te])
  expect_equal(dim(p1), c(80L, 1L))
  expect_equal(as.numeric(p1), as.numeric(d$x[te, ] %*% coef(fit, s = fit$lambda[6]) + d$off[te]))
  expect_equal(predict(fit, d$x[te, ], s = fit$lambda[6], newoffset = d$off[te], type = "response"), exp(p1))
  expect_error(predict(fit, d$x[te, ]), "newoffset")
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, nfolds = 4,
                     nlambda = 8, type.measure = "deviance.lp", weights = d$w, offset = d$off, strata = d$strata)
  expect_identical(cv$type.measure, "deviance.lp")
  expect_true(all(is.finite(cv$cvm)) && all(cv$cvsd > 0))
  expect_true(cv$lambda.min %in% cv$lambda)
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups, alpha = 0.5,
                         nlambda = 3), "does not use the argument\\(s\\) alpha")
})

test_that("the proximal gradient repair certifies mid-path points that otherwise stall", {
  skip_on_cran()
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_GROUP_NEWTON = "1")   # the Newton steps reach these points without the repair
  # On this p > events design the line search fails at points
  # 14 to 16 (the global block-model minimizer is not a descent direction);
  # the repair reaches certified points there, and without it they stall
  d <- coxgm_sim_grp(200, 2000, 20261150L)
  fit <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups))
  expect_gte(length(fit$lambda), 16L)
  expect_true(all(fit$certified[14:16]))
  expect_true(all(fit$kkt[14:16] <= fit$tol))
  expect_gt(fit$diagnostics$proximal_gradient_steps, 0L)
  f0 <- coxgm_with_env("SPARSENAL_NO_COX_GMCP_PG",
          suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "groupmcp", groups = d$groups,
                                     lambda = fit$lambda[1:16])))
  expect_equal(f0$diagnostics$proximal_gradient_steps, 0L)
  expect_false(any(f0$certified[14:16]))
  expect_true(all(is.finite(f0$kkt)))      # never an NA or NaN residual
  expect_true(all(f0$kkt[14:16] > f0$tol))
  expect_true(all(f0$objective[14:16] > fit$objective[14:16]))
  # points before the failure are unaffected
  expect_lt(max(abs(f0$objective[1:13] - fit$objective[1:13]) / fit$objective[1:13]), 1e-12)
})
