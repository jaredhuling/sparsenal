# Cox TWIN (family = "cox", penalty = "twin.b" / "twin.a").
skip_if_not_installed("survival")

cox_twin_sim <- function(n, p, seed, ties = FALSE, weights = FALSE, strata = 1L, offset = FALSE) {
  set.seed(seed)
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * z[, j]
  b <- c(0.8, -0.6, 0.5, -0.4, 0.3, rep(0, p - 5))
  off <- if (offset) rnorm(n, 0, 0.3) else rep(0, n)
  tt <- rexp(n, exp(drop(x %*% b) + off)); cc <- rexp(n, 0.3)
  time <- pmin(tt, cc); status <- as.numeric(tt <= cc)
  if (ties) time <- ceiling(time * 4) / 4 + 0.25
  list(x = x, y = survival::Surv(time, status), time = time, status = status,
       w = if (weights) runif(n, 0.5, 1.5) else rep(1, n), off = off,
       strata = if (strata > 1L) sample(seq_len(strata), n, TRUE) else rep(1L, n))
}
twin_rho <- function(b, tau, variant = 1L) {
  b <- abs(b)
  if (variant == 1L) ifelse(b == 0, 0, ifelse(b < 1.5 * tau, 1 - ((b - tau) / tau)^2,
                     ifelse(b <= 2 * tau, ((b - 2 * tau) / tau)^2 + 0.5, 0.5)))
  else ifelse(b == 0, 0, ifelse(b <= 4 * tau / 3, 1 - ((b - tau) / tau)^2, (32 / 27) * tau / b))
}
# standardized design and the package's objective pieces at original-scale betas
cox_twin_std <- function(d) {
  n <- nrow(d$x); ww <- d$w / sum(d$w); m <- colSums(ww * d$x)
  s <- sqrt(colSums(ww * sweep(d$x, 2, m)^2))
  list(xs = sweep(sweep(d$x, 2, m), 2, s, "/"), s = s, wn = d$w * n / sum(d$w),
       sid = as.integer(factor(d$strata)) - 1L)
}

test_that("trial-point evaluations never change the frozen curvature; coordinate curvatures are exact", {
  d <- cox_twin_sim(200, 10, 20261501L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  sd <- cox_twin_std(d)
  set.seed(20261502L); e1 <- rnorm(200); e2 <- rnorm(200); u <- rnorm(200)
  pr <- sparsenal:::cox_twin_probe_cpp(sd$xs, d$time, d$status, sd$wn, sd$sid, e1, e2, u, 0.01, 1L, 0.15)
  expect_true(pr$frozen_identical)
  expect_equal(pr$epoch[1], pr$epoch[2])
  expect_true(pr$eval_ok)
  expect_equal(pr$d, pr$d_factor, tolerance = 1e-12)
  expect_equal(pr$d, pr$d_hvp, tolerance = 1e-10)
  expect_identical(pr$d, pr$d_cached)
  # independent R curvature at eta2: sum_k W_k Var_{risk set}(x_j) / n
  dR <- numeric(10)
  for (s in unique(sd$sid)) {
    i <- which(sd$sid == s); a <- sd$wn[i] * exp(e2[i])
    for (tk in unique(d$time[i][d$status[i] == 1])) {
      D <- which(d$time[i] == tk & d$status[i] == 1); R <- which(d$time[i] >= tk)
      pr_ <- a[R] / sum(a[R]); X <- sd$xs[i[R], , drop = FALSE]
      dR <- dR + sum(sd$wn[i][D]) * (colSums(pr_ * X^2) - colSums(pr_ * X)^2)
    }
  }
  expect_equal(pr$d, dR / 200, tolerance = 1e-10)
})

test_that("the TWIN zero threshold is the boundary of the zero region of the scalar prox", {
  d <- cox_twin_sim(50, 6, 20261503L)
  sd <- cox_twin_std(d)
  tt <- c(1e-4, 1e-3, 0.005, 0.01, 0.02, 0.05, 0.2, 1, 5)
  for (v in 0:1) {
    T <- sparsenal:::cox_twin_probe_cpp(sd$xs, d$time, d$status, sd$wn, sd$sid, rep(0, 50), rep(0, 50),
                                        rep(1, 50), tt, v, 0.15)$T
    lo <- mapply(function(z, t) sparsenal:::.twin_prox_check(z, v, 0.15, t = t)$prox, T * (1 - 1e-7), tt)
    hi <- mapply(function(z, t) sparsenal:::.twin_prox_check(z, v, 0.15, t = t)$prox, T * (1 + 1e-4), tt)
    expect_true(all(lo == 0))
    expect_true(all(hi != 0))
  }
})

test_that("twin.b path with ties, weights, strata and offset is certified and its objective is the package's", {
  d <- cox_twin_sim(300, 40, 20261504L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                   strata = d$strata)
  expect_s3_class(fit, "sparsenal_cox")
  expect_true(all(fit$certified))
  expect_true(all(fit$kkt <= 1e-6))
  expect_true(all(fit$local_gap <= 1e-6))
  expect_equal(fit$diagnostics$curvature_mismatch, 0L)
  expect_equal(fit$tau, 0.15)
  expect_true(all(fit$beta[, 1] == 0))
  sd <- cox_twin_std(d)
  Bs <- fit$beta * sd$s
  ev <- sparsenal:::cox_eval_cpp(sd$xs, d$time, d$status, sd$wn, sd$sid, d$off, Bs)
  F <- ev$value + fit$lambda * colSums(twin_rho(Bs, 0.15))
  expect_equal(fit$objective, F, tolerance = 1e-12)
  # the head: zero is coordinate-wise optimal on the true loss at lambda_max
  # and not below it (grid over b in the descent direction)
  L0 <- ev$value[1]
  bgrid <- exp(seq(log(1e-4), log(5), length.out = 300))
  best <- 0
  for (j in seq_len(40)) {
    sgn <- -sign(ev$grad[j, 1])
    vals <- sparsenal:::cox_eval_cpp(sd$xs, d$time, d$status, sd$wn, sd$sid, d$off,
                                     outer(replace(numeric(40), j, 1), sgn * bgrid))$value
    best <- max(best, max((L0 - vals) / twin_rho(bgrid, 0.15)))
  }
  expect_lte(best, fit$lambda_max * (1 + 1e-6))
  expect_gte(best, fit$lambda_max * (1 - 1e-3))
})

test_that("with n > p, screening off gives the same fits; penalty.factor and an unpenalized column", {
  # On n > p designs the screened and unscreened paths reach the same points.
  # With p > n they can differ (a nonconvex objective, and the inner solves see
  # different working sets), so no equality is asserted there. The active-set
  # solver always screens, so both paths are those of the driver.
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")
  d <- cox_twin_sim(250, 60, 20261505L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  f1 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                  strata = d$strata, nlambda = 30)
  f2 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                  strata = d$strata, lambda = f1$lambda, control = list(sieve = FALSE))
  expect_true(all(f2$certified))
  expect_lt(max(abs(f1$objective - f2$objective) / f1$objective), 1e-8)
  pf <- c(0, rep(1, 59))
  f3 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", penalty.factor = pf, weights = d$w,
                  offset = d$off, strata = d$strata, nlambda = 30)
  expect_true(all(f3$certified))
  expect_true(all(f3$beta[1, ] != 0))
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", penalty.factor = c(Inf, rep(1, 59))),
               "finite")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = -1), "tau > 0")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", control = list(glm_method = "direct")), "coordinate descent")
})

test_that("twin.b with a large tau approaches the Cox lasso", {
  # rho(b) = 2 b / tau - b^2 / tau^2 near zero, so lambda rho -> lasso with
  # weight 2 lambda / tau as tau grows
  d <- cox_twin_sim(300, 20, 20261506L, ties = TRUE)
  tau <- 1e3
  fl <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "lasso", nlambda = 15)
  ft <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = tau, lambda = fl$lambda * tau / 2)
  expect_true(all(ft$certified))
  expect_lt(max(abs(ft$beta - fl$beta)), 5e-3)
})

# the package certificate at a given point, without solver steps
cox_twin_cert_at <- function(d, lam, xs, tau = 0.15) {
  n <- nrow(d$x); wn <- d$w * n / sum(d$w)
  r <- suppressWarnings(sparsenal:::cox_path_cpp(d$x, 0:(ncol(d$x) - 1L), integer(0), TRUE, d$time, d$status, wn,
        as.integer(factor(d$strata)) - 1L, d$off, lam, 1L, 1e-2, 3L, 3, rep(1, ncol(d$x)), 1e-6, max_irls = 0L,
        fdev = 0, devmax = 2, gid = integer(0), gw = numeric(0), twin_variant = 1L, tau = tau,
        x_start_ = matrix(xs, ncol = 1)))
  list(cert = as.logical(r$certified), kkt = r$kkt)
}

test_that("the certificate accepts a certified point and rejects perturbations of it", {
  d <- cox_twin_sim(300, 40, 20261510L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                   strata = d$strata)
  sd <- cox_twin_std(d)
  l <- which(fit$df >= 5)[3]
  x <- fit$beta[, l] * sd$s; lam <- fit$lambda[l]
  nz <- which(x != 0); z <- which(x == 0)
  j <- nz[which.max(abs(x[nz]))]; js <- nz[which.min(abs(x[nz]))]
  expect_true(cox_twin_cert_at(d, lam, x)$cert)
  for (xp in list(replace(x, j, x[j] + 1e-3), replace(x, js, x[js] * 1.01), replace(x, js, 0),
                  replace(x, j, 0), replace(x, z[1], 1e-3)))
    expect_false(cox_twin_cert_at(d, lam, xp)$cert)
})

test_that("with one predictor only the global minimizer is certified", {
  d <- cox_twin_sim(300, 6, 20261511L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  d$x <- d$x[, 1, drop = FALSE]
  sd <- cox_twin_std(d)
  Fb <- function(b, lam) sparsenal:::cox_eval_cpp(sd$xs, d$time, d$status, sd$wn, sd$sid, d$off,
                                                  matrix(b, 1))$value + lam * twin_rho(b, 0.15)
  ncert <- 0L
  for (lam in c(0.01, 0.02, 0.04)) {
    bg <- seq(-1.5, 1.5, by = 0.005); bg <- bg[bg != 0]
    fg <- vapply(bg, Fb, 0, lam = lam)
    # stationary points of F on the grid: sign changes of the slope, refined
    dF <- function(b) (Fb(b + 1e-7, lam) - Fb(b - 1e-7, lam)) / 2e-7
    dg <- vapply(bg, dF, 0)
    roots <- 0
    for (k in which(diff(sign(dg)) != 0 & head(bg, -1) * tail(bg, -1) > 0))
      roots <- c(roots, uniroot(dF, bg[k + 0:1], tol = 1e-14)$root)
    Fr <- vapply(roots, Fb, 0, lam = lam)
    glob <- which.min(Fr)
    for (i in seq_along(roots)) {
      cc <- cox_twin_cert_at(d, lam, roots[i])$cert
      if (i == glob) expect_true(cc) else expect_false(cc)
      ncert <- ncert + cc
    }
  }
  expect_equal(ncert, 3L)
})

test_that("a default n > p path reaches every point (a stationary point whose gap alone fails does not end it)", {
  # n 1000, p 100, 763 events: without the repair the path ended at point 95,
  # a stationary point (residual 3e-13) whose local gap was 1e-5
  d <- cox_twin_sim(1000, 100, 20261186L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                   strata = d$strata)
  expect_equal(length(fit$lambda), 100L)
  expect_true(all(fit$kkt <= 1e-6))
  expect_true(all(fit$certified))
})

test_that("a saturating p > n default path stops with the saturation explanation", {
  skip_on_cran()
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # n 150, p 120, 113 events: below some lambda the objective has no minimizer
  d <- cox_twin_sim(150, 120, 20261123L, ties = TRUE, weights = TRUE, strata = 3L, offset = TRUE)
  expect_warning(fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w,
                                  offset = d$off, strata = d$strata), "separating direction")
  L <- length(fit$lambda)
  expect_lt(L, 100L)
  expect_false(fit$certified[L])
  expect_true(fit$diagnostics$saturated[L])
  expect_true(all(fit$certified[seq_len(L - 1)] | !fit$diagnostics$saturated[seq_len(L - 1)]))
})

test_that("an activation move that is not kept restores the point of the path without moves", {
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # n 300, p 60, 215 events: the first move attempted (point 26) is not kept
  # when the support polish is off (with it, the re-solve from the
  # moved point is polished to a certified point 2.2e-4 lower and kept)
  d <- cox_twin_sim(300, 60, 20261750L)
  pol <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b")
  expect_true(pol$diagnostics$polished[26])
  expect_false(any(pol$diagnostics$activation_restored))
  withr::local_envvar(SPARSENAL_NO_COX_TWIN_POLISH = "1")
  # (one point of this path is stationary with a local gap just above tol,
  # with and without the repair, hence suppressWarnings)
  on <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b"))
  withr::local_envvar(SPARSENAL_NO_COX_TWIN_ACTIVATION = "1")
  off <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b"))
  expect_equal(length(on$lambda), 100L)
  expect_true(all(on$kkt <= 1e-6))
  k <- which(on$diagnostics$activation_restored)[1]
  expect_false(is.na(k))
  # no move was kept before the restored point, so the path up to and
  # including it is the path without moves
  expect_equal(on$beta[, seq_len(k), drop = FALSE], off$beta[, seq_len(k), drop = FALSE], tolerance = 1e-12)
})

test_that("a coefficient approaching tau from below does not leave gap-only points", {
  skip_on_cran()
  # n 1000, p 300, 159 events: without it, 13 of the last 15 points
  # were stationary (residual about 6e-13) with local gaps 1.2e-6 to 6.2e-5
  set.seed(20262018L)
  n <- 1000; p <- 300
  z <- matrix(rnorm(n * p), n, p); x <- z
  for (j in 2:p) x[, j] <- 0.5 * x[, j - 1] + sqrt(0.75) * z[, j]
  tt <- rexp(n, exp(drop(x %*% c(0.3, -0.3, rep(0, p - 2))))); cc <- rexp(n, 5)
  time <- ceiling(pmin(tt, cc) * 4) / 4 + 0.25; status <- as.numeric(tt <= cc)
  w <- runif(n, 0.5, 1.5); strata <- sample(1:2, n, TRUE)
  fit <- sparsenal(x, survival::Surv(time, status), family = "cox", ties = "breslow", penalty = "twin.b", weights = w,
                   strata = strata)
  expect_equal(length(fit$lambda), 100L)
  expect_true(all(fit$certified))
})

test_that("the activation gate counts events with positive weight", {
  d <- cox_twin_sim(300, 60, 20261512L)
  ev <- which(d$status == 1)
  w <- rep(1, 300)
  f1 <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = w, nlambda = 5))
  expect_true(f1$diagnostics$activation_gate)
  w[ev[-(1:50)]] <- 0          # 50 events with positive weight, p = 60
  f2 <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = w, nlambda = 5))
  expect_false(f2$diagnostics$activation_gate)
})

test_that("twin.a is refused for the Cox model", {
  d <- cox_twin_sim(100, 10, 20261507L)
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.a"), "not 'twin.a'")
})

test_that("coef, predict, print, plot, cross-validation and capabilities for Cox TWIN", {
  d <- cox_twin_sim(200, 30, 20261508L, weights = TRUE, offset = TRUE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off, nlambda = 20)
  expect_equal(dim(coef(fit)), c(30L, length(fit$lambda)))
  eta <- predict(fit, d$x, newoffset = d$off)
  expect_equal(eta, d$x %*% fit$beta + d$off, ignore_attr = TRUE)
  expect_output(print(fit), "twin.b \\(tau = 0.15\\)")
  skip_if_not_installed("ggplot2")
  expect_s3_class(plot(fit), "ggplot")
  set.seed(20261509L)
  cvd <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", weights = d$w, offset = d$off,
                      nlambda = 20, nfolds = 5)
  expect_s3_class(cvd, "cv.sparsenal_cox")
  expect_true(all(is.finite(cvd$cvm)))
  cvc <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.3, weights = d$w,
                      offset = d$off, nlambda = 20, foldid = cvd$foldid, type.measure = "C")
  expect_equal(cvc$sparsenal.fit$tau, 0.3)
  expect_true(all(cvc$cvm > 0.4, na.rm = TRUE))
  expect_output(print(cvc), "twin.b")
  cc <- sparsenal_capabilities(family = "cox", penalty = c("twin.a", "twin.b"), engine = "cpp", design = "dense")
  expect_equal(cc$fit, c(FALSE, TRUE))
  expect_true(cc$cv[2] && cc$predict[2] && cc$residual_type[2] == "stationarity")
})

# survival::pbc, complete cases of the 312 trial patients (n 276, p 20, 111
# deaths), the data of the Cox article
cox_pbc <- function() {
  d <- survival::pbc[1:312, ]; d <- d[complete.cases(d), ]
  x <- with(d, cbind(as.numeric(trt == 1), age, as.numeric(sex == "m"), ascites, hepato, spiders,
                     as.numeric(edema == 0.5), as.numeric(edema == 1), log(bili), log(chol), albumin,
                     log(copper), log(alk.phos), log(ast), log(trig), platelet, log(protime),
                     as.numeric(stage == 2), as.numeric(stage == 3), as.numeric(stage == 4)))
  list(x = x, y = survival::Surv(d$time, d$status == 2))
}

test_that("a first-order stationary point with a profitable jump is repaired (pbc, tau 0.15 and 0.25)", {
  # At point 19 of the default tau = 0.15 path albumin's jump lowers
  # the objective, while the step of the solve also jumped ascites, which the
  # true loss rejects; the path ended there with residual 9.4e-2
  d <- cox_pbc()
  # the active-set solver needs no repair there
  direct <- lapply(c(0.15, 0.25), function(tau) sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = tau))
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")
  for (tau in c(0.15, 0.25)) {
    on <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = tau)
    expect_equal(length(on$lambda), 100L)
    expect_true(all(on$certified))
    expect_gte(on$diagnostics$jump_moves, 1L)
    withr::with_envvar(c(SPARSENAL_NO_COX_TWIN_JUMP = "1"), {
      off <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = tau))
    })
    L <- length(off$lambda)
    expect_lt(L, 100L)
    expect_false(off$certified[L])
    expect_equal(off$diagnostics$jump_moves, 0L)
    # the repair changes nothing before the point it repairs
    expect_identical(on$beta[, seq_len(L - 1)], off$beta[, seq_len(L - 1)])
    expect_lt(on$objective[L], off$objective[L])
    new <- direct[[if (tau == 0.15) 1 else 2]]
    expect_equal(length(new$lambda), 100L)
    expect_true(all(new$certified))
    expect_equal(new$lambda, on$lambda)
    expect_lt(max(new$objective / on$objective), 1.02)
  }
  set.seed(20261562L)
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", nfolds = 5)
  expect_equal(sum(cv$fold_uncertified), 0L)
})

test_that("a solve that stops short of first-order stationarity is polished (pbc, tau 1)", {
  skip_on_cran()
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # At point 2 of the default tau = 1 path the subproblem kept
  # proposing log bilirubin's jump from 1.63 to 0, which the partial
  # likelihood rejects; the solve never became first-order stationary and the
  # path ended there with residual 0.15
  d <- cox_pbc()
  on <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 1)
  expect_equal(length(on$lambda), 100L)
  expect_true(all(on$certified))
  expect_true(any(on$diagnostics$polished))
  expect_lt(on$kkt[2], 1e-8)
  withr::with_envvar(c(SPARSENAL_NO_COX_TWIN_POLISH = "1"), {
    off <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 1))
  })
  expect_equal(length(off$lambda), 2L)
  expect_false(off$certified[2])
  expect_false(any(off$diagnostics$polished))
  expect_identical(on$beta[, 1], off$beta[, 1])
  # the polish is a descent step from the point the solve returned
  expect_lt(on$objective[2], off$objective[2])
  # one-dimensional optimum of the true objective along log bilirubin
  sx <- on$beta[9, 2] * sqrt(mean((d$x[, 9] - mean(d$x[, 9]))^2))
  expect_equal(unname(sx), 1.629591, tolerance = 1e-6)
  # a path where the solves reach first-order stationarity is unchanged
  p15 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.15)
  withr::with_envvar(c(SPARSENAL_NO_COX_TWIN_POLISH = "1"), {
    q15 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.15)
  })
  expect_false(any(p15$diagnostics$polished))
  expect_identical(p15$beta, q15$beta)
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 1, nfolds = 5,
                     foldid = rep_len(1:5, nrow(d$x)))
  expect_equal(length(cv$lambda), 100L)
  expect_lte(sum(cv$fold_uncertified), 2L)
})

test_that("the polish sets a coefficient whose optimum is the kink at zero to exactly zero", {
  skip_on_cran()
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # Inside its sign region such a coefficient decayed
  # to 1e-13 and a certified point reported it as selected (pbc, tau 0.15,
  # one outer step from the given standardized starts: 10 and 3 such
  # coefficients, reported df 18 and 9)
  d <- cox_pbc()
  s <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  starts <- list(
    list(lam = 0.0035797750408238199, df = 8L,
         st = c(0, 0, 1.27023325022310019, 0, 0, -0.26933105732314289, 0, 0, 0, 0.10454763751477003, 0, 0,
                -0.25566347781568766, 0, 0, -0.45045533962547779, 0, 0, 0, 0)),
    list(lam = 0.0068656872852750567, df = 6L,
         st = c(0, 0, 0, 0, 0, 0, 0, 0, 0.012599285098258407, -1.049461840884760022, 0, -0.010670713637955487,
                0, 0, 0, 0, 0, 0, 0, 0)))
  for (a in starts) {
    r <- sparsenal:::.sparsenal_cox(d$x, d$y, ties = "breslow", lambda = a$lam, penalty = "twin.b", tau = 0.15,
                                    control = list(max_irls = 1L), .x_start = matrix(a$st, 20, 1))
    b <- r$beta[, 1] * s
    expect_true(r$certified)
    expect_true(r$diagnostics$polished)
    expect_false(any(b != 0 & abs(b) < 1e-10))
    expect_equal(sum(b != 0), a$df)
  }
  # the uncertified end point of a p > n default path (n 150, p 300, 110
  # events, tau 0.5) had coefficients of 4e-17 and 1e-14 after the polish
  d3 <- cox_twin_sim(150, 300, 20261403L, ties = TRUE, weights = TRUE, strata = 2L, offset = TRUE)
  f <- suppressWarnings(sparsenal(d3$x, d3$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.5, weights = d3$w,
                                  offset = d3$off, strata = d3$strata))
  L <- length(f$lambda)
  expect_true(f$diagnostics$polished[L])
  B <- as.matrix(f$beta)
  expect_false(any(B != 0 & abs(B) < 1e-10))
})

test_that("a polished re-solve that is not kept is reported as restored, not as polished", {
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # N 200, p 20, tau 0.5; at point 2 the activation
  # move's re-solve is polished but not certified, so the point before the
  # move is restored, and the path is the path without the move there
  d <- cox_twin_sim(200, 20, 20261669L)
  on <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.5)
  expect_true(on$diagnostics$polish_restored[2])
  expect_true(on$diagnostics$activation_restored[2])
  expect_false(on$diagnostics$polished[2])
  withr::local_envvar(SPARSENAL_NO_COX_TWIN_ACTIVATION = "1")
  off <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "twin.b", tau = 0.5)
  expect_identical(on$beta[, 1:2], off$beta[, 1:2])
  expect_identical(on$objective[1:2], off$objective[1:2])
  expect_false(any(off$diagnostics$polish_restored))
})

test_that("the polish does not set a coefficient to zero while a same-sign value lowers the objective", {
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # Pbc, tau 1, an overshooting Newton step
  # set age and edema_resistant (case 1) and albumin (case 2) to 0 although
  # their same-sign optima lowered F by 9.1e-3, 5.2e-3 and 9.4e-3; the
  # polished F was 1.762 and 1.686 against 1.743 and 1.674 before the zero rule
  d <- cox_pbc()
  cases <- list(
    list(lam = 0.020323050492712571, mi = 2L, st = c(log_bilirubin = -1.44325889437459409, albumin = -0.36277843359857798),
         Fmax = 1.7435, keep = c(2L, 8L)),
    list(lam = 0.0018091886130873951, mi = 1L, st = c(ascites = -1.1447, platelets = 0.0159, stage4 = -0.3001),
         Fmax = 1.6745, keep = 11L))
  nm <- c("treatment", "age", "male", "ascites", "hepatomegaly", "spiders", "edema_untreated", "edema_resistant",
          "log_bilirubin", "log_cholesterol", "albumin", "log_copper", "log_alk_phos", "log_ast",
          "log_triglycerides", "platelets", "log_protime", "stage2", "stage3", "stage4")
  for (a in cases) {
    st <- numeric(20); st[match(names(a$st), nm)] <- a$st
    r <- suppressWarnings(sparsenal:::.sparsenal_cox(d$x, d$y, ties = "breslow", lambda = a$lam, penalty = "twin.b", tau = 1,
                                                     control = list(max_irls = a$mi), .x_start = matrix(st, 20, 1)))
    withr::with_envvar(c(SPARSENAL_NO_COX_TWIN_POLISH = "1"), {
      r0 <- suppressWarnings(sparsenal:::.sparsenal_cox(d$x, d$y, ties = "breslow", lambda = a$lam, penalty = "twin.b", tau = 1,
                                                        control = list(max_irls = a$mi), .x_start = matrix(st, 20, 1)))
    })
    expect_true(r$diagnostics$polished)
    expect_lt(r$objective, a$Fmax)
    expect_lt(r$objective, r0$objective)
    expect_true(all(r$beta[a$keep, 1] != 0))
  }
})
