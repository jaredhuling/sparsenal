# family = "cox": Breslow loss pieces, exact Hessian factor, lasso and
# MCP paths, certificates, invariances, comparators, CV and the R interface.

cox_sim <- function(n, p, seed, ties = FALSE, weights = FALSE, strata = 1L) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n, p)
  eta <- drop(x[, seq_len(min(3, p)), drop = FALSE] %*% c(0.8, -0.6, 0.4)[seq_len(min(3, p))])
  tt <- rexp(n, exp(eta)); cc <- rexp(n, 0.3)
  time <- pmin(tt, cc); status <- as.numeric(tt <= cc)
  if (ties) time <- ceiling(time * 4) / 4 + 0.25
  list(x = x, time = time, status = status, y = survival::Surv(time, status),
       w = if (weights) runif(n, 0.5, 1.5) else rep(1, n),
       strata = if (strata > 1L) sample(seq_len(strata), n, TRUE) else rep(1L, n))
}

# glmnet 5 has an argument for the method for ties.
glmnet_breslow <- function(...) {
  ties <- if ("cox.ties" %in% names(formals(glmnet::glmnet))) list(cox.ties = "breslow")
  suppressWarnings(do.call(glmnet::glmnet, c(list(..., family = "cox", thresh = 1e-14), ties)))
}

# Direct O(n^2) Breslow value and Hessian of l in ORIGINAL order.
cox_direct <- function(eta, time, status, w, strata) {
  n <- length(eta); a <- w * exp(eta); val <- 0; H <- matrix(0, n, n)
  for (s in unique(strata)) for (tk in unique(time[status == 1 & strata == s])) {
    D <- which(time == tk & status == 1 & strata == s); W <- sum(w[D])
    R <- which(time >= tk & strata == s); S <- sum(a[R])
    val <- val + W * log(S) - sum(w[D] * eta[D])
    pk <- numeric(n); pk[R] <- a[R] / S
    H <- H + W * (diag(pk) - tcrossprod(pk))
  }
  list(val = val, H = H)
}

test_that("Cox loss pieces match direct evaluation, coxph and finite differences", {
  for (cfg in list(list(ties = TRUE, weights = TRUE, strata = 1L),
                   list(ties = TRUE, weights = TRUE, strata = 2L),
                   list(ties = FALSE, weights = FALSE, strata = 1L))) {
    d <- cox_sim(40, 3, 20261120L + cfg$strata, cfg$ties, cfg$weights, cfg$strata)
    n <- 40; set.seed(20261124L)
    eta <- rnorm(n, 0, 0.7); u <- rnorm(n)
    pr <- sparsenal:::cox_probe_cpp(eta, d$time, d$status, d$w, as.integer(d$strata), u)
    ref <- cox_direct(eta, d$time, d$status, d$w, d$strata)
    expect_equal(pr$loglik_neg, ref$val, tolerance = 1e-12)
    expect_equal(pr$value, (ref$val - pr$c_sat) / n, tolerance = 1e-12)
    # survival's Breslow log partial likelihood at a fixed linear predictor
    cf <- survival::coxph(d$y ~ offset(eta) + survival::strata(d$strata), weights = d$w, ties = "breslow")
    expect_equal(-cf$loglik[1], ref$val, tolerance = 1e-10)
    # saturated constant: sum over event blocks of W log W
    Wk <- tapply(d$w[d$status == 1], list(d$time[d$status == 1], d$strata[d$status == 1]), sum)
    Wk <- Wk[!is.na(Wk)]
    expect_equal(pr$c_sat, sum(Wk * log(Wk)), tolerance = 1e-12)
    # gradient: central differences of the direct value
    fd <- vapply(seq_len(n), function(i) {
      e1 <- eta; e1[i] <- e1[i] + 1e-5; e2 <- eta; e2[i] <- e2[i] - 1e-5
      (cox_direct(e1, d$time, d$status, d$w, d$strata)$val -
         cox_direct(e2, d$time, d$status, d$w, d$strata)$val) / 2e-5
    }, numeric(1))
    expect_lt(max(abs(pr$grad * n - fd)), 1e-7)
    expect_equal(pr$hess_diag, diag(ref$H), tolerance = 1e-12)
    expect_equal(pr$hvp, drop(ref$H %*% u), tolerance = 1e-12)
    # exact factor: B'(B u) = H u (Bu comes back in sorted order)
    o <- pr$order + 1L
    u2 <- numeric(n); u2[o] <- pr$Bu
    pr2 <- sparsenal:::cox_probe_cpp(eta, d$time, d$status, d$w, as.integer(d$strata), u2)
    expect_equal(pr2$Btu, drop(ref$H %*% u), tolerance = 1e-10)
    # B'r = grad l solved exactly
    expect_lt(max(abs(pr$solve_resid)), 1e-12 * max(1, max(abs(pr$grad * n))))
    # the gradient sums to zero within each stratum
    expect_lt(max(abs(tapply(pr$grad, d$strata, sum))), 1e-14)
  }
})

cox_objective <- function(fit, x, d, l, w = d$w, offset = rep(0, nrow(x)), strata = d$strata) {
  b <- fit_beta <- fit$beta[, l]
  eta <- drop(x %*% b) + offset
  pr <- sparsenal:::cox_probe_cpp(eta, d$time, d$status, w * nrow(x) / sum(w),
                                  as.integer(factor(strata)), rep(0, nrow(x)))
  pr$value
}

test_that("Cox lasso path is certified and matches glmnet at matched precision", {
  skip_if_not_installed("glmnet")
  for (cfg in list(list(ties = TRUE, weights = TRUE, std = TRUE),
                   list(ties = FALSE, weights = FALSE, std = FALSE))) {
    d <- cox_sim(150, 12, 20261125L, cfg$ties, cfg$weights)
    fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, nlambda = 20,
                     standardize = cfg$std, tol = 1e-8)
    expect_s3_class(fit, "sparsenal_cox")
    expect_true(all(fit$certified))
    expect_true(all(fit$gap <= 1e-8))
    g <- glmnet_breslow(d$x, d$y, weights = d$w, lambda = fit$lambda, standardize = cfg$std)
    bg <- as.matrix(g$beta)
    expect_lt(max(abs(fit$beta - bg)), 1e-5)
    # objective (penalized, on glmnet's scale) at the two solutions
    sx <- if (cfg$std) { ww <- d$w / sum(d$w); m <- colSums(ww * d$x)
      sqrt(colSums(ww * sweep(d$x, 2, m)^2)) } else rep(1, ncol(d$x))
    for (l in unique(c(2L, length(fit$lambda) %/% 2L, length(fit$lambda)))) {
      fs <- cox_objective(fit, d$x, d, l) + fit$lambda[l] * sum(abs(fit$beta[, l]) * sx)
      gl <- list(beta = bg)
      fg <- cox_objective(gl, d$x, d, l) + fit$lambda[l] * sum(abs(bg[, l]) * sx)
      expect_lte(fs, fg + 1e-9 * abs(fg))
    }
  }
})

test_that("Cox lasso with strata and offset matches glmnet", {
  skip_if_not_installed("glmnet")
  d <- cox_sim(160, 8, 20261126L, ties = TRUE, weights = TRUE, strata = 3L)
  set.seed(20261127L); off <- rnorm(160, 0, 0.3)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, offset = off, strata = d$strata,
                   nlambda = 15, tol = 1e-8)
  expect_true(all(fit$certified))
  ww <- d$w / sum(d$w); sx <- sqrt(colSums(ww * sweep(d$x, 2, colSums(ww * d$x))^2))
  g <- glmnet_breslow(d$x, glmnet::stratifySurv(d$y, d$strata), weights = d$w, offset = off, lambda = fit$lambda)
  # glmnet's stratified fit (its R cox.path) stops at a relative KKT residual
  # near 1e-4 even at thresh 1e-14, so the objective decides: sparsenal's is
  # never higher, and the coefficients agree to that accuracy
  bg <- as.matrix(g$beta)
  expect_lt(max(abs(fit$beta - bg)), 1e-3)
  for (l in seq_along(fit$lambda)) {
    fs <- cox_objective(fit, d$x, d, l, offset = off) + fit$lambda[l] * sum(abs(fit$beta[, l]) * sx)
    fg <- cox_objective(list(beta = bg), d$x, d, l, offset = off) + fit$lambda[l] * sum(abs(bg[, l]) * sx)
    expect_lte(fs, fg + 1e-12 * abs(fg))
  }
  # an offset constant within each stratum changes nothing
  fit2 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, offset = off + 2 * d$strata,
                    strata = d$strata, lambda = fit$lambda, tol = 1e-8)
  expect_lt(max(abs(fit2$beta - fit$beta)), 1e-7)
})

test_that("Cox fit is invariant to row order, weight scale and stratum labels", {
  d <- cox_sim(120, 6, 20261128L, ties = TRUE, weights = TRUE, strata = 2L)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, nlambda = 10,
                   tol = 1e-9)
  set.seed(20261129L); o <- sample(120)
  f2 <- sparsenal(d$x[o, ], d$y[o], family = "cox", ties = "breslow", weights = 3 * d$w[o],
                  strata = c("a", "b")[d$strata[o]], lambda = fit$lambda, tol = 1e-9)
  expect_lt(max(abs(f2$beta - fit$beta)), 1e-7)
})

test_that("Cox unpenalized limit matches coxph", {
  d <- cox_sim(200, 4, 20261130L, ties = TRUE, weights = TRUE)
  cf <- survival::coxph(d$y ~ d$x, weights = d$w, ties = "breslow",
                        control = survival::coxph.control(eps = 1e-11, iter.max = 50))
  # penalty.factor 0 on every column but one: the head fit is the unpenalized
  # fit on those columns, and at lambda = 0 the whole fit is coxph's
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, lambda = c(1e-3, 0), tol = 1e-10)
  expect_lt(max(abs(fit$beta[, 2] - coef(cf)) / abs(coef(cf))), 1e-6)
  f0 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, penalty.factor = c(0, 0, 0, 1),
                  nlambda = 5, tol = 1e-9)
  cf3 <- survival::coxph(d$y ~ d$x[, 1:3], weights = d$w, ties = "breslow",
                         control = survival::coxph.control(eps = 1e-11, iter.max = 50))
  expect_lt(max(abs(f0$beta[1:3, 1] - coef(cf3)) / abs(coef(cf3))), 1e-6)
  expect_equal(f0$beta[4, 1], 0)
})

test_that("Cox MCP path passes its residual and local gap; objective vs ncvsurv", {
  d <- cox_sim(200, 15, 20261131L, ties = FALSE)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "mcp", nlambda = 15, tol = 1e-8)
  expect_true(all(fit$kkt <= 1e-8))
  expect_true(all(fit$local_gap <= 1e-8))
  skip_if_not_installed("ncvreg")
  nc <- ncvreg::ncvsurv(d$x, d$y, penalty = "MCP", gamma = 3, lambda = fit$lambda, eps = 1e-10,
                        max.iter = 1e5)
  # ncvsurv standardizes internally with sd on 1/n; compare objectives on the
  # standardized scale: L + sum MCP(|b_j s_j|)
  s <- sqrt(colMeans(sweep(d$x, 2, colMeans(d$x))^2))
  mcp <- function(b, l) sum(ifelse(abs(b) <= 3 * l, l * abs(b) - b^2 / 6, 1.5 * l^2))
  for (l in unique(c(2L, min(ncol(nc$beta), length(fit$lambda)) %/% 2L,
                     min(ncol(nc$beta), length(fit$lambda))))) {
    bn <- nc$beta[, l]
    Ln <- cox_objective(list(beta = cbind(bn)), d$x, d, 1)
    Ls <- cox_objective(fit, d$x, d, l)
    Fn <- Ln + mcp(bn * s, fit$lambda[l]); Fs <- Ls + mcp(fit$beta[, l] * s, fit$lambda[l])
    # nonconvex: the objectives, not the coefficients, are compared
    expect_lt(Fs, Fn + 1e-6 * abs(Fn))
  }
})

test_that("diagonal Hessian model reaches the same solution with more outer steps", {
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the linear-predictor driver
  d <- cox_sim(300, 20, 20261132L, ties = TRUE, weights = TRUE)
  fe <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, nlambda = 10, tol = 1e-8)
  withr::with_envvar(c(SPARSENAL_NO_COX_EXACT_HESSIAN = "1"), {
    fd <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, lambda = fe$lambda, tol = 1e-8)
  })
  expect_identical(fe$hessian, "exact"); expect_identical(fd$hessian, "diagonal")
  expect_true(all(fd$certified))
  expect_lt(max(abs(fd$objective - fe$objective) / fe$objective), 1e-8)
  expect_gte(sum(fd$npasses), sum(fe$npasses))
})

test_that("Cox direct (SSNAL) inner route agrees with coordinate descent", {
  d <- cox_sim(100, 150, 20261133L)
  f1 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", nlambda = 10, tol = 1e-8)
  f2 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", nlambda = 10, tol = 1e-8, control = list(glm_method = "direct"),
                  lambda = f1$lambda)
  expect_true(all(f2$certified))
  expect_lt(max(abs(f1$objective - f2$objective) / f1$objective), 1e-7)
})

test_that("Cox predict, coef and print follow the glmnet conventions", {
  d <- cox_sim(80, 5, 20261134L)
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", nlambda = 8)
  cf <- coef(fit, s = fit$lambda[4])
  expect_equal(dim(cf), c(5L, 1L))
  lp <- predict(fit, d$x[1:3, ], s = fit$lambda[4])
  expect_equal(drop(lp), drop(d$x[1:3, ] %*% cf))
  expect_equal(predict(fit, d$x[1:3, ], s = fit$lambda[4], type = "response"), exp(lp))
  expect_length(predict(fit, type = "nonzero"), length(fit$lambda))
  expect_output(print(fit), "family = cox")
  # two-column matrix response
  f2 <- sparsenal(d$x, cbind(time = d$time, status = d$status), family = "cox", ties = "breslow", lambda = fit$lambda)
  expect_equal(f2$beta, fit$beta)
})

test_that("Cox input errors are explicit", {
  d <- cox_sim(50, 3, 20261135L)
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "exact"), "breslow")
  expect_error(sparsenal(Matrix::Matrix(d$x, sparse = TRUE), d$y, family = "cox", ties = "breslow"), "dense x")
  expect_error(sparsenal(d$x, survival::Surv(rep(0, 50), d$time + 1, d$status), family = "cox", ties = "breslow"),
               "right-censored")
  expect_error(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "ssl"), "lasso")
  # `groups` with the lasso is the group lasso
  expect_equal(sparsenal(d$x, d$y, family = "cox", ties = "breslow", groups = rep(1, 3), nlambda = 5)$beta,
               sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "group", groups = rep(1, 3), nlambda = 5)$beta)
})

test_that("Cox cross-validation measures match a direct evaluation", {
  d <- cox_sim(150, 8, 20261136L, ties = TRUE, weights = TRUE)
  set.seed(20261137L); foldid <- sample(rep(1:5, length.out = 150))
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, foldid = foldid, nlambda = 10)
  expect_s3_class(cv, "cv.sparsenal_cox")
  lam <- cv$lambda
  dev <- function(eta, idx) {
    pr <- sparsenal:::cox_probe_cpp(eta, d$time[idx], d$status[idx], d$w[idx],
                                    rep(0L, length(idx)), rep(0, length(idx)))
    2 * (pr$loglik_neg - pr$c_sat)
  }
  raw <- matrix(NA, 5, length(lam)); fw <- numeric(5)
  for (k in 1:5) {
    tr <- foldid != k
    fk <- sparsenal(d$x[tr, ], d$y[tr], family = "cox", ties = "breslow", weights = d$w[tr], lambda = lam)
    E <- d$x %*% fk$beta
    for (j in seq_along(lam)) raw[k, j] <- dev(E[, j], seq_len(150)) - dev(E[tr, j], which(tr))
    fw[k] <- sum(d$w[!tr])
  }
  expect_equal(cv$cvm, colSums(raw) / sum(fw), tolerance = 1e-8)
  cvC <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, foldid = foldid, nlambda = 10,
                      type.measure = "C")
  expect_true(all(cvC$cvm[-1] > 0.5))
  expect_identical(cvC$lambda.min, cvC$lambda[which.max(cvC$cvm)])
  cvL <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, foldid = foldid, nlambda = 10,
                      type.measure = "deviance.lp")
  expect_true(all(is.finite(cvL$cvm)))
  # status-balanced folds
  set.seed(20261138L)
  f <- sparsenal:::.cox_folds(d$status, 5L)
  expect_lte(diff(range(table(f[d$status == 1]))), 1L)
  expect_output(print(cv), "Verweij")
})

# ---- numerical stability, review fixes, speed switches ----

# Stable direct Breslow value and gradient of l (log-sum-exp per risk set).
cox_direct_stable <- function(eta, time, status, w, strata) {
  n <- length(eta); val <- 0; g <- numeric(n)
  for (s in unique(strata)) for (tk in unique(time[status == 1 & strata == s])) {
    D <- which(time == tk & status == 1 & strata == s); W <- sum(w[D])
    R <- which(time >= tk & strata == s & w > 0); m <- max(eta[R])
    S <- sum(w[R] * exp(eta[R] - m))
    val <- val + W * (log(S) + m) - sum(w[D] * eta[D])
    g[R] <- g[R] + W * w[R] * exp(eta[R] - m) / S
    g[D] <- g[D] - w[D]
  }
  list(val = val, grad = g)
}

test_that("Cox loss is stable when a late risk set lies far below the stratum maximum", {
  set.seed(20261201L)
  n <- 60; p <- 5
  x <- matrix(rnorm(n * p), n, p)
  time <- rexp(n); status <- rbinom(n, 1, 0.7)
  off <- ifelse(rank(time) > 30, -800, 0)
  eta <- off + drop(x %*% c(0.5, -0.3, 0, 0, 0))
  pr <- sparsenal:::cox_probe_cpp(eta, time, status, rep(1, n), rep(0L, n), rnorm(n))
  ref <- cox_direct_stable(eta, time, status, rep(1, n), rep(1L, n))
  expect_true(is.finite(pr$value))
  expect_equal(pr$loglik_neg, ref$val, tolerance = 1e-12)
  expect_lt(max(abs(pr$grad * n - ref$grad)), 1e-10)
  # the fit certifies, and its solution satisfies the lasso optimality
  # conditions under the independent stable evaluation
  # (default tol: at tol 1e-8 the duality gap cannot certify the smallest
  # lambda of the default grid, a limit of the gap at tiny lambda)
  fit <- sparsenal(x, cbind(time, status), family = "cox", ties = "breslow", offset = off, nlambda = 6)
  expect_true(all(fit$certified))
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  for (l in seq_along(fit$lambda)) {
    b <- fit$beta[, l]
    gr <- cox_direct_stable(off + drop(x %*% b), time, status, rep(1, n), rep(1L, n))$grad / n
    gs <- drop(crossprod(sweep(x, 2, colMeans(x)), gr)) / s     # gradient in standardized coordinates
    lam <- fit$lambda[l]; nz <- b != 0
    if (any(!nz)) expect_lt(max(abs(gs[!nz])), lam + 1e-7)
    if (any(nz)) expect_lt(max(abs(gs[nz] + lam * sign(b[nz]))), 1e-7)
  }
  # an unpenalized fit with the same offsets matches coxph
  cf <- survival::coxph(survival::Surv(time, status) ~ x + offset(off), ties = "breslow",
                        control = survival::coxph.control(eps = 1e-11, iter.max = 50))
  if (all(is.finite(coef(cf)))) {
    f0 <- sparsenal(x, cbind(time, status), family = "cox", ties = "breslow", offset = off, lambda = c(1e-3, 0),
                    tol = 1e-10)
    expect_lt(max(abs(f0$beta[, 2] - coef(cf)) / pmax(abs(coef(cf)), 1e-3)), 1e-5)
  }
})

test_that("Cox deviance and null deviance are on the user's weight scale", {
  d <- cox_sim(150, 6, 20261202L, ties = TRUE, weights = TRUE)
  w <- 2.5 * d$w
  fit <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = w, nlambda = 8, tol = 1e-9)
  Wk <- tapply(w[d$status == 1], d$time[d$status == 1], sum)
  csat <- sum(Wk * log(Wk))
  c0 <- survival::coxph(d$y ~ 1, weights = w, ties = "breslow")
  expect_equal(fit$nulldev, 2 * (-c0$loglik[1] - csat), tolerance = 1e-10)
  for (l in c(3L, length(fit$lambda))) {
    eta <- drop(d$x %*% fit$beta[, l])
    cl <- survival::coxph(d$y ~ offset(eta), weights = w, ties = "breslow")
    expect_equal(fit$deviance[l], 2 * (-cl$loglik[1] - csat), tolerance = 1e-10)
  }
  expect_equal(fit$dev.ratio, 1 - fit$deviance / fit$nulldev)
  # the scale of the weights changes the deviances proportionally, not dev.ratio
  f2 <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, lambda = fit$lambda, tol = 1e-9)
  expect_equal(f2$dev.ratio, fit$dev.ratio, tolerance = 1e-8)
  # 2 (l - c_sat) is homogeneous of degree one in the weights
  expect_equal(fit$nulldev, 2.5 * f2$nulldev, tolerance = 1e-12)
  expect_equal(fit$deviance, 2.5 * f2$deviance, tolerance = 1e-7)
})

test_that("lambda_max = 0 gives an informative error", {
  n <- 12; set.seed(20261203L)
  x <- matrix(rnorm(n * 2), n, 2)
  time <- seq_len(n); status <- c(rep(0, n - 1), 1)   # the only event is the last subject
  expect_error(sparsenal(x, cbind(time, status), family = "cox", ties = "breslow"), "no information")
})

test_that("Cox CV records uncertified fold points and balances events within strata", {
  d <- cox_sim(160, 6, 20261204L, ties = TRUE, weights = TRUE, strata = 3L)
  cv <- cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, nfolds = 4,
                     nlambda = 8)
  expect_length(cv$fold_uncertified, 4L)
  expect_true(is.integer(cv$fold_uncertified) && all(cv$fold_uncertified >= 0L))
  expect_true(all(cv$fold_points > 0L))
  # real uncertified fold points: tol 1e-11 at lambda 1e-9 (the gap limit at
  # tiny lambda); the counts must see them and print reports them
  cvu <- suppressWarnings(cv.sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w,
                                       lambda = c(0.1, 0.01, 1e-6, 1e-9), tol = 1e-11, nfolds = 3))
  expect_gt(sum(cvu$fold_uncertified), 0L)
  expect_identical(cvu$fold_points, rep(4L, 3L))
  expect_output(print(cvu), sprintf("%d of 12 fold path points", sum(cvu$fold_uncertified)))
  set.seed(20261205L)
  f <- sparsenal:::.cox_folds(d$status, 4L, d$strata)
  for (s in unique(d$strata)) {
    ev <- f[d$status == 1 & d$strata == s]
    expect_lte(diff(range(tabulate(ev, 4L))), 1L)
  }
  # a fold fit on index rows equals the fit on the copied rows
  tr <- which(cv$foldid != 1)
  fa <- sparsenal:::.sparsenal_cox(d$x, cbind(time = d$time[tr], status = d$status[tr]),
                                   weights = d$w[tr], strata = d$strata[tr], lambda = cv$lambda,
                                   .rows = tr, ties = "breslow")
  fb <- sparsenal(d$x[tr, ], d$y[tr], family = "cox", ties = "breslow", weights = d$w[tr], strata = d$strata[tr],
                  lambda = cv$lambda)
  expect_identical(fa$beta, fb$beta)
})

test_that("cv.sparsenal Cox C index with strata works without survival attached", {
  code <- paste(
    "suppressPackageStartupMessages(library(sparsenal))",
    "stopifnot(!'package:survival' %in% search())",
    "set.seed(20261206L); n <- 90; x <- matrix(rnorm(n * 3), n, 3)",
    "time <- rexp(n, exp(x[, 1])); status <- rbinom(n, 1, 0.8); st <- rep(1:2, length.out = n)",
    "cv <- cv.sparsenal(x, cbind(time, status), family = 'cox', type.measure = 'C', strata = st, nfolds = 3, nlambda = 5)",
    "stopifnot(all(is.finite(cv$cvm[-1])))",
    "cat('CINDEX_OK\\n')", sep = "; ")
  script <- withr::local_tempfile(fileext = ".R")
  writeLines(code, script)
  withr::local_envvar(R_LIBS = paste(.libPaths(), collapse = .Platform$path.sep))
  out <- system2(file.path(R.home("bin"), "Rscript"), c("--vanilla", shQuote(script)), stdout = TRUE, stderr = TRUE)
  expect_true(any(grepl("CINDEX_OK", out)), info = paste(out, collapse = "\n"))
})

test_that("Cox stratified C index equals the formula interface", {
  d <- cox_sim(120, 3, 20261207L, strata = 2L)
  eta <- drop(d$x %*% c(0.5, -0.2, 0.1))
  a <- sparsenal:::.cox_cindex(d$time, d$status, eta, d$w, d$strata)
  y <- survival::Surv(d$time, d$status); sgrp <- d$strata
  b <- survival::concordance(y ~ I(-eta) + survival::strata(sgrp), weights = d$w)$concordance
  expect_equal(a, as.numeric(b), tolerance = 1e-12)
})

test_that("the certificate check never refreezes the curvature of a running solve", {
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the linear-predictor driver
  # MCP (coefficients in the flat region give zero LLA weights) and a lasso
  # with penalty.factor 0: the duality gap refits the unpenalized coordinates,
  # which refreezes the loss; inside a solve it must work on a copy
  set.seed(20261131L); n <- 1200; p <- 40
  x <- matrix(rnorm(n * p), n, p); b <- c(1.5, -1.2, 1, 0.8, -0.6, rep(0, p - 5))
  st <- sample(1:2, n, TRUE)
  tt <- rexp(n, exp(drop(x %*% b) + 0.3 * st)); cc <- rexp(n, 0.3)
  time <- round(pmin(tt, cc), 2) + 0.01; status <- as.numeric(tt <= cc)
  w <- runif(n, 0.5, 1.5); off <- rnorm(n, 0, 0.2)
  y <- cbind(time = time, status = status)
  for (cfg in list(list(pen = "mcp", pf = NULL), list(pen = "lasso", pf = c(0, rep(1, p - 1))))) {
    fa <- sparsenal(x, y, family = "cox", ties = "breslow", weights = w, strata = st, offset = off, penalty = cfg$pen,
                    penalty.factor = cfg$pf, nlambda = 30, lambda.min.ratio = 0.01, tol = 1e-7)
    expect_identical(fa$diagnostics$curvature_mismatch, 0L)
    expect_true(all(fa$certified))
    withr::with_envvar(c(SPARSENAL_NO_COX_CONTINUE = "1", SPARSENAL_NO_COX_CARRY = "1"), {
      fb <- sparsenal(x, y, family = "cox", ties = "breslow", weights = w, strata = st, offset = off, penalty = cfg$pen,
                      penalty.factor = cfg$pf, lambda = fa$lambda, tol = 1e-7)
    })
    expect_identical(fb$diagnostics$curvature_mismatch, 0L)
    expect_lt(max(abs(fa$objective - fb$objective) / abs(fb$objective)), 1e-9)
  }
})

test_that("multi-cliff linear predictors: stable loss, no crash, no false certificate", {
  # zero weight at the suffix maximum and ties across a stratum boundary
  set.seed(20261209L); n <- 40
  time <- c(rep(1:10, 2), rep(1:10, 2)); status <- rep(c(1, 0, 1, 1), 10)
  strata <- rep(1:2, each = 20); w <- runif(n, 0.5, 1.5)
  eta <- rnorm(n); eta[c(3, 25)] <- 2000; w[c(3, 25)] <- 0
  eta[c(7, 30)] <- -1500
  pr <- sparsenal:::cox_probe_cpp(eta, time, status, w, as.integer(strata - 1L), rnorm(n))
  ref <- cox_direct_stable(eta, time, status, w, strata)
  expect_equal(pr$loglik_neg, ref$val, tolerance = 1e-12)
  expect_lt(max(abs(pr$grad * n - ref$grad)), 1e-9 * max(1, max(abs(ref$grad))))
  # alternating +-800 offsets: the exact factor loses rows (gamma underflow);
  # the fit must finish, certify only true stationary points, and say why
  # the others did not pass
  set.seed(20261170L); n <- 300; p <- 10
  x <- matrix(rnorm(n * p), n, p)
  tt <- rexp(n, exp(drop(x %*% c(1, -1, 0.5, rep(0, p - 3))))); cc <- rexp(n, 0.3)
  time <- round(pmin(tt, cc), 2) + 0.01; status <- as.numeric(tt <= cc)
  r <- rank(time, ties.method = "first"); off <- ifelse(r %% 2 == 0, 800, -800)
  run <- function() withCallingHandlers(
    sparsenal(x, cbind(time, status), family = "cox", ties = "breslow", offset = off, nlambda = 15,
              lambda.min.ratio = 0.01),
    warning = function(cnd) {
      expect_match(conditionMessage(cnd), "exp\\(700\\)")
      invokeRestart("muffleWarning")
    })
  # the active-set Newton solver does not use this factor and reaches every point
  newton <- run()
  expect_true(all(newton$certified))
  fit <- withr::with_envvar(c(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1"), run())
  expect_gt(sum(fit$diagnostics$diagonal_steps), 0L)
  # the diagonal model loses the same rows, so each solve ends after one
  # fallback step instead of max_irls = 100
  expect_lt(max(fit$npasses), 20L)
  s <- sqrt(colMeans(sweep(x, 2, colMeans(x))^2))
  for (fit in list(newton, fit)) for (l in which(fit$certified)) {
    b <- fit$beta[, l]
    gr <- cox_direct_stable(off + drop(x %*% b), time, status, rep(1, n), rep(1L, n))$grad / n
    gs <- drop(crossprod(sweep(x, 2, colMeans(x)), gr)) / s
    bs <- b * s; lam <- fit$lambda[l]
    map <- bs - sign(bs - gs) * pmax(abs(bs - gs) - lam, 0)
    expect_lt(sqrt(sum(map^2)) / (1 + sqrt(sum(bs^2)) + sqrt(sum(gs^2))), 1e-6)
  }
})

test_that("Cox speed switches (continuation, curvature carry, work buffer) leave the fit unchanged", {
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the linear-predictor driver
  d <- cox_sim(400, 30, 20261208L, ties = TRUE, weights = TRUE, strata = 2L)
  for (pen in c("lasso", "mcp")) {
    fa <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, penalty = pen,
                    nlambda = 20, tol = 1e-7)
    withr::with_envvar(c(SPARSENAL_NO_COX_CONTINUE = "1", SPARSENAL_NO_COX_CARRY = "1",
                         SPARSENAL_NO_COX_WORKBUF = "1"), {
      fb <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, penalty = pen,
                      lambda = fa$lambda, tol = 1e-7)
    })
    expect_true(all(fa$certified)); expect_true(all(fb$certified))
    expect_lt(max(abs(fa$objective - fb$objective) / abs(fb$objective)), 1e-9)
  }
})

test_that("Cox L4 switches: blocked weighted design is bitwise, covariance cycle keeps the solution", {
  withr::local_envvar(SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the linear-predictor driver
  d <- cox_sim(400, 30, 20261211L, ties = TRUE, weights = TRUE, strata = 2L)
  for (pen in c("lasso", "mcp")) {
    fa <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, penalty = pen,
                    nlambda = 20, tol = 1e-7)
    withr::with_envvar(c(SPARSENAL_NO_COX_WDBLOCK = "1"), {
      fb <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, penalty = pen,
                      lambda = fa$lambda, tol = 1e-7)
    })
    expect_identical(fa$beta, fb$beta)
    expect_identical(fa$npasses, fb$npasses)
    withr::with_envvar(c(SPARSENAL_NO_COX_GRAMCD = "1"), {
      fc <- sparsenal(d$x, d$y, family = "cox", ties = "breslow", weights = d$w, strata = d$strata, penalty = pen,
                      lambda = fa$lambda, tol = 1e-7)
    })
    expect_true(all(fa$certified)); expect_true(all(fc$certified))
    expect_lt(max(abs(fa$objective - fc$objective) / abs(fc$objective)), 1e-9)
    expect_identical(fa$diagnostics$curvature_mismatch, 0L)
  }
})

test_that("fdev applies by default to the convex Cox penalties only, and cv.sparsenal passes it", {
  # On survival::pbc (n 276, p 20, 111 deaths) the default MCP path
  # ended after 5 points (log bilirubin alone past its knot, the fdev rule)
  pb <- survival::pbc[1:312, ]; pb <- pb[complete.cases(pb), ]
  x <- with(pb, cbind(as.numeric(trt == 1), age, as.numeric(sex == "m"), ascites, hepato, spiders,
                      as.numeric(edema == 0.5), as.numeric(edema == 1), log(bili), log(chol), albumin,
                      log(copper), log(alk.phos), log(ast), log(trig), platelet, log(protime),
                      as.numeric(stage == 2), as.numeric(stage == 3), as.numeric(stage == 4)))
  y <- survival::Surv(pb$time, pb$status == 2)
  m <- sparsenal(x, y, family = "cox", ties = "breslow", penalty = "mcp")
  expect_true(all(m$certified))
  m5 <- sparsenal(x, y, family = "cox", ties = "breslow", penalty = "mcp", control = list(fdev = 1e-5))
  expect_gt(length(m$lambda), length(m5$lambda))
  k <- length(m5$lambda)
  expect_identical(m$beta[, seq_len(k)], m5$beta[, seq_len(k)])
  # the lasso keeps the default rule
  expect_identical(sparsenal(x, y, family = "cox", ties = "breslow")$lambda,
                   sparsenal(x, y, family = "cox", ties = "breslow", control = list(fdev = 1e-5))$lambda)
  foldid <- rep_len(1:4, nrow(x))
  cvm <- cv.sparsenal(x, y, family = "cox", ties = "breslow", penalty = "mcp", foldid = foldid)
  expect_equal(length(cvm$lambda), length(m$lambda))
  cv5 <- cv.sparsenal(x, y, family = "cox", ties = "breslow", penalty = "mcp", foldid = foldid, control = list(fdev = 1e-5))
  expect_equal(cv5$lambda, m5$lambda)
  # the folds solve the whole sequence of the full path
  expect_equal(cv5$fold_points, rep(k, 4L))
  expect_true(all(is.finite(cv5$cvm)))
})

test_that("a default p > n MCP path ends at its first saturated point whose residual fails", {
  withr::local_envvar(SPARSENAL_NO_COX_SUPPORT_NEWTON = "1", SPARSENAL_NO_COX_ACTIVE_NEWTON = "1")   # the Newton steps reach these points without the repair
  # Without the fdev rule a saturating default MCP path continued
  # through many uncertified points (n 200, p 2000: 80 of 100)
  d <- cox_sim(80, 200, 20261581L)
  fit <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "mcp"))
  L <- length(fit$lambda)
  expect_equal(length(fit$diagnostics$saturated), L)
  # no point before the last has a failed residual with saturation evidence
  expect_false(any(fit$kkt[-L] > fit$tol & fit$diagnostics$saturated[-L]))
  expect_lt(L, 100L)
  expect_true(fit$kkt[L] > fit$tol && fit$diagnostics$saturated[L])
  # the path agrees with a path on the same lambdas computed to the end
  full <- suppressWarnings(sparsenal(d$x, d$y, family = "cox", ties = "breslow", penalty = "mcp", lambda = fit$lambda))
  expect_identical(full$beta, fit$beta)
})
