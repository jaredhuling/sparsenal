# Efron ties for family = "cox" (the default).

efron_sim <- function(n, p, seed, digits = 4, weights = TRUE, strata = 2L, beta = c(0.8, -0.8, 0.5)) {
  set.seed(seed)
  x <- matrix(rnorm(n * p), n)
  t <- rexp(n, exp(drop(x[, seq_along(beta), drop = FALSE] %*% beta))); cens <- rexp(n, 0.3)
  time <- ceiling(digits * pmin(t, cens)) / digits
  list(x = x, y = cbind(time = time, status = as.numeric(t <= cens)), w = if (weights) runif(n, 0.3, 2) else rep(1, n),
       strata = rep_len(seq_len(strata), n), off = rnorm(n, 0, 0.3))
}

# Value less its infimum, gradient and Hessian of the negative log partial
# likelihood with Efron ties, by their definitions.
efron_loss <- function(eta, d, derivatives = FALSE) {
  n <- length(eta); val <- 0; g <- numeric(n); H <- matrix(0, n, n)
  for (s in unique(d$strata)) for (t in unique(d$y[d$strata == s & d$y[, 2] == 1 & d$w > 0, 1])) {
    D <- d$strata == s & d$y[, 1] == t & d$y[, 2] == 1 & d$w > 0
    R <- d$strata == s & d$y[, 1] >= t & d$w > 0
    k <- sum(D); W <- sum(d$w[D]); m <- max(eta[R])
    val <- val - sum(d$w[D] * eta[D]) + W * m - W * log(W) - W / k * (lfactorial(k) - k * log(k))
    g[D] <- g[D] - d$w[D]
    for (r in seq_len(k) - 1) {
      a <- numeric(n); a[R] <- (d$w * exp(eta - m) * (1 - r / k * D))[R]
      S <- sum(a); val <- val + W / k * log(S); g <- g + W / k * a / S
      if (derivatives) H <- H + W / k * (diag(a / S) - tcrossprod(a / S))
    }
  }
  list(value = val, grad = g, H = H)
}
efron_probe <- function(eta, d, u) sparsenal:::cox_probe_cpp(eta, d$y[, 1], d$y[, 2], d$w, as.integer(d$strata) - 1L, u, TRUE)

test_that("the Efron loss, its derivatives and the Hessian factor match their definitions", {
  for (k in 1:6) {
    d <- efron_sim(45, 3, 20271301L + k, digits = c(1, 2, 8)[(k - 1) %% 3 + 1], strata = 1L + k %% 2)
    if (k == 6) d$w[c(3, 9, 20:24)] <- 0
    eta <- rnorm(45, 0, 1.5); u <- rnorm(45)
    ref <- efron_loss(eta, d, TRUE); pr <- efron_probe(eta, d, u)
    expect_equal(pr$loglik_neg - pr$c_sat, ref$value, tolerance = 1e-12)
    expect_equal(pr$grad * 45, ref$grad, tolerance = 1e-12)
    expect_equal(pr$hess_diag, diag(ref$H), tolerance = 1e-11)
    expect_equal(pr$hvp, drop(ref$H %*% u), tolerance = 1e-11)
    # B'(B u) = H u; the rows of B are in sorted order
    back <- numeric(45); back[pr$order + 1L] <- pr$Bu
    expect_equal(efron_probe(eta, d, back)$Btu, drop(ref$H %*% u), tolerance = 1e-10)
    expect_lt(max(abs(pr$solve_resid)), 1e-11)
    terms <- sparsenal:::cox_deviance_terms_cpp(eta, d$y[, 1], d$y[, 2], d$w, as.integer(d$strata) - 1L, TRUE)
    expect_equal(sum(terms), 2 * ref$value, tolerance = 1e-12)
    # weighted design and coordinate curvatures against A'HA / n
    q <- sparsenal:::cox_twin_probe_cpp(cbind(d$x, d$x[, 1:2]^2), d$y[, 1], d$y[, 2], d$w, as.integer(d$strata) - 1L, eta / 2, eta, u,
                                        0.01, 1L, 0.15, TRUE)
    A <- cbind(d$x, d$x[, 1:2]^2)
    for (v in c("d", "d_cached", "d_factor", "d_hvp")) expect_equal(q[[v]], diag(t(A) %*% ref$H %*% A) / 45, tolerance = 1e-10)
    expect_true(q$frozen_identical)
    if (all(d$w > 0)) {
      cf <- survival::coxph(survival::Surv(d$y[, 1], d$y[, 2]) ~ offset(eta) + survival::strata(d$strata), weights = d$w, ties = "efron")
      expect_equal(-pr$loglik_neg, cf$loglik[1], tolerance = 1e-12)
    }
  }
})

test_that("the Efron loss is stable for linear predictors far apart", {
  d <- efron_sim(60, 3, 20271311L, digits = 3)
  for (eta in list(ifelse(d$y[, 1] > 0.4, -800, 0) + rnorm(60), 800 * rnorm(60), rnorm(60, 5000, 300))) {
    ref <- efron_loss(eta, d); pr <- efron_probe(eta, d, rnorm(60))
    expect_equal(pr$loglik_neg - pr$c_sat, ref$value, tolerance = 1e-10)
    expect_lt(max(abs(pr$grad * 60 - ref$grad)), 1e-9)
  }
})

test_that("unpenalized fits agree with coxph(), and Efron is the default", {
  d <- efron_sim(200, 4, 20271321L)
  cf <- survival::coxph(survival::Surv(d$y[, 1], d$y[, 2]) ~ d$x + offset(d$off) + survival::strata(d$strata), weights = d$w,
                        control = survival::coxph.control(eps = 1e-12, toler.chol = 1e-14, iter.max = 50))
  a <- list(d$x, d$y, family = "cox", weights = d$w, offset = d$off, strata = d$strata, lambda = c(1e-3, 0), tol = 1e-10)
  fit <- do.call(sparsenal, a)
  expect_equal(unname(fit$beta[, 2]), unname(coef(cf)), tolerance = 1e-7)
  expect_identical(fit$ties, "efron")
  expect_output(print(fit), "Efron ties")
  expect_identical(do.call(sparsenal, c(a, ties = "efron"))$beta, fit$beta)
  breslow <- do.call(sparsenal, c(a, ties = "breslow"))
  expect_output(print(breslow), "Breslow ties")
  expect_gt(max(abs(breslow$beta - fit$beta)), 1e-3)
  expect_error(do.call(sparsenal, c(a, list(control = list(ties = "breslow")))), "Unknown solver control")
  expect_error(do.call(sparsenal, c(a, ties = "exact")), "efron")
  expect_error(sparsenal(d$x, d$y[, 1], ties = "efron"), "family = 'cox'")
})

test_that("without ties the two methods give identical fits", {
  d <- efron_sim(120, 10, 20271331L, digits = 1e9)
  expect_false(anyDuplicated(d$y[, 1]) > 0)
  for (pen in c("lasso", "mcp")) {
    fit <- function(t) sparsenal(d$x, d$y, family = "cox", penalty = pen, weights = d$w, strata = d$strata, ties = t, nlambda = 12)[c("beta", "lambda", "deviance", "kkt")]
    expect_identical(fit("efron"), fit("breslow"))
  }
})

test_that("the lasso path satisfies the optimality conditions and agrees with glmnet", {
  d <- efron_sim(200, 20, 20271341L, strata = 1L)
  fit <- sparsenal(d$x, d$y, family = "cox", weights = d$w, nlambda = 15, tol = 1e-8)
  expect_true(all(fit$certified))
  w <- d$w / sum(d$w); s <- sqrt(colSums(w * sweep(d$x, 2, colSums(w * d$x))^2))
  for (l in c(1, 5, 10, length(fit$lambda))) {
    b <- fit$beta[, l]
    g <- drop(crossprod(d$x, efron_loss(drop(d$x %*% b), d)$grad)) / sum(d$w) / s
    expect_lt(max(abs(g + fit$lambda[l] * sign(b))[b != 0], 0), 1e-7)
    expect_lt(max(abs(g[b == 0]), 0), fit$lambda[l] + 1e-7)
  }
  skip_if_not_installed("glmnet")
  skip_if_not("cox.ties" %in% names(formals(glmnet::glmnet)))
  g <- suppressWarnings(glmnet::glmnet(d$x, d$y, family = "cox", weights = d$w, lambda = fit$lambda, thresh = 1e-14, cox.ties = "efron"))
  expect_lt(max(abs(fit$beta - as.matrix(g$beta))), 1e-5)
})

test_that("each Cox penalty is certified with many ties and reports the Efron objective", {
  skip_on_cran()
  d <- efron_sim(180, 20, 20271351L, digits = 2, beta = rep(c(0, 0.6, 0, -0.6), each = 5))
  expect_gt(max(table(d$y[d$y[, 2] == 1, 1])), 10)
  g <- rep(1:4, each = 5); D <- fusion_matrix_1d(20); og <- overlap_group_matrix(list(1:6, 5:10, 9:15, 14:20), p = 20)
  cases <- list(list(penalty = "lasso"), list(penalty = "mcp"), list(penalty = "twin.b", tau = 0.5), list(penalty = "group", groups = g),
                list(penalty = "sgl", groups = g, alpha = 0.4), list(penalty = "groupmcp", groups = g),
                list(penalty = "genlasso", D = D), list(penalty = "genmcp", D = D),
                list(penalty = "groupfused", D = og$D, d.groups = og$d.groups),
                list(penalty = "groupfusedmcp", D = og$D, d.groups = og$d.groups),
                list(terms = list(fuse(1:10), group(11:15), lasso(16:20))), list(terms = fuse(1:10, direction = "increasing")))
  for (a in cases) {
    fit <- do.call(sparsenal, c(list(d$x, d$y, family = "cox", weights = d$w, strata = d$strata, nlambda = 10, lambda.min.ratio = 0.05), a))
    expect_true(all(fit$certified), label = paste(a$penalty, "certified"))
    for (l in c(4, ncol(fit$beta)))
      expect_equal(fit$deviance[l], 2 * efron_loss(drop(d$x %*% fit$beta[, l]), d)$value, tolerance = 1e-9)
  }
})

test_that("cross-validation and estimated multipliers use Efron ties", {
  d <- efron_sim(150, 6, 20271361L, strata = 1L)
  fold <- rep_len(1:5, 150)
  cv <- cv.sparsenal(d$x, d$y, family = "cox", weights = d$w, foldid = fold, nlambda = 8)
  raw <- vapply(1:5, function(k) {
    tr <- fold != k; part <- list(y = d$y[tr, ], w = d$w[tr], strata = d$strata[tr])
    b <- sparsenal(d$x[tr, ], part$y, family = "cox", weights = part$w, lambda = cv$lambda)$beta
    apply(b, 2, function(v) 2 * (efron_loss(drop(d$x %*% v), d)$value - efron_loss(drop(d$x[tr, ] %*% v), part)$value))
  }, numeric(length(cv$lambda)))
  expect_equal(cv$cvm, rowSums(raw) / sum(d$w), tolerance = 1e-8)
  same <- cv.sparsenal(d$x, d$y, family = "cox", weights = d$w, foldid = fold, nlambda = 8, ties = "efron")
  expect_identical(same$cvm, cv$cvm)
  expect_false(isTRUE(all.equal(cv.sparsenal(d$x, d$y, family = "cox", weights = d$w, foldid = fold, nlambda = 8, ties = "breslow")$cvm, cv$cvm)))
  lp <- cv.sparsenal(d$x, d$y, family = "cox", weights = d$w, foldid = fold, nlambda = 8, type.measure = "deviance.lp")
  expect_true(all(is.finite(lp$cvm)))

  half <- rep_len(1:2, 150)
  null <- sparsenal:::.null_model(cbind(1, d$x[, 1:2]), d$y, "cox", NULL, d$off, half)
  h <- survival::coxph(survival::Surv(d$y[, 1], d$y[, 2]) ~ d$x[, 1:2] + offset(d$off) + survival::strata(half), ties = "efron",
                       control = survival::coxph.control(eps = 1e-10, toler.chol = 1e-13, iter.max = 50))
  expect_equal(null$e * sqrt(null$w), unname(residuals(h, type = "martingale")), tolerance = 1e-6)
  fit <- function(...) sparsenal(d$x, d$y, family = "cox", terms = list(lasso(1:3), lasso(4:6)), multipliers = "estimated", nlambda = 5, ...)
  expect_false(isTRUE(all.equal(fit()$beta, fit(ties = "breslow")$beta)))
})
