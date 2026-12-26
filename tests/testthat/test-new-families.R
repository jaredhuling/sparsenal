# Inverse Gaussian, negative binomial (fixed and estimated theta) and Tweedie
# families: mapping to the native codes, convexity classification, fits
# against glmnet / glm / MASS::glm.nb, cross-validation and predict.

nf_seed <- function(k) 20261119L + 97L * k

# Compound Poisson-gamma (Tweedie, 1 < power < 2) draws with mean mu, dispersion phi.
nf_rtweedie <- function(mu, phi, power) {
  lam <- mu^(2 - power) / (phi * (2 - power))
  shape <- (2 - power) / (power - 1); scale <- phi * (power - 1) * mu^(power - 1)
  N <- rpois(length(mu), lam)
  vapply(seq_along(mu), function(i) if (N[i]) sum(rgamma(N[i], shape, scale = scale[i])) else 0, 0)
}

nf_obj_kkt <- function(x, y, fam, a0, beta, lambda) {
  n <- nrow(x)
  sd1 <- sqrt(colSums(sweep(x, 2, colMeans(x))^2) / n)
  eta <- as.numeric(a0 + x %*% beta); mu <- fam$linkinv(eta)
  F <- sum(fam$dev.resids(y, mu, rep(1, n))) / (2 * n) + lambda * sum(sd1 * abs(beta))
  r <- (y - mu) * fam$mu.eta(eta) / fam$variance(mu)
  g <- -as.numeric(crossprod(x, r)) / n
  sub <- ifelse(beta != 0, abs(g + lambda * sd1 * sign(beta)), pmax(abs(g) - lambda * sd1, 0))
  c(obj = F, kkt = max(c(sub / sd1, abs(sum(r) / n))))
}

test_that("family objects map to the native codes and parameters", {
  skip_if_not_installed("MASS")
  sp <- sparsenal:::glm_family_spec
  expect_equal(sp(MASS::negative.binomial(2.5))[c("code", "theta")], list(code = 17L, theta = 2.5))
  expect_equal(vapply(c("1/mu^2", "inverse"),
                      function(l) sp(inverse.gaussian(l))$code, integer(1)),
               c(13L, 16L), ignore_attr = TRUE)
  expect_true(isTRUE(sp("negbin")$theta_estimated))
  skip_if_not_installed("statmod")
  tw <- statmod::tweedie
  expect_equal(sp(tw(1.5, 0))[c("code", "var_power")], list(code = 20L, var_power = 1.5))
  expect_equal(sp(tw(2, 0))$code, 10L)
  expect_equal(sp(tw(2.5, -1))[c("code", "var_power")], list(code = 22L, var_power = 2.5))
  # integer powers are the stats families
  expect_equal(sp(tw(1, 0))$code, 7L)
  expect_equal(sp(tw(2, -1))$code, 11L)
  expect_equal(sp(tw(3, -2))$code, 13L)
  expect_equal(sp(tw(0, 1))$code, 0L)
  expect_true(sp(tw(0.5, 0))$fallback)
  expect_true(sp(tw(1.5, 0.25))$fallback)
})

test_that("modified callbacks of the new families are refused", {
  skip_if_not_installed("MASS")
  bad <- MASS::negative.binomial(1.5); bad$variance <- function(mu) mu
  expect_error(sparsenal:::glm_family_spec(bad), "Modified family callback")
})

test_that("convexity classification agrees with numerical curvature in eta", {
  skip_if_not_installed("MASS"); skip_if_not_installed("statmod")
  # per-observation loss in eta = half the unit deviance at mu = linkinv(eta)
  curv <- function(fam, y, eta, h = 1e-4) {
    l <- function(e) fam$dev.resids(y, fam$linkinv(e), 1) / 2
    (l(eta + h) - 2 * l(eta) + l(eta - h)) / h^2
  }
  fams <- list(MASS::negative.binomial(1.3), MASS::negative.binomial(1.3, link = "sqrt"),
               MASS::negative.binomial(1.3, link = "identity"),
               inverse.gaussian(), inverse.gaussian("log"), inverse.gaussian("identity"),
               inverse.gaussian("inverse"),
               statmod::tweedie(1.5, 0), statmod::tweedie(1.5, 1), statmod::tweedie(1.5, -1),
               statmod::tweedie(1.5, 0.5), statmod::tweedie(2.5, 0), statmod::tweedie(2.5, -1))
  mus <- c(0.05, 0.3, 1, 3, 10, 40)
  for (fam in fams) {
    # the classification is checked for every code, refused ones included
    fn <- sparsenal:::.native_family_name(fam)
    lk <- if (fn == "Tweedie") sparsenal:::.tweedie_link_name(sparsenal:::.tweedie_powers(fam)[["link_power"]]) else fam$link
    vp <- if (fn == "Tweedie") sparsenal:::.tweedie_powers(fam)[["var_power"]] else 0
    code <- c("negbin.log" = 17L, "negbin.sqrt" = 18L, "negbin.identity" = 19L,
              "inverse.gaussian.1/mu^2" = 13L, "inverse.gaussian.log" = 14L,
              "inverse.gaussian.identity" = 15L, "inverse.gaussian.inverse" = 16L,
              "Tweedie.log" = 20L, "Tweedie.identity" = 21L, "Tweedie.inverse" = 22L,
              "Tweedie.sqrt" = 23L)[[paste(fn, lk, sep = ".")]]
    spec <- list(code = code, var_power = vp)
    ys <- if (spec$code %in% 13:16 || (spec$code >= 20L && spec$var_power >= 2))
      c(0.05, 0.5, 2, 8) else c(0, 1, 3, 12)
    cv <- unlist(lapply(ys, function(y) curv(fam, y, fam$linkfun(mus))))
    if (sparsenal:::.family_eta_convex(spec)) {
      expect_true(all(cv > -1e-5 * (1 + abs(cv))), label = paste(fam$family, fam$link))
    } else if (spec$code != 23L) {
      expect_true(any(cv < -1e-4), label = paste(fam$family, fam$link))
    }
  }
})

test_that("negative binomial lasso matches glmnet's objective and certifies by the gap", {
  skip_if_not_installed("MASS"); skip_if_not_installed("glmnet")
  set.seed(nf_seed(1))
  n <- 300; p <- 15
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 1.5, mu = exp(0.5 + x %*% c(0.5, -0.4, 0.3, rep(0, p - 3))))
  fam <- MASS::negative.binomial(1.5)
  f <- sparsenal(x, y, family = fam, nlambda = 15)
  expect_identical(f$residual_type, "optimality")
  expect_true(all(f$certified))
  expect_true(all(is.finite(f$gap)))
  g <- suppressWarnings(glmnet::glmnet(x, y, family = fam, lambda = f$lambda, thresh = 1e-14))
  for (k in seq_along(f$lambda)) {
    a <- nf_obj_kkt(x, y, fam, f$a0[k], f$beta[, k], f$lambda[k])
    b <- nf_obj_kkt(x, y, fam, g$a0[k], as.numeric(g$beta[, k]), f$lambda[k])
    expect_lt(a[["kkt"]], 1e-5)
    expect_lt((a[["obj"]] - b[["obj"]]) / b[["obj"]], 1e-7)
  }
})

test_that("links whose loss is not convex in eta are refused", {
  skip_if_not_installed("MASS"); skip_if_not_installed("statmod")
  set.seed(nf_seed(2))
  n <- 60; x <- matrix(runif(n * 3, -1, 1), n); y <- rpois(n, 3) + 1
  tw <- statmod::tweedie
  refused <- list(MASS::negative.binomial(2, link = "identity"), MASS::negative.binomial(2, link = "sqrt"),
                  inverse.gaussian("log"), inverse.gaussian("identity"),
                  tw(1.5, 1), tw(1.5, 0.5), tw(2.5, 0), tw(1.5, -1), tw(3, 0), tw(3.5, -1))
  for (fam in refused) {
    expect_error(sparsenal(x, y, family = fam, nlambda = 3),
                 "not supported: its loss is not convex.*mu = 0 boundary.*Use")
    expect_error(cv.sparsenal(x, y, family = fam, nfolds = 3, nlambda = 3), "not supported")
  }
  expect_error(sparsenal(x, y, family = MASS::negative.binomial(2, link = "sqrt")), "log link")
  expect_error(sparsenal(x, y, family = inverse.gaussian("log")), "\"1/mu\\^2\" or \"inverse\" link")
  expect_error(sparsenal(x, y, family = tw(2.5, 0)), "inverse link")
  # the supported pairs are exactly the convex ones
  cap <- sparsenal_capabilities(penalty = "lasso", engine = "cpp", design = "dense")
  new <- subset(cap, family %in% c("negbin", "inverse.gaussian", "Tweedie"))
  expect_setequal(paste(new$family, new$link),
                  c("negbin log", "inverse.gaussian 1/mu^2", "inverse.gaussian inverse",
                    "Tweedie log", "Tweedie inverse"))
  expect_true(all(new$residual_type == "optimality"))
})

test_that("inverse Gaussian and Tweedie fits reach the unpenalized glm at a tiny lambda", {
  skip_if_not_installed("statmod")
  set.seed(nf_seed(3))
  n <- 300; p <- 4
  x <- matrix(runif(n * p, -1, 1), n); xb <- as.numeric(x %*% c(0.5, -0.4, 0.3, 0))
  y1 <- statmod::rinvgauss(n, 1 / (0.5 + 0.1 * xb), dispersion = 0.2)
  for (fam in list(inverse.gaussian("inverse"), inverse.gaussian())) {
    g <- glm(y1 ~ x, family = fam, control = glm.control(epsilon = 1e-13, maxit = 100))
    f <- sparsenal(x, y1, family = fam, lambda = 1e-9)
    expect_lt(max(abs(c(f$a0, f$beta) - coef(g))), 1e-4)
  }
  y2 <- nf_rtweedie(exp(0.5 + xb), 1, 1.5)
  fam <- statmod::tweedie(1.5, 0)
  g <- glm(y2 ~ x, family = fam, control = glm.control(epsilon = 1e-13, maxit = 100))
  f <- sparsenal(x, y2, family = fam, lambda = 1e-9)
  expect_lt(max(abs(c(f$a0, f$beta) - coef(g))), 1e-4)
  expect_identical(f$residual_type, "optimality")
})

test_that("Tweedie objects with integer powers fit the stats families", {
  skip_if_not_installed("statmod")
  set.seed(nf_seed(4))
  x <- matrix(rnorm(100 * 4), 100); y <- rpois(100, exp(0.3 + x[, 1] / 2))
  a <- sparsenal(x, y, family = statmod::tweedie(1, 0), nlambda = 5)
  b <- sparsenal(x, y, family = poisson(), nlambda = 5)
  expect_equal(a$beta, b$beta)
  expect_error(sparsenal(x, -y - 1, family = statmod::tweedie(1.5, 0)), "non-negative")
})

test_that("family = 'negbin' estimates theta as MASS::glm.nb in the unpenalized limit", {
  skip_if_not_installed("MASS")
  set.seed(nf_seed(5))
  n <- 400; p <- 4
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 1.2, mu = exp(0.3 + x %*% c(0.4, -0.3, 0.2, 0)))
  m <- MASS::glm.nb(y ~ x, control = glm.control(epsilon = 1e-12, maxit = 100))
  f <- sparsenal(x, y, family = "negbin", lambda = 1e-9)
  expect_lt(abs(f$nb_theta / m$theta - 1), 1e-5)
  expect_lt(max(abs(c(f$a0, f$beta) - coef(m))), 1e-4)
  expect_true(f$nb_theta_converged)
  expect_identical(f$family, "negbin")
})

test_that("family = 'negbin' paths are stationary in theta and certified in beta", {
  skip_if_not_installed("MASS")
  set.seed(nf_seed(6))
  n <- 200; p <- 10
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 1, mu = exp(0.5 + x %*% c(0.5, -0.4, rep(0, p - 2))))
  f <- sparsenal(x, y, family = "negbin", nlambda = 10)
  nl <- length(f$lambda)
  expect_length(f$nb_theta, nl)
  expect_true(all(f$nb_theta_converged))
  expect_true(all(f$certified))
  # theta is the profile maximum likelihood at the reported coefficients
  for (k in c(1L, nl)) {
    mu <- as.numeric(predict(f, x, type = "response"))[seq_len(n) + (k - 1L) * n]
    th <- sparsenal:::.nb_theta_ml(y, mu, rep(1, n), f$nb_theta[k])$theta
    expect_lt(abs(th / f$nb_theta[k] - 1), 1e-5)
  }
  # the coefficients at the last lambda solve the fixed-theta problem
  g <- sparsenal(x, y, family = MASS::negative.binomial(f$nb_theta[nl]), lambda = f$lambda[nl])
  expect_lt(max(abs(g$beta - f$beta[, nl])), 1e-5)
  expect_error(sparsenal(x, y, family = "negbin", penalty = "mcp"), "theta estimated")
})

test_that("cross-validation and predict work for the new families", {
  skip_if_not_installed("MASS"); skip_if_not_installed("statmod")
  set.seed(nf_seed(7))
  n <- 150; p <- 6
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 2, mu = exp(0.4 + x %*% c(0.5, -0.4, rep(0, p - 2))))
  cv1 <- cv.sparsenal(x, y, family = MASS::negative.binomial(2), nfolds = 3, nlambda = 8)
  expect_true(all(is.finite(cv1$cvm)))
  expect_identical(cv1$name, "Deviance")
  cv2 <- cv.sparsenal(x, y, family = "negbin", nfolds = 3, nlambda = 8)
  expect_true(all(is.finite(cv2$cvm)))
  pr <- predict(cv2$sparsenal.fit, x[1:3, ], type = "response")
  pl <- predict(cv2$sparsenal.fit, x[1:3, ], type = "link")
  expect_equal(pr, exp(pl))
  yi <- statmod::rinvgauss(n, exp(0.3 + x[, 1] / 3), dispersion = 0.3)
  cv3 <- cv.sparsenal(x, yi, family = inverse.gaussian("inverse"), nfolds = 3, nlambda = 8)
  expect_true(all(is.finite(cv3$cvm)))
  expect_error(cv.sparsenal(x, yi, family = inverse.gaussian("inverse"), method = "alo"))
})

test_that("theta estimation reaches glm.nb for strong and weak overdispersion", {
  skip_if_not_installed("MASS")
  for (i in 1:4) {
    th_true <- c(0.1, 0.2, 1, 5)[i]
    set.seed(nf_seed(20 + i))
    n <- 400; p <- 5
    x <- matrix(rnorm(n * p), n)
    y <- rnbinom(n, size = th_true, mu = exp(0.5 + x %*% c(0.4, -0.3, 0.2, 0, 0)))
    m <- MASS::glm.nb(y ~ x, control = glm.control(epsilon = 1e-12, maxit = 100))
    f <- sparsenal(x, y, family = "negbin", lambda = 1e-9)
    expect_lt(abs(f$nb_theta / m$theta - 1), 1e-5)
    expect_lt(max(abs(c(f$a0, f$beta) - coef(m))), 1e-3)
    expect_true(f$nb_theta_converged)
  }
})

test_that("the theta update ascends from any start and does not stick at the cap", {
  set.seed(nf_seed(30))
  n <- 500; mu <- exp(rnorm(n, 1, 0.5)); y <- rnbinom(n, size = 2, mu = mu)
  w <- rep(1, n)
  ref <- sparsenal:::.nb_theta_ml(y, mu, w)$theta
  for (t0 in c(1e-3, 1, 10, 1e3, 1e8)) {
    expect_lt(abs(sparsenal:::.nb_theta_ml(y, mu, w, t0)$theta / ref - 1), 1e-6)
  }
  # the lgamma likelihood is finite for non-integer y and equals dnbinom on counts
  expect_equal(sparsenal:::.nb_loglik_obs(y, mu, 1.7), dnbinom(y, size = 1.7, mu = mu, log = TRUE))
  expect_true(all(is.finite(sparsenal:::.nb_loglik_obs(y + 0.5, mu, 1.7))))
})

test_that("negbin fits report deviance explained at each lambda's theta", {
  skip_if_not_installed("MASS")
  set.seed(nf_seed(31))
  n <- 300; p <- 10
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 1.5, mu = exp(0.5 + x %*% c(0.5, -0.4, 0.3, rep(0, p - 3))))
  f <- sparsenal(x, y, family = "negbin", nlambda = 8)
  expect_length(f$nulldev, length(f$lambda))
  r <- 1 - f$deviance / f$nulldev
  expect_lt(abs(r[1]), 1e-8)
  expect_true(all(r >= -1e-8))
  # non-integer responses (MASS accepts them in glm.nb's theta estimation)
  fn <- sparsenal(x, y + 0.5, family = "negbin", nlambda = 5)
  expect_true(all(fn$nb_theta_converged))
})

test_that("negative binomial deviance is accurate near the Poisson limit", {
  skip_if_not_installed("MASS")
  set.seed(nf_seed(32))
  n <- 200; p <- 20
  x <- matrix(rnorm(n * p), n)
  y <- rpois(n, exp(0.5 + x %*% c(0.5, -0.4, rep(0, p - 2))))
  fam <- MASS::negative.binomial(1e8)
  f <- sparsenal(x, y, family = fam, nlambda = 15)
  expect_true(all(f$certified))
  k <- length(f$lambda)
  mu <- as.numeric(exp(f$a0[k] + x %*% f$beta[, k]))
  expect_equal(f$deviance[k], sum(fam$dev.resids(y, mu, rep(1, n))), tolerance = 1e-8)
  pz <- sparsenal(x, y, family = poisson(), lambda = f$lambda)
  expect_lt(max(abs(pz$beta - f$beta)), 1e-4)
})

test_that("negbin cross-validation loss equals a manual fold computation", {
  skip_if_not_installed("MASS")
  set.seed(nf_seed(33))
  n <- 150; p <- 5
  x <- matrix(rnorm(n * p), n)
  y <- rnbinom(n, size = 1.5, mu = exp(0.4 + x %*% c(0.5, -0.4, 0, 0, 0)))
  fid <- rep(1:3, length.out = n)
  cv <- cv.sparsenal(x, y, family = "negbin", foldid = fid, nlambda = 5)
  expect_match(cv$name, "Log-likelihood")
  lam <- cv$lambda; L <- matrix(NA, 3, length(lam))
  for (k in 1:3) {
    tr <- fid != k
    fk <- sparsenal(x[tr, ], y[tr], family = "negbin", lambda = lam)
    mu <- predict(fk, x[!tr, ], type = "response")
    L[k, ] <- vapply(seq_along(lam), function(j)
      mean(-2 * dnbinom(y[!tr], size = fk$nb_theta[j], mu = mu[, j], log = TRUE)), 0)
  }
  expect_equal(cv$cvm, colSums(L * tabulate(fid)) / n, tolerance = 1e-10)
})

test_that("Tweedie log lasso matches glmnet's objective", {
  skip_if_not_installed("statmod"); skip_if_not_installed("glmnet")
  set.seed(nf_seed(34))
  n <- 300; p <- 12
  x <- matrix(rnorm(n * p), n)
  y <- nf_rtweedie(exp(0.5 + x %*% c(0.4, -0.3, 0.2, rep(0, p - 3))), 1, 1.5)
  fam <- statmod::tweedie(1.5, 0)
  f <- sparsenal(x, y, family = fam, nlambda = 12)
  expect_identical(f$residual_type, "optimality")
  expect_true(all(f$certified))
  g <- suppressWarnings(glmnet::glmnet(x, y, family = fam, lambda = f$lambda, thresh = 1e-14))
  for (k in seq_along(f$lambda)) {
    a <- nf_obj_kkt(x, y, fam, f$a0[k], f$beta[, k], f$lambda[k])
    b <- nf_obj_kkt(x, y, fam, g$a0[k], as.numeric(g$beta[, k]), f$lambda[k])
    expect_lt(a[["kkt"]], 1e-5)
    expect_lt((a[["obj"]] - b[["obj"]]) / b[["obj"]], 1e-7)
  }
})

test_that("Tweedie var.power 0 takes the Gaussian identity route", {
  skip_if_not_installed("statmod")
  set.seed(nf_seed(35))
  x <- matrix(rnorm(100 * 4), 100); y <- rnorm(100, x[, 1])
  a <- sparsenal(x, y, family = statmod::tweedie(0, 1), nlambda = 5)
  b <- sparsenal(x, y, family = gaussian(), nlambda = 5)
  expect_equal(a$beta, b$beta)
})

test_that("the theta score and information keep their sign and size at large theta", {
  set.seed(nf_seed(40))
  n <- 500; mu <- exp(rnorm(n, 1, 0.5)); y <- rpois(n, mu); w <- rep(1, n)
  excess <- sum((y - mu)^2 - y)
  for (th in c(1e6, 1e7, 1e8)) {
    si <- sparsenal:::.nb_theta_score_info(y, mu, w, th)
    # leading terms: s = -excess / (2 theta^2), I = -excess / theta^3
    expect_lt(abs(si[["score"]] / (-excess / (2 * th^2)) - 1), 1e-3)
    expect_lt(abs(si[["info"]] / (-excess / th^3) - 1), 1e-3)
  }
  # the two forms agree where both are accurate (theta = 1e3 is below the switch)
  th <- 1e3
  d <- sum(digamma(th + y) - digamma(th) - log1p(mu / th) + (mu - y) / (mu + th))
  expect_lt(abs(sparsenal:::.nb_theta_score_info(y, mu, w, th)[["score"]] / d - 1), 1e-6)
})

test_that("negbin reports theta = Inf and the Poisson fit without overdispersion", {
  skip_if_not_installed("MASS")
  # the first of a fixed sequence of Poisson draws with no overdispersion at
  # its Poisson fit
  for (k in 1:20) {
    set.seed(nf_seed(41 + k))
    n <- 300; x <- matrix(rnorm(n * 4), n)
    y <- rpois(n, exp(0.5 + x[, 1] / 2))
    pz <- sparsenal(x, y, family = poisson(), lambda = 1e-9)
    mu <- as.numeric(exp(pz$a0 + x %*% pz$beta))
    if (sum((y - mu)^2 - y) <= 0) break
  }
  expect_lte(sum((y - mu)^2 - y), 0)
  expect_warning(f <- sparsenal(x, y, family = "negbin", lambda = 1e-9), "Poisson limit")
  expect_identical(f$nb_theta, Inf)
  expect_equal(f$beta, pz$beta)
  expect_equal(f$deviance, pz$deviance)
  expect_true(is.na(f$nb_theta_score))
  expect_equal(sparsenal:::.nb_loglik_obs(y, mu, Inf), dpois(y, mu, log = TRUE))
  # CV loss at theta = Inf is -2 times the Poisson log-likelihood
  expect_equal(sparsenal:::cv_measure(y, matrix(mu), "negbin", "deviance", theta = Inf),
               mean(-2 * dpois(y, mu, log = TRUE)))
  expect_equal(1 - f$deviance / f$nulldev, 1 - pz$deviance / pz$nulldev)
})

test_that("negbin cross-validation summarizes the folds' Poisson-limit warnings", {
  skip_if_not_installed("MASS")
  for (k in 1:20) {
    set.seed(nf_seed(60 + k))
    n <- 240; x <- matrix(rnorm(n * 4), n)
    y <- rpois(n, exp(0.5 + x[, 1] / 2))
    pz <- sparsenal(x, y, family = poisson(), lambda = 1e-9)
    mu <- as.numeric(exp(pz$a0 + x %*% pz$beta))
    if (sum((y - mu)^2 - y) <= 0) break
  }
  msgs <- character(0)
  cv <- withCallingHandlers(cv.sparsenal(x, y, family = "negbin", nfolds = 3, nlambda = 5),
    warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
  expect_true(all(is.finite(cv$cvm[cv$eligible])))
  # at most one warning from the full fit and one summary for the folds
  expect_lte(sum(grepl("^family = 'negbin': theta is infinite", msgs)), 1L)
  expect_lte(sum(grepl("fold-lambda pairs", msgs)), 1L)
})

test_that("held-out linear predictors outside the link domain give NA losses, not NaN warnings", {
  # Inverse.gaussian("1/mu^2") needs eta > 0; at small lambda the
  # fold fits predict eta < 0 for some held-out rows, where the inverse link
  # returned NaN with "In sqrt(eta) : NaNs produced" warnings
  set.seed(20261122L)
  n <- 80; p <- 5; x <- matrix(rnorm(n * p), n, p); mu <- exp(0.5 + x[, 1] * 0.4)
  yg <- rgamma(n, shape = 5, rate = 5 / mu)
  msgs <- character(); foldid <- rep_len(1:5, n)
  cv <- withCallingHandlers(cv.sparsenal(x, yg, family = inverse.gaussian("1/mu^2"), foldid = foldid),
                            warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
  expect_false(any(grepl("NaN", msgs)))
  bad <- is.na(cv$cvm)
  expect_true(any(bad))
  expect_true(any(grepl("outside the domain of the 1/mu\\^2 link", msgs)))
  expect_true(is.finite(cv$cvm[cv$index[1]]))
  # the held-out losses of the valid lambdas are those of predict(type = "response")
  fold <- foldid == 1
  fk <- sparsenal(x[!fold, ], yg[!fold], family = inverse.gaussian("1/mu^2"), lambda = cv$lambda)
  eta <- predict(fk, x[fold, ])
  ok <- apply(eta, 2, function(e) all(e > 0))
  l <- sparsenal:::.cv_fold_loss(fk, x, fold, yg, NULL, NULL, inverse.gaussian("1/mu^2"), "deviance")
  expect_identical(is.na(as.numeric(l)), !ok)
  ref <- colMeans(inverse.gaussian("1/mu^2")$dev.resids(yg[fold], 1 / sqrt(eta[, ok, drop = FALSE]), 1))
  expect_equal(as.numeric(l)[ok], ref, tolerance = 1e-12)
})

test_that("one held-out convention: non-finite eta, eta outside the link domain, and invalid means", {
  # Gamma("identity") and poisson("identity") means used
  # to be clamped to 1e-10 silently
  # heavy-tailed predictors (the review's design): at small lambda some
  # held-out means are negative
  set.seed(20261974L)
  n <- 60; x <- matrix(rt(n * 8, df = 2), n)
  y <- rpois(n, pmax(1 + 0.15 * x[, 1], 0.2))
  foldid <- rep_len(1:5, n)
  msgs <- character()
  cv <- withCallingHandlers(cv.sparsenal(x, y, family = poisson("identity"), foldid = foldid),
                            warning = function(w) { msgs <<- c(msgs, conditionMessage(w)); invokeRestart("muffleWarning") })
  expect_true(any(is.na(cv$cvm)))
  expect_identical(is.na(cv$cvm), is.na(cv$cvsd))
  expect_false(any(cv$eligible[is.na(cv$cvm)]))
  expect_true(is.finite(cv$cvm[cv$index[["min"]]]) && is.finite(cv$cvm[cv$index[["1se"]]]))
  expect_equal(sum(grepl("undefined held-out loss", msgs)), 1L)
  expect_true(any(grepl("held-out mean outside the mean space of the poisson family", msgs)))
  expect_false(any(grepl("NaN", msgs)))
  expect_output(print(cv))
  # the reasons, on the fold fits
  nbad <- 0L
  for (k in 1:5) {
    test <- foldid == k
    fk <- sparsenal(x[!test, ], y[!test], family = poisson("identity"), lambda = cv$lambda)
    l <- sparsenal:::.cv_fold_loss(fk, x, test, y, NULL, NULL, poisson("identity"), "deviance")
    r <- attr(l, "invalid_eta"); if (is.null(r)) r <- integer(length(l))
    mu <- predict(fk, x[test, ], type = "response")
    expect_identical(r == 3L, apply(mu, 2, function(m) any(m <= 0)))
    ok <- r == 0L
    ref <- apply(mu[, ok, drop = FALSE], 2, function(m) mean(poisson()$dev.resids(y[test], m, 1)))
    expect_equal(as.numeric(l)[ok], unname(ref), tolerance = 1e-12)
    nbad <- nbad + sum(!ok)
  }
  expect_gt(nbad, 0L)
  # held-out rows with zero prior weight do not make a lambda invalid: give the offending rows of one invalid lambda weight 0
  j <- which(r == 3L)[1]
  if (is.na(j)) for (k in 1:5) {
    test <- foldid == k
    fk <- sparsenal(x[!test, ], y[!test], family = poisson("identity"), lambda = cv$lambda)
    r <- attr(sparsenal:::.cv_fold_loss(fk, x, test, y, NULL, NULL, poisson("identity"), "deviance"), "invalid_eta")
    if (!is.null(r) && any(r == 3L)) { j <- which(r == 3L)[1]; break }
  }
  mu <- predict(fk, x[test, ], type = "response")
  wz <- rep(1, n); wz[which(test)[mu[, j] <= 0]] <- 0
  lz <- sparsenal:::.cv_fold_loss(fk, x, test, y, NULL, wz, poisson("identity"), "deviance")
  expect_true(is.finite(lz[j]))
  keep <- wz[test] > 0
  expect_equal(lz[j], mean(poisson()$dev.resids(y[test][keep], mu[keep, j], 1)), tolerance = 1e-12)
  fk$beta[1, 2] <- Inf
  l2 <- sparsenal:::.cv_fold_loss(fk, x, test, y, NULL, NULL, poisson("identity"), "deviance")
  expect_equal(attr(l2, "invalid_eta")[2], 1L)
  expect_true(is.na(l2[2]))
  # Gamma identity: a negative held-out mean is invalid, not clamped
  yg <- rgamma(n, 3, 3 / pmax(1 + 0.15 * x[, 1], 0.2))
  fg <- sparsenal(x[!test, ], yg[!test], family = Gamma("identity"), lambda = cv$lambda)
  lg <- sparsenal:::.cv_fold_loss(fg, x, test, yg, NULL, NULL, Gamma("identity"), "deviance")
  mug <- predict(fg, x[test, ], type = "response")
  expect_identical(is.na(as.numeric(lg)), apply(mug, 2, function(m) any(m <= 0)))
})
