# Negative binomial regression with theta estimated (sparsenal(family = "negbin")).
#
# Model: y_i ~ NB2(mu_i, theta), Var(y_i) = mu_i + mu_i^2 / theta, log link.
# At a fixed lambda the joint objective
#   G(beta, a0, theta) = -(1/n) sum_i w_i loglik_i(mu_i(beta, a0), theta)
#                        + lambda * penalty(beta)
# is convex in (beta, a0) for each theta but not jointly convex in
# (beta, a0, theta). The algorithm alternates, as MASS::glm.nb does without a
# penalty:
#   1. theta_0: the profile maximum likelihood theta of the intercept-only
#      model (the intercept and theta alternated to convergence).
#   2. The lambda grid: the ordinary path at theta_0 (so lambda_max is the
#      head at theta_0, and the path truncation rules fdev, devmax and dfmax
#      decide its length at theta_0).
#   3. At each lambda_k, starting from theta = theta_{k-1}:
#        a. (beta, a0) <- the penalized fit at lambda_k with theta fixed
#           (MASS::negative.binomial(theta), certified as any fixed-theta fit);
#        b. theta_new <- argmax_theta loglik(theta; mu(beta, a0)) by Newton's
#           method on the profile score (.nb_theta_ml);
#        c. stop when the theta block of the Fisher decrement on the log scale
#           is small (.nb_theta_decrement, as fastglm's fit_glm_nb.cpp):
#           with s_u = theta s and I_u = theta^2 I - theta s (score and
#           information in u = log theta at fixed mu), stop when
#           s_u^2 / I_u <= 1e-12 (0.1 + |dev|), dev the NB deviance at theta;
#           where I_u <= 0 the block counts as 0 if |s_u| <= 1e-12 (0.1 + |dev|)
#           (flat in log theta) and as infinite otherwise. Otherwise move to the
#           next theta and return to (a), at most 50 rounds.
#        d. Poisson limit (as fastglm's fastglm-nb.R): when theta exceeds 1e6
#           (or the previous lambda's theta was infinite), the lambda is also
#           fitted as Poisson. Since the penalty does not involve theta, the
#           sign of dh/d(1/theta) at 1/theta = 0 is the sign of -excess, with
#           excess = sum w ((y - mu)^2 - y) at that Poisson fit. If
#           excess <= 0 and the Poisson objective is not above the NB one
#           (the current round's, or the fit at theta = 1e6 when the previous
#           lambda was at theta = Inf), theta = Inf and the Poisson fit is the
#           point at that lambda;
#           if excess > 0, theta restarts from sum(w mu^2) / excess (once per
#           lambda).
#      Step (c) works on u = log theta. The plain step u <- log theta_new
#      never increases the profile objective h(theta) = min_beta G(beta,
#      theta), since theta_new minimizes G(beta(theta), .). Plain alternation
#      converges linearly, with a rate near one when theta and the fit trade
#      off strongly (wide designs), so when two consecutive plain steps point
#      the same way with ratio rho = |step| / |previous step|, the step is
#      lengthened by min(1/(1 - rho), 8) (8 when rho >= 1), with |du| <= 2:
#      the sum of a geometric sequence of steps. A lengthened step whose h is
#      larger than the best h so far is rejected, and the plain step from the
#      best point is taken instead (and always accepted), so h does not
#      increase across rounds beyond the fits' own accuracy.
#      The reported point is (beta, a0) from the last (a) together with the
#      theta it was fitted at. Since the penalty does not involve theta, the
#      pair satisfies the joint stationarity conditions: the (beta, a0)
#      conditions to the fit's certificate tolerance, and the theta condition
#      to the relative profile score reported in nb_theta_score.
# The result is a stationary point of the joint problem, not a certified joint
# minimum. One theta is reported per lambda (nb_theta); nb_theta = Inf marks
# a Poisson-limit point (a Poisson fit, whose log-likelihood, deviance and CV
# loss are the Poisson ones). Finite theta is kept in [1e-8, 1e8].

# Per-observation negative binomial log-likelihood in the lgamma form used by
# MASS (finite for non-integer y, as in MASS::glm.nb's theta.ml and loglik),
# arranged to stay accurate for large theta:
#   lgamma(t + y) - lgamma(t) = lgamma(y) - lbeta(t, y)            (y > 0),
#   t log t - (t + y) log(t + mu) + y log mu
#     = -t log1p(mu / t) - y log1p(t / mu).
# theta is a scalar.
.nb_loglik_obs <- function(y, mu, theta) {
  # theta = Inf: the Poisson log-likelihood, the limit of the expression below.
  if (is.infinite(theta)) return(ifelse(y > 0, y * log(mu), 0) - mu - lgamma(y + 1))
  out <- -theta * log1p(mu / theta) - y * log1p(theta / mu)
  pos <- y > 0
  out[pos] <- out[pos] + lgamma(y[pos]) - lbeta(theta, y[pos]) - lgamma(y[pos] + 1)
  out
}

# Score s and observed information I = -ds/dtheta of the NB log-likelihood in
# theta at fixed mu, summed with weights w. Rows with
# theta > 1e4 max(1, y_i, mu_i) use the series in 1/theta of fastglm
# (inst/include/nb_theta.h): s_i = c2/t^2 + c3/t^3 + c4/t^4 and
# I_i = 2 c2/t^3 + 3 c3/t^4 + 4 c4/t^5 with
#   c2 = (y - (y - mu)^2)/2,
#   c3 = y(y - 1)(2y - 1)/6 + 2 mu^3/3 - y mu^2,
#   c4 = -y^2 (y - 1)^2/4 - 3 mu^4/4 + y mu^3,
# from the expansions of digamma(t + y) - digamma(t), log1p(mu/t) and
# (mu - y)/(t + mu) (the 1/t terms cancel). The direct form loses about
# eps log(t) absolutely per row, while the summed score is of order
# |sum w((y - mu)^2 - y)| / t^2; its relative error therefore grows as t^2.
# The series' per-row truncation error is of order m^5/t^5,
# m = max(1, y, mu). On the checks in N1work/fix3_score.R (n = 500) the
# direct score is off by 2e-2 at t = 1e6 and has the wrong sign from 1e7,
# the series is accurate to 1e-12 or better from t = 3e5 up, and the two
# agree to about 1e-6 near t = 1e4 m, where the switch is (fastglm's choice).
.nb_theta_score_info <- function(y, mu, w, theta) {
  big <- theta > 1e4 * pmax(1, y, mu)
  s <- numeric(length(y)); I <- s
  if (any(!big)) {
    yb <- y[!big]; mb <- mu[!big]
    s[!big] <- digamma(theta + yb) - digamma(theta) - log1p(mb / theta) + (mb - yb) / (mb + theta)
    I[!big] <- -trigamma(theta + yb) + trigamma(theta) - 1 / theta + 2 / (mb + theta) -
      (yb + theta) / (mb + theta)^2
  }
  if (any(big)) {
    yb <- y[big]; mb <- mu[big]
    c2 <- (yb - (yb - mb)^2) / 2
    c3 <- yb * (yb - 1) * (2 * yb - 1) / 6 + 2 * mb^3 / 3 - yb * mb^2
    c4 <- -yb^2 * (yb - 1)^2 / 4 - 3 * mb^4 / 4 + yb * mb^3
    s[big] <- (c2 + (c3 + c4 / theta) / theta) / theta^2
    I[big] <- (2 * c2 + (3 * c3 + 4 * c4 / theta) / theta) / theta^3
  }
  c(score = sum(w * s), info = sum(w * I))
}

# Theta block of the Fisher decrement on the log scale (step (c) above). The
# stop bounds the log-likelihood gain left in theta, not theta itself: where
# the likelihood in theta is flat (large theta, large standard error) the
# remaining theta error is larger (about 1e-5 relative at a 65% standard
# error) though statistically immaterial.
.nb_theta_decrement <- function(y, mu, w, theta, dev, tol = 1e-12) {
  si <- .nb_theta_score_info(y, mu, w, theta)
  su <- theta * si[["score"]]; Iu <- theta^2 * si[["info"]] - su
  # at a bound with the score pointing out, the bound is where theta stops
  if ((theta >= 1e8 * (1 - 1e-12) && su > 0) || (theta <= 1e-8 * (1 + 1e-12) && su < 0))
    return(0)
  if (is.finite(Iu) && Iu > 0) return(su^2 / Iu)
  if (abs(su) <= tol * (0.1 + abs(dev))) 0 else Inf
}

# Profile maximum likelihood theta given fitted means mu, on u = log theta in
# [log 1e-8, log 1e8]. Start: theta0, or the moment estimate
# sum(w) / sum(w (y/mu - 1)^2) (MASS::theta.ml's start). Each iteration takes
# the Newton step in u when the log-likelihood is concave there and a unit
# step in the direction of the score otherwise, limits |du| <= 2, and halves
# it until the log-likelihood does not decrease, so the iterates ascend from
# any start. At a bound the iteration stops only when the score points out of
# the interval (the bound is then the maximizer on the interval; at 1e8, the
# Poisson limit). Stops when |du| <= tol or no ascent step is found.
# Returns theta, the iterations, and the score per unit weight at theta.
.nb_theta_ml <- function(y, mu, w, theta0 = NULL, tol = 1e-10, maxit = 200L) {
  ll <- function(th) sum(w * .nb_loglik_obs(y, mu, th))
  score <- function(th) .nb_theta_score_info(y, mu, w, th)[["score"]]
  info <- function(th) .nb_theta_score_info(y, mu, w, th)[["info"]]
  umin <- log(1e-8); umax <- log(1e8)
  th <- theta0
  if (is.null(th) || !is.finite(th) || th <= 0)
    th <- sum(w) / sum(w * (y / mu - 1)^2)
  if (!is.finite(th) || th <= 0) th <- 1
  u <- min(max(log(th), umin), umax); th <- exp(u)
  l0 <- ll(th)
  it <- 0L
  for (it in seq_len(maxit)) {
    s <- score(th)
    if (!is.finite(s) || s == 0) break
    su <- th * s                                # dl/du
    cu <- th * s - th^2 * info(th)              # d2l/du2
    du <- if (is.finite(cu) && cu < 0) -su / cu else sign(su)
    if (!is.finite(du) || sign(du) != sign(su)) du <- sign(su)
    du <- max(-2, min(2, du))
    du <- min(max(du, umin - u), umax - u)
    if (du == 0) break                          # at a bound, score pointing out
    accepted <- FALSE
    for (b in seq_len(60L)) {
      ln <- ll(exp(u + du))
      if (is.finite(ln) && ln >= l0) { accepted <- TRUE; break }
      du <- du / 2
    }
    if (!accepted) break
    u <- u + du; th <- exp(u); l0 <- ln
    if (abs(du) <= tol) break
  }
  list(theta = th, iter = it, score = score(th) / sum(w))
}

# Profile objective of (c): -(1/n) sum_i w_i log NB(y_i; theta, mu_i) plus the
# fit's penalty value, with w normalized to mean one (the fit's loss is
# deviance / (2n) on the same weights, which differs from the first term by a
# function of theta alone).
.nb_profile_objective <- function(y, mu, wn, theta, penalty_value) {
  -sum(wn * .nb_loglik_obs(y, mu, theta)) / length(y) + sum(penalty_value)
}

# Intercept-only start: alternate the null intercept and theta, starting
# theta from the moment estimate.
.nb_theta_null <- function(y, w, off) {
  th <- NULL
  for (it in seq_len(100L)) {
    spec <- glm_family_spec(MASS::negative.binomial(th %||% 1, link = "log"))
    a0 <- .glm_null_intercept(y, spec, w, off)
    mu <- exp(a0 + off)
    thn <- .nb_theta_ml(y, mu, w, th)$theta
    if (!is.null(th) && abs(thn / th - 1) <= 1e-8) { th <- thn; break }
    th <- thn
  }
  th
}

# Splice per-lambda fields of single-lambda fits into the template path fit:
# vectors of length nl, matrices with nl columns and data frames with nl rows
# whose single-lambda counterparts have length one (one column, one row).
.splice_lambda_fields <- function(template, parts) {
  nl <- length(template$lambda)
  for (nm in setdiff(names(template), c("lambda", "call", "fit_spec"))) {
    v <- template[[nm]]
    pv <- lapply(parts, function(f) f[[nm]])
    if (is.data.frame(v) && nrow(v) == nl &&
        all(vapply(pv, function(z) is.data.frame(z) && nrow(z) == 1L, logical(1)))) {
      cols <- unique(unlist(lapply(pv, names)))
      pv <- lapply(pv, function(z) { z[setdiff(cols, names(z))] <- NA; z[cols] })
      template[[nm]] <- do.call(rbind, pv)
      rownames(template[[nm]]) <- NULL
    } else if (is.matrix(v) && ncol(v) == nl &&
               all(vapply(pv, function(z) is.matrix(z) && ncol(z) == 1L &&
                            nrow(z) == nrow(v), logical(1)))) {
      m <- do.call(cbind, pv); dimnames(m) <- dimnames(v); template[[nm]] <- m
    } else if (is.atomic(v) && is.null(dim(v)) && length(v) == nl &&
               all(vapply(pv, function(z) is.atomic(z) && is.null(dim(z)) &&
                            length(z) == 1L, logical(1)))) {
      template[[nm]] <- unlist(pv, use.names = FALSE)
    }
  }
  template
}

.negbin_penalties <- c("lasso", "sgl", "group", "genlasso")

.sparsenal_negbin <- function(args, call) {
  if (!requireNamespace("MASS", quietly = TRUE))
    stop("family = 'negbin' requires the MASS package", call. = FALSE)
  penalty <- args$penalty %||% "lasso"
  if (!penalty[1] %in% .negbin_penalties)
    stop(sprintf(paste0("family = 'negbin' (theta estimated) supports penalty %s; ",
                        "for other penalties pass a fixed theta with ",
                        "MASS::negative.binomial(theta)."),
                 paste(sprintf("'%s'", .negbin_penalties), collapse = ", ")), call. = FALSE)
  if (identical(tolower((args$engine %||% "cpp")[1]), "r"))
    stop("family = 'negbin' requires engine = 'cpp'", call. = FALSE)
  if (!is.null(args$warm_beta))
    stop("family = 'negbin' does not take warm_beta", call. = FALSE)
  x <- args$x
  if (is.null(x)) stop("family = 'negbin' requires a design x", call. = FALSE)
  if (inherits(x, "sparsenal_fold_rows")) x <- .cv_fold_rows_x(x)
  if (!methods::is(x, "sparseMatrix")) x <- .validate_x(x)
  y <- .validate_y(args$y, "negbin")
  n <- length(y)
  if (nrow(x) != n)
    stop(sprintf("length(y) = %d does not match the number of rows of x = %d",
                 n, nrow(x)), call. = FALSE)
  obs <- .validate_observation_args(args$weights, args$offset, n)
  .validate_response_degeneracy(y, "negbin", obs$weights)
  w <- obs$weights %||% rep(1, n); off <- obs$offset %||% rep(0, n)
  wn <- w * n / sum(w)
  args$x <- x; args$y <- y; args$family <- NULL
  nb <- function(th) MASS::negative.binomial(th, link = "log")

  theta0 <- .nb_theta_null(y, w, off)
  # Only the grid of this path is used; its fits are replaced below, so its
  # convergence warnings do not describe the returned fit.
  fit0 <- suppressWarnings(do.call(.sparsenal_fit, c(args, list(family = nb(theta0)))))
  lambda <- fit0$lambda; nl <- length(lambda)
  # The single-lambda fits take the grid; the path controls applied to the
  # grid already (an explicit lambda turns them off unless supplied).
  one <- args[setdiff(names(args), c("lambda", "nlambda", "lambda_min_ratio",
                                     "lambda.min.ratio", "dfmax", "pmax", "fdev", "devmax"))]
  parts <- vector("list", nl)
  theta <- numeric(nl); iters <- integer(nl); conv <- logical(nl)
  score <- numeric(nl); passes <- integer(nl)
  th <- theta0
  # Decrement tolerance (step (c)). 1e-12 matches MASS::glm.nb's theta to
  # 5e-7 relative or better on the regression designs, where the likelihood
  # in theta is steep (1e-10 left 2e-5; fastglm uses 1e-7), at about 0.4 more
  # rounds per lambda on the tall path (N1work/fix3_tol.R). Where it is flat
  # (large theta, standard error of theta comparable to theta) the agreement
  # can be about 1e-5 (theta 43.8 with a 65% standard error: 7e-6),
  # statistically immaterial. The option is for tolerance studies only.
  dec_tol <- getOption("sparsenal.negbin_decrement_tol", 1e-12)
  nb_dev <- function(mu, t) sum(w * MASS::negative.binomial(t)$dev.resids(y, mu, 1))
  # The lambda fitted as Poisson; excess = sum w((y - mu)^2 - y) at that fit.
  fit_poisson <- function(k) {
    fp <- suppressWarnings(do.call(.sparsenal_fit, c(one, list(family = stats::poisson(), lambda = lambda[k]))))
    mp <- as.numeric(predict(fp, x, type = "response", newoffset = off))
    list(fit = fp, excess = sum(w * ((y - mp)^2 - y)), musq = sum(w * mp^2),
         h = .nb_profile_objective(y, mp, wn, Inf, fp$penalty_value),
         passes = as.integer(sum(fp$npasses)))
  }
  restart_theta <- function(P) min(1e8, max(1e-8, P$musq / P$excess))
  for (k in seq_len(nl)) {
    fk <- NULL; ok <- FALSE; tot <- 0L; pois <- NULL; P <- NULL
    best <- NULL; prev_step <- NA_real_; lengthened <- FALSE; r <- 0L
    # Previous lambda at theta = Inf: the Poisson test first. With excess <= 0
    # the Poisson fit is accepted only if its objective is not above that of
    # the NB fit at theta = 1e6 (the first round below, entry_check), the same
    # rule as the in-loop test; with excess > 0 theta restarts.
    entry_check <- FALSE
    if (is.infinite(th)) {
      P <- fit_poisson(k); tot <- tot + P$passes
      if (P$excess <= 0) { th <- 1e6; entry_check <- TRUE } else th <- restart_theta(P)
    }
    if (is.null(pois)) {
      u <- log(th)
      for (r in seq_len(50L)) {
        fr <- suppressWarnings(do.call(.sparsenal_fit, c(one, list(family = nb(exp(u)), lambda = lambda[k]))))
        tot <- tot + as.integer(sum(fr$npasses))
        mu <- as.numeric(predict(fr, x, type = "response", newoffset = off))
        h <- .nb_profile_objective(y, mu, wn, exp(u), fr$penalty_value)
        if (entry_check) {
          entry_check <- FALSE
          if (P$h <= h) { pois <- P; ok <- TRUE; break }
        }
        if (lengthened && !(h <= best$h + 1e-12 * abs(best$h))) {
          # Rejected lengthened step: the plain step from the best point.
          u <- min(best$t, log(1e8)); prev_step <- NA_real_; lengthened <- FALSE
          next
        }
        dev <- nb_dev(mu, exp(u))
        if (.nb_theta_decrement(y, mu, w, exp(u), dev, dec_tol) <= dec_tol * (0.1 + abs(dev))) {
          best <- list(u = u, h = h, t = u, fit = fr); ok <- TRUE; break
        }
        t <- log(.nb_theta_ml(y, mu, w, exp(u))$theta)
        best <- list(u = u, h = h, t = t, fit = fr)
        if (is.null(P) && max(u, t) > log(1e6)) {
          # Poisson-limit test (step (d)), once per lambda.
          P <- fit_poisson(k); tot <- tot + P$passes
          if (P$excess <= 0 && P$h <= h) { pois <- P; ok <- TRUE; break }
          if (P$excess > 0) {
            u <- log(restart_theta(P)); prev_step <- NA_real_; lengthened <- FALSE
            next
          }
        }
        step <- t - u; lengthened <- FALSE
        # rho compares this plain step with the previous one; after a lengthened
        # step the two residuals are not successive plain iterates, so rho is a
        # heuristic rate, not the plain map's contraction rate. The h-rejection
        # above keeps a poor lengthening harmless.
        if (is.finite(prev_step) && sign(step) == sign(prev_step)) {
          lengthened <- TRUE
          rho <- abs(step) / abs(prev_step)
          step <- sign(step) * min(2, abs(step) * (if (rho < 1) min(1 / (1 - rho), 8) else 8))
        }
        prev_step <- t - u
        u <- min(u + step, log(1e8))
      }
    } else ok <- TRUE
    if (!is.null(pois)) {
      parts[[k]] <- pois$fit; th <- Inf; score[k] <- NA_real_
    } else {
      fk <- best$fit; th <- exp(best$u)
      # Report the theta the coefficients were fitted at, and its profile score.
      mu <- as.numeric(predict(fk, x, type = "response", newoffset = off))
      parts[[k]] <- fk
      score[k] <- .nb_theta_score_info(y, mu, w, th)[["score"]] / sum(w)
    }
    theta[k] <- th; iters[k] <- r; conv[k] <- ok
    passes[k] <- tot
  }
  ninf <- sum(is.infinite(theta))
  if (ninf)
    warning(warningCondition(sprintf(paste0("family = 'negbin': theta is infinite (the ",
                           "Poisson limit: no overdispersion) at %d of %d lambda values; those ",
                           "points are Poisson fits (nb_theta = Inf)."), ninf, nl),
                           class = "sparsenal_negbin_theta_infinite"))
  capped <- sum(is.finite(theta) & theta >= 1e8)
  if (capped)
    warning(sprintf(paste0("family = 'negbin': theta reached its upper bound 1e8 (the ",
                           "Poisson limit) at %d of %d lambda values; consider family = 'poisson'."),
                    capped, nl), call. = FALSE)
  if (any(!conv))
    warning(sprintf(paste0("family = 'negbin': the theta alternation did not converge ",
                           "in 50 rounds at %d of %d lambda values; inspect fit$nb_theta_converged."),
                    sum(!conv), nl), call. = FALSE)
  out <- .splice_lambda_fields(fit0, parts)
  # One summary warning in place of the single-lambda fits' own warnings.
  if (any(!out$certified))
    warning(sprintf(paste0("family = 'negbin': %d of %d lambda values are not certified at ",
                           "their theta (max KKT %.2e, tol %.2e); inspect fit$certified and fit$kkt."),
                    sum(!out$certified), nl, max(out$kkt[!out$certified], na.rm = TRUE), out$tol %||% NA_real_),
            call. = FALSE)
  out$npasses <- passes
  out$family <- "negbin"
  out$nb_theta <- theta
  out$nb_theta_rounds <- iters
  out$nb_theta_converged <- conv
  out$nb_theta_score <- score
  # Null deviance at each lambda's own theta (intercept-only fit, offset
  # included), so 1 - deviance / nulldev compares deviances at one theta.
  out$nulldev <- vapply(theta, function(t)
    .compute_nulldev(y, if (is.finite(t)) nb(t) else stats::poisson(), obs$weights, obs$offset),
    numeric(1))
  # Theta alternation status in the generic convergence fields.
  out$converged <- out$converged & conv
  if (!is.null(out$theta_converged)) out$theta_converged <- conv
  if (!is.null(out$joint_converged)) out$joint_converged <- out$joint_converged & conv
  if (!is.null(out$stopping_reason))
    out$stopping_reason[!conv] <- "theta_alternation_limit"
  out$call <- call
  # Only the log link of this object is used (predict); theta is per lambda.
  out$fit_spec$family <- nb(if (any(is.finite(theta))) theta[max(which(is.finite(theta)))] else 1)
  out$fit_spec$theta_estimated <- TRUE
  out$fit_spec$nb_theta0 <- theta0
  out$fit_spec$lambda <- lambda
  out
}
