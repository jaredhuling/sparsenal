# TWIN penalty across GLM families (binomial / poisson / Gamma).
#
# NOTE on the binomial "matched-objective vs twin" gate. The `twin` package does
# NOT implement any non-Gaussian family -- its family = "binomial" branch is a
# literal stop("Binomial not implemented yet") (twin/R/coord_two_mtns.R). So a
# twin binomial reference is impossible. Instead we build an INDEPENDENT,
# converged reference for the IDENTICAL penalized-binomial objective and require
# sparsenal to be no worse. sparsenal's GLM convention (glm_solve.h) minimizes
#   (1/2n) deviance + lambda * sum_j rho(|beta_std_j|),   beta_std_j = beta_j*sd_j
# and for binomial/logit (1/2n)*deviance == mean(log1p(exp(eta)) - y*eta) exactly
# (= -loglik/n), so the objective below IS sparsenal's own objective with the
# path lambda used directly (no scaleY bridge: binomial has no y scaling). The
# reference is an independent Nelder-Mead polish of that same objective from
# several starts (the C++ engine is semismooth-Newton + FISTA; optim's simplex is
# a genuinely different optimizer), taking the best objective found -- so the gate
# fails iff sparsenal's returned point can be beaten by more than 1e-4, i.e. iff
# the driver stalled short of its local optimum (the merit-discontinuity risk).

test_that("TWIN binomial reaches an objective no worse than an independent converged reference (matched objective)", {
  set.seed(31); n <- 300; p <- 40; s <- 4; tau <- 0.15
  Z <- matrix(rnorm(n*p), n, p); common <- rnorm(n)
  X <- (Z + 0.6*common) %*% diag(runif(p, 0.3, 1.5))
  act <- sort(sample(p, s)); bt <- numeric(p); bt[act] <- runif(s, .6, 1.4) * sample(c(-1,1), s, TRUE)
  y <- rbinom(n, 1, plogis(as.numeric(X %*% bt)))
  sdj <- sqrt(colSums(scale(X, center = TRUE, scale = FALSE)^2) / n)
  rho <- local({ m <- 4*tau/3; d <- 32*tau/27
    function(b) if (b <= 0) 0 else if (b <= m) 1 - ((b - tau)/tau)^2 else d / b })
  # -loglik/n + standardized-coef twin.a penalty == sparsenal's own binomial objective.
  obj <- function(a0, beta) {
    e <- a0 + X %*% beta
    as.numeric(mean(log1p(exp(e)) - y * e) + lam * sum(vapply(abs(beta) * sdj, rho, numeric(1))))
  }

  # sparsenal path; pick a mid rung with a nonempty support.
  path <- sparsenal(X, y, penalty = "twin.a", tau = tau, family = "binomial",
                    nlambda = 40, tol = 1e-7)
  k <- 15; lam <- path$lambda[k]
  fit <- list(a0 = path$a0[k], beta = as.numeric(path$beta[, k]), kkt = path$kkt[k])

  o_ss <- obj(fit$a0, fit$beta)

  # Independent converged reference: Nelder-Mead polish of the SAME objective over
  # (intercept, active coefficients), from several starts; best objective wins.
  supp <- union(which(fit$beta != 0), act)
  polish <- function(a0_start, beta_start) {
    if (length(supp) == 0L) {
      o <- optimize(function(a0) obj(a0, numeric(p)), c(-10, 10), tol = 1e-10)
      return(o$objective)
    }
    par0 <- c(a0_start, beta_start[supp])
    f <- function(par) { b <- numeric(p); b[supp] <- par[-1]; obj(par[1], b) }
    op <- optim(par0, f, method = "Nelder-Mead",
                control = list(maxit = 20000, reltol = 1e-12))
    op$value
  }
  o_ref <- min(
    polish(fit$a0, fit$beta),                 # same basin as sparsenal
    polish(fit$a0, bt),                       # true-signal start
    polish(0, numeric(p))                     # cold start
  )

  expect_lte(o_ss, o_ref + 1e-4)
  expect_lt(fit$kkt, 1e-6)
  expect_false(is.na(fit$kkt))
})

test_that("TWIN poisson + Gamma(log): KKT-clean paths, path-level support recovery (well-conditioned)", {
  set.seed(5); n <- 300; p <- 60; s <- 5
  X <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 1.2))
  act <- sort(sample(p, s))
  for (cs in list(list(fam="poisson", b=0.5, off=-1.0, l0=25),
                  list(fam=Gamma("log"), b=0.5, off=0.5, l0=25))) {
    bt <- numeric(p); bt[act] <- cs$b * sample(c(-1,1), s, TRUE)
    eta <- as.numeric(X %*% bt) + cs$off
    y <- if (identical(cs$fam, "poisson")) rpois(n, exp(eta)) else rgamma(n, shape=2, scale=exp(eta)/2)
    fit <- sparsenal(X, y, penalty = "twin.a", tau = 0.15, family = cs$fam, nlambda = cs$l0, tol = 1e-7)
    expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
    TP <- vapply(seq_len(ncol(fit$beta)), function(j) sum(fit$beta[act, j] != 0), integer(1))
    expect_equal(max(TP), as.integer(s))            # recovers all true signals somewhere on the path
  }
})

test_that("twin.a GLM path is materially faster than a naive bound while staying KKT-clean", {
  skip_on_cran()
  set.seed(5); n <- 400; p <- 200
  X <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 1.2)); act <- sort(sample(p, 6))
  b <- numeric(p); b[act] <- 0.5 * sample(c(-1,1), 6, TRUE)
  y <- rbinom(n, 1, plogis(as.numeric(X %*% b)))
  t0 <- proc.time()[3]
  fit <- sparsenal(X, y, penalty="twin.a", tau=0.15, family="binomial", nlambda=12, tol=1e-7)
  el <- proc.time()[3] - t0
  expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
  expect_lt(el, 30)   # was ~100s+ pre-fix at this size; a generous but real ceiling
})

test_that("twin GLM meets the KKT gate at the default tolerance on a CRAN-sized path", {
  set.seed(29)
  n <- 100; p <- 20
  X <- matrix(rnorm(n * p), n, p)
  b <- c(0.7, -0.6, 0.5, rep(0, p - 3))
  y <- rbinom(n, 1, plogis(as.numeric(X %*% b)))
  fit <- sparsenal(
    X, y, penalty = "twin.a", tau = 0.15, family = "binomial", nlambda = 6
  )
  expect_lt(max(fit$kkt), 1e-6)
  expect_false(anyNA(fit$kkt))
})

test_that("twin GLM stays under the 1e-6 KKT gate at the DEFAULT tol (=1e-6)", {
  skip_on_cran()
  # The fallback-skip acceptance threshold relaxes toward tol; at the package
  # default tol = 1e-6 it must still deliver max(kkt) < 1e-6 (regression guard for
  # the accept_tol/back_tol absolute-gate cap). Uses several seeds because the
  # near-boundary behaviour is data-dependent.
  for (seed in c(3, 11, 29)) {
    set.seed(seed); n <- 300; p <- 120
    X <- matrix(rnorm(n*p), n, p) %*% diag(runif(p, 0.4, 1.2)); act <- sort(sample(p, 6))
    b <- numeric(p); b[act] <- 0.6 * sample(c(-1,1), 6, TRUE)
    y <- rbinom(n, 1, plogis(as.numeric(X %*% b)))
    for (pen in c("twin.a", "twin.b")) {
      fit <- sparsenal(X, y, penalty = pen, tau = 0.15, family = "binomial", nlambda = 25)  # DEFAULT tol
      expect_lt(max(fit$kkt), 1e-6)
      expect_false(anyNA(fit$kkt))
    }
  }
})
