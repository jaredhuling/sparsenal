brute_prox <- function(z, t, tau, rho) {
  # global argmin of 0.5*(b-z)^2 + t*rho(b) on a dense grid + the 0 candidate
  # A 50k grid is finer than the 5e-4 assertion tolerance even in the widest
  # interval below; the former 400k grid added tens of CRAN seconds without
  # changing which global basin wins.
  bg <- seq(0, abs(z) + 3 * t / tau + 5 * tau, length.out = 50000)
  L  <- 0.5 * (bg - abs(z))^2 + t * vapply(bg, rho, numeric(1))
  b  <- bg[which.min(L)]
  if (0.5 * abs(z)^2 <= min(L)) b <- 0
  sign(z) * b
}
rho_a <- function(tau) { m <- 4*tau/3; d <- 32*tau/27
  function(b) if (b == 0) 0 else if (b <= m) 1 - ((b - tau)/tau)^2 else d / b }
rho_b <- function(tau) { m <- 1.5*tau; d <- 2*tau
  function(b) if (b == 0) 0 else if (b < m) 1 - ((b - tau)/tau)^2
              else if (b <= d) ((b - d)/tau)^2 + 0.5 else 0.5 }
rho_e <- function(tau) function(b) { u <- exp(-b/tau); u * (1 - u) }

test_that("TWIN prox matches the brute-force global argmin (all variants, incl. t > tau^2/2)", {
  skip_on_cran()
  for (cfg in list(list(v=0L, tau=0.5, rho=rho_a), list(v=1L, tau=0.5, rho=rho_b),
                   list(v=2L, tau=0.5, rho=rho_e),
                   list(v=0L, tau=0.15, rho=rho_a),   # t > tau^2/2 regime below
                   list(v=1L, tau=0.15, rho=rho_b), list(v=2L, tau=0.15, rho=rho_e))) {
    rho <- cfg$rho(cfg$tau)
    for (t in c(0.005, 0.05, 0.3)) {                  # spans t <, ~, >> tau^2/2
      arg <- c(0.01, 0.1, 0.3, 0.7, 1.5, 4.0, -0.4, -2.0)
      got <- sparsenal:::.twin_prox_check(arg, variant = cfg$v, tau = cfg$tau, t = t)
      ref <- vapply(arg, brute_prox, numeric(1), t = t, tau = cfg$tau, rho = rho)
      expect_equal(got$prox, ref, tolerance = 5e-4,
                   label = sprintf("v=%d tau=%g t=%g", cfg$v, cfg$tau, t))
    }
  }
})
test_that("TWIN prox Jacobian matches central differences on the active set", {
  for (v in 0:2) {
    tau <- 0.5; t <- 0.05; h <- 1e-6
    arg <- c(0.3, 0.7, 1.5, 4.0, -2.0)
    got <- sparsenal:::.twin_prox_check(arg, variant = v, tau = tau, t = t)
    num <- vapply(arg, function(a) {
      p1 <- sparsenal:::.twin_prox_check(a + h, variant = v, tau = tau, t = t)$prox
      p0 <- sparsenal:::.twin_prox_check(a - h, variant = v, tau = tau, t = t)$prox
      (p1 - p0) / (2 * h) }, numeric(1))
    keep <- got$prox != 0 & abs(num) > 1e-8       # skip the selection jump itself
    expect_equal(got$jac[keep], num[keep], tolerance = 1e-3)
  }
})
test_that("TWIN Gaussian path: KKT-clean, sparse-to-dense, lambda_max gives the zero model", {
  set.seed(9); n <- 200; p <- 80; s <- 6
  X <- matrix(rnorm(n * p), n, p) %*% diag(runif(p, 0.5, 2))
  act <- sort(sample(p, s)); bt <- numeric(p); bt[act] <- runif(s, .5, 2) * sample(c(-1, 1), s, TRUE)
  y <- as.numeric(X %*% bt + rnorm(n, sd = 0.5))
  for (pen in c("twin.a", "twin.b")) {
    fit <- sparsenal(X, y, penalty = pen, tau = 0.15, nlambda = 10, tol = 1e-7)
    expect_lt(max(fit$kkt), 1e-6); expect_false(anyNA(fit$kkt))
    nz1 <- sum(as.numeric(fit$beta[, 1]) != 0)
    expect_equal(nz1, 0) # certified zero-model head
    expect_gt(sum(as.numeric(fit$beta[, ncol(fit$beta)]) != 0), 0) # path densifies
  }
})

test_that("Gaussian TWIN reaches the reference objective at a common response scale", {
  # The reference program standardizes y and sparsenal centers it. With a
  # response of unit population standard deviation, the two programs apply
  # the same penalty to abs(beta[j]) * sdj[j] at the same value of lambda.
  # Keep the original comparison seed and specify the random number generators.
  withr::local_preserve_seed()
  set.seed(123L, kind = "Mersenne-Twister", normal.kind = "Inversion",
           sample.kind = "Rejection")
  n <- 200L
  p <- 60L
  s <- 5L
  tau <- 0.15
  Z <- matrix(rnorm(n * p), n, p)
  common <- rnorm(n)
  X <- (Z + 0.7 * common) %*% diag(runif(p, 0.2, 3))
  act <- sort(sample(p, s))
  bt <- numeric(p)
  bt[act] <- runif(s, .5, 2) * sample(c(-1, 1), s, TRUE)
  y <- as.numeric(X %*% bt + rnorm(n, sd = 0.5))
  y <- (y - mean(y)) / sqrt(sum((y - mean(y))^2) / n)
  sdj <- sqrt(colSums(scale(X, center = TRUE, scale = FALSE)^2) / n)

  # Column 20 of the Gaussian path from twin 0.0.1, function twin(),
  # penalty = "twin.a", tau = 0.15, nlambda = 40, tol = 1e-10, maxit = 100000.
  # All 40 fits completed. Storing the result keeps this check reproducible
  # on machines where the reference program is unavailable.
  lam <- 0.0024340391248713726
  a_ref <- 0.010664429990826962
  b_ref <- numeric(p)
  b_ref[c(9, 23, 25, 26, 32)] <- c(
    0.15589363985924246, 0.16393828460264365, 0.18415164747890594,
    0.31581663135131532, 0.06134477993136353
  )
  objective <- function(a0, beta) {
    r <- y - a0 - X %*% beta
    sum(r^2) / (2 * n) + lam * sum(vapply(abs(beta) * sdj, rho_a(tau), numeric(1)))
  }
  ref <- objective(a_ref, b_ref)
  expect_equal(ref, 0.011118087978213816, tolerance = 1e-8)
  fit <- sparsenal(X, y, penalty = "twin.a", tau = tau, lambda = lam, tol = 1e-8)
  # Distinct stationary points can give different values of the objective.
  expect_lte(objective(fit$a0, as.numeric(fit$beta)), ref + 1e-6)
  expect_true(all(fit$certified))
  expect_lt(max(fit$kkt), 1e-6)
})
