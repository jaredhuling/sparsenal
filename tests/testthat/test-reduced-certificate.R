# The certificate from the columns that are not at zero, with bounds for the
# others (ReducedCertificate in src/coef_certificate.cpp), equals the full one.

full_certificate <- function(expr) withr::with_envvar(c(SSNAL_GLM_SCORE_BOUNDS = "0"), expr)

certificate_data <- function(seed, n = 120, p = 600) {
  set.seed(seed)
  x <- scale(matrix(rnorm(n * p), n)) * sqrt(n / (n - 1))
  x <- matrix(as.numeric(x), n)
  list(x = x, eta = as.numeric(x[, 1:6] %*% rep(c(1, -1), 3)), g = rep(seq_len(p / 3), each = 3) - 1L)
}

test_that("Gaussian gaps agree for coordinate and group penalties", {
  d <- certificate_data(20270601)
  n <- nrow(d$x); p <- ncol(d$x)
  y <- d$eta + rnorm(n)
  A <- d$x / sqrt(n); b <- (y - mean(y)) / sqrt(n)
  for (pen in c("sgl", "groupmcp", "grouptwin.b", "mcp", "twin.b")) {
    group <- pen %in% c("sgl", "groupmcp", "grouptwin.b")
    a <- list(x = d$x, y = y, penalty = pen, nlambda = 15, lambda.min.ratio = 0.1)
    if (group) a$groups <- d$g + 1L
    fit <- do.call(sparsenal, a)
    # Coefficients a little off the solution as well, whose gap is not small.
    for (off in c(1, 1.001)) {
      cargs <- if (group) .coef_args(pen, p, d$g, rep(sqrt(3), p / 3)) else .coef_args(pen, p)
      run <- function() .coef_certify_gaussian(A, NULL, b, fit$lambda, as.matrix(fit$beta) * off,
                                               rep(0, length(fit$lambda)), cargs, 1e-6, polish = FALSE)
      new <- run(); old <- full_certificate(run())
      expect_equal(new$gap, old$gap, tolerance = 1e-7, info = paste(pen, off))
      expect_equal(new$rss, old$rss, tolerance = 1e-10, info = paste(pen, off))
    }
  }
})

test_that("GLM fits with group penalties have the same gaps", {
  d <- certificate_data(20270611)
  y <- list(binomial = rbinom(120, 1, plogis(d$eta)), poisson = rpois(120, exp(0.4 * d$eta)))
  for (f in names(y)) for (pen in c("sgl", "groupmcp")) {
    run <- function() sparsenal(d$x, y[[f]], family = f, penalty = pen, groups = d$g + 1L, nlambda = 12, lambda.min.ratio = 0.3)
    new <- run(); old <- full_certificate(run())
    expect_equal(new$certified, old$certified, info = paste(f, pen))
    expect_equal(new$objective, old$objective, tolerance = 1e-9, info = paste(f, pen))
  }
})
