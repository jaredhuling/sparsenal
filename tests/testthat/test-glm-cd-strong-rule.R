test_that("GLM CD sequential screening is certified independently of predecessor", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  set.seed(2708)
  n <- 180
  p <- 60
  x <- matrix(rnorm(n * p), n, p)

  cases <- list(
    binomial = rbinom(
      n, 1, plogis(0.2 + x[, 1] - 0.8 * x[, 2] + 0.5 * x[, 3])
    ),
    poisson = rpois(
      n, exp(0.2 + 0.35 * x[, 1] - 0.25 * x[, 2])
    )
  )
  controls <- list(
    sieve = FALSE, glm_method = "cd", tol = 1e-9,
    fdev = 0, devmax = 2, dfmax = -1, pmax = -1
  )

  for (family in names(cases)) {
    y <- cases[[family]]
    head <- do.call(
      sparsenal,
      exported_args(c(list(x = x, y = y, family = family, nlambda = 2), controls))
    )
    lambda_max <- head$lambda[1]

    gradual <- do.call(
      sparsenal,
      exported_args(c(list(x = x, y = y, family = family,
             lambda = lambda_max * c(1, 0.9, 0.5)), controls))
    )
    direct <- do.call(
      sparsenal,
      exported_args(c(list(x = x, y = y, family = family,
             lambda = lambda_max * c(1, 0.5)), controls))
    )

    # The target lambda sees different sequential-rule thresholds in the two
    # paths. The unscreened KKT pass must recover the same certified solution.
    expect_lt(max(abs(gradual$beta[, 3] - direct$beta[, 2])), 1e-7,
              label = paste(family, "coefficient difference"))
    expect_lt(abs(gradual$a0[3] - direct$a0[2]), 1e-7,
              label = paste(family, "intercept difference"))
    expect_lt(gradual$kkt[3], 1e-8,
              label = paste(family, "gradual-path KKT"))
    expect_lt(direct$kkt[2], 1e-8,
              label = paste(family, "direct-path KKT"))
  }
})

test_that("safeguarded Anderson acceleration preserves the certified CD target", {
  withr::local_envvar(c(SSNAL_GLM_ACTIVE_NEWTON = "0"))   # the coordinate-descent engine
  old <- Sys.getenv("SSNAL_GLM_AA", unset = NA_character_)
  on.exit({
    if (is.na(old)) Sys.unsetenv("SSNAL_GLM_AA")
    else Sys.setenv(SSNAL_GLM_AA = old)
  }, add = TRUE)

  set.seed(2801)
  n <- 220
  p <- 80
  x <- matrix(rnorm(n * p), n, p)
  eta <- -0.2 + x[, 1] - 0.7 * x[, 2] + 0.4 * x[, 3]
  controls <- list(
    x = x, sieve = FALSE, glm_method = "cd", tol = 1e-8,
    fdev = 0, devmax = 2, dfmax = -1, pmax = -1
  )

  for (family in c("binomial", "poisson")) {
    y <- if (family == "binomial") {
      rbinom(n, 1, plogis(eta))
    } else {
      rpois(n, exp(eta))
    }

    Sys.setenv(SSNAL_GLM_AA = "0")
    head <- do.call(
      sparsenal,
      exported_args(c(controls, list(y = y, family = family, nlambda = 2)))
    )
    lambda <- head$lambda[1] * exp(seq(0, log(0.05), length.out = 25))
    plain <- do.call(
      sparsenal,
      exported_args(c(controls, list(y = y, family = family, lambda = lambda)))
    )
    Sys.setenv(SSNAL_GLM_AA = "1")
    accelerated <- do.call(
      sparsenal,
      exported_args(c(controls, list(y = y, family = family, lambda = plain$lambda)))
    )

    expect_equal(accelerated$beta, plain$beta, tolerance = 2e-7)
    expect_equal(accelerated$a0, plain$a0, tolerance = 2e-7)
    expect_true(all(accelerated$converged))
    expect_lt(max(accelerated$kkt), 1e-8)
  }
})
