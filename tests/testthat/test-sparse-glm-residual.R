test_that("sparse weighted GLM CD residual refresh preserves original objective and stationarity checks", {
  old_aa <- Sys.getenv("SSNAL_GLM_AA", unset = NA_character_)
  old_cov <- Sys.getenv("SSNAL_GLM_CD_COV", unset = NA_character_)
  on.exit({
    if (is.na(old_aa)) Sys.unsetenv("SSNAL_GLM_AA")
    else Sys.setenv(SSNAL_GLM_AA = old_aa)
    if (is.na(old_cov)) Sys.unsetenv("SSNAL_GLM_CD_COV")
    else Sys.setenv(SSNAL_GLM_CD_COV = old_cov)
  }, add = TRUE)

  set.seed(20261023)
  make_case <- function(n, p, density, family, penalty) {
    X <- as(Matrix::rsparsematrix(n, p, density = density), "dgCMatrix")
    signal <- rep(0, p)
    signal[seq_len(min(4L, p))] <- c(.7, -.5, .35, -.25)[seq_len(min(4L, p))]
    offset <- rnorm(n, sd = .12)
    eta <- .2 + offset + as.numeric(X %*% signal)
    y <- if (family == "binomial") rbinom(n, 1, plogis(eta)) else
      rpois(n, exp(eta - .6))
    weights <- runif(n, .4, 1.8)
    list(X = X, y = y, offset = offset, weights = weights,
         family = family, penalty = penalty)
  }

  cases <- list(
    tall_lasso = make_case(210, 34, .10, "binomial", "lasso"),
    wide_lasso = make_case(78, 112, .075, "binomial", "lasso"),
    tall_mcp = make_case(210, 34, .10, "poisson", "mcp"),
    wide_mcp = make_case(78, 112, .075, "poisson", "mcp")
  )
  lambda <- c(.035, .018, .009)
  gamma <- 3

  manual_objective <- function(fit, X, y, family, weights, offset, lambda, penalty) {
    fam <- if (family == "binomial") stats::binomial() else stats::poisson()
    B <- as.matrix(fit$beta)
    vapply(seq_len(ncol(B)), function(k) {
      eta <- fit$a0[k] + as.numeric(X %*% B[, k]) + offset
      mu <- fam$linkinv(eta)
      loss <- sum(weights * fam$dev.resids(y, mu, rep(1, length(y)))) /
        (2 * sum(weights))
      b <- abs(B[, k])
      pen <- if (penalty == "lasso") {
        lambda[k] * sum(b)
      } else {
        knot <- gamma * lambda[k]
        sum(ifelse(b <= knot, lambda[k] * b - b^2 / (2 * gamma),
                   gamma * lambda[k]^2 / 2))
      }
      loss + pen
    }, numeric(1))
  }

  for (nm in names(cases)) {
    z <- cases[[nm]]
    sparse_fits <- list()
    for (aa in 0:1) for (cov in 0:1) {
      Sys.setenv(SSNAL_GLM_AA = as.character(aa),
                 SSNAL_GLM_CD_COV = as.character(cov))
      args <- list(y = z$y, family = z$family, penalty = z$penalty,
        lambda = lambda, weights = z$weights, offset = z$offset,
        standardize = FALSE, glm_method = "cd", sieve = FALSE,
        tol = 1e-7, fdev = 0, devmax = 2, dfmax = -1, pmax = -1)
      if (z$penalty == "mcp") args <- c(args, list(gamma = gamma, gamma_scale = "none"))
      sparse <- do.call(sparsenal, exported_args(c(list(x = z$X), args)))
      dense <- if (z$penalty == "lasso")
        do.call(sparsenal, exported_args(c(list(x = as.matrix(z$X)), args))) else NULL
      key <- paste0("aa", aa, "_cov", cov)
      sparse_fits[[key]] <- sparse

      # Convex fits must certify. A nonconvex path may reach a different
      # stationary point or exhaust its budget, which must remain explicit.
      if (z$penalty == "lasso")
        expect_true(all(sparse$certified), info = paste(nm, key))
      if (any(!sparse$certified))
        expect_true(all(sparse$stopping_reason[!sparse$certified] ==
          "certificate_not_reached"), info = paste(nm, key))
      expect_true(all(is.finite(sparse$kkt)), info = paste(nm, key))
      if (any(sparse$certified))
        expect_true(max(sparse$kkt[sparse$certified]) < 1e-6,
          info = paste(nm, key))
      B <- as.matrix(sparse$beta)
      for (k in which(sparse$certified)) {
        eta <- sparse$a0[k] + as.numeric(z$X %*% B[, k]) + z$offset
        mu <- if (z$family == "binomial") plogis(eta) else exp(eta)
        score <- z$weights * (mu - z$y) / sum(z$weights)
        gradient <- as.numeric(crossprod(z$X, score))
        derivative <- if (z$penalty == "lasso") rep(lambda[k], nrow(B)) else
          pmax(lambda[k] - abs(B[, k]) / gamma, 0)
        stationarity <- ifelse(B[, k] != 0,
          gradient + sign(B[, k]) * derivative,
          sign(gradient) * pmax(abs(gradient) - lambda[k], 0))
        independent <- max(sqrt(sum(stationarity^2)), abs(sum(score))) /
          (1 + sqrt(sum(B[, k]^2)) + sqrt(sum(gradient^2)))
        expect_true(independent < 2e-6, info = paste(nm, key, k))
      }
      expect_equal(sparse$objective,
        manual_objective(sparse, z$X, z$y, z$family, z$weights,
                         z$offset, lambda, z$penalty),
        tolerance = 2e-6, info = paste(nm, key, "manual objective"))
      if (z$penalty == "lasso") {
        expect_equal(sparse$objective, dense$objective,
          tolerance = 2e-6, info = paste(nm, key, "dense objective"))
        expect_equal(sparse$a0, dense$a0,
          tolerance = 2e-5, info = paste(nm, key, "dense intercept"))
        expect_equal(sparse$beta, dense$beta,
          tolerance = 3e-5, info = paste(nm, key, "dense coefficients"))
      }
    }

    # Convex solutions agree across policies. Nonconvex stationary points need
    # not have equal coefficients or objective values across trajectories.
    if (z$penalty == "lasso") {
      objectives <- lapply(sparse_fits, `[[`, "objective")
      for (v in objectives[-1])
        expect_equal(v, objectives[[1]], tolerance = 2e-6,
                     info = paste(nm, "AA/covariance policy parity"))
    }
  }
})
