# Direct overlapping groups by the active-set solver (inst/include/overlap_face.h)
# and latent overlapping groups with MCP and TWIN.

overlap_problem <- function(n, p, size = 6L, step = 3L, seed = 7301L) {
  set.seed(seed)
  groups <- lapply(seq(1L, p - size + 1L, by = step), function(i) i:(i + size - 1L))
  x <- scale(matrix(rnorm(n * p), n))
  attributes(x)[c("scaled:center", "scaled:scale")] <- NULL
  beta <- numeric(p); beta[groups[[2]]] <- c(1.5, -1, 1, 0.8, -1.2, 1)
  y <- drop(x %*% beta) + rnorm(n)
  list(x = x, y = y - mean(y), groups = groups, op = overlap_group_matrix(groups, p))
}
overlap_norms <- function(pr, b) vapply(pr$groups, function(g) sqrt(sum(b[g]^2)), numeric(1))
fit_direct <- function(pr, penalty, ...) do.call(sparsenal, exported_args(list(pr$x, pr$y, penalty = penalty, D = pr$op$D,
  d.groups = pr$op$d.groups, nlambda = 12, lambda.min.ratio = 0.05, control = list(fdev = 0, devmax = 2), ...)))

test_that("the active-set solver reaches the optimum of the direct overlapping group lasso", {
  for (dims in list(c(120, 40), c(40, 90))) {
    pr <- overlap_problem(dims[1], dims[2])
    fit <- fit_direct(pr, "groupfused")
    expect_true(all(fit$certified))
    expect_true(all(fit$solver_route == "groupfused-face"))
    withr::local_envvar(SSNAL_NO_OVERLAP_FACE = "1")
    old <- fit_direct(pr, "groupfused")
    withr::local_envvar(SSNAL_NO_OVERLAP_FACE = NA)
    expect_false(any(old$solver_route == "groupfused-face"))
    expect_equal(fit$objective, old$objective, tolerance = 1e-6)
    expect_true(all(fit$objective <= old$objective * (1 + 1e-9)))
    # Zero coefficients are exactly the members of the groups at zero.
    for (j in seq_along(fit$lambda)) {
      nz <- overlap_norms(pr, fit$beta[, j]) == 0
      expect_true(all(fit$beta[unique(unlist(pr$groups[nz])), j] == 0))
    }
  }
})

test_that("direct MCP and TWIN fits are certified stationary points", {
  for (dims in list(c(120, 40), c(40, 90))) {
    pr <- overlap_problem(dims[1], dims[2])
    w <- sqrt(lengths(pr$groups)); n <- nrow(pr$x)
    tau <- 1
    value <- list(
      groupfusedmcp = function(t, lam) { m <- lam * w; cc <- sum(pr$x^2) / ncol(pr$x)
        sum(ifelse(t <= 3 * m / cc, m * t - cc * t^2 / 6, 1.5 * m^2 / cc)) },
      groupfusedtwin.a = function(t, lam) lam * sum(w * ifelse(t <= 4 * tau / 3, 1 - ((t - tau) / tau)^2, 32 * tau / 27 / t)),
      groupfusedtwin.b = function(t, lam) lam * sum(w * ifelse(t < 1.5 * tau, 1 - ((t - tau) / tau)^2,
        ifelse(t <= 2 * tau, ((t - 2 * tau) / tau)^2 + 0.5, 0.5))))
    for (penalty in names(value)) {
      fit <- if (penalty == "groupfusedmcp") fit_direct(pr, penalty) else fit_direct(pr, penalty, tau = tau)
      expect_true(all(fit$certified), info = penalty)
      f <- function(b, lam) 0.5 * sum((pr$y - pr$x %*% b)^2) + value[[penalty]](overlap_norms(pr, b), lam)
      set.seed(7302L)
      for (j in c(4L, 8L, 12L)) {
        b <- fit$beta[, j]; at <- f(b, fit$lambda[j])
        expect_equal(fit$objective[j], at, tolerance = 1e-8, info = penalty)
        # no descent beyond second order in random directions, also out of zero groups
        for (k in 1:20) {
          d <- rnorm(length(b)); if (k %% 2) d[-pr$groups[[sample(length(pr$groups), 1L)]]] <- 0
          h <- 1e-5 / sqrt(sum(d^2))
          expect_gte(f(b + h * d, fit$lambda[j]) - at, -1e-6 * at * 1e-2)
        }
      }
    }
  }
})

test_that("the direct gap bound holds for points away from the optimum", {
  pr <- overlap_problem(40, 90)
  w <- sqrt(lengths(pr$groups))
  fit <- fit_direct(pr, "groupfused")
  col <- sparsenal:::.selection_columns(pr$op$D)
  gid <- as.integer(pr$op$d.groups)
  set.seed(7303L)
  for (j in c(3L, 9L)) {
    lam <- fit$lambda[j]; best <- fit$objective[j]
    for (eps in c(0, 1e-4, 1e-2)) {
      b <- fit$beta[, j] + eps * rnorm(90)
      F <- 0.5 * sum((pr$y - pr$x %*% b)^2) + lam * sum(w * overlap_norms(pr, b))
      z <- lam * rnorm(length(col))
      out <- sparsenal:::overlap_gap_cpp(pr$x, pr$y, col, rep(1, length(col)), gid, matrix(lam * w), matrix(0 * w), matrix(b), matrix(z), 0)
      expect_gte(out$bound, F - best - 1e-9 * best)
    }
  }
})

test_that("direct TWIN with a design is limited to overlapping groups of coefficients", {
  pr <- overlap_problem(40, 30)
  D <- diff(diag(30))
  expect_error(sparsenal(pr$x, pr$y, penalty = "groupfusedtwin.b", D = D, d.groups = 1:29, tau = 1), "overlap_group_matrix")
  expect_error(sparsenal(pr$x, pr$y, penalty = "groupfusedtwin.b", D = pr$op$D, d.groups = pr$op$d.groups), "requires tau")
})

test_that("latent MCP and TWIN equal the fit on duplicated columns", {
  pr <- overlap_problem(120, 40)
  col <- unlist(pr$groups); id <- rep(seq_along(pr$groups), lengths(pr$groups))
  yb <- as.integer(pr$y > 0)
  run <- function(x, groups, penalty, y = pr$y, family = "gaussian", ...) suppressWarnings(
    do.call(sparsenal, exported_args(list(x, y, family = family, penalty = penalty, groups = groups, nlambda = 10, lambda.min.ratio = 0.1, ...))))
  add <- function(b) as.matrix(rowsum(as.matrix(b), col, reorder = TRUE))
  for (case in list(list("groupmcp"), list("grouptwin.b", tau = 0.8), list("groupmcp", y = yb, family = "binomial"))) {
    a <- do.call(run, c(list(pr$x, pr$groups), case)); b <- do.call(run, c(list(pr$x[, col], id), case))
    covered <- sort(unique(col))
    expect_equal(a$lambda, b$lambda)
    expect_equal(unname(as.matrix(a$beta)[covered, ]), unname(add(b$beta)), tolerance = 1e-10)
    expect_equal(a$a0, b$a0, tolerance = 1e-8)
    expect_equal(a$objective, b$objective, tolerance = 1e-10)
    expect_equal(dim(a$latent), c(length(col), length(a$lambda)))
    expect_equal(drop(predict(a, pr$x, s = a$lambda[5])), a$a0[5] + drop(pr$x %*% a$beta[, 5]), tolerance = 1e-8)
  }
  expect_error(run(pr$x, pr$groups, "grouptwin.a", tau = 0.8), "grouptwin.b")
})

test_that("limits on nonzero coefficients count the original coefficients of a latent fit", {
  pr <- overlap_problem(120, 40)
  run <- function(...) suppressWarnings(do.call(sparsenal, exported_args(list(pr$x, pr$y, penalty = "groupmcp", groups = pr$groups,
    nlambda = 12, lambda.min.ratio = 0.001, control = list(fdev = 0, devmax = 2), ...))))
  full <- run()
  expect_length(full$lambda, 12L)               # the copies outnumber the default limit, p
  expect_gt(max(colSums(full$latent != 0)), 40)
  few <- run(dfmax = 10L)
  k <- length(few$lambda)
  expect_equal(k, which(full$df > 10)[1])
  expect_equal(few$beta, full$beta[, seq_len(k)])
  expect_equal(ncol(few$latent), k)
  expect_no_error(suppressWarnings(infer(full, pr$x, pr$y)))
})

test_that("cross-validation works for the overlapping nonconvex penalties", {
  pr <- overlap_problem(90, 24)
  fold <- rep(1:3, length.out = 90)
  a <- cv.sparsenal(pr$x, pr$y, penalty = "groupmcp", groups = pr$groups, foldid = fold, nlambda = 8)
  b <- cv.sparsenal(pr$x, pr$y, penalty = "groupfusedtwin.b", D = pr$op$D, d.groups = pr$op$d.groups, tau = 1,
                    foldid = fold, nlambda = 8)
  for (cv in list(a, b)) {
    expect_true(all(is.finite(cv$cvm)))
    expect_equal(length(coef(cv, s = "lambda.min")), 25L)
  }
})

test_that("logistic and Poisson overlapping group lasso paths reach the optimum", {
  loss <- function(eta, y, w, bin) sum(w * (if (bin) log1p(exp(eta)) else exp(eta)) - w * y * eta)
  for (family in c("binomial", "poisson")) for (dims in list(c(150, 30), c(50, 90))) {
    pr <- overlap_problem(dims[1], dims[2], seed = 7311L)
    n <- dims[1]; bin <- family == "binomial"; gw <- sqrt(lengths(pr$groups))
    mu <- drop(pr$x %*% c(rep(0, 3), 0.6, -0.4, 0.5, 0.3, -0.5, 0.4, rep(0, dims[2] - 9)))
    y <- if (bin) as.integer(runif(n) < plogis(mu)) else rpois(n, exp(0.3 + mu))
    w <- rep(c(1, 2, 0.5), length.out = n); off <- 0.2 * sin(seq_len(n))
    common <- list(x = pr$x, y = y, family = family, weights = w, offset = off, nlambda = 10,
                   lambda_min_ratio = 0.05, fdev = 0, devmax = 2)
    forms <- list(direct = list(penalty = "groupfused", D = pr$op$D, d.groups = pr$op$d.groups),
                  latent = list(penalty = "group", groups = pr$groups, standardize = FALSE))
    for (form in names(forms)) {
      label <- paste(family, dims[1], form)
      run <- function() do.call(sparsenal, exported_args(c(common, forms[[form]])))
      fit <- run()
      old <- withr::with_envvar(c(SSNAL_NO_OVERLAP_FACE = "1", SSNAL_GLM_GROUP_NEWTON = "0"), run())
      expect_true(all(fit$certified), info = label)
      expect_true(any(grepl("active", unlist(fit$solver_route))), info = label)
      expect_false(any(grepl("active", unlist(old$solver_route))), info = label)
      expect_equal(fit$lambda, old$lambda, info = label)
      # The same optimum; coefficients of the latent form are unique only in their sum.
      eta <- function(f) sweep(pr$x %*% as.matrix(f$beta), 2, f$a0, "+") + off
      for (j in seq_along(fit$lambda))
        expect_equal(loss(eta(fit)[, j], y, w, bin), loss(eta(old)[, j], y, w, bin), tolerance = 1e-5, info = label)
      if (form == "direct") {
        expect_equal(fit$objective, old$objective, tolerance = 1e-8, info = label)
        # The Poisson objective of the package has a constant that does not depend on beta.
        obj <- vapply(seq_along(fit$lambda), function(j) loss(eta(fit)[, j], y, w, bin) +
          fit$lambda[j] * sum(gw * overlap_norms(pr, fit$beta[, j])), 0)
        shift <- if (bin) 0 else fit$objective[1] - obj[1]
        expect_equal(fit$objective, obj + shift, tolerance = 1e-10, info = label)
      }
    }
  }
})

test_that("the earlier engine completes a path that the logistic solver leaves unfinished", {
  pr <- overlap_problem(60, 24)
  y <- as.integer(pr$y > 0)
  run <- function() sparsenal(pr$x, y, family = "binomial", penalty = "groupfused", D = pr$op$D,
    d.groups = pr$op$d.groups, nlambda = 8, lambda.min.ratio = 0.05, control = list(fdev = 0, devmax = 2))
  full <- run()
  expect_true(all(full$solver_route == "active-newton"))
  solver <- sparsenal:::overlap_glm_path_cpp
  # Too few steps for the later points: the solver stops there and returns the others.
  few <- 3L
  local_mocked_bindings(overlap_glm_path_cpp = function(...) solver(..., max_steps = few), .package = "sparsenal")
  part <- run()
  active <- part$solver_route == "active-newton"
  expect_true(active[1] && !active[8])
  expect_false(is.unsorted(!active))             # the solver's points come first
  expect_true(all(part$certified))
  expect_equal(part$objective, full$objective, tolerance = 1e-8)
  expect_equal(as.matrix(part$beta), as.matrix(full$beta), tolerance = 1e-5)
})

test_that("weights within overlapping groups enter the fit and its certificate", {
  pr <- overlap_problem(150, 25, seed = 7331L)
  id <- pr$op$d.groups; member <- unlist(pr$groups); w <- sqrt(lengths(pr$groups))
  set.seed(7332L)
  a <- exp(runif(length(id), log(0.1), log(3))) * sample(c(-1, 1), length(id), replace = TRUE)
  D <- methods::as(Matrix::Diagonal(x = a) %*% pr$op$D, "CsparseMatrix")
  eta <- drop(pr$x %*% c(rep(0, 3), 0.8, -0.8, 0.8, rep(0, 19)))
  norms <- function(b) sqrt(as.numeric(tapply((a * b[member])^2, id, sum)))
  set.seed(7333L)
  responses <- list(gaussian = pr$y, binomial = rbinom(150, 1, plogis(eta)), poisson = rpois(150, exp(eta / 2)))
  for (fam in names(responses)) {
    y <- responses[[fam]]
    run <- function() sparsenal(pr$x, y, family = fam, penalty = "groupfused", D = D, d.groups = id,
                                nlambda = 8, lambda.min.ratio = 0.05)
    fit <- run()
    old <- withr::with_envvar(c(SSNAL_NO_OVERLAP_FACE = "1"), run())
    expect_true(all(fit$certified))
    expect_equal(fit$beta, old$beta, tolerance = 1e-5)
    # Stationarity: the score is D'z with z_g = lambda w_g u_g / ||u_g|| for a
    # group with u_g = (D beta)_g nonzero.
    b <- fit$beta[, 8]; lam <- fit$lambda[8]
    e <- drop(pr$x %*% b) + if (fam == "gaussian") 0 else fit$a0[8]
    mu <- switch(fam, gaussian = e, binomial = plogis(e), poisson = exp(e))
    t <- norms(b)
    if (all(t > 1e-3)) {
      z <- lam * w[id] * a * b[member] / t[id]
      total <- numeric(25)                       # column 25 is in no group
      total[sort(unique(member))] <- rowsum(a * z, member)
      expect_equal(drop(crossprod(pr$x, y - mu)), total, tolerance = 1e-5)
    }
  }
  # A constant within a group is a group weight.
  scale <- seq(0.5, 2, length.out = length(w))
  Dc <- methods::as(Matrix::Diagonal(x = scale[id]) %*% pr$op$D, "CsparseMatrix")
  one <- sparsenal(pr$x, responses$binomial, family = "binomial", penalty = "groupfused", D = Dc, d.groups = id, nlambda = 8)
  two <- sparsenal(pr$x, responses$binomial, family = "binomial", penalty = "groupfused", D = pr$op$D, d.groups = id,
                   group.weights = w * scale, lambda = one$lambda)
  expect_equal(one$beta, two$beta, tolerance = 1e-7)
  # The nonconvex forms are certified, with the documented objective for MCP.
  mcp <- sparsenal(pr$x, pr$y, penalty = "groupfusedmcp", D = D, d.groups = id, nlambda = 8, lambda.min.ratio = 0.05)
  twin <- sparsenal(pr$x, pr$y, penalty = "groupfusedtwin.b", D = D, d.groups = id, tau = 0.5, nlambda = 8,
                    lambda.min.ratio = 0.05)
  expect_true(all(mcp$certified) && all(twin$certified))
  curv <- mean(colSums(pr$x^2)); mu <- mcp$lambda[6] * w; t <- norms(mcp$beta[, 6])
  value <- 0.5 * sum((pr$y - pr$x %*% mcp$beta[, 6])^2) +
    sum(ifelse(t <= 3 * mu / curv, mu * t - curv * t^2 / 6, 3 * mu^2 / (2 * curv)))
  expect_equal(mcp$objective[6], value, tolerance = 1e-8)
})
