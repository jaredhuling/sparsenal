# Objective-scale certificate for the sparse group lasso and the nonconvex
# coefficient penalties (MCP, group MCP, SSL, TWIN, group TWIN). The relative
# gap of the convex local model at each returned point (the problem itself
# for the sparse group lasso, a convex majorant touching the objective at the
# point for the nonconvex penalties) is computed in C++, and points whose
# stationarity residual passed but whose gap did not are refined; see
# inst/include/coef_certificate.h for the bound, its derivation and the
# refinement. The fields are `gap` (sparse group lasso, a bound on the relative
# excess objective) and `local_gap` (nonconvex penalties, a bound on the
# relative decrease of the convex majorant that one majorize-minimize step can
# achieve; the objective itself can fall further), plus `polished`.

# The certificate with the engine's own first evaluation of each point
# (inst/include/engine_gap.h). Where the engine reported a point's local
# gap and residual sum of squares (egap, erss), that evaluation is not
# repeated (two O(n p) products per point); the certificate runs, with
# refinement, only on the points that need it: no engine gap, or a residual
# that passed with a gap that did not (and, for TWIN shapes, a passing gap
# within a factor 100 of tol, which the certificate finishes by Newton steps).
# The result has the fields of .coef_certify_gaussian.
.coef_certify_gaussian_engine <- function(A, s, b, lambda, beta, kkt, cargs, tol, gram = NULL,
                                          egap = NULL, erss = NULL) {
  beta <- as.matrix(beta); k <- ncol(beta)
  if (!k || is.null(egap) || length(egap) < k || length(erss) < k)
    return(.coef_certify_gaussian(A, s, b, lambda, beta, kkt, cargs, tol, gram = gram))
  egap <- as.numeric(egap[seq_len(k)]); erss <- as.numeric(erss[seq_len(k)])
  kkt <- as.numeric(kkt[seq_len(k)])
  twin <- cargs$kind %in% c(4L, 5L)
  need <- !is.finite(egap) | !is.finite(erss) | (kkt <= tol & egap > tol) |
    (twin & kkt <= tol & egap > 1e-2 * tol)
  out <- list(beta = beta, kkt = kkt, gap = egap, polished = rep(FALSE, k),
              theta = if (is.null(cargs$theta)) rep(NA_real_, k) else cargs$theta[seq_len(k)],
              rss = erss)
  idx <- which(need)
  if (length(idx)) {
    ci <- cargs; if (!is.null(ci$theta)) ci$theta <- ci$theta[idx]
    c2 <- .coef_certify_gaussian(A, s, b, lambda[idx], beta[, idx, drop = FALSE], kkt[idx], ci, tol,
                                 gram = gram)
    out$beta[, idx] <- c2$beta; out$kkt[idx] <- c2$kkt; out$gap[idx] <- c2$gap
    out$polished[idx] <- c2$polished; out$rss[idx] <- c2$rss; out$theta[idx] <- c2$theta
  }
  out
}

.coef_kind <- function(penalty) {
  switch(penalty, sgl = 0L, mcp = 1L, groupmcp = 2L, ssl = 3L,
         twin.a = , twin.b = 4L, grouptwin.a = , grouptwin.b = 5L,
         stop("no coefficient certificate for penalty ", penalty))
}

.coef_args <- function(penalty, p, gid = NULL, gw = NULL, pf = NULL, alpha = 0,
                       gamma = 3, tau = 0.15, lambda1 = 1, theta = NULL,
                       ssl_scale = 1, ssl_adaptive = FALSE) {
  kind <- .coef_kind(penalty)
  list(kind = kind,
       group_id = as.integer(if (is.null(gid)) seq_len(p) - 1L else gid),
       group_weights = as.double(if (is.null(gw)) rep(1, p) else gw),
       pf = if (is.null(pf)) NULL else as.double(pf),
       alpha = as.double(alpha), gamma = as.double(gamma), tau = as.double(tau),
       variant = if (penalty %in% c("twin.a", "grouptwin.a")) 0L else 1L,
       lambda1 = as.double(lambda1), theta = if (is.null(theta)) NULL else as.double(theta),
       ssl_scale = as.double(ssl_scale), ssl_adaptive = isTRUE(ssl_adaptive))
}

# Gaussian: A is the engine's scaled design (dense, or the sparse x with the
# standardization in `s`), b its response, beta the engine-coordinate path.
.coef_certify_gaussian <- function(A, s, b, lambda, beta, kkt, cargs, tol,
                                   polish = TRUE, gram = NULL) {
  args <- c(list(b = as.double(b), lambda = as.double(lambda), beta = as.matrix(beta),
                 kkt = as.double(kkt)), cargs, list(tol = tol, polish = polish))
  if (methods::is(A, "sparseMatrix")) {
    args$center <- s$center; args$scale <- s$scale
    if (!is.null(s$row_scale)) args$row_scale <- s$row_scale
    do.call(sparse_coef_certify_gaussian_cpp, c(list(X = methods::as(A, "CsparseMatrix")), args))
  } else {
    # the engine's Gram matrix, A'b and ||b||^2 when it returned them
    if (!is.null(gram$gram) && !is.null(gram$Atb))
      args <- c(args, list(gram = gram$gram, Atb = as.double(gram$Atb), bb = as.double(gram$bb)))
    do.call(coef_certify_gaussian_cpp, c(list(A = A), args))
  }
}

.coef_certify_glm <- function(A, s, y, weights, offset, spec, lambda, beta, a0, kkt, dev,
                              cargs, tol, polish = TRUE, direct = FALSE) {
  # The bound needs a loss convex in the linear predictor; the Gaussian log
  # and inverse and the Gamma identity links keep the stationarity residual
  # alone (as for the lasso, residual_type "stationarity").
  if (!.family_eta_convex(spec)) return(NULL)
  # A finite endpoint can have a nonzero normal multiplier. The
  # working least squares residual alone is unreliable there. SGL,
  # MCP and SSL use the graph projection check in domain_coef.cpp.
  if (spec$code %in% c(6L, 8L, 9L) && cargs$kind %in% 0:3) {
    k <- length(lambda)
    out <- .domain_coef(A, y, weights, offset, spec$code, lambda, as.matrix(beta),
      a0, kkt, cargs$kind, cargs$group_id, cargs$group_weights, cargs$pf %||% numeric(),
      cargs$alpha, cargs$gamma, cargs$lambda1, cargs$theta %||% numeric(),
      cargs$ssl_adaptive, tol, direct)
    # The domain certificate, like the lasso's, is a KKT test only.
    out$gap <- rep(NA_real_, k)
    out$dev <- dev
    for (i in if (direct) seq_len(k) else which(out$polished)) {
      e <- as.numeric(A %*% out$beta[, i]) + out$a0[i] + offset
      keep <- weights > 0
      out$dev[i] <- sum(spec$family$dev.resids(y[keep], spec$family$linkinv(e[keep]), weights[keep]))
    }
    return(out)
  }
  # Saturation threshold of the refinement (fraction of deviance explained
  # above 0.999, the package's devmax default): see coef_glm_certify_point.
  sat_dev <- 1e-3 * .compute_nulldev(y, spec$family, weights, offset)
  args <- c(list(y = as.double(y), weights = as.double(weights), offset = as.double(offset),
                 code = spec$code, fam_theta = spec$theta, var_power = spec$var_power,
                 lambda = as.double(lambda), beta = as.matrix(beta), a0 = as.double(a0),
                 kkt = as.double(kkt), dev = as.double(dev)), cargs,
            list(tol = tol, polish = polish, sat_dev = as.double(sat_dev)))
  if (methods::is(A, "sparseMatrix")) {
    args$center <- s$center; args$scale <- s$scale
    do.call(sparse_coef_certify_glm_cpp, c(list(X = methods::as(A, "CsparseMatrix")), args))
  } else do.call(coef_certify_glm_cpp, c(list(A = A), args))
}

# ||A x - b||^2 at each point of a Gaussian path: the certificate has it as
# n ||A x - b||^2.
.path_rss <- function(cert, A, b, beta) {
  beta <- as.matrix(beta)
  if (length(cert$rss) == ncol(beta) && all(is.finite(cert$rss))) return(as.numeric(cert$rss) / nrow(A))
  colSums((b - A %*% beta)^2)
}

# Copy the certificate into the fit fields: `gap` for the convex sparse group
# lasso, `local_gap` for the nonconvex penalties.
.coef_cert_fields <- function(fields, cert, penalty) {
  if (identical(penalty, "sgl")) fields$gap <- as.numeric(cert$gap) else
    fields$local_gap <- as.numeric(cert$gap)
  fields$polished <- as.logical(cert$polished)
  fields
}

# The engine design of a (latent, when colmap is given) SGL fit.
.coef_sgl_design <- function(x, s, A, colmap) {
  if (is.null(colmap)) return(list(A = A, s = s))
  idx <- colmap + 1L
  s2 <- s
  if (methods::is(A, "sparseMatrix")) { s2$center <- s$center[idx]; s2$scale <- s$scale[idx] }
  list(A = A[, idx, drop = FALSE], s = s2)
}

.coef_sgl_gaussian_certify <- function(x, s, n, res, lambda, gid, gw, alpha, tol, colmap = NULL,
                                       A = NULL) {
  beta <- as.matrix(res$beta); k <- ncol(beta)
  if (!k) return(NULL)
  # A: the engine design when the caller kept it (dense x), else formed here.
  if (is.null(A)) A <- if (methods::is(x, "sparseMatrix")) x else s$Xs / sqrt(n)
  d <- .coef_sgl_design(x, s, A, colmap)
  # The engine's Gram matrix, A'b and ||b||^2 (block coordinate descent on
  # physical groups, n >= p, p <= 2000).
  gram <- if (is.null(colmap)) list(gram = res$gram, Atb = res$Atb, bb = res$bb)
  .coef_certify_gaussian_engine(d$A, d$s, s$yc / sqrt(n), lambda[seq_len(k)], beta,
                                res$kkt[seq_len(k)], .coef_args("sgl", ncol(beta), gid, gw, alpha = alpha), tol,
                                gram = gram, egap = if (is.null(colmap)) res$engine_gap,
                                erss = if (is.null(colmap)) res$engine_rss)
}

.coef_sgl_glm_certify <- function(x, s, y, spec, weights, offset, res, lambda, gid, gw, alpha,
                                  tol, colmap = NULL) {
  beta <- as.matrix(res$beta); k <- ncol(beta)
  if (!k) return(NULL)
  d <- .coef_sgl_design(x, s, if (methods::is(x, "sparseMatrix")) x else s$Xs, colmap)
  dev <- if (length(res$dev) >= k) res$dev[seq_len(k)] else rep(NA_real_, k)
  .coef_certify_glm(d$A, d$s, y, weights, offset, spec, lambda[seq_len(k)], beta,
                    res$a0[seq_len(k)], res$kkt[seq_len(k)], dev,
                    .coef_args("sgl", ncol(beta), gid, gw, alpha = alpha), tol)
}

# Coordinate penalties (MCP, SSL, TWIN): certify a native path list in place.
.coef_path_certify <- function(path, lambda, cargs, tol, A, s, b = NULL, y = NULL,
                               weights = NULL, offset = NULL, spec = NULL) {
  gram <- list(gram = path$gram, Atb = path$Atb, bb = path$bb)
  path$gram <- NULL; path$Atb <- NULL; path$bb <- NULL
  beta <- as.matrix(path$beta); k <- ncol(beta)
  if (!k) return(path)
  lam <- lambda[seq_len(k)]
  if (!is.null(cargs$theta)) cargs$theta <- cargs$theta[seq_len(k)]
  dev <- if (length(path$dev) >= k) path$dev[seq_len(k)] else rep(NA_real_, k)
  cert <- if (is.null(spec)) {
    if (!is.null(path$.pre_gap)) {
      # As for GLMs below: the certificate of every point was computed by
      # .coef_gaussian_resolve; only the points that still fail it are refined.
      pre <- path$.pre_gap
      cert <- list(beta = beta, kkt = path$kkt[seq_len(k)], gap = pre, polished = rep(FALSE, k),
                   rss = path$.pre_rss, theta = cargs$theta)
      idx <- which(cert$kkt <= tol & is.finite(pre) & pre > tol)
      if (length(idx)) {
        ci <- cargs; if (!is.null(ci$theta)) ci$theta <- ci$theta[idx]
        c2 <- .coef_certify_gaussian(A, s, b, lam[idx], beta[, idx, drop = FALSE], cert$kkt[idx], ci, tol,
                                     gram = gram)
        cert$beta[, idx] <- c2$beta; cert$kkt[idx] <- c2$kkt; cert$gap[idx] <- c2$gap
        cert$polished[idx] <- c2$polished; cert$rss[idx] <- c2$rss
        if (!is.null(cert$theta)) cert$theta[idx] <- c2$theta
      }
      cert
    } else .coef_certify_gaussian(A, s, b, lam, beta, path$kkt[seq_len(k)], cargs, tol, gram = gram)
  } else
    if (!is.null(path$.pre_gap)) {
      # The GLM certificate of every point was already computed by
      # .coef_glm_resolve; only the points that still fail it are refined.
      pre <- path$.pre_gap
      cert <- list(beta = beta, a0 = path$a0[seq_len(k)], kkt = path$kkt[seq_len(k)], dev = dev,
                   gap = pre, polished = if (length(path$.pre_polished) == k) path$.pre_polished else rep(FALSE, k),
                   theta = cargs$theta)
      idx <- which(path$kkt[seq_len(k)] <= tol & is.finite(pre) & pre > tol)
      if (length(idx)) {
        ci <- cargs; if (!is.null(ci$theta)) ci$theta <- ci$theta[idx]
        c2 <- .coef_certify_glm(A, s, y, weights, offset, spec, lam[idx], beta[, idx, drop = FALSE],
                                cert$a0[idx], cert$kkt[idx], dev[idx], ci, tol)
        cert$beta[, idx] <- c2$beta; cert$a0[idx] <- c2$a0; cert$kkt[idx] <- c2$kkt
        cert$dev[idx] <- c2$dev; cert$gap[idx] <- c2$gap; cert$polished[idx] <- c2$polished
        if (!is.null(cert$theta)) cert$theta[idx] <- c2$theta
      }
      cert
    } else .coef_certify_glm(A, s, y, weights, offset, spec, lam, beta, path$a0[seq_len(k)],
                             path$kkt[seq_len(k)], dev, cargs, tol)
  if (is.null(cert)) return(path)
  path$.pre_gap <- NULL; path$.pre_rss <- NULL; path$.pre_polished <- NULL
  path$beta <- cert$beta; path$kkt <- cert$kkt
  path$local_gap <- as.numeric(cert$gap); path$polished <- as.logical(cert$polished)
  if (!is.null(spec)) { path$a0 <- cert$a0; if (length(path$dev) >= k) path$dev <- cert$dev }
  if (!is.null(cert$iterations) && !is.null(path$diagnostics)) {
    path$diagnostics$domain_iterations <- cert$iterations
    use <- cert$iterations > 0L
    path$diagnostics$algorithms[use] <- paste0(path$diagnostics$algorithms[use], "+domain-admm")
  }
  if (!is.null(cargs$theta)) path$theta <- cert$theta
  if (any(path$polished) && !is.null(path$converged))
    path$converged[path$polished] <- path$kkt[path$polished] <= tol
  # The Gaussian residual sum of squares recomputed from the coefficients
  # (reused for the objective under the "gaussian-rss" contract).
  if (is.null(spec) && length(path$deviance) >= k) path$deviance[seq_len(k)] <- cert$rss
  path
}

# GLM coordinate penalties: points whose stationarity residual passed but
# whose local gap did not are refined. The
# refinement in C++ (the refit and the proximal Newton polish of
# coef_glm_certify_point, which use the observed information for the
# non-canonical links) can be tried first, on those points only; a point it
# certifies is kept with its refined coefficients. The remaining points are
# then re-solved by the path's own solver, warm-started at the point, at a
# tolerance tightened in proportion to the shortfall (as the GLM lasso
# certificate does; the gap is first order in the residual), and
# .coef_path_certify refines them again. Before, the native re-solve came
# first, because the C++ refinement took Fisher steps, which converge only
# linearly for the non-canonical links; with observed-information steps it is
# often cheaper.
# The order is the caller's choice (refine_first), because the cheaper method
# depends on the native solver. The GLM SGL solver's re-solves were the
# slower ones for every link measured (Gamma log, probit and cloglog sparse
# group lasso paths on 200 x 1000 designs took 6.4 to 30 s with the re-solve
# first and 1.1 to 3.2 s with the refinement first), so the SGL path refines
# first. The GLM MCP solver's warm-started re-solves are cheap when they are
# not asked for an extreme tolerance (Gamma log, 2000 x 500: 0.002 to 0.005 s
# per point, against 0.04 to 4.8 s for the C++ refinement; probit, 5000 x 100:
# the path took 1.5 s with the re-solve first and 2.1 s with the refinement
# first), so the MCP path keeps the re-solve first. For the links whose
# native solver takes Fisher steps (probit, cloglog) the re-solve is staged
# (see the loop below). SSNAL_GLM_REFINE_FIRST=0 restores the re-solve-first
# order and the single tightened re-solve everywhere. resolve(j, tol2)
# returns the native result for lambda[j].
.coef_glm_resolve <- function(path, lambda, cargs, tol, A, s, y, weights, offset, spec, resolve,
                              refine_first = TRUE, staged = refine_first) {
  beta <- as.matrix(path$beta); k <- ncol(beta)
  if (!k) return(path)
  dev <- if (length(path$dev) >= k) path$dev[seq_len(k)] else rep(NA_real_, k)
  # .coef_path_certify checks these points once. There is no
  # preliminary duality gap for a closed domain.
  if (spec$code %in% c(6L, 8L, 9L)) return(path)
  c0 <- .coef_certify_glm(A, s, y, weights, offset, spec, lambda[seq_len(k)], beta, path$a0[seq_len(k)],
                          path$kkt[seq_len(k)], dev, cargs, tol, polish = FALSE)
  if (is.null(c0)) return(path)
  sat_dev <- 1e-3 * .compute_nulldev(y, spec$family, weights, offset)
  bad <- which(path$kkt[seq_len(k)] <= tol & is.finite(c0$gap) & c0$gap > tol)
  pre_polished <- rep(FALSE, k)
  if (length(bad) && refine_first && !identical(Sys.getenv("SSNAL_GLM_REFINE_FIRST"), "0") &&
      is.null(cargs$theta)) {
    c2 <- .coef_certify_glm(A, s, y, weights, offset, spec, lambda[bad], beta[, bad, drop = FALSE],
                            path$a0[bad], path$kkt[bad], dev[bad], cargs, tol)
    ok <- (c2$kkt <= tol & is.finite(c2$gap) & c2$gap <= tol) %in% TRUE
    for (i in which(ok)) {
      j <- bad[i]
      path$beta[, j] <- c2$beta[, i]; path$a0[j] <- c2$a0[i]; path$kkt[j] <- c2$kkt[i]
      if (length(path$dev) >= k) path$dev[j] <- c2$dev[i]
      c0$gap[j] <- c2$gap[i]; pre_polished[j] <- isTRUE(c2$polished[i])
    }
    bad <- bad[!ok]
  }
  # Where the native solver takes Fisher steps (staged), they crawl at the
  # tightened tolerance: on the cloglog MCP
  # path over a 2000 x 500 design the two points that reached this loop took
  # 80 s each at tol2 = 3e-11 and 3e-12 (the solve ran out of its budget with
  # a residual of 3.6e-7), while a re-solve at 0.1 tol took 0.15 s and its
  # point passed the gap (2.3e-13). So there a re-solve at 0.1 tol comes
  # first, kept only when its point passes the gap, and the tightened one
  # follows only if it does not.
  guard <- !identical(Sys.getenv("SSNAL_GLM_REFINE_FIRST"), "0")
  staged <- staged && guard
  for (j in bad) {
    tol2 <- max(1e-15, tol * min(0.1, 0.1 * tol / c0$gap[j]))
    tols <- if (staged && tol2 < 0.1 * tol) c(0.1 * tol, tol2) else tol2
    for (ti in seq_along(tols)) {
      last <- ti == length(tols)
      r <- tryCatch(resolve(j, tols[ti]), error = function(e) NULL)
      if (is.null(r) || anyNA(r$beta) || !is.finite(r$kkt[1]) || r$kkt[1] > tol) next
      # keep the re-solved point only when its gap is smaller (as the GLM lasso
      # certificate does); a re-solve that drifts toward a fit with no
      # minimizer (near separation) is discarded
      c1 <- .coef_certify_glm(A, s, y, weights, offset, spec, lambda[j], as.matrix(r$beta[, 1]),
                              r$a0[1], r$kkt[1], NA_real_, cargs, tol, polish = FALSE)
      if (is.null(c1) || !is.finite(c1$gap[1]) || !(c1$gap[1] < c0$gap[j])) next
      if (!last && !(c1$gap[1] <= tol)) next
      # Objective guard: for a nonconvex penalty a
      # re-solve could reach another stationary point with a higher
      # objective; such a point is not kept (relative slack 1e-12 for the
      # rounding of the two evaluations), and the incoming point keeps its
      # own certificate status. Off with SSNAL_GLM_REFINE_FIRST=0 (round 0).
      if (guard && is.finite(c0$objective[j]) &&
          !(is.finite(c1$objective[1]) && c1$objective[1] <= c0$objective[j] + 1e-12 * abs(c0$objective[j]))) next
      # as in the C++ refinement, never replace an unsaturated point by a
      # saturated one (deviance below 1e-3 of the null deviance): there the
      # objective keeps falling toward an infimum it does not attain
      if (is.finite(c1$dev_cert[1]) && is.finite(c0$dev_cert[j]) &&
          c1$dev_cert[1] < sat_dev && !(c0$dev_cert[j] < sat_dev)) next
      path$beta[, j] <- r$beta[, 1]; path$a0[j] <- r$a0[1]; path$kkt[j] <- r$kkt[1]
      if (length(path$dev) >= k && length(r$dev)) path$dev[j] <- r$dev[1]
      c0$gap[j] <- c1$gap[1]
      break
    }
  }
  path$.pre_gap <- as.numeric(c0$gap)   # read (and removed) by .coef_path_certify
  path$.pre_polished <- pre_polished
  path
}

# Gaussian counterpart for the MCP coordinate-descent path: points whose
# residual passed but whose local gap did not are re-solved by the path's own
# solver, started at the point (x_init) at a tolerance tightened in proportion
# to the shortfall, and the re-solved point is kept when its gap is smaller.
# The coordinate-descent engine forms no Gram matrix when n < p, so on wide
# designs this native re-solve is much cheaper than the refinement in C++,
# which then runs only where the re-solve did not suffice. resolve(j, tol2)
# returns the native result for lambda[j].
.coef_gaussian_resolve <- function(path, lambda, cargs, tol, A, s, b, resolve) {
  beta <- as.matrix(path$beta); k <- ncol(beta)
  # With the engine's Gram matrix (n >= p) the refinement works in Gram
  # arithmetic and a single-lambda re-solve would form the Gram again. The
  # re-solve starts from the point only on the coordinate-descent route
  # (which reports cd_fallback); under the diagnostic switches SSNAL_MCP_CD=0
  # or SSNAL_MCP_DIRECT=1 it would be a cold solve that can reach another
  # stationary point, so it is skipped there.
  if (!k || !is.null(path$gram) || is.null(path$cd_fallback)) return(path)
  gram <- list(gram = path$gram, Atb = path$Atb, bb = path$bb)
  # The engine's evaluation of each point where it reported one
  # (.coef_certify_gaussian_engine); computed here for the others.
  eg <- path$engine_gap; er <- path$engine_rss
  path$engine_gap <- NULL; path$engine_rss <- NULL
  c0 <- list(gap = rep(NA_real_, k), rss = rep(NA_real_, k))
  if (length(eg) >= k && length(er) >= k) { c0$gap <- as.numeric(eg[seq_len(k)]); c0$rss <- as.numeric(er[seq_len(k)]) }
  miss <- which(!is.finite(c0$gap) | !is.finite(c0$rss))
  if (length(miss)) {
    cm <- cargs; if (!is.null(cm$theta)) cm$theta <- cm$theta[miss]
    cmiss <- .coef_certify_gaussian(A, s, b, lambda[miss], beta[, miss, drop = FALSE], path$kkt[miss], cm, tol,
                                    polish = FALSE, gram = gram)
    c0$gap[miss] <- cmiss$gap; c0$rss[miss] <- cmiss$rss
  }
  bad <- which(path$kkt[seq_len(k)] <= tol & is.finite(c0$gap) & c0$gap > tol)
  for (j in bad) {
    # a second, much tighter attempt when the first leaves the gap above tol
    # (each costs about one coordinate-descent solve of the point)
    tol2 <- max(1e-15, tol * min(0.1, 0.1 * tol / c0$gap[j]))
    for (attempt in 1:2) {
      r <- tryCatch(resolve(j, tol2), error = function(e) NULL)
      if (!is.null(r) && !anyNA(r$beta) && is.finite(r$kkt[1]) && r$kkt[1] <= tol) {
        c1 <- .coef_certify_gaussian(A, s, b, lambda[j], as.matrix(r$beta[, 1]), r$kkt[1], cargs, tol,
                                     polish = FALSE, gram = gram)
        if (is.finite(c1$gap[1]) && c1$gap[1] < c0$gap[j]) {
          path$beta[, j] <- r$beta[, 1]; path$kkt[j] <- r$kkt[1]
          c0$gap[j] <- c1$gap[1]; c0$rss[j] <- c1$rss[1]
        }
      }
      if (c0$gap[j] <= tol) break
      tol2 <- max(1e-15, 1e-3 * tol2)
    }
  }
  path$.pre_gap <- as.numeric(c0$gap)   # read (and removed) by .coef_path_certify
  path$.pre_rss <- as.numeric(c0$rss)
  path
}

# With a closed likelihood domain, iteration on a Fisher quadratic can
# stagnate at the boundary before producing a usable starting point.
# Here we start from the null intercept, with the same penalty grid,
# continue from the previous certified solution and check the
# stationarity of each new point in the original loss.
.domain_path <- function(A, s, y, weights, offset, spec, lambda, cargs, tol, a0) {
  k <- length(lambda)
  cert <- .coef_certify_glm(A, s, y, weights, offset, spec, lambda,
      matrix(0, ncol(A), k), rep(a0, k), numeric(k), rep(NA_real_, k), cargs, tol, direct = TRUE)
  cert$nfit <- k
  cert$npasses <- cert$iter <- cert$iterations
  cert$local_gap <- cert$gap
  cert$diagnostics <- data.frame(algorithms = rep("domain-admm", k),
                                 domain_iterations = cert$iterations)
  attr(cert, "entry_point") <- ".domain_coef"
  cert
}

.domain_direct <- function(code, control, A, warm = NULL) {
  code %in% c(6L, 8L, 9L) && !length(control) && is.null(warm) &&
    is.matrix(A) && min(dim(A)) <= 2048L && length(A) <= 5e6
}
