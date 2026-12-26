# A linear additive lasso has the exact objective
# .5 ||b - A theta||^2 + lambda ||theta||_1. No rescaling or new intercept
# is needed when passing its weighted, centered basis to the SSNAL solver.
.sam_linear_rescue <- function(prepared, b, theta, lambda, tol, maxit, A,
                               allocation_bytes, cache_limit) {
    initial <- .sam_direct_audit(prepared, b, theta, lambda, 0, "lasso", 3, 1)
    info <- list(attempted = FALSE, accepted = FALSE, iterations = 0L,
        calls = 0L, status = "disabled", error = "", initial_audit = initial)
    answer <- list(theta = theta, audit = initial, info = info)
    if (maxit == 0L) return(answer)
    if (.sam_acceptable(initial, "lasso", tol)) {
        answer$info$accepted <- TRUE
        answer$info$status <- "capped_iterate_certified"
        return(answer)
    }
    n <- as.double(nrow(A)); p <- as.double(ncol(A))
    # Include a dense design copy, solve workspace, and the smaller Newton
    # system. This is an extra-allocation estimate, not a bound on total RSS.
    bytes <- allocation_bytes + 8 * (4 * n * p + 6 * min(n, p)^2 + 20 * (n + p))
    answer$info$allocation_bytes <- bytes
    if (bytes > cache_limit) {
        answer$info$status <- "allocation_budget"
        return(answer)
    }
    answer$info$attempted <- TRUE
    answer$info$status <- "iteration_limit"
    dual <- drop(A %*% theta - b)
    sigma <- 1
    native_tol <- max(.Machine$double.eps, min(1e-9, tol / 100))
    while (answer$info$iterations < maxit) {
        budget <- min(50L, maxit - answer$info$iterations)
        native <- tryCatch(ssnal_solve_one_cpp(A, b, lambda, theta, dual, sigma,
            solver_code("auto"), native_tol, budget, 50L, 1.5, 1e6), error = identity)
        answer$info$calls <- answer$info$calls + 1L
        if (inherits(native, "error")) {
            answer$info$status <- "error"
            answer$info$error <- conditionMessage(native)
            break
        }
        if (length(native$iter) != 1L || !is.finite(native$iter) || native$iter < 1 ||
            native$iter > budget || length(native$x) != length(theta) ||
            length(native$y) != length(b) || any(!is.finite(native$x)) ||
            any(!is.finite(native$y)) || length(native$sigma) != 1L ||
            !is.finite(native$sigma) || native$sigma <= 0) {
            answer$info$status <- "invalid_result"
            answer$info$error <- "Invalid SSNAL result; retained the coordinate iterate"
            break
        }
        answer$info$iterations <- answer$info$iterations + native$iter
        theta <- as.numeric(native$x)
        dual <- as.numeric(native$y)
        sigma <- native$sigma
        audited <- .sam_direct_audit(prepared, b, theta, lambda, 0, "lasso", 3, 1)
        answer$info$last_audit <- audited
        descent <- isTRUE(audited$objective <= initial$objective +
            100 * .Machine$double.eps * max(1, abs(initial$objective)))
        if (.sam_acceptable(audited, "lasso", tol) && descent) {
            answer$theta <- theta
            answer$audit <- audited
            answer$info$accepted <- TRUE
            answer$info$status <- "certified"
            break
        }
        if (isTRUE(native$converged))
            native_tol <- max(.Machine$double.eps, native_tol / 10)
    }
    answer
}

# First and second derivatives of the radial penalty away from r = 0. Both
# penalties are continuously differentiable for r > 0 and constant past their
# knot, so the second derivative is the one-sided value of the current piece.
.sam_penalty_derivatives <- function(r, penalty, lambda, gamma, tau) {
    if (penalty == "mcp") {
        if (r < gamma * lambda) return(c(lambda - r / gamma, -1 / gamma))
        return(c(0, 0))
    }
    u <- r / tau
    if (u >= 2) return(c(0, 0))
    if (u <= 1.5) return(c(lambda * (1 - u), -lambda / tau))
    c(lambda * (u - 2), lambda / tau)
}

# Gradient and Hessian of the block objective on its smooth part: the nonzero
# blocks with their current penalty pieces, and only the coordinates free of
# the curvature kink when a block has no nonlinear part.
.sam_newton_system <- function(prepared, G, residual_score, theta, lambda, mu,
                               penalty, gamma, tau) {
    free <- integer()
    pieces <- list()
    for (j in seq_along(prepared$groups)) {
        ix <- prepared$groups[[j]]
        z <- theta[ix]
        r <- .additive_norm(z)
        if (r == 0) next
        s <- prepared$s[[j]]
        rough <- .additive_norm(sqrt(s) * z)
        use <- if (mu > 0 && rough == 0) which(s == 0) else seq_along(ix)
        if (!length(use)) next
        pieces[[length(pieces) + 1L]] <- list(at = length(free) + seq_along(use), use = use,
            z = z, r = r, s = s, rough = rough)
        free <- c(free, ix[use])
    }
    if (!length(free)) return(NULL)
    g <- -residual_score[free]
    H <- G[free, free, drop = FALSE]
    for (p in pieces) {
        d <- .sam_penalty_derivatives(p$r, penalty, lambda, gamma, tau)
        u <- p$z[p$use] / p$r
        m <- length(p$use)
        if (d[1L] != 0 || d[2L] != 0) {
            g[p$at] <- g[p$at] + d[1L] * u
            H[p$at, p$at] <- H[p$at, p$at] + (d[2L] - d[1L] / p$r) * tcrossprod(u) +
                diag(d[1L] / p$r, m)
        }
        if (mu > 0 && p$rough > 0) {
            sz <- (p$s * p$z)[p$use]
            g[p$at] <- g[p$at] + mu * sz / p$rough
            H[p$at, p$at] <- H[p$at, p$at] + mu * (diag(p$s[p$use], m) / p$rough -
                tcrossprod(sz) / p$rough^3)
        }
    }
    list(free = free, g = g, H = H)
}

# Newton direction from that system. The active Hessian can be singular
# (dependent spline columns) or indefinite (concavity against nearly null
# directions), so a small shift handles the first case and a modified eigenvalue
# step, with the most negative curvature direction added, handles the second.
.sam_newton_direction <- function(prepared, G, residual_score, theta, lambda, mu,
                                  penalty, gamma, tau) {
    system <- .sam_newton_system(prepared, G, residual_score, theta, lambda, mu,
        penalty, gamma, tau)
    if (is.null(system)) return(NULL)
    free <- system$free
    g <- system$g
    H <- system$H
    diagonal_scale <- max(abs(diag(H)))
    if (!is.finite(diagonal_scale) || diagonal_scale <= 0) return(NULL)
    direction <- NULL
    for (shift in c(1e-12, 1e-10)) {
        R <- tryCatch(chol(H + diag(shift * diagonal_scale, length(free))), error = function(e) NULL)
        if (!is.null(R)) {
            direction <- -backsolve(R, backsolve(R, g, transpose = TRUE))
            break
        }
    }
    eigen_step <- is.null(direction) || !all(is.finite(direction)) || sum(direction * g) >= 0
    if (eigen_step) {
        e <- eigen(H, symmetric = TRUE)
        eigen_floor <- 1e-8 * max(abs(e$values))
        direction <- -drop(e$vectors %*% (drop(crossprod(e$vectors, g)) / pmax(abs(e$values), eigen_floor)))
        if (min(e$values) < -eigen_floor) {
            v <- e$vectors[, length(e$values)]
            if (sum(v * g) > 0) v <- -v
            direction <- direction + v * .additive_norm(direction)
        }
    }
    list(free = free, g = g, direction = direction, eigen_step = eigen_step)
}

# Extra memory for a rescue, in bytes, added to the solver's own allocation: at
# an eigenvalue step the live matrices are the cross-products, the Hessian, its
# Cholesky factor, the copy inside eigen(), the eigenvectors and the LAPACK
# workspace, about 6 q^2 doubles at full active size.
.sam_newton_bytes <- function(allocation_bytes, n, q) {
    allocation_bytes + 8 * (6 * q^2 + 4 * n + 4 * q)
}

# A start that spent its sweep limit is usually in slow linear convergence on
# an ill-conditioned active set. Alternating a line-searched Newton step on the
# smooth part with exact block sweeps reaches the fixed point directly. Both
# moves lower the objective. Only a block sweep can pass the acceptance check,
# so the check, its tolerance and the estimator's objective are unchanged. Steps
# run after the sweep limit, so starts that pass within the limit are untouched.
# A material artifact (an objective rise beyond rounding and the Gram allowance)
# stops the loop: it rules out acceptance for this start, as it does on entry.
.sam_newton_rescue <- function(prepared, b, theta, lambda, mu, penalty, gamma, tau,
                               maxit, cache, allocation_bytes, cache_limit, run_sweeps) {
    n <- as.double(nrow(cache$A)); q <- as.double(ncol(cache$A))
    bytes <- .sam_newton_bytes(allocation_bytes, n, q)
    info <- list(attempted = FALSE, accepted = FALSE, iterations = 0L, method = "newton",
        newton_iterations = 0L, eigen_steps = 0L, sweeps = 0L, status = "allocation_budget",
        error = "", allocation_bytes = bytes)
    answer <- list(theta = theta, info = info, core = NULL)
    if (bytes > cache_limit) return(answer)
    answer$info$attempted <- TRUE
    answer$info$status <- "iteration_limit"
    G <- if (!is.null(cache$G)) cache$G else {
        if (is.null(cache$newton_G)) cache$newton_G <- crossprod(cache$A)
        cache$newton_G
    }
    objective_of <- function(residual, t) .sam_objective(prepared, residual,
        lapply(prepared$groups, function(ix) t[ix]), lambda, mu, penalty, gamma, tau)
    stalled <- 0L
    while (answer$info$newton_iterations < maxit) {
        residual <- b - drop(cache$A %*% theta)
        current <- objective_of(residual, theta)
        step <- tryCatch(.sam_newton_direction(prepared, G, drop(crossprod(cache$A, residual)),
            theta, lambda, mu, penalty, gamma, tau), error = identity)
        if (inherits(step, "error")) {
            answer$info$status <- "error"
            answer$info$error <- conditionMessage(step)
            break
        }
        answer$info$newton_iterations <- answer$info$newton_iterations + 1L
        if (!is.null(step) && all(is.finite(step$direction))) {
            answer$info$eigen_steps <- answer$info$eigen_steps + as.integer(step$eigen_step)
            slope <- sum(step$g * step$direction)
            fitted_step <- drop(cache$A[, step$free, drop = FALSE] %*% step$direction)
            length_step <- 1
            for (i in seq_len(30L)) {
                trial <- theta
                trial[step$free] <- trial[step$free] + length_step * step$direction
                value <- objective_of(residual - length_step * fitted_step, trial)
                if (is.finite(value) && value < current && value <= current + 1e-4 * length_step * slope) {
                    theta <- trial
                    break
                }
                length_step <- length_step / 2
            }
        }
        core <- run_sweeps(theta, 10L)
        theta <- core$theta
        answer$theta <- theta
        answer$core <- if (is.null(answer$core)) core else {
            merged <- core
            merged$trace <- c(answer$core$trace, core$trace)
            merged$trace_gram_allowance <- c(answer$core$trace_gram_allowance, core$trace_gram_allowance)
            merged$material_artifact <- answer$core$material_artifact || core$material_artifact
            merged$direct_gate_rejections <- answer$core$direct_gate_rejections + core$direct_gate_rejections
            merged$curvature_root_fallbacks <- answer$core$curvature_root_fallbacks + core$curvature_root_fallbacks
            merged$iterations <- answer$core$iterations + core$iterations
            merged
        }
        answer$info$sweeps <- answer$core$iterations
        if (isTRUE(answer$core$material_artifact)) {
            answer$info$status <- "material_artifact"
            break
        }
        if (isTRUE(core$converged)) {
            answer$info$status <- "certified"
            break
        }
        after <- core$trace[length(core$trace)]
        stalled <- if (after >= current - 100 * .Machine$double.eps * max(1, abs(current))) stalled + 1L else 0L
        if (stalled >= 3L) {
            answer$info$status <- "no_progress"
            break
        }
    }
    answer
}
