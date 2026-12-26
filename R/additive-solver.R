# Compiled Gaussian additive fitting. The R implementation remains the
# numerical reference and the low-allocation fallback. Caches are local to a
# prepared training dataset, and are cleared before a tuning path returns.
.sam_clear_cache <- function(prepared) {
    cache <- prepared$solver_cache
    if (is.environment(cache)) rm(list = ls(cache, all.names = TRUE), envir = cache)
    invisible(NULL)
}

.sam_cache_bytes <- function(prepared, gram = FALSE) {
    n <- as.double(length(prepared$keep))
    q <- as.double(prepared$p)
    blocks <- sum(as.double(lengths(prepared$groups))^2)
    # Include construction buffers and 25% object/workspace allowance. This
    # bounds estimated extra allocations, not the process's total memory.
    ceiling(1.25 * 8 * (2 * n * q + blocks + if (gram) 4 * q^2 else 0) + 8 * 1024^2)
}

.sam_solver_plan <- function(prepared, cache, engine, cache_limit) {
    residual_bytes <- .sam_cache_bytes(prepared)
    gram_bytes <- .sam_cache_bytes(prepared, TRUE)
    if (engine == "reference" || residual_bytes > cache_limit)
        return(list(engine = "reference", reason = if (engine == "reference")
            "requested reference" else "compiled allocation estimate exceeds budget",
            cache_bytes = 0))
    use_gram <- engine == "gram"
    reason <- if (engine == "residual") "requested residual" else "insufficient observed reuse for Gram setup"
    if (engine == "auto") {
        n <- length(prepared$keep)
        q <- as.double(prepared$p)
        fits <- if (is.null(cache$fits)) 0 else cache$fits
        reuse <- if (is.null(prepared$solver_reuse)) 1 else prepared$solver_reuse
        remaining <- max(0, reuse - fits)
        # Gram formation costs O(n q^2). Relative to residual updates, its
        # sweep saves approximately q(n-q) operations, including the direct
        # loss pass retained in both solvers. Use observed sweeps to estimate
        # remaining reuse, and avoid Gram storage when q is comparable to n.
        expected_sweeps <- if (fits > 0) cache$sweeps / fits * remaining else 0
        use_gram <- !is.null(cache$G) ||
            (q <= n / 2 && expected_sweeps > n * q / (n - q))
        if (use_gram) reason <- "observed sweep cost and remaining path reuse"
    } else if (use_gram) reason <- "requested Gram"
    if (use_gram && gram_bytes > cache_limit) {
        use_gram <- FALSE
        reason <- "Gram allocation estimate exceeds budget"
    }
    list(engine = if (use_gram) "gram" else "residual", reason = reason,
         cache_bytes = if (use_gram) gram_bytes else residual_bytes)
}

.sam_native_cache <- function(prepared, cache, b, gram) {
    if (is.null(cache$A)) {
        if (!identical(as.integer(unlist(prepared$groups, use.names = FALSE)), seq_len(prepared$p)) ||
            length(prepared$A) != length(prepared$groups) ||
            length(prepared$s) != length(prepared$groups))
            stop("Invalid additive block layout", call. = FALSE)
        for (j in seq_along(prepared$groups)) {
            a <- prepared$A[[j]]
            if (!is.matrix(a) || !is.numeric(a) || is.complex(a) ||
                nrow(a) != length(prepared$keep) || ncol(a) != length(prepared$groups[[j]]) ||
                any(!is.finite(a))) stop("Invalid additive basis block", call. = FALSE)
        }
        cache$A <- do.call(cbind, prepared$A)
        cache$diagonal <- lapply(prepared$A, crossprod)
        cache$gram_error <- .sam_gram_error(prepared)
        cache$source_A <- prepared$A
        cache$source_groups <- prepared$groups
        cache$fits <- 0
        cache$sweeps <- 0
    }
    if (gram && is.null(cache$G)) cache$G <- crossprod(cache$A)
    if (gram && (is.null(cache$b) || !identical(cache$b, b))) {
        cache$h <- drop(crossprod(cache$A, b))
        cache$b <- b
    }
    cache
}

.sam_direct_audit <- function(prepared, b, theta, lambda, mu, penalty, gamma, tau) {
    if (penalty == "lasso") {
        a <- .additive_audit(prepared, b, theta, lambda, mu)
        a$certificate <- "convex primal-dual audit from additive_audit"
        a
    } else .sam_audit(prepared, b, theta, lambda, mu, penalty, gamma, tau)
}

.sam_acceptable <- function(a, penalty, tol) {
    if (penalty == "lasso")
        isTRUE(a$fixed_point <= tol && a$relative_gap <= tol && a$gap >= -1e-12)
    else isTRUE(!a$material_negative_block_improvement && a$fixed_point <= tol &&
        a$max_relative_block_improvement <= tol)
}

.sam_cache_limit <- 256 * 1024^2

.sam_fit <- function(prepared, y, lambda, mu, penalty = c("lasso", "mcp", "twin.b"),
    gamma = 3, tau = 1, start = NULL, tol = 1e-7, maxit = 3000L,
    engine = c("auto", "residual", "gram", "reference"), cache_limit = .sam_cache_limit,
    maxit_rescue = 0L) {
    penalty <- match.arg(penalty)
    engine <- match.arg(engine)
    lambda <- .sam_validate_scalar(lambda, "lambda", 0, strict = TRUE)
    mu <- .sam_validate_scalar(mu, "mu", 0)
    tol <- .sam_validate_scalar(tol, "tol", 0, strict = TRUE)
    gamma <- .sam_validate_scalar(gamma, "gamma", 1, strict = TRUE)
    tau <- .sam_validate_scalar(tau, "tau", 0, strict = TRUE)
    cache_limit <- .sam_validate_scalar(cache_limit, "cache_limit", 0)
    if (!is.list(prepared) || any(vapply(c("n", "p", "keep", "weights", "A", "s", "groups"),
        function(k) is.null(prepared[[k]]), logical(1))))
        stop("prepared must be returned by additive_prepare()", call. = FALSE)
    y <- .additive_validate_x(y, "y")
    if (length(y) != prepared$n) stop("y length mismatch", call. = FALSE)
    if (length(maxit) != 1L || !is.numeric(maxit) || is.complex(maxit) || !is.finite(maxit) ||
        maxit < 1 || maxit != floor(maxit) || maxit > .Machine$integer.max)
        stop("maxit must be one positive integer", call. = FALSE)
    maxit <- as.integer(maxit)
    maxit_rescue <- .additive_integer(maxit_rescue, "maxit_rescue", lower = 0L)
    if (!is.null(start) && (!is.numeric(start) || is.complex(start) || !is.null(dim(start)) ||
        length(start) != prepared$p || any(!is.finite(start))))
        stop("start must be a finite numeric vector of length prepared$p", call. = FALSE)
    cache <- prepared$solver_cache
    if (!is.environment(cache)) cache <- new.env(parent = emptyenv())
    if (!is.null(cache$A) && (!identical(cache$source_A, prepared$A) ||
        !identical(cache$source_groups, prepared$groups)))
        rm(list = ls(cache, all.names = TRUE), envir = cache)
    plan <- .sam_solver_plan(prepared, cache, engine, cache_limit)
    if (plan$engine == "reference") {
        rm(list = ls(cache, all.names = TRUE), envir = cache)
        fit <- .sam_fit_reference(prepared, y, lambda, mu, penalty, gamma, tau, start, tol, maxit)
        fit$solver <- plan
        fit$solver$coordinate_converged <- fit$converged
        fit$solver$rescue <- list(attempted = FALSE, accepted = FALSE,
            iterations = 0L, status = "reference_engine", error = "")
        return(fit)
    }
    if (length(prepared$s) != length(prepared$groups) || any(vapply(seq_along(prepared$s), function(j) {
        s <- prepared$s[[j]]
        !is.numeric(s) || is.complex(s) || length(s) != length(prepared$groups[[j]]) ||
            any(!is.finite(s)) || any(s < 0)
    }, logical(1)))) stop("Invalid additive curvature blocks", call. = FALSE)
    ii <- prepared$keep
    weights <- prepared$weights[ii]
    intercept <- sum(weights * y[ii])
    b <- sqrt(weights) * (y[ii] - intercept)
    gram <- plan$engine == "gram"
    if (!gram) {
        # A reduced budget must release already allocated Gram state too.
        discard <- intersect(c("G", "h", "b"), ls(cache, all.names = TRUE))
        if (length(discard)) rm(list = discard, envir = cache)
    }
    cache <- .sam_native_cache(prepared, cache, b, gram)
    # The rescue's cross-products duplicate a Gram matrix, and a reduced budget
    # must release them too. They are kept otherwise, for the path's later rescues.
    if (!is.null(cache$newton_G) && (gram || .sam_newton_bytes(plan$cache_bytes,
        as.double(nrow(cache$A)), as.double(ncol(cache$A))) > cache_limit))
        rm(list = "newton_G", envir = cache)
    gate <- function(theta) .sam_acceptable(.sam_direct_audit(prepared, b, theta,
        lambda, mu, penalty, gamma, tau), penalty, tol)
    run_sweeps <- function(from, limit) .sam_fit_cpp(cache$A, b, prepared$groups, prepared$s, cache$diagonal,
        if (gram) cache$G else NULL, if (gram) cache$h else NULL, from,
        lambda, mu, match(penalty, c("lasso", "mcp", "twin.b")) - 1L, gamma, tau,
        tol, limit, cache$gram_error, gate, .additive_structure_prox)
    core <- run_sweeps(if (is.null(start)) numeric(prepared$p) else as.numeric(start), maxit)
    cache$fits <- cache$fits + 1
    cache$sweeps <- cache$sweeps + core$iterations
    theta <- core$theta
    audit <- .sam_direct_audit(prepared, b, theta, lambda, mu, penalty, gamma, tau)
    converged <- isTRUE(core$converged) && .sam_acceptable(audit, penalty, tol)
    plan$rescue <- list(attempted = FALSE, accepted = FALSE, iterations = 0L,
        status = if (converged) "not_needed" else "disabled", error = "")
    if (penalty != "lasso" && !converged && maxit_rescue > 0L) {
        if (isTRUE(core$material_artifact)) {
            plan$rescue$status <- "material_artifact"
        } else {
            rescue <- .sam_newton_rescue(prepared, b, theta, lambda, mu, penalty, gamma, tau,
                maxit_rescue, cache, plan$cache_bytes, cache_limit, run_sweeps)
            plan$rescue <- rescue$info
            if (!is.null(rescue$core)) {
                theta <- rescue$theta
                audit <- .sam_direct_audit(prepared, b, theta, lambda, mu, penalty, gamma, tau)
                converged <- isTRUE(rescue$core$converged) && !isTRUE(rescue$core$material_artifact) &&
                    .sam_acceptable(audit, penalty, tol)
                if (identical(plan$rescue$status, "certified") && !converged)
                    plan$rescue$status <- "final_audit_failed"
                plan$rescue$accepted <- converged
                core$trace <- c(core$trace, rescue$core$trace)
                core$trace_gram_allowance <- c(core$trace_gram_allowance, rescue$core$trace_gram_allowance)
                core$material_artifact <- rescue$core$material_artifact
                core$direct_gate_rejections <- core$direct_gate_rejections + rescue$core$direct_gate_rejections
                core$curvature_root_fallbacks <- core$curvature_root_fallbacks + rescue$core$curvature_root_fallbacks
            }
        }
    }
    if (penalty != "lasso") {
        audit$material_negative_block_improvement <- audit$material_negative_block_improvement || core$material_artifact
        audit$iterations <- core$iterations
        audit$weighted_gram_error <- cache$gram_error
        audit$trace_gram_allowance <- core$trace_gram_allowance
        tr <- core$trace
        ni <- length(tr)
        audit$trace_monotone <- ni <= 1L || all(diff(tr) <= 100 * .Machine$double.eps *
            pmax(1, abs(tr[-1L]), abs(tr[-ni])) + core$trace_gram_allowance[-1L])
        converged <- converged && !audit$material_negative_block_improvement
    }
    plan$coordinate_converged <- converged && !isTRUE(plan$rescue$attempted)
    linear_lasso <- penalty == "lasso" && all(lengths(prepared$groups) == 1L) &&
        all(unlist(prepared$s, use.names = FALSE) == 0)
    if (penalty == "lasso" && !converged && maxit_rescue > 0L) {
        if (linear_lasso) {
            rescue <- .sam_linear_rescue(prepared, b, theta, lambda, tol,
                maxit_rescue, cache$A, plan$cache_bytes, cache_limit)
            plan$rescue <- rescue$info
            if (isTRUE(rescue$info$accepted)) {
                final_audit <- .sam_direct_audit(prepared, b, rescue$theta,
                    lambda, mu, penalty, gamma, tau)
                converged <- .sam_acceptable(final_audit, penalty, tol)
                if (converged) {
                    theta <- rescue$theta
                    audit <- final_audit
                } else {
                    plan$rescue$status <- "final_audit_failed"
                    plan$rescue$accepted <- FALSE
                }
            }
        } else plan$rescue$status <- "unsupported_objective"
    }
    blocks <- lapply(prepared$groups, function(ix) theta[ix])
    size <- vapply(blocks, .additive_norm, numeric(1))
    nonlinear <- vapply(blocks, function(z) .additive_norm(z[-1L]), numeric(1))
    states <- ifelse(size == 0, "absent", ifelse(nonlinear == 0, "linear", "nonlinear"))
    names(states) <- prepared$predictor_names
    plan$direct_gate_rejections <- core$direct_gate_rejections
    plan$inner_convex_checks <- core$inner_convex_checks
    plan$curvature_root_fallbacks <- core$curvature_root_fallbacks
    list(theta = theta, intercept = intercept, lambda = lambda, mu = mu, prepared = prepared,
        audit = audit, converged = converged, iterations = core$iterations, trace = core$trace,
        states = states, component_norm = size, nonlinear_norm = nonlinear,
        penalty = penalty, gamma = gamma, tau = tau, solver = plan)
}
